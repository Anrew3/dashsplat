"""Reconstruct -> render what we know -> add inferred / generated content -> feed it back -> re-fit -> repeat.

pipeline/lite/LOOP.md has the design, the gates and how the GPU tier plugs a generative fixer in (research/11 7.3).

Each round, from the current scene (a splat_fit splats.npz):
  (a) probes   render novel poses along the drive that no camera took: lane offsets (+-1.5 / +-3 m, looking ahead;
               +-2 m looking back), a chase pose (7 m behind, 3 m up) and two rear-quarter orbit poses, every
               --probe-every metres. A second, interleaved set (offset by half the spacing, +-2.25 m) is never
               trained on and scores the novel-view proxy.
  (b) improve  an `Improver` turns each probe render into an improved image + per-pixel confidence (+ optional new
               gaussians, "seeds"): NullImprover (identity, confidence 0: the control), SymmetryImprover (no
               generative model: ground re-projected from the real photos, instance symmetry completion, far-field
               photo backdrop), DifixImprover (Mac tier: Difix-ref on MPS in a worker process, MACGEN.md),
               FixerImprover (GPU tier: NVIDIA Fixer / Difix-ref on CUDA; refuses on this Mac).
  (c) re-fit   splat_fit warm-starts from the scene with the seeds added and the improved probes as pseudo-views,
               down-weighted (--pseudo-w, default 0.3) and masked per pixel: weight = confidence x (1 - real
               coverage), real coverage = the probe render of each gaussian's support (how many training views see
               it unoccluded on a valid pixel, saturating at 3).
  (d) gate     held-out REAL views (splat_eval, V7 protocol v2 over the measured sky, all lenses) must not lose more
               than --gate-db (0.05 dB) overall (and no lens more than --gate-lens-db), and the novel-view proxy
               must improve (ground hole fraction of the eval probes down by >= --min-gain relative, sharpness not
               down by more than 3 %); else the round is rolled back and the loop stops.
  (e) stop     after --rounds, at the first failed gate, or when a round gains less than --min-gain.
Provenance: every gaussian carries `prov` (0 observed, 1 predicted, 2 generated) and `prov_round` into splats.npz,
the PLY tiles and map.json; an inferred gaussian that ends up seen by >= 3 real views is promoted to observed.

    PYTHONPATH=$THIRD/metalsplat-84e8c3a/src OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pipeline.lite.loop \
        --root $RS --t0 20 --t1 30 --base $RS/work-splat/splats.npz --work $W --sky $SKY --rounds 2 --improver symmetry
"""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common.rig import Trajectory, load_rig  # noqa: E402
from pipeline.lite.common import GRID, atomic_write_json, save_small_png  # noqa: E402

PROBE_F = 360.0          # probe pinhole focal (724x469: 90 deg horizontal)
GROUND_MAX = 40.0        # m: ground rays beyond this are not scored / filled
COV_SAT = 3.0            # training views of support at which a gaussian counts as fully covered by real photos
PRED, GEN = 1, 2         # splat_fit.PROV codes


# ------------------------------------------------------------------ probe poses
def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """camera-to-world (OpenCV axes: x right, y down, z forward) at eye looking at target"""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    T = np.eye(4)
    T[:3, :3] = np.stack([r, d, f], 1)
    T[:3, 3] = eye
    return T


def probe_K(f=PROBE_F, size=GRID):
    return np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])


def path_samples(traj, t0, t1, dt=0.02):
    tt = np.arange(t0, t1, dt)
    P = traj.T_world_ego(tt)[:, :3, 3]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))])
    return tt, P, s


def probe_poses(traj, t0, t1, every=10.0, phase=0.0, lane=(-3.0, -1.5, 1.5, 3.0), back=(-2.0, 2.0),
                chase=True, orbit=(150.0, -150.0), margin=0.4):
    """novel poses every `every` m of the driven path (starting at `phase` m): list of dict(name, kind, t, T, K)"""
    tt, P, s = path_samples(traj, t0 + margin, t1 - margin)
    out, K = [], probe_K()
    for sk in np.arange(phase, s[-1], every):
        k = int(np.searchsorted(s, sk))
        k = min(max(k, 1), len(tt) - 2)
        p = P[k]
        fwd = P[k + 1] - P[k - 1]
        fwd[2] = 0
        fwd /= np.linalg.norm(fwd) + 1e-9
        left = np.array([-fwd[1], fwd[0], 0.0])
        up = np.array([0, 0, 1.0])
        t = float(tt[k])
        for o in lane:
            e = p + left * o + up * 1.5
            out.append(dict(name=f"lane{o:+.2f}@{sk:.0f}", kind="lane", t=t, off=o, T=look_at(e, e + fwd * 10 - up * 0.9), K=K))
        for o in back:
            e = p + left * o + up * 1.5
            out.append(dict(name=f"back{o:+.2f}@{sk:.0f}", kind="back", t=t, off=o, T=look_at(e, e - fwd * 10 - up * 0.9), K=K))
        if chase:
            e = p - fwd * 7 + up * 3
            out.append(dict(name=f"chase@{sk:.0f}", kind="chase", t=t, off=0.0, T=look_at(e, p + fwd * 8), K=K))
        for a in orbit:
            r = np.radians(a)
            e = p + 7 * (np.cos(r) * fwd + np.sin(r) * left) + up * 2.5
            out.append(dict(name=f"orbit{a:+.0f}@{sk:.0f}", kind="orbit", t=t, off=float(a), T=look_at(e, p + up * 0.5), K=K))
    return out


def eval_probe_poses(traj, t0, t1, every=10.0):
    """the interleaved, never-trained probe set that scores the novel-view proxy"""
    return probe_poses(traj, t0, t1, every, phase=every / 2, lane=(-2.25, 2.25), back=(), chase=True, orbit=(135.0, -135.0))


# ------------------------------------------------------------------ geometry helpers
def rays(T, K, size=GRID):
    W, H = size
    ys, xs = np.mgrid[:H, :W]
    d = np.stack([(xs + 0.5 - K[0, 2]) / K[0, 0], (ys + 0.5 - K[1, 2]) / K[1, 1], np.ones((H, W))], -1) @ T[:3, :3].T
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def ground_hits(T, K, ground_z, max_d=GROUND_MAX, path_xy=None, max_lat=25.0):
    """(X (H,W,3), hit (H,W) bool): each probe ray's intersection with the local ground plane z = ground_z within
    max_d m (and within max_lat m of the driven path, where the ground layer lives)"""
    d = rays(T, K)
    e = T[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (ground_z - e[2]) / d[..., 2]
    hit = (d[..., 2] < -0.01) & (s > 0) & (s < max_d)
    X = e + np.where(hit, s, 0)[..., None] * d
    if path_xy is not None and hit.any():
        from scipy.spatial import cKDTree
        dd, _ = cKDTree(path_xy).query(X[hit][:, :2])
        h2 = hit.copy()
        h2[hit] = dd < max_lat
        hit = h2
    return X, hit


def tenengrad(rgb, mask):
    g = cv2.cvtColor((np.clip(rgb, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    m = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return float(np.sqrt(gx ** 2 + gy ** 2)[m].mean()) if m.sum() > 100 else None


class FrameWarp:
    """maps points of a product built with another trajectory (e.g. instances fused before pose refinement) into
    this trajectory's world: X' = T_new(t*) T_old(t*)^-1 X, t* = time of the nearest old path point"""

    def __init__(self, old, new, t0, t1):
        from scipy.spatial import cKDTree
        self.tt = np.arange(t0, t1, 0.05)
        self.A = new.T_world_ego(self.tt) @ np.linalg.inv(old.T_world_ego(self.tt))
        self.kd = cKDTree(old.T_world_ego(self.tt)[:, :2, 3])

    def __call__(self, X):
        _, k = self.kd.query(X[:, :2])
        A = self.A[k]
        return np.einsum("nij,nj->ni", A[:, :3, :3], X) + A[:, :3, 3]


# ------------------------------------------------------------------ scene state
class Scene:
    """the current splats (splat_depth.SplatScene) plus their provenance and per-gaussian real support"""

    def __init__(self, npz, device="mps"):
        from pipeline.lite.splat_depth import SplatScene
        self.npz = Path(npz)
        self.S = SplatScene(npz, device=device)
        d = np.load(npz)
        self.prov = d["prov"].astype(np.uint8) if "prov" in d else np.zeros(self.S.n, np.uint8)
        self.prov_round = d["prov_round"].astype(np.uint8) if "prov_round" in d else np.zeros(self.S.n, np.uint8)
        self.support = None

    def render(self, T, K, colors=None, bg=(0, 0, 0)):
        model = None
        if colors is not None:
            t = self.S.torch
            model = SimpleNamespace(**{**vars(self.S.m), "colors": t.tensor(colors.astype(np.float32), device=self.S.dev)})
        return self.S.render(T, K, model=model, bg=bg)

    def tint_colors(self):
        rgb = np.clip(np.load(self.npz)["rgb"], 0, 1).astype(np.float32)
        rgb[self.prov == PRED] = 0.45 * rgb[self.prov == PRED] + 0.55 * np.float32([1.0, 0.7, 0.0])
        rgb[self.prov == GEN] = 0.4 * rgb[self.prov == GEN] + 0.6 * np.float32([1.0, 0.0, 1.0])
        return rgb


class RealViews:
    """the window's training views (every `every`-th per lens; the held-out k % 8 == 4 never enter): photo in the
    splat colour space (the fit's per-lens gain / bias undone), valid mask, and the current scene's z / alpha"""

    def __init__(self, root, t0, t1, summary=None, every=2, holdout=8):
        from pipeline.lite.splat_depth import view_list
        from pipeline.lite.splat_eval import load_target
        from pipeline.lite.splat_fit import CAMS
        self.root = Path(root)
        rig = load_rig(self.root / "calib/rig.json")
        gain = np.ones((len(CAMS), 3))
        bias = np.zeros((len(CAMS), 3))
        if summary and Path(summary).exists():
            s = json.loads(Path(summary).read_text())
            gain, bias = np.asarray(s["gain"]), np.asarray(s["bias"])
        per = {}
        for v in view_list(self.root, t0, t1):
            per.setdefault(v["cam"], []).append(v)
        self.views = []
        for cam, vl in per.items():
            ci = CAMS.index(cam)
            for k, v in enumerate(vl):
                if k % holdout == holdout // 2 or k % every:
                    continue
                K, tgt, sem, valid = load_target(self.root, rig, v)
                photo = np.clip((tgt + bias[ci]) * gain[ci], 0, 1)
                self.views.append(dict(cam=cam, n=v["n"], t=v["t"], T=v["T"], K=K, rgb=(photo * 255).astype(np.uint8),
                                       valid=valid, sky=(sem == 10), sem=sem.astype(np.uint8),
                                       veh=np.isin(sem, list(range(11, 19)))))
        self.every = every

    def refresh(self, scene):
        """the scene's z-depth and alpha in every real view (for occlusion tests) and the per-gaussian support"""
        torch = scene.S.torch
        dev = scene.S.dev
        sup = torch.zeros(scene.S.n, device=dev)
        means = scene.S.m.means
        for v in self.views:
            _, z, al = scene.S.render(v["T"], v["K"])
            v["z"] = np.where(al > 0.5, z, np.inf).astype(np.float16)
            T = np.array(v["T"], np.float64)
            T[:3, 3] -= scene.S.origin
            R = torch.tensor(T[:3, :3].T, dtype=torch.float32, device=dev)
            tc = -R @ torch.tensor(T[:3, 3], dtype=torch.float32, device=dev)
            with torch.no_grad():
                pc = means @ R.T + tc
                zc = pc[:, 2]
                K = v["K"]
                u = (pc[:, 0] / zc.clamp_min(1e-3) * K[0, 0] + K[0, 2]).floor().long()
                w = (pc[:, 1] / zc.clamp_min(1e-3) * K[1, 1] + K[1, 2]).floor().long()
                W, H = GRID
                inb = (zc > 0.3) & (u >= 0) & (u < W) & (w >= 0) & (w < H)
                uu, ww = u.clamp(0, W - 1), w.clamp(0, H - 1)
                zr = torch.tensor(np.where(np.isfinite(v["z"]), v["z"], 1e4).astype(np.float32), device=dev)[ww, uu]
                ok = torch.tensor(v["valid"], device=dev)[ww, uu]
                sup += (inb & ok & (zc <= zr * 1.05 + 0.3)).float()
        scene.support = sup.cpu().numpy() * self.every
        return scene.support

    def near(self, t, dt=4.0):
        return [v for v in self.views if abs(v["t"] - t) <= dt]

    def coverage(self, q, dt=4.0):
        """real coverage of a rendered probe, per pixel 0..1: the surface point it shows (render depth) re-projected
        into the real views within +-dt s; a view covers it when the point falls on a valid pixel and that view's
        own render sees the same surface there (depth within max(0.3 m, 5 %)); saturates at COV_SAT views.
        Transparent pixels (alpha < 0.5) have nothing real to show: 0."""
        T, K, z, al = q["T"], q["K"], q["z"], q["alpha"]
        H, W = al.shape
        m = (al >= 0.5) & np.isfinite(z) & (z > 0.2)
        cnt = np.zeros(int(m.sum()), np.float32)
        if not m.any():
            return np.zeros((H, W), np.float32)
        ys, xs = np.nonzero(m)
        zz = z[m]
        Xc = np.stack([(xs + 0.5 - K[0, 2]) / K[0, 0] * zz, (ys + 0.5 - K[1, 2]) / K[1, 1] * zz, zz], 1)
        X = Xc @ T[:3, :3].T + T[:3, 3]
        for v in self.near(q["t"], dt):
            Tv, Kv = v["T"], v["K"]
            P = (X - Tv[:3, 3]) @ Tv[:3, :3]
            zc = P[:, 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                u = np.floor(P[:, 0] / zc * Kv[0, 0] + Kv[0, 2]).astype(np.int64)
                w = np.floor(P[:, 1] / zc * Kv[1, 1] + Kv[1, 2]).astype(np.int64)
            inb = (zc > 0.3) & (u >= 0) & (u < W) & (w >= 0) & (w < H)
            uu, ww = np.clip(u, 0, W - 1), np.clip(w, 0, H - 1)
            zr = v["z"][ww, uu].astype(np.float32)
            cnt += inb & v["valid"][ww, uu] & (np.abs(zr - zc) < np.maximum(0.3, 0.05 * zc))
        cov = np.zeros((H, W), np.float32)
        cov[m] = np.clip(cnt * self.every / COV_SAT, 0, 1)
        return cov


# ------------------------------------------------------------------ improvers
class Improver:
    """Interface. improve(probe, ctx) -> dict(rgb (H,W,3) float 0-1 in the splat colour space, conf (H,W) 0-1,
    seeds: None or dict(xyz, rgb, scale, ground) of new gaussians, stats: dict). `state` is the provenance code given
    to everything it adds (PRED for priors / re-projection, GEN for a generative model)."""
    name, state = "base", PRED

    def improve(self, probe, ctx):
        raise NotImplementedError


class NullImprover(Improver):
    """identity, confidence 0: no pseudo-supervision, no seeds; the round is a plain re-fit (the control)"""
    name = "null"

    def improve(self, probe, ctx):
        return dict(rgb=probe["rgb"], conf=np.zeros(probe["alpha"].shape, np.float32), seeds=None, stats={})


class SymmetryImprover(Improver):
    """no generative model. Fills disoccluded / low-alpha probe pixels from what the cameras did see:
    1. ground: the probe ray meets the local ground plane; the point is re-projected into the real photos (+-4 s)
       and takes the nearest real view that sees it on a valid pixel with nothing nearer in front (the same
       re-projection the photo road atlas is made of) -> confidence --c-ground; ground seen by no real view is
       continued from the surrounding road by inpainting -> confidence --c-inpaint (a prior, not a photo);
    2. instances: predicted points of the reconstructed poles / trees / signs (INSTANCES.md: never-seen sectors
       completed by rotational symmetry, coloured from the observed cells at their height) drawn where they are in
       front of the splats or the splats are transparent -> confidence --c-instance;
    3. backdrop: far-field rays (no ground hit) take the colour of the real photo whose lens looks closest along the
       ray (infinite-depth re-projection, as the V8 photo backdrop) -> confidence --c-backdrop (default 0: shown in
       the sheets, not fitted: at unknown depth it would make haze).
    Seeds (provenance `predicted`): flat ground gaussians at the filled ground points and the instance points used,
    thinned to 10 cm."""
    name = "symmetry"

    def __init__(self, c_ground=0.8, c_inpaint=0.3, c_instance=0.4, c_backdrop=0.0, instances=None, seed_stride=3):
        self.c_ground, self.c_inpaint, self.c_instance, self.c_backdrop = c_ground, c_inpaint, c_instance, c_backdrop
        self.inst = instances      # dict(xyz (N,3) world, rgb (N,3) 0-1, radius (N,) m) of predicted instance points
        self.stride = seed_stride

    def improve(self, probe, ctx):
        rgb, alpha, z = probe["rgb"].copy(), probe["alpha"], probe["z"]
        H, W = alpha.shape
        conf = np.zeros((H, W), np.float32)
        hole = alpha < 0.5
        X, hit = probe["ground_X"], probe["ground_hit"]
        st = dict(hole_px=int((hole & hit).sum()))
        seeds = []
        # 1. ground from the real photos
        gh = hole & hit
        if gh.any():
            ij = np.argwhere(gh)
            Xh = X[gh]
            best = np.full(len(Xh), np.inf)
            col = np.zeros((len(Xh), 3), np.float32)
            for v in ctx.real.near(probe["t"]):
                T = v["T"]
                Xc = (Xh - T[:3, 3]) @ T[:3, :3]
                zc = Xc[:, 2]
                K = v["K"]
                with np.errstate(divide="ignore", invalid="ignore"):
                    u = np.floor(Xc[:, 0] / zc * K[0, 0] + K[0, 2]).astype(np.int64)
                    w = np.floor(Xc[:, 1] / zc * K[1, 1] + K[1, 2]).astype(np.int64)
                inb = (zc > 0.5) & (zc < GROUND_MAX) & (u >= 0) & (u < W) & (w >= 0) & (w < H)
                uu, ww = np.clip(u, 0, W - 1), np.clip(w, 0, H - 1)
                ok = inb & v["valid"][ww, uu] & (v["z"][ww, uu].astype(np.float32) >= zc - np.maximum(0.5, 0.08 * zc))
                rng_ = np.linalg.norm(Xc, axis=1)
                take = ok & (rng_ < best)
                best[take] = rng_[take]
                col[take] = v["rgb"][ww[take], uu[take]] / 255.0
            got = np.isfinite(best)
            rgb[ij[got, 0], ij[got, 1]] = col[got]
            conf[ij[got, 0], ij[got, 1]] = self.c_ground
            st["ground_photo_px"] = int(got.sum())
            # ground no real view saw: continue the road around it (a prior)
            rest = np.zeros((H, W), np.uint8)
            rest[ij[~got, 0], ij[~got, 1]] = 255
            if rest.any() and self.c_inpaint > 0:
                src = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
                fill = cv2.inpaint(src, rest, 5, cv2.INPAINT_TELEA).astype(np.float32) / 255
                rgb[rest > 0] = fill[rest > 0]
                conf[rest > 0] = self.c_inpaint
            st["ground_inpaint_px"] = int((rest > 0).sum())
            sel = np.zeros((H, W), bool)
            sel[::self.stride, ::self.stride] = True
            sm = gh & sel & (conf > 0)
            if sm.any():
                dist = np.linalg.norm(X[sm] - probe["T"][:3, 3], axis=1)
                fp = np.clip(dist * self.stride / probe["K"][0, 0] * 0.6, 0.03, 0.3)
                seeds.append(dict(xyz=X[sm], rgb=rgb[sm], scale=np.stack([fp, fp, np.full_like(fp, 0.02)], 1),
                                  ground=np.ones(sm.sum(), bool)))
        # 2. instance symmetry completion
        if self.inst is not None and len(self.inst["xyz"]):
            T, K = probe["T"], probe["K"]
            Xc = (self.inst["xyz"] - T[:3, 3]) @ T[:3, :3]
            zc = Xc[:, 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                u = np.floor(Xc[:, 0] / zc * K[0, 0] + K[0, 2]).astype(np.int64)
                w = np.floor(Xc[:, 1] / zc * K[1, 1] + K[1, 2]).astype(np.int64)
            m = (zc > 0.5) & (zc < GROUND_MAX) & (u >= 0) & (u < W) & (w >= 0) & (w < H)
            if m.any():
                idx = np.nonzero(m)[0]
                order = idx[np.argsort(-zc[idx])]       # far to near: nearer points overwrite
                zb = np.full((H, W), np.inf, np.float32)
                pid = np.full((H, W), -1, np.int64)
                zb[w[order], u[order]] = zc[order]
                pid[w[order], u[order]] = order
                # 1-2 px points: close pinholes by a 3x3 min filter on depth
                zb2 = cv2.erode(zb, np.ones((3, 3), np.uint8))
                pid2 = cv2.dilate(pid.astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.int64)
                # holes, or in front of the splats where no real view supports what the splats show there
                fill = np.isfinite(zb2) & ((alpha < 0.5) | ((zb2 < z - 0.3) & (probe["cov"] < 0.5))) & (conf == 0) & (pid2 >= 0)
                rgb[fill] = self.inst["rgb"][pid2[fill]]
                conf[fill] = self.c_instance
                st["instance_px"] = int(fill.sum())
                used = np.unique(pid2[fill & (pid2 >= 0)])
                if len(used):
                    r = np.clip(self.inst["radius"][used], 0.02, 0.15)
                    seeds.append(dict(xyz=self.inst["xyz"][used], rgb=self.inst["rgb"][used],
                                      scale=np.stack([r, r, r], 1), ground=np.zeros(len(used), bool)))
        # 3. far-field backdrop (infinite-depth re-projection from the best-aligned real photo)
        far = hole & ~hit & (conf == 0)
        d = probe["rays"]
        far &= (d[..., 2] > -0.1) & (d[..., 2] < 0.6)
        if far.any():
            near = [v for v in ctx.real.near(probe["t"], 1.0)]
            ij = np.argwhere(far)
            dh = d[far]
            best = np.full(len(dh), -np.inf)
            col = np.zeros((len(dh), 3), np.float32)
            for v in near:
                T, K = v["T"], v["K"]
                dc = dh @ T[:3, :3]
                with np.errstate(divide="ignore", invalid="ignore"):
                    u = np.floor(dc[:, 0] / dc[:, 2] * K[0, 0] + K[0, 2]).astype(np.int64)
                    w = np.floor(dc[:, 1] / dc[:, 2] * K[1, 1] + K[1, 2]).astype(np.int64)
                inb = (dc[:, 2] > 0.2) & (u >= 0) & (u < W) & (w >= 0) & (w < H)
                uu, ww = np.clip(u, 0, W - 1), np.clip(w, 0, H - 1)
                ok = inb & v["valid"][ww, uu] & ~v["sky"][ww, uu]
                take = ok & (dc[:, 2] > best)
                best[take] = dc[take, 2]
                col[take] = v["rgb"][ww[take], uu[take]] / 255.0
            got = np.isfinite(best)
            rgb[ij[got, 0], ij[got, 1]] = col[got]
            conf[ij[got, 0], ij[got, 1]] = self.c_backdrop
            st["backdrop_px"] = int(got.sum())
        sd = None
        if seeds:
            sd = {k: np.concatenate([q[k] for q in seeds]) for k in seeds[0]}
        return dict(rgb=rgb, conf=conf, seeds=sd, stats=st)


class FixerImprover(Improver):
    """GPU tier: a one-step generative fixer on each probe render, conditioned on the nearest real photo.
    model "fixer" = NVIDIA Fixer (nvidia/Fixer, Cosmos-Predict 0.6B, NVIDIA Open Model License, 26-88 ms per
    576x1024 image on H100-L40), model "difix_ref" = Difix-ref (nvidia/difix_ref, SD-Turbo, non-commercial; about
    14 GB at 1408x896, pipeline/genfill). Output provenance `generated`. Confidence = c_max (0.3) x (1 - real
    coverage) x agreement (two references; pixels whose two fixes differ by more than agree_tol get 0), so a fixer
    only ever supervises what no photo supports, and at a pseudo-view weight; observed pixels are untouched.
    On a machine without CUDA and >= 16 GB of GPU memory it refuses."""
    name, state = "fixer", GEN

    def __init__(self, model="fixer", timestep=99, c_max=0.3, agree_tol=0.08):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("FixerImprover needs the GPU tier (CUDA, >= 16 GB): NVIDIA Fixer runs in the cosmos-predict2 "
                               "CUDA container and Difix-ref needs about 14 GB (pipeline/genfill/REPORT.md); this machine has no "
                               "CUDA device. Run the loop with --improver symmetry here, or on a RunPod L40S/A100 (LOOP.md).")
        free = torch.cuda.get_device_properties(0).total_memory / 1e9
        if free < 16:
            raise RuntimeError(f"FixerImprover: {free:.0f} GB GPU memory, needs >= 16 GB")
        self.model, self.t, self.c_max, self.tol = model, timestep, c_max, agree_tol
        if model == "difix_ref":
            from pipeline.genfill.difix import Difix
            self.fix = Difix(ref=True)
        else:
            self.fix = load_fixer()

    def improve(self, probe, ctx):
        refs = sorted(ctx.real.near(probe["t"], 1.0), key=lambda v: -float(v["T"][:3, 2] @ probe["T"][:3, 2]))[:2]
        if not refs:
            return NullImprover().improve(probe, ctx)
        render = (np.clip(probe["rgb"], 0, 1) * 255).astype(np.uint8)
        outs = [np.asarray(self.fix(render, ref=r["rgb"], timestep=self.t), np.float32) / 255 for r in refs]
        out = outs[0]
        agree = np.ones(out.shape[:2], np.float32) if len(outs) < 2 else (np.abs(outs[0] - outs[1]).mean(-1) < self.tol).astype(np.float32)
        conf = self.c_max * agree * (1 - probe["cov"])
        return dict(rgb=out, conf=conf.astype(np.float32), seeds=None,
                    stats=dict(agree=float(agree.mean()), refs=[r["cam"] for r in refs]))


class DifixImprover(Improver):
    """Mac tier (MACGEN, pipeline/lite/MACGEN.md): Difix-ref (nvidia/difix_ref, SD-Turbo one-step fixer, NVIDIA licence,
    non-commercial) on MPS in float16 under a 5.3 GB Metal cap, in a worker process in the genfill venv
    (pipeline/genfill/difix_worker.py: Difix3D pins diffusers 0.25, which this venv cannot have). Each probe render
    is redrawn conditioned on real photos chosen by viewpoint (MACGEN2: refclean.pose_score within 2 s), each with
    its movers replaced by the scene's own render of that camera (no vans copied into the probe); the probe's
    photo-supported road (ground, real coverage >= 0.5) is restored and gets no weight (paint is never the fixer's).
    legacy=True is MACGEN's rule (within 1 s, most similar heading, photos as is). With two references a pixel
    counts only where both redraws agree (agree_tol). Confidence =
    c_max x agreement x (1 - real coverage): the fixer only supervises what no photo supports, at a pseudo-view
    weight, and everything it adds is `generated`. About 2.5-3.5 s per 724x469 probe and reference on the M5 Air.
    close() stops the worker (the loop calls it before the re-fit, to give splat_fit the memory back)."""
    name, state = "difix", GEN

    def __init__(self, timestep=199, c_max=0.3, agree_tol=0.08, n_refs=2, python=None, legacy=False):
        import tempfile
        self.t, self.c_max, self.tol, self.n_refs, self.legacy = timestep, c_max, agree_tol, n_refs, legacy
        self.python = python or os.environ.get("DIFIX_PYTHON", os.path.expanduser("~/orca/dashsplat-work/venvs/genfill/bin/python"))
        if not Path(self.python).exists():
            raise RuntimeError(f"DifixImprover: no genfill venv at {self.python} (pipeline/lite/MACGEN.md 'Setup'; or set DIFIX_PYTHON)")
        self.tmp = Path(tempfile.mkdtemp(prefix="difix-improver-"))
        self.proc, self.seconds, self.calls, self.peak = None, 0.0, 0, None

    def _start(self):
        self.tmp.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "2"))
        env.pop("PYTHONPATH", None)
        self.proc = subprocess.Popen(["nice", "-n", "10", self.python, "-m", "pipeline.genfill.difix_worker"], cwd=str(Path(__file__).resolve().parents[2]),
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)
        r = json.loads(self.proc.stdout.readline() or "{}")
        if not r.get("ready"):
            raise RuntimeError("DifixImprover: the Difix worker did not start (run `python -m pipeline.genfill.difix_mac bench` in the genfill venv)")

    def fix(self, render_u8, ref_u8):
        if self.proc is None or self.proc.poll() is not None:
            self._start()
        a, b, o = self.tmp / "render.png", self.tmp / "ref.png", self.tmp / "out.png"
        cv2.imwrite(str(a), render_u8[..., ::-1])
        cv2.imwrite(str(b), ref_u8[..., ::-1])
        self.proc.stdin.write(json.dumps(dict(render=str(a), ref=str(b), out=str(o), timestep=self.t)) + "\n")
        self.proc.stdin.flush()
        r = json.loads(self.proc.stdout.readline() or "{}")
        if not r.get("ok"):
            raise RuntimeError(f"DifixImprover: worker failed: {r}")
        self.seconds += r["s"]
        self.calls += 1
        self.peak = r.get("peak")
        return cv2.imread(str(o))[..., ::-1]

    def pick_refs(self, probe, ctx):
        """MACGEN2: references by viewpoint (refclean.pose_score: sees the probe's rendered surface from a similar
        direction and distance, not on a mover, not occluded) among the real views within 2 s; MACGEN used the most
        similar heading within 1 s, which copied a dashed line as solid and vans from photos that saw other road"""
        from pipeline.genfill.refclean import pose_score, surface_points
        cand = ctx.real.near(probe["t"], 2.0)
        if not cand:
            return []
        X = surface_points(probe["T"], probe["K"], np.where(probe["alpha"] > 0.5, probe["z"], 0), probe["alpha"] > 0.5)
        H, W = probe["alpha"].shape
        sc = [pose_score(X, probe["T"], v["T"], v["K"], (W, H), v["valid"], v.get("veh"), v.get("z")) for v in cand]
        return [cand[i] for i in np.argsort(sc)[::-1][:self.n_refs]]

    def clean(self, v, ctx):
        """the reference with its movers (masks/semantic 11-18, dilated 15 px) replaced by the current scene's render
        of the same camera (colour-matched): the fixer then has no vehicle to copy into a vehicle-free probe"""
        from pipeline.genfill.refclean import clean_ref, vehicle_mask
        veh = vehicle_mask(v["sem"], dilate=15) if "sem" in v else None
        if veh is None or not veh.any():
            return v["rgb"]
        plate = None
        if getattr(ctx, "scene", None) is not None:
            try:
                plate = (np.clip(ctx.scene.render(v["T"], v["K"])[0], 0, 1) * 255 + 0.5).astype(np.uint8)
            except Exception:  # noqa: BLE001  (inpaint instead)
                plate = None
        return clean_ref(v["rgb"], veh, plate)[0]

    def improve(self, probe, ctx):
        if self.legacy:   # MACGEN: most similar heading within 1 s, references as photographed, no restore
            refs = sorted(ctx.real.near(probe["t"], 1.0), key=lambda v: -float(v["T"][:3, 2] @ probe["T"][:3, 2]))[:self.n_refs]
        else:
            refs = self.pick_refs(probe, ctx)
        if not refs:
            return NullImprover().improve(probe, ctx)
        render = (np.clip(probe["rgb"], 0, 1) * 255 + 0.5).astype(np.uint8)
        outs = [self.fix(render, r["rgb"] if self.legacy else self.clean(r, ctx)).astype(np.float32) / 255 for r in refs]
        # observed road restored: where the probe sees ground that real photos cover (cov >= 0.5), the fit's own
        # photo-supported pixels stay (paint is not the fixer's to move, dash or solidify), as the clip path does
        cov = probe.get("cov", np.zeros(render.shape[:2], np.float32))
        road = probe.get("ground_hit", np.zeros(cov.shape, bool)) & (probe["alpha"] > 0.5) & (cov >= 0.5) & (not self.legacy)
        A = cv2.GaussianBlur(cv2.erode(road.astype(np.float32), np.ones((3, 3), np.uint8)), (0, 0), 1.0)[..., None]
        outs = [o + A * (np.clip(probe["rgb"], 0, 1) - o) for o in outs]
        out = outs[0]
        agree = np.ones(out.shape[:2], np.float32) if len(outs) < 2 else (np.abs(outs[0] - outs[1]).mean(-1) < self.tol).astype(np.float32)
        conf = self.c_max * agree * (1 - cov) * (1 - A[..., 0])
        return dict(rgb=out, conf=conf.astype(np.float32), seeds=None,
                    stats=dict(agree=float(agree.mean()), refs=[f"{r['cam']}:{r['n']}" for r in refs], restored=float(road.mean())))

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None
        shutil.rmtree(self.tmp, ignore_errors=True)

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass


def load_fixer():
    """NVIDIA Fixer (github.com/nv-tlabs/Fixer, Apache-2.0; weights nvidia/Fixer). Installed by the GPU pod's setup
    (LOOP.md "GPU tier"); exposes fix(render_uint8, ref=uint8, timestep) -> uint8."""
    try:
        from fixer_infer import FixerPipeline  # noqa: F401  (the pod's thin wrapper around the Cosmos container)
    except ImportError as e:
        raise RuntimeError("NVIDIA Fixer is not installed on this pod: see pipeline/lite/LOOP.md 'GPU tier'") from e
    return FixerPipeline.from_pretrained("nvidia/Fixer")


IMPROVERS = dict(null=NullImprover, symmetry=SymmetryImprover, fixer=FixerImprover, difix=DifixImprover)


# ------------------------------------------------------------------ instances (symmetry completion)
def load_instance_points(path, traj_new, traj_old, t0, t1, reach=60.0):
    """predicted points of reconstructed instances near the window, in this trajectory's world"""
    path = Path(path)
    if not path.exists():
        return None
    meta = json.loads(path.read_text())
    rec = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1"), ("flags", "u1"),
                    ("n", "i1", 3), ("rad", "u1")])
    raw = np.fromfile(path.with_name(meta["points"]["file"]), rec)
    xyz = np.stack([raw["x"], raw["y"], raw["z"]], 1).astype(np.float64) + np.asarray(meta.get("origin", [0, 0, 0]))
    m = (raw["flags"] & 2) > 0
    _, P, _ = path_samples(traj_old, t0, t1, 0.1)
    from scipy.spatial import cKDTree
    dd, _ = cKDTree(P[:, :2]).query(xyz[:, :2])
    m &= dd < reach
    if traj_old is not traj_new:
        xyz_m = FrameWarp(traj_old, traj_new, t0 - 3, t1 + 3)(xyz[m])
    else:
        xyz_m = xyz[m]
    return dict(xyz=xyz_m, rgb=np.stack([raw["r"], raw["g"], raw["b"]], 1)[m].astype(np.float32) / 255,
                radius=raw["rad"][m].astype(np.float32) * 0.002)


# ------------------------------------------------------------------ one round's pieces
def render_probes(scene, probes, ground_z, path_xy, real=None):
    """yields each probe rendered (one at a time: a rendered probe holds about 15 MB)"""
    for p in probes:
        rgb, z, al = scene.render(p["T"], p["K"])
        X, hit = ground_hits(p["T"], p["K"], ground_z, path_xy=path_xy)
        q = dict(p, rgb=rgb, z=z, alpha=al, ground_X=X, ground_hit=hit, rays=rays(p["T"], p["K"]).astype(np.float32))
        if real is not None:
            q["cov"] = real.coverage(q)
        yield q


def light(q):
    """what the sheets keep of a rendered probe"""
    return {k: q[k] for k in ("name", "kind", "rgb", "alpha", "ground_hit", "improved", "w") if k in q}


def probe_metrics(rendered, keep=()):
    """novel-view proxy over the eval probes: ground hole fraction (rays that meet the ground within 40 m but see
    alpha < 0.5), mean alpha there, Tenengrad sharpness over opaque pixels, per kind and overall.
    -> (metrics, {name: probe} for the names in keep)"""
    per, kept = {}, {}
    for q in rendered:
        hit = q["ground_hit"]
        hole = (q["alpha"] < 0.5) & hit
        sh = tenengrad(q["rgb"], q["alpha"] > 0.5)
        per.setdefault(q["kind"], []).append((hole.sum(), hit.sum(), float(q["alpha"][hit].mean()) if hit.any() else 1, sh))
        if q["name"] in keep:
            kept[q["name"]] = light(q)
    res = {}
    for k, rows in list(per.items()) + [("all", [r for rows in per.values() for r in rows])]:
        h, n = sum(r[0] for r in rows), sum(r[1] for r in rows)
        res[k] = dict(hole_frac=round(float(h / max(n, 1)), 5), ground_alpha=round(float(np.mean([r[2] for r in rows])), 4),
                      sharpness=round(float(np.mean([r[3] for r in rows if r[3] is not None])), 5), n=len(rows))
    return res, kept


def build_pseudo(improver, rendered, ctx, rnd, out_dir, keep=()):
    """run the Improver on the training probes; write pseudo.npz (K, T, rgb, w) and seeds.npz.
    -> (stats, {name: probe} for the names in keep)"""
    Ks, Ts, rgbs, ws, seeds, stats, kept = [], [], [], [], [], [], {}
    for q in rendered:
        r = improver.improve(q, ctx)
        w = np.clip(r["conf"] * (1 - q.get("cov", np.zeros_like(r["conf"]))), 0, 1)
        Ks.append(q["K"])
        Ts.append(q["T"])
        rgbs.append((np.clip(r["rgb"], 0, 1) * 255).astype(np.uint8))
        ws.append((w * 255).astype(np.uint8))
        q["improved"], q["w"] = r["rgb"], w
        if q["name"] in keep:
            kept[q["name"]] = light(q)
        if r["seeds"] is not None:
            seeds.append(r["seeds"])
        stats.append(dict(name=q["name"], w_px=int((w > 0).sum()), **r["stats"]))
    np.savez(out_dir / "pseudo.npz", K=np.stack(Ks), T=np.stack(Ts), rgb=np.stack(rgbs), w=np.stack(ws))
    n_seeds = 0
    if seeds:
        sd = {k: np.concatenate([s[k] for s in seeds]) for k in seeds[0]}
        # thin to one per 10 cm voxel
        key = np.floor(sd["xyz"] / 0.1).astype(np.int64)
        _, first = np.unique(key, axis=0, return_index=True)
        sd = {k: v[first] for k, v in sd.items()}
        n_seeds = len(sd["xyz"])
        np.savez(out_dir / "seeds.npz", xyz=sd["xyz"].astype(np.float32), rgb=sd["rgb"].astype(np.float32),
                 scale=sd["scale"].astype(np.float32), ground=sd["ground"],
                 prov=np.full(n_seeds, improver.state, np.uint8), round=np.full(n_seeds, rnd, np.uint8))
    tot = {k: int(sum(s.get(k, 0) for s in stats)) for k in ("w_px", "hole_px", "ground_photo_px", "ground_inpaint_px",
                                                             "instance_px", "backdrop_px")}
    tot.update(seeds=n_seeds, probes=len(stats), supervised_probes=int(sum(s["w_px"] > 0 for s in stats)))
    return tot, kept


def promote(npz, support, scene_dir=None, min_views=3):
    """an inferred gaussian that real views now see (>= min_views, unoccluded, valid pixel) becomes observed;
    the round's tiles / map.json are re-exported with the new codes"""
    d = dict(np.load(npz))
    if "prov" not in d:
        return 0
    m = (d["prov"] > 0) & (support >= min_views)
    if m.any():
        d["prov"] = np.where(m, 0, d["prov"]).astype(np.uint8)
        np.savez_compressed(npz, **d)
        if scene_dir and (Path(scene_dir) / "map.json").exists():
            from pipeline.lite.splat_fit import export_scene
            mj = json.loads((Path(scene_dir) / "map.json").read_text())
            t0 = min(t["t_min"] for t in mj["tiles"])
            t1 = max(t["t_max"] for t in mj["tiles"])
            shutil.rmtree(Path(scene_dir) / "tiles")
            export_scene({k: v for k, v in d.items() if k != "origin"}, scene_dir, t0, t1, mj["t_end"])
    return int(m.sum())


def real_eval(root, npz, t0, t1, sky, label):
    from pipeline.lite.splat_eval import evaluate
    out = evaluate(root, npz, t0, t1, sky=sky, label=label)
    return dict(all_v2=out.get("all_v2"), all_v1=out["all"], per_lens_v2=out.get("per_lens_v2"), per_lens=out["per_lens"])


def gate(prev, new, a):
    """-> (passed, reasons). prev / new: dict(real=real_eval, probe=probe_metrics)"""
    key = "all_v2" if prev["real"].get("all_v2") else "all_v1"
    lens_key = "per_lens_v2" if prev["real"].get("per_lens_v2") else "per_lens"
    d_all = new["real"][key]["psnr_fit"] - prev["real"][key]["psnr_fit"]
    d_lens = {c: round(new["real"][lens_key][c]["psnr_fit"] - prev["real"][lens_key][c]["psnr_fit"], 3) for c in prev["real"][lens_key]}
    h0, h1 = prev["probe"]["all"]["hole_frac"], new["probe"]["all"]["hole_frac"]
    s0, s1 = prev["probe"]["all"]["sharpness"], new["probe"]["all"]["sharpness"]
    rel_hole = (h0 - h1) / max(h0, 1e-6)
    why = []
    if d_all < -a.gate_db:
        why.append(f"held-out real views {d_all:+.3f} dB < -{a.gate_db}")
    bad = {c: x for c, x in d_lens.items() if x < -a.gate_lens_db}
    if bad:
        why.append(f"lenses below -{a.gate_lens_db} dB: {bad}")
    if rel_hole <= a.gate_proxy:
        why.append(f"probe hole fraction {h0:.4f} -> {h1:.4f} ({rel_hole:+.1%}) did not improve by more than {a.gate_proxy:.0%}")
    if s1 < 0.97 * s0:
        why.append(f"probe sharpness {s0:.4f} -> {s1:.4f} (more than 3 % down)")
    return not why, dict(d_real_db=round(d_all, 3), d_lens_db=d_lens, hole=[h0, h1], rel_hole=round(rel_hole, 4),
                         sharpness=[s0, s1], reasons=why)


def run_fit(a, rnd_dir, init_npz, steps, seeds=None, pseudo=None):
    py = sys.executable
    argv = [py, "-m", "pipeline.lite.splat_fit", "--root", str(a.root), "--t0", str(a.t0), "--t1", str(a.t1),
            "--init-npz", str(init_npz), "--steps", str(steps), "--densify-from", str(steps + 1),
            "--lr-means", a.lr_means, "--work", str(rnd_dir / "work"), "--scene", str(rnd_dir / "scene"),
            "--report", str(rnd_dir / "report"), "--pseudo-w", str(a.pseudo_w), "--pseudo-frac", str(a.pseudo_frac)]
    if a.cams:
        argv += ["--cams", a.cams]
    if seeds and Path(seeds).exists():
        argv += ["--seeds", str(seeds)]
    if pseudo:
        argv += ["--pseudo", str(pseudo)]
    if a.device:
        argv += ["--device", a.device]
    log = open(rnd_dir / "fit.log", "a")
    res = int((rnd_dir / "work/checkpoint.pt").exists())
    for k in range(8):   # a swap-guard abort (exit 3) waits for a quiet machine and resumes
        ec = subprocess.call(argv + ["--resume", str(res)], stdout=log, stderr=subprocess.STDOUT, cwd=str(Path(__file__).resolve().parents[2]))
        if ec != 3:
            break
        res = 1
        wait_quiet()
    log.close()
    if ec != 0:
        raise RuntimeError(f"splat_fit failed ({ec}), see {rnd_dir / 'fit.log'}")
    return rnd_dir / "work/splats.npz"


def wait_quiet(max_s=1800):
    st = Path.home() / ".cache/resource-watchdog/status"
    t = time.time()
    while st.exists() and ("level=WARN" in st.read_text() or "level=CRIT" in st.read_text()) and time.time() - t < max_s:
        time.sleep(30)


# ------------------------------------------------------------------ sheets
def label(img, text):
    im = (np.clip(img, 0, 1) * 255).astype(np.uint8)[..., ::-1].copy()
    cv2.putText(im, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
    cv2.putText(im, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
    return im


def sheets(report, tag, before, improved, after, tint, picks):
    """loop-<tag>-probes.png: per picked probe, round-0 render | improved pseudo-view (weight overlay) | after |
    provenance tint (amber predicted, magenta generated). Black = nothing rendered (a hole)."""
    rows = []
    for name in picks:
        b = next((q for q in before if q["name"] == name), None)
        i = next((q for q in improved if q["name"] == name), None)
        f = next((q for q in after if q["name"] == name), None)
        t = next((q for q in tint if q["name"] == name), None)
        if b is None or f is None:
            continue
        hb = ((b["alpha"] < 0.5) & b["ground_hit"]).mean() / max(b["ground_hit"].mean(), 1e-6)
        hf = ((f["alpha"] < 0.5) & f["ground_hit"]).mean() / max(f["ground_hit"].mean(), 1e-6)
        tiles = [label(b["rgb"], f"before  {name}  holes {hb:.1%}")]
        if i is not None and "improved" in i:
            ov = i["improved"].copy()
            ov = ov * (1 - 0.35 * (i["w"] > 0)[..., None]) + 0.35 * (i["w"] > 0)[..., None] * np.float32([0, 1, 1])
            tiles.append(label(ov, "improved pseudo-view (cyan: supervised)"))
        tiles.append(label(f["rgb"], f"after  holes {hf:.1%}"))
        if t is not None:
            tiles.append(label(t["rgb"], "?gen=1 tint: amber predicted, magenta generated"))
        rows.append(np.concatenate(tiles, 1))
    if rows:
        w = max(r.shape[1] for r in rows)
        rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows]
        save_small_png(np.concatenate(rows, 0), Path(report) / f"loop-{tag}-probes.png", max_kb=390)


# ------------------------------------------------------------------ driver
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--t0", type=float, default=20.0)
    ap.add_argument("--t1", type=float, default=30.0)
    ap.add_argument("--base", type=Path, required=True, help="the round-0 scene: a splat_fit splats.npz (summary.json beside it)")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--scene", type=Path, help="publish the accepted scene's tiles + map.json here")
    ap.add_argument("--sky", type=Path, help="sky.json of the window (splat_eval protocol v2)")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--improver", default="symmetry", choices=sorted(IMPROVERS))
    ap.add_argument("--fixer-model", default="fixer", choices=["fixer", "difix_ref"])
    ap.add_argument("--difix-timestep", type=int, default=199, help="--improver difix: 199 (Difix's training value) or 99 (gentle)")
    ap.add_argument("--difix-refs", type=int, default=2, help="--improver difix: references per probe (2 = agreement mask)")
    ap.add_argument("--instances", type=Path, help="semantics/instances.json (INSTANCES.md) for symmetry completion")
    ap.add_argument("--instances-poses", type=Path, help="ego.npz the instances were built with (if not --root's)")
    ap.add_argument("--steps", type=int, default=2000, help="re-fit steps per round (warm start, no densification)")
    ap.add_argument("--lr-means", default="0.0004,0.00004")
    ap.add_argument("--pseudo-w", type=float, default=0.3)
    ap.add_argument("--pseudo-frac", type=float, default=0.2)
    ap.add_argument("--probe-every", type=float, default=10.0)
    ap.add_argument("--gate-db", type=float, default=0.05)
    ap.add_argument("--gate-lens-db", type=float, default=0.15)
    ap.add_argument("--gate-ref", default="previous", choices=["previous", "control"],
                    help="what a round is gated against: the previous accepted scene, or a control re-fit of the same "
                         "steps without pseudo-views (costs a second fit per round)")
    ap.add_argument("--gate-proxy", type=float, default=0.0, help="gate: relative probe-hole reduction a round must exceed")
    ap.add_argument("--min-gain", type=float, default=0.05, help="stop after an accepted round that reduced the probe holes "
                    "by less than this (relative) and gained < 0.02 dB on the real views")
    ap.add_argument("--real-every", type=int, default=2, help="every k-th training view for support / re-projection")
    ap.add_argument("--cams", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--report", type=Path, default=Path(__file__).with_name("report"))
    ap.add_argument("--tag", default="hf5min")
    ap.add_argument("--sheet-probes", default="lane+3.00@50,chase@100,orbit+150@150,back-2.00@100")
    a = ap.parse_args(argv)
    a.root, a.work = a.root.resolve(), a.work.resolve()
    a.work.mkdir(parents=True, exist_ok=True)
    T0 = time.time()
    dev = a.device or "mps"
    traj = Trajectory(a.root / "poses/ego.npz")
    _, P, _ = path_samples(traj, a.t0 - 2, a.t1 + 2, 0.05)
    ground_z, path_xy = float(np.median(P[:, 2])), P[:, :2]
    probes = probe_poses(traj, a.t0, a.t1, a.probe_every)
    eprobes = eval_probe_poses(traj, a.t0, a.t1, a.probe_every)
    if a.improver == "fixer":
        improver = FixerImprover(a.fixer_model)          # refuses without CUDA (clear message)
    elif a.improver == "difix":
        improver = DifixImprover(timestep=a.difix_timestep, n_refs=a.difix_refs)   # Mac tier (MACGEN.md)
    elif a.improver == "symmetry":
        inst = None
        if a.instances:
            old = Trajectory(a.instances_poses) if a.instances_poses else traj
            inst = load_instance_points(a.instances, traj, old, a.t0, a.t1)
        improver = SymmetryImprover(instances=inst)
        print(f"symmetry improver: {0 if inst is None else len(inst['xyz'])} predicted instance points", flush=True)
    else:
        improver = NullImprover()
    log = dict(root=str(a.root), window=[a.t0, a.t1], improver=improver.name, base=str(a.base), probes=len(probes),
               eval_probes=len(eprobes), options={k: str(v) for k, v in vars(a).items()}, rounds=[])
    # round 0
    t = time.time()
    real = RealViews(a.root, a.t0, a.t1, a.base.parent / "summary.json", every=a.real_every)
    cur = dict(npz=a.base, scene=Scene(a.base, dev))
    real.refresh(cur["scene"])
    r0 = a.work / "round0.json"      # resumable: the base scene's scores are computed once
    if r0.exists():
        log["round0"] = json.loads(r0.read_text())
        cur["probe"], cur["real"] = log["round0"]["probe"], log["round0"]["real"]
    else:
        cur["probe"], _ = probe_metrics(render_probes(cur["scene"], eprobes, ground_z, path_xy))
        cur["real"] = real_eval(a.root, a.base, a.t0, a.t1, a.sky, "round0")
        log["round0"] = dict(real=cur["real"], probe=cur["probe"], seconds=round(time.time() - t),
                             support=dict(mean=float(cur["scene"].support.mean()), zero=float((cur["scene"].support == 0).mean())))
        atomic_write_json(r0, log["round0"], indent=1)
    print("round 0:", json.dumps(dict(real=cur["real"]["all_v2"] or cur["real"]["all_v1"], probe=cur["probe"]["all"])), flush=True)
    atomic_write_json(a.work / "loop.json", log, indent=1)
    picks = a.sheet_probes.split(",")
    pick_poses = [p for p in probes if p["name"] in picks]
    for rnd in range(1, a.rounds + 1):
        wait_quiet()
        t = time.time()
        rd = a.work / f"round{rnd}"
        rd.mkdir(parents=True, exist_ok=True)
        ctx = SimpleNamespace(real=real, scene=cur["scene"], round=rnd)
        if (rd / "improve.json").exists() and (rd / "pseudo.npz").exists():   # resumed round: pseudo-views exist
            pst = json.loads((rd / "improve.json").read_text())
            scratch = rd / "sheet-tmp"
            scratch.mkdir(exist_ok=True)
            _, before = build_pseudo(improver, render_probes(cur["scene"], pick_poses, ground_z, path_xy, real), ctx, rnd,
                                     scratch, picks)
            shutil.rmtree(scratch)
        else:
            pst, before = build_pseudo(improver, render_probes(cur["scene"], probes, ground_z, path_xy, None if improver.name == "null" else real), ctx, rnd, rd, picks)
            pst["seconds"] = round(time.time() - t)
            if getattr(improver, "calls", 0):
                pst.update(fixer_calls=improver.calls, fixer_s=round(improver.seconds, 1), fixer_peak=improver.peak)
            atomic_write_json(rd / "improve.json", pst, indent=1)
        t_improve = pst.get("seconds", time.time() - t)
        print(f"round {rnd}: improver {improver.name}: {json.dumps(pst)} ({t_improve:.0f} s)", flush=True)
        del ctx
        if hasattr(improver, "close"):
            improver.close()      # the Difix worker's ~5 GB back before the re-fit (restarted on the next round)
        # free this process's memory while splat_fit runs (about 1.5 GB: real views, scene); re-loaded after
        cur["scene"] = None
        real = None
        import gc
        gc.collect()
        t = time.time()
        npz = run_fit(a, rd, cur["npz"], a.steps, seeds=rd / "seeds.npz", pseudo=rd / "pseudo.npz" if pst["w_px"] else None)
        t_fit = time.time() - t
        t = time.time()
        real = RealViews(a.root, a.t0, a.t1, a.base.parent / "summary.json", every=a.real_every)
        new = dict(npz=npz, scene=Scene(npz, dev))
        real.refresh(new["scene"])
        n_prom = promote(npz, new["scene"].support, rd / "scene")
        new["scene"].prov = np.load(npz)["prov"].astype(np.uint8) if "prov" in np.load(npz) else new["scene"].prov
        new["probe"], _ = probe_metrics(render_probes(new["scene"], eprobes, ground_z, path_xy))
        new["real"] = real_eval(a.root, npz, a.t0, a.t1, a.sky, f"round{rnd}")
        prov_now = new["scene"].prov
        ref, ctl = cur, None
        if a.gate_ref == "control" and improver.name != "null":
            # the same warm re-fit without pseudo-views or seeds: a re-fit alone moves the lenses by up to
            # +-0.3 dB (LOOP.md), so the improver is judged by what it adds over this control
            (rd / "control").mkdir(exist_ok=True)
            new["scene"].S.m = None
            cnpz = run_fit(a, rd / "control", cur["npz"], a.steps)
            cs = Scene(cnpz, dev)
            pr, _ = probe_metrics(render_probes(cs, eprobes, ground_z, path_xy))
            ctl = dict(npz=str(cnpz), real=real_eval(a.root, cnpz, a.t0, a.t1, a.sky, f"round{rnd}-control"), probe=pr)
            ref = ctl
            cs.S.m = None
            new["scene"] = Scene(npz, dev)
            new["scene"].prov = prov_now
        ok, g = gate(ref, new, a)
        prov = new["scene"].prov
        rec = dict(round=rnd, improver=pst, gate=g, gate_ref=a.gate_ref, control=ctl, passed=ok, real=new["real"],
                   probe=new["probe"], promoted=n_prom,
                   provenance={k: int((prov == c).sum()) for c, k in ((0, "observed"), (1, "predicted"), (2, "generated"))},
                   seconds=dict(improve=round(t_improve), fit=round(t_fit), eval=round(time.time() - t)))
        log["rounds"].append(rec)
        print(f"round {rnd}: gate {'PASS' if ok else 'FAIL'} {json.dumps(g)}", flush=True)
        # sheets: before (this round's start) | improved pseudo-view | after | provenance tint
        _, after = probe_metrics(render_probes(new["scene"], pick_poses, ground_z, path_xy), picks)
        tc = new["scene"].tint_colors()
        tint = []
        for p in pick_poses:
            rgb, _, al = new["scene"].render(p["T"], p["K"], colors=tc)
            tint.append(dict(name=p["name"], rgb=rgb, alpha=al))
        sheets(a.report, f"{a.tag}-r{rnd}", list(before.values()), list(before.values()), list(after.values()), tint, picks)
        cur["scene"] = Scene(cur["npz"], dev)
        if not ok:   # roll back: the previous scene stays the accepted one
            new["scene"].S.m = None
            real.refresh(cur["scene"])
        atomic_write_json(a.work / "loop.json", log, indent=1)
        if not ok:
            log["stopped"] = f"round {rnd} rejected by the gate (rolled back to round {rnd - 1}): " + "; ".join(g["reasons"])
            break
        cur = new
        if g["rel_hole"] < a.min_gain and g["d_real_db"] < 0.02:
            log["stopped"] = f"round {rnd} gained less than {a.min_gain:.0%}"
            break
    else:
        log["stopped"] = f"{a.rounds} rounds"
    log["accepted"] = str(cur["npz"])
    log["seconds"] = round(time.time() - T0)
    if a.scene and cur["npz"] != a.base:
        src = Path(cur["npz"]).parent.parent / "scene"
        a.scene.mkdir(parents=True, exist_ok=True)
        if (a.scene / "tiles").exists():
            shutil.rmtree(a.scene / "tiles")
        shutil.copytree(src / "tiles", a.scene / "tiles")
        shutil.copy2(src / "map.json", a.scene / "map.json")
        log["published"] = str(a.scene)
    atomic_write_json(a.work / "loop.json", log, indent=1)
    print(json.dumps({k: v for k, v in log.items() if k not in ("rounds", "round0", "options")}), flush=True)
    return log


if __name__ == "__main__":
    main()
