#!/usr/bin/env python3
"""Lite ground atlas: flat-ground inverse perspective mapping (IPM) of every camera into reality-ground v1 tiles.

    OMP_NUM_THREADS=2 nice -n 10 python -m pipeline.lite.ipm_atlas --root $RS --t0 0 --t1 60 \
        --out $RS/scene/ground [--preview pipeline/lite/report/atlas-lanes-0-60s.png]

Inputs ($RS layout, see pipeline/lite/README.md): calib/rig.json, poses/ego.npz, depth/keyframes.json, the
full-resolution keyframe JPEGs data/drive/frames/<cam>/<n>.jpg (front 2896 wide, so paint stays sharp),
masks/semantic (N1), masks/dyn and depth/<cam>/<n>.npy (all on the 724x469 grid).

Output (pipeline/groundtex/FORMAT.md, format version 1 with provenance): <out>/ground.json, tiles/<id>.webp,
prov/<id>.png, plus atlas.json (parameters, per-camera gains, timings).

Method
1. World plane. The ego poses are planar (dead-reckoned, z = 0), so the ground is the plane z = 0. Tiles are
   10.24 m squares; a tile whose texels come within 15 m (--fine-m) of the trajectory is 2 cm (512 px), others 4 cm
   (256 px). Coverage is 1 out to 40 m from the trajectory and tapers linearly to 0 at 44 m.
2. View score per texel. Every keyframe view whose camera is within 60 m of the tile is projected onto a coarse
   node grid (every 8 texels) and the Jacobian of the ground-to-image map gives the pixels per metre of ground in
   the worst direction (sigma_min): it falls with distance and with grazing angle, so it ranks "nearest and most
   top-down" in one number. score = log(sigma_min) + log(front_bonus) for the front lens. Views with fewer than
   --min-ppm pixels per metre or beyond 60 m are not used.
3. Texel validity per view: the N1 label at the pixel (nearest, on the 724x469 grid, eroded by one cell) must be
   road / sidewalk / terrain (0, 1, 9), not in a dyn mask, and the predicted depth there must not be much shorter
   than the flat-ground depth (an occluder labelled road). Sky and classes 11-18 are thus excluded.
4. Per texel the valid views are blended with weights exp((score - best) / --feather) (a soft winner-takes-all:
   at 0.15 a view with 15 % fewer pixels per metre gets weight 0.37, one with half as many 0.01), so view switches
   do not leave a hard seam while the sharpest view dominates. Each view's weight also ramps from 0.02 to 1 over
   the first 0.5 m (--edge-ramp-m) inside the region where it is valid, so mask, label and image edges blend.
5. Exposure. Before the atlas pass, colours of the best view of every camera are sampled on a coarse grid; for
   every camera pair the median log-RGB difference over shared ground gives a relative gain; a weighted least
   squares with the front fixed solves per-camera, per-channel gains, which multiply that camera's samples.
6. Pitch (optional, --refine-pitch). Braking and road grade pitch the camera against the flat-ground assumption
   and stretch the road ahead. Per front keyframe, the pitch offset that makes two lane lines 6-30 m ahead
   parallel on the ground is found by a 1-D search (see lane_pitch); the offsets are smoothed over time. Their
   median is taken as a static front-lens pitch error and applied to the front only; the time-varying rest is
   body pitch and is applied to every lens at that time.

The heights grid is the flat plane (9x9 zeros). Rolling shutter is ignored (mid-row pose).
"""
import argparse, json, math, sys, time
from collections import OrderedDict
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common import rig as crig  # noqa: E402
from pipeline.lite.common import GRID, atomic_write_bytes, atomic_write_json, lens_artefacts, save_small_png  # noqa: E402

CAMS = ["front", "back", "left_pillar", "right_pillar", "left_repeater", "right_repeater"]
TILE_M = 10.24
GUTTER = 8
COARSE = 8                       # coarse node spacing, texels
GROUND_CLASSES = (0, 1, 9)       # road, sidewalk, terrain (lane paint is road in Cityscapes)


# ----------------------------------------------------------------------------- inputs
class View:
    __slots__ = ("cam", "n", "t", "T_cam_world", "C", "fwd", "pitch")

    def __init__(self, cam, n, t, T_world_cam):
        self.cam, self.n, self.t = cam, n, t
        self.T_cam_world = np.linalg.inv(T_world_cam)
        self.C = T_world_cam[:3, 3]
        self.fwd = T_world_cam[:3, 2]
        self.pitch = 0.0


def list_views(root, cams, t0, t1):
    kf = json.loads((root / "depth/keyframes.json").read_text())["frames"]
    out = []
    for c in cams:
        for e in kf.get(c, []):   # HW3 rigs have no pillars
            tk = e.get("t_key", e["t"])
            if tk < t0 or tk > t1:
                continue
            n = e["n"]
            if not (root / f"masks/semantic/{c}/{n:06d}.png").exists():
                continue
            if not (root / f"data/drive/frames/{c}/{n:06d}.jpg").exists():
                continue
            out.append((c, n, float(e["t"])))
    return out


class Cache:
    """Small LRU for decoded images / masks."""

    def __init__(self, loader, size):
        self.loader, self.size, self.d = loader, size, OrderedDict()

    def __call__(self, key):
        if key in self.d:
            self.d.move_to_end(key)
            return self.d[key]
        v = self.loader(key)
        self.d[key] = v
        if len(self.d) > self.size:
            self.d.popitem(last=False)
        return v


def _imread(path, flags=None):
    import cv2
    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED if flags is None else flags)


def make_loaders(root, cache_images=40):
    import cv2

    def rgb(key):
        cam, n = key
        im = _imread(root / f"data/drive/frames/{cam}/{n:06d}.jpg", cv2.IMREAD_COLOR)
        return np.ascontiguousarray(im[..., ::-1])           # uint8: a front frame is 16 MB

    def rgb_small(key):
        cam, n = key
        im = _imread(root / f"data/drive/frames/{cam}/{n:06d}.jpg", cv2.IMREAD_REDUCED_COLOR_2)
        im = cv2.resize(im, GRID, interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(im[..., ::-1])

    def masks(key):
        cam, n = key
        lab = _imread(root / f"masks/semantic/{cam}/{n:06d}.png")
        ok = np.isin(lab, GROUND_CLASSES)
        dp = root / f"masks/dyn/{cam}/{n:06d}.png"
        if dp.exists():
            ok &= _imread(dp) == 0
        lb = lens_artefacts(root, cam, n)   # V14: raindrops, dirt, vignette edges are not the road
        if lb is not None:
            ok &= ~lb
        ok = cv2.erode(ok.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        zp = root / f"depth/{cam}/{n:06d}.npy"
        z = np.load(zp).astype(np.float32) if zp.exists() else np.zeros(lab.shape, np.float32)
        return ok, z

    def paint(key):
        """Vistas lane-paint mask (masks/paint, 0/255 on the depth grid) as float 0..1, or None for a view
        perceive did not write one for (SegFormer runs, skipped side keyframes): such a view says nothing about paint."""
        cam, n = key
        pm = _imread(root / f"masks/paint/{cam}/{n:06d}.png")
        return None if pm is None else (pm > 0).astype(np.float32)

    return Cache(rgb, cache_images), Cache(rgb_small, 120), Cache(masks, 120), Cache(paint, 120)


_MAP = None   # (fn, shrink) for forked workers of ordered_map


def _map_worker(item):
    fn, shrink = _MAP
    if shrink is not None:        # first call in this worker: smaller image caches (speed only, never pixels)
        shrink()
        globals()["_MAP"] = (fn, None)
    return fn(item)


def fork_init():
    """Forked worker set-up: OpenCV's thread pool (GCD on macOS) does not survive fork() (segfaults in cv2 calls
    in the child), so the child runs OpenCV single-threaded (the parallelism is the processes)."""
    import cv2
    cv2.setNumThreads(1)


def default_workers():
    """Worker processes for the per-tile / per-frame loops: $RS_ATLAS_WORKERS, else 2 (each has its own image
    caches, ~0.5 GB at the defaults; with OMP_NUM_THREADS=2 the stage stays within 4 math threads)."""
    import os
    return max(1, int(os.environ.get("RS_ATLAS_WORKERS", "2")))


def ordered_map(fn, items, workers, shrink=None, chunks_per_worker=6, log=print):
    """PERF: [fn(x) for x in items] on `workers` forked processes (fn may be a closure: fork copies it), results
    in input order. Contiguous chunks keep each worker on a stretch of the path (image cache locality). Every
    caller merges the results in that order, so the output is bit-identical to the serial loop
    (docs/PERFORMANCE.md M11). Generator: results stream as they complete, in order. If a worker dies (e.g. a
    native-library crash after fork), the remaining items run serially in this process (same results)."""
    items = list(items)
    workers = max(1, min(workers, len(items) // 4 or 1))
    if workers == 1:
        for x in items:
            yield fn(x)
        return
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures.process import BrokenProcessPool
    global _MAP
    _MAP = (fn, shrink)
    done = 0
    ex = ProcessPoolExecutor(workers, mp_context=mp.get_context("fork"), initializer=fork_init)
    try:
        for r in ex.map(_map_worker, items, chunksize=max(1, len(items) // (workers * chunks_per_worker))):
            done += 1
            yield r
    except BrokenProcessPool:
        log(f"ordered_map: a worker died after {done}/{len(items)} items; finishing serially")
        for x in items[done:]:
            yield fn(x)
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
        _MAP = None


# ----------------------------------------------------------------------------- geometry
def path_points(traj, t0, t1, step=0.25):
    ts = np.arange(t0, t1 + 1e-9, 0.02)
    P = traj.T_world_ego(ts)[:, :2, 3]
    keep = [0]
    for i in range(1, len(P)):
        if np.hypot(*(P[i] - P[keep[-1]])) >= step:
            keep.append(i)
    return P[keep], ts[keep]


def project_nodes(cam, view, Xw):
    """Xw (...,3) world -> uv (...,2), valid (...), z-depth (...)."""
    T = view.T_cam_world
    Xc = Xw @ T[:3, :3].T + T[:3, 3]
    uv, ok = cam.project(Xc)
    return uv, ok & (Xc[..., 2] > 0.3), Xc[..., 2], np.linalg.norm(Xc, axis=-1)


def interp_matrix(N, c, K):
    """(N, K) bilinear weights: texel i sits at coarse coordinate i / c."""
    u = np.arange(N) / c
    k0 = np.minimum(np.floor(u).astype(int), K - 2)
    f = u - k0
    A = np.zeros((N, K), np.float32)
    A[np.arange(N), k0] = 1 - f
    A[np.arange(N), k0 + 1] = f
    return A


def upsample(A, coarse):
    """coarse (K,K[,C]) -> (N,N[,C]) with separable bilinear weights."""
    if coarse.ndim == 2:
        return A @ coarse @ A.T
    return np.stack([A @ coarse[..., i] @ A.T for i in range(coarse.shape[-1])], -1)


def sigma_min(uv, h):
    """Smallest singular value of d uv / d (x, y) on a node grid with spacing h metres."""
    du_dx = np.gradient(uv[..., 0], h, axis=1)
    dv_dx = np.gradient(uv[..., 1], h, axis=1)
    du_dy = np.gradient(uv[..., 0], h, axis=0)
    dv_dy = np.gradient(uv[..., 1], h, axis=0)
    a, b, c, d = du_dx, du_dy, dv_dx, dv_dy
    s1 = a * a + b * b + c * c + d * d
    det = a * d - b * c
    disc = np.sqrt(np.maximum(s1 * s1 - 4 * det * det, 0))
    return np.sqrt(np.maximum((s1 - disc) / 2, 0))


# ----------------------------------------------------------------------------- atlas
class Atlas:
    def __init__(self, root, t0, t1, cams=CAMS, fine_m=15.0, band_m=40.0, taper_m=4.0, max_view_m=60.0,
                 min_ppm=3.0, front_bonus=1.5, feather=0.15, edge_ramp_m=0.5, cache_images=40, pitch=None, log=print,
                 deband=True, tau_low=0.35, blend_k=16, hf_sigma_m=0.2, border_frac=0.06, owner_dir=None, vignette=True,
                 select="score", exposure_s=None, hf_top=0, paint_sharp=False, exclude_held=0, top=True,
                 workers=None):
        self.root = Path(root)
        self.rig = crig.load_rig(self.root / "calib/rig.json")
        self.traj = crig.Trajectory(self.root / "poses/ego.npz")
        self.t0, self.t1 = t0, t1
        self.fine_m, self.band_m, self.taper_m = fine_m, band_m, taper_m
        self.max_view_m, self.min_ppm = max_view_m, min_ppm
        # V9 select="quality": the view score is the measured effective ground resolution q (pipeline/lite/quality.py)
        # instead of log(pixels per metre) + a front bonus
        self.select = select
        if select == "quality":
            front_bonus = 1.0
        self.bonus = {c: (math.log(front_bonus) if c == "front" else 0.0) for c in cams}
        self.feather = feather
        self.edge_ramp_m = edge_ramp_m
        self.log = log
        self.pitch = pitch or {}           # (cam, n) -> pitch offset (rad)
        self.views = []
        held = set()
        if exclude_held:      # evaluation: leave splat_eval's held-out keyframes out of the atlas (road_eval scores them)
            from pipeline.lite.splat_eval import held_views
            held = {(v["cam"], v["n"]) for v in held_views(self.root, t0, t1, exclude_held)}
        self.exclude_held = exclude_held
        for c, n, t in list_views(self.root, cams, t0, t1):
            if (c, n) in held:
                continue
            Twc = crig.T_world_cam(self.rig[c], t, trajectory=self.traj)
            dp = self.pitch.get((c, n), 0.0)
            if dp:
                Twc = apply_pitch(self.traj, t, Twc, dp)
            self.views.append(View(c, n, t, Twc))
        self.C = np.array([v.C[:2] for v in self.views])
        self.path, self.path_t = path_points(self.traj, t0, t1)
        from scipy.spatial import cKDTree
        self.ptree = cKDTree(self.path)
        self.vtree = cKDTree(self.C)
        self.img, self.img_small, self.masks, self.paintm = make_loaders(self.root, cache_images)
        self.gain = {c: np.ones(3, np.float32) for c in cams}
        # V6 de-banding (deband=False restores the V5 atlas: per-camera gains, soft winner-takes-all on one score)
        self.deband, self.tau_low, self.blend_k = deband, tau_low, blend_k
        self.hf_sigma_m, self.border_frac = hf_sigma_m, border_frac
        self.vignette = vignette
        self.fgain = {}                       # (cam, n) -> log gain per channel (frame exposure)
        self.vig = {c: np.zeros((3, 2), np.float32) for c in cams}   # log gain = c1 r^2 + c2 r^4 per channel
        self.owner_dir = Path(owner_dir) if owner_dir else None
        self.hf_top, self.paint_sharp = hf_top, paint_sharp
        # TOP (seams seen from above): validity-aware view ranking, tile-border-free edge ramps, seam levelling pass
        self.top = self.valid_rank = top
        self.rank_k = 8         # TOP: views per texel in the blend (by per-texel rank, so every tile blends the same set)
        if select == "quality":
            from pipeline.lite import quality as Q
            self.sig = Q.lens_sigmas(self.root, self.rig, log=log)
            self.exposure_s = Q.EXPOSURE_S if exposure_s is None else exposure_s
            self._mot = {}
        self.fit_info = {}
        self.workers = default_workers() if workers is None else workers
        log(f"{len(self.views)} views ({', '.join(f'{c} {sum(v.cam == c for v in self.views)}' for c in cams)}), "
            f"path {np.linalg.norm(np.diff(self.path, axis=0), axis=1).sum():.0f} m")

    # --- tiles
    def tile_list(self):
        R = self.band_m + self.taper_m
        lo = np.floor((self.path.min(0) - R) / TILE_M).astype(int)
        hi = np.floor((self.path.max(0) + R) / TILE_M).astype(int)
        tiles = []
        for ty in range(lo[1], hi[1] + 1):
            for tx in range(lo[0], hi[0] + 1):
                x0, y0 = tx * TILE_M, ty * TILE_M
                g = np.stack(np.meshgrid(x0 + np.linspace(0, TILE_M, 9), y0 + np.linspace(0, TILE_M, 9)), -1)
                d, i = self.ptree.query(g.reshape(-1, 2))
                if d.min() > R:
                    continue
                fine = d.min() <= self.fine_m + 0.5 * TILE_M / 8
                tiles.append((tx, ty, fine, int(i[d.argmin()])))
        tiles.sort(key=lambda a: a[3])            # along the path: image cache locality
        return tiles

    def tile_geom(self, tx, ty, ts):
        p = int(round(TILE_M / ts))
        gut = getattr(self, "_gut", GUTTER)        # TOP renders with a wider margin, cropped to GUTTER on output
        N = p + 2 * gut
        K = (N - 1) // COARSE + 2
        x0, y0 = tx * TILE_M, ty * TILE_M
        kc = np.arange(K) * COARSE                 # node k at texel coordinate k*COARSE
        xs = x0 + ts * (kc + 0.5 - gut)
        ys = y0 + ts * (kc + 0.5 - gut)
        X, Y = np.meshgrid(xs, ys)
        Xw = np.stack([X, Y, np.zeros_like(X)], -1)
        return p, N, K, Xw, COARSE * ts

    def candidates(self, Xw):
        ctr = Xw[..., :2].reshape(-1, 2).mean(0)
        half = np.ptp(Xw[..., 0]) * 0.71
        return self.vtree.query_ball_point(ctr, self.max_view_m + half)

    def coarse_scores(self, Xw, h, idx, select=None):
        """select: override the view score (the exposure fits use "score": colour pairs need every lens, also the
        ones quality mode would rank low, e.g. a lens with a doubtful clock)."""
        select = select or self.select
        out = []
        for i in idx:
            v = self.views[i]
            cam = self.rig[v.cam]
            uv, ok, z, rng = project_nodes(cam, v, Xw)
            if not ok.any():
                continue
            ppm = sigma_min(uv, h)
            if select == "quality":
                from pipeline.lite import quality as Q
                va, vb = self._motion_views(i)
                uva = project_nodes(cam, va, Xw)[0]
                uvb = project_nodes(cam, vb, Xw)[0]
                s = Q.ground_quality(cam, uv, uva, uvb, Xw, v.C, h, self.sig[v.cam], self.exposure_s)
            else:
                s = np.log(np.maximum(ppm, 1e-6)) + self.bonus[v.cam]
            ok &= (ppm >= self.min_ppm) & (rng <= self.max_view_m)
            if not ok.any():
                continue
            out.append((i, uv, np.where(ok, s, -np.inf), z))
        return out

    def good_thr(self, cam, min_ppm):
        """Score a view must reach at a node to enter the exposure fits (they always rank by pixels per metre)."""
        return math.log(min_ppm) + self.bonus[cam]

    def _motion_views(self, i):
        """The view's camera at -/+ half the exposure time (same pitch offset): motion blur of q."""
        if i not in self._mot:
            v = self.views[i]
            out = []
            for dt in (-self.exposure_s / 2, self.exposure_s / 2):
                Twc = crig.T_world_cam(self.rig[v.cam], v.t + dt, trajectory=self.traj)
                dp = self.pitch.get((v.cam, v.n), 0.0)
                if dp:
                    Twc = apply_pitch(self.traj, v.t + dt, Twc, dp)
                out.append(View(v.cam, v.n, v.t + dt, Twc))
            self._mot[i] = tuple(out)
        return self._mot[i]

    def sample_valid(self, v, uv, z_exp):
        """Per-texel validity of view v at image positions uv (on its native image)."""
        cam = self.rig[v.cam]
        okm, zmap = self.masks((v.cam, v.n))
        H, W = okm.shape
        gi = np.clip((uv[..., 1] * H / cam.height).astype(np.int32), 0, H - 1)
        gj = np.clip((uv[..., 0] * W / cam.width).astype(np.int32), 0, W - 1)
        ok = okm[gi, gj]
        zd = zmap[gi, gj]
        ok &= ~((zd > 0) & (zd < 0.85 * z_exp - 0.3))
        return ok

    def calibrate_exposure(self, tiles, every=3, min_ppm=6.0):
        """Per-camera per-channel gains from shared ground (front fixed)."""
        import cv2
        t_start = time.time()
        cams = list(self.gain)
        ci = {c: k for k, c in enumerate(cams)}
        pairs = {}

        def tile_pairs(tile):
            tx, ty, fine, _ = tile
            ts = 0.04
            p, N, K, Xw, h = self.tile_geom(tx, ty, ts)
            cs = self.coarse_scores(Xw, h, self.candidates(Xw), select="score")
            best = {}
            for i, uv, s, z in cs:
                v = self.views[i]
                s = np.where(s >= self.good_thr(v.cam, min_ppm), s, -np.inf)
                if not np.isfinite(s).any():
                    continue
                ok = self.sample_valid(v, uv, z) & np.isfinite(s)
                if not ok.any():
                    continue
                cam = self.rig[v.cam]
                im = self.img_small((v.cam, v.n))
                g = uv * np.array([GRID[0] / cam.width, GRID[1] / cam.height]) - 0.5
                col = cv2.remap(im, g[..., 0].astype(np.float32), g[..., 1].astype(np.float32),
                                cv2.INTER_LINEAR).astype(np.float32)
                b = best.get(v.cam)
                if b is None:
                    b = best[v.cam] = [np.full(s.shape, -np.inf), np.zeros(s.shape + (3,), np.float32)]
                upd = ok & (s > b[0])
                b[0][upd] = s[upd]
                b[1][upd] = col[upd]
            names = list(best)
            out = []
            for a in range(len(names)):
                for bb in range(a + 1, len(names)):
                    A, B = best[names[a]], best[names[bb]]
                    m = np.isfinite(A[0]) & np.isfinite(B[0])
                    m &= (A[1].min(-1) > 8) & (A[1].max(-1) < 245) & (B[1].min(-1) > 8) & (B[1].max(-1) < 245)
                    if m.sum() < 4:
                        continue
                    out.append(((names[a], names[bb]), np.log(A[1][m]) - np.log(B[1][m])))
            return out

        # serial on purpose: neighbouring tiles share most views, so one process with a warm image cache beats
        # workers that each reload them (measured: 7 s serial vs 35 s with 2 workers on hf5min 20-25 s)
        for res in map(tile_pairs, tiles[::every]):
            for key, d in res:
                pairs.setdefault(key, []).append(d)
        rows, rhs, wts, stats = [], [], [], {}
        for (a, b), ds in pairs.items():
            d = np.concatenate(ds)
            if len(d) < 50:
                continue
            med = np.median(d, 0)
            stats[f"{a}-{b}"] = {"n": int(len(d)), "dlog": [round(float(x), 3) for x in med]}
            r = np.zeros(len(cams))
            r[ci[a]], r[ci[b]] = 1, -1            # G_a - G_b = -(log c_a - log c_b)
            rows.append(r)
            rhs.append(-med)
            wts.append(math.sqrt(len(d)))
        r = np.zeros(len(cams))
        r[ci["front"]] = 1
        rows.append(r)
        rhs.append(np.zeros(3))
        wts.append(1e3)
        A = np.array(rows) * np.array(wts)[:, None]
        Y = np.array(rhs) * np.array(wts)[:, None]
        G, *_ = np.linalg.lstsq(A, Y, rcond=None)
        for c in cams:
            seen = any(c in k for k in pairs)
            self.gain[c] = np.exp(G[ci[c]]).astype(np.float32) if seen else np.ones(3, np.float32)
        self.log(f"exposure gains ({time.time() - t_start:.0f} s): " +
                 ", ".join(f"{c} {np.round(self.gain[c], 3).tolist()}" for c in cams))
        return stats

    def render_tile(self, tx, ty, fine):
        if not self.top:
            return self._render_tile(tx, ty, fine)
        # TOP: render with a margin wide enough for the 0.2 m low-pass (3 sigma) and the edge ramps, then crop to the
        # format's 8-texel gutter: near a tile border the blur then sees the real neighbouring ground instead of a
        # reflection of the gutter, so both tiles low-pass the same colours at their shared border
        extra = 24
        self._gut = GUTTER + extra
        try:
            r = self._render_tile(tx, ty, fine)
        finally:
            del self._gut
        if r is None:
            return None
        c = slice(extra, -extra)
        p, ts, rgb8, a8, prov, sc, paint8 = r
        self._last_owner = self._last_owner[c, c]
        return p, ts, rgb8[c, c], a8[c, c], prov[c, c], sc, None if paint8 is None else paint8[c, c]

    def _render_tile(self, tx, ty, fine):
        import cv2
        ts = 0.02 if fine else 0.04
        p, N, K, Xw, h = self.tile_geom(tx, ty, ts)
        A = interp_matrix(N, COARSE, K)
        # texel world positions and distance to the path -> coverage
        dnode, _ = self.ptree.query(Xw[..., :2].reshape(-1, 2))
        dist = upsample(A, dnode.reshape(K, K).astype(np.float32))
        cover = np.clip((self.band_m + self.taper_m - dist) / self.taper_m, 0, 1)
        if not (cover > 0).any():
            return None
        cs = self.coarse_scores(Xw, h, self.candidates(Xw))
        if not cs:
            return None
        # keep views that rank in the top 6 at some node
        S = np.stack([c[2] for c in cs])
        if self.valid_rank:
            # TOP: rank only views that can actually texture the node (ground label, not a mover, not occluded at
            # the node). Without this, a node's top 6 could all be views whose masks reject it (the ego body under
            # the path, a stopped car's dozens of identical frames all blocked by the same lead car): the texel had
            # no source although lower-ranked views saw it, leaving tile-shaped holes and steps at tile borders
            # where a neighbouring tile happened to keep other views.
            for k, (i, uv, s, z) in enumerate(cs):
                fin = np.isfinite(s)
                if fin.any():
                    ok = self.sample_valid(self.views[i], np.where(fin[..., None], uv, 0), z)
                    # a node also counts when a neighbour is valid (the fine mask is tested per texel later)
                    ok = ndimage.maximum_filter(ok, 3)
                    S[k] = np.where(fin & ok, S[k], -np.inf)
        order = np.argsort(-S, axis=0)[:self.rank_k if self.valid_rank else 6]
        top = np.take_along_axis(S, order, 0) > -np.inf
        keep = np.unique(order[top])
        if self.valid_rank:
            # blend_k cut: views that are best-ranked somewhere first (then by score), so a view that is the only
            # valid source at a few nodes is not dropped for one that scores higher where others cover anyway
            best_rank = np.full(len(cs), 99)
            for r in range(order.shape[0]):
                np.minimum.at(best_rank, order[r][top[r]], r)
            keep = sorted(keep, key=lambda k: (best_rank[k], -np.max(S[k])))
            cs = [cs[k] for k in keep]
        else:
            cs = [cs[k] for k in keep]
            cs.sort(key=lambda c: -np.max(c[2]))
        tau = max(self.feather, 1e-3)
        if self.deband:
            tau = min(tau, 0.07)          # sharp (paint / texture) weights are tighter than the V5 blend
            return self._render_deband(cs, A, N, p, ts, cover, tau)
        # online softmax over the valid views: weight exp((s - s_max) / feather)
        s1 = np.full((N, N), -np.inf, np.float32)
        acc = np.zeros((N, N, 3), np.float32)
        wsum = np.zeros((N, N), np.float32)
        pacc = np.zeros((N, N), np.float32)      # Vistas paint votes, weighted like the colour (views with a paint mask only)
        pw = np.zeros((N, N), np.float32)
        live = cover > 0
        own = np.full((N, N), -1, np.int32)
        for i, uv, s, z in cs:
            v = self.views[i]
            fin = np.isfinite(s)
            okf = upsample(A, fin.astype(np.float32)) > 0.999
            sf = upsample(A, np.where(fin, s, 0).astype(np.float32))
            m = okf & live & (sf > s1 - 5 * tau)
            if not m.any():
                continue
            uvf = upsample(A, np.where(fin[..., None], uv, 0).astype(np.float32))
            zf = upsample(A, np.where(fin, z, 0).astype(np.float32))
            m &= self.sample_valid(v, uvf, zf)
            if not m.any():
                continue
            im = self.img((v.cam, v.n))
            col = cv2.remap(im, uvf[..., 0] - 0.5, uvf[..., 1] - 0.5, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE).astype(np.float32) * self.gain[v.cam]
            new_max = m & (sf > s1)
            r = np.where(new_max & np.isfinite(s1), np.exp((s1 - sf) / tau), 1.0).astype(np.float32)
            r = np.where(new_max & ~np.isfinite(s1), 0.0, r)
            acc *= r[..., None]
            wsum *= r
            pacc *= r
            pw *= r
            s1 = np.where(new_max, sf, s1)
            own[new_max] = i
            # feather each view's contribution towards the edge of its valid region (image / mask / label edges)
            ramp = cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
            ramp = np.clip(ramp * ts / self.edge_ramp_m, 0.02, 1.0)
            w = np.where(m, np.exp((sf - s1) / tau) * ramp, 0).astype(np.float32)
            acc += w[..., None] * col
            wsum += w
            pm = self.paintm((v.cam, v.n))
            if pm is not None:
                cam = self.rig[v.cam]
                ph, pwid = pm.shape
                g = uvf * np.array([pwid / cam.width, ph / cam.height], np.float32) - 0.5
                pacc += w * cv2.remap(pm, g[..., 0], g[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                pw += w
        have = wsum > 0
        rgb = acc / np.maximum(wsum, 1e-12)[..., None]
        alpha = np.where(have, cover, 0)
        a8 = np.round(alpha * 255).astype(np.uint8)
        rgb8 = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
        rgb8[a8 == 0] = 0
        prov = np.where(a8 > 0, 255, 0).astype(np.uint8)
        # paint channel: 0..255 share of the weighted views that saw Vistas lane paint here; None when no view
        # had a paint mask (lanes.py then does not gate this tile)
        paint8 = (np.round(np.clip(pacc / np.maximum(pw, 1e-12), 0, 1) * 255).astype(np.uint8)
                  if (pw > 0).any() else None)
        if paint8 is not None:
            paint8[pw <= 0] = 0
        # raster row 0 = south: our arrays are already indexed [y, x] with y increasing north
        self._last_owner = own
        return p, ts, rgb8, a8, prov, float(np.mean(s1[have])) if have.any() else 0.0, paint8

    def _render_deband(self, cs, A, N, p, ts, cover, tau):
        import cv2
        from pipeline.lite import atlas_blend as B
        live = cover > 0
        items, paints = [], []
        # TOP: every kept view streams into a per-texel top-K blend (no 16-view cap per tile)
        stream = B.TopKBlend(N, self.rank_k, ts, self.hf_sigma_m) if self.top else None
        for i, uv, s, z in (cs if self.top else cs[:self.blend_k]):
            v = self.views[i]
            cam = self.rig[v.cam]
            fin = np.isfinite(s)
            m = (upsample(A, fin.astype(np.float32)) > 0.999) & live
            if not m.any():
                continue
            sf = upsample(A, np.where(fin, s, 0).astype(np.float32))
            if stream is not None and not (m & (sf > stream.S.min(0))).any():
                continue               # cannot enter any texel's top K: skip the image work
            uvf = upsample(A, np.where(fin[..., None], uv, 0).astype(np.float32))
            zf = upsample(A, np.where(fin, z, 0).astype(np.float32))
            m &= self.sample_valid(v, uvf, zf)
            if not m.any():
                continue
            im = self.img((v.cam, v.n))
            col = cv2.remap(im, uvf[..., 0] - 0.5, uvf[..., 1] - 0.5, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE).astype(np.float32) * B.view_gain(self, v, uvf, cam)
            # TOP: the tile border is not an edge of the view (it continues into the neighbour): pad by repetition
            ramp = cv2.distanceTransform(np.pad(m, 1, mode="edge" if self.top else "constant").astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
            ramp = np.clip(ramp * ts / self.edge_ramp_m, 0.02, 1.0)
            pm = self.paintm((v.cam, v.n))
            pmap = None
            if pm is not None:
                ph, pwid = pm.shape
                g = uvf * np.array([pwid / cam.width, ph / cam.height], np.float32) - 0.5
                pmap = cv2.remap(pm, g[..., 0], g[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            it = dict(col=col, m=m, s=sf, ramp=ramp.astype(np.float32), bf=B.border_feather(uvf, cam, self.border_frac), i=i,
                      paint=pmap)
            if stream is not None:
                stream.add(it)
                items.append(None)
            else:
                paints.append(pmap)
                items.append(it)
        if not items:
            return None
        if stream is not None:
            rgb, have, smax, owner, P = stream.finish(tau, self.tau_low, hf_top=self.hf_top, paint_sharp=self.paint_sharp)
            paint8 = None
            if P is not None:
                paint8 = np.round(np.clip(P, 0, 1) * 255).astype(np.uint8)
                paint8[P < 0] = 0
        else:
            rgb, have, smax, owner, whi = B.blend_views(items, ts, tau, self.tau_low, self.hf_sigma_m, hf_top=self.hf_top,
                                                        paint_sharp=self.paint_sharp)
            pacc = np.zeros((N, N), np.float32)
            pw = np.zeros((N, N), np.float32)
            for k, pmap in enumerate(paints):
                if pmap is not None:
                    pacc += whi[k] * pmap
                    pw += whi[k]
            paint8 = (np.round(np.clip(pacc / np.maximum(pw, 1e-12), 0, 1) * 255).astype(np.uint8) if (pw > 0).any() else None)
            if paint8 is not None:
                paint8[pw <= 0] = 0
        alpha = np.where(have, cover, 0)
        a8 = np.round(alpha * 255).astype(np.uint8)
        rgb8 = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
        rgb8[a8 == 0] = 0
        prov = np.where(a8 > 0, 255, 0).astype(np.uint8)
        self._last_owner = np.where(have, owner, -1)
        return p, ts, rgb8, a8, prov, float(np.mean(smax[have])) if have.any() else 0.0, paint8

    def _shrink_caches(self):
        # each worker keeps its own full-resolution cache (16 MB per front frame): 3/4 of the serial size each
        self.img.size = max(8, (3 * self.img.size) // 4)

    def _tile_job(self, job, out, quality, n_tiles, t_b):
        """Render, encode and write one tile; returns its ground.json record or None."""
        from PIL import Image
        import io
        k, tx, ty, fine = job
        r = self.render_tile(tx, ty, fine)
        if r is None:
            return None
        p, ts, rgb8, a8, prov, _, paint8 = r
        if not (a8 > 0).any():
            return None
        tid = f"{tx}_{ty}"
        b = io.BytesIO()
        Image.fromarray(np.dstack([rgb8, a8])).save(b, "WEBP", quality=quality, method=4, exact=True,
                                                     alpha_quality=100)
        atomic_write_bytes(out / f"tiles/{tid}.webp", b.getvalue())
        if self.top:      # lossless copy for the seam pass (atlas_seams.py reads it, then deletes raw/)
            (out / "raw").mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.dstack([rgb8, a8])).save(out / f"raw/{tid}.png", compress_level=1)
        pb = io.BytesIO()
        Image.fromarray(prov).save(pb, "PNG", optimize=True)
        atomic_write_bytes(out / f"prov/{tid}.png", pb.getvalue())
        if self.owner_dir is not None:       # diagnostics: per texel the index of the owning view (65535 = none)
            self.owner_dir.mkdir(parents=True, exist_ok=True)
            ow = np.where(self._last_owner < 0, 65535, self._last_owner).astype(np.uint16)
            Image.fromarray(ow).save(self.owner_dir / f"{tid}.png")
        if paint8 is not None:
            (out / "paint").mkdir(parents=True, exist_ok=True)
            qb = io.BytesIO()
            Image.fromarray(paint8).save(qb, "PNG", optimize=True)
            atomic_write_bytes(out / f"paint/{tid}.png", qb.getvalue())
        x0, y0 = tx * TILE_M, ty * TILE_M
        rec = {"id": tid, "bounds": [round(x0, 4), round(y0, 4), round(x0 + TILE_M, 4),
                                     round(y0 + TILE_M, 4)],
               "pixels": p, "gutter": GUTTER, "texelSize": ts, "texture": f"tiles/{tid}.webp",
               "bytes": b.tell(), "provenance": f"prov/{tid}.png", "provenanceBytes": pb.tell(),
               "grid": {"rows": 9, "cols": 9, "z": [0.0] * 81},
               **({"paint": f"paint/{tid}.png"} if paint8 is not None else {})}
        if k % 25 == 0:
            self.log(f"  tile {k + 1}/{n_tiles} {tid} {'2' if fine else '4'} cm, "
                     f"{time.time() - t_b:.0f} s")
        return rec

    def run(self, out, quality=90, limit=None):
        out = Path(out)
        (out / "tiles").mkdir(parents=True, exist_ok=True)
        (out / "prov").mkdir(parents=True, exist_ok=True)
        tiles = self.tile_list()
        self.log(f"{len(tiles)} tiles ({sum(t[2] for t in tiles)} at 2 cm)")
        t_a = time.time()
        stats = self.calibrate_exposure(tiles)
        if self.deband:
            from pipeline.lite import atlas_blend
            self.fit_info = atlas_blend.fit_exposure(self, tiles, vignette=self.vignette)
        t_b = time.time()
        recs = []
        jobs = [(k, tx, ty, fine) for k, (tx, ty, fine, _) in enumerate(tiles[:limit])]
        # PERF: tiles are independent once the exposure fits are done; workers write their own tile files and the
        # records come back in tile order, so ground.json and every tile are byte-identical to one worker
        # (two long contiguous runs per worker: each run starts with a cold image cache)
        for r in ordered_map(lambda j: self._tile_job(j, out, quality, len(tiles), t_b), jobs, self.workers,
                             shrink=self._shrink_caches, chunks_per_worker=2):
            if r is not None:
                recs.append(r)
        man = {"format": "reality-ground", "version": 1, "colour": "camera-rgb-code",
               "alpha": "straight-coverage", "mips": "viewer-generated",
               "provenance": {"codes": {"0": "unsupported", "127": "predicted", "255": "observed"}},
               "hideGroundSplats": {"layer": "ground", "opaqueAlpha": 0.98, "heightTolerance": 0.2},
               "intervals": [[self.t0, self.t1]], "tiles": recs}
        atomic_write_json(out / "ground.json", man)
        seams = None
        if self.top:
            from pipeline.lite.atlas_seams import seam_pass
            seams = seam_pass(out, quality=quality, log=self.log)
            man = json.loads((out / "ground.json").read_text())
            recs = man["tiles"]
        info = {"source": "pipeline/lite/ipm_atlas.py", "t0": self.t0, "t1": self.t1, "views": len(self.views),
                "tiles": len(recs), "tiles_2cm": sum(r["texelSize"] < 0.03 for r in recs),
                "bytes": sum(r["bytes"] for r in recs), "gains": {c: g.tolist() for c, g in self.gain.items()},
                "pairs": stats, "seams": seams, "top": self.top, "pitch_offsets": len(self.pitch), "deband": self.deband, "exclude_held": self.exclude_held, "exposure_fit": self.fit_info,
                "views_index": [[v.cam, v.n] for v in self.views] if self.owner_dir is not None else None,
                "params": {"fine_m": self.fine_m, "band_m": self.band_m, "taper_m": self.taper_m,
                           "max_view_m": self.max_view_m, "min_ppm": self.min_ppm, "feather": self.feather, "edge_ramp_m": self.edge_ramp_m,
                           "front_bonus": math.exp(self.bonus["front"]), "tau_low": self.tau_low, "blend_k": self.blend_k,
                           "hf_sigma_m": self.hf_sigma_m, "border_frac": self.border_frac, "select": self.select,
                           "hf_top": self.hf_top, "paint_sharp": self.paint_sharp,
                           **({"exposure_s": self.exposure_s, "lens_sigmas": self.sig} if self.select == "quality" else {})},
                "seconds_exposure": round(t_b - t_a, 1), "seconds_tiles": round(time.time() - t_b, 1)}
        atomic_write_json(out / "atlas.json", info, indent=1)
        self.log(f"{out}/ground.json: {len(recs)} tiles, {info['bytes'] / 1e6:.1f} MB, "
                 f"{info['seconds_tiles']:.0f} s")
        return info


# ----------------------------------------------------------------------------- pitch from lane parallelism
def apply_pitch(traj, t, T_world_cam, dpitch):
    """Rotate the camera about the ego's lateral (y) axis through the camera centre by dpitch (nose up +)."""
    Te = traj.T_world_ego(t)
    y = Te[:3, 1]
    K = np.array([[0, -y[2], y[1]], [y[2], 0, -y[0]], [-y[1], y[0], 0]])
    R = np.eye(3) + math.sin(-dpitch) * K + (1 - math.cos(-dpitch)) * K @ K   # nose up = rotate about +y by -dp
    T = T_world_cam.copy()
    T[:3, :3] = R @ T[:3, :3]
    return T


def _two_lines(P, rng, n_hyp=300, tol=0.12, min_inl=60, min_span=6.0, min_sep=2.4):
    """Two well-separated straight lines y = a x + b through ground points P (n, 2) by RANSAC; None if absent."""
    out = []
    pts = P
    for _ in range(2):
        if len(pts) < min_inl:
            return None
        i = rng.integers(0, len(pts), (n_hyp, 2))
        p, q = pts[i[:, 0]], pts[i[:, 1]]
        dx = q[:, 0] - p[:, 0]
        good = np.abs(dx) > 2.0
        if not good.any():
            return None
        a = (q[good, 1] - p[good, 1]) / dx[good]
        b = p[good, 1] - a * p[good, 0]
        if out:
            far = np.abs(b - out[0][1]) > min_sep
            a, b = a[far], b[far]
            if not len(a):
                return None
        res = np.abs(pts[None, :, 1] - (a[:, None] * pts[None, :, 0] + b[:, None]))
        cnt = (res < tol).sum(1)
        k = int(np.argmax(cnt))
        inl = res[k] < tol
        if cnt[k] < min_inl or np.ptp(pts[inl, 0]) < min_span:
            return None
        A = np.stack([pts[inl, 0], np.ones(inl.sum())], 1)
        coef, *_ = np.linalg.lstsq(A, pts[inl, 1], rcond=None)
        out.append(coef)
        pts = pts[~inl]
    return out


def lane_pitch(root, t0, t1, search_deg=1.5, step_deg=0.05, smooth_s=1.5, log=print, debug=False):
    """Per keyframe pitch offset (rad) that makes the lane lines ahead parallel on the flat ground.

    Paint is found once per front keyframe in the image (white top-hat on the half-resolution grey image, on
    pixels labelled road, 6-30 m ahead). For each candidate pitch offset the paint pixels' rays are intersected
    with the ground plane of the camera pitched by that offset, and two separated straight lines are fitted by
    RANSAC; the cost is the left line's slope minus the right line's (lines diverge ahead when the camera is
    pitched down relative to the road and converge when it is pitched up). The cost is nearly linear in the
    offset: a robust line fit over the candidates gives the root, kept when both lines were found for >= 70 % of
    the candidates and the root lies inside the search; frames in curves or without two lines give nothing. Offsets are median-smoothed over smooth_s seconds and interpolated in time to every
    lens's keyframes: the median goes to the front lens only (a static rig pitch error), the time-varying rest to
    every lens (body pitch)."""
    import cv2
    root = Path(root)
    rig = crig.load_rig(root / "calib/rig.json")
    cam = rig["front"]
    R0, pc = cam.T_ego_cam[:3, :3], cam.T_ego_cam[:3, 3]
    cands = np.radians(np.arange(-search_deg, search_deg + 1e-9, step_deg))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    views = list_views(root, ["front"], t0, t1)

    def frame_offset(view):
        c, n, t = view
        im = cv2.imread(str(root / f"data/drive/frames/front/{n:06d}.jpg"), cv2.IMREAD_REDUCED_GRAYSCALE_2)
        lab = _imread(root / f"masks/semantic/front/{n:06d}.png")
        th = cv2.morphologyEx(im, cv2.MORPH_TOPHAT, se)
        road = cv2.resize((lab == 0).astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
        road = cv2.erode(road, np.ones((5, 5), np.uint8)) > 0
        if road.sum() < 2000:
            return None
        thr = max(18.0, float(np.percentile(th[road], 98)))
        ii, jj = np.nonzero(road & (th > thr))
        if len(ii) < 200:
            return None
        if len(ii) > 6000:
            k = np.random.default_rng(n).choice(len(ii), 6000, replace=False)
            ii, jj = ii[k], jj[k]
        ray = cam.unproject(np.stack([(jj + 0.5) * 2, (ii + 0.5) * 2], -1))
        ok = np.all(np.isfinite(ray), 1)
        ray = ray[ok]
        costs = np.full(len(cands), np.nan)
        for k, dp in enumerate(cands):
            r = ray @ (_rot_y(-dp) @ R0).T
            lam = -pc[2] / np.where(r[:, 2] < -1e-6, r[:, 2], np.nan)
            X = pc[None, :2] + lam[:, None] * r[:, :2]
            m = np.isfinite(lam) & (X[:, 0] > 6) & (X[:, 0] < 30) & (np.abs(X[:, 1]) < 6)
            L = _two_lines(X[m], np.random.default_rng(k))
            if L is not None:
                (al, _), (ar, _) = sorted(L, key=lambda c: -c[1])     # left line (larger intercept) first
                costs[k] = al - ar
        if debug:
            log(f"  t {t:.2f} costs {np.round(costs[::5], 3).tolist()}")
        fin = np.isfinite(costs)
        if fin.mean() < 0.7:
            return None
        # the slope difference is close to linear in the pitch offset: robust line fit, root = offset
        x, y = cands[fin], costs[fin]
        for _ in range(2):
            A = np.stack([x, np.ones(len(x))], 1)
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            r = np.abs(y - A @ coef)
            keep = r <= max(3 * np.median(r), 0.01)
            x, y = x[keep], y[keep]
        if len(x) < 0.6 * len(cands) or coef[0] <= 0:
            return None
        off = -coef[1] / coef[0]
        if abs(off) < 0.8 * cands[-1]:
            return (t, float(off))
        return None

    # PERF: front keyframes in forked workers (every RANSAC is seeded per frame / candidate), in frame order
    rec = [r for r in ordered_map(frame_offset, views, 1 if debug else default_workers()) if r is not None]
    if not rec:
        log("lane pitch: no front keyframe with two straight lane lines")
        return {}, []
    rec = np.array(rec)
    sm = np.array([np.median(rec[np.abs(rec[:, 0] - t) <= smooth_s / 2, 1]) for t in rec[:, 0]])
    log(f"lane pitch: {len(rec)} of {len(views)} front keyframes, offset median {np.degrees(np.median(sm)):.2f} "
        f"deg, p10/p90 {np.degrees(np.percentile(sm, 10)):.2f}/{np.degrees(np.percentile(sm, 90)):.2f}")
    table = np.c_[rec, sm].tolist()
    return pitch_offsets(root, t0, t1, table), table


def pitch_offsets(root, t0, t1, table):
    """(cam, n) -> pitch offset from a lane_pitch table (rows t, raw, smoothed; pitch.json): the median is a static
    front-lens pitch error (rig), the rest is body pitch (braking, grade) shared by all lenses."""
    tab = np.asarray(table, float)
    sm = tab[:, 2]
    bias = float(np.median(sm))
    out = {}
    for c, n, t in list_views(Path(root), CAMS, t0, t1):
        dyn = float(np.interp(t, tab[:, 0], sm)) - bias
        out[(c, n)] = dyn + (bias if c == "front" else 0.0)
    return out


def _rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


# ----------------------------------------------------------------------------- previews
def preview(ground_json, lanes_json, out_png, crop=None, max_kb=400, max_dim=2400):
    """Atlas mosaic with lanes; crop = (xmin, ymin, xmax, ymax) world metres."""
    import cv2
    from pipeline.semantics import lanes as L
    mos = L.load_mosaic(ground_json)
    ln = json.loads(Path(lanes_json).read_text()) if lanes_json and Path(lanes_json).exists() else {"lines": []}
    if crop:
        c0, r0 = (np.floor(mos.to_px(np.array(crop[:2])))).astype(int)
        c1, r1 = (np.ceil(mos.to_px(np.array(crop[2:])))).astype(int)
        H, W = mos.obs.shape
        c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, W), min(r1, H)
        mos = L.Mosaic(mos.rgb[r0:r1, c0:c1], mos.obs[r0:r1, c0:c1], mos.sup[r0:r1, c0:c1],
                       mos.x0 + c0 * L.PITCH, mos.y0 + r0 * L.PITCH, mos.tiles)
    tmp = Path(out_png).with_suffix(".tmp.png")
    L.render_preview(mos, ln, tmp, max_dim=max_dim)
    img = cv2.imread(str(tmp))
    tmp.unlink()
    path, kb = save_small_png(img, out_png, max_kb=max_kb)
    print(f"preview {path} {kb:.0f} kB")


def add_v9_args(ap):
    """V9 source selection by measured quality (also used by ground3d)."""
    g = ap.add_argument_group("V9 source quality (pipeline/lite/quality.py)")
    g.add_argument("--select", default="score", choices=["score", "quality"],
                   help="score: log(px per m) + front bonus (V5/V6); quality: measured effective ground resolution")
    g.add_argument("--exposure-ms", type=float, default=None, help="assumed exposure time for motion blur (default 3)")
    g.add_argument("--hf-top", type=int, default=0, help="high frequencies from only the top N views per texel (0: all)")
    g.add_argument("--paint-sharp", action="store_true", help="on lane paint the low band uses the sharp weights too")
    g.add_argument("--v9", action="store_true", help="shorthand: --select quality --hf-top 3 --paint-sharp")
    g.add_argument("--exclude-held", type=int, default=0, help="eval: leave out splat_eval's held-out keyframes (every K-th)")
    g.add_argument("--no-top", action="store_true",
                   help="TOP seam fixes off (validity-aware ranking, border-free ramps, cross-tile levelling + hole feather)")


def v9_kwargs(a):
    if a.v9:
        a.select, a.hf_top, a.paint_sharp = "quality", a.hf_top or 3, True
    return dict(select=a.select, exposure_s=None if a.exposure_ms is None else a.exposure_ms / 1000, hf_top=a.hf_top,
                paint_sharp=a.paint_sharp, exclude_held=a.exclude_held, top=not a.no_top)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", help="ground directory (default <root>/scene/ground)")
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=60.0)
    ap.add_argument("--cams", default=",".join(CAMS))
    ap.add_argument("--fine-m", type=float, default=15.0)
    ap.add_argument("--band-m", type=float, default=40.0)
    ap.add_argument("--min-ppm", type=float, default=3.0)
    ap.add_argument("--front-bonus", type=float, default=1.5)
    ap.add_argument("--feather", type=float, default=0.15)
    ap.add_argument("--edge-ramp-m", type=float, default=0.5)
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--no-deband", action="store_true", help="V5 atlas: per-camera gains + near-hard view ownership")
    ap.add_argument("--tau-low", type=float, default=0.35, help="de-band: score scale of the low-frequency blend")
    ap.add_argument("--no-vignette", action="store_true", help="de-band: skip the radial vignetting fit")
    ap.add_argument("--blend-k", type=int, default=16, help="de-band: views blended per texel")
    ap.add_argument("--owner-dir", help="write per-texel owning-view index PNGs (diagnostics)")
    add_v9_args(ap)
    ap.add_argument("--limit", type=int, default=None, help="render only the first N tiles (along the path)")
    ap.add_argument("--refine-pitch", action="store_true", help="per-frame pitch from lane-line parallelism")
    ap.add_argument("--pitch-from", help="pitch.json of an earlier --refine-pitch run of the same window (skips the search)")
    ap.add_argument("--preview", help="atlas + lanes overlay PNG (runs pipeline.semantics.lanes first)")
    ap.add_argument("--crop", help="xmin,ymin,xmax,ymax world metres for a second, zoomed preview")
    ap.add_argument("--crop-preview")
    ap.add_argument("--preview-only", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.root)
    out = Path(a.out) if a.out else root / "scene/ground"
    lanes_out = root / "maps/semantics/lanes.json"
    if not a.preview_only:
        pitch = {}
        if a.pitch_from:     # reuse an earlier lane_pitch table (A/B runs of one window)
            table = json.loads(Path(a.pitch_from).read_text())["t_raw_smoothed_rad"]
            pitch = pitch_offsets(root, a.t0, a.t1, table)
            atomic_write_json(out / "pitch.json", {"t_raw_smoothed_rad": table})
        elif a.refine_pitch:
            pitch, table = lane_pitch(root, a.t0, a.t1)
            atomic_write_json(out / "pitch.json", {"t_raw_smoothed_rad": table})
        at = Atlas(root, a.t0, a.t1, cams=a.cams.split(","), fine_m=a.fine_m, band_m=a.band_m, min_ppm=a.min_ppm,
                   front_bonus=a.front_bonus, feather=a.feather, edge_ramp_m=a.edge_ramp_m, pitch=pitch,
                   deband=not a.no_deband, tau_low=a.tau_low, blend_k=a.blend_k, owner_dir=a.owner_dir, vignette=not a.no_vignette,
                   **v9_kwargs(a))
        at.run(out, quality=a.quality, limit=a.limit)
    if a.preview or a.crop_preview:
        from pipeline.semantics import lanes as L
        L.main(["--ground", str(out / "ground.json"), "--out", str(lanes_out)])
        if a.preview:
            preview(out / "ground.json", lanes_out, a.preview)
        if a.crop_preview and a.crop:
            preview(out / "ground.json", lanes_out, a.crop_preview, crop=[float(x) for x in a.crop.split(",")])
    return 0


if __name__ == "__main__":
    sys.exit(main())
