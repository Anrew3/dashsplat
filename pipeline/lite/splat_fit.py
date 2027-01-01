"""Lite Gaussian-splat fit on a Mac (MPS) for a short window of a drive: photometric 3DGS on our own inputs.

Inputs ($RS layout, read-only): calib/rig.json (lite rig), poses/ego.npz (dead-reckoned), depth/keyframes.json,
data/drive/frames/<cam>/<n>.jpg (keyframe JPEGs), masks/{semantic,dyn,sky}/<cam>/<n>.png and depth/<cam>/<n>.npy
on the 724x469 grid (pipeline/lite/perceive.py).

What it does
  1. Every keyframe in [t0, t1) that has masks + depth becomes a training view: the fisheye JPEG is reduced to the
     724x469 grid (INTER_AREA) and resampled to a virtual pinhole of the same optical axis (front f=915 px, side
     lenses about 520 px, rear 300 px). Loss mask = inside the lens and not bodywork, not a mover (dyn track or
     Cityscapes classes 11-18, dilated), not a lens artefact (masks/lens, V14), not sky. Sky pixels are supervised as "transparent": each step renders on
     a random background colour and sky pixels must show that colour (so nothing floats in front of the sky).
     Every 8th view of each lens is held out for PSNR.
  2. Initial gaussians: every view's metric depth back-projected (stride 3), voxel-thinned with a voxel that grows
     with distance (15 cm within 3.7 m, doubling per octave, up to 1.6 m), coloured from the photo.
  3. MetalSplat (MIT, https://github.com/tchauffi/metalsplat @ 84e8c3a, the same MPS rasteriser the original
     pipeline/stitch fitter is built on) renders and differentiates; SparseAdam, AbsGS densification, opacity
     reset, low-opacity pruning; per-lens colour gain/bias; optional per-view pose correction (a small rigid
     motion of the world about the camera centre, learned through the gaussian means).
  4. Export: floaters in the car's swept volume, gaussians below the road and tiny/huge/transparent ones are
     dropped; 50 m tiles in world coordinates as contract PLY (layer "ground" for z < 0.25 m, else "scenery")
     plus map.json in the scene folder, so the viewer's Live mode streams them over the photo ground atlas.

Guards: nice it; a monitor thread aborts (writing what it has) if swap grows by > --max-swap-gb or the resource
watchdog reports CRIT for > 120 s. Reports wall time, peak process RSS and peak MPS driver memory.
"""
import argparse, json, os, resource, subprocess, sys, threading, time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common.rig import Trajectory, load_rig, undistort_maps  # noqa: E402
from pipeline.lite.common import GRID, atomic_write_bytes, atomic_write_json, lens_artefacts, save_small_png  # noqa: E402

CAMS = ["front", "left_pillar", "right_pillar", "left_repeater", "right_repeater", "back"]
PIN_F = {"front": 915.0, "back": 300.0}  # side lenses: half their native focal length
SKY, MOVERS = 10, range(11, 19)
SKY_MIN_ELEV = -2.0  # deg: a "sky" label on a ray below this is a mislabel (wet road reflecting the overcast sky)


def ray_elevation(K, T, size=GRID):
    """(H, W) world elevation (deg) of each pinhole pixel's ray for camera-to-world T"""
    W, H = size
    ys, xs = np.mgrid[:H, :W]
    d = np.stack([(xs + 0.5 - K[0, 2]) / K[0, 0], (ys + 0.5 - K[1, 2]) / K[1, 1], np.ones((H, W))], -1) @ T[:3, :3].T
    return np.degrees(np.arctan2(d[..., 2], np.linalg.norm(d[..., :2], axis=-1)))


def sky_split(sem, ok, K, T, min_elev=SKY_MIN_ELEV):
    """(sky, bad): SegFormer sky that is plausible (ray at or above min_elev) and sky labels below it. On hf5min the
    rear camera's keyframe at 22.44 s has 161 k of its 199 k "sky" pixels on the wet road; supervised as transparent
    they carved a hole through the road layer 2-4 m behind the car (the dark blob of report/v4-chase.png). The
    mislabelled pixels are neither sky nor valid (their class is unknown)."""
    lab = (sem == SKY) & ok
    if min_elev is None or not lab.any():
        return lab, np.zeros_like(lab)
    low = lab & (ray_elevation(K, T) < min_elev)
    return lab & ~low, low


# ------------------------------------------------------------------ guards
class Monitor(threading.Thread):
    def __init__(self, max_swap_gb, every=5.0):
        super().__init__(daemon=True)
        self.max_swap = max_swap_gb * 1e9
        self.every = every
        self.swap0 = self.swap()
        self.peak_swap_growth = 0.0
        self.crit_since = None
        self.abort = None
        self.peak_rss = 0.0

    @staticmethod
    def swap():
        try:  # macOS; elsewhere (GPU pods) swap is not watched
            out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
            used = out.split("used =")[1].split()[0]
            return float(used[:-1]) * {"M": 1e6, "G": 1e9, "K": 1e3}[used[-1]]
        except Exception:
            return 0.0

    def run(self):
        st = Path.home() / ".cache/resource-watchdog/status"
        while not self.abort:
            g = self.swap() - self.swap0
            self.peak_swap_growth = max(self.peak_swap_growth, g)
            self.peak_rss = max(self.peak_rss, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6))
            if g > self.max_swap:
                self.abort = f"swap grew by {g / 1e9:.2f} GB"
            crit = st.exists() and "level=CRIT" in st.read_text()
            if crit:
                self.crit_since = self.crit_since or time.time()
                if time.time() - self.crit_since > 120:
                    self.abort = "watchdog CRIT for > 120 s"
            else:
                self.crit_since = None
            time.sleep(self.every)


class RowAdam:
    """Adam over the rows of per-view parameters that only steps the row of the view rendered this step (its own
    moment estimates and bias correction). torch.optim.Adam over the whole (n_views, k) tensor (v0) keeps moving
    every row on its stale first moment after the row's single gradient: one sample -> a full-size normalised step
    (about 30 x lr in total), whatever the gradient's size, so the pose corrections of identical views random-walk
    apart (0.1-0.3 deg on the stationary hf5min window) and the gaussians blur to their average."""

    def __init__(self, param, lr, betas=(0.9, 0.999), eps=1e-15):
        import torch
        self.p, self.lr, self.b1, self.b2, self.eps = param, lr, betas[0], betas[1], eps
        self.m, self.v = torch.zeros_like(param), torch.zeros_like(param)
        self.t = torch.zeros(len(param), device=param.device)

    def step(self, i):
        import torch
        g = self.p.grad
        if g is None:
            return
        with torch.no_grad():
            self.t[i] += 1
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g[i]
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g[i] ** 2
            tt = self.t[i][:, None] if self.t[i].ndim else self.t[i]   # i may be a row index or an index vector
            mh = self.m[i] / (1 - self.b1 ** tt)
            vh = self.v[i] / (1 - self.b2 ** tt)
            self.p[i] -= self.lr * mh / (vh.sqrt() + self.eps)
        self.p.grad = None


# ------------------------------------------------------------------ views
def pinhole(cam):
    W, H = GRID
    f = PIN_F.get(cam.name, cam.params[0] / 2)
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])


def grid_maps(cam, K):
    """maps from the virtual pinhole (724x469) into the distorted 724x469 grid image"""
    W, H = GRID
    mx, my, _ = undistort_maps(cam, K, GRID)
    ok = mx >= 0
    gx = np.where(ok, (mx + 0.5) * W / cam.width - 0.5, -1).astype(np.float32)
    gy = np.where(ok, (my + 0.5) * H / cam.height - 0.5, -1).astype(np.float32)
    return gx, gy, ok


def frame_times(root, cam):
    return {r["n"]: r["t"] for r in json.loads((root / f"data/drive/cams/{cam}.json").read_text())}


def view_pose(traj, cam, t, sync=True):
    """camera pose of a frame at its centre-row time: t_frame + the rig's clock offset (pipeline/common/rig.py
    row_time). sync=False is v0, which ignored the offset (on hf5min the back camera is 478 ms late: ~9.5 m)."""
    return traj.T_world_ego(t + ((cam.time_offset_s or 0.0) if sync else 0.0)) @ cam.T_ego_cam


def view_motion(traj, cam, t, sync=True, h=0.005):
    """(v, w): world velocity of the camera centre (m/s) and world angular velocity (rad/s) at the frame time"""
    Ta, Tb = view_pose(traj, cam, t - h, sync), view_pose(traj, cam, t + h, sync)
    w, _ = cv2.Rodrigues(Tb[:3, :3] @ Ta[:3, :3].T)
    return (Tb[:3, 3] - Ta[:3, 3]) / (2 * h), w[:, 0] / (2 * h)


def row_fraction(cam, K):
    """per pinhole pixel (469x724): its native sensor row / height - 0.5 (the rolling-shutter phase; 0 outside)"""
    _, _, row = undistort_maps(cam, K, GRID)
    return np.nan_to_num(row / cam.height - 0.5).astype(np.float32)


def rs_means(means, cam, rowfrac, dt0, read, vel, omg):
    """First-order rolling shutter (and per-lens clock offset) on the gaussians: a gaussian that projects to pinhole
    row phase s is seen at t + dt, dt = dt0 + read * s; the camera then sits at c + v dt, rotated by w dt, which is
    the same as rendering the global-shutter camera at t with the gaussian moved to x - v dt - w x (x - c) dt.
    read / dt0 (tensors, s) may carry gradients; the projection itself is detached."""
    import torch
    with torch.no_grad():
        pc = means @ cam.R_wc.T + cam.t_wc
        z = pc[:, 2].clamp_min(1e-3)
        u = (pc[:, 0] / z * cam.fx + cam.cx).long().clamp(0, rowfrac.shape[1] - 1)
        v = (pc[:, 1] / z * cam.fy + cam.cy).long().clamp(0, rowfrac.shape[0] - 1)
        s = rowfrac[v, u]
    dt = (dt0 + read * s)[:, None]
    return means - (vel + torch.linalg.cross(omg.expand_as(means), means - cam.position)) * dt


def hires_maps(cam, K, scale):
    """maps from the virtual pinhole at `scale` x the grid (K scaled, same axis) into the native JPEG, after the
    JPEG was reduced (INTER_AREA) to the width of that pinhole if it is wider (front: 2896 -> 1448)."""
    W, H = GRID[0] * scale, GRID[1] * scale
    Ks = K.copy()
    Ks[:2] *= scale
    mx, my, _ = undistort_maps(cam, Ks, (W, H))
    ok = mx >= 0
    red = min(1.0, W / cam.width)
    gx = np.where(ok, (mx + 0.5) * red - 0.5, -1).astype(np.float32)
    gy = np.where(ok, (my + 0.5) * red - 0.5, -1).astype(np.float32)
    return gx, gy, (int(round(cam.width * red)), int(round(cam.height * red)))


def load_held_list(path):
    """{cam: [n, ...]} (pipeline/lite/v10_hero.py held.json): these views are held out instead of k % holdout"""
    return {c: set(int(n) for n in ns) for c, ns in json.loads(Path(path).read_text()).items()} if path else None


def is_held(cname, n, k, holdout, held_list=None):
    return (n in held_list.get(cname, ())) if held_list is not None else (k % holdout == holdout // 2)


def load_views(root, t0, t1, holdout, cams=CAMS, hires=1, sync=True, sky_min_elev=SKY_MIN_ELEV, held_list=None, rigid=False,
               lens_mask=True):
    """hires > 1: also keep each training view's photo resampled to a pinhole of hires x the grid (K x hires; front
    1448x938 from the 2896 JPEG, side lenses at their native 1448 px) as an in-memory JPEG (q 95, 'jpg_hi').
    held_list: {cam: set(n)} of held-out views (default: every holdout-th view per lens). rigid: read
    masks/rigid/<cam>/<n>.png (the tracked rigid object, v10_hero): those pixels are valid (not movers) and 'rigid'."""
    rig = load_rig(root / "calib/rig.json")
    traj = Trajectory(root / "poses/ego.npz")
    kf = json.loads((root / "depth/keyframes.json").read_text())["frames"]
    views = []
    for cname in cams:
        cam = rig[cname]
        K = pinhole(cam)
        gx, gy, ok = grid_maps(cam, K)
        if hires > 1:
            hx, hy, red_size = hires_maps(cam, K, hires)
        ft = frame_times(root, cname)
        ents = [e for e in kf[cname] if t0 <= e["t"] < t1]
        ents = [e for e in ents if (root / f"depth/{cname}/{e['n']:06d}.npy").exists()
                and (root / f"masks/semantic/{cname}/{e['n']:06d}.png").exists()]
        for k, e in enumerate(ents):
            n = e["n"]
            img = cv2.imread(str(root / f"data/drive/frames/{cname}/{n:06d}.jpg"))
            jpg_hi = None
            held = is_held(cname, n, k, holdout, held_list)
            if hires > 1 and not held:
                src = img if red_size[0] == img.shape[1] else cv2.resize(img, red_size, interpolation=cv2.INTER_AREA)
                hi = cv2.remap(src, hx, hy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                jpg_hi = cv2.imencode(".jpg", hi, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
            img = cv2.resize(img, GRID, interpolation=cv2.INTER_AREA)
            rgb = cv2.remap(img, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[..., ::-1]
            near = lambda a: cv2.remap(a, gx, gy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)  # noqa: E731
            sem = near(cv2.imread(str(root / f"masks/semantic/{cname}/{n:06d}.png"), cv2.IMREAD_UNCHANGED))
            dyn_p = root / f"masks/dyn/{cname}/{n:06d}.png"
            dyn = near(cv2.imread(str(dyn_p), cv2.IMREAD_UNCHANGED).astype(np.float32)) > 0 if dyn_p.exists() else sem * 0 > 0
            mover = dyn | np.isin(sem, list(MOVERS))
            mover = cv2.dilate(mover.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            depth = near(np.load(root / f"depth/{cname}/{n:06d}.npy").astype(np.float32))
            t = ft.get(n, e["t"])
            T = view_pose(traj, cam, t, sync)
            sky, bad = sky_split(sem, ok, K, T, sky_min_elev)
            lens_bad = lens_artefacts(root, cname, n) if lens_mask else None
            if lens_bad is not None:   # V14: raindrops, dirt, vignette edges: neither scenery nor transparent sky
                lb = near(lens_bad.astype(np.uint8)) > 0
                sky, bad = sky & ~lb, bad | lb
            valid = ok & ~mover & ~sky & ~bad
            rmask = None
            rp = root / f"masks/rigid/{cname}/{n:06d}.png"
            if rigid and rp.exists():
                rmask = (near(cv2.imread(str(rp), cv2.IMREAD_GRAYSCALE)) > 0) & ok & ~sky
                valid = valid | rmask
            vel, omg = view_motion(traj, cam, t, sync)
            views.append(dict(cam=cname, n=n, t=t, K=K, T=T, vel=vel, omg=omg, rgb=np.ascontiguousarray(rgb), valid=valid, sky=sky,
                              depth=depth, sem=sem, held=held, jpg_hi=jpg_hi, rigid=rmask))
    return views


# ------------------------------------------------------------------ initial cloud
def init_cloud(views, stride=4, max_d=80.0, seed=0, base=0.15):
    """Distance-adaptive voxel thinning, streamed view by view (bounded memory): voxel = clip(0.04 * range from
    the observing camera, 15 cm, 1.6 m) in octaves; one point (the first seen, views in random order) per voxel."""
    rng = np.random.default_rng(seed)
    acc = dict(k=np.zeros(0, np.int64), P=np.zeros((0, 3), np.float32), C=np.zeros((0, 3), np.float32),
               V=np.zeros(0, np.float32), G=np.zeros(0, bool))

    def merge(parts):
        cat = {f: np.concatenate([acc[f]] + [q[f] for q in parts]) for f in acc}
        _, first = np.unique(cat["k"], return_index=True)
        for f in acc:
            acc[f] = cat[f][first]

    parts = []
    for vi in rng.permutation(len(views)):
        v = views[vi]
        if v["held"]:
            continue
        K, T, d = v["K"], v["T"], v["depth"]
        H, W = d.shape
        I, J = np.mgrid[stride // 2:H:stride, stride // 2:W:stride]
        dz = d[I, J]
        m = v["valid"][I, J] & (dz > 0.5) & (dz < max_d)
        if v.get("rigid") is not None:
            m &= ~v["rigid"][I, J]
        I, J, dz = I[m], J[m], dz[m]
        x = ((J + 0.5) - K[0, 2]) / K[0, 0] * dz
        y = ((I + 0.5) - K[1, 2]) / K[1, 1] * dz
        Xc = np.stack([x, y, dz], -1)
        P = (Xc @ T[:3, :3].T + T[:3, 3]).astype(np.float32)
        rng_m = np.linalg.norm(Xc, axis=1)
        lvl = np.clip(np.floor(np.log2(np.clip(0.04 * rng_m, base, 1.6) / base)), 0, 4).astype(np.int64)
        vox = (base * 2.0 ** lvl).astype(np.float32)
        q = np.floor(P / vox[:, None]).astype(np.int64) + (1 << 19)  # +-26 km at 5 cm: fits 20 bits per axis
        k = (q[:, 0] << 43) | (q[:, 1] << 23) | (q[:, 2] << 3) | lvl
        parts.append(dict(k=k, P=P, C=(v["rgb"][I, J] / 255.0).astype(np.float32), V=vox,
                          G=np.isin(v["sem"][I, J], [0, 1])))
        if len(parts) == 40:
            merge(parts)
            parts = []
    merge(parts)
    return acc["P"], acc["C"], acc["V"], acc["G"]


# ------------------------------------------------------------------ rigid object layer (V10)
def quat_yaw_mul(yaw, q):
    """(w, x, y, z) product q_z(yaw) * q for (N, 4) q and a scalar tensor yaw"""
    import torch
    c, s_ = torch.cos(yaw / 2), torch.sin(yaw / 2)
    w, x, y, z = q.unbind(-1)
    return torch.stack([c * w - s_ * z, c * x - s_ * y, c * y + s_ * x, c * z + s_ * w], -1)


def rigid_pose_at(knot_t, knot_p, t):
    """linear interpolation of the (K, 4) knots [x, y, z, yaw] at time t -> ((4,) pose, (k0, k1) rows)"""
    import torch
    K = len(knot_t)
    k = int(np.clip(np.searchsorted(knot_t, t) - 1, 0, K - 2))
    w = float(np.clip((t - knot_t[k]) / (knot_t[k + 1] - knot_t[k]), 0, 1))
    return knot_p[k] * (1 - w) + knot_p[k + 1] * w, torch.tensor([k, k + 1])


def rigid_world(means, quats, flag, pose):
    """gaussians of the rigid layer (flag) from their object frame to the world: R_z(yaw) x + p"""
    import torch
    c, s_ = torch.cos(pose[3]), torch.sin(pose[3])
    z0, o1 = torch.zeros_like(c), torch.ones_like(c)
    Rz = torch.stack([torch.stack([c, -s_, z0]), torch.stack([s_, c, z0]), torch.stack([z0, z0, o1])])
    f = flag[:, None]
    return torch.where(f, means @ Rz.T + pose[:3], means), torch.where(f, quat_yaw_mul(pose[3], quats), quats)


# ------------------------------------------------------------------ export
SH_C0 = 0.28209479177387814
PROPS = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
         "rot_0", "rot_1", "rot_2", "rot_3"]


PROV = {0: "observed", 1: "predicted", 2: "generated"}  # per-gaussian provenance (pipeline/lite/LOOP.md)


def ply_bytes(cols):
    """contract PLY; optional extra float properties `prov` (PROV code: 0 observed, 1 predicted, 2 generated) and
    `prov_round` (the loop round that added the gaussian) follow the contract fields (parsers skip unknown ones)"""
    n = len(cols["x"])
    props = PROPS + [p for p in ("prov", "prov_round") if p in cols]
    head = ("ply\nformat binary_little_endian 1.0\ncomment dashsplat lite splat fit (MetalSplat)\n"
            f"element vertex {n}\n" + "".join(f"property float {p}\n" for p in props) + "end_header\n").encode()
    body = np.stack([cols[p] for p in props], 1).astype("<f4").tobytes()
    return head + body


def export_scene(arr, out, t0, t1, t_end, tile=50.0):
    """arr: dict of numpy arrays (world coords). Writes tiles/*.ply and map.json into `out`."""
    out = Path(out)
    (out / "tiles").mkdir(parents=True, exist_ok=True)
    xyz = arr["xyz"]
    has_prov = "prov" in arr and bool(np.any(arr["prov"]))
    layer = np.where(xyz[:, 2] < 0.25, "ground", "scenery")
    tx = np.floor(xyz[:, 0] / tile).astype(int)
    ty = np.floor(xyz[:, 1] / tile).astype(int)
    tiles, total = [], 0
    for lay in ("ground", "scenery"):
        for a, b in sorted(set(zip(tx[layer == lay], ty[layer == lay]))):
            m = (layer == lay) & (tx == a) & (ty == b)
            q = arr["quat"][m]
            cols = {"x": xyz[m, 0], "y": xyz[m, 1], "z": xyz[m, 2],
                    "opacity": arr["raw_opacity"][m],
                    "scale_0": arr["log_scale"][m, 0], "scale_1": arr["log_scale"][m, 1], "scale_2": arr["log_scale"][m, 2],
                    "rot_0": q[:, 0], "rot_1": q[:, 1], "rot_2": q[:, 2], "rot_3": q[:, 3]}
            for c in range(3):
                cols[f"f_dc_{c}"] = (arr["rgb"][m, c] - 0.5) / SH_C0
            prov = None
            if has_prov:
                cols["prov"] = arr["prov"][m].astype(np.float32)
                cols["prov_round"] = arr.get("prov_round", np.zeros(len(xyz)))[m].astype(np.float32)
                prov = {PROV[k]: int((arr["prov"][m] == k).sum()) for k in PROV}
            tid = f"{'g' if lay == 'ground' else 's'}_{a}_{b}"
            data = ply_bytes(cols)
            atomic_write_bytes(out / f"tiles/{tid}.ply", data)
            total += len(data)
            bb = np.concatenate([xyz[m].min(0), xyz[m].max(0)])
            tiles.append(dict(id=tid, kind="static", layer=lay, file=f"tiles/{tid}.ply", count=int(m.sum()),
                              bbox=[round(float(v), 3) for v in bb], t_min=round(t0, 3), t_max=round(t1, 3),
                              **({"provenance": prov} if prov else {})))
    doc = dict(t_end=round(t_end, 3), tiles=tiles, sky=None, source="pipeline/lite/splat_fit.py (MetalSplat, lite tier)")
    if has_prov:
        doc["provenance"] = dict(codes={str(k): v for k, v in PROV.items()}, property="prov", round_property="prov_round",
                                 counts={PROV[k]: int((arr["prov"] == k).sum()) for k in PROV},
                                 doc="pipeline/lite/LOOP.md", viewer="?gen=1 tints predicted amber, generated magenta")
    atomic_write_json(out / "map.json", doc, indent=1)
    return len(tiles), total


# ------------------------------------------------------------------ GPU tier render adapter
def ssim_separable(pred, target, window_size=11, sigma=1.5):
    """metalsplat.losses.ssim with the separable Gaussian window: the 2-D window there is g g^T of this 1-D g,
    so a horizontal then a vertical 11-tap pass gives the same local means (float rounding apart); the five
    moment maps (x, y, x^2, y^2, xy) go through one grouped convolution. pred, target (H, W, C) -> scalar."""
    import torch
    import torch.nn.functional as F
    C = pred.shape[2]
    coords = torch.arange(window_size, device=pred.device, dtype=pred.dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    p = pred.permute(2, 0, 1)[None]
    t = target.permute(2, 0, 1)[None]
    x = torch.cat([p, t, p * p, t * t, p * t], 1)
    n, pad = x.shape[1], window_size // 2
    x = F.conv2d(x, g.view(1, 1, 1, -1).expand(n, 1, 1, window_size), padding=(0, pad), groups=n)
    x = F.conv2d(x, g.view(1, 1, -1, 1).expand(n, 1, window_size, 1), padding=(pad, 0), groups=n)
    mu_p, mu_t, pp, tt, pt = x.split(C, 1)
    mu_pp, mu_tt, mu_pt = mu_p * mu_p, mu_t * mu_t, mu_p * mu_t
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_pt + c1) * (2 * (pt - mu_pt) + c2)) / ((mu_pp + mu_tt + c1) * ((pp - mu_pp) + (tt - mu_tt) + c2))
    return m.mean()


def gsplat_render(model, camera, background=None, return_aux=False, abs_grad_accum=None, **_):
    """metalsplat.render() look-alike on gsplat (CUDA). Same Camera / model attributes, same aux fields; the
    AbsGS accumulator is filled by aux.post_backward() (gsplat keeps absgrad on meta["means2d"]).
    Conventions matched to metalsplat (checked on the pod by pipeline/cuda/session/pod/gsplat_check.py, on the Mac
    against a fake gsplat in pipeline/cuda/session/tests): `depth` is the alpha-weighted accumulated depth (gsplat
    "RGB+D"; divide by 1 - final_T to normalise, as SplatScene does), and the AbsGS signal is in pixel units like
    metalsplat's (no W/2 NDC factor, which would also weight 2x hi-res crops twice as much). Remaining difference:
    gsplat sums |dL/du| and |dL/dv| over pixels before the norm, metalsplat sums per-pixel norms (same units, the
    frozen quantile threshold absorbs the scale). Pinned gsplat==1.5.3 (pipeline/cuda/constraints-splat.txt)."""
    import torch
    from gsplat import rasterization
    dev = model.means.device
    view = torch.eye(4, device=dev)
    view[:3, :3], view[:3, 3] = camera.R_wc, camera.t_wc
    K = torch.tensor([[camera.fx, 0, camera.cx], [0, camera.fy, camera.cy], [0, 0, 1.0]], device=dev)
    img, alpha, meta = rasterization(model.means, model.quats, model.scales, model.opacities, model.colors,
                                     view[None], K[None], camera.img_width, camera.img_height, near_plane=0.2,
                                     eps2d=0.3, packed=False, absgrad=abs_grad_accum is not None,
                                     rasterize_mode="antialiased", render_mode="RGB+D",
                                     backgrounds=None if background is None else background[None])
    image, depth = img[0, ..., :3], img[0, ..., 3].detach()
    if not return_aux:
        return image
    means2d = meta["means2d"]
    if means2d.requires_grad:
        means2d.retain_grad()
    radii = meta["radii"][0]
    radii = radii.max(-1).values if radii.ndim == 2 else radii
    valid = (radii > 0).float()

    def post_backward():
        g = getattr(means2d, "absgrad", None)
        if g is not None and abs_grad_accum is not None:
            abs_grad_accum.add_(g[0].norm(dim=-1))  # in place: `+=` here made it a local (UnboundLocalError)
    return SimpleNamespace(image=image, means2d=means2d, valid=valid, final_T=1 - alpha[0, ..., 0].detach(),
                           depth=depth, radii=radii, post_backward=post_backward)


# ------------------------------------------------------------------ fit
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--t0", type=float, default=20.0)
    ap.add_argument("--t1", type=float, default=30.0)
    ap.add_argument("--steps", type=int, default=0,
                    help="0 = auto (V7): 18 x the training views, clipped to 5 000 - 10 000 (hf5min 20-30 s: 553 views -> "
                         "10 000, +0.5 dB held out over 5 000 once the views agree; SPLAT.md 'V7')")
    ap.add_argument("--holdout", type=int, default=8)
    ap.add_argument("--max-points", type=int, default=1_000_000)
    ap.add_argument("--pose-refine", type=int, default=0, help="1: learn a per-view pose correction (v0; it lets every view drift away from the pose the viewer renders with: -0.16 dB held out and -2.2 dB on its own training views on the stationary window, SPLAT.md \"Underfit diagnosis\")")
    ap.add_argument("--tto-steps", type=int, default=30, help="pose-alignment steps per held-out view for the eval")
    ap.add_argument("--work", type=Path, help="default $RS/work-splat")
    ap.add_argument("--scene", type=Path, help="default $RS/scene")
    ap.add_argument("--report", type=Path, default=Path(__file__).with_name("report"))
    ap.add_argument("--max-swap-gb", type=float, default=2.0)
    ap.add_argument("--resume", type=int, default=0, help="1: continue from work/checkpoint.pt after a guard abort")
    ap.add_argument("--cams", default=",".join(CAMS))
    ap.add_argument("--device", default="auto", help="auto: cuda (gsplat) if available, else mps (MetalSplat)")
    q = ap.add_argument_group("quality (SPLAT.md, 'Quality pass')")
    q.add_argument("--hires", type=int, default=1, help="2: also train on crops of pinholes at 2x the grid "
                   "(front 1448 px from the 2896 JPEG, side lenses native)")
    q.add_argument("--hires-full", type=int, default=0, help="1 (V10): hi-res steps render the whole hires x grid pinhole "
                   "(front 1448x938) instead of a grid-sized crop; masks upsampled (nearest)")
    q.add_argument("--hires-gscale", type=float, default=0.0, help="multiply the AbsGS densification signal of hi-res steps "
                   "by this (V10: the per-pixel position gradient halves at 2x, so 2 keeps the frozen bar meaning the same); 0 = off")
    q.add_argument("--held-list", type=Path, help="held.json {cam: [n]} (v10_hero): hold out these views instead of every --holdout-th")
    q.add_argument("--rigid", type=Path, help="V10: rigid-object layer init (v10_hero rigid-init npz): gaussians in the object's "
                   "frame, a learned pose track (knots), supervised on masks/rigid pixels")
    q.add_argument("--rigid-lr", type=float, default=1e-3, help="lr of the rigid track knots (m, rad)")
    q.add_argument("--hires-frac", type=float, default=0.5, help="share of steps on hi-res crops (after --hires-from)")
    q.add_argument("--hires-from", type=float, default=0.15, help="hi-res crops start at this fraction of the steps")
    q.add_argument("--ssim", default="separable", choices=["separable", "conv"],
                   help="PERF: D-SSIM loss with the 11-tap Gaussian as two 1-D passes over all five moment maps in one "
                        "call (same window, same value to float rounding; ~3x faster forward + backward on MPS) or "
                        "metalsplat's five 11x11 depthwise conv2d (docs/PERFORMANCE.md M14)")
    q.add_argument("--colour", default="render", choices=["photo", "render"],
                   help="where the per-lens affine colour model acts: on the photo (v0; a gain < 1 shrinks the "
                        "residual and lets side lenses stay blurry) or on the render (splat part only)")
    q.add_argument("--densify", default="frozen", choices=["frozen", "quantile"],
                   help="frozen: bar = 90th percentile of the first round, kept (v0); quantile: re-taken every round")
    q.add_argument("--densify-pct", type=float, default=0.9)
    q.add_argument("--densify-until", type=float, default=0.6)
    q.add_argument("--aniso", type=float, default=0.0, help="max/min scale ratio above which a penalty acts (0: off)")
    q.add_argument("--aniso-w", type=float, default=0.05)
    q.add_argument("--lr-color", type=float, default=0.0025)
    q.add_argument("--opacity-reg", type=float, default=0.01, help="weight of the mean-opacity penalty (floaters, haze)")
    q.add_argument("--ground-flat", type=float, default=1.0,
                   help="weight of the ground-layer prior: gaussians initialised from road / sidewalk pixels (and their "
                        "children) stay within 20 cm of the driven path's height and flat (vertical sigma <= 3 cm)")
    q.add_argument("--depth-w", type=float, default=0.0, help="soft prior to the lite DA-V2 z-depth (relative L1; 0: off). "
                   "EXPERIMENTAL: diverged (NaN within 500 steps) on hf5min, see SPLAT.md")
    q.add_argument("--depth-every", type=int, default=2, help="depth prior on every k-th grid-resolution step")
    q.add_argument("--depth-max", type=float, default=40.0)
    q.add_argument("--depth-other", type=float, default=0.25, help="prior weight off the ground (ground classes = 1)")
    u = ap.add_argument_group("view consistency (SPLAT.md, 'Underfit diagnosis')")
    u.add_argument("--lens-mask", type=int, default=1, help="1 (V14): leave out masks/lens pixels (raindrops, dirt, vignette "
                   "edges static in the image; pipeline/lite/lens_artefacts.py) from the loss, scenery and sky alike")
    u.add_argument("--sync", type=int, default=1, help="1: pose each frame at t + the rig's clock offset (0: v0)")
    u.add_argument("--sky-min-elev", type=float, default=SKY_MIN_ELEV,
                   help="deg; sky labels on rays below this are mislabels and are ignored (V7; -99 = v0: trust them)")
    u.add_argument("--rs", default="off", choices=["off", "fixed", "learn"],
                   help="rolling shutter on the gaussians (rs_means): off (v0), fixed readout (--rs-init) or learned "
                        "per lens together with a per-lens clock-offset residual")
    u.add_argument("--rs-init", type=float, default=0.02, help="initial readout (s, top to bottom row)")
    u.add_argument("--exposure", default="lens", choices=["lens", "view"],
                   help="lens: per-lens gain / bias only (v0); view: plus a per-frame log gain (training views)")
    u.add_argument("--free-space", type=float, default=0.0,
                   help="free-space consistency (0: off): a gaussian whose centre is in front of a training view's DA-V2 "
                        "depth by > max(1 m, 15 %%) where it projects (or over sky) counts a violation; this weight "
                        "penalises the opacity of the current view's violators, and every prune drops gaussians that "
                        "violate in > half of (>= 3) observations")
    u.add_argument("--near-r", type=float, default=0.0,
                   help="hard near-field rule (0: off): no gaussian above the road within this distance (m) of any "
                        "camera centre's track (pruned with every prune and at export)")
    u.add_argument("--view-opt", default="dense", choices=["row", "dense"],
                   help="optimiser of the per-view pose corrections / gains: row (RowAdam: only the rendered view's row "
                        "steps) or dense (v0: torch Adam over all rows; stale momentum drifts unsampled views)")
    u.add_argument("--pose-lr", type=float, default=2e-4)
    u.add_argument("--quality-w", type=float, default=0.0,
                   help="V9: per-pixel L1 weight from the source quality (pipeline/lite/quality.py: resampling, fisheye "
                        "periphery, motion blur, calibration sigma), clamped to [this, 1]; 0: off (default, SPLAT.md 'V9')")
    u.add_argument("--quality-rig", type=int, default=1, help="--quality-w: 1 = the rig's clock-offset distance from the calibration "
                   "library widens the time sigma (quality.lens_sigmas rig_check), 0 = library sigmas only")
    u.add_argument("--sh", type=int, default=0, help="SH degree (diagnostics; the viewer and export use the DC term)")
    lp = ap.add_argument_group("loop re-fit (pipeline/lite/loop.py, LOOP.md)")
    lp.add_argument("--init-npz", type=Path, help="warm start from a fit's splats.npz (and the colour model of the "
                    "summary.json next to it) instead of the depth cloud; carries its `prov` codes")
    lp.add_argument("--seeds", type=Path, help="npz of gaussians to add (xyz, rgb, scale, prov, round, ground): content "
                    "an Improver inferred where no real view supports the scene (needs --init-npz)")
    lp.add_argument("--pseudo", type=Path, help="npz of pseudo-views (K, T, rgb uint8 in the splat colour space, w uint8 "
                    "per-pixel weight 0-255): supervise only where w > 0, never the pose / exposure model")
    lp.add_argument("--pseudo-w", type=float, default=0.3, help="loss weight of a pseudo-view relative to a real one")
    lp.add_argument("--pseudo-frac", type=float, default=0.2, help="share of steps spent on a pseudo-view")
    lp.add_argument("--lr-means", default="0.004,0.00004", help="means learning rate start,end (log-linear)")
    lp.add_argument("--densify-from", type=int, default=500, help="first densify step (a re-fit: > --steps = off; "
                    "with it the opacity resets are off too)")
    lp.add_argument("--gen-opacity-cap", type=float, default=0.9,
                    help="opacity cap of gaussians that are not `observed` (their only support is inferred)")
    a = ap.parse_args(argv)
    root = a.root.resolve()
    work = a.work or root / "work-splat"
    scene = a.scene or root / "scene"
    work.mkdir(parents=True, exist_ok=True)

    import torch
    from metalsplat import Camera, GaussianModel
    dev = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "mps")
    if dev == "cuda":
        render = gsplat_render  # GPU tier: same loop, gsplat CUDA rasteriser (pipeline/lite/SPLAT.md)
    else:
        from metalsplat import render
    from metalsplat.densify import densify_and_prune, prune_low_opacity, reset_opacity
    from metalsplat.losses import ssim as ssim_conv
    ssim = ssim_conv if a.ssim == "conv" else ssim_separable
    from metalsplat.optim import SparseAdam
    from metalsplat.utils.quaternion import quat_to_rotmat
    from metalsplat.training import GaussianTrainingState

    mon = Monitor(a.max_swap_gb)
    mon.start()
    T_start = time.time()
    views = load_views(root, a.t0, a.t1, a.holdout, a.cams.split(","), hires=a.hires, sync=bool(a.sync),
                       sky_min_elev=None if a.sky_min_elev <= -90 else a.sky_min_elev, held_list=load_held_list(a.held_list),
                       rigid=a.rigid is not None, lens_mask=bool(a.lens_mask))
    t_load = time.time() - T_start
    train = [i for i, v in enumerate(views) if not v["held"]]
    held = [i for i, v in enumerate(views) if v["held"]]
    if a.steps <= 0:
        a.steps = int(np.clip(round(18 * len(train), -2), 5000, 10000))
    print(f"{len(views)} views ({len(train)} train, {len(held)} held out) loaded in {t_load:.0f} s; {a.steps} steps", flush=True)

    init = None
    if a.init_npz:
        # warm start (loop re-fit): the exported gaussians of an earlier fit, their provenance and colour model
        d0 = np.load(a.init_npz)
        P = d0["xyz"].astype(np.float32)
        C = np.clip(d0["rgb"], 0.02, 0.98).astype(np.float32)
        q0 = d0["quat"] / np.linalg.norm(d0["quat"], axis=1, keepdims=True)
        init = dict(scale=np.exp(d0["log_scale"]).astype(np.float32), quat=q0.astype(np.float32),
                    opac=np.clip(1 / (1 + np.exp(-d0["raw_opacity"])), 0.006, 0.99).astype(np.float32),
                    prov=d0["prov"].astype(np.int64) if "prov" in d0 else np.zeros(len(P), np.int64),
                    rnd=d0["prov_round"].astype(np.int64) if "prov_round" in d0 else np.zeros(len(P), np.int64))
        G = d0["ground"].astype(bool) if "ground" in d0 else P[:, 2] < 0.25  # the export's ground layer (ff_init: labels)
        origin = d0["origin"].astype(np.float64) if "origin" in d0 else np.round(P.mean(0) * [1, 1, 0])
        if a.seeds:
            sd = np.load(a.seeds)
            ns = len(sd["xyz"])
            P = np.concatenate([P, sd["xyz"].astype(np.float32)])
            C = np.concatenate([C, np.clip(sd["rgb"], 0.02, 0.98).astype(np.float32)])
            init["scale"] = np.concatenate([init["scale"], sd["scale"].astype(np.float32)])
            init["quat"] = np.concatenate([init["quat"], np.tile(np.float32([1, 0, 0, 0]), (ns, 1))])
            init["opac"] = np.concatenate([init["opac"], np.full(ns, 0.5, np.float32)])
            init["prov"] = np.concatenate([init["prov"], sd["prov"].astype(np.int64)])
            init["rnd"] = np.concatenate([init["rnd"], sd["round"].astype(np.int64)])
            G = np.concatenate([G, sd["ground"].astype(bool)])
            print(f"seeds: {ns} gaussians from {a.seeds}", flush=True)
        vox = init["scale"].max(1)
    else:
        P, C, vox, G = init_cloud(views)
        origin = np.round(P.mean(0) * [1, 1, 0])  # local frame for float32 training
    print(f"initial gaussians: {len(P)} (ground {G.mean():.0%}); origin {origin.tolist()}", flush=True)
    qws = {}     # V9 --quality-w: uint8 per-pixel loss weight (255 = 1), training views only
    if a.quality_w > 0:
        from pipeline.lite import quality as Q
        rq = load_rig(root / "calib/rig.json")
        sig = Q.lens_sigmas(root, rq, rig_check="time" if a.quality_rig else False)
        blurs = {}
        for i, v in enumerate(views):
            if v["held"]:
                continue
            cam = rq[v["cam"]]
            Rcw = v["T"][:3, :3].T
            blurs[i] = Q.pinhole_blur(cam, v["K"], (cam.width, cam.height), GRID, v["depth"], Rcw @ v["vel"], Rcw @ v["omg"], sig[v["cam"]])
        allb = np.concatenate([b[views[i]["valid"]] for i, b in blurs.items()])
        b_ref = float(np.percentile(allb[np.isfinite(allb)], 25))
        qstat = {}
        for i, b in blurs.items():
            w = np.clip(b_ref / np.maximum(b, 1e-6), a.quality_w, 1.0)
            qws[i] = torch.from_numpy(np.round(w * 255).astype(np.uint8))
            qstat.setdefault(views[i]["cam"], []).append(float(w[views[i]["valid"]].mean()))
        qstat = {c: round(float(np.mean(x)), 3) for c, x in qstat.items()}
        print(f"quality weights: b_ref {b_ref:.2f} px, mean weight per lens {qstat}", flush=True)
        del blurs, allb
    dprior = {}  # depth prior: float16 z-depth (0 = none) and its per-pixel weight, training views only
    for i, v in enumerate(views):  # depth and labels are only needed for the initial cloud (about 1.1 GB for 630 views)
        d, sem = v.pop("depth"), v.pop("sem")
        if a.free_space > 0 and not v["held"]:
            # free-space depth: z where valid, +inf over sky (nothing may be in front of the sky), 0 = unknown
            v["fs_depth"] = torch.from_numpy(np.where(v["sky"], np.inf, np.where(v["valid"] & (d > 0.5), d, 0))
                                             .astype(np.float16))
        if a.depth_w > 0 and not v["held"]:
            d = np.where(v["valid"] & (d > 0.5) & (d < a.depth_max), d, 0).astype(np.float16)
            w = np.where(np.isin(sem, [0, 1, 9]), 1.0, a.depth_other).astype(np.float16)
            dprior[i] = (torch.from_numpy(d), torch.from_numpy(w))

    cams_t = []
    for v in views:
        T = v["T"].copy()
        T[:3, 3] -= origin
        R = torch.tensor(T[:3, :3].T, dtype=torch.float32)
        K = v["K"]
        cams_t.append(Camera(R_wc=R, t_wc=-R @ torch.tensor(T[:3, 3], dtype=torch.float32),
                             fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]),
                             img_width=GRID[0], img_height=GRID[1]).to(dev))
    rgbs = [torch.from_numpy(v["rgb"]) for v in views]
    valids = [torch.from_numpy(v["valid"]) for v in views]
    skies = [torch.from_numpy(v["sky"]) for v in views]

    n_static = len(P)
    rflag, knot_t, knot_p, rig_opt, t_pose = None, None, None, None, None
    Pm = P - origin
    if a.rigid:
        # V10 rigid layer: appended after the static (or warm-start + seed) gaussians; provenance `observed` (it is
        # supervised by real masks/rigid pixels), not ground, re-initialised from --rigid on every fit (the export
        # keeps it out of splats.npz, so a --init-npz warm start never carries it)
        rz = np.load(a.rigid)
        nr = len(rz["P"])
        Pm = np.concatenate([Pm, rz["P"]])          # object-frame coordinates: no origin shift
        C, vox = np.concatenate([C, rz["C"]]), np.concatenate([vox, rz["V"]])
        if init is not None:
            init["scale"] = np.concatenate([init["scale"], np.repeat(rz["V"][:, None] * 0.5, 3, 1).astype(np.float32)])
            init["quat"] = np.concatenate([init["quat"], np.tile(np.float32([1, 0, 0, 0]), (nr, 1))])
            init["opac"] = np.concatenate([init["opac"], np.full(nr, 0.3, np.float32)])
            init["prov"] = np.concatenate([init["prov"], np.zeros(nr, np.int64)])
            init["rnd"] = np.concatenate([init["rnd"], np.zeros(nr, np.int64)])
        rflag = torch.zeros(len(Pm), dtype=torch.bool, device=dev)
        rflag[n_static:] = True
        knot_t = rz["knot_t"].astype(np.float64)
        kp0 = np.concatenate([rz["knot_p"] - origin, np.zeros((len(knot_t), 1))], 1)
        knot_p = torch.tensor(kp0, dtype=torch.float32, device=dev, requires_grad=True)
        rig_opt = RowAdam(knot_p, a.rigid_lr)
        rq_ = load_rig(root / "calib/rig.json")
        t_pose = [v["t"] + (rq_[v["cam"]].time_offset_s or 0.0) * bool(a.sync) for v in views]
        print(f"rigid layer: {nr} gaussians, {len(knot_t)} knots {knot_t[0]:.2f}-{knot_t[-1]:.2f} s, "
              f"{sum(1 for v in views if v.get('rigid') is not None)} views with its mask", flush=True)
    if init is None:
        model = GaussianModel(torch.tensor(Pm.astype(np.float32), device=dev), scales=torch.tensor(vox, device=dev)[:, None].repeat(1, 3) * 0.5,
                              colors=torch.tensor(C, device=dev).clamp(0.02, 0.98),
                              opacities=torch.full((len(Pm),), 0.3, device=dev), sh_degree=a.sh).to(dev)
    else:
        model = GaussianModel(torch.tensor(Pm.astype(np.float32), device=dev), scales=torch.tensor(init["scale"], device=dev),
                              quats=torch.tensor(init["quat"], device=dev), colors=torch.tensor(np.clip(C, 0.02, 0.98), device=dev),
                              opacities=torch.tensor(init["opac"], device=dev), sh_degree=a.sh).to(dev)
    # provenance per gaussian (PROV code, loop round), carried through densify / prune like the ground height
    prov = torch.tensor(init["prov"] if init else np.zeros(len(Pm), np.int64), device=dev)
    prov_rnd = torch.tensor(init["rnd"] if init else np.zeros(len(Pm), np.int64), device=dev)
    pseudo = None
    if a.pseudo:
        pz = dict(np.load(a.pseudo))  # read each array once (NpzFile re-reads on every access)
        pseudo = []
        for k in range(len(pz["K"])):
            T = pz["T"][k].astype(np.float64).copy()
            T[:3, 3] -= origin
            R = torch.tensor(T[:3, :3].T, dtype=torch.float32)
            Kp = pz["K"][k]
            if int(pz["w"][k].max()) == 0:
                continue
            pseudo.append(dict(cam=Camera(R_wc=R, t_wc=-R @ torch.tensor(T[:3, 3], dtype=torch.float32), fx=float(Kp[0, 0]),
                                          fy=float(Kp[1, 1]), cx=float(Kp[0, 2]), cy=float(Kp[1, 2]),
                                          img_width=int(pz["rgb"].shape[2]), img_height=int(pz["rgb"].shape[1])).to(dev),
                               rgb=torch.from_numpy(np.ascontiguousarray(pz["rgb"][k])), w=torch.from_numpy(np.ascontiguousarray(pz["w"][k]))))
        print(f"pseudo-views: {len(pseudo)} with supervised pixels (weight {a.pseudo_w}, {a.pseudo_frac:.0%} of steps)", flush=True)
    rig_ = load_rig(root / "calib/rig.json")
    rowfrac = {c: torch.from_numpy(row_fraction(rig_[c], pinhole(rig_[c]))).to(dev) for c in a.cams.split(",")}
    vels = torch.tensor(np.stack([v["vel"] for v in views]), dtype=torch.float32, device=dev)
    omgs = torch.tensor(np.stack([v["omg"] for v in views]), dtype=torch.float32, device=dev)
    lr_means0, lr_means1 = (float(x) for x in a.lr_means.split(","))

    def make_opt(m):
        return SparseAdam([{"params": [m.means], "lr": lr_means0}, {"params": [m.raw_scales], "lr": 0.005},
                           {"params": [m.raw_quats], "lr": 0.001}, {"params": [getattr(m, m.color_param_name)], "lr": a.lr_color},
                           {"params": [m.raw_opacities], "lr": 0.05}])

    state = GaussianTrainingState(model, make_opt)
    # ground layer: per-gaussian path height (NaN = not ground), carried through densify / prune by row index
    traj0 = Trajectory(root / "poses/ego.npz")
    pth = traj0.T_world_ego(np.arange(a.t0 - 2, a.t1 + 2, 0.05))[:, :3, 3]
    from scipy.spatial import cKDTree
    dxy, nn = cKDTree(pth[:, :2]).query(P[:, :2])
    gz = torch.tensor(np.where(G & (dxy < 15.0), pth[nn, 2] - origin[2], np.nan).astype(np.float32), device=dev)
    if rflag is not None:
        gz = torch.cat([gz, torch.full((len(rflag) - n_static,), float("nan"), device=dev)])

    gidx = None

    def carry_gz(index):
        global_gz = gz[index.clamp_min(0)]
        return torch.where(index >= 0, global_gz, torch.full_like(global_gz, float("nan")))

    def carry_flag(index):
        return None if rflag is None else rflag[index.clamp_min(0)] & (index >= 0)

    def carry_prov(index):
        ix = index.clamp_min(0)
        return prov[ix] * (index >= 0), prov_rnd[ix] * (index >= 0)
    cam_idx = {c: k for k, c in enumerate(CAMS)}
    gain = torch.zeros(len(CAMS), 3, device=dev, requires_grad=True)  # log gain
    bias = torch.zeros(len(CAMS), 3, device=dev, requires_grad=True)
    if a.init_npz and (Path(a.init_npz).parent / "summary.json").exists():  # the warm start's colour model
        s0 = json.loads((Path(a.init_npz).parent / "summary.json").read_text())
        with torch.no_grad():
            gain.copy_(torch.tensor(np.log(np.asarray(s0["gain"], np.float32)), device=dev))
            bias.copy_(torch.tensor(np.asarray(s0["bias"], np.float32), device=dev))
    dpose = torch.zeros(len(views), 6, device=dev, requires_grad=True)  # (w, v) per view
    vgain = torch.zeros(len(views), 3, device=dev, requires_grad=True)  # per-frame log gain (--exposure view)
    rs_read = torch.full((len(CAMS),), a.rs_init, device=dev, requires_grad=a.rs == "learn")  # s, per lens
    rs_dt0 = torch.zeros(len(CAMS), device=dev, requires_grad=a.rs == "learn")  # clock-offset residual, s
    # per-lens rotation correction (rig error, the same for every view of a lens; the front is the reference): it
    # is sampled every few steps, so it converges, and the per-view rows only carry the small per-frame residual
    lens_rot = torch.zeros(len(CAMS), 3, device=dev, requires_grad=a.view_opt == "row")
    row_opts = []
    if a.view_opt == "row":
        row_opts = [RowAdam(dpose, a.pose_lr), RowAdam(vgain, 0.002)]
        aux_opt = torch.optim.Adam([{"params": [gain, bias], "lr": 0.002}, {"params": [lens_rot], "lr": 2e-4}]
                                   + ([{"params": [rs_read, rs_dt0], "lr": 2e-4}] if a.rs == "learn" else []))
    else:
        aux_opt = torch.optim.Adam([{"params": [gain, bias, vgain], "lr": 0.002}, {"params": [dpose], "lr": a.pose_lr}]
                               + ([{"params": [rs_read, rs_dt0], "lr": 2e-4}] if a.rs == "learn" else []))
    cam_pos = torch.stack([c.position for c in cams_t])

    def corrected_model(m, i, rs=True, pose=True):
        if not (a.pose_refine and pose) and (a.rs == "off" or not rs) and rflag is None:
            return m
        means, quats = m.means, m.quats
        if rflag is not None:
            means, quats = rigid_world(means, quats, rflag, rigid_pose_at(knot_t, knot_p, t_pose[i])[0])
        if a.pose_refine and pose:
            w, t = dpose[i, :3] + lens_rot[cam_idx[views[i]["cam"]]], dpose[i, 3:]
            x = means - cam_pos[i]
            means = means + torch.linalg.cross(w.expand_as(x), x) + t
        if a.rs != "off" and rs:
            ci_ = cam_idx[views[i]["cam"]]
            means = rs_means(means, cams_t[i], rowfrac[views[i]["cam"]], rs_dt0[ci_], rs_read[ci_], vels[i], omgs[i])
        # duck-typed stand-in: render() reads only these attributes
        ns = SimpleNamespace(means=means, scales=m.scales, quats=quats, opacities=m.opacities, sh_degree=m.sh_degree)
        if m.sh_degree == 0:
            ns.colors = m.colors
        else:
            ns.colors_from_view = m.colors_from_view
        return ns

    def static_model(m):
        """m without the rigid layer (opacity 0): what a loop pseudo-view shows (an Improver's image of the exported
        static scene, which has no rigid layer and no time to pose it at)"""
        if rflag is None:
            return m
        ns = SimpleNamespace(means=m.means, scales=m.scales, quats=m.quats, opacities=m.opacities * ~rflag, sh_degree=m.sh_degree)
        if m.sh_degree == 0:
            ns.colors = m.colors
        else:
            ns.colors_from_view = m.colors_from_view
        return ns

    def masked_loss(pred, target, mask, w=None):
        tgt = torch.where(mask[..., None], target, pred.detach())
        if w is not None:   # V9: quality-weighted L1 (SSIM stays unweighted)
            wm = w * mask
            l1 = ((pred - tgt).abs() * wm[..., None]).sum() / (wm.sum() * 3 + 1)
            return 0.8 * l1 + 0.2 * (1 - ssim(pred, tgt)) / 2
        l1 = (pred - tgt).abs().sum() / (mask.sum() * 3 + 1)
        return 0.8 * l1 + 0.2 * (1 - ssim(pred, tgt)) / 2

    densify_thr = None
    fs_cnt, n_fs_pruned = None, [0]
    # camera-centre tracks (all lenses of the window, local frame) for the near-field rule
    cam_track = torch.tensor(np.stack([v["T"][:3, 3] - origin for v in views]), dtype=torch.float32, device=dev)

    def near_field(means):
        """gaussians within --near-r of any camera centre (keyframe spacing ~1 m, so the track is densified by
        interpolating each lens's consecutive centres) and above the road (more than 0.3 m over the path)"""
        from scipy.spatial import cKDTree
        d, _ = cKDTree(cam_dense.cpu().numpy()).query(means.detach().cpu().numpy(), distance_upper_bound=a.near_r)
        out = torch.from_numpy(np.isfinite(d)).to(dev)
        above = torch.isnan(gz) if len(gz) == len(means) else torch.ones_like(out)
        return out & above
    cl = [cam_track[[k for k, v in enumerate(views) if v["cam"] == c]] for c in dict.fromkeys(v["cam"] for v in views)]
    cam_dense = torch.cat([torch.lerp(q[:-1, None], q[1:, None], torch.linspace(0, 1, 5, device=dev)[None, :, None])
                           .reshape(-1, 3) for q in cl if len(q) > 1] + [cam_track])
    log = []
    rng = np.random.default_rng(0)
    t_fit0 = time.time()
    ckpt = work / "checkpoint.pt"
    step0 = 1
    if a.resume and ckpt.exists():
        # resume after a guard abort: gaussians, colour model, pose corrections and schedule (Adam moments restart)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)  # our own file
        assert np.allclose(ck["origin"], origin) and ck["n_views"] == len(views), "checkpoint is for another window"
        rows = {k: v.to(dev) for k, v in ck["rows"].items()}
        state.replace_model(state.model.with_rows(rows), torch.full((len(rows["means"]),), -1, dtype=torch.long, device=dev))
        gz = ck["gz"].to(dev) if "gz" in ck else torch.full((len(rows["means"]),), float("nan"), device=dev)
        if rflag is not None:
            rflag = ck["rflag"].to(dev)
            with torch.no_grad():
                knot_p.copy_(ck["knot_p"])
        if "prov" in ck:
            prov, prov_rnd = ck["prov"].to(dev), ck["prov_rnd"].to(dev)
        elif len(prov) != len(rows["means"]):
            prov = prov_rnd = torch.zeros(len(rows["means"]), dtype=torch.long, device=dev)
        with torch.no_grad():
            gain.copy_(ck["gain"]), bias.copy_(ck["bias"]), dpose.copy_(ck["dpose"])
            for k_, t_ in (("vgain", vgain), ("rs_read", rs_read), ("rs_dt0", rs_dt0), ("lens_rot", lens_rot)):
                if k_ in ck:
                    t_.copy_(ck[k_])
        densify_thr, step0, log = ck["densify_thr"], ck["step"] + 1, ck["log"]
        rng = np.random.default_rng(step0)
        t_fit0 -= ck["fit_s"]
        print(f"resumed at step {step0} with {state.model.num_points} gaussians", flush=True)
    peak_mps = 0.0
    aborted = None
    step = step0 - 1
    # PERF diagnostics: RS_SPLAT_PROFILE=1 prints the step-time split (device-synchronised; slows the fit slightly)
    prof_on = bool(os.environ.get("RS_SPLAT_PROFILE"))
    prof, prof_t = {}, [time.time()]

    def tick(name):
        if prof_on:
            (torch.mps.synchronize() if dev == "mps" else torch.cuda.synchronize())
            t = time.time()
            prof[name] = prof.get(name, 0.0) + t - prof_t[0]
            prof_t[0] = t
    for step in range(step0, a.steps + 1):
        tick("other")
        fr = step / a.steps
        state.optimizer.param_groups[0]["lr"] = lr_means0 * (lr_means1 / lr_means0) ** fr
        if pseudo and rng.random() < a.pseudo_frac:
            # loop pseudo-view: an Improver's image of a novel pose, already in the splat colour space (no lens colour
            # model, no pose / exposure parameters), weighted per pixel (0 where real views cover the scene)
            q = pseudo[rng.integers(len(pseudo))]
            state.optimizer.zero_grad()
            bg = torch.rand(3, device=dev)
            r = render(static_model(state.model), q["cam"], background=bg, return_aux=True, abs_grad_accum=state.grad_accum)
            wq = q["w"].to(dev).float() / 255.0
            tq = q["rgb"].to(dev).float() / 255.0
            loss = a.pseudo_w * ((r.image - tq).abs().mean(-1) * wq).sum() / (wq.sum() + 1)
            loss.backward()
            if getattr(r, "post_backward", None):
                r.post_backward()
            state.optimizer.step(r.valid > 0.5)
            with torch.no_grad():
                inf = prov != 0
                if a.gen_opacity_cap < 1 and bool(inf.any()):
                    cap = float(np.log(a.gen_opacity_cap / (1 - a.gen_opacity_cap)))
                    state.model.raw_opacities.data[inf] = state.model.raw_opacities.data[inf].clamp(max=cap)
            continue
        i = train[rng.integers(len(train))]
        v = views[i]
        cam_i = cams_t[i]
        crop = False
        hi_step = v.get("jpg_hi") is not None and fr >= a.hires_from and rng.random() < a.hires_frac
        if hi_step and a.hires_full:
            # the whole hi-res pinhole (K x hires), masks upsampled from the grid (nearest)
            s = a.hires
            W, H = GRID
            hi = cv2.imdecode(v["jpg_hi"], cv2.IMREAD_COLOR)[..., ::-1]
            target = torch.from_numpy(np.ascontiguousarray(hi)).to(dev).float() / 255.0
            up = lambda x: x.to(dev).repeat_interleave(s, 0).repeat_interleave(s, 1)  # noqa: E731
            valid, sky = up(valids[i]), up(skies[i])
            qw = up(qws[i]) if i in qws else None
            c = cams_t[i]
            cam_i = Camera(R_wc=c.R_wc, t_wc=c.t_wc, fx=c.fx * s, fy=c.fy * s, cx=c.cx * s, cy=c.cy * s,
                           img_width=W * s, img_height=H * s)
            crop = True
        elif hi_step:
            # a grid-sized crop of the hi-res pinhole (K x hires), masks upsampled from the grid (nearest)
            s = a.hires
            W, H = GRID
            x0, y0 = int(rng.integers(W * s - W + 1)), int(rng.integers(H * s - H + 1))
            hi = cv2.imdecode(v["jpg_hi"], cv2.IMREAD_COLOR)[y0:y0 + H, x0:x0 + W, ::-1]
            target = torch.from_numpy(np.ascontiguousarray(hi)).to(dev).float() / 255.0
            iy, ix = (np.arange(H) + y0) // s, (np.arange(W) + x0) // s
            valid = torch.from_numpy(views[i]["valid"][iy][:, ix]).to(dev)
            sky = torch.from_numpy(views[i]["sky"][iy][:, ix]).to(dev)
            qw = qws[i][torch.from_numpy(iy)][:, torch.from_numpy(ix)].to(dev) if i in qws else None
            c = cams_t[i]
            cam_i = Camera(R_wc=c.R_wc, t_wc=c.t_wc, fx=c.fx * s, fy=c.fy * s, cx=c.cx * s - x0, cy=c.cy * s - y0,
                           img_width=W, img_height=H)
            crop = True
        else:
            target = rgbs[i].to(dev).float() / 255.0
            valid, sky = valids[i].to(dev), skies[i].to(dev)
            qw = qws[i].to(dev) if i in qws else None
        bg = torch.rand(3, device=dev)
        state.optimizer.zero_grad()
        aux_opt.zero_grad()
        tick("data")
        m = corrected_model(state.model, i)
        g0 = state.grad_accum.clone() if crop and a.hires_gscale > 0 else None
        r = render(m, cam_i, background=bg, return_aux=True, abs_grad_accum=state.grad_accum)
        tick("render")
        ci = cam_idx[v["cam"]]
        pred = r.image
        if a.colour == "photo":
            # v0: the colour model applies to the photo side so the background stays the exact random colour
            tgt = torch.where(sky[..., None], bg.expand_as(target), target * gain[ci].exp() + bias[ci])
        else:
            # on the render: only the splat part (pred - T bg) is mapped, the background stays exact
            Tb = r.final_T[..., None] * bg
            lg = gain[ci] + (vgain[i] if a.exposure == "view" else 0)
            pred = (pred - Tb) * (-lg).exp() - bias[ci] * (1 - r.final_T[..., None]) + Tb
            tgt = torch.where(sky[..., None], bg.expand_as(target), target)
        if qw is not None:
            qwf = torch.where(sky, torch.ones_like(qw, dtype=torch.float32), qw.float() / 255.0)
            loss = masked_loss(pred, tgt, valid | sky, qwf)
        else:
            loss = masked_loss(pred, tgt, valid | sky)
        loss = loss + 1e-2 * (dpose[i] ** 2).sum() * 100 + 1e-3 * (gain ** 2).sum() + 1e-2 * (vgain[i] ** 2).sum()
        if a.rs == "learn":  # weak priors: readout 20 +- 20 ms, offset residual 0 +- 20 ms
            loss = loss + 1e-4 * (((rs_read - a.rs_init) / 0.02) ** 2 + (rs_dt0 / 0.02) ** 2).sum()
        if a.aniso > 0:
            ls = state.model.raw_scales if hasattr(state.model, "raw_scales") else state.model.scales.log()
            loss = loss + a.aniso_w * torch.relu(ls.max(1).values - ls.min(1).values - float(np.log(a.aniso))).mean()
        if a.opacity_reg > 0:
            loss = loss + a.opacity_reg * state.model.opacities.mean()
        if a.ground_flat > 0:
            if gidx is None or len(gz) != state.model.num_points:
                gidx = (~torch.isnan(gz)).nonzero(as_tuple=True)[0]  # rebuilt after densify / prune
            gm_ = gidx
            Rq = quat_to_rotmat(state.model.quats[gm_])
            sig_z = ((Rq[:, 2, :] * state.model.scales[gm_]) ** 2).sum(1).clamp_min(1e-10).sqrt()
            dzg = (state.model.means[gm_, 2] - gz[gm_]).abs()
            loss = loss + a.ground_flat * (torch.relu(dzg - 0.20).mean() + torch.relu(sig_z - 0.03).mean())
        if a.free_space > 0 and "fs_depth" in v and not crop:
            if fs_cnt is None or len(fs_cnt) != state.model.num_points:
                fs_cnt = torch.zeros(state.model.num_points, 2, device=dev)  # (violations, observations)
            with torch.no_grad():
                pc = m.means @ cam_i.R_wc.T + cam_i.t_wc
                zc = pc[:, 2]
                uu = (pc[:, 0] / zc.clamp_min(1e-3) * cam_i.fx + cam_i.cx).floor().long()
                vv = (pc[:, 1] / zc.clamp_min(1e-3) * cam_i.fy + cam_i.cy).floor().long()
                W_, H_ = GRID
                ins = (zc > 0.2) & (uu >= 0) & (uu < W_) & (vv >= 0) & (vv < H_) & (r.valid > 0.5)
                dref = v["fs_depth"].to(dev).float()[vv.clamp(0, H_ - 1), uu.clamp(0, W_ - 1)]
                obs = ins & (dref > 0)
                viol = obs & (zc < dref - torch.clamp(0.15 * dref, min=1.0))
                fs_cnt[:, 0] += viol.float()
                fs_cnt[:, 1] += obs.float()
            if viol.any():
                loss = loss + a.free_space * state.model.opacities[viol].sum() / max(1, int(obs.sum()) // 100)
        tick("loss")
        loss.backward()
        if getattr(r, "post_backward", None):
            r.post_backward()
        tick("backward")
        if g0 is not None:
            with torch.no_grad():
                state.grad_accum.copy_(g0 + (state.grad_accum - g0) * a.hires_gscale)
        if rflag is not None and v.get("rigid") is not None:
            loss_s = 0.1 * ((knot_p[2:, :3] - 2 * knot_p[1:-1, :3] + knot_p[:-2, :3]) ** 2).sum()
            loss_s.backward()
            rig_opt.step(rigid_pose_at(knot_t, knot_p, t_pose[i])[1].to(dev))
        elif rflag is not None:
            knot_p.grad = None   # the track learns only from views where the object is labelled
        if a.depth_w > 0 and not crop and i in dprior and step % a.depth_every == 0:
            # expected z: render (camera z / 100, 1, 0) as colours on black: channel 0 / channel 1 (both with
            # gradients; dividing by a detached coverage would let the prior fade every gaussian out instead)
            # (its own render and backward: two renders in one graph corrupted the photo gradients here)
            dz, dw = (x.to(dev).float() for x in dprior[i])
            m = corrected_model(state.model, i)
            zc = (m.means @ cam_i.R_wc[2] + cam_i.t_wc[2])[:, None] / 100.0
            zc = torch.cat([zc, torch.ones_like(zc), torch.zeros_like(zc)], 1)
            # only the positions learn from it (opacity / shape gradients from this term faded the whole model)
            mz = SimpleNamespace(means=m.means, scales=m.scales.detach(), quats=m.quats.detach(),
                                 opacities=m.opacities.detach(), colors=zc, sh_degree=0)
            rzc = render(mz, cam_i, background=torch.zeros(3, device=dev))
            cov = rzc[..., 1]
            ok = (dz > 0) & (cov.detach() > 0.5)
            if ok.sum() > 100:
                zr = rzc[..., 0] * 100.0 / cov.clamp_min(1e-3)
                dloss = a.depth_w * ((zr - dz).abs() / dz * dw)[ok].mean()
                dloss.backward()
        if lens_rot.grad is not None:
            lens_rot.grad[0] = 0
        gain.grad[0] = 0  # the front lens is the colour reference
        bias.grad[0] = 0
        if a.rs == "learn" and rs_dt0.grad is not None:
            rs_dt0.grad[0] = 0  # and the clock reference
        visible = r.valid > 0.5
        state.optimizer.step(visible)
        aux_opt.step()
        for ro in row_opts:
            ro.step(i)
        state.record_visibility(visible)
        tick("optim+prior")
        if prof_on and step % 500 == 0:
            tot = sum(prof.values())
            print("  step split: " + ", ".join(f"{k} {v / tot:.0%}" for k, v in prof.items()) +
                  f" ({tot / max(1, step - step0 + 1):.3f} s/step)", flush=True)
        if step % 100 == 0 or step == 1:
            if dev == "mps":
                torch.mps.synchronize()
                peak_mps = max(peak_mps, torch.mps.driver_allocated_memory() / 1e9)
            else:
                torch.cuda.synchronize()
                peak_mps = max(peak_mps, torch.cuda.max_memory_allocated() / 1e9)
            el = time.time() - t_fit0
            print(f"step {step:5d} loss {loss.item():.4f} n {state.model.num_points} {el:.0f}s ({el / step:.3f} s/step) "
                  f"mps {peak_mps:.2f} GB rss {mon.peak_rss:.2f} GB swap+{mon.peak_swap_growth / 1e9:.2f} GB", flush=True)
            log.append(dict(step=step, loss=loss.item(), n=state.model.num_points, s=el))
        if mon.abort:
            aborted = mon.abort
            torch.save(dict(rows={k: v.detach().cpu() for k, v in state.model.raw_rows().items()}, gain=gain.detach().cpu(),
                            bias=bias.detach().cpu(), dpose=dpose.detach().cpu(), vgain=vgain.detach().cpu(),
                            rs_read=rs_read.detach().cpu(), rs_dt0=rs_dt0.detach().cpu(), lens_rot=lens_rot.detach().cpu(), densify_thr=densify_thr, step=step,
                            log=log, fit_s=time.time() - t_fit0, origin=origin, n_views=len(views), gz=gz.cpu(),
                            rflag=None if rflag is None else rflag.cpu(), knot_p=None if knot_p is None else knot_p.detach().cpu(),
                            prov=prov.cpu(), prov_rnd=prov_rnd.cpu()), ckpt)
            print(f"ABORT: {aborted}; checkpoint at step {step} -> {ckpt} (rerun with --resume 1)", flush=True)
            sys.exit(3)
        tick("log+guard")
        if a.densify_from <= step <= int(a.steps * a.densify_until) and step % 250 == 0:
            new, st = densify_and_prune(state.model, state.grad_accum, state.grad_count, scene_scale=0.15,
                                        grad_percentile=a.densify_pct,
                                        grad_threshold=densify_thr if a.densify == "frozen" else None,
                                        max_points=a.max_points,
                                        max_world_size=4.0 if step > 1500 else None)
            if densify_thr is None and st.grad_threshold is not None:
                densify_thr = st.grad_threshold
            if new is not state.model:
                gz, gidx, rflag = carry_gz(st.parent_index), None, carry_flag(st.parent_index)
                prov, prov_rnd = carry_prov(st.parent_index)
            state.replace_model(new, st.source_index, st.parent_index)
            if step % 1000 == 0 or step == 500:
                print(f"  densify {step}: split {st.n_split} clone {st.n_cloned} pruned {st.n_pruned} -> {st.n_after} "
                      f"(bar {st.grad_threshold})", flush=True)
        resets = () if a.densify_from > a.steps else (1500, 3000) if a.densify == "frozen" else range(3000, int(a.steps * a.densify_until) - 999, 3000)
        if step in resets and step < a.steps * a.densify_until:
            reset_opacity(state.model, value=0.01, optimizer=state.optimizer)
        # every prune restarts the densification accumulators (replace_model): in v0 ("frozen") that left 50-100
        # steps of gradient statistics per densify round; "quantile" prunes only on densify steps
        prune_now = step % 100 == 0 if a.densify == "frozen" else (step % 250 == 0 if step <= a.steps * a.densify_until
                                                                  else step % 500 == 0)
        if prune_now and step > 100:
            with torch.no_grad():
                kill = torch.zeros(state.model.num_points, dtype=torch.bool, device=dev)
                if fs_cnt is not None and len(fs_cnt) == state.model.num_points:
                    kill |= (fs_cnt[:, 1] >= 3) & (fs_cnt[:, 0] > 0.5 * fs_cnt[:, 1])
                    fs_cnt = None
                if a.near_r > 0:
                    kill |= near_field(state.model.means)
                if kill.any():
                    n_fs_pruned[0] += int(kill.sum())
                    state.model.raw_opacities.data[kill] = -10.0  # removed by the low-opacity prune below
            new, _, idx = prune_low_opacity(state.model, prune_opacity_thresh=0.005)
            if new is not state.model:
                gz, gidx, rflag = carry_gz(idx), None, carry_flag(idx)
                prov, prov_rnd = carry_prov(idx)
            state.replace_model(new, idx)
        tick("densify+prune")
    t_fit = time.time() - t_fit0
    mon.abort = mon.abort or "done"

    # ---------------------------------------------------------- held-out evaluation
    gm = state.model
    res = {}

    def eval_pair(model_i, i, own_exposure=False):
        """(render, photo) in one colour space: the front lens's (photo mode, v0) or the photo's own (render mode)"""
        ci = cam_idx[views[i]["cam"]]
        lg = gain[ci].detach() + (vgain[i].detach() if own_exposure and a.exposure == "view" else 0)
        photo = rgbs[i].to(dev).float() / 255.0
        r = render(model_i, cams_t[i], background=torch.zeros(3, device=dev), return_aux=True)
        if a.colour == "photo":
            return r.image, photo * gain[ci].detach().exp() + bias[ci].detach()
        return r.image * (-lg).exp() - bias[ci].detach() * (1 - r.final_T[..., None]), photo
    if a.pose_refine and a.tto_steps:
        # test-time pose alignment of the held-out views (model frozen, only their own pose correction moves), as
        # in pose-refining NeRF evaluations; reported next to the raw-pose PSNR
        for p_ in gm.parameters():
            p_.requires_grad_(False)
        for i in held:
            mk = valids[i].to(dev)
            tto = RowAdam(dpose, 5e-4) if a.view_opt == "row" else (torch.optim.Adam([dpose], lr=5e-4) if i == held[0] else tto)
            for _ in range(a.tto_steps):
                dpose.grad = None
                masked_loss(*eval_pair(corrected_model(gm, i), i), mk).backward()
                tto.step(i) if a.view_opt == "row" else tto.step()
    with torch.no_grad():
        for split, idxs in (("held_raw_pose", held), ("held", held), ("train", train[:: max(1, len(train) // 60)])):
            per = {}
            for i in idxs:
                v = views[i]
                ci = cam_idx[v["cam"]]
                pred, tgt = eval_pair(corrected_model(gm, i, pose=split != "held_raw_pose"), i, split == "train")
                mk = valids[i].to(dev)
                mse = (((pred.clamp(0, 1) - tgt.clamp(0, 1)) ** 2).sum(-1) / 3)[mk].mean().item()
                per.setdefault(v["cam"], []).append(-10 * np.log10(max(mse, 1e-10)))
                if split == "held":
                    v["pred"] = (pred.clamp(0, 1) * 255).byte().cpu().numpy()
                    v["tgt"] = (tgt.clamp(0, 1) * 255).byte().cpu().numpy()
                    v["psnr"] = per[v["cam"]][-1]
            res[split] = {c: round(float(np.mean(p)), 2) for c, p in per.items()}
            res[split]["all"] = round(float(np.mean([x for p in per.values() for x in p])), 2)
    print("PSNR", json.dumps(res), flush=True)

    # ---------------------------------------------------------- clean-up and export
    xyz = gm.means.detach().cpu().numpy().astype(np.float64) + origin
    sc = gm.scales.detach().cpu().numpy()
    op = gm.opacities.detach().cpu().numpy()
    rgb = (gm.colors if gm.sh_degree == 0 else (gm.raw_sh[:, 0, :] * SH_C0 + 0.5).clamp(0, 1)).detach().cpu().numpy()
    quat = gm.quats.detach().cpu().numpy()
    traj = Trajectory(root / "poses/ego.npz")
    tt = np.arange(a.t0 - 2, a.t1 + 2, 0.05)
    path = traj.T_world_ego(tt)[:, :3, 3]
    from scipy.spatial import cKDTree
    dxy, _ = cKDTree(path[:, :2]).query(xyz[:, :2])
    keep = (op > 0.02) & (sc.max(1) < 4.0) & (sc.max(1) > 1e-4) & (xyz[:, 2] > -1.0) & (xyz[:, 2] < 40)
    if rflag is not None:
        rf = rflag.cpu().numpy()
        rk = rf & (op > 0.02) & (sc.max(1) > 1e-4)
        loc = gm.means.detach().cpu().numpy()[rk]
        np.savez_compressed(work / "rigid.npz", origin=origin, xyz=loc.astype(np.float32), log_scale=np.log(sc[rk]).astype(np.float32),
                            raw_opacity=np.log(op[rk] / (1 - op[rk] + 1e-7)).astype(np.float32), rgb=rgb[rk].astype(np.float32),
                            quat=quat[rk].astype(np.float32), knot_t=knot_t, knot_p=knot_p.detach().cpu().numpy() + np.r_[origin, 0],
                            prov=np.zeros(int(rk.sum()), np.uint8))  # observed: fitted to real masks/rigid pixels
        print(f"rigid layer: {int(rk.sum())} gaussians exported to rigid.npz (object frame)", flush=True)
        keep &= ~rf
    swept = (dxy < 1.1) & (xyz[:, 2] > 0.25) & (xyz[:, 2] < 2.2)
    keep &= ~swept
    if a.near_r > 0:
        with torch.no_grad():
            keep &= ~near_field(gm.means).cpu().numpy()
    stats = dict(kept=int(keep.sum()), fitted=len(xyz), swept_removed=int(swept.sum()), free_space_pruned=n_fs_pruned[0])
    arr = dict(xyz=xyz[keep], log_scale=np.log(sc[keep]), raw_opacity=np.log(op[keep] / (1 - op[keep] + 1e-7)),
               rgb=rgb[keep], quat=quat[keep])
    pv = prov.cpu().numpy() if len(prov) == len(xyz) else np.zeros(len(xyz), np.int64)
    if pv.any() or a.init_npz:
        arr["prov"] = pv[keep].astype(np.uint8)
        arr["prov_round"] = prov_rnd.cpu().numpy()[keep].astype(np.uint8)
        stats["provenance"] = {PROV[k]: int((arr["prov"] == k).sum()) for k in PROV}
    np.savez_compressed(work / "splats.npz", origin=origin,
                        **{k: (v if v.dtype == np.uint8 else v.astype(np.float32)) for k, v in arr.items()})
    with torch.no_grad():  # what the rendered pose correction was: per-view row + its lens's rotation
        dpose_out = dpose.detach().clone()
        dpose_out[:, :3] += lens_rot.detach()[[cam_idx[v["cam"]] for v in views]]
    np.save(work / "dpose.npy", dpose_out.cpu().numpy())  # per-view pose corrections (diagnostics, splat_eval)
    t_end = float(traj.t[-1])
    ntiles, nbytes = export_scene(arr, scene, a.t0, a.t1, t_end)

    # held-out comparison sheet: one front + one side + rear, photo | render
    a.report.mkdir(parents=True, exist_ok=True)
    rows = []
    for cname in ("front", "left_pillar", "right_repeater", "back"):
        hv = [v for v in views if v["held"] and v["cam"] == cname and "pred" in v]
        if not hv:
            continue
        v = hv[len(hv) // 2]
        L = v["tgt"][..., ::-1].copy()
        R = v["pred"][..., ::-1].copy()
        L[~v["valid"]] //= 3
        cv2.putText(L, f"photo {cname} t={v['t']:.2f}s (held out)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(R, f"splats (pose-aligned)  PSNR {v['psnr']:.1f} dB, masked", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        rows.append(np.concatenate([L, R], 1))
    if rows:
        save_small_png(np.concatenate(rows, 0), a.report / "splat-heldout.png", max_kb=390)

    summary = dict(window=[a.t0, a.t1], views=len(views), train=len(train), held=len(held), steps=step,
                   aborted=aborted, init_gaussians=len(P), gaussians=stats, tiles=ntiles, tile_bytes=nbytes,
                   psnr=res, seconds=dict(load=round(t_load), fit=round(t_fit), total=round(time.time() - T_start)),
                   s_per_step=round(t_fit / max(step, 1), 4),
                   seconds_per_drive_second=round((t_load + t_fit) / (a.t1 - a.t0), 1),  # fit time summed over resumes
                   peak=dict(rss_gb=round(mon.peak_rss, 2), mps_driver_gb=round(peak_mps, 2),
                             swap_growth_gb=round(mon.peak_swap_growth / 1e9, 2)),
                   pose_refine=bool(a.pose_refine), log=log, colour_model=a.colour,
                   options={k: getattr(a, k) for k in ("sky_min_elev", "view_opt", "pose_lr", "free_space", "near_r", "sync", "rs", "rs_init", "exposure", "sh", "hires", "hires_frac", "hires_from", "colour", "densify", "densify_pct",
                                                       "densify_until", "aniso", "aniso_w", "lr_color", "opacity_reg", "max_points",
                                                       "depth_w", "depth_every", "depth_max", "depth_other", "ground_flat", "quality_w", "quality_rig")},
                   pose_corr_rms=dict(rot_deg=float(np.degrees(dpose[:, :3].detach().norm(dim=1).pow(2).mean().sqrt().item())),
                                      trans_m=float(dpose[:, 3:].detach().norm(dim=1).pow(2).mean().sqrt().item())),
                   gain=gain.detach().exp().cpu().numpy().round(3).tolist(), bias=bias.detach().cpu().numpy().round(3).tolist(),
                   rs=dict(mode=a.rs, sync=bool(a.sync), cams=CAMS, readout_ms=(rs_read.detach().cpu().numpy() * 1000).round(2).tolist(),
                           offset_resid_ms=(rs_dt0.detach().cpu().numpy() * 1000).round(2).tolist()),
                   exposure=a.exposure, sh=a.sh,
                   lens_rot_deg={c: np.degrees(lens_rot.detach().cpu().numpy()[k]).round(3).tolist() for k, c in enumerate(CAMS)},
                   view_gain_rms=float(vgain.detach()[train].pow(2).mean().sqrt().item()))
    atomic_write_json(work / "summary.json", summary, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "log"}), flush=True)


if __name__ == "__main__":
    main()
