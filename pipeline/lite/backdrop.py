#!/usr/bin/env python3
"""Far-field photographic backdrop for lite scenes: the treelines, buildings and horizon beyond the splats' reach,
as the viewer's existing "photo-layers" v1 backdrop (pipeline/ibr/FORMAT.md, drawn by viewer/src/render/photo.ts).

    python -m pipeline.lite.backdrop --root $RS --scene <scene dir> [--t0 T --t1 T] [--spacing 8] [--radius 70]
                                     [--start 35] [--width 6144] [--exclude-held 8] [--preview <dir>]

Reads calib/rig.json, poses/ego.npz, depth/keyframes.json, data/drive/frames/<cam>/<n>.jpg, depth/<cam>/<n>.npy
(DA-V2 metric z-depth on the 724 x 469 grid, 0 = invalid / > 150 m), masks/semantic and masks/dyn (perceive), and
<scene>/sky.json + sky.png (pipeline/lite/sky.py: per-camera gains and the measured sky), all read-only.
Writes <scene>/ibr.json and <scene>/backdrop/{k}.jpg, {k}.png (matte), sky.jpg. Runs before publish (no
drive.json needed). hf 20-30 s: 26 knots, 6144 x 718, 20 MB (2 MB per driving second), ~2 min, 1.7 GB RSS.

Why: a lite splat fit only reaches ~60-80 m (few views, monocular depth), so beyond it every lite render is a
blank haze where the photographs show treelines and buildings. The original project drew those from photographs
(ibr-v1's sky + backdrop curtains). This is the same layer, produced from what a lite build already has:
1. Knots every --spacing metres of drive (at least every 3 s): origin = the front camera's centre at that time.
2. Every keyframe of every camera within +-0.6 s of a knot, colour at 2x the depth grid: pixels that are static
   scenery (not sky, not movers or dyn tracks, inside the lens eroded 12 px) and farther than 0.6 x --start (DA-V2
   depth; depth 0 next to only far/no depth counts as 200 m) are lifted to 3D with the dead-reckoned, clock-synced
   pose and re-projected onto the knot's cylinder panorama (azimuth, elevation as seen from the knot origin;
   FORMAT.md "Sky and backdrop"), with alpha ramping in from 0.6 to 1.2 x --start (no hard cut at the threshold).
   Colours are levelled to the front camera with sky.json's camera gains.
3. Blend: weight exp(-(dt / 0.08 s)^2) x lens centrality x lens preference (front 1, pillars .8, repeaters .6,
   back .5); sky pixels vote for transparency in the same panorama cells, so the matte follows the real skyline.
   Small holes (occluded by near things) are filled from their neighbours; below the lowest scenery in a column
   (if it ends below +4 deg) the curtain is extended down (the viewer's road-plane test cuts it anyway). Where no
   lens looked at all the curtain fades out over 48 px instead of ending in a straight cut; the top rows fade too.
4. ibr.json: interval = the knots' time span, one lens record per knot ("front", for the format's path-proximity
   selection), no cut-outs, no movers, sky = the measured sky re-mapped to skyElevation, and
   `defaultLayers: ["backdrop"]` (the viewer keeps its measured sky: closer to the photographs than the photo-sky
   path's grade).

The viewer then draws, for a scene with its own ibr.json: the curtain blended across the selected knots, hides
splats behind it and fades splats out from 60 to 118 m (objects from 38 to 72 m) instead of hazing them grey.
`--exclude-held 8` leaves out splat_eval's held-out keyframes (k % 8 == 4 per lens) so the far-field score on them
(pipeline/lite/backdrop_eval.py) is not on photographs the backdrop was made from.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common.rig import Trajectory, load_rig  # noqa: E402
from pipeline.lite.common import GRID, atomic_write_bytes, atomic_write_json, lens_artefacts  # noqa: E402
from pipeline.lite.splat_depth import view_list  # noqa: E402

SKY = 10
MOVERS = set(range(11, 19))
LENS_PREF = {"front": 1.0, "left_pillar": 0.8, "right_pillar": 0.8, "left_repeater": 0.6, "right_repeater": 0.6, "back": 0.5}
FAR_INF = 200.0


def quat_xyzw(R):
    """rotation matrix -> quaternion [x, y, z, w]"""
    m = R
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q)
    return (q / np.linalg.norm(q)).tolist()


def grid_rays(cam, ss=1):
    W, H = GRID[0] * ss, GRID[1] * ss
    j, i = np.meshgrid(np.arange(W), np.arange(H))
    uv = np.stack(((j + 0.5) * cam.width / W, (i + 0.5) * cam.height / H), -1).reshape(-1, 2)
    r = cam.unproject(uv).reshape(H, W, 3)
    n = np.linalg.norm(r, axis=-1, keepdims=True)
    r = r / np.where(n > 0, n, 1)
    # lens centrality: 1 on the axis, falling to ~0.2 at 60 deg off it
    cen = np.clip(r[..., 2], 0, 1) ** 2
    return r, np.nan_to_num(cen)


def knot_times(traj, t0, t1, spacing):
    """knot times every `spacing` m of travel; the trajectory (poses/ego.npz) is what export_drive publishes as
    drive.json, which does not exist yet when this runs before the publish stage"""
    t = np.asarray(traj.t)
    x, y = traj.poses[:, 0, 3], traj.poses[:, 1, 3]
    arc = np.concatenate(([0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))))
    out = [t0]
    while out[-1] < t1:
        s0 = np.interp(out[-1], t, arc)
        tn = float(np.interp(s0 + spacing, arc, t)) if arc[-1] > s0 + spacing else t1
        out.append(min(t1, max(out[-1] + 0.4, min(tn, out[-1] + 3.0))))
    return np.array(out), t, arc


class Pano:
    """dense accumulators of one knot, fed in batches (one bincount per ~6 M splatted samples)"""

    def __init__(self, W, H):
        self.N = W * H
        self.C = np.zeros((self.N, 4), np.float32)   # premultiplied colour, alpha (weighted sums)
        self.Wf = np.zeros(self.N, np.float32)
        self.Ws = np.zeros(self.N, np.float32)
        # which directions any lens looked at (masked or not), at 1/8 resolution: separates "no lens saw this"
        # (fade the curtain out) from "seen but occluded by a mover or near thing" (a hole, not an edge)
        self.Wv = np.zeros((H // 8) * (W // 8), np.float32)
        self.vshape = (H // 8, W // 8)
        # V14: directions where a mover hid the far field (same 1/8 grid): the hole it leaves in the curtain is filled
        # from the scenery around it instead of showing the sky through a vehicle-shaped window ("ghost panel")
        self.Wm = np.zeros((H // 8) * (W // 8), np.float32)
        self.pend = {"f": [], "s": []}
        self.size = 0

    def add(self, kind, idx, frac, w, col=None):
        for i, f in zip(idx, frac):
            self.pend[kind].append((i, w * f, col))
            self.size += len(i)
        if self.size > 6_000_000:
            self.flush()

    def flush(self):
        for kind, lst in self.pend.items():
            if not lst:
                continue
            i = np.concatenate([x[0] for x in lst])
            w = np.concatenate([x[1] for x in lst])
            if kind == "f":
                self.Wf += np.bincount(i, w, self.N)
                c = np.concatenate([x[2] for x in lst])
                for ch in range(4):
                    self.C[:, ch] += np.bincount(i, w * c[:, ch], self.N)
            else:
                self.Ws += np.bincount(i, w, self.N)
        self.pend = {"f": [], "s": []}
        self.size = 0


def pano_coords(d, W, H, elev):
    """world directions (N, 3) -> (corner indices (4, N), bilinear weights (4, N), ok)"""
    az = np.arctan2(d[:, 1], d[:, 0])
    el = np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
    u = ((0.5 + az / (2 * np.pi)) % 1.0) * W - 0.5
    v = (elev[1] - el) / (elev[1] - elev[0]) * H - 0.5
    ok = (v > -0.5) & (v < H - 0.5)
    u0 = np.floor(u).astype(np.int64)
    v0 = np.floor(v).astype(np.int64)
    fu, fv = u - u0, v - v0
    idx, frac = [], []
    for dv, du, f in ((0, 0, (1 - fu) * (1 - fv)), (0, 1, fu * (1 - fv)), (1, 0, (1 - fu) * fv), (1, 1, fu * fv)):
        vv = np.clip(v0 + dv, 0, H - 1)
        uu = (u0 + du) % W
        idx.append(vv * W + uu)
        frac.append(f)
    return idx, frac, ok


def finish(p, W, H, min_w, elev, feather=48.0):
    """colour, matte (0..1) of one knot"""
    Wf = p.Wf.reshape(H, W)
    Ws = p.Ws.reshape(H, W)
    CA = p.C.reshape(H, W, 4)
    C = CA[..., :3] / np.maximum(CA[..., 3], 1e-9)[..., None]
    cov = np.clip(Wf / min_w, 0, 1)
    a = cov * CA[..., 3] / np.maximum(Wf + Ws, 1e-9)
    # large areas no lens saw at all (small ones are filled below), before any filling
    seen = cv2.resize((p.Wv.reshape(p.vshape) > 0.05).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    nodata = (a < 0.05) & ~seen
    # V14: holes a mover left (a vehicle the lenses never saw past, e.g. a lead truck at constant distance): inpaint
    # colour and alpha from the scenery around (at 1/4 resolution), never where the sky was seen
    mov = cv2.resize((p.Wm.reshape(p.vshape) > 0.05).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    mov = cv2.dilate(mov.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    mhole = mov & (a < 0.5) & (np.clip(Ws / np.maximum(min_w, 1e-9), 0, 1) < 0.35) & ~nodata
    if mhole.any():
        q = 4
        sw, sh = W // q, H // q
        keep = (~mhole).astype(np.float32)
        kw = cv2.resize(keep, (sw, sh), interpolation=cv2.INTER_AREA)
        # downsample only what is outside the hole (a plain area average mixes the hole's zero alpha into its rim)
        small = lambda x: cv2.resize(x * (keep[..., None] if x.ndim == 3 else keep), (sw, sh), interpolation=cv2.INTER_AREA) / \
            np.maximum(kw[..., None] if x.ndim == 3 else kw, 1e-6)  # noqa: E731
        hm = ((kw < 0.999) | (cv2.resize(mhole.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0)).astype(np.uint8)
        c8 = (np.clip(small(C.astype(np.float32)), 0, 1) * 255).astype(np.uint8)
        a8 = (np.clip(small(a.astype(np.float32)), 0, 1) * 255).astype(np.uint8)
        ci = cv2.resize(cv2.inpaint(c8, hm, 4, cv2.INPAINT_TELEA), (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
        ai = cv2.resize(cv2.inpaint(a8, hm, 4, cv2.INPAINT_TELEA), (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
        C = np.where(mhole[..., None], ci, C)
        a = np.where(mhole, np.maximum(a, ai), a)
    # fill small holes (near things occluded the far field; sparse side lenses): normalised blur of colour and
    # alpha from what is there, only where there is scenery around, never into the sky
    for sig in (1.5, 4.0):
        wb = cv2.GaussianBlur(((a > 0.05) * a).astype(np.float32), (0, 0), sig)
        cb = cv2.GaussianBlur((C * a[..., None]).astype(np.float32), (0, 0), sig) / np.maximum(wb, 1e-6)[..., None]
        sb = cv2.GaussianBlur(np.clip(Ws / np.maximum(min_w, 1e-9), 0, 1).astype(np.float32), (0, 0), sig)
        hole = (a < 0.5) & (wb > 0.25) & (sb < 0.35)
        C = np.where(hole[..., None], cb, C)
        a = np.where(hole, np.maximum(a, np.clip(wb * 1.2, 0, 1)), a)
    # below the lowest solid scenery of each column: extend that colour down (the horizon fill); the viewer's road
    # plane test cuts the curtain wherever the ground is nearer
    solid = a > 0.6
    last = np.where(solid.any(0), H - 1 - np.argmax(solid[::-1], 0), -1)
    el_row = elev[1] - (np.arange(H) + 0.5) / H * (elev[1] - elev[0])
    for x in np.nonzero((last >= 0) & (last < H - 1))[0]:
        r = last[x]
        if el_row[r] > 4.0:      # scenery that ends high up (a canopy, a wire): no fill under it
            continue
        src = C[max(0, r - 3):r + 1, x].mean(0)
        low = a[r + 1:, x] < 0.6
        C[r + 1:, x][low] = src
        a[r + 1:, x] = 1.0
    # where the curtain ends because no lens saw that direction (not because the sky starts), fade it out over
    # `feather` px instead of a hard vertical cut; the skyline (scenery next to observed sky) stays crisp
    if nodata.any():
        dist = cv2.distanceTransform((~nodata).astype(np.uint8), cv2.DIST_L2, 5)
        a = a * np.clip(dist / feather, 0, 1)
    # the top rows: scenery taller than the curtain fades out instead of being cut flat
    top = max(2, H // 24)
    a[:top] *= np.linspace(0, 1, top)[:, None]
    # soften the skyline a touch (a hard 1-px edge aliases at the viewer's sampling)
    a = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 0.7)
    return np.clip(np.nan_to_num(C), 0, 1), np.clip(a, 0, 1)


def sky_panorama(scene, elev, W=1024, H=256):
    """the measured sky (sky.png, equirect, u = 0.5 - az / 2 pi, row 0 = zenith) re-mapped to the photo-layers
    sky convention (u = 0.5 + az / 2 pi, v over skyElevation, top-down)"""
    p = scene / "sky.png"
    if not p.is_file():
        return None
    s = cv2.imread(str(p), cv2.IMREAD_COLOR).astype(np.float32)
    sh, sw = s.shape[:2]
    j, i = np.meshgrid(np.arange(W), np.arange(H))
    az = ((j + 0.5) / W - 0.5) * 2 * np.pi
    el = elev[1] - (i + 0.5) / H * (elev[1] - elev[0])
    su = ((0.5 - az / (2 * np.pi)) % 1.0) * sw - 0.5
    sv = (90 - np.maximum(el, 0)) / 180 * sh - 0.5
    return cv2.remap(s, su.astype(np.float32), sv.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--scene", required=True, type=Path)
    ap.add_argument("--t0", type=float, default=None)
    ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--spacing", type=float, default=8.0, help="metres of drive between knots")
    ap.add_argument("--radius", type=float, default=70.0, help="curtain radius (m)")
    ap.add_argument("--start", type=float, default=35.0, help="nearest scenery range on the curtain (m)")
    ap.add_argument("--window", type=float, default=0.6, help="keyframes within +-window s of a knot")
    ap.add_argument("--sigma", type=float, default=0.08, help="time weight sigma (s)")
    ap.add_argument("--width", type=int, default=6144)
    ap.add_argument("--supersample", type=int, default=2, help="colour samples per depth-grid pixel, per axis")
    ap.add_argument("--elev", type=float, nargs=2, default=(-6.0, 36.0))
    ap.add_argument("--exclude-held", type=int, default=0, help="leave out splat_eval's held-out keyframes")
    ap.add_argument("--quality", type=int, default=88)
    ap.add_argument("--preview", type=Path, default=None)
    a = ap.parse_args(argv)
    t_start = time.perf_counter()
    root, scene = a.root.resolve(), a.scene.resolve()
    rig = load_rig(root / "calib/rig.json")
    traj = Trajectory(root / "poses/ego.npz")
    kf = json.loads((root / "depth/keyframes.json").read_text())["frames"]
    allt = [e["t"] for v in kf.values() for e in v]
    t0 = a.t0 if a.t0 is not None else min(allt)
    t1 = a.t1 if a.t1 is not None else max(allt)
    views = view_list(root, t0 - a.window, t1 + a.window + 1e-6)
    if a.exclude_held:
        per = {}
        for v in views:
            per.setdefault(v["cam"], []).append(v)
        held = {(c, v["n"]) for c, vl in per.items() for k, v in enumerate(sorted(vl, key=lambda q: q["t"]))
                if k % a.exclude_held == a.exclude_held // 2}
        views = [v for v in views if (v["cam"], v["n"]) not in held]
    sky_doc = json.loads((scene / "sky.json").read_text()) if (scene / "sky.json").is_file() else {}
    gains = {c: np.array(g, np.float32) for c, g in (sky_doc.get("camera_gains") or {}).items()}
    tk, dt, darc = knot_times(traj, t0, t1, a.spacing)
    W = a.width
    H = int(round(W / 360 * (a.elev[1] - a.elev[0])))
    H += H % 2
    elev = tuple(a.elev)
    front = rig["front"]
    from pipeline.common.rig import T_world_cam
    origins = np.array([T_world_cam(front, float(t), None, traj)[:3, 3] for t in tk])
    panos = {}
    rays = {}
    out = scene / "backdrop"
    out.mkdir(parents=True, exist_ok=True)
    min_w = 0.35          # the curtain weight that counts as full coverage (~ a front-lens pixel seen once on axis)
    written = dict(kb=0.0, done=set())

    def done(k):
        """finish knot k: colour JPEG + matte PNG, drop its accumulators"""
        p = panos.pop(k, None) or Pano(W, H)
        p.flush()
        C, al = finish(p, W, H, min_w, elev)
        ok, buf = cv2.imencode(".jpg", (C[..., ::-1] * 255 + 0.5).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, a.quality])
        atomic_write_bytes(out / f"{k:04d}.jpg", buf.tobytes())
        ok, mb = cv2.imencode(".png", (al * 255 + 0.5).astype(np.uint8))
        atomic_write_bytes(out / f"{k:04d}.png", mb.tobytes())
        written["kb"] += (len(buf) + len(mb)) / 1024
        written["done"].add(k)
        if a.preview and k % max(1, len(tk) // 6) == 0:
            a.preview.mkdir(parents=True, exist_ok=True)
            comp = C * al[..., None] + 0.5 * (1 - al[..., None])
            cv2.imwrite(str(a.preview / f"knot-{k:04d}.jpg"), (comp[..., ::-1] * 255).astype(np.uint8))
    views.sort(key=lambda q: q["t"])
    stats = dict(views=0, far_px=0, sky_px=0)
    for v in views:
        cname, n, tv = v["cam"], int(v["n"]), float(v["t"])
        for k in [k for k in range(len(tk)) if k not in written["done"] and tk[k] < tv - a.window]:
            done(k)
        near_k = np.nonzero(np.abs(tk - tv) <= a.window)[0]
        if not len(near_k):
            continue
        cam = rig[cname]
        if cname not in rays:
            rays[cname] = grid_rays(cam, a.supersample)
        R, cen = rays[cname]
        zp = root / f"depth/{cname}/{n:06d}.npy"
        sp = root / f"masks/semantic/{cname}/{n:06d}.png"
        ip = root / f"data/drive/frames/{cname}/{n:06d}.jpg"
        if not (zp.exists() and sp.exists() and ip.exists()):
            continue
        z = np.load(zp).astype(np.float32)
        sem = cv2.imread(str(sp), cv2.IMREAD_UNCHANGED)
        dp = root / f"masks/dyn/{cname}/{n:06d}.png"
        dyn = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED) > 0 if dp.exists() else np.zeros_like(sem, bool)
        GS = (GRID[0] * a.supersample, GRID[1] * a.supersample)
        img = cv2.resize(cv2.imread(str(ip), cv2.IMREAD_COLOR), GS, interpolation=cv2.INTER_AREA)
        if a.supersample > 1:     # colour at ss x the grid; depth and labels nearest-upsampled
            up = lambda q: cv2.resize(q, GS, interpolation=cv2.INTER_NEAREST)  # noqa: E731
            z, sem, dyn = up(z), up(sem), up(dyn.astype(np.uint8)) > 0
        col = img[..., ::-1].astype(np.float32) / 255 * gains.get(cname, 1.0)
        lens_ok = np.isfinite(R[..., 0]) & (sem != 255) & (R[..., 2] > 0.08)
        # away from the lens border and the car body (vignette, A-pillar and roof edges are not scenery)
        lens_ok = cv2.erode(lens_ok.astype(np.uint8), np.ones((12 * a.supersample + 1,) * 2, np.uint8)) > 0
        mover = cv2.dilate((dyn | np.isin(sem, list(MOVERS))).astype(np.uint8), np.ones((7 * a.supersample,) * 2, np.uint8)) > 0
        lens_bad = lens_artefacts(root, cname, n)     # V14: raindrops / dirt / vignette edges are not scenery or sky
        if lens_bad is not None:
            lens_ok &= ~(cv2.resize(lens_bad.astype(np.uint8), GS, interpolation=cv2.INTER_NEAREST) > 0)
        # depth 0 = invalid (edges) or > 150 m: take the largest depth around; nothing around = far
        zf = np.where(z > 0, z, cv2.dilate(z, np.ones((9 * a.supersample,) * 2, np.uint8)))
        zf = np.where(zf > 0, zf, FAR_INF)
        is_sky = (sem == SKY) & lens_ok
        is_sky = cv2.erode(is_sky.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        # scenery fades onto the curtain between 0.6 and 1.2 x --start (no hard cut where the depth crosses it)
        far = lens_ok & ~mover & (sem != SKY) & (zf >= 0.6 * a.start)
        T = v["T"]
        Rw, Cw = T[:3, :3], T[:3, 3]
        w_px = (cen * LENS_PREF.get(cname, 0.5)).astype(np.float64)
        if far.any():
            r = R[far]
            P = Cw + (r / r[:, 2:3] * zf[far][:, None]) @ Rw.T
            q = np.clip((zf[far] - 0.6 * a.start) / (0.6 * a.start), 0, 1)
            q = (q * q * (3 - 2 * q))[:, None]
            cf = np.concatenate((col[far] * q, q), 1)
            wf = w_px[far]
        st = 4 * a.supersample
        dv = R[::st, ::st][lens_ok[::st, ::st]] @ Rw.T
        wv = w_px[::st, ::st][lens_ok[::st, ::st]]
        mv_s = (mover & lens_ok)[::st, ::st]
        dm = R[::st, ::st][mv_s] @ Rw.T
        wm = w_px[::st, ::st][mv_s]
        if is_sky.any():
            ds = R[is_sky] @ Rw.T
            ws = w_px[is_sky]
        for k in near_k:
            wt = float(np.exp(-((tk[k] - tv) / a.sigma) ** 2))
            if wt < 1e-3:
                continue
            p = panos.setdefault(k, Pano(W, H))
            if far.any():
                d = P - origins[k]
                horiz = np.hypot(d[:, 0], d[:, 1])
                keep = horiz >= a.start * 0.5
                idx, frac, ok = pano_coords(d[keep], W, H, elev)
                m = ok
                p.add("f", [i[m] for i in idx], [f[m] for f in frac], (wf[keep] * wt)[m], cf[keep][m])
                stats["far_px"] += int(m.sum())
            vh, vw = p.vshape
            idx, frac, ok = pano_coords(dv, vw, vh, elev)
            p.Wv += np.bincount(idx[0][ok], (wv * wt)[ok], vh * vw).astype(np.float32)
            if len(dm):
                idx, frac, ok = pano_coords(dm, vw, vh, elev)
                p.Wm += np.bincount(idx[0][ok], (wm * wt)[ok], vh * vw).astype(np.float32)
            if is_sky.any():
                idx, frac, ok = pano_coords(ds, W, H, elev)
                p.add("s", [i[ok] for i in idx], [f[ok] for f in frac], (ws * wt)[ok])
                stats["sky_px"] += int(ok.sum())
        stats["views"] += 1
    for k in range(len(tk)):
        if k not in written["done"]:
            done(k)
    kb = written["kb"]
    sky = sky_panorama(scene, (-12.0, 82.0))
    if sky is not None:
        ok, buf = cv2.imencode(".jpg", np.clip(sky, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])
        atomic_write_bytes(out / "sky.jpg", buf.tobytes())
    pans, bases = [], []
    prev = None
    for k, t in enumerate(tk):
        o = origins[k]
        pans.append(dict(id=k, t=round(float(t), 4), origin=[round(float(x), 3) for x in o], radius=a.radius,
                         sky="backdrop/sky.jpg" if sky is not None else f"backdrop/{k:04d}.jpg",
                         rgb=f"backdrop/{k:04d}.jpg", matte=f"backdrop/{k:04d}.png"))
        Tf = T_world_cam(front, float(t), None, traj)
        bases.append(dict(t=round(float(t), 4), n=k, s=round(float(np.interp(t, dt, darc)), 3),
                          pose=[*(round(float(x), 4) for x in Tf[:3, 3]), *(round(q, 6) for q in quat_xyzw(Tf[:3, :3]))],
                          pano=k, prev=prev, next=k + 1 if k + 1 < len(tk) else None))
        prev = k
    doc = dict(format="photo-layers", version=1, contentRevision=1, interval=[round(float(tk[0]), 4), round(float(tk[-1]), 4)],
               units="m", world="drive frame (z up), same as drive.json", drive="drive.json",
               skyElevation=[-12.0, 82.0], backdropElevation=list(elev),
               backdropRange=dict(startM=a.start, splatFadeM=[60, 118], reference="horizontal-eye-range"),
               bases=dict(front=bases), panoramas=pans, cutouts=[], movers={},
               # the viewer's measured sky (sky.json) matches the photographs better than the photo-sky path's
               # grade (front held-out views: sky R +0.03 with it), so only the backdrop is on by default
               defaultLayers=["backdrop"],
               producer=dict(tool="pipeline/lite/backdrop.py", spacing_m=a.spacing, window_s=a.window, sigma_s=a.sigma,
                             exclude_held=a.exclude_held, views=stats["views"]))
    atomic_write_json(scene / "ibr.json", doc, indent=1)
    res = dict(knots=len(tk), interval=doc["interval"], size=[W, H], MB=round(kb / 1024, 1),
               seconds=round(time.perf_counter() - t_start, 1), **stats)
    print(json.dumps(res))
    return res


if __name__ == "__main__":
    main()
