"""VOBJ: surrounding vehicles as objects refined over the whole drive (object-centric, OmniRe / Street-Gaussians
style canonical splats; the V10 rigid layer generalised to every well-seen vehicle).

    python -m pipeline.lite.vobj all --root $RS --scene <scene> [--work W] [--only 7,12]
    python -m pipeline.lite.vobj crops|fit|export|score|sheets|orbit ...

Reads (read-only) calib/rig.json, poses/ego.npz, depth/keyframes.json, data/drive/cams/<cam>.json,
data/drive/frames/<cam>/<n>.jpg (native JPEGs), masks/{semantic,dyn,lens}/<cam>/<n>.png, depth/<cam>/<n>.npy,
<scene>/objects.json (tracks, sizes, texture paint; vehicles.py + vehicle_tex.py), work-splat/*/summary.json
(per-lens colour gain / bias of the static fit: the objects are fitted in the front lens's colours like the map).

Instead of pasting the best photo of each face onto a box (vehicle_tex), every vehicle is one object in its own
frame (x forward, y left, z up, origin on the ground under the box centre) that every view refines:

1. crops: for every keyframe view (all six lenses, whole drive) and every vehicle there, an object-centred
   virtual pinhole looking at the box (native JPEG resolution, capped) is resampled; its pixels are labelled
   own (vehicle classes / dyn instance inside this box's projection, depth consistent), free (in front of
   nothing, not a vehicle: the object must be transparent there) or ignore (occluders nearer than the box,
   other vehicles, mask edges, lens artefacts, outside the lens). Evidence = views with >= --min-px own pixels;
   the sides seen (rear / front / left / right faces turned >= 0.35 to a camera). Every --holdout-th keyframe
   per lens is held out (the evaluation views).
2. fit (vehicles with >= --min-views views and >= --min-sides sides): canonical gaussians initialised from a
   procedural body template (sedan / SUV / van / pickup / box truck / bus: lofted side profile, tumblehome,
   glasshouse, wheels; scaled to the measured box, clamped to the kind like the viewer) in the measured paint,
   then fitted to all views at once: composite render over the photo (L1 + SSIM) on own + free pixels, alpha
   to 1 on own and to 0 on free (silhouette), a learned box scale (+-25 %), and a per-time pose correction
   (dx, dy, dyaw at every capture time; smoothness prior on its second difference, small-magnitude prior):
   the track is refined with the object. Views are capture-time posed (frame time + the lens's clock offset).
3. completion: a gaussian counts as observed when a training view saw its side (template normal turned >= 0.25 to
   the camera) and it projected onto own pixels; an unobserved gaussian whose mirror across the long axis was
   observed takes its colour (prov 1 = predicted); beyond that the template's paint stays (prov 1).
4. export: <scene>/vehicles/obj/<id>.ply (contract PLY in the object frame, `prov` per gaussian) and in
   objects.json per object `vobj` {file, views, sides, observed share, predicted share, scale, pose_rms} and the
   refined track (`track` replaced; the original in `track_raw`). The viewer draws these objects as splats along
   their tracks in every mode; the rest keep the clean template + photo faces.
5. eval: held-out crops of the fitted vehicles: PSNR / SSIM / LPIPS on own pixels and on the whole crop's known
   pixels (own + free, so spill onto the road counts) for: the current approach (template + the vehicle_tex
   photo faces by box projection + paint; a splat proxy of what the viewer draws), the template + paint
   fallback, the object (refined track) and the object on the raw track.
"""
import argparse
import io
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common import rig as crig  # noqa: E402
from pipeline.lite.common import GRID, atomic_write_bytes, atomic_write_json, save_small_png  # noqa: E402

CAMS = ["front", "left_pillar", "right_pillar", "left_repeater", "right_repeater", "back"]  # splat_fit's order
VEH = (13, 14, 15, 16)
FACES = ("rear", "front", "left", "right")
FACE_N = {"rear": (-1, 0), "front": (1, 0), "left": (0, 1), "right": (0, -1)}
OWN, FREE, CAND = 1, 2, 3   # CAND: pixels of this vehicle's units outside its box's projection (registration only)
SH_C0 = 0.28209479177387814
BOX_LIM = 0.1   # the learned box scale stays within +-10 % of the kind-clamped measured box


# ---------------------------------------------------------------------------------------------- body templates
# plausible length, width, height per kind (m), as viewer/src/render/vehicles.ts DIMS
DIMS = {
    "saloon": ((4.4, 5.0), (1.8, 1.95), (1.38, 1.5)), "coupe": ((4.4, 4.9), (1.8, 1.95), (1.3, 1.42)),
    "suv": ((4.4, 4.95), (1.82, 1.98), (1.6, 1.8)), "offroad": ((4.6, 5.0), (1.86, 2.0), (1.8, 1.96)),
    "van": ((4.9, 5.25), (1.9, 2.0), (1.72, 1.82)), "pickup": ((5.3, 5.9), (1.92, 2.05), (1.82, 1.95)),
    "bus": ((10, 13.5), (2.45, 2.6), (3.0, 3.4)), "lorry": ((7, 12), (2.4, 2.55), (3.0, 3.9)),
}


def vehicle_kind(name, cls, size):
    """viewer/src/render/vehicles.ts vehicleKind, in Python"""
    import re
    n, c = (name or "").lower(), (cls or "").lower()
    h = size[2] if size else 1.45
    if c == "bus" or re.search(r"\bbus\b", n):
        return "bus"
    if "pickup" in n:
        return "pickup"
    if re.search(r"lorry|semi|box truck|\bhgv\b", n):
        return "lorry"
    if c == "truck" or re.search(r"\btruck\b", n):
        return "pickup" if (size[2] if size else 3) < 2.45 else "lorry"
    if re.search(r"minivan|\bvan\b", n):
        return "van"
    if re.search(r"off-?roader|jeep", n):
        return "offroad"
    if re.search(r"suv|crossover", n):
        return "suv"
    if "coupe" in n:
        return "coupe"
    if re.search(r"sedan|saloon|tesla|hatch", n):
        return "saloon"
    return "offroad" if h >= 1.85 else "suv" if h >= 1.6 else "saloon"


def kind_dims(kind, size):
    d = DIMS[kind]
    return [float(np.clip(size[i] if size else sum(d[i]) / 2, *d[i])) for i in range(3)]


# side profiles: (u from rear 0 to front 1, roof height / H); belt = beltline / H; taper = roof half-width / W/2
PROFILE = {
    "saloon": dict(p=[(0, .52), (.03, .64), (.2, .68), (.33, .95), (.4, 1), (.6, 1), (.73, .7), (.96, .6), (1, .44)],
                   belt=.62, taper=.78, cabin=(.3, .76), bot=.2, wheel=(.18, .82, .33), round=.1),
    "suv": dict(p=[(0, .48), (.02, .9), (.08, 1), (.66, 1), (.79, .72), (.97, .63), (1, .46)],
                belt=.6, taper=.85, cabin=(.03, .8), bot=.22, wheel=(.18, .82, .36), round=.08),
    "van": dict(p=[(0, .46), (.02, .93), (.06, 1), (.72, 1), (.86, .66), (.98, .58), (1, .46)],
                belt=.58, taper=.88, cabin=(.03, .87), bot=.2, wheel=(.17, .83, .34), round=.07),
    "pickup": dict(p=[(0, .58), (.37, .58), (.39, .97), (.41, 1), (.62, 1), (.72, .69), (.97, .63), (1, .47)],
                   belt=.6, taper=.85, cabin=(.38, .73), bot=.25, wheel=(.18, .8, .4), round=.05),
    "lorry": dict(p=[(0, 1), (.79, 1), (.8, .8), (.84, .78), (.97, .7), (1, .5)],
                  belt=.5, taper=.98, cabin=(.8, 1.0), bot=.38, wheel=(.15, .87, .5), round=.0),
    "bus": dict(p=[(0, .96), (.02, 1), (.98, 1), (1, .92)],
                belt=.42, taper=.97, cabin=(.0, 1.0), bot=.32, wheel=(.2, .82, .5), round=.0),
}
PROFILE["coupe"] = PROFILE["saloon"]
PROFILE["offroad"] = PROFILE["suv"]
TEMPLATE_KIND = {"saloon": "sedan", "coupe": "sedan", "suv": "SUV", "offroad": "SUV", "van": "van",
                 "pickup": "pickup", "lorry": "box truck", "bus": "bus"}


def template(kind, L, W, H, paint, n_target=11000):
    """surface samples of the body: xyz (N,3) in the vehicle frame, normals, rgb, part (0 body, 1 glass, 2 wheel),
    spacing s. Procedural (no third-party mesh)."""
    P = PROFILE[kind]
    prof = np.array(P["p"], float)
    top = lambda u: np.interp(u, prof[:, 0], prof[:, 1]) * H  # noqa: E731
    belt, bot = P["belt"] * H, P["bot"] * (H / 1.5 if kind not in ("lorry", "bus") else 1.0)
    bot = min(bot, 0.5)
    area = 2 * L * (0.75 * H) + L * W + 2 * W * H
    s = float(np.clip(math.sqrt(area / n_target), 0.03, 0.1))

    def halfw(u, z):
        w = W / 2 * np.where(z > belt, 1 - (1 - P["taper"]) * np.clip((z - belt) / max(H - belt, 1e-3), 0, 1), 1.0)
        r = P["round"]
        if r > 0:
            e = np.clip((np.abs(u - 0.5) * 2 - (1 - r)) / r, 0, 1)
            w = w * np.sqrt(np.clip(1 - 0.6 * e ** 2, 0, 1))
        return w

    pts, nrm, part = [], [], []
    xs = np.arange(-L / 2 + s / 2, L / 2, s)
    u = xs / L + 0.5
    # sides
    for sgn in (1, -1):
        for x, uu in zip(xs, u):
            zt = top(uu)
            zz = np.arange(bot, zt, s)
            if not len(zz):
                continue
            w = halfw(uu, zz)
            pts.append(np.c_[np.full_like(zz, x), sgn * w, zz])
            tilt = np.where(zz > belt, (1 - P["taper"]) * W / 2 / max(H - belt, 1e-3), 0)
            nn = np.c_[np.zeros_like(zz), np.full_like(zz, sgn), tilt]
            nrm.append(nn / np.linalg.norm(nn, axis=1, keepdims=True))
            c0, c1 = P["cabin"]
            glass = (zz > belt + 0.04 * H) & (zz < zt - 0.05 * H) & (uu > c0 + 0.02) & (uu < c1 - 0.02)
            if kind == "lorry":
                glass = (zz > 0.5 * H) & (zz < 0.76 * H) & (uu > 0.83) & (uu < 0.97)
            if kind == "bus":
                glass = (zz > 0.45 * H) & (zz < 0.86 * H) & (uu > 0.04) & (uu < 0.96)
            part.append(np.where(glass, 1, 0))
    # roof / bonnet / boot along the profile's arc length (covers the steep windscreens too)
    ua = np.linspace(0, 1, 2000)
    za = top(ua)
    xa = (ua - 0.5) * L
    seg = np.hypot(np.diff(xa), np.diff(za))
    arc = np.r_[0, np.cumsum(seg)]
    for a in np.arange(s / 2, arc[-1], s):
        k = min(np.searchsorted(arc, a), len(xa) - 1)
        x, z = xa[k], za[k]
        k0, k1 = max(k - 3, 0), min(k + 3, len(xa) - 1)
        dx, dz = xa[k1] - xa[k0], za[k1] - za[k0]
        nn = np.array([-dz, 0, dx])
        nn /= np.linalg.norm(nn) + 1e-9
        w = float(halfw(ua[k], np.array([z]))[0])
        ys = np.arange(-w + s / 2, w, s)
        pts.append(np.c_[np.full_like(ys, x), ys, np.full_like(ys, z)])
        nrm.append(np.tile(nn, (len(ys), 1)))
        steep = abs(nn[0]) > 0.45 and z > belt
        if kind == "lorry":
            steep = False
        part.append(np.full(len(ys), 1 if steep else 0))
    # ends
    for sgn, uu in ((1, 1.0), (-1, 0.0)):
        zt = top(uu - sgn * 1e-3)
        for z in np.arange(bot, zt, s):
            w = float(halfw(uu - sgn * 0.01, np.array([z]))[0])
            ys = np.arange(-w + s / 2, w, s)
            pts.append(np.c_[np.full_like(ys, sgn * L / 2), ys, np.full_like(ys, z)])
            nrm.append(np.tile([sgn, 0, 0.], (len(ys), 1)))
            glass = (kind == "lorry" and sgn > 0 and 0.5 * H < z < 0.76 * H) or (kind == "bus" and 0.4 * H < z < 0.9 * H)
            part.append(np.full(len(ys), 1 if glass else 0))
    # underbody (dark, seen from low cameras only) skipped; wheels: discs just outside the body
    fu, ru, rad = P["wheel"]
    rad = min(rad * (H / 1.5 if kind not in ("lorry", "bus") else 1), 0.55)
    for uu in (fu, ru):
        for sgn in (1, -1):
            xc = (uu - 0.5) * L
            g = np.arange(-rad, rad, s * 0.8)
            gx, gz = np.meshgrid(g, g)
            k = gx ** 2 + gz ** 2 < rad ** 2
            n = int(k.sum())
            pts.append(np.c_[xc + gx[k], np.full(n, sgn * (W / 2 + 0.01)), rad + gz[k]])
            nrm.append(np.tile([0, sgn, 0.], (n, 1)))
            part.append(np.full(n, 2))
    xyz = np.concatenate(pts).astype(np.float32)
    nrm = np.concatenate(nrm).astype(np.float32)
    part = np.concatenate(part).astype(np.uint8)
    xyz[:, 2] = np.maximum(xyz[:, 2], 0.02)
    paint = np.asarray(paint, np.float32)
    shade = np.where(nrm[:, 2] > 0.5, 1.0, 0.9) * np.where(xyz[:, 2] < 0.45 * H, 0.82, 1.0)
    rgb = paint[None] * shade[:, None]
    rgb[part == 1] = [0.07, 0.08, 0.09]
    rgb[part == 2] = [0.05, 0.05, 0.05]
    return dict(xyz=xyz, nrm=nrm, rgb=rgb.astype(np.float32), part=part, s=s)


def quat_from_normal(n):
    """(w,x,y,z) rotating +z onto n"""
    z = np.array([0, 0, 1.0])
    v = np.cross(np.broadcast_to(z, n.shape), n)
    c = n @ z
    q = np.c_[1 + c, v]
    bad = c < -0.9999
    q[bad] = [0, 1, 0, 0]
    return (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)


def hex_rgb(h, fallback=(0.45, 0.47, 0.5)):
    try:
        return [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    except Exception:
        return list(fallback)


NAMED = [("burgundy", "#5c1520"), ("maroon", "#5c1520"), ("red", "#9a161f"), ("navy", "#1b2848"),
         ("dark blue", "#1b2848"), ("blue", "#2a4c86"), ("white", "#d9dadb"), ("black", "#151618"),
         ("silver", "#a9adb1"), ("grey", "#666b70"), ("gray", "#666b70"), ("green", "#2f4b36"),
         ("beige", "#b3a486"), ("brown", "#4c3929"), ("yellow", "#caa42b"), ("orange", "#c4591b")]


def paint_of(o):
    tx = o.get("texture") or {}
    if tx.get("paint"):
        return hex_rgb(tx["paint"])
    n = (o.get("name") or "").lower()
    for k, h in NAMED:
        if k in n:
            return hex_rgb(h)
    return [0.45, 0.47, 0.5]


# ---------------------------------------------------------------------------------------------- geometry helpers
def gsmooth(t, v, sigma):
    t = np.asarray(t, float)
    w = np.exp(-0.5 * ((t[:, None] - t[None]) / sigma) ** 2)
    return (w @ np.asarray(v, float)) / w.sum(1)


def canonical_yaw(tr):
    """one orientation over the whole track (an object frame must not flip front for rear): the tracker's box yaw
    is only known mod pi and lags in turns. A vehicle that never moves faster than 3 m/s (positions smoothed 1 s)
    keeps one yaw (the axial mean of its box yaws); a moving one takes its direction of travel (blended in from 2 to
    4 m/s), the box yaw mod pi nearest the last sample elsewhere."""
    t = np.asarray(tr["t"], float)
    yaw = np.asarray(tr["yaw"], float)
    if len(t) < 3:
        return yaw
    xs, ys = gsmooth(t, tr["x"], 1.0), gsmooth(t, tr["y"], 1.0)
    vx, vy = np.gradient(xs, t), np.gradient(ys, t)
    sp = np.hypot(vx, vy)
    ax = 0.5 * np.arctan2(np.sin(2 * yaw).mean(), np.cos(2 * yaw).mean())
    ax = ax + np.pi * np.round((yaw[0] - ax) / np.pi)
    if sp.max() < 3:
        return np.full_like(yaw, ax)
    hv = np.arctan2(vy, vx)
    out = np.zeros_like(yaw)
    ref = hv[np.argmax(sp)]
    for i in range(len(t)):
        y0 = yaw[i] + np.pi * np.round((ref - yaw[i]) / np.pi)       # box yaw mod pi, nearest the reference
        w = np.clip((sp[i] - 2) / 2, 0, 1)
        d = (hv[i] - y0 + np.pi) % (2 * np.pi) - np.pi
        if w > 0 and abs(d) > np.pi / 2:                                # travel opposes the box: flip it
            y0 = y0 + np.pi
            d = (hv[i] - y0 + np.pi) % (2 * np.pi) - np.pi
        out[i] = y0 + w * d
        ref = out[i]
    return gsmooth(t, np.unwrap(out), 0.2)


def track_pose(o, t):
    tr = o["track"]
    x, y, z = (float(np.interp(t, tr["t"], tr[k])) for k in ("x", "y", "z"))
    if "_cyaw" not in o:
        o["_cyaw"] = canonical_yaw(tr)
    yaw = float(np.interp(t, tr["t"], o["_cyaw"]))
    st = float(np.interp(t, tr["t"], tr.get("state", [0] * len(tr["t"]))))
    return np.array([x, y, z, yaw]), st


def obj_to_world(P, pose):
    c, s = math.cos(pose[3]), math.sin(pose[3])
    P = np.atleast_2d(P)
    return np.c_[P[:, 0] * c - P[:, 1] * s + pose[0], P[:, 0] * s + P[:, 1] * c + pose[1], P[:, 2] + pose[2]]


def box_corners(L, W, H):
    return np.array([[sx * L / 2, sy * W / 2, z] for sx in (-1, 1) for sy in (-1, 1) for z in (0, H)], float)


def look_rot(d):
    """R (3x3, columns = virtual camera axes in the physical camera frame) looking along d, image x ~ physical x"""
    z = d / np.linalg.norm(d)
    up = np.array([0, 1.0, 0])  # camera y is down
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)


class Ctx:
    def __init__(self, root, scene):
        self.root, self.scene = Path(root), Path(scene)
        self.rig = crig.load_rig(self.root / "calib/rig.json")
        self.traj = crig.Trajectory(self.root / "poses/ego.npz")
        self.kf = json.loads((self.root / "depth/keyframes.json").read_text())["frames"]
        self.ftime = {c: {r["n"]: r["t"] for r in json.loads((self.root / f"data/drive/cams/{c}.json").read_text())}
                      for c in self.kf if (self.root / f"data/drive/cams/{c}.json").exists()}
        self.objects = json.loads((self.scene / "objects.json").read_text())["objects"]
        self.gain, self.bias = lens_colour(self.root)

    def Tcw(self, cam, t):
        return np.linalg.inv(crig.T_world_cam(self.rig[cam], t, None, self.traj))

    def t_capture(self, cam, t):
        return float(self.rig[cam].row_time(t, self.rig[cam].height / 2))


def lens_colour(root):
    """per-lens colour model of the static fit (render = gain * splat + bias, front = identity): mean over windows"""
    gs, bs = [], []
    for p in sorted(Path(root).glob("work-splat/*/summary.json")):
        try:
            s = json.loads(p.read_text())
            if s.get("colour_model") == "render" and s.get("gain"):
                gs.append(s["gain"])
                bs.append(s["bias"])
        except Exception:
            pass
    if not gs:
        return {c: np.ones(3, np.float32) for c in CAMS}, {c: np.zeros(3, np.float32) for c in CAMS}
    g, b = np.mean(gs, 0), np.mean(bs, 0)
    return ({c: g[i].astype(np.float32) for i, c in enumerate(CAMS)}, {c: b[i].astype(np.float32) for i, c in enumerate(CAMS)})


# ---------------------------------------------------------------------------------------------- 1. crops
def crop_view(ctx, cam_name, n, t, img, sem, dyn, depth, lens, objs_here, a, held):
    """per vehicle in objs_here [(o, pose, dims)], its labelled object-centred crop (or None)"""
    cam = ctx.rig[cam_name]
    # the track's own time convention (vehicles.py, vehicle_tex.py): a detection is stamped with its frame time t and
    # placed with the camera's pose at its capture time (row_time); so the box is queried at t, the camera at row_time
    tc = float(t)
    Tcw = ctx.Tcw(cam_name, t)
    Cw = np.linalg.inv(Tcw)[:3, 3]
    out = []
    # every vehicle's box in this camera (for the other-vehicle test)
    boxes = []
    seen = {}
    for o, pose, dims, obs in objs_here:
        Pw = obj_to_world(box_corners(*dims), pose)
        Pc = Pw @ Tcw[:3, :3].T + Tcw[:3, 3]
        boxes.append((o, pose, dims, Pw, Pc))
        seen[id(o)] = obs
    gx_scale, gy_scale = GRID[0] / cam.width, GRID[1] / cam.height
    for o, pose, dims, Pw, Pc in boxes:
        if not seen[id(o)]:
            continue
        cen = Pc.mean(0)
        rng = float(np.linalg.norm(cen))
        if cen[2] < 0.5 or rng > a.max_range or rng < 1.5:
            continue
        uvc, okc = cam.project(cen[None])
        if not okc[0]:
            continue
        R = look_rot(cen)
        Pv = Pc @ R           # virtual camera coords (columns of R = virtual axes in physical frame)
        if (Pv[:, 2] < 0.3).any():
            continue
        tx, ty = Pv[:, 0] / Pv[:, 2], Pv[:, 1] / Pv[:, 2]
        e = max(np.abs(tx).max(), np.abs(ty).max()) * 1.18 + 0.01
        # native pixels per unit tangent at the centre
        d = 0.01
        q1, _ = cam.project((R @ np.array([d, 0, 1.0]))[None])
        q0 = uvc
        ppr = float(np.linalg.norm(q1[0] - q0[0]) / d)
        S = int(np.clip(2 * e * ppr, 0, a.max_px))
        if S < a.min_crop:
            continue
        S = S + (S % 2)
        f = S / (2 * e)
        K = np.array([[f, 0, S / 2], [0, f, S / 2], [0, 0, 1.0]])
        mx, my, _ = crig.undistort_maps(cam, K, (S, S), R=R)
        ok = mx >= 0
        if ok.mean() < 0.5:
            continue
        rgb = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        gx = np.where(ok, (mx + 0.5) * gx_scale - 0.5, -1).astype(np.float32)
        gy = np.where(ok, (my + 0.5) * gy_scale - 0.5, -1).astype(np.float32)
        near = lambda m: cv2.remap(m, gx, gy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)  # noqa: E731
        s_c = near(sem)
        d_c = near(dyn) if dyn is not None else np.zeros((S, S), np.uint16)
        z_c = near(depth) if depth is not None else np.zeros((S, S), np.float32)
        l_c = near(lens.astype(np.uint8)) > 0 if lens is not None else np.zeros((S, S), bool)
        # ranges along each crop ray (DA z-depth is the physical camera's z)
        yy, xx = np.mgrid[:S, :S]
        rays = np.stack([(xx + 0.5 - S / 2) / f, (yy + 0.5 - S / 2) / f, np.ones((S, S))], -1) @ R.T
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        rng_px = np.where(z_c > 0, z_c / np.maximum(rays[..., 2], 1e-3), 0)

        def hull_mask(Pc_, dil=0):
            Pv_ = Pc_ @ R
            if (Pv_[:, 2] < 0.2).any():
                return None
            uv = np.c_[Pv_[:, 0] / Pv_[:, 2] * f + S / 2, Pv_[:, 1] / Pv_[:, 2] * f + S / 2]
            m = np.zeros((S, S), np.uint8)
            cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1)
            if dil:
                m = cv2.dilate(m, np.ones((2 * dil + 1, 2 * dil + 1), np.uint8))
            return m > 0

        hull = hull_mask(Pc, dil=max(2, S // 40))
        r_all = np.linalg.norm(Pc, axis=1)
        rmin, rmax = r_all.min(), r_all.max()
        m = max(1.5, 0.15 * rmin)
        veh = np.isin(s_c, VEH) | (d_c > 0)
        # vehicle units: dyn instances, and connected blobs of the remaining vehicle pixels; each unit goes to the
        # box whose projection holds most of it (ties by depth), never split between two
        others = []
        for o2, _, _, _, Pc2 in boxes:
            if o2 is o:
                continue
            h2 = hull_mask(Pc2, dil=max(2, S // 40))
            if h2 is not None and h2.any():
                r2 = np.linalg.norm(Pc2, axis=1)
                others.append((h2, r2.min(), r2.max()))
        units = []
        for iid in np.unique(d_c[veh]):
            if iid:
                units.append(veh & (d_c == iid))
        rest = (veh & (d_c == 0)).astype(np.uint8)
        if rest.any():
            ncc, cc = cv2.connectedComponents(rest, connectivity=8)
            units += [cc == j for j in range(1, ncc)]
        own = np.zeros((S, S), bool)
        cand = np.zeros((S, S), bool)
        mid = 0.5 * (rmin + rmax)
        for u_ in units:
            area = u_.sum()
            if area < 6:
                continue
            ov = (u_ & hull).sum() / area
            if ov < 0.5:
                continue
            rr = rng_px[u_ & hull]
            rr = rr[rr > 0]
            rmed = float(np.median(rr)) if len(rr) else mid
            if not (rmin - m < rmed < rmax + m):
                continue
            mine = True
            for h2, a2, b2 in others:
                ov2 = (u_ & h2).sum() / area
                if ov2 >= 0.8 * ov and abs(rmed - 0.5 * (a2 + b2)) < abs(rmed - mid):
                    mine = False
                    break
            if mine:
                own |= u_ & hull
                cand |= u_ & ~hull
        ignore = ~ok | l_c
        for h2, a2, b2 in others:   # other vehicles' boxes over vehicle pixels: theirs, not free
            ignore |= h2 & veh & ~own
        occl = (rng_px > 0) & (rng_px < rmin - m) & ~own
        ignore |= occl
        free = ~veh & ~ignore
        ignore |= veh & ~own & ~cand
        # mask edges are on the 724 grid: an edge band of about one grid pixel is ignored
        band = max(1, int(round(0.6 * f / ppr / gx_scale)))   # one 724-grid pixel in crop pixels
        k = np.ones((2 * band + 1, 2 * band + 1), np.uint8)
        edge = (cv2.dilate(own.astype(np.uint8), k) > 0) & ~(cv2.erode(own.astype(np.uint8), k) > 0)
        lab = np.zeros((S, S), np.uint8)
        lab[free & ~edge] = FREE
        lab[own & ~edge & ~ignore] = OWN
        lab[cand & ~own & ok] = CAND
        n_own = int((lab == OWN).sum())
        # sides seen: faces whose outward normal is turned to the camera
        yaw = pose[3]
        to_cam = Cw[:2] - pose[:2]
        to_cam = to_cam / (np.linalg.norm(to_cam) + 1e-9)
        sides = []
        for fname, (nx, ny) in FACE_N.items():
            nw = np.array([nx * math.cos(yaw) - ny * math.sin(yaw), nx * math.sin(yaw) + ny * math.cos(yaw)])
            if nw @ to_cam > 0.35:
                sides.append(fname)
        Tvw = np.eye(4)
        Tvw[:3, :3] = R.T @ Tcw[:3, :3]
        Tvw[:3, 3] = R.T @ Tcw[:3, 3]
        out.append(dict(id=o["id"], cam=cam_name, n=int(n), t=float(t), tc=tc, held=bool(held), S=S, K=K, Tvw=Tvw,
                        rgb=cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tobytes(),
                        lab=cv2.imencode(".png", lab)[1].tobytes(), n_own=n_own, sides=sides, range=rng,
                        pose=pose.tolist()))
    return out


def run_crops(ctx, a, work):
    objs = [o for o in ctx.objects if o.get("class") in ("car", "truck", "bus")]
    if a.only:
        keep = {int(x) for x in a.only.split(",")}
        objs = [o for o in objs if int(o["id"]) in keep]
    dims = {o["id"]: kind_dims(vehicle_kind(o.get("name"), o.get("class"), o.get("size")), o.get("size")) for o in objs}
    per = {o["id"]: [] for o in objs}
    t0 = time.time()
    nv = 0
    for cam_name in [c for c in CAMS if c in ctx.kf]:
        cam = ctx.rig[cam_name]
        ents = [e for e in ctx.kf[cam_name] if (ctx.root / f"depth/{cam_name}/{e['n']:06d}.npy").exists()
                and (ctx.root / f"masks/semantic/{cam_name}/{e['n']:06d}.png").exists()]
        for k, e in enumerate(ents):
            n = e["n"]
            t = ctx.ftime.get(cam_name, {}).get(n, e["t"])
            tc = float(t)
            here = []
            for o in objs:
                if not (o["t_first"] - 0.05 <= tc <= o["t_last"] + 0.05):
                    continue
                pose, st = track_pose(o, tc)
                # coasted (the tracker did not see it then): the box is a guess; it still competes for pixels
                here.append((o, pose, dims[o["id"]], st <= a.max_state))
            if not here:
                continue
            img = cv2.imread(str(ctx.root / f"data/drive/frames/{cam_name}/{n:06d}.jpg"), cv2.IMREAD_COLOR)
            if img is None:
                continue
            if img.shape[1] != cam.width:
                img = cv2.resize(img, (cam.width, cam.height), interpolation=cv2.INTER_AREA)
            sem = cv2.imread(str(ctx.root / f"masks/semantic/{cam_name}/{n:06d}.png"), cv2.IMREAD_UNCHANGED)
            dp = ctx.root / f"masks/dyn/{cam_name}/{n:06d}.png"
            dyn = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED) if dp.exists() else None
            depth = np.load(ctx.root / f"depth/{cam_name}/{n:06d}.npy").astype(np.float32)
            lp = ctx.root / f"masks/lens/{cam_name}/{n:06d}.png"
            lens = (cv2.imread(str(lp), cv2.IMREAD_GRAYSCALE) > 0) if lp.exists() else None
            held = k % a.holdout == a.holdout // 2
            for c in crop_view(ctx, cam_name, n, t, img, sem, dyn, depth, lens, here, a, held):
                if c["n_own"] >= a.min_px:
                    per[c["id"]].append(c)
            nv += 1
        print(f"  crops: {cam_name} done ({nv} views, {time.time() - t0:.0f} s)", flush=True)
    (work / "crops").mkdir(parents=True, exist_ok=True)
    stats = {}
    for o in objs:
        cs = per[o["id"]]
        train = [c for c in cs if not c["held"]]
        sides = sorted({s for c in train for s in c["sides"]})
        stats[str(o["id"])] = dict(views=len(train), held=len(cs) - len(train), sides=sides,
                                   cams=sorted({c["cam"] for c in train}), own_px=int(sum(c["n_own"] for c in train)),
                                   kind=vehicle_kind(o.get("name"), o.get("class"), o.get("size")), dims=dims[o["id"]])
        if cs:
            b = io.BytesIO()
            import pickle
            pickle.dump(cs, b)
            atomic_write_bytes(work / "crops" / f"{o['id']}.pkl", b.getvalue())
    atomic_write_json(work / "evidence.json", dict(stats=stats, seconds=round(time.time() - t0, 1), views=nv), indent=1)
    return stats


def qualifies(st, a):
    return st["views"] >= a.min_views and len(st["sides"]) >= a.min_sides


def load_crops(work, vid):
    import pickle
    p = work / "crops" / f"{vid}.pkl"
    if not p.exists():
        return []
    cs = pickle.loads(p.read_bytes())
    for c in cs:
        c["img"] = cv2.imdecode(np.frombuffer(c["rgb"], np.uint8), cv2.IMREAD_COLOR)[..., ::-1].copy()
        c["label"] = cv2.imdecode(np.frombuffer(c["lab"], np.uint8), cv2.IMREAD_UNCHANGED)
    return cs


# ---------------------------------------------------------------------------------------------- 2. fit
def work_root():
    from pipeline.build.runner import default_work
    return default_work()


def torch_setup():
    """MetalSplat from PYTHONPATH (pipeline.build sets it), else <dashsplat-work>/third_party (SPLAT.md setup)"""
    try:
        import metalsplat  # noqa: F401
    except ImportError:
        p = work_root() / "third_party/metalsplat-84e8c3a/src"
        if p.exists():
            sys.path.insert(0, str(p))
    import torch
    return torch


def watchdog_wait():
    st = Path.home() / ".cache/resource-watchdog/status"
    waited = 0
    while st.exists() and "level=CRIT" in st.read_text() and waited < 600:
        time.sleep(10)
        waited += 10
    return waited


class ObjModel:
    """canonical gaussians of one vehicle + its box scale + per-time pose corrections"""

    def __init__(self, torch, dev, tpl, times, init=None):
        self.torch, self.dev = torch, dev
        T = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)  # noqa: E731
        s = tpl["s"]
        n = len(tpl["xyz"])
        self.means = T(tpl["xyz"]).requires_grad_()
        self.log_scale = T(np.tile(np.log([s * 0.75, s * 0.75, s * 0.15]), (n, 1))).requires_grad_()
        self.quat = T(quat_from_normal(tpl["nrm"])).requires_grad_()
        self.raw_op = T(np.full(n, 2.0)).requires_grad_()
        rgb = np.clip(tpl["rgb"], 0.02, 0.98)
        self.raw_col = T(np.log(rgb / (1 - rgb))).requires_grad_()
        self.log_box = T(np.zeros(3)).requires_grad_()
        self.times = np.asarray(times, float)
        self.dpose = T(np.zeros((max(len(times), 1), 3))).requires_grad_()   # dx, dy (world), dyaw
        self.nrm = tpl["nrm"]
        self.part = tpl["part"]
        self.xyz0 = tpl["xyz"]

    def params(self):
        return [self.means, self.log_scale, self.quat, self.raw_op, self.raw_col]

    def dpose_at(self, tc):
        torch = self.torch
        if len(self.times) == 1:
            return self.dpose[0]
        k = int(np.clip(np.searchsorted(self.times, tc) - 1, 0, len(self.times) - 2))
        w = float(np.clip((tc - self.times[k]) / max(self.times[k + 1] - self.times[k], 1e-6), 0, 1))
        return self.dpose[k] * (1 - w) + self.dpose[k + 1] * w

    def world(self, pose, tc, refine=True):
        """gaussians in the world at track pose (x, y, z, yaw) + the learned correction at capture time tc"""
        torch = self.torch
        box = torch.exp(self.log_box.clamp(-BOX_LIM, BOX_LIM))
        m = self.means * box
        d = self.dpose_at(tc) if refine else torch.zeros(3, device=self.dev)
        yaw = torch.tensor(float(pose[3]), device=self.dev) + d[2]
        c, s_ = torch.cos(yaw), torch.sin(yaw)
        x = m[:, 0] * c - m[:, 1] * s_ + float(pose[0]) + d[0]
        y = m[:, 0] * s_ + m[:, 1] * c + float(pose[1]) + d[1]
        z = m[:, 2] + float(pose[2])
        means = torch.stack([x, y, z], 1)
        q = torch.nn.functional.normalize(self.quat, dim=-1)
        w_, qx, qy, qz = q.unbind(-1)
        ch, sh = torch.cos(yaw / 2), torch.sin(yaw / 2)
        quats = torch.stack([ch * w_ - sh * qz, ch * qx - sh * qy, ch * qy + sh * qx, ch * qz + sh * w_], -1)
        scales = torch.exp(self.log_scale) * box.mean()
        return means, quats, scales


def make_cam(torch, Camera, c, dev):
    Tvw = c["Tvw"]
    K = c["K"]
    return Camera(R_wc=torch.tensor(Tvw[:3, :3], dtype=torch.float32), t_wc=torch.tensor(Tvw[:3, 3], dtype=torch.float32),
                  fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]),
                  img_width=int(c["S"]), img_height=int(c["S"])).to(dev)


def render_obj(torch, render, M, c, dev, refine=True, colors=None, opac=None, cam=None):
    """(premultiplied colour (S,S,3), alpha (S,S)) of the object in crop c, in the crop lens's colours"""
    means, quats, scales = M.world(c["pose"], c["tc"], refine)
    op = torch.sigmoid(M.raw_op) if opac is None else opac
    col = torch.sigmoid(M.raw_col) if colors is None else colors
    ns = __import__("types").SimpleNamespace(means=means, scales=scales, quats=quats, opacities=op, colors=col, sh_degree=0)
    cam = cam or make_cam(torch, __import__("metalsplat").Camera, c, dev)
    zero = torch.zeros(3, device=dev)
    C = render(ns, cam, background=zero)
    ns.colors = torch.ones_like(col)
    A = render(ns, cam, background=zero)[..., 0]
    return C, A


def fit_vehicle(torch, o, cs, st, a, dev, log=print):
    from metalsplat import Camera, render
    from metalsplat.losses import ssim
    kind = st["kind"]
    L, W, H = st["dims"]
    tpl = template(kind, L, W, H, paint_of(o), n_target=a.n_gauss)
    train = [c for c in cs if not c["held"]]
    times = np.unique(np.round([c["tc"] for c in train], 3))
    M = ObjModel(torch, dev, tpl, times)
    if a.reg_m > 0:
        d0 = register(train, times, (L, W, H), a)
        with torch.no_grad():
            M.dpose.copy_(torch.from_numpy(d0.astype(np.float32)))
        log(f"    v{o['id']} registration: median |d| {np.median(np.hypot(d0[:, 0], d0[:, 1])):.2f} m, "
            f"max {np.hypot(d0[:, 0], d0[:, 1]).max():.2f} m")
    d0t = M.dpose.detach().clone()
    steps = int(np.clip(a.steps_per_view * len(train), a.min_steps, a.max_steps))
    opt = torch.optim.Adam([
        {"params": [M.means], "lr": 2e-3 * max(L / 4.7, 1)}, {"params": [M.log_scale], "lr": 5e-3},
        {"params": [M.quat], "lr": 1e-3}, {"params": [M.raw_op], "lr": 2.5e-2}, {"params": [M.raw_col], "lr": 1.5e-2},
        {"params": [M.log_box], "lr": 2e-3}, {"params": [M.dpose], "lr": a.pose_lr}])
    cams = [make_cam(torch, Camera, c, dev) for c in train]
    imgs = [torch.from_numpy(c["img"]).to(dev).float() / 255 for c in train]
    labs = [torch.from_numpy(c["label"]).to(dev) for c in train]
    gain = {k: torch.tensor(v, device=dev) for k, v in a.ctx.gain.items()}
    bias = {k: torch.tensor(v, device=dev) for k, v in a.ctx.bias.items()}
    w_view = np.array([math.sqrt(c["n_own"]) for c in train])
    w_view /= w_view.sum()
    rng = np.random.default_rng(int(o["id"]))
    dt = np.diff(times) if len(times) > 1 else np.ones(1)
    t_s = time.time()
    dropped = 0
    lr0 = [g["lr"] for g in opt.param_groups]
    for it in range(steps):
        if it % 200 == 0:
            watchdog_wait()
        fr = it / steps
        if it in {int(float(x) * steps) for x in a.relabel_at.split(",")}:
            # the loop: the object so far re-labels its own views (pixels of a neighbour that the box's projection
            # took in are dropped) and views it cannot explain at all (another car under this track id) leave
            kept = relabel(torch, render, M, train, cams, labs, dev, a) & (w_view > 0)
            dropped = 0
            w_view = np.where(kept, w_view, 0)
            w_view /= w_view.sum()
            dropped += int((~kept).sum())
        for g, l0 in zip(opt.param_groups, lr0):   # cosine to 10 %
            g["lr"] = l0 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * fr)))
        i = int(rng.choice(len(train), p=w_view))
        c = train[i]
        C, A = render_obj(torch, render, M, c, dev, refine=True, cam=cams[i])
        C = C * gain[c["cam"]] + bias[c["cam"]] * A[..., None]
        ph, lb = imgs[i], labs[i]
        pred = C + (1 - A[..., None]) * ph
        own = lb == OWN
        known = own | (lb == FREE)
        free = lb == FREE
        tgt = torch.where(known[..., None], ph, pred.detach())
        l1 = ((pred - tgt).abs().sum(-1) * (known * (1 + own.float()))).sum() / (known.sum() * 3 + 1)
        loss = 0.8 * l1 + 0.2 * (1 - ssim(pred, tgt)) / 2
        a_own = (1 - A[own]).clamp_min(0).mean() if own.any() else A.sum() * 0
        a_free = A[free].mean() if free.any() else A.sum() * 0
        loss = loss + a.sil_w * (a_own + a_free)
        if a.opa_bin > 0:   # crisp surfaces: opacities pushed to 0 or 1 (wisps at the silhouette are half-transparent)
            op_ = torch.sigmoid(M.raw_op)
            loss = loss + a.opa_bin * (op_ * (1 - op_)).mean()
        # priors: pose smoothness (second difference, m / rad), small corrections, flat discs, opacity
        dp = M.dpose
        if len(dp) > 2:
            d2 = (dp[2:] - 2 * dp[1:-1] + dp[:-2])
            loss = loss + a.smooth_w * (d2[:, :2].pow(2).sum(-1) + 4 * d2[:, 2].pow(2)).mean()
        e0 = dp - d0t
        loss = loss + a.mag_w * (e0[:, :2].pow(2).sum(-1) + 100 * e0[:, 2].pow(2)).mean()
        sc = torch.exp(M.log_scale)
        loss = loss + 0.05 * torch.relu(sc.max(-1).values - 2.5 * tpl["s"]).mean() + 0.5 * M.log_box.pow(2).sum()
        # stay near the template surface (shape refinement, not free-floating gaussians)
        off = (M.means - torch.from_numpy(tpl["xyz"]).to(dev)).norm(dim=-1)
        loss = loss + a.shape_w * torch.relu(off - 0.08 * max(1.0, H / 1.5)).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            M.means[:, 2].clamp_(0.0, H * 1.3)
            M.means[:, 0].clamp_(-L * 0.6, L * 0.6)
            M.means[:, 1].clamp_(-W * 0.62, W * 0.62)
            M.log_scale.clamp_(math.log(0.004), math.log(0.5))
        if it % 500 == 0 or it == steps - 1:
            log(f"    v{o['id']} step {it}/{steps} loss {float(loss):.4f} l1 {float(l1):.4f} sil {float(a_own):.3f}/{float(a_free):.3f}")
    secs = time.time() - t_s
    return M, dict(dropped=dropped, steps=steps, seconds=round(secs, 1), s_per_step=round(secs / steps, 4), n_gauss=len(tpl["xyz"]),
                   views=len(train), times=len(times))


def register(train, times, dims, a):
    """coarse per-time pose correction: the box's projection against this vehicle's pixels (own + its units
    beyond the box), searched over +-a.reg_m metres and +-0.2 rad in every view, summed over the views of one
    time, small corrections preferred, then a running median over time. Returns (len(times), 3)."""
    g = np.linspace(-a.reg_m, a.reg_m, 9)
    gy = np.array([-0.12, -0.06, 0, 0.06, 0.12])
    D = np.array([(dx, dy, dw) for dx in g for dy in g for dw in gy])
    score = np.zeros((len(times), len(D)))
    corners = box_corners(*dims)
    for c in train:
        lab = c["label"]
        S = c["S"]
        r = min(1.0, 72 / S)
        s2 = max(8, int(S * r))
        tgt = cv2.resize(((lab == OWN) | (lab == CAND)).astype(np.uint8), (s2, s2), interpolation=cv2.INTER_NEAREST) > 0
        if tgt.sum() < 8:
            continue
        K = c["K"].copy()
        K[:2] *= s2 / S
        Tvw = c["Tvw"]
        k = int(np.argmin(np.abs(times - c["tc"])))
        pose = np.array(c["pose"])
        for j, d in enumerate(D):
            Pw = obj_to_world(corners, pose + [d[0], d[1], 0, d[2]])
            Pv = Pw @ Tvw[:3, :3].T + Tvw[:3, 3]
            if (Pv[:, 2] < 0.2).any():
                continue
            uv = np.c_[Pv[:, 0] / Pv[:, 2] * K[0, 0] + K[0, 2], Pv[:, 1] / Pv[:, 2] * K[1, 1] + K[1, 2]]
            m = np.zeros((s2, s2), np.uint8)
            cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1)
            m = m > 0
            score[k, j] += (m & tgt).sum() / max((m | tgt).sum(), 1)
    pen = 0.03 * np.hypot(D[:, 0], D[:, 1]) + 0.1 * np.abs(D[:, 2])
    best = D[np.argmax(score - pen[None] * (score.max(1, keepdims=True) > 0), 1)]
    best[score.max(1) <= 0] = 0
    out = best.copy()
    for i in range(len(times)):   # running median (5 times)
        lo, hi = max(0, i - 2), min(len(times), i + 3)
        out[i] = np.median(best[lo:hi], 0)
    return out


def relabel(torch, render, M, train, cams, labs, dev, a):
    """own pixels outside the object's own silhouette (dilated) become ignore; views whose own pixels the object
    covers < --min-iou (IoU of alpha > 0.5 with own) are dropped. Returns the kept flags."""
    kept = np.ones(len(train), bool)
    with torch.no_grad():
        for i, c in enumerate(train):
            _, A = render_obj(torch, render, M, c, dev, refine=True, cam=cams[i])
            Am = (A > 0.5).cpu().numpy()
            lab = c["label"]
            own = lab == OWN
            iou = (Am & own).sum() / max((Am | own).sum(), 1)
            if iou < a.min_iou:
                kept[i] = False
                continue
            r = max(2, c["S"] // 25)
            sil = cv2.dilate((A > 0.25).cpu().numpy().astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
            lab = lab.copy()
            lab[own & ~sil] = 0
            lab[(lab == CAND) & sil & (cv2.erode(sil.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0)] = OWN
            c["label"] = lab
            labs[i] = torch.from_numpy(lab).to(dev)
    return kept


def observed_mask(torch, M, train, dev):
    """per gaussian: seen by a training view (template normal turned to the camera, projected onto own pixels)"""
    with torch.no_grad():
        nrm = M.nrm
        obs = np.zeros(len(nrm), bool)
        box = np.exp(np.clip(M.log_box.detach().cpu().numpy(), -BOX_LIM, BOX_LIM))
        loc = M.means.detach().cpu().numpy() * box
        for c in train:
            pose = np.array(c["pose"]) + np.r_[M.dpose_at(c["tc"]).detach().cpu().numpy()[:2], 0, M.dpose_at(c["tc"]).detach().cpu().numpy()[2]]
            Pw = obj_to_world(loc, pose)
            Tvw = c["Tvw"]
            Pv = Pw @ Tvw[:3, :3].T + Tvw[:3, 3]
            K = c["K"]
            z = np.maximum(Pv[:, 2], 1e-3)
            u = (Pv[:, 0] / z * K[0, 0] + K[0, 2]).astype(int)
            v = (Pv[:, 1] / z * K[1, 1] + K[1, 2]).astype(int)
            ins = (Pv[:, 2] > 0.3) & (u >= 0) & (v >= 0) & (u < c["S"]) & (v < c["S"])
            camw = np.linalg.inv(Tvw)[:3, 3]
            yaw = pose[3]
            cy, sy = math.cos(yaw), math.sin(yaw)
            nw = np.c_[nrm[:, 0] * cy - nrm[:, 1] * sy, nrm[:, 0] * sy + nrm[:, 1] * cy, nrm[:, 2]]
            dirc = camw - Pw
            dirc /= np.linalg.norm(dirc, axis=1, keepdims=True)
            facing = (nw * dirc).sum(1) > 0.25
            hit = np.zeros(len(nrm), bool)
            hit[ins] = c["label"][v[ins], u[ins]] == OWN
            obs |= hit & facing
        return obs


def complete_symmetry(M, obs):
    """unobserved gaussians take the colour of their observed mirror (x, -y, z) neighbour: prov 1 (predicted)"""
    from scipy.spatial import cKDTree
    loc = M.means.detach().cpu().numpy()
    col = M.raw_col.detach().cpu().numpy()
    prov = np.where(obs, 0, 1).astype(np.uint8)
    mirrored = np.zeros(len(loc), bool)
    if obs.sum() > 20 and (~obs).sum():
        tree = cKDTree(loc[obs] * [1, -1, 1])
        d, j = tree.query(loc[~obs], k=1)
        ok = d < 0.15
        idx = np.flatnonzero(~obs)[ok]
        col[idx] = col[np.flatnonzero(obs)[j[ok]]]
        mirrored[idx] = True
    return col, prov, mirrored


def load_fit(work):
    """fit.json plus the fit-<tag>.json of parallel fits (--tag), merged"""
    out = dict(vehicles={}, seconds=0.0, mps_peak_gb=0.0, rss_peak_gb=0.0, parts=0)
    for p in sorted(Path(work).glob("fit*.json")):
        d = json.loads(p.read_text())
        out["vehicles"].update(d.get("vehicles", {}))
        out["seconds"] += d.get("seconds", 0)
        out["mps_peak_gb"] = max(out["mps_peak_gb"], d.get("mps_peak_gb", 0))
        out["rss_peak_gb"] = max(out["rss_peak_gb"], d.get("rss_peak_gb", 0))
        out["parts"] += 1
    return out


def run_fit(ctx, a, work):
    torch = torch_setup()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    ev = json.loads((work / "evidence.json").read_text())["stats"]
    objs = {str(o["id"]): o for o in ctx.objects}
    ids = [k for k, st in ev.items() if qualifies(st, a)]
    if a.only:
        ids = [k for k in ids if k in set(a.only.split(","))]
    ids.sort(key=lambda k: -ev[k]["views"])
    (work / "obj").mkdir(parents=True, exist_ok=True)
    a.ctx = ctx
    summ = {}
    peak = 0.0
    t0 = time.time()
    for k in ids:
        if a.skip_done and (work / "obj" / f"{k}.npz").exists():
            continue
        cs = load_crops(work, k)
        train = [c for c in cs if not c["held"]]
        M, info = fit_vehicle(torch, objs[k], cs, ev[k], a, dev)
        obs = observed_mask(torch, M, train, dev)
        col, prov, mirrored = complete_symmetry(M, obs)
        box = np.exp(np.clip(M.log_box.detach().cpu().numpy(), -BOX_LIM, BOX_LIM))
        np.savez_compressed(work / "obj" / f"{k}.npz", means=M.means.detach().cpu().numpy(), box=box,
                            log_scale=M.log_scale.detach().cpu().numpy(), quat=M.quat.detach().cpu().numpy(),
                            raw_op=M.raw_op.detach().cpu().numpy(), raw_col=col, raw_col_fit=M.raw_col.detach().cpu().numpy(),
                            prov=prov, mirrored=mirrored, part=M.part, nrm=M.nrm, xyz0=M.xyz0,
                            times=M.times, dpose=M.dpose.detach().cpu().numpy(), dims=np.array(ev[k]["dims"]))
        if dev == "mps":
            peak = max(peak, torch.mps.driver_allocated_memory() / 1e9)
        info.update(observed=round(float(obs.mean()), 3), mirrored=round(float(mirrored.mean()), 3),
                    box=[round(float(v), 3) for v in box],
                    pose_rms=round(float(np.sqrt((M.dpose.detach().cpu().numpy()[:, :2] ** 2).sum(1).mean())), 3))
        summ[k] = info
        print(f"  v{k} ({ev[k]['kind']}, {info['views']} views): {info['seconds']} s, observed {info['observed']}, "
              f"mirrored {info['mirrored']}, box {info['box']}, pose rms {info['pose_rms']} m", flush=True)
        del M
        if dev == "mps":
            torch.mps.empty_cache()
    fj = work / (f"fit-{a.tag}.json" if a.tag else "fit.json")
    old = json.loads(fj.read_text()) if fj.exists() and a.skip_done else {}
    old.setdefault("vehicles", {}).update(summ)
    old.update(seconds=round(time.time() - t0, 1), mps_peak_gb=round(max(peak, old.get("mps_peak_gb", 0)), 2),
               rss_peak_gb=round(__import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss / 1e9, 2))
    atomic_write_json(fj, old, indent=1)
    return old


# ---------------------------------------------------------------------------------------------- 4. export
def ply_bytes(cols):
    props = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
             "rot_0", "rot_1", "rot_2", "rot_3", "prov"]
    n = len(cols["x"])
    head = ("ply\nformat binary_little_endian 1.0\ncomment dashsplat VOBJ vehicle object (object frame)\n"
            f"element vertex {n}\n" + "".join(f"property float {p}\n" for p in props) + "end_header\n").encode()
    return head + np.stack([cols[p] for p in props], 1).astype("<f4").tobytes()


def obj_arrays(z, gain=None):
    box = z["box"]
    op = 1 / (1 + np.exp(-z["raw_op"]))
    keep = op > 0.05
    loc = (z["means"] * box)[keep]
    col = 1 / (1 + np.exp(-z["raw_col"][keep]))
    sc = np.exp(z["log_scale"][keep]) * box.mean()
    q = z["quat"][keep]
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    return dict(loc=loc, col=col, sc=sc, q=q, op=op[keep], prov=z["prov"][keep])


def refined_track(o, z):
    tr = dict(o["track"])
    t = np.array(tr["t"])
    times, dp = z["times"], z["dpose"]
    if len(times) < 2:
        return tr
    w = np.clip((t - times[0]) / 0.5, 0, 1) * np.clip((times[-1] - t) / 0.5, 0, 1)   # fade out beyond the views
    w = np.maximum(w, ((t >= times[0]) & (t <= times[-1])).astype(float))
    dx, dy, dyaw = (np.interp(t, times, dp[:, i]) * w for i in range(3))
    tr["x"] = [round(float(v), 3) for v in np.array(tr["x"]) + dx]
    tr["y"] = [round(float(v), 3) for v in np.array(tr["y"]) + dy]
    tr["yaw"] = [round(float(v), 4) for v in canonical_yaw(o["track"]) + dyaw]
    return tr


def run_export(ctx, a, work):
    fit = load_fit(work)["vehicles"]
    ev = json.loads((work / "evidence.json").read_text())["stats"]
    doc = json.loads((ctx.scene / "objects.json").read_text())
    out = ctx.scene / "vehicles/obj"
    out.mkdir(parents=True, exist_ok=True)
    n_exp, total = 0, 0
    for o in doc["objects"]:
        k = str(o["id"])
        o.pop("vobj", None)
        if "track_raw" in o:
            o["track"] = o.pop("track_raw")
        if k not in fit or not (work / "obj" / f"{k}.npz").exists():
            continue
        z = np.load(work / "obj" / f"{k}.npz")
        A = obj_arrays(z)
        cols = dict(x=A["loc"][:, 0], y=A["loc"][:, 1], z=A["loc"][:, 2], opacity=np.log(A["op"] / (1 - A["op"] + 1e-6)),
                    scale_0=np.log(A["sc"][:, 0]), scale_1=np.log(A["sc"][:, 1]), scale_2=np.log(A["sc"][:, 2]),
                    rot_0=A["q"][:, 0], rot_1=A["q"][:, 1], rot_2=A["q"][:, 2], rot_3=A["q"][:, 3],
                    prov=A["prov"].astype(np.float32))
        for c in range(3):
            cols[f"f_dc_{c}"] = (A["col"][:, c] - 0.5) / SH_C0
        data = ply_bytes(cols)
        atomic_write_bytes(out / f"{k}.ply", data)
        total += len(data)
        f = fit[k]
        o["track_raw"] = o["track"]
        o["track"] = refined_track(o, z)
        o["vobj"] = dict(file=f"vehicles/obj/{k}.ply", count=int(len(A["loc"])), views=ev[k]["views"],
                         sides=ev[k]["sides"], cams=ev[k]["cams"], template=TEMPLATE_KIND[ev[k]["kind"]],
                         dims=[round(float(v), 3) for v in np.array(ev[k]["dims"]) * z["box"]],
                         observed=f["observed"], mirrored=f["mirrored"],
                         predicted=round(1 - f["observed"], 3), pose_rms=f["pose_rms"],
                         doc="pipeline/lite/vobj.py: canonical splats in the vehicle frame fitted to every view; "
                             "prov 0 observed, 1 predicted (mirrored or template paint)")
        n_exp += 1
    doc["vobj"] = dict(version=1, objects=n_exp, bytes=total, frame="vehicle: x forward, y left, z up, origin on the "
                       "ground under the box centre", source="pipeline/lite/vobj.py")
    atomic_write_json(ctx.scene / "objects.json", doc, indent=None)
    print(f"  export: {n_exp} vehicle objects, {total / 1e6:.1f} MB -> {out}", flush=True)
    return n_exp


# ---------------------------------------------------------------------------------------------- 5. eval
def atlas_colours(ctx, o, tpl, dims):
    """the current approach on the template's gaussians: vehicle_tex photo faces by box projection (as the viewer's
    PHOTO_FRAG), paint * shade elsewhere, glass and wheels their own"""
    tx = o.get("texture") or {}
    L, W, H = dims
    xyz, n = tpl["xyz"], tpl["nrm"]
    paint = np.array(paint_of(o), np.float32)
    shade = np.where(n[:, 2] > 0, 0.88 + 0.12 * n[:, 2], 0.88 + (0.5 - 0.88) * (-n[:, 2]))
    shade *= 0.78 + 0.22 * np.clip(xyz[:, 2] / 0.7, 0, 1)
    col = paint[None] * shade[:, None]
    col[tpl["part"] == 1] = [0.07, 0.08, 0.09]
    col[tpl["part"] == 2] = [0.05, 0.05, 0.05]
    p = ctx.scene / tx["file"] if tx.get("file") else None
    if p is None or not p.exists():
        return col.astype(np.float32)
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if im is None:
        return col.astype(np.float32)
    if im.shape[2] == 3:
        im = np.dstack([im, np.full(im.shape[:2], 255, np.uint8)])
    hh, ww = im.shape[:2]
    on = {f: (0 if not tx["faces"].get(f) else (0.85 if tx["faces"][f].get("predicted") else 1.0)) for f in FACES}
    ax, ay = np.abs(n[:, 0]), np.abs(n[:, 1])
    side = np.maximum(ax, ay)
    for i in range(len(xyz)):
        if n[i, 2] >= 0.85 or side[i] <= 0.3:
            continue
        px, py, pz = xyz[i]
        if ax[i] > ay[i]:
            if n[i, 0] < 0:
                u, cx, cy, f = (0.5 * W - py) / W, 0, 0, "rear"
            else:
                u, cx, cy, f = (py + 0.5 * W) / W, 1, 0, "front"
        else:
            if n[i, 1] > 0:
                u, cx, cy, f = (0.5 * L - px) / L, 0, 1, "left"
            else:
                u, cx, cy, f = (px + 0.5 * L) / L, 1, 1, "right"
        if not on[f]:
            continue
        v = np.clip(pz / H, 0.004, 0.996)
        u = np.clip(u, 0.004, 0.996)
        col_px = int((cx + u) * 0.5 * (ww - 1))
        row_px = int((cy * 0.5 + (1 - v) * 0.5) * (hh - 1))
        b, g, r, al = im[row_px, col_px] / 255.0
        w = al * on[f] * float(np.clip((side[i] - 0.3) / 0.3, 0, 1))
        col[i] = col[i] * (1 - w) + np.array([r, g, b]) * w
    return col.astype(np.float32)


def metrics_crop(pred, ph, lab, lp=None):
    from skimage.metrics import structural_similarity
    own = lab == OWN
    known = own | (lab == FREE)
    def ps(m):
        if m.sum() < 10:
            return None
        e = ((pred[m] - ph[m]) ** 2).mean()
        return float(10 * np.log10(1 / max(e, 1e-10)))
    pr = np.where(known[..., None], pred, ph)
    ss = structural_similarity(pr, ph, channel_axis=2, data_range=1.0, win_size=7) if min(ph.shape[:2]) >= 7 else None
    out = dict(psnr_own=ps(own), psnr_known=ps(known), ssim=None if ss is None else float(ss))
    if lp is not None:
        out["lpips"] = lp(pr, ph)
    return out


class LPIPS:
    def __init__(self, torch):
        try:   # lpips 0.1.4 (BSD-2, bundled linear weights; THIRD_PARTY.md, MACGEN) lives in the genfill venv
            import lpips  # noqa: F401
        except ImportError:
            sys.path.append(str(work_root() / "venvs/genfill/lib/python3.12/site-packages"))
        import lpips
        self.torch = torch
        self.net = lpips.LPIPS(net="alex", verbose=False).eval()

    def __call__(self, a, b):
        t = self.torch
        if min(a.shape[:2]) < 32:
            return None
        def T(x):
            x = cv2.resize(x.astype(np.float32), (128, 128), interpolation=cv2.INTER_AREA) if x.shape[0] > 128 else x
            return t.from_numpy(x).permute(2, 0, 1)[None].float() * 2 - 1
        with t.no_grad():
            return float(self.net(T(a), T(b)).item())


def load_obj_model(torch, dev, z):
    tpl = dict(xyz=z["means"], nrm=z["nrm"], rgb=np.full((len(z["means"]), 3), 0.5, np.float32), part=z["part"], s=0.05)
    M = ObjModel(torch, dev, tpl, z["times"])
    with torch.no_grad():
        M.means.copy_(torch.from_numpy(z["means"]))
        M.log_scale.copy_(torch.from_numpy(z["log_scale"]))
        M.quat.copy_(torch.from_numpy(z["quat"]))
        M.raw_op.copy_(torch.from_numpy(z["raw_op"]))
        M.raw_col.copy_(torch.from_numpy(z["raw_col"]))
        M.log_box.copy_(torch.from_numpy(np.log(z["box"])))
        M.dpose.copy_(torch.from_numpy(z["dpose"]))
    return M


def template_model(torch, dev, tpl, times=(0.0,)):
    M = ObjModel(torch, dev, tpl, list(times))
    with torch.no_grad():
        M.raw_op.fill_(4.0)
    return M


def eval_renders(torch, ctx, o, st, c, dev, z=None, tto=None):
    """{method: composite (S,S,3) float} for crop c. tto: a test-time pose alignment (dx, dy, dyaw) from the box's
    projection against the held-out view's own vehicle pixels (as splat_eval's per-view pose alignment), applied
    to every method alike; the object's learned corrections are then not used."""
    from metalsplat import render
    if tto is not None:
        c = dict(c, pose=list(np.array(c["pose"]) + [tto[0], tto[1], 0, tto[2]]))
    L, W, H = st["dims"]
    tpl = template(st["kind"], L, W, H, paint_of(o))
    ph = c["img"].astype(np.float32) / 255
    g = torch.tensor(ctx.gain[c["cam"]], device=dev)
    b = torch.tensor(ctx.bias[c["cam"]], device=dev)
    outs = {}
    with torch.no_grad():
        Mt = template_model(torch, dev, tpl)
        for name, col in (("template_paint", tpl["rgb"]), ("current", atlas_colours(ctx, o, tpl, st["dims"]))):
            C, A = render_obj(torch, render, Mt, c, dev, refine=False, colors=torch.from_numpy(np.clip(col, 0, 1)).to(dev))
            C = C * g + b * A[..., None]
            outs[name] = (C + (1 - A[..., None]) * torch.from_numpy(ph).to(dev)).clamp(0, 1).cpu().numpy()
        if z is not None:
            M = load_obj_model(torch, dev, z)
            for name, ref in ((("object", False),) if tto is not None else (("object", True), ("object_rawtrack", False))):
                C, A = render_obj(torch, render, M, c, dev, refine=ref)
                C = C * g + b * A[..., None]
                outs[name] = (C + (1 - A[..., None]) * torch.from_numpy(ph).to(dev)).clamp(0, 1).cpu().numpy()
    return outs, ph


def run_eval(ctx, a, work):
    torch = torch_setup()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    ev = json.loads((work / "evidence.json").read_text())["stats"]
    fit = load_fit(work)["vehicles"]
    objs = {str(o["id"]): o for o in ctx.objects}
    lp = None
    try:
        lp = LPIPS(torch)
    except Exception as e:  # noqa: BLE001
        print(f"  LPIPS unavailable: {e}", flush=True)
    rows = []
    for k in sorted(fit, key=lambda k: -ev[k]["views"]):
        z = dict(np.load(work / "obj" / f"{k}.npz"))
        cs = [c for c in load_crops(work, k) if c["held"]]
        for c in cs:
            outs, ph = eval_renders(torch, ctx, objs[k], ev[k], c, dev, z)
            r = dict(id=k, cam=c["cam"], n=c["n"], S=c["S"], own=int((c["label"] == OWN).sum()))
            for m, img in outs.items():
                r[m] = metrics_crop(img, ph, c["label"], lp)
            d = register([c], np.array([c["tc"]]), ev[k]["dims"], a)[0]
            outs, ph = eval_renders(torch, ctx, objs[k], ev[k], c, dev, z, tto=d)
            for m, img in outs.items():
                r[m + "_tto"] = metrics_crop(img, ph, c["label"], lp)
            rows.append(r)
    methods = ["current", "template_paint", "object", "object_rawtrack", "current_tto", "template_paint_tto", "object_tto"]
    def agg(rs):
        out = {}
        for m in methods:
            out[m] = {}
            for key in ("psnr_own", "psnr_known", "ssim", "lpips"):
                v = [r[m][key] for r in rs if r.get(m) and r[m].get(key) is not None]
                # own-pixel-weighted for PSNR over pixels: mean of per-crop values (each crop one view)
                out[m][key] = round(float(np.mean(v)), 4) if v else None
        return out
    res = dict(crops=len(rows), vehicles=len({r["id"] for r in rows}), all=agg(rows),
               per_lens={cn: agg([r for r in rows if r["cam"] == cn]) for cn in CAMS if any(r["cam"] == cn for r in rows)},
               near=agg([r for r in rows if r["S"] >= 128]), rows=rows)
    atomic_write_json(work / "eval.json", res, indent=1)
    print(json.dumps(dict(crops=res["crops"], vehicles=res["vehicles"], all=res["all"], near=res["near"]), indent=1), flush=True)
    return res


# ---------------------------------------------------------------------------------------------- sheets
def label_img(img, text, h=18):
    bar = np.full((h, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (3, h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def run_sheets(ctx, a, work, out_png):
    torch = torch_setup()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    ev = json.loads((work / "evidence.json").read_text())["stats"]
    fit = load_fit(work)["vehicles"]
    objs = {str(o["id"]): o for o in ctx.objects}
    ids = sorted(fit, key=lambda k: -ev[k]["views"])
    if a.only:
        ids = [k for k in a.only.split(",") if k in fit]
    rows = []
    cell = 180
    for k in ids[: a.sheet_n]:
        z = dict(np.load(work / "obj" / f"{k}.npz"))
        cs = load_crops(work, k)
        held = [c for c in cs if c["held"]] or cs
        held.sort(key=lambda c: -c["n_own"])
        picks = [held[0]]
        for c in picks:
            d = register([c], np.array([c["tc"]]), ev[k]["dims"], a)[0]
            outs, ph = eval_renders(torch, ctx, objs[k], ev[k], c, dev, z, tto=d)
            sz = lambda x: cv2.resize((np.clip(x, 0, 1) * 255).astype(np.uint8)[..., ::-1], (cell, cell),  # noqa: E731
                                      interpolation=cv2.INTER_AREA if c["S"] > cell else cv2.INTER_LINEAR)
            lab = c["label"]
            ov = (ph * 255).astype(np.uint8)[..., ::-1].copy()
            ov[lab == OWN] = (0.5 * ov[lab == OWN] + [0, 110, 0]).astype(np.uint8)
            ov[lab == FREE] = (0.6 * ov[lab == FREE] + [80, 0, 0]).astype(np.uint8)
            sc = metrics_crop(outs["object"], ph, lab)
            scc = metrics_crop(outs["current"], ph, lab)
            tag = f"v{k} {TEMPLATE_KIND[ev[k]['kind']]} {c['cam']} n{c['n']} ({ev[k]['views']} views; both posed by the same test-time box alignment)"
            row = np.hstack([label_img(sz(ph), "photo (held out)"), label_img(cv2.resize(ov, (cell, cell)), "own / free"),
                             label_img(sz(outs["current"]), f"current {scc['psnr_own'] or 0:.1f} dB"),
                             label_img(sz(outs["object"]), f"object {sc['psnr_own'] or 0:.1f} dB")])
            row = label_img(row, tag)
            rows.append(row)
    sheet = np.vstack(rows) if rows else np.zeros((10, 10, 3), np.uint8)
    p, kb = save_small_png(sheet, out_png, max_kb=390)
    print(f"  sheet {p} ({kb:.0f} kB)", flush=True)


def run_orbit(ctx, a, work, out_png):
    """object-only orbit stills (every 60 deg, from 1.7 m height) of a few fitted vehicles, with the template beside"""
    torch = torch_setup()
    from metalsplat import Camera, render
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    ev = json.loads((work / "evidence.json").read_text())["stats"]
    fit = load_fit(work)["vehicles"]
    ids = sorted(fit, key=lambda k: -ev[k]["views"])
    if a.only:
        ids = [k for k in a.only.split(",") if k in fit]
    S = 180
    rows = []
    for k in ids[: a.orbit_n]:
        z = dict(np.load(work / "obj" / f"{k}.npz"))
        M = load_obj_model(torch, dev, z)
        L, W, H = ev[k]["dims"]
        tiles = []
        for ang in range(0, 360, 60):
            th = math.radians(ang + 180)   # 0: from behind
            dist = max(L, 4.5) * 1.35
            cam_p = np.array([math.cos(th) * dist, math.sin(th) * dist, 1.9])
            tgt = np.array([0, 0, H * 0.45])
            fwd = tgt - cam_p
            fwd /= np.linalg.norm(fwd)
            right = np.cross(fwd, [0, 0, 1.0])
            right /= np.linalg.norm(right)
            down = np.cross(fwd, right)
            Rcw = np.stack([right, down, fwd])
            f = S / (2 * math.tan(math.radians(25)))
            c = dict(pose=[0, 0, 0, 0], tc=float(z["times"][0]) if len(z["times"]) else 0.0, S=S,
                     K=np.array([[f, 0, S / 2], [0, f, S / 2], [0, 0, 1]]), Tvw=np.r_[np.c_[Rcw, -Rcw @ cam_p], [[0, 0, 0, 1]]])
            with torch.no_grad():
                M.dpose.zero_()
                C, A = render_obj(torch, render, M, c, dev, refine=False)
                img = (C + (1 - A[..., None]) * torch.tensor([0.82, 0.84, 0.86], device=dev)).clamp(0, 1).cpu().numpy()
            tiles.append((img * 255).astype(np.uint8)[..., ::-1])
        prov = z["prov"]
        rows.append(label_img(np.hstack(tiles), f"v{k} {TEMPLATE_KIND[ev[k]['kind']]}: object frame, every 60 deg from behind "
                                                 f"({ev[k]['views']} views, sides {','.join(ev[k]['sides'])}; "
                                                 f"predicted {prov.mean():.0%})"))
        del M
    p, kb = save_small_png(np.vstack(rows), out_png, max_kb=390)
    print(f"  orbit sheet {p} ({kb:.0f} kB)", flush=True)


# ---------------------------------------------------------------------------------------------- CLI
def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["crops", "fit", "export", "score", "sheets", "orbit", "all"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--scene", type=Path, default=None, help="default <root>/scene")
    ap.add_argument("--work", type=Path, default=None, help="default <root>/work-vobj")
    ap.add_argument("--only", default=None, help="comma list of object ids")
    ap.add_argument("--holdout", type=int, default=8)
    ap.add_argument("--max-range", type=float, default=60.0)
    ap.add_argument("--max-px", type=int, default=224, help="crop size cap (native pixels are never upsampled)")
    ap.add_argument("--min-crop", type=int, default=28)
    ap.add_argument("--max-state", type=float, default=0.5, help="views only where the track was observed (state 0)")
    ap.add_argument("--min-px", type=int, default=120, help="own pixels a view needs to count as evidence")
    ap.add_argument("--min-views", type=int, default=12)
    ap.add_argument("--min-sides", type=int, default=2)
    ap.add_argument("--n-gauss", type=int, default=11000)
    ap.add_argument("--steps-per-view", type=float, default=25)
    ap.add_argument("--min-steps", type=int, default=800)
    ap.add_argument("--max-steps", type=int, default=2500)
    ap.add_argument("--sil-w", type=float, default=0.3)
    ap.add_argument("--opa-bin", type=float, default=0.0, help="weight of the opacity binarisation prior")
    ap.add_argument("--smooth-w", type=float, default=30.0)
    ap.add_argument("--mag-w", type=float, default=0.02)
    ap.add_argument("--shape-w", type=float, default=20.0)
    ap.add_argument("--pose-lr", type=float, default=5e-3)
    ap.add_argument("--reg-m", type=float, default=1.6, help="registration search range (m; 0 = off)")
    ap.add_argument("--relabel-at", default="0.15,0.55", help="share of the steps after which the object re-labels its views")
    ap.add_argument("--min-iou", type=float, default=0.3, help="views the object explains worse than this leave the fit")
    ap.add_argument("--tag", default="", help="fit-<tag>.json (parallel fits on disjoint --only lists)")
    ap.add_argument("--skip-done", type=int, default=0)
    ap.add_argument("--sheet", type=Path, default=None)
    ap.add_argument("--sheet-n", type=int, default=8)
    ap.add_argument("--orbit-n", type=int, default=4)
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    root = a.root.resolve()
    scene = (a.scene or root / "scene").resolve()
    work = (a.work or root / "work-vobj").resolve()
    work.mkdir(parents=True, exist_ok=True)
    ctx = Ctx(root, scene)
    t0 = time.time()
    if a.cmd in ("crops", "all"):
        st = run_crops(ctx, a, work)
        q = [k for k, s in st.items() if qualifies(s, a)]
        print(f"[vobj] evidence: {len(q)} of {len(st)} vehicles qualify (>= {a.min_views} views, >= {a.min_sides} sides)", flush=True)
    if a.cmd in ("fit", "all"):
        run_fit(ctx, a, work)
    if a.cmd in ("export", "all"):
        run_export(ctx, a, work)
    if a.cmd == "score":
        run_eval(ctx, a, work)
    if a.cmd == "sheets":
        run_sheets(ctx, a, work, a.sheet or work / "sheet.png")
    if a.cmd == "orbit":
        run_orbit(ctx, a, work, a.sheet or work / "orbit.png")
    print(f"[vobj] {a.cmd} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
