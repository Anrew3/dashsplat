"""Tiny analytic street for the semantics tests (not the Task A fixture): flat ground (road / sidewalk / terrain),
two building facades, vertical poles (one with a sign plate, one street light with an overhang), a parked car and
an optional moving car, seen by a pinhole front camera and optional fisheye side/back cameras moving along +x.

Writes a minimal $RS tree: calib/rig.json (+ masks), poses/ego.npz, depth/keyframes.json, depth/<cam>/<n>.npy,
masks/semantic/<cam>/<n>.png, masks/dyn/<cam>/<n>.png. Ground truth objects are returned as a dict."""
import json
from pathlib import Path

import cv2
import numpy as np

ROAD_HALF, WALK, BUILD_Y, BUILD_H = 7.0, 9.0, 14.0, 10.0
POLES = [  # x, y, height, radius, kind
    (20.0, 8.0, 6.0, 0.15, "pole"), (45.0, -8.0, 6.0, 0.15, "pole"),
    (70.0, 8.0, 2.6, 0.06, "sign"), (95.0, -8.0, 8.5, 0.15, "street_light")]
SIGN_PLATE = (70.0, 8.0, 2.2, 2.9, 0.75)            # x, y, z0, z1, half width (in x), plate in the x-z plane
LAMP_ARM = (95.0, -8.0, 8.2, 8.5, 2.0)              # arm from the pole towards +y, z0, z1, length
PARKED = ((30.0, 34.5), (5.0, 6.8), (0.0, 1.5))     # box x, y, z ranges, label car
MOVING_LEN = 4.5


def _rot_front():
    # columns: camera x (right) = -ego y, camera y (down) = -ego z, camera z (forward) = ego x
    return np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)


def _yaw(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


CAM_DEFS = {
    "front": ("OPENCV", 0.0),
    "left_repeater": ("OPENCV_FISHEYE", np.pi / 2),
    "right_repeater": ("OPENCV_FISHEYE", -np.pi / 2),
    "back": ("OPENCV_FISHEYE", np.pi),
    "left_pillar": ("OPENCV_FISHEYE", np.pi / 3),
    "right_pillar": ("OPENCV_FISHEYE", -np.pi / 3),
}


def _boxes(t, moving):
    b = [(PARKED, 13, 0)]
    if moving:
        x0 = 10.0 + 12.0 * t                         # oncoming lane, faster than ego
        b.append((((x0, x0 + MOVING_LEN), (-4.5, -2.7), (0.0, 1.5)), 13, 1))
    b.append((((SIGN_PLATE[0] - SIGN_PLATE[4], SIGN_PLATE[0] + SIGN_PLATE[4]), (SIGN_PLATE[1] - 0.03,
              SIGN_PLATE[1] + 0.03), (SIGN_PLATE[2], SIGN_PLATE[3])), 7, 0))
    b.append((((LAMP_ARM[0] - 0.08, LAMP_ARM[0] + 0.08), (LAMP_ARM[1], LAMP_ARM[1] + LAMP_ARM[4]),
              (LAMP_ARM[2], LAMP_ARM[3])), 5, 0))
    return b


def cast(o, d, t, moving=False):
    """Ray cast world rays (o (3,), d (N,3)). Returns range (inf = miss), label, dyn id."""
    n = len(d)
    best = np.full(n, np.inf)
    lab = np.full(n, 10, np.uint8)
    dyn = np.zeros(n, np.uint16)

    def take(tt, l, dy=0):
        better = tt < best
        best[better] = tt[better]
        lab[better] = l if np.isscalar(l) else l[better]
        dyn[better] = dy

    with np.errstate(divide="ignore", invalid="ignore"):
        tg = np.where(d[:, 2] < 0, -o[2] / d[:, 2], np.inf)
        y = np.abs(o[1] + tg * d[:, 1])
        take(tg, np.where(y < ROAD_HALF, 0, np.where(y < WALK, 1, 9)).astype(np.uint8))
        for side in (BUILD_Y, -BUILD_Y):
            tw = (side - o[1]) / d[:, 1]
            zw = o[2] + tw * d[:, 2]
            take(np.where((tw > 0) & (zw < BUILD_H), tw, np.inf), 2)
        for x, y0, h, r, _ in POLES:
            ox, oy = o[0] - x, o[1] - y0
            a = d[:, 0] ** 2 + d[:, 1] ** 2
            b = 2 * (ox * d[:, 0] + oy * d[:, 1])
            c = ox * ox + oy * oy - r * r
            disc = b * b - 4 * a * c
            tc = (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a)
            zc = o[2] + tc * d[:, 2]
            take(np.where((disc > 0) & (tc > 0) & (zc >= 0) & (zc <= h), tc, np.inf), 5)
        for (xr, yr, zr), l, dy in _boxes(t, moving):
            lo = np.array([xr[0], yr[0], zr[0]])
            hi = np.array([xr[1], yr[1], zr[1]])
            t1 = (lo - o) / d
            t2 = (hi - o) / d
            tn = np.nanmax(np.minimum(t1, t2), 1)
            tf = np.nanmin(np.maximum(t1, t2), 1)
            take(np.where((tf >= tn) & (tn > 0), tn, np.inf), l, dy)
    return best, lab, dyn


def make_scene(root, cams=("front",), seconds=6.0, speed=8.0, key_m=0.5, size=(181, 117), moving=False,
               depth_noise=0.0, label_noise=0.0, seed=0):
    """Write the scene under root. size = (W, H) of both the native image and the depth grid."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    W, H = size
    (root / "calib").mkdir(parents=True, exist_ok=True)
    spec = {}
    for c in cams:
        model, yaw = CAM_DEFS[c]
        T = np.eye(4)
        T[:3, :3] = _yaw(yaw) @ _rot_front()
        T[:3, 3] = [1.0 if c == "front" else 0.0, 0.0, 1.4]
        f = W / (2 * np.tan(np.deg2rad(35))) if model == "OPENCV" else W / np.pi
        mask = np.full((H, W), 255, np.uint8)
        cv2.imwrite(str(root / "calib" / f"mask_{c}.png"), mask)
        spec[c] = dict(model=model, width=W, height=H, params=[f, f, W / 2, H / 2, 0, 0, 0, 0],
                       T_ego_cam=T.tolist(), time_offset_s=0.0, rs_readout_s=0.0, mask=f"mask_{c}.png")
    (root / "calib/rig.json").write_text(json.dumps(dict(cameras=spec)))
    tt = np.arange(0, seconds + 1e-9, 0.05)
    P = np.tile(np.eye(4), (len(tt), 1, 1))
    P[:, 0, 3] = speed * tt
    (root / "poses").mkdir(exist_ok=True)
    np.savez(root / "poses/ego.npz", t=tt, T_world_ego=P)
    from pipeline.common import rig as crig
    rig = crig.load_rig(root / "calib/rig.json")
    traj = crig.Trajectory(root / "poses/ego.npz")
    kt = np.arange(0, seconds + 1e-9, key_m / speed)
    frames = {}
    jj, ii = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    for c in cams:
        cam = rig[c]
        r = cam.unproject(np.stack((jj, ii), -1)).reshape(-1, 3)
        okr = np.all(np.isfinite(r), 1)
        r = np.nan_to_num(r)
        for d in ("depth", "masks/semantic", "masks/dyn"):
            (root / d / c).mkdir(parents=True, exist_ok=True)
        frames[c] = []
        for n, t in enumerate(kt):
            T = crig.T_world_cam(cam, t, None, traj)
            dw = r @ T[:3, :3].T
            rngm, lab, dyn = cast(T[:3, 3], dw, t, moving)
            z = rngm * r[:, 2]
            ok = okr & np.isfinite(z) & (z > 0) & (z < 1000)
            z = np.where(ok, z, 0)
            dyn = np.where(ok, dyn, 0)
            if depth_noise:
                z = z * (1 + depth_noise * rng.standard_normal(len(z)))
            lab = np.where(okr, lab, 255).astype(np.uint8)
            if label_noise:
                flip = rng.random(len(lab)) < label_noise
                lab[flip] = rng.integers(0, 10, flip.sum())
            np.save(root / "depth" / c / f"{n:06d}.npy", z.reshape(H, W).astype(np.float16))
            cv2.imwrite(str(root / "masks/semantic" / c / f"{n:06d}.png"), lab.reshape(H, W))
            cv2.imwrite(str(root / "masks/dyn" / c / f"{n:06d}.png"), dyn.reshape(H, W))
            frames[c].append(dict(n=n, t=float(t), t_key=float(t), odo=float(speed * t), speed=speed, kind="key"))
    (root / "depth/keyframes.json").write_text(json.dumps(dict(frames=frames)))
    return dict(poles=POLES)
