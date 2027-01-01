"""Write a complete synthetic $RS tree (rig, poses, frames, depth, semantic masks, atlas, truth, scene)."""

import argparse
import json
import multiprocessing as mp
import os
import struct
import time
import zlib
from pathlib import Path

import cv2
import numpy as np

from pipeline.common import rig as rigmod

from . import atlas as A
from . import world as W
from .render import Caster, shade

GRID = (724, 469)  # depth / mask grid (W, H)
FPS = 36.0
SPEED = 8.0
LABEL_NOISE = 0.01
DEPTH_SIGMA = 0.01

# name -> (x, y, z, yaw_deg) in the ego frame (x forward, y left, z up); ego origin on the ground
MOUNT = {
    "front": (1.7, 0.0, 1.25, 0.0), "back": (-1.0, 0.0, 1.05, 180.0),
    "left_pillar": (1.4, 0.9, 1.15, 55.0), "right_pillar": (1.4, -0.9, 1.15, -55.0),
    "left_repeater": (2.0, 0.95, 0.95, 125.0), "right_repeater": (2.0, -0.95, 0.95, -125.0),
}
PROFILES = {
    "hw4": dict(cams=["front", "back", "left_pillar", "right_pillar", "left_repeater", "right_repeater"],
                size={"front": (2896, 1876)}, default=(1448, 938), front_hfov=75.0, fish_hfov=130.0),
    "hw3": dict(cams=["front", "back", "left_repeater", "right_repeater"],
                size={}, default=(1280, 960), front_hfov=70.0, fish_hfov=130.0),
}


def png8(path, a):
    """8-bit grayscale PNG with filter 0 only (rig._mask_png decodes filters 3/4 in a Python loop)."""
    h, w = a.shape
    raw = np.concatenate([np.zeros((h, 1), np.uint8), a], 1).tobytes()

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw, 4)) + chunk(b"IEND", b""))


def cam_spec(profile, name):
    p = PROFILES[profile]
    w, h = p["size"].get(name, p["default"])
    x, y, z, yaw = MOUNT[name]
    psi = np.radians(yaw)
    zc = np.array([np.cos(psi), np.sin(psi), 0.0])  # optical axis
    xc = np.array([np.sin(psi), -np.cos(psi), 0.0])  # image right
    yc = np.array([0.0, 0.0, -1.0])  # image down
    T = np.eye(4)
    T[:3, :3] = np.stack([xc, yc, zc], 1)
    T[:3, 3] = (x, y, z)
    if name == "front":
        f = (w / 2) / np.tan(np.radians(p["front_hfov"]) / 2)
        model, params = "OPENCV", [f, f, w / 2, h / 2, -0.02, 0.005, 0.0, 0.0]
    else:
        f = (w / 2) / np.radians(p["fish_hfov"] / 2)
        model, params = "OPENCV_FISHEYE", [f, f, w / 2, h / 2, 0.02, -0.005, 0.0, 0.0]
    return dict(model=model, width=w, height=h, params=[float(v) for v in params], T_ego_cam=T.tolist(),
                time_offset_s=0.0, rs_readout_s=0.0, mask=f"masks/{name}.png")


# ---------------------------------------------------------------- per-frame worker (fork-inherited globals)
G = {}


def render_frame(args):
    cam_name, n = args
    out, cam, traj = G["out"], G["cams"][cam_name], G["traj"]
    rays, valid, rz = G["rays"][cam_name]
    t = n / FPS
    T = rigmod.T_world_cam(cam, t, trajectory=traj)
    o = T[:3, 3]
    D = rays @ T[:3, :3].T
    tt, lab, nrm, obj = G["caster"].cast(o, D)
    rng = np.random.default_rng(zlib.crc32(cam_name.encode()) * 1000003 + n)
    H, Wd = valid.shape
    sem = np.full(H * Wd, W.NONE, np.uint8)
    depth = np.zeros(H * Wd, np.float32)
    hit = np.isfinite(tt)
    dv = np.where(hit, tt * rz, 0.0)
    dv = np.where(hit, dv * (1 + DEPTH_SIGMA * rng.standard_normal(len(dv))), 0.0)
    clean = lab.copy()
    noisy = lab.copy()
    flip = rng.random(len(lab)) < LABEL_NOISE
    noisy[flip] = rng.choice(np.array([0, 1, 2, 4, 5, 7, 8, 9, 13], np.uint8), flip.sum())
    sem[valid.ravel()] = noisy
    depth[valid.ravel()] = dv
    clean_full = np.full(H * Wd, W.NONE, np.uint8)
    clean_full[valid.ravel()] = clean
    clean_full = clean_full.reshape(H, Wd)
    name = f"{n:06d}"
    np.save(out / "depth" / cam_name / f"{name}.npy", depth.reshape(H, Wd).astype(np.float16))
    png8(out / "masks/semantic" / cam_name / f"{name}.png", sem.reshape(H, Wd))
    png8(out / "masks/sky" / cam_name / f"{name}.png", np.where(clean_full == W.SKY, 255, 0).astype(np.uint8))
    png8(out / "masks/road" / cam_name / f"{name}.png", np.where(clean_full == W.ROAD, 255, 0).astype(np.uint8))
    # dynamic masks: the parked cars (static, moving = false)
    oid = np.zeros(H * Wd, np.uint16)
    full_obj = np.full(H * Wd, -1, np.int32)
    full_obj[valid.ravel()] = np.where(clean == W.CAR, obj, -1)
    cars = (full_obj <= -2)
    oid[cars] = (-2 - full_obj[cars] + 1).astype(np.uint16)
    oid = oid.reshape(H, Wd)
    cv2.imwrite(str(out / "masks/dyn" / cam_name / f"{name}.png"), oid)
    meta = []
    for k in np.unique(oid[oid > 0]):
        ys, xs = np.nonzero(oid == k)
        meta.append(dict(id=int(k), **{"class": "car"}, score=0.99, area=int(len(xs)),
                         bbox=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                         object_id=int(k), moving=False, speed_mps=0.0))
    (out / "masks/dyn" / cam_name / f"{name}.json").write_text(json.dumps(meta))
    # human-readable JPEG (half the grid), colour by class + shading
    gcol = np.zeros((len(D), 3), np.float32)
    isg = np.isfinite(tt) & np.isin(lab, (W.ROAD, W.SIDEWALK, W.TERRAIN))
    gp = o + D[isg] * tt[isg, None]
    gcol[isg] = A.ground_rgb(gp[:, 0], gp[:, 1], 0.05, G["centre"])
    rgb = np.zeros((H * Wd, 3), np.uint8)
    rgb[valid.ravel()] = shade(lab, nrm, tt, gcol)
    img = cv2.resize(rgb.reshape(H, Wd, 3), (GRID[0] // 2, GRID[1] // 2), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out / "data/drive/frames" / cam_name / f"{name}.jpg"), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 82])
    return cam_name, n


def make_rays(cam):
    j, i = np.meshgrid((np.arange(GRID[0]) + 0.5) * cam.width / GRID[0], (np.arange(GRID[1]) + 0.5) * cam.height / GRID[1])
    uv = np.stack([j, i], -1)
    r = cam.unproject(uv)
    ok = np.isfinite(r).all(-1) & cam.mask_at(uv)
    return r[ok].astype(np.float64), ok, r[..., 2][ok]


def generate(profile, out, seconds=20.0, key_spacing=1.0, centre="dashed", workers=2, log=print):
    t0 = time.time()
    out = Path(out).resolve()
    p = PROFILES[profile]
    for d in ["calib", "poses", "data/drive/cams", "depth", "maps", "truth", "scene/ground"]:
        (out / d).mkdir(parents=True, exist_ok=True)
    for c in p["cams"]:
        for d in ["depth", "masks/semantic", "masks/sky", "masks/road", "masks/dyn", "data/drive/frames"]:
            (out / d / c).mkdir(parents=True, exist_ok=True)
    # rig + masks
    specs = {c: cam_spec(profile, c) for c in p["cams"]}
    for c, s in specs.items():
        m = np.full((s["height"], s["width"]), 255, np.uint8)
        if c == "front":
            m[int(0.93 * s["height"]):] = 0  # bonnet
        (out / "calib/masks").mkdir(exist_ok=True)
        png8(out / "calib/masks" / f"{c}.png", m)
    (out / "calib/rig.json").write_text(json.dumps({"cameras": specs}, indent=1))
    # poses
    t, s, x, y, psi = W.ego_path(seconds, SPEED, FPS)
    T = W.pose_matrices(x, y, psi)
    z = np.zeros(len(t))
    np.savez(out / "poses/ego.npz", t=t, T_world_ego=T, sigma_pos=z + 0.02, sigma_rot=z + 0.002,
             n_tracks=np.full(len(t), 500), quality_flag=np.zeros(len(t), np.uint8))
    cams = rigmod.load_rig(out / "calib/rig.json")
    traj = rigmod.Trajectory(out / "poses/ego.npz")
    # frame tables + keyframes (every key_spacing metres of odometry, shared by all cameras)
    nf = int(seconds * FPS)
    ns = np.arange(nf)
    odo = SPEED * ns / FPS
    marks = np.arange(0, odo[-1], key_spacing)
    kn = np.unique(np.searchsorted(odo, marks))
    kf = {"frames": {}}
    for c in p["cams"]:
        rows = [dict(n=int(n), clip=0, idx=int(n), pts=int(round(n / FPS * 1e6)), seq=int(n), t=float(n / FPS)) for n in ns]
        (out / "data/drive/cams" / f"{c}.json").write_text(json.dumps(rows))
        kf["frames"][c] = [dict(n=int(n), t=float(n / FPS), t_key=float(n / FPS), odo=float(odo[n]), speed=SPEED, kind="odo") for n in kn]
    (out / "depth/keyframes.json").write_text(json.dumps(kf, indent=1))
    # render
    P = W.build_world()
    G.update(out=out, cams=cams, traj=traj, caster=Caster(P), centre=centre, rays={c: make_rays(cams[c]) for c in p["cams"]})
    jobs = [(c, int(n)) for n in kn for c in p["cams"]]
    t1 = time.time()
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            for k, _ in enumerate(pool.imap_unordered(render_frame, jobs, chunksize=4)):
                if k % 100 == 0:
                    log(f"  rendered {k}/{len(jobs)} ({time.time() - t1:.0f}s)")
    else:
        for k, jb in enumerate(jobs):
            render_frame(jb)
    log(f"rendered {len(jobs)} frames in {time.time() - t1:.1f}s")
    for c in p["cams"]:
        (out / "depth" / c / "index.json").write_text(json.dumps({str(int(n)): dict(kind="fixture", window=[int(n)]) for n in kn}))
    # atlas
    t2 = time.time()
    man = A.write_atlas(out / "scene/ground", centre)
    log(f"atlas: {len(man['tiles'])} tiles in {time.time() - t2:.1f}s")
    # truth
    origin, ijk, lab, nobs, ob = W.truth_voxels(P)
    classes = json.dumps([dict(id=i, name=n, color=c) for i, n, c in W.CLASSES])
    np.savez(out / "truth/voxels_truth.npz", voxel_size=np.float32(W.VOXEL), origin=origin.astype(np.float32), ijk=ijk,
             label=lab, conf=np.ones(len(lab), np.float16), n_obs=nobs, classes=classes)
    (out / "truth/static_truth.json").write_text(json.dumps(dict(format="dashsplat-static", version=1, objects=W.static_truth(P, ob)), indent=1))
    (out / "truth/lanes_truth.json").write_text(json.dumps(dict(format="dashsplat-lanes", version=1, lines=_with_observed(W.truth_lanes(centre))), indent=1))
    # viewer scene
    (out / "scene/rig.json").write_text((out / "calib/rig.json").read_text())
    (out / "scene/drive.json").write_text(json.dumps(dict(
        fps=FPS, duration=float(t[-1]), origin=dict(lat=0.0, lon=0.0), t=t.round(4).tolist(), x=x.round(4).tolist(),
        y=y.round(4).tolist(), z=z.tolist(), yaw=psi.round(5).tolist(), pitch=z.tolist(), roll=z.tolist(),
        speed=(z + SPEED).tolist(), steer=z.tolist())))
    (out / "meta.json").write_text(json.dumps(dict(profile=profile, seconds=seconds, key_spacing=key_spacing, centre=centre,
                                                    keyframes=int(len(kn)), voxels=int(len(lab)), generated_s=round(time.time() - t0, 1))))
    log(f"{profile}: done in {time.time() - t0:.1f}s ({len(kn)} keyframes/cam, {len(lab)} truth voxels)")
    return out, kn


def _with_observed(lines):
    """observed_frac: share of each line's length that lies on observed (255) atlas texels."""
    for l in lines:
        pts = np.array(l["points"])
        seg = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
        k = np.maximum(2, (seg / 0.25).astype(int))
        q = np.concatenate([pts[i, :2] + (pts[i + 1, :2] - pts[i, :2]) * np.linspace(0, 1, k[i], endpoint=False)[:, None] for i in range(len(seg))])
        _, prov = A.coverage_provenance(q[:, 0], q[:, 1])
        l["observed_frac"] = round(float((prov == 255).mean()), 3)
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pipeline.semantics.fixtures")
    ap.add_argument("--profile", choices=sorted(PROFILES), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--key-spacing", type=float, default=1.0, help="metres of odometry between keyframes")
    ap.add_argument("--centre", choices=["dashed", "solid"], default="dashed", help="centre line: dashed yellow or double solid yellow")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-preview", action="store_true")
    a = ap.parse_args(argv)
    try:
        os.nice(10)
    except OSError:
        pass
    cv2.setNumThreads(1)
    out, kn = generate(a.profile, a.out, a.seconds, a.key_spacing, a.centre, a.workers)
    if not a.no_preview:
        from .preview import preview
        repo = Path(__file__).resolve().parents[1]
        preview(out, a.profile, repo / "report" / f"fixture-{a.profile}.png")
