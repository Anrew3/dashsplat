"""Demo scene for the viewer's Clean mode, made by the real semantics pipeline on an analytic street.

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python viewer/tools/clean-demo-scene.py [--out work-fixtures/clean-demo]

The street is pipeline/semantics/tests/synth.py's (road |y| < 7, sidewalks, terrain, two facades, four posts, a
parked car) with extra furniture cast into the same depth / label images: two traffic lights on arms at an
intersection, three more street lights, two signs facing the traffic, trees and a fence. Then fuse -> objects,
a reality-ground v1 atlas with painted lanes -> lanes.py, and export -> N5. Writes
  <out>/rs/        the $RS tree (calib, poses, depth, masks, maps/semantics)
  <out>/scene/     the viewer scene: drive.json, ground/, semantics/
Serve it by linking <repo>/scenes/clean-demo -> <out>/scene and open /?scene=clean-demo&mode=clean&t=8.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from pipeline.semantics.tests import synth  # noqa: E402

SECONDS, SPEED = 16.0, 8.0

# extra boxes: ((x0,x1),(y0,y1),(z0,z1)), label
EXTRA = []


def box(x, y, z, l):
    EXTRA.append(((tuple(x), tuple(y), tuple(z)), l))


def post(x, y, h, r=0.13):
    box((x - r, x + r), (y - r, y + r), (0, h), 5)


def street_light(x, y, h, side):
    post(x, y, h)
    y1 = y + side * 2.2
    box((x - 0.08, x + 0.08), (min(y, y1), max(y, y1)), (h - 0.3, h), 5)
    box((x - 0.3, x + 0.3), (min(y1, y1 - side * 0.6), max(y1, y1 - side * 0.6)), (h - 0.45, h - 0.25), 5)


def traffic_light(x, y, side, reach=4.6, h=6.0):
    post(x, y, h, 0.16)
    y1 = y + side * reach
    box((x - 0.1, x + 0.1), (min(y, y1), max(y, y1)), (h - 0.35, h - 0.1), 5)
    box((x - 0.25, x + 0.25), (y1 - 0.25, y1 + 0.25), (h - 1.45, h - 0.1), 6)


def sign_facing_x(x, y, h=2.8, half=0.45):
    post(x, y, h - 0.4, 0.05)
    box((x - 0.04, x + 0.04), (y - half, y + half), (h - 0.9, h), 7)


def tree(x, y):
    box((x - 0.15, x + 0.15), (y - 0.15, y + 0.15), (0, 2.4), 8)
    box((x - 1.6, x + 1.6), (y - 1.6, y + 1.6), (2.2, 5.6), 8)
    box((x - 1.0, x + 1.0), (y - 1.0, y + 1.0), (5.6, 6.6), 8)


for xs, s in ((30.0, -1), (60.0, 1), (125.0, -1)):
    street_light(xs, -8.0 * s, 8.5, s)
traffic_light(99.0, -8.2, +1)
traffic_light(106.0, 8.2, -1)
sign_facing_x(84.0, -7.8)
sign_facing_x(52.0, -7.9)
for xt, yt in ((10, 11.5), (35, -11.5), (55, 11.5), (78, -11.5), (115, 11.5), (138, -11.5), (24, 11.5)):
    tree(xt, yt)
box((0.0, 45.0), (11.9, 12.0), (0.0, 1.6), 4)          # fence on the left verge

_cast0 = synth.cast


def cast(o, d, t, moving=False):
    best, lab, dyn = _cast0(o, d, t, moving)
    with np.errstate(divide="ignore", invalid="ignore"):
        for (xr, yr, zr), l in EXTRA:
            lo = np.array([xr[0], yr[0], zr[0]])
            hi = np.array([xr[1], yr[1], zr[1]])
            t1 = (lo - o) / d
            t2 = (hi - o) / d
            tn = np.nanmax(np.minimum(t1, t2), 1)
            tf = np.nanmin(np.maximum(t1, t2), 1)
            tt = np.where((tf >= tn) & (tn > 0), tn, np.inf)
            b = tt < best
            best[b] = tt[b]
            lab[b] = l
            dyn[b] = 0
    return best, lab, dyn


synth.cast = cast

# ---------------------------------------------------------------- ground atlas with painted lanes
TILE, GUT = 10.24, 8
STOP_X, CW = 98.0, (99.6, 103.4)
DASH, GAP = 3.0, 9.0


def paint(X, Y):
    """white, yellow paint masks."""
    w = np.zeros(X.shape, bool)
    yel = np.zeros(X.shape, bool)
    away = (X < STOP_X - 0.3) | (X > CW[1] + 1.0)
    for yl in (-5.1, 5.25):
        w |= (np.abs(Y - yl) < 0.075) & away
    for yl in (1.6, 1.9):
        yel |= (np.abs(Y - yl) < 0.06) & away
    ph = np.mod(X, DASH + GAP) < DASH
    w |= (np.abs(Y + 1.7) < 0.075) & ph & away
    w |= (np.abs(X - STOP_X) < 0.2) & (Y > -5.1) & (Y < 1.5)
    stripe = np.mod(Y + 0.25, 1.1) < 0.55
    w |= (X > CW[0]) & (X < CW[1]) & stripe & (np.abs(Y) < 6.6)
    return w, yel


def make_atlas(scene, rng):
    out = scene / "ground"
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for ty in range(-2, 2):
        for tx in range(-2, 15):
            ts = 0.02 if ty in (-1, 0) else 0.04
            pix = int(round(TILE / ts))
            n = pix + 2 * GUT
            i = np.arange(n) + 0.5 - GUT
            X = tx * TILE + ts * i[None, :] + np.zeros((n, 1))
            Y = ty * TILE + ts * i[:, None] + np.zeros((1, n))
            ay = np.abs(Y)
            asphalt = np.array([86, 88, 92], np.float32)
            img = np.where((ay < 7.0)[..., None], asphalt,
                           np.where((ay < 9.0)[..., None], np.array([150, 150, 146], np.float32),
                                    np.array([104, 116, 84], np.float32)))
            g = rng.normal(0, 1, (n, n)).astype(np.float32)
            img = img + (cv2.GaussianBlur(g, (0, 0), 10) * 30 + rng.normal(0, 4, (n, n)))[..., None]
            # curb seam + sidewalk joints
            img[(np.abs(ay - 7.0) < 0.08)] = (176, 176, 172)
            img[(ay > 7.0) & (ay < 9.0) & (np.mod(X, 1.5) < 0.03)] -= 22
            w, yel = paint(X, Y)
            wm = cv2.GaussianBlur(w.astype(np.float32), (0, 0), 0.8)[..., None]
            ym = cv2.GaussianBlur(yel.astype(np.float32), (0, 0), 0.8)[..., None]
            img = img * (1 - wm) + np.array([214, 214, 208]) * wm
            img = img * (1 - ym) + np.array([214, 172, 52]) * ym
            img = np.clip(img, 0, 255).astype(np.uint8)
            alpha = np.where(ay < 13.8, 255, 0).astype(np.uint8)
            prov = np.where(alpha > 0, np.where(ay < 9.5, 255, 127), 0).astype(np.uint8)
            rgba = np.dstack([img * (alpha[..., None] > 0), alpha])
            name = f"{tx}_{ty}"
            Image.fromarray(rgba, "RGBA").save(out / f"{name}.webp", quality=90, alpha_quality=100)
            Image.fromarray(prov, "L").save(out / f"{name}.prov.png")
            tiles.append(dict(id=name, bounds=[tx * TILE, ty * TILE, (tx + 1) * TILE, (ty + 1) * TILE], texelSize=ts,
                              pixels=pix, gutter=GUT, texture=f"{name}.webp", provenance=f"{name}.prov.png",
                              bytes=(out / f"{name}.webp").stat().st_size,
                              grid=dict(cols=9, rows=9, z=[0.0] * 81)))
    man = dict(format="reality-ground", version=1, colour="camera-rgb-code", alpha="straight-coverage",
               mips="viewer-generated", provenance=True, tiles=tiles)
    (out / "ground.json").write_text(json.dumps(man))
    return out / "ground.json"


def write_drive(scene):
    fps = 10
    t = np.arange(0, SECONDS + 1e-9, 1 / fps)
    d = dict(fps=fps, duration=float(t[-1]), origin=dict(lat=37.0, lon=-122.0), t=t.round(3).tolist(),
             x=(SPEED * t).round(3).tolist(), y=[0.0] * len(t), z=[0.0] * len(t), yaw=[0.0] * len(t),
             speed=[SPEED] * len(t))
    (scene / "drive.json").write_text(json.dumps(d))


def run(*a):
    print("+", " ".join(map(str, a)), flush=True)
    subprocess.run([sys.executable, *map(str, a)], check=True, cwd=REPO)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "work-fixtures/clean-demo")
    ap.add_argument("--size", default="362x234")
    a = ap.parse_args()
    out = a.out.resolve()
    rs, scene = out / "rs", out / "scene"
    scene.mkdir(parents=True, exist_ok=True)
    W, H = map(int, a.size.split("x"))
    if not (rs / "depth/keyframes.json").exists():
        synth.make_scene(rs, cams=tuple(synth.CAM_DEFS), seconds=SECONDS, speed=SPEED, size=(W, H),
                         depth_noise=0.01, label_noise=0.01)
    write_drive(scene)
    gj = make_atlas(scene, np.random.default_rng(3))
    run("-m", "pipeline.semantics.fuse", "--root", rs, "--stride", "2", "--carve-stride", "4")
    run("-m", "pipeline.semantics.objects", "--root", rs)
    run("-m", "pipeline.semantics.lanes", "--ground", gj, "--out", rs / "maps/semantics/lanes.json")
    run("-m", "pipeline.semantics.export", "--root", rs, "--scene", scene)


if __name__ == "__main__":
    main()
