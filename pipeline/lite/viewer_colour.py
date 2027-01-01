"""Viewer-versus-photo colour, per region (V14): what the viewer puts on screen against what the camera saw.

    .venv/bin/python -m pipeline.lite.viewer_colour --root $RS --compare <demo dir> [--sheet out.png] [--json out.json]

<demo dir> is the output of `bun viewer/tools/demo.ts <scene> --only compare --lenses ...` (demo.json lists the
pairs with the viewer camera's vertical fov). The viewer's "cams" mode is a pinhole looking along the rig camera's
axis (same frame: x right, y down, z forward), so every render pixel is a ray the rig projects into the (fisheye)
photo; the photo and its semantic mask (masks/semantic, Cityscapes train ids on the 724x469 grid) are resampled into
the render's pixels. Regions: road (0, 1), vegetation (8, 9), sky (10), buildings (2, 3, 4), eroded 7 px, movers
(masks/dyn + classes 11-18) excluded. Per region and lens: mean colour of photo and render (0..1, RGB), bias
render - photo, mean abs error, and the cast c = (G - (R+B)/2, B - R) of each (a teal cast: both positive).
"""
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common.rig import load_rig  # noqa: E402
from pipeline.lite.common import GRID, save_small_png  # noqa: E402

REGIONS = {"road": (0, 1), "veg": (8, 9), "sky": (10,), "bldg": (2, 3, 4)}
MOVERS = tuple(range(11, 19))


def warp_maps(cam, W, H, fov_deg):
    """render pixel -> native photo pixel (map_x, map_y) and validity."""
    f = (H / 2) / np.tan(np.radians(fov_deg) / 2)
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    X = np.stack([(u - W / 2) / f, (v - H / 2) / f, np.ones_like(u)], -1)
    uv, ok = cam.project(X)
    return uv[..., 0].astype(np.float32), uv[..., 1].astype(np.float32), ok


def pair_stats(root, rig, cdir, p):
    lens = p.get("lens") or "front"
    cam = rig[lens]
    rend = cv2.imread(str(cdir / p["render"]))[..., ::-1].astype(np.float32) / 255
    H, W = rend.shape[:2]
    mx, my, ok = warp_maps(cam, W, H, p["fov"])
    photo = cv2.imread(str(root / f"data/drive/frames/{lens}/{p['n']:06d}.jpg"))
    sx, sy = photo.shape[1] / cam.width, photo.shape[0] / cam.height
    ph = cv2.remap(photo, mx * sx, my * sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[..., ::-1].astype(np.float32) / 255
    gx, gy = GRID[0] / cam.width, GRID[1] / cam.height
    semp = root / f"masks/semantic/{lens}/{p['n']:06d}.png"
    if not semp.exists():
        return None
    sem = cv2.remap(cv2.imread(str(semp), cv2.IMREAD_UNCHANGED), mx * gx, my * gy, cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    dynp = root / f"masks/dyn/{lens}/{p['n']:06d}.png"
    mover = np.isin(sem, MOVERS)
    if dynp.exists():
        mover |= cv2.remap(cv2.imread(str(dynp), cv2.IMREAD_GRAYSCALE), mx * gx, my * gy, cv2.INTER_NEAREST) > 0
    mover = cv2.dilate(mover.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    lensp = root / f"masks/lens/{lens}/{p['n']:06d}.png"   # V14 lens artefacts (raindrops, dirt): not the scene
    if lensp.exists():
        mover |= cv2.remap(cv2.imread(str(lensp), cv2.IMREAD_GRAYSCALE), mx * gx, my * gy, cv2.INTER_NEAREST) > 0
    out = {"lens": lens, "n": p["n"], "t": p["t"]}
    for name, ids in REGIONS.items():
        m = np.isin(sem, ids) & ok & ~mover
        m = cv2.erode(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        if m.sum() < 400:
            continue
        a, b = ph[m].mean(0), rend[m].mean(0)
        out[name] = {"px": int(m.sum()), "photo": a.round(4).tolist(), "render": b.round(4).tolist(),
                     "bias": (b - a).round(4).tolist(), "mae": float(np.abs(rend[m] - ph[m]).mean().round(4)),
                     "cast_photo": [round(float(a[1] - (a[0] + a[2]) / 2), 4), round(float(a[2] - a[0]), 4)],
                     "cast_render": [round(float(b[1] - (b[0] + b[2]) / 2), 4), round(float(b[2] - b[0]), 4)]}
    vis = np.where(ok[..., None], ph, 0)
    return out, vis, rend


def summarise(rows):
    s = {}
    for name in REGIONS:
        rs = [r[name] for r in rows if name in r]
        if not rs:
            continue
        s[name] = {k: np.mean([r[k] for r in rs], 0).round(4).tolist() for k in ("photo", "render", "bias", "mae", "cast_photo", "cast_render")}
        s[name]["pairs"] = len(rs)
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--compare", type=Path, required=True, help="demo.ts --out dir (demo.json + compare/)")
    ap.add_argument("--rig", type=Path, help="default <root>/calib/rig.json (the scene copy has no lens masks)")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--sheet", type=Path, help="photo (warped to the render's pinhole) | render, per pair")
    ap.add_argument("--label", default="")
    a = ap.parse_args(argv)
    rigp = a.rig or a.root / "calib/rig.json"
    rig = load_rig(rigp)
    demo = json.loads((a.compare / "demo.json").read_text())
    cdir = a.compare / "compare"
    rows, tiles = [], []
    for p in demo["compare"]:
        if p.get("fov") is None:
            raise SystemExit("demo.json has no fov per pair: re-run demo.ts --only compare (V14 records it)")
        r = pair_stats(a.root, rig, cdir, p)
        if r is None:
            continue
        rows.append(r[0])
        tiles.append(r[1:])
    summ = summarise(rows)
    res = {"pairs": rows, "summary": summ, "per_lens": {}}
    for lens in sorted({r["lens"] for r in rows}):
        res["per_lens"][lens] = summarise([r for r in rows if r["lens"] == lens])
    for name, v in summ.items():
        print(f"{a.label:>10} {name:5s} photo {np.round(v['photo'], 3)} render {np.round(v['render'], 3)} bias {np.round(v['bias'], 3)} "
              f"mae {v['mae']:.3f} cast photo {v['cast_photo']} render {v['cast_render']}")
    if a.json:
        a.json.write_text(json.dumps(res, indent=1))
    if a.sheet:
        rws = []
        for ph, rd in tiles:
            h = 200
            w = int(ph.shape[1] * h / ph.shape[0])
            rws.append(np.hstack([cv2.resize(ph, (w, h)), cv2.resize(rd, (w, h))]))
        wmax = max(r.shape[1] for r in rws)
        rws = [np.pad(r, ((0, 0), (0, wmax - r.shape[1]), (0, 0))) for r in rws]
        img = (np.clip(np.vstack(rws), 0, 1) * 255).astype(np.uint8)[..., ::-1]
        save_small_png(img, a.sheet)
    return res


if __name__ == "__main__":
    main()
