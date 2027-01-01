#!/usr/bin/env python3
"""Registration of a ground atlas against the photographs (ATLAS-REG).

    atlas_reg.py --root $RS --ground <dir with ground.json> [<dir> ...] --t0 20 --t1 30 [--label a b] [--out r.json]

For every held-out view (splat_eval's k % 8 == 4 per lens, drawn at the camera's own pose from the rig and poses in
$RS, *not* the atlas' pose list) a handful of ground patches (3.2 m square, 2 cm texels, at 6-24 m ahead / abeam of the
lens) are cut twice: from the photograph (each texel projected into the photo at the atlas' own ground height) and from
the atlas texture. The two high-passed luminance patches are registered by windowed phase correlation. The shift is
reported in metres along / across the view direction (positive along = the atlas paint sits further along the camera's
heading than in the photo), with the peak response and the zero-shift / best-shift zero-mean NCC. Only patches the
photo sees as road (no mover, not sky) and the atlas covers (alpha > 0.9) with texture (high-passed std) count.

Used with --exclude-held atlases the photo is never a source of the atlas: the shift is the registration error of
the atlas as a prediction (pose, rig, clock and height errors of the *other* views that textured the spot).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common import rig as crig  # noqa: E402
from pipeline.lite.banding_eval import Mosaic  # noqa: E402
from pipeline.lite.splat_eval import held_views  # noqa: E402

TS = 0.02
NP = 160
GROUND = [0, 1]   # road, sidewalk (Cityscapes train ids); paint lives on the road


def luma(x):
    return x @ np.array([0.299, 0.587, 0.114], np.float32)


def highpass(L, m):
    """Subtract a 0.3 m Gaussian over valid texels only (normalised convolution)."""
    s = 0.3 / TS / 2
    w = m.astype(np.float32)
    lo = cv2.GaussianBlur(L * w, (0, 0), s) / np.maximum(cv2.GaussianBlur(w, (0, 0), s), 1e-3)
    return (L - lo) * w


class Heights:
    """Tile height grids of a ground.json (bilinear), 0 for absent grids."""

    def __init__(self, M):
        self.M = M

    def __call__(self, x, y):
        z = np.zeros_like(x, dtype=np.float64)
        tx, ty = np.floor(x / 10.24).astype(int), np.floor(y / 10.24).astype(int)
        for key in set(zip(tx.ravel().tolist(), ty.ravel().tolist())):
            t = self.M.tiles.get(f"{key[0]}_{key[1]}")
            if not t or "grid" not in t:
                continue
            g = t["grid"]
            Z = np.array(g["z"], np.float64).reshape(g["rows"], g["cols"])
            sel = (tx == key[0]) & (ty == key[1])
            x0, y0, x1, y1 = t["bounds"]
            c = (x[sel] - x0) / (x1 - x0) * (g["cols"] - 1)
            r = (y[sel] - y0) / (y1 - y0) * (g["rows"] - 1)
            c0 = np.clip(np.floor(c).astype(int), 0, g["cols"] - 2)
            r0 = np.clip(np.floor(r).astype(int), 0, g["rows"] - 2)
            fc, fr = c - c0, r - r0
            z[sel] = (Z[r0, c0] * (1 - fc) * (1 - fr) + Z[r0, c0 + 1] * fc * (1 - fr)
                      + Z[r0 + 1, c0] * (1 - fc) * fr + Z[r0 + 1, c0 + 1] * fc * fr)
        return z


def patch_centres(Twc, ranges=(6, 9, 13, 18, 24), lats=(-3.0, 0.0, 3.0)):
    """World xy of patch centres: along the camera's horizontal forward (or its ground-projected optical axis) and abeam."""
    f = Twc[:3, 2].copy()
    f[2] = 0
    n = np.linalg.norm(f)
    if n < 0.2:      # camera looks (almost) straight down: no meaningful forward
        return [], None
    f /= n
    l = np.array([-f[1], f[0], 0.0])
    C = Twc[:3, 3]
    return [(C + r * f + o * l)[:2] for r in ranges for o in lats], f


def view_pitch(table, cam, t):
    """The atlas' pitch offset of a view (ipm_atlas.pitch_offsets): body pitch for every lens + the static bias on the front."""
    tab = np.asarray(table, float)
    sm = tab[:, 2]
    bias = float(np.median(sm))
    return float(np.interp(t, tab[:, 0], sm)) - bias + (bias if cam == "front" else 0.0)


def measure_view(root, rig, traj, v, mosaics, heights, pitch=None):
    cam = rig[v["cam"]]
    Twc = crig.T_world_cam(cam, v["t"], trajectory=traj)
    if pitch is not None:
        from pipeline.lite.ipm_atlas import apply_pitch
        Twc = apply_pitch(traj, v["t"], Twc, view_pitch(pitch, v["cam"], v["t"]))
    Tcw = np.linalg.inv(Twc)
    img = cv2.imread(str(root / f"data/drive/frames/{v['cam']}/{v['n']:06d}.jpg"))[..., ::-1]
    Hh, Ww = img.shape[:2]
    sem = cv2.imread(str(root / f"masks/semantic/{v['cam']}/{v['n']:06d}.png"), cv2.IMREAD_UNCHANGED)
    dp = root / f"masks/dyn/{v['cam']}/{v['n']:06d}.png"
    dyn = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED) if dp.exists() else np.zeros_like(sem)
    pm = root / f"masks/paint/{v['cam']}/{v['n']:06d}.png"
    paint = cv2.imread(str(pm), cv2.IMREAD_UNCHANGED) if pm.exists() else None
    centres, fwd = patch_centres(Twc)
    out = []
    if fwd is None:
        return out
    lat = np.array([-fwd[1], fwd[0]])
    ax = np.arange(NP) - NP / 2 + 0.5
    for c in centres:
        X, Y = np.meshgrid(c[0] + ax * TS, c[1] + ax * TS)
        Z = heights[0](X, Y)
        Xw = np.stack([X, Y, Z], -1)
        Xc = Xw @ Tcw[:3, :3].T + Tcw[:3, 3]
        uv, ok = cam.project(Xc)
        ok &= Xc[..., 2] > 0.5
        if ok.mean() < 0.9:
            continue
        mx, my = (uv[..., 0] - 0.5).astype(np.float32), (uv[..., 1] - 0.5).astype(np.float32)
        # footprint of a texel in the image: blur the photo to it so a far patch is not aliased
        sz = max(1.0, TS * cam.params[0] / np.median(Xc[..., 2]))
        src = cv2.GaussianBlur(img, (0, 0), sz / 2) if sz > 1.5 else img
        ph = cv2.remap(src, mx, my, cv2.INTER_LINEAR).astype(np.float32) / 255
        h, w = sem.shape
        gi = np.clip((uv[..., 1] * h / Hh).astype(int), 0, h - 1)
        gj = np.clip((uv[..., 0] * w / Ww).astype(int), 0, w - 1)
        ok &= (sem[gi, gj] == 0) & (cv2.resize(dyn, (w, h), interpolation=cv2.INTER_NEAREST)[gi, gj] == 0)
        ok = cv2.erode(ok.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        pa = (paint[gi, gj] > 0) if paint is not None else np.zeros_like(ok)
        row = dict(cam=v["cam"], n=v["n"], x=float(c[0]), y=float(c[1]), range=float(np.linalg.norm(c - Twc[:2, 3])),
                   paint_frac=float((pa & ok).mean()), res={})
        Lp = luma(ph)
        for label, M in mosaics.items():
            rgba, _ = M.sample(X.ravel(), Y.ravel())
            rgba = rgba.reshape(NP, NP, 4)
            m = ok & (rgba[..., 3] > 229)
            if m.mean() < 0.5:
                row["res"][label] = None
                continue
            La = luma(rgba[..., :3].astype(np.float32) / 255)
            hp, ha = highpass(Lp, m), highpass(La, m)
            if hp[m].std() < 0.01 or ha[m].std() < 0.01:
                row["res"][label] = None
                continue
            win = cv2.createHanningWindow((NP, NP), cv2.CV_32F)
            (sx, sy), resp = cv2.phaseCorrelate(hp.astype(np.float32), ha.astype(np.float32), win)
            # cv2 convention: shift that maps src1 -> src2, i.e. where the atlas content sits relative to the photo's
            # (image x = world east, image y = world north; texel index order matches the meshgrid)
            d = np.array([sx, sy]) * TS
            along, across = float(d @ fwd[:2]), float(d @ lat)
            # NCC at zero shift and after correcting it
            def ncc(a, b, mm):
                a, b = a[mm], b[mm]
                return float(np.corrcoef(a, b)[0, 1]) if mm.sum() > 100 else float("nan")
            M0 = np.float32([[1, 0, -sx], [0, 1, -sy]])
            ha2 = cv2.warpAffine(ha.astype(np.float32), M0, (NP, NP))
            row["res"][label] = dict(along_cm=along * 100, across_cm=across * 100, resp=float(resp),
                                     ncc0=ncc(hp, ha, m), ncc_best=ncc(hp, ha2, m), cover=float(m.mean()))
        out.append(row)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--ground", type=Path, nargs="+", required=True)
    ap.add_argument("--label", nargs="*")
    ap.add_argument("--t0", type=float, default=20.0)
    ap.add_argument("--t1", type=float, default=30.0)
    ap.add_argument("--cams", default="front,left_pillar,right_pillar,left_repeater,right_repeater,back")
    ap.add_argument("--holdout", type=int, default=8)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--pitch", help="pitch.json: view the photos at the atlas' pitch-corrected pose (the atlas' own geometry)")
    ap.add_argument("--min-resp", type=float, default=0.1)
    a = ap.parse_args(argv)
    labels = a.label or [p.parent.name + "/" + p.name for p in a.ground]
    mos = {l: Mosaic(p) for l, p in zip(labels, a.ground)}
    heights = [Heights(mos[labels[0]])]
    rig = crig.load_rig(a.root / "calib/rig.json")
    traj = crig.Trajectory(a.root / "poses/ego.npz")
    cams = a.cams.split(",")
    views = [v for v in held_views(a.root, a.t0, a.t1, a.holdout) if v["cam"] in cams]
    pitch = json.loads(Path(a.pitch).read_text())["t_raw_smoothed_rad"] if a.pitch else None
    rows = []
    for v in views:
        rows += measure_view(a.root, rig, traj, v, mos, heights, pitch)
    summ = {}
    for l in labels:
        for scope in ["all"] + cams:
            r = [x["res"][l] for x in rows if x["res"].get(l) and (scope == "all" or x["cam"] == scope)]
            r = [q for q in r if q["resp"] >= a.min_resp]
            if not r:
                continue
            al, ac = np.array([q["along_cm"] for q in r]), np.array([q["across_cm"] for q in r])
            summ.setdefault(l, {})[scope] = dict(
                n=len(r), along_med=round(float(np.median(al)), 1), across_med=round(float(np.median(ac)), 1),
                along_mad=round(float(np.median(np.abs(al - np.median(al)))), 1),
                across_mad=round(float(np.median(np.abs(ac - np.median(ac)))), 1),
                abs_med=round(float(np.median(np.hypot(al, ac))), 1),
                ncc0=round(float(np.nanmean([q["ncc0"] for q in r])), 3),
                ncc_best=round(float(np.nanmean([q["ncc_best"] for q in r])), 3))
    print(json.dumps(summ, indent=1))
    if a.out:
        a.out.write_text(json.dumps(dict(summary=summ, rows=rows), indent=1))


if __name__ == "__main__":
    main()
