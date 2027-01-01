#!/usr/bin/env python3
"""Atlas vs splats on held-out views, without the browser (ATLAS-REG).

    PYTHONPATH=$THIRD/metalsplat-84e8c3a/src atlas_eval.py --root $RS --npz <splats.npz> --ground <dir> [<dir> ...] \
        --t0 20 --t1 30 [--pitch <pitch.json>] [--out r.json]

Same views, valid pixels, pinhole and road / paint masks as road_eval.py (splat_eval's held-out keyframes at the raw
pose); the atlas is ray-cast into the pinhole (ground height from the tile grids) instead of drawn by the viewer.
Scores (PSNR raw, and "_fit" after one affine colour fit per image on all road pixels), on all road pixels ("road"),
on the road pixels where the atlas is opaque ("atlaspx": what Live draws from the atlas) and on dilated lane paint
("paint"), for `splat` (the splat render alone) and `atlas` (atlas where opaque, splat elsewhere = Live's road).
`reg_*`: registration of that image against the photo on 3.2 m ground patches (phase correlation, cm along / across
the viewing direction, median over patches), so a blurry or displaced atlas is separated from a colour offset.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common.rig import Trajectory, load_rig  # noqa: E402
from pipeline.lite.atlas_reg import Heights, NP, TS, highpass, luma, view_pitch  # noqa: E402
from pipeline.lite.banding_eval import Mosaic  # noqa: E402
from pipeline.lite.common import GRID  # noqa: E402
from pipeline.lite.road_eval import grad_e  # noqa: E402
from pipeline.lite.splat_depth import SplatScene  # noqa: E402
from pipeline.lite.splat_eval import affine_fit, held_views, load_target, psnr  # noqa: E402
from pipeline.lite.splat_fit import grid_maps  # noqa: E402

CAMS = ["front", "left_pillar", "right_pillar", "left_repeater", "right_repeater", "back"]


def cast_atlas(M, H, K, T, size=GRID, max_range=60.0):
    """Ray-cast the atlas mosaic into the pinhole K at pose T (camera -> world; x right, y down, z forward)."""
    W, Hh = size
    ys, xs = np.mgrid[:Hh, :W]
    d = np.stack([(xs + 0.5 - K[0, 2]) / K[0, 0], (ys + 0.5 - K[1, 2]) / K[1, 1], np.ones((Hh, W))], -1) @ T[:3, :3].T
    C = T[:3, 3]
    z = np.full((Hh, W), C[2] - 1.5)
    X = Y = np.full((Hh, W), np.nan)
    for _ in range(4):
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (z - C[2]) / d[..., 2]
        s = np.where((d[..., 2] < -1e-3) & (s > 0), s, np.nan)
        X = C[0] + s * d[..., 0]
        Y = C[1] + s * d[..., 1]
        ok = np.isfinite(X) & (s * np.linalg.norm(d, axis=-1) < max_range)
        zz = z.copy()
        zz[ok] = H(X[ok], Y[ok])
        z = zz
    out = np.zeros((Hh, W, 4), np.float32)
    rgba, _ = M.sample(X[ok], Y[ok])
    out[ok] = rgba.astype(np.float32) / 255
    return out


def ortho_patches(K, T, imgs, mask, Hg, ranges=(6, 9, 13, 18, 24), lats=(-3.0, 0.0, 3.0), min_resp=0.1):
    """Registration of every image in imgs against imgs["photo"] on ground patches. {name: [(along_cm, across_cm, resp)]}"""
    Tcw = np.linalg.inv(T)
    f = T[:3, 2].copy()
    f[2] = 0
    if np.linalg.norm(f) < 0.2:
        return {}
    f /= np.linalg.norm(f)
    lat = np.array([-f[1], f[0], 0.0])
    ax = np.arange(NP) - NP / 2 + 0.5
    res = {n: [] for n in imgs if n != "photo"}
    win = cv2.createHanningWindow((NP, NP), cv2.CV_32F)
    for r in ranges:
        for o in lats:
            c = T[:3, 3] + r * f + o * lat
            X, Y = np.meshgrid(c[0] + ax * TS, c[1] + ax * TS)
            Z = Hg(X, Y)
            Xc = np.stack([X, Y, Z], -1) @ Tcw[:3, :3].T + Tcw[:3, 3]
            u = (K[0, 0] * Xc[..., 0] / np.maximum(Xc[..., 2], 1e-3) + K[0, 2] - 0.5).astype(np.float32)
            v = (K[1, 1] * Xc[..., 1] / np.maximum(Xc[..., 2], 1e-3) + K[1, 2] - 0.5).astype(np.float32)
            ok = (Xc[..., 2] > 0.5) & (u > 2) & (u < GRID[0] - 3) & (v > 2) & (v < GRID[1] - 3)
            if ok.mean() < 0.9:
                continue
            mp = cv2.remap(mask.astype(np.float32), u, v, cv2.INTER_LINEAR) > 0.99
            mp = cv2.erode(mp.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            if mp.mean() < 0.5:
                continue
            L = {n: luma(cv2.remap(im.astype(np.float32), u, v, cv2.INTER_LINEAR)) for n, im in imgs.items()}
            hp = highpass(L["photo"], mp)
            if hp[mp].std() < 0.01:
                continue
            for n in res:
                ha = highpass(L[n], mp)
                if ha[mp].std() < 0.01:
                    continue
                (sx, sy), resp = cv2.phaseCorrelate(hp.astype(np.float32), ha.astype(np.float32), win)
                d = np.array([sx, sy]) * TS
                if resp >= min_resp:
                    res[n].append((float(d @ f[:2]) * 100, float(d @ lat[:2]) * 100, float(resp)))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--ground", type=Path, nargs="+", required=True)
    ap.add_argument("--label", nargs="*")
    ap.add_argument("--t0", type=float, default=20.0)
    ap.add_argument("--t1", type=float, default=30.0)
    ap.add_argument("--cams", default=",".join(CAMS))
    ap.add_argument("--pitch", type=Path, help="cast the atlas at the atlas' own pitch-corrected pose (diagnostic)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--sheet", type=Path)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args(argv)
    labels = a.label or [p.parent.name + "/" + p.name for p in a.ground]
    mos = {lb: Mosaic(p) for lb, p in zip(labels, a.ground)}
    hts = {lb: Heights(m) for lb, m in mos.items()}
    rig = load_rig(a.root / "calib/rig.json")
    traj = Trajectory(a.root / "poses/ego.npz")
    S = SplatScene(a.npz, device=a.device)
    pitch = json.loads(a.pitch.read_text())["t_raw_smoothed_rad"] if a.pitch else None
    held = [v for v in held_views(a.root, a.t0, a.t1, 8) if v["cam"] in a.cams.split(",")]
    rows = []
    for v in held:
        cam = rig[v["cam"]]
        K, tgt, sem, valid = load_target(a.root, rig, v)
        gx, gy, _ = grid_maps(cam, K)
        pp = a.root / f"masks/paint/{v['cam']}/{v['n']:06d}.png"
        paint = cv2.remap(cv2.imread(str(pp), cv2.IMREAD_UNCHANGED), gx, gy, cv2.INTER_NEAREST) > 0 if pp.exists() else np.zeros_like(valid)
        road = valid & (sem == 0)
        pd = (cv2.dilate((road & paint).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & road
        if road.sum() < 200:
            continue
        sp, _, _ = S.render(v["T"], K)
        T = v["T"]
        if pitch is not None:
            from pipeline.lite.ipm_atlas import apply_pitch
            T = apply_pitch(traj, v["t"], T, view_pitch(pitch, v["cam"], v["t"]))
        imgs = {"photo": tgt, "splat": sp}
        row = dict(cam=v["cam"], n=v["n"], road_px=int(road.sum()), paint_px=int(pd.sum()))
        for lb in labels:
            rgba = cast_atlas(mos[lb], hts[lb], K, T)
            op = rgba[..., 3] > 0.9
            comb = np.where(op[..., None], rgba[..., :3], sp)
            imgs[lb] = comb
            ra = road & op
            row[lb] = dict(cover=float(ra.sum() / road.sum()))
            pfs = affine_fit(sp, tgt, road)
            pfa = affine_fit(comb, tgt, road)
            for key, im, pf in (("splat", sp, pfs), ("atlas", comb, pfa)):
                for sc, m in (("road", road), ("atlaspx", ra), ("paint", pd)):
                    if m.sum() < 50:
                        continue
                    row[lb][f"{key}_{sc}"] = psnr(im, tgt, m)
                    row[lb][f"{key}_{sc}_fit"] = psnr(pf, tgt, m)
                if pd.sum() > 50:
                    row[lb][f"{key}_grad"] = float(grad_e(im)[pd].mean() / grad_e(tgt)[pd].mean())
        reg = ortho_patches(K, T, imgs, road, hts[labels[0]])
        for n, q in reg.items():
            if q:
                qa = np.array(q)
                row.setdefault("reg", {})[n] = dict(n=len(q), along=float(np.median(qa[:, 0])), across=float(np.median(qa[:, 1])))
        rows.append(row)
        if a.sheet:
            a.sheet.mkdir(parents=True, exist_ok=True)
            u8 = lambda x: (np.clip(x, 0, 1) * 255).astype(np.uint8)[..., ::-1]  # noqa: E731
            cv2.imwrite(str(a.sheet / f"{v['cam']}_{v['n']}.png"), np.concatenate([u8(tgt), u8(sp)] + [u8(imgs[lb]) for lb in labels], 1))
    out = dict(root=str(a.root), labels=labels, views=len(rows), rows=rows)
    summ = {}
    for lb in labels:
        for scope in ["all"] + sorted({r["cam"] for r in rows}):
            rr = [r for r in rows if (scope == "all" or r["cam"] == scope) and lb in r]
            keys = sorted({k for r in rr for k in r[lb]})
            s = {k: round(float(np.nanmean([r[lb][k] for r in rr if r[lb].get(k) is not None])), 3) for k in keys}
            s["views"] = len(rr)
            for n, nm in (("splat", "splat"), (lb, "atlas")):
                al = [r["reg"][n]["along"] for r in rr if "reg" in r and n in r["reg"]]
                ac = [r["reg"][n]["across"] for r in rr if "reg" in r and n in r["reg"]]
                if al:
                    s[f"reg_{nm}"] = [round(float(np.median(al)), 1), round(float(np.median(ac)), 1), len(al)]
            summ.setdefault(lb, {})[scope] = s
    out["summary"] = summ
    print(json.dumps(summ, indent=1))
    if a.out:
        a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
