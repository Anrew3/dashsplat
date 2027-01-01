#!/usr/bin/env python3
"""The viewer's composite (photo atlas under the non-ground splats, over the measured sky) vs the splats alone, per
semantic class, on splat_eval's held-out views (ATLAS-REG; the protocol MACGEN2 used for its 23.93 vs 25.19 dB).

    PYTHONPATH=$THIRD/metalsplat-84e8c3a/src atlas_composite_eval.py --root $RS --npz <splats.npz> --sky <sky.json> \
        --ground <dir> [<dir> ...] [--label a b] [--ground-z 0.25] [--out r.json]

`splat` = splats over the sky (splat_eval v2). Per ground dir: `atlas` = pipeline.genfill.mac_realset.Composite (every
splat below --ground-z metres is dropped wherever; the atlas mesh draws in front where it covers) and `hybrid` = the
atlas only where it is opaque and observed (provenance 255), the splat render everywhere else. Scores per image
after one affine colour fit on all valid pixels ("fit") and raw, on: all valid pixels, road, sidewalk / terrain, vegetation,
structures, paint (dilated Vistas paint inside the road), atlas-covered pixels (the atlas' own area, splat on the same
pixels as reference) and uncovered pixels. `grad` is the paint gradient ratio of road_eval.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common.rig import load_rig  # noqa: E402
from pipeline.genfill.mac_realset import Composite  # noqa: E402
from pipeline.lite.atlas_eval import ortho_patches  # noqa: E402
from pipeline.lite.atlas_reg import Heights  # noqa: E402
from pipeline.lite.banding_eval import Mosaic  # noqa: E402
from pipeline.lite.road_eval import grad_e  # noqa: E402
from pipeline.lite.splat_depth import SplatScene  # noqa: E402
from pipeline.lite.splat_eval import GROUPS, SkyMap, affine_fit, held_views, load_target, psnr  # noqa: E402
from pipeline.lite.splat_fit import grid_maps  # noqa: E402

CAMS = ["front", "left_pillar", "right_pillar", "left_repeater", "right_repeater", "back"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--sky", type=Path, required=True)
    ap.add_argument("--ground", type=Path, nargs="+", required=True)
    ap.add_argument("--label", nargs="*")
    ap.add_argument("--t0", type=float, default=20.0)
    ap.add_argument("--t1", type=float, default=30.0)
    ap.add_argument("--cams", default=",".join(CAMS))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--sheet", type=Path)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--ss", type=int, default=1, help="supersample the atlas pass (box-filtered like the viewer's mips)")
    a = ap.parse_args(argv)
    labels = a.label or [p.parent.name for p in a.ground]
    rig = load_rig(a.root / "calib/rig.json")
    S = SplatScene(a.npz, device=a.device)
    sky = SkyMap(a.sky)
    held = [v for v in held_views(a.root, a.t0, a.t1, 8) if v["cam"] in a.cams.split(",")]
    path_xy = np.array([v["T"][:2, 3] for v in held])
    comps = {lb: Composite(S, g, path_xy, sky) for lb, g in zip(labels, a.ground)}
    for c in comps.values():
        c.ss = a.ss
    hts = {lb: Heights(Mosaic(g)) for lb, g in zip(labels, a.ground)}
    rows = []
    for v in held:
        cam = rig[v["cam"]]
        K, tgt, sem, valid = load_target(a.root, rig, v)
        gx, gy, _ = grid_maps(cam, K)
        pp = a.root / f"masks/paint/{v['cam']}/{v['n']:06d}.png"
        paint = cv2.remap(cv2.imread(str(pp), cv2.IMREAD_UNCHANGED), gx, gy, cv2.INTER_NEAREST) > 0 if pp.exists() else np.zeros_like(valid)
        road = valid & (sem == 0)
        pd = (cv2.dilate((road & paint).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & road
        pred, _, alpha = S.render(v["T"], K)
        sp = np.clip(pred + (1 - alpha[..., None]) * sky.colour(K, v["T"]), 0, 1)
        imgs = {"splat": sp}
        masks = {"all": valid, "road": road, "paint": pd}
        for g, ids in GROUPS.items():
            if g != "road":
                masks[g] = valid & np.isin(sem, ids)
        row = dict(cam=v["cam"], n=v["n"])
        for lb in labels:
            comp, obs = comps[lb].render(v["T"], K)
            imgs[lb] = comp
            imgs[lb + ":hybrid"] = np.where(obs[..., None], comp, sp)
            # region choice (oracle: the photo's own road mask): the atlas only on road pixels
            imgs[lb + ":roadonly"] = np.where((obs & (sem == 0))[..., None], comp, sp)
        covmask = {}
        for lb in labels:
            _, obs = comps[lb].render(v["T"], K)
            covmask[lb] = obs & valid
        for nm, im in imgs.items():
            pf = affine_fit(im, tgt, valid)
            r = {}
            for mk, m in masks.items():
                if m.sum() >= 50:
                    r[mk] = psnr(pf, tgt, m)
                    r[mk + "_raw"] = psnr(im, tgt, m)
            lb = nm.split(":")[0]
            if lb in covmask and covmask[lb].sum() >= 50:
                r["obs"] = psnr(pf, tgt, covmask[lb])
                r["obs_splat"] = psnr(affine_fit(sp, tgt, valid), tgt, covmask[lb])
                r["obs_frac"] = float(covmask[lb].sum() / valid.sum())
            if pd.sum() >= 50:
                r["grad"] = float(grad_e(im)[pd].mean() / grad_e(tgt)[pd].mean())
            row[nm] = r
        reg = ortho_patches(K, v["T"], {"photo": tgt, **{k: x for k, x in imgs.items() if ":" not in k}}, road, hts[labels[0]])
        row["reg"] = {n: [float(np.median([q[0] for q in qs])), float(np.median([q[1] for q in qs])), len(qs)] for n, qs in reg.items() if qs}
        rows.append(row)
        if a.sheet and len(rows) % 6 == 1:
            a.sheet.mkdir(parents=True, exist_ok=True)
            u8 = lambda x: (np.clip(x, 0, 1) * 255).astype(np.uint8)[..., ::-1]  # noqa: E731
            cv2.imwrite(str(a.sheet / f"{v['cam']}_{v['n']}.jpg"), np.concatenate([u8(tgt)] + [u8(x) for k, x in imgs.items() if ":" not in k], 1), [cv2.IMWRITE_JPEG_QUALITY, 85])
    names = ["splat"] + [x for lb in labels for x in (lb, lb + ":hybrid", lb + ":roadonly")]
    summ = {}
    for scope in ["all"] + CAMS:
        rr = [r for r in rows if scope == "all" or r["cam"] == scope]
        if not rr:
            continue
        summ[scope] = {}
        for nm in names:
            keys = sorted({k for r in rr for k in r[nm]})
            summ[scope][nm] = {k: round(float(np.nanmean([r[nm][k] for r in rr if r[nm].get(k) is not None])), 3) for k in keys}
        summ[scope]["views"] = len(rr)
        reg = {}
        for n in ["splat"] + labels:
            q = [r["reg"][n] for r in rr if n in r.get("reg", {})]
            if q:
                reg[n] = [round(float(np.median([x[0] for x in q])), 1), round(float(np.median([x[1] for x in q])), 1), len(q)]
        summ[scope]["reg_cm_along_across_n"] = reg
    print(json.dumps(summ, indent=1))
    if a.out:
        a.out.write_text(json.dumps(dict(summary=summ, rows=rows), indent=1))


if __name__ == "__main__":
    main()
