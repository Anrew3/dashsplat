#!/usr/bin/env python3
"""Score the segmentation bake-off against the hand-drawn BOX labels (boxlabels.py) and write side-by-side sheets.

    python -m pipeline.lite.bakeoff.score_seg --gt $RS/b2/gt --seg $RS/b2/seg --sheet pipeline/lite/report/bakeoff-seg.png

Metric (weak by construction, see research/10): per labelled box, fraction of its pixels that the model assigns to
the box's class group. A box is a HIT when that fraction >= 0.5 (vehicle) or >= 0.25 (pole, sign, light: thin or
partly background boxes). 'extra px' counts pixels a model assigns to pole/sign/light/vehicle OUTSIDE every labelled
box (+12 px margin) per frame: it mixes real unlabelled objects with false alarms, so only compare models with each
other, never read it as a precision.
"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np

from pipeline.lite.bakeoff.boxlabels import LABELS
from pipeline.lite.bakeoff.seg import GROUPS

CLS = {"vehicle": 9, "pole": 6, "sign": 8, "light": 7}
THR = {"vehicle": 0.5, "pole": 0.25, "sign": 0.25, "light": 0.25}
PAL = np.array([(0, 0, 0), (128, 64, 128), (244, 35, 232), (70, 70, 70), (107, 142, 35), (70, 130, 180), (255, 220, 0),
                (255, 0, 0), (255, 140, 0), (0, 0, 220), (220, 20, 60), (255, 255, 255), (0, 255, 255), (152, 251, 152)],
               np.uint8)


def score(models, seg, nframes=20):
    res = {}
    for m in models:
        agg = {c: dict(n=0, hit=0, frac=[]) for c in CLS}
        extra = []
        for i in range(nframes):
            g = cv2.imread(str(seg / f"{m}_{i:02d}.png"), 0)
            ok = np.zeros(g.shape, bool)
            for c, boxes in LABELS[i].items():
                for x0, y0, x1, y1 in boxes:
                    ok[max(0, y0 - 12):y1 + 12, max(0, x0 - 12):x1 + 12] = True
                    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(g.shape[1], x1), min(g.shape[0], y1)
                    fr = float((g[y0:y1, x0:x1] == CLS[c]).mean())
                    a = agg[c]; a["n"] += 1; a["hit"] += fr >= THR[c]; a["frac"].append(fr)
            mm = np.isin(g, list(CLS.values())) & ~ok
            extra.append(int(mm.sum()))
        res[m] = {c: dict(boxes=a["n"], hit_rate=round(a["hit"] / max(a["n"], 1), 3),
                          mean_fraction=round(float(np.mean(a["frac"])), 3)) for c, a in agg.items()}
        res[m]["extra_px_per_frame"] = int(np.mean(extra))
    return res


def sheet(models, gt, seg, idx, out, tile=(362, 234)):
    rows = []
    for i in idx:
        raw = cv2.resize(cv2.imread(str(gt / f"{i:02d}_raw.jpg")), (724, 469), interpolation=cv2.INTER_AREA)
        for c, boxes in LABELS[i].items():
            for x0, y0, x1, y1 in boxes:
                cv2.rectangle(raw, (x0, y0), (x1, y1), (0, 255, 255), 1)
        tiles = [raw]
        for m in models:
            g = cv2.imread(str(seg / f"{m}_{i:02d}.png"), 0)
            col = PAL[np.minimum(g, len(PAL) - 1)][..., ::-1]
            tiles.append((0.45 * raw + 0.55 * col).astype(np.uint8))
        row = np.hstack([cv2.resize(t, tile, interpolation=cv2.INTER_AREA) for t in tiles])
        cv2.putText(row, f"#{i}", (4, 14), 0, 0.5, (0, 255, 0), 1)
        rows.append(row)
    img = np.vstack(rows)
    hdr = np.zeros((20, img.shape[1], 3), np.uint8)
    for k, name in enumerate(["frame + labelled boxes"] + models):
        cv2.putText(hdr, name, (k * tile[0] + 4, 14), 0, 0.45, (255, 255, 255), 1)
    img = np.vstack([hdr, img])
    cv2.imwrite(str(out), img, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if out.stat().st_size > 380_000:
        out = out.with_suffix(".jpg"); cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--seg", type=Path, required=True)
    ap.add_argument("--models", default="segformer,eomt,m2f_vistas")
    ap.add_argument("--sheet", type=Path)
    ap.add_argument("--frames", default="0,3,8,9,10,15")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    models = a.models.split(",")
    r = score(models, a.seg)
    print(json.dumps(r, indent=1))
    if a.json:
        a.json.write_text(json.dumps(r, indent=1))
    if a.sheet:
        p = sheet(models, a.gt, a.seg, [int(x) for x in a.frames.split(",")], a.sheet)
        print("sheet", p, p.stat().st_size // 1024, "kB")


if __name__ == "__main__":
    main()
