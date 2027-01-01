#!/usr/bin/env python3
"""Bake-off D (image level): Vistas lane-marking masks vs the classical paint test the atlas lane extractor uses
(white top-hat on luminance + yellow in HSV, pipeline/semantics/lanes.py detect_paint), both on the front frames,
restricted to the road region. This is NOT the atlas-level metric of research/07 (no lane-line ground truth exists):
it only measures agreement and how far up the road each reaches.

    python -m pipeline.lite.bakeoff.paint --gt $RS/b2/gt --seg $RS/b2/seg --out pipeline/lite/report/bakeoff-lanes.png
"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np


def classical(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, k)
    t = float(np.clip(cv2.threshold(th, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0], 25, 90))
    white = th > t
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    yellow = (hsv[..., 0] > 15) & (hsv[..., 0] < 35) & (hsv[..., 1] > 90) & (hsv[..., 2] > 90)
    return white | yellow


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--seg", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", default="0,1,2,3,4,5,6,7,8,9")
    a = ap.parse_args()
    rows, stats = [], []
    for i in map(int, a.frames.split(",")):
        bgr = cv2.resize(cv2.imread(str(a.gt / f"{i:02d}_raw.jpg")), (724, 469), interpolation=cv2.INTER_AREA)
        sf = cv2.imread(str(a.seg / f"segformer_{i:02d}.png"), 0)
        vi = cv2.imread(str(a.seg / f"m2f_vistas_{i:02d}.png"), 0)
        road = cv2.dilate((sf == 1).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        road[:int(0.45 * 469)] = road[:int(0.45 * 469)]  # keep the whole road region, horizon included
        vp = (vi == 11) & road
        cp = classical(bgr) & (sf == 1)
        near = lambda m, r=3: cv2.dilate(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
        v_ok = (vp & near(cp)).sum() / max(vp.sum(), 1)
        c_ok = (cp & near(vp)).sum() / max(cp.sum(), 1)
        ys = lambda m: int(np.nonzero(m.any(1))[0].min()) if m.any() else -1
        stats.append(dict(frame=i, vistas_px=int(vp.sum()), classical_px=int(cp.sum()),
                          vistas_confirmed_by_classical=round(float(v_ok), 2), classical_found_by_vistas=round(float(c_ok), 2),
                          top_row_vistas=ys(vp), top_row_classical=ys(cp)))
        t = bgr.copy(); t[cp] = (0, 255, 255)           # classical = yellow
        t2 = bgr.copy(); t2[vp] = (255, 255, 0)         # vistas = cyan
        rows.append(np.hstack([cv2.resize(x, (362, 234), interpolation=cv2.INTER_AREA) for x in (bgr, t, t2)]))
    img = np.vstack(rows[::2])
    hdr = np.zeros((18, img.shape[1], 3), np.uint8)
    for k, n in enumerate(["frame", "classical top-hat/HSV paint (yellow)", "Vistas lane marking (cyan, eval only)"]):
        cv2.putText(hdr, n, (k * 362 + 4, 13), 0, 0.42, (255, 255, 255), 1)
    cv2.imwrite(str(a.out), np.vstack([hdr, img]), [cv2.IMWRITE_JPEG_QUALITY, 80] if a.out.suffix == ".jpg" else [])
    m = lambda k: round(float(np.mean([s[k] for s in stats])), 2)
    summ = dict(mean_vistas_confirmed=m("vistas_confirmed_by_classical"), mean_classical_found=m("classical_found_by_vistas"),
                mean_top_row_vistas=m("top_row_vistas"), mean_top_row_classical=m("top_row_classical"), per_frame=stats)
    print(json.dumps({k: v for k, v in summ.items() if k != "per_frame"}))
    (a.out.with_suffix(".json")).write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
