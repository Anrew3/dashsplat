#!/usr/bin/env python3
"""Preview for bakeoff B/C: SegFormer mask components vs RF-DETR-Seg boxes on three frames (labelled boxes in
yellow), above the best-crop type/colour sheet written by vid.py.

    python -m pipeline.lite.bakeoff.vsheet --gt $RS/b2/gt --seg $RS/b2/seg --vid $RS/b2/vid --out pipeline/lite/report/bakeoff-vehicles.jpg
(run with the venv that has rfdetr)
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from pipeline.lite.bakeoff.boxlabels import LABELS
from pipeline.lite.bakeoff.veh import detect_rfdetr, load_rfdetr, mask_components


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--seg", type=Path, required=True)
    ap.add_argument("--vid", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", default="3,8,9")
    a = ap.parse_args()
    m, _ = load_rfdetr("small")
    rows = []
    for i in map(int, a.frames.split(",")):
        raw = cv2.imread(str(a.gt / f"{i:02d}_raw.jpg"))
        big = cv2.resize(raw, (1448, int(raw.shape[0] * 1448 / raw.shape[1])), interpolation=cv2.INTER_AREA)
        d = detect_rfdetr(m, big[..., ::-1].copy())
        sm = cv2.resize(raw, (724, 469), interpolation=cv2.INTER_AREA)
        left, right = sm.copy(), sm.copy()
        for x0, y0, x1, y1 in mask_components(np.load(a.seg / f"segformer_{i:02d}_native.npy")):
            cv2.rectangle(left, (x0, y0), (x1, y1), (255, 128, 0), 1)
        for x0, y0, x1, y1 in d.xyxy:
            cv2.rectangle(right, (int(x0 / 2), int(y0 / 2)), (int(x1 / 2), int(y1 / 2)), (0, 255, 0), 1)
        for im in (left, right):
            for x0, y0, x1, y1 in LABELS[i].get("vehicle", []):
                cv2.rectangle(im, (x0, y0), (x1, y1), (0, 255, 255), 1)
        rows.append(np.hstack([cv2.resize(x, (480, 311), interpolation=cv2.INTER_AREA) for x in (left, right)]))
    top = np.vstack(rows)
    crops = cv2.imread(str(a.vid / "crops.jpg"))
    crops = cv2.resize(crops, (top.shape[1], int(crops.shape[0] * top.shape[1] / crops.shape[1])), interpolation=cv2.INTER_AREA)
    hdr = np.zeros((18, top.shape[1], 3), np.uint8)
    cv2.putText(hdr, "mask components (blue)  |  RF-DETR-Seg S (green)  |  labels yellow", (4, 13), 0, 0.45, (255, 255, 255), 1)
    cv2.imwrite(str(a.out), np.vstack([hdr, top, crops]), [cv2.IMWRITE_JPEG_QUALITY, 78])
    print(a.out, a.out.stat().st_size // 1024, "kB")


if __name__ == "__main__":
    main()
