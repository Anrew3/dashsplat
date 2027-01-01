#!/usr/bin/env python3
"""Bake-off C: vehicle body type + colour from the best crop per track (SigLIP 2 zero-shot, Lab colour).

    OMP_NUM_THREADS=2 nice -n 10 python -m pipeline.lite.bakeoff.vid --root $RS --out $RS/b2/vid [--model google/siglip2-base-patch16-224]

Tracks: RF-DETR-Seg Small + ByteTrack on the front camera, t = 20-40 s at 3 fps. Best crop per track = largest
unclipped box with the highest Laplacian variance (sharpness), at most 3 per track considered. Colour: median Lab of
mask pixels in the lower 70 % of the box (below the roof glass), dropping the brightest 15 % (highlights) and the
darkest 15 % (shadow, tyres), then nearest named colour.
"""
import argparse, json, sys, time
from pathlib import Path

import cv2
import numpy as np

from pipeline.lite.bakeoff.veh import detect_rfdetr, load_rfdetr

TYPES = ["sedan", "hatchback", "SUV", "pickup truck", "van", "minivan", "box truck", "bus", "motorcycle", "station wagon"]
COLOURS = {"white": (92, 0, 0), "silver": (72, 0, 0), "grey": (50, 0, 0), "black": (12, 0, 0), "red": (45, 60, 40),
           "blue": (35, 10, -45), "green": (40, -35, 20), "brown": (30, 15, 25), "yellow": (85, -5, 75),
           "orange": (62, 40, 65), "beige": (75, 4, 18)}
MAKES = ["Toyota", "Honda", "Ford", "Chevrolet", "Nissan", "Jeep", "Tesla", "Hyundai", "Kia", "Subaru", "BMW",
         "Mercedes-Benz", "Volkswagen", "Dodge", "Ram", "GMC", "Mazda", "Lexus"]


def to_lab(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255; lab[..., 1] -= 128; lab[..., 2] -= 128
    return lab


def road_cast(frame):
    """(a, b) of the road ahead (assumed neutral grey asphalt): the frame's colour cast, e.g. the green tint of
    this camera in rain, subtracted from the vehicle colour before naming it."""
    h, w = frame.shape[:2]
    px = to_lab(frame[int(0.72 * h):int(0.92 * h), int(0.35 * w):int(0.65 * w)]).reshape(-1, 3)
    return np.median(px[:, 1:], 0)


def lab_name(rgb, mask, cast):
    lab = to_lab(rgb)
    m = mask.copy(); m[: int(0.3 * mask.shape[0])] = False
    px = lab[m]
    if len(px) < 30:
        return None, None
    lo, hi = np.percentile(px[:, 0], [15, 85])
    px = px[(px[:, 0] >= lo) & (px[:, 0] <= hi)]
    L, a_, b_ = np.median(px, 0) - np.array([0, cast[0], cast[1]])
    C, hue = float(np.hypot(a_, b_)), float(np.degrees(np.arctan2(b_, a_)) % 360)
    if C >= 10:   # CIELAB hue angles: red ~40, orange ~60, yellow ~100, green ~140, cyan ~200, blue ~300
        name = ("red" if hue < 30 or hue >= 335 else "orange" if hue < 75 else "yellow" if hue < 110 else
                "green" if hue < 200 else "blue")
        if name == "red" and L > 45:
            name = "orange"
    else:
        name = "white" if L > 70 else "silver" if L > 52 else "grey" if L > 28 else "black"
    return name, [round(float(L), 1), round(float(a_), 1), round(float(b_), 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="google/siglip2-base-patch16-224")
    a = ap.parse_args()
    import torch
    from trackers import ByteTrackTracker
    from transformers import AutoModel, AutoProcessor
    a.out.mkdir(parents=True, exist_ok=True)
    kf = json.loads((a.root / "depth/keyframes.json").read_text())["frames"]["front"]
    rows = [min(kf, key=lambda e: abs(e["t"] - t)) for t in np.arange(20.0, 40.0, 1 / 3)]
    m, _ = load_rfdetr("small")
    tr = ByteTrackTracker(frame_rate=3.0, lost_track_buffer=6, minimum_consecutive_frames=2)
    best = {}
    for e in rows:
        im = cv2.cvtColor(cv2.imread(str(a.root / f"data/drive/frames/front/{e['n']:06d}.jpg")), cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, (1448, 938), interpolation=cv2.INTER_AREA)
        d = detect_rfdetr(m, im, 0.4)
        r = tr.update(d)
        if r.tracker_id is None:
            continue
        for k in range(len(r)):
            tid = int(r.tracker_id[k])
            if tid < 0:
                continue
            x0, y0, x1, y1 = [int(v) for v in r.xyxy[k]]
            if x0 < 3 or x1 > im.shape[1] - 3 or y1 > im.shape[0] - 3 or (y1 - y0) < 28 or r.mask is None:
                continue
            crop = im[y0:y1, x0:x1]
            sharp = float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), cv2.CV_32F).var())
            score = (x1 - x0) * (y1 - y0) * min(sharp, 400.0)
            if tid not in best or score > best[tid]["score"]:
                best[tid] = dict(score=score, crop=crop.copy(), cast=road_cast(im), mask=r.mask[k][y0:y1, x0:x1].copy(), t=e["t"],
                                 cls=int(r.class_id[k]), box=[x0, y0, x1, y1])
    del m
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModel.from_pretrained(a.model).to(dev).eval()
    load_s = time.time() - t0

    def zs(imgs, labels, tmpl):
        texts = [tmpl.format(x) for x in labels]
        inp = proc(text=texts, images=imgs, padding="max_length", max_length=64, return_tensors="pt").to(dev)
        with torch.inference_mode():
            lg = model(**inp).logits_per_image
        return lg.softmax(-1).cpu().numpy()

    tids = sorted(best)
    imgs = [best[i]["crop"] for i in tids]
    t = time.time()
    pt = zs(imgs, TYPES, "a photo of a {} on the road")
    pc = zs(imgs, list(COLOURS), "a photo of a {} car")
    pm = zs(imgs, MAKES, "a photo of a {} vehicle")
    dt = (time.time() - t) / max(len(tids), 1)
    res = []
    tiles = []
    for k, tid in enumerate(tids):
        b = best[tid]
        cname, lab = lab_name(b["crop"], b["mask"], b["cast"])
        ent = dict(track=tid, t=b["t"], box=b["box"], coco=b["cls"],
                   type=[TYPES[j] for j in np.argsort(-pt[k])[:2]], type_p=[round(float(pt[k][j]), 2) for j in np.argsort(-pt[k])[:2]],
                   siglip_colour=list(COLOURS)[int(pc[k].argmax())], siglip_colour_p=round(float(pc[k].max()), 2),
                   lab_colour=cname, lab=lab, make=[MAKES[j] for j in np.argsort(-pm[k])[:2]],
                   make_p=[round(float(pm[k][j]), 2) for j in np.argsort(-pm[k])[:2]])
        res.append(ent)
        c = cv2.resize(b["crop"], (160, 120), interpolation=cv2.INTER_AREA)[..., ::-1].copy()
        cv2.rectangle(c, (0, 0), (160, 30), (0, 0, 0), -1)
        cv2.putText(c, f"T{tid} {ent['type'][0]} {ent['type_p'][0]}", (2, 11), 0, 0.38, (0, 255, 255), 1)
        cv2.putText(c, f"lab:{cname} sig:{ent['siglip_colour']}", (2, 24), 0, 0.38, (0, 255, 0), 1)
        tiles.append(c)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(str(a.out / "crops.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    meta = dict(model=a.model, tracks=len(tids), load_s=round(load_s, 1), s_per_crop_all_three_prompts=round(dt, 3),
                device=str(dev), results=res)
    (a.out / "vid.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "results"}))
    for r_ in res:
        print(r_["track"], r_["t"], r_["type"], r_["type_p"], r_["lab_colour"], r_["siglip_colour"], r_["make"], r_["make_p"])


if __name__ == "__main__":
    sys.exit(main())
