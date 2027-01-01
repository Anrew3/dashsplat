#!/usr/bin/env python3
"""Bake-off B: vehicle detection + tracking.

    OMP_NUM_THREADS=2 nice -n 10 python -m pipeline.lite.bakeoff.veh --gt $RS/b2/gt --root $RS --out $RS/b2/veh --stage det|track

det:   recall of the hand-drawn vehicle boxes (20 frames, all cameras) for
         mask  = connected components of SegFormer class 13-18 (what the current tracker detects from)
         rfdetr = RF-DETR-Seg Small (Apache-2.0), COCO car/truck/bus/motorcycle, conf >= 0.4
track: front camera t = 20-32.5 s at 4 fps (the Budget truck is the largest vehicle throughout, so the number of
       distinct ids given to the largest detection per frame is an ID-switch proxy) for
         mask     = pipeline.lite.perceive.instances (IoU between consecutive frames, the current tracker)
         bytetrack, botsort = Roboflow `trackers` on RF-DETR-Seg detections (Apache-2.0)
"""
import argparse, json, resource, sys, time
from pathlib import Path

import cv2
import numpy as np

from pipeline.lite.bakeoff.boxlabels import LABELS

COCO_VEH = {3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}
GRID = (724, 469)


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def load_rfdetr(size="small"):
    import rfdetr, torch
    cls = dict(nano=rfdetr.RFDETRSegNano, small=rfdetr.RFDETRSegSmall, medium=rfdetr.RFDETRSegMedium)[size]
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    m = cls(device=dev)
    return m, dev


def detect_rfdetr(m, rgb, conf=0.4):
    from PIL import Image
    d = m.predict(Image.fromarray(rgb), threshold=conf)
    keep = np.isin(d.class_id, list(COCO_VEH))
    return d[keep]


def mask_components(lab, min_area=20):
    boxes = []
    m = ((lab >= 13) & (lab <= 18)).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] >= min_area:
            x, y, w, h = st[k, :4]
            boxes.append((x, y, x + w, y + h))
    return boxes


def stage_det(a):
    seg = a.out.parent / "seg"
    m, dev = load_rfdetr(a.size)
    frames = json.loads((a.gt / "frames.json").read_text())
    res = {"mask": dict(tp=0, n=0, det=0), "rfdetr": dict(tp=0, n=0, det=0)}
    by_dist = {"mask": {}, "rfdetr": {}}
    times = []
    for f in frames:
        i = f["i"]
        gt = [b for b in LABELS[i].get("vehicle", [])]
        rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(a.gt / f"{i:02d}_raw.jpg")), GRID, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        big = cv2.cvtColor(cv2.imread(str(a.gt / f"{i:02d}_raw.jpg")), cv2.COLOR_BGR2RGB)
        big = cv2.resize(big, (1448, int(big.shape[0] * 1448 / big.shape[1])), interpolation=cv2.INTER_AREA)
        t = time.time()
        d = detect_rfdetr(m, big)
        times.append(time.time() - t)
        sx, sy = GRID[0] / big.shape[1], GRID[1] / big.shape[0]
        rb = [(x0 * sx, y0 * sy, x1 * sx, y1 * sy) for x0, y0, x1, y1 in d.xyxy]
        lab = np.load(seg / f"segformer_{i:02d}_native.npy")
        mb = mask_components(lab)
        for name, dets in (("mask", mb), ("rfdetr", rb)):
            r = res[name]; r["det"] += len(dets)
            for g in gt:
                r["n"] += 1
                hit = any(iou(g, d_) >= 0.3 for d_ in dets)
                r["tp"] += hit
                h = g[3] - g[1]
                band = "<12px" if h < 12 else ("12-25px" if h < 25 else ">=25px")
                b = by_dist[name].setdefault(band, [0, 0]); b[0] += hit; b[1] += 1
    out = {k: dict(recall=round(v["tp"] / max(v["n"], 1), 3), gt_boxes=v["n"], detections=v["det"],
                   by_box_height={b: f"{h}/{n}" for b, (h, n) in by_dist[k].items()}) for k, v in res.items()}
    out["rfdetr_seg_small"] = dict(device=dev, s_per_frame_median=round(float(np.median(times[1:])), 3), s_first=round(times[0], 2),
                                   peak_rss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), input="1448 px wide")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "det.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def clip_frames(root, t0=20.0, t1=32.5, fps=4.0):
    tl = np.load(root / "data/drive/timeline.npz")
    meta = json.loads((root / "data/drive/meta.json").read_text())
    ts = np.arange(t0, t1 + 1e-6, 1 / fps)
    return ts, meta


def stage_track(a):
    import supervision as sv
    import torch
    from trackers import BoTSORTTracker, ByteTrackTracker
    from pipeline.lite import perceive
    root = a.root
    kf = json.loads((root / "depth/keyframes.json").read_text())["frames"]["front"]
    tts = np.arange(20.0, 32.5 + 1e-6, 0.25)
    rows = [min(kf, key=lambda e: abs(e["t"] - t)) for t in tts]
    # frames for the clip, cached at 1448 wide
    imgs = [cv2.cvtColor(cv2.imread(str(root / f"data/drive/frames/front/{e['n']:06d}.jpg")), cv2.COLOR_BGR2RGB) for e in rows]
    imgs = [cv2.resize(x, (1448, 938), interpolation=cv2.INTER_AREA) for x in imgs]
    out = {}
    # (1) current: SegFormer + IoU mask-component tracker
    M = perceive.Models()
    state, prev, ids_big, times, nids = {"next_id": 1}, [], [], [], set()
    wm = np.ones((GRID[1], GRID[0]), bool)
    for im in imgs:
        t = time.time()
        lab, prob, _ = M(im)
        _, info, prev = perceive.instances(lab, prob, wm, prev, state)
        times.append(time.time() - t)
        veh = [d for d in info if d["label"] in (13, 14, 15)]
        for d in veh:
            nids.add(d["id"])
        ids_big.append(max(veh, key=lambda d: d["area"])["id"] if veh else None)
    out["mask"] = summarise(ids_big, len(nids), times, "segformer+depth model skipped: seg only incl. depth fwd")
    del M
    # (2,3) RF-DETR-Seg + ByteTrack / BoT-SORT
    m, dev = load_rfdetr(a.size)
    dets, dtimes = [], []
    for im in imgs:
        t = time.time(); dets.append(detect_rfdetr(m, im, 0.3)); dtimes.append(time.time() - t)
    for name, T in (("bytetrack", ByteTrackTracker), ("botsort", BoTSORTTracker)):
        tr = T(frame_rate=4.0, lost_track_buffer=8, minimum_consecutive_frames=2) if name == "bytetrack" else T(frame_rate=4.0, lost_track_buffer=8)
        ids_big, nids, times = [], set(), []
        for im, d in zip(imgs, dets):
            t = time.time()
            r = tr.update(d, frame=im) if name == "botsort" else tr.update(d)
            times.append(time.time() - t)
            ok = r.tracker_id is not None and len(r) and (r.tracker_id >= 0)
            if r.tracker_id is None or not len(r):
                ids_big.append(None); continue
            area = (r.xyxy[:, 2] - r.xyxy[:, 0]) * (r.xyxy[:, 3] - r.xyxy[:, 1])
            sel = r.tracker_id >= 0
            if not sel.any():
                ids_big.append(None); continue
            nids.update(int(x) for x in r.tracker_id[sel])
            ids_big.append(int(r.tracker_id[sel][np.argmax(area[sel])]))
        out[name] = summarise(ids_big, len(nids), times, "tracker step only")
        out[name]["detector_s_per_frame"] = round(float(np.median(dtimes[1:])), 3)
    out["frames"] = len(imgs)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "track.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def summarise(ids_big, n_ids, times, note):
    seq = [i for i in ids_big if i is not None]
    switches = sum(1 for x, y in zip(seq, seq[1:]) if x != y)
    return dict(distinct_ids_total=n_ids, largest_vehicle_id_switches=switches, largest_vehicle_ids=sorted(set(seq)),
                frames_without_largest=sum(i is None for i in ids_big), s_per_frame_median=round(float(np.median(times[1:])), 3), note=note)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", choices=["det", "track"], required=True)
    ap.add_argument("--size", default="small")
    a = ap.parse_args()
    (stage_det if a.stage == "det" else stage_track)(a)


if __name__ == "__main__":
    sys.exit(main())
