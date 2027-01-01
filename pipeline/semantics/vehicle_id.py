#!/usr/bin/env python3
"""Vehicle body type (SigLIP 2 zero-shot) and colour (Lab, road-cast corrected) for the tracked vehicles.

    python -m pipeline.semantics.vehicle_id --root $RS --scene <scene dir> [--max-crops 3]

Reads <scene>/objects.json (vehicles.py), projects each track's 3D box into the keyframe photos, takes the best
crop per track (largest unclipped box x sharpness, research/10 section 3), and renames the object
"<colour> <type>[ parked]" so viewer/src/render/vehicles.ts `vehicleKind` picks the body (sedan, hatchback, SUV,
pickup, van, minivan, truck, bus) and `namedPaint` repaints it (vehicleCatalog.ts). Make is NOT estimated (research/10:
unusable). Writes <root>/maps/semantics/vehicle_id.json with the evidence. A track with no usable crop, or a type
probability under --min-p, keeps its name (type) or colour. Weights: google/siglip2-base-patch16-224 (cached,
Apache-2.0); runs offline on MPS/CPU.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common import rig as crig  # noqa: E402

TYPES = ["sedan", "hatchback", "SUV", "pickup truck", "van", "minivan", "box truck", "bus", "station wagon"]
WORD = {"sedan": "sedan", "hatchback": "hatchback", "SUV": "SUV", "pickup truck": "pickup", "van": "van",
        "minivan": "minivan", "box truck": "truck", "bus": "bus", "station wagon": "sedan"}


def to_lab(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255
    lab[..., 1] -= 128
    lab[..., 2] -= 128
    return lab


def road_cast(frame):
    """(a, b) of the road ahead (assumed neutral asphalt): the camera's colour cast."""
    h, w = frame.shape[:2]
    px = to_lab(frame[int(0.72 * h):int(0.92 * h), int(0.35 * w):int(0.65 * w)]).reshape(-1, 3)
    return np.median(px[:, 1:], 0)


def lab_name(crop, cast):
    """Colour of the lower middle of a vehicle crop (below the glass, off the road at the sides), highlights and
    shadows dropped, cast removed."""
    h, w = crop.shape[:2]
    reg = crop[int(0.35 * h):int(0.92 * h), int(0.15 * w):int(0.85 * w)]
    px = to_lab(reg).reshape(-1, 3)
    if len(px) < 30:
        return None
    lo, hi = np.percentile(px[:, 0], [15, 85])
    px = px[(px[:, 0] >= lo) & (px[:, 0] <= hi)]
    L, a_, b_ = np.median(px, 0) - np.array([0, cast[0], cast[1]])
    C, hue = float(np.hypot(a_, b_)), float(np.degrees(np.arctan2(b_, a_)) % 360)
    if C >= 10:
        name = ("red" if hue < 30 or hue >= 335 else "orange" if hue < 75 else "yellow" if hue < 110 else
                "green" if hue < 200 else "blue")
        if name == "red" and L > 45:
            name = "orange"
        return name
    return "white" if L > 70 else "silver" if L > 52 else "grey" if L > 28 else "black"


def corners(o, t):
    tr = o["track"]
    x, y, z = (float(np.interp(t, tr["t"], tr[k])) for k in ("x", "y", "z"))
    yaw = float(np.interp(t, tr["t"], np.unwrap(tr["yaw"])))
    L, W, H = o["size"]
    c, s = np.cos(yaw), np.sin(yaw)
    pts = [(sx * L / 2, sy * W / 2, sz * H) for sx in (-1, 1) for sy in (-1, 1) for sz in (0, 1)]
    return np.array([[x + c * a - s * b, y + s * a + c * b, z + d] for a, b, d in pts])


def best_crops(root, objs, rig, traj, kf, max_crops):
    out = {}
    for o in objs:
        t0, t1 = o["t_first"], o["t_last"]
        cand = []
        for cam, rows in kf.items():
            if cam not in rig:
                continue
            for e in rows:
                if not t0 <= e["t"] <= t1 or not (o["track"]["t"][0] <= e["t"] <= o["track"]["t"][-1]):
                    continue
                cand.append((cam, e))
        # cheap pre-rank: projected box area, then sharpness on the few biggest
        scored = []
        for cam, e in cand:
            C = rig[cam]
            T = crig.T_world_cam(C, e["t"], trajectory=traj)
            P = (np.linalg.inv(T) @ np.c_[corners(o, e["t"]), np.ones(8)].T).T[:, :3]
            if (P[:, 2] < 1.0).any():
                continue
            uv, ok = C.project(P)
            if not np.all(ok):
                continue
            x0, y0 = uv.min(0)
            x1, y1 = uv.max(0)
            if x0 < 4 or y0 < 4 or x1 > C.width - 4 or y1 > C.height - 4 or (y1 - y0) < 0.03 * C.height:
                continue
            scored.append(((x1 - x0) * (y1 - y0), cam, e, (x0, y0, x1, y1)))
        scored.sort(key=lambda r: -r[0])
        best = None
        for area, cam, e, bb in scored[:max_crops]:
            im = cv2.imread(str(root / "data/drive/frames" / cam / f"{e['n']:06d}.jpg"))
            if im is None:
                continue
            C = rig[cam]
            k = im.shape[1] / C.width
            x0, y0, x1, y1 = [int(v * k) for v in bb]
            crop = cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
            if crop.size == 0:
                continue
            crop = cv2.resize(crop, (min(crop.shape[1], 320), int(crop.shape[0] * min(1.0, 320 / crop.shape[1]))),
                              interpolation=cv2.INTER_AREA)
            sharp = float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), cv2.CV_32F).var())
            sc = area * min(sharp, 400.0)
            if best is None or sc > best["score"]:
                small = cv2.cvtColor(cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2)), cv2.COLOR_BGR2RGB)
                best = dict(score=sc, crop=crop, cast=road_cast(small), cam=cam, n=e["n"], t=e["t"])
        if best:
            out[o["id"]] = best
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--scene", required=True, type=Path)
    ap.add_argument("--max-crops", type=int, default=3)
    ap.add_argument("--min-p", type=float, default=0.3, help="body type probability needed to rename")
    ap.add_argument("--model", default="google/siglip2-base-patch16-224")
    a = ap.parse_args(argv)
    root = a.root.resolve()
    doc = json.loads((a.scene / "objects.json").read_text())
    objs = [o for o in doc["objects"] if o.get("class") in ("car", "truck", "bus")]
    if not objs:
        print("[vehicle_id] no vehicles")
        return 0
    rig = crig.load_rig(root / "calib/rig.json")
    traj = crig.Trajectory(root / "poses/ego.npz")
    kf = json.loads((root / "depth/keyframes.json").read_text())["frames"]
    best = best_crops(root, objs, rig, traj, kf, a.max_crops)
    print(f"[vehicle_id] {len(best)} of {len(objs)} vehicles have a usable crop")
    if not best:
        return 0
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from transformers import AutoModel, AutoProcessor
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModel.from_pretrained(a.model).to(dev).eval()
    ids = sorted(best)
    texts = [f"a photo of a {x} on the road" for x in TYPES]
    inp = proc(text=texts, images=[best[i]["crop"] for i in ids], padding="max_length", max_length=64,
               return_tensors="pt").to(dev)
    with torch.inference_mode():
        p = model(**inp).logits_per_image.softmax(-1).cpu().numpy()
    ev = []
    byid = {o["id"]: o for o in objs}
    for k, i in enumerate(ids):
        o, b = byid[i], best[i]
        j = int(p[k].argmax())
        colour = lab_name(b["crop"], b["cast"])
        old = o["name"]
        words = old.split()
        kind = WORD[TYPES[j]] if p[k][j] >= a.min_p and o["class"] == "car" else None
        if o["class"] == "bus":
            kind = "bus"
        elif o["class"] == "truck" and kind not in ("pickup", "truck", "van"):
            kind = "truck"
        kind = kind or " ".join(w for w in words[1:] if w != "parked") or o["class"]
        o["name"] = f"{colour or words[0]} {kind}" + (" parked" if "parked" in words else "")
        ev.append(dict(id=i, old=old, name=o["name"], type=TYPES[j], p=round(float(p[k][j]), 2), colour=colour,
                       cam=b["cam"], frame=b["n"], t=round(b["t"], 2)))
        print(f"  {i}: {old!r} -> {o['name']!r} ({TYPES[j]} {p[k][j]:.2f}, {b['cam']} t={b['t']:.1f})")
    (a.scene / "objects.json").write_text(json.dumps(doc))
    out = root / "maps/semantics"
    out.mkdir(parents=True, exist_ok=True)
    (out / "vehicle_id.json").write_text(json.dumps(dict(model=a.model, results=ev), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
