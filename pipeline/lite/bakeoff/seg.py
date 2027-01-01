#!/usr/bin/env python3
"""Bake-off A: semantic segmentation. One model per process (memory), writes coarse group maps on the 724x469 grid.

    OMP_NUM_THREADS=2 nice -n 10 python -m pipeline.lite.bakeoff.seg --model segformer --gt $RS/b2/gt --out $RS/b2/seg

Models (all HF transformers, MPS):
  segformer  nvidia/segformer-b2-finetuned-cityscapes-1024-1024   current default, input 1024x664
  eomt       tue-mps/cityscapes_semantic_eomt_large_1024          MIT card; Cityscapes-trained (NC data)
  m2f_vistas facebook/mask2former-swin-large-mapillary-vistas-semantic   EVAL ONLY (Vistas terms unresolved)

Group ids: 0 other, 1 road, 2 sidewalk, 3 building, 4 vegetation, 5 sky, 6 pole, 7 traffic light, 8 traffic sign,
9 vehicle, 10 person/rider, 11 lane paint (Vistas only), 12 curb (Vistas only), 13 terrain.
"""
import argparse, json, resource, sys, time
from pathlib import Path

import numpy as np

GROUPS = ["other", "road", "sidewalk", "building", "vegetation", "sky", "pole", "light", "sign", "vehicle", "person",
          "paint", "curb", "terrain"]
CITY = {0: 1, 1: 2, 2: 3, 3: 3, 4: 3, 5: 6, 6: 7, 7: 8, 8: 4, 9: 13, 10: 5, 11: 10, 12: 10, 13: 9, 14: 9, 15: 9, 16: 9,
        17: 9, 18: 9}
VISTAS = {"Curb": 12, "Fence": 3, "Guard Rail": 3, "Barrier": 3, "Wall": 3, "Road": 1, "Service Lane": 1,
          "Bike Lane": 1, "Crosswalk - Plain": 11, "Parking": 1, "Sidewalk": 2, "Pedestrian Area": 2, "Curb Cut": 2,
          "Building": 3, "Bridge": 3, "Tunnel": 3, "Person": 10, "Bicyclist": 10, "Motorcyclist": 10,
          "Other Rider": 10, "Lane Marking - Crosswalk": 11, "Lane Marking - General": 11, "Sky": 5,
          "Terrain": 13, "Vegetation": 4, "Street Light": 6, "Pole": 6, "Utility Pole": 6, "Traffic Sign Frame": 8,
          "Traffic Light": 7, "Traffic Sign (Back)": 8, "Traffic Sign (Front)": 8, "Bus": 9, "Car": 9, "Caravan": 9,
          "Motorcycle": 9, "Other Vehicle": 9, "Trailer": 9, "Truck": 9, "Bicycle": 9}
MODELS = {
    "segformer": ("nvidia/segformer-b2-finetuned-cityscapes-1024-1024", "d633b2072669ca68d8f8e309de9b52bfdbf6bf72"),
    "eomt": ("tue-mps/cityscapes_semantic_eomt_large_1024", None),
    "m2f_vistas": ("facebook/mask2former-swin-large-mapillary-vistas-semantic", None),
}
GRID = (724, 469)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", default="1024x664", help="WxH of the network input (SegFormer / Mask2Former)")
    a = ap.parse_args()
    import cv2, torch
    from transformers import AutoImageProcessor
    repo, rev = MODELS[a.model]
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    t0 = time.time()
    if a.model == "segformer":
        from transformers import SegformerForSemanticSegmentation as M
    elif a.model == "eomt":
        from transformers import EomtForUniversalSegmentation as M
    else:
        from transformers import Mask2FormerForUniversalSegmentation as M
    model = M.from_pretrained(repo, revision=rev).to(dev).eval()
    proc = AutoImageProcessor.from_pretrained(repo, revision=rev) if a.model != "segformer" else None
    id2label = model.config.id2label
    lut = np.zeros(256, np.uint8)
    for k, v in id2label.items():
        lut[int(k)] = CITY.get(int(k), 0) if a.model != "m2f_vistas" else VISTAS.get(v, 0)
    load_s = time.time() - t0
    W, H = map(int, a.size.split("x"))
    frames = json.loads((a.gt / "frames.json").read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    times = []
    for f in frames:
        img = cv2.imread(str(a.gt / f"{f['i']:02d}_raw.jpg"))[..., ::-1]
        small = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        t = time.time()
        with torch.inference_mode():
            if a.model == "segformer":
                x = (small.astype(np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
                x = torch.from_numpy(x.transpose(2, 0, 1)[None].astype(np.float32)).to(dev)
                lg = model(pixel_values=x).logits
                lab = torch.nn.functional.interpolate(lg, size=(GRID[1], GRID[0]), mode="bilinear").argmax(1)[0]
            else:
                inp = proc(images=small, return_tensors="pt")
                inp = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inp.items()}
                out = model(**inp)
                lab = proc.post_process_semantic_segmentation(out, target_sizes=[(H, W)])[0]
                lab = torch.nn.functional.interpolate(lab[None, None].float(), size=(GRID[1], GRID[0]), mode="nearest")[0, 0]
            lab = lab.cpu().numpy().astype(np.uint8)
        if dev.type == "mps":
            torch.mps.synchronize()
        times.append(time.time() - t)
        np.save(a.out / f"{a.model}_{f['i']:02d}_native.npy", lab)
        cv2.imwrite(str(a.out / f"{a.model}_{f['i']:02d}.png"), lut[lab])
    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    stats = dict(model=a.model, repo=repo, device=str(dev), size=a.size, load_s=round(load_s, 1),
                 s_per_frame_median=round(float(np.median(times[1:])), 3), s_first=round(times[0], 2),
                 peak_rss_gb=round(mem, 2), mps_alloc_gb=round(torch.mps.driver_allocated_memory() / 1e9, 2) if dev.type == "mps" else None,
                 n_classes=len(id2label), id2label={int(k): v for k, v in id2label.items()})
    (a.out / f"{a.model}_stats.json").write_text(json.dumps(stats, indent=1))
    print({k: v for k, v in stats.items() if k != "id2label"})


if __name__ == "__main__":
    sys.exit(main())
