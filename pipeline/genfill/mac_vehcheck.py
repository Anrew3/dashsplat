"""MACGEN2 check: did the generative redraw put vehicles where the render had none? (pipeline/lite/MACGEN.md)

Segments the fixer's INPUT (the render) and each OUTPUT with Mask2Former Vistas (EVAL ONLY, segmodels.py) and counts
vehicle pixels (Cityscapes ids 13-18: car, truck, bus, train, motorcycle, bicycle) in the output that are not within
`--dilate` px of a vehicle in the input: "new vehicle" pixels, as a fraction of the image, and blobs of them larger
than 0.1 % of the image ("new vehicles"). Runs in the main .venv:

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pipeline.genfill.mac_vehcheck <dir> --input render-atlas \
        --outputs fix-A-far,fix-A-poseclean [--every 1] [--out vehcheck.json]
<dir>/<input>/<id>.png and <dir>/<output>/<id>.png (a clip folder works too: --input render --outputs final).
"""
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
VEH = (13, 14, 15, 16, 17, 18)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--input", default="render-atlas")
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--dilate", type=int, default=15, help="px at 724 wide (scaled with the image)")
    ap.add_argument("--out", default="vehcheck.json")
    ap.add_argument("--max-side", type=int, default=1024)
    a = ap.parse_args(argv)
    from pipeline.lite.segmodels import load
    fn, repo, _ = load("m2f_vistas", "mps")
    ids = sorted(p.stem for p in (a.dir / a.input).glob("*.png") if not p.stem.endswith(".tmp"))[::a.every]
    outs = a.outputs.split(",")
    res = {o: dict(new_frac=[], new_blobs=0, frames_with_new=0, ids_with_new=[]) for o in outs}
    res["_input"] = dict(veh_frac=[])
    seg_cache = a.dir / "seg-cache"
    seg_cache.mkdir(exist_ok=True)

    def seg(tag, i):
        c = seg_cache / f"{tag}__{i}.png"
        if c.exists():
            return cv2.imread(str(c), cv2.IMREAD_UNCHANGED)
        im = cv2.imread(str(a.dir / tag / f"{i}.png"))[:, :, ::-1]
        h, w = im.shape[:2]
        s = min(1.0, a.max_side / max(h, w))
        small = cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else im
        lab, _ = fn(np.ascontiguousarray(small))
        lab = cv2.resize(lab, (w, h), interpolation=cv2.INTER_NEAREST) if s < 1 else lab
        cv2.imwrite(str(c), lab)
        return lab

    for i in ids:
        if not all((a.dir / o / f"{i}.png").exists() for o in outs):
            continue
        lin = seg(a.input, i)
        vin = np.isin(lin, VEH)
        H, W = vin.shape
        r = max(1, int(round(a.dilate * W / 724)))
        near_in = cv2.dilate(vin.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
        res["_input"]["veh_frac"].append(float(vin.mean()))
        # "on the road": new vehicle pixels on what the input shows as road (a mover copied from the reference);
        # off-road ones are mostly parked cars the fixer sharpens out of the render's smeared static cars
        road_in = cv2.dilate((lin == 0).astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
        for o in outs:
            vo = np.isin(seg(o, i), VEH)
            new = vo & ~near_in
            res[o].setdefault("road_frac", []).append(float((new & road_in).mean()))
            nr, _, sr, _ = cv2.connectedComponentsWithStats((new & road_in).astype(np.uint8))
            res[o]["road_blobs"] = res[o].get("road_blobs", 0) + int((sr[1:, cv2.CC_STAT_AREA] > 0.0005 * H * W).sum())
            n, cc, st, _ = cv2.connectedComponentsWithStats(new.astype(np.uint8))
            big = int((st[1:, cv2.CC_STAT_AREA] > 0.001 * H * W).sum())
            res[o]["new_frac"].append(float(new.mean()))
            res[o]["new_blobs"] += big
            if big:
                res[o]["frames_with_new"] += 1
                res[o]["ids_with_new"].append(i)
        print(i, {o: round(res[o]["new_frac"][-1] * 100, 3) for o in outs}, flush=True)
    summ = dict(frames=len(res["_input"]["veh_frac"]), input_vehicle_pct=round(100 * float(np.mean(res["_input"]["veh_frac"])), 3),
                model=repo + " (EVAL ONLY)")
    for o in outs:
        summ[o] = dict(new_vehicle_pct=round(100 * float(np.mean(res[o]["new_frac"])), 4),
                       new_vehicle_pct_p99=round(100 * float(np.percentile(res[o]["new_frac"], 99)), 3),
                       new_vehicle_blobs=res[o]["new_blobs"], frames_with_new=res[o]["frames_with_new"],
                       ids_with_new=res[o]["ids_with_new"][:40],
                       on_road_pct=round(100 * float(np.mean(res[o]["road_frac"])), 4), on_road_blobs=res[o]["road_blobs"])
    (a.dir / a.out).write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
