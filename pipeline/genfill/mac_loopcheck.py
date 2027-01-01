"""MACGEN2: the loop's DifixImprover before (MACGEN: heading-nearest references within 1 s, as photographed, nothing
restored) and after (viewpoint-scored references with their movers replaced, photo-supported road restored) on the
loop's own probes, with new-vehicle pixels counted by Mask2Former Vistas (EVAL ONLY) and a sheet
pipeline/lite/report/macgen2-loop-probes.png. Main .venv (the fixer runs in its genfill-venv worker):

    PYTHONPATH=$THIRD/metalsplat-84e8c3a/src OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pipeline.genfill.mac_loopcheck \
        --root $W/hf5min --base $W/v4-work/runs/final5k/work/splats.npz --out $W/genwork2/loopcheck
"""
import argparse, json, sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common.rig import Trajectory  # noqa: E402
from pipeline.lite import loop as L  # noqa: E402
from pipeline.lite.common import save_small_png  # noqa: E402

VEH = (13, 14, 15, 16, 17, 18)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--t0", type=float, default=20.0)
    ap.add_argument("--t1", type=float, default=30.0)
    ap.add_argument("--probes", default="lane+3.00@50,chase@100,orbit+150@150,back-2.00@100,lane-3.00@150,chase@200")
    ap.add_argument("--report", type=Path, default=Path(__file__).resolve().parents[1] / "lite" / "report")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    traj = Trajectory(a.root / "poses/ego.npz")
    _, P, _ = L.path_samples(traj, a.t0 - 2, a.t1 + 2, 0.05)
    ground_z, path_xy = float(np.median(P[:, 2])), P[:, :2]
    names = a.probes.split(",")
    probes = [p for p in L.probe_poses(traj, a.t0, a.t1, 10.0) if p["name"] in names]
    real = L.RealViews(a.root, a.t0, a.t1, a.base.parent / "summary.json", every=2)
    scene = L.Scene(a.base, "mps")
    real.refresh(scene)
    ctx = SimpleNamespace(real=real, scene=scene, round=1)
    rendered = list(L.render_probes(scene, probes, ground_z, path_xy, real))
    res = {}
    outs = {}
    for tag, legacy in (("macgen", True), ("macgen2", False)):
        imp = L.DifixImprover(timestep=199, n_refs=2, legacy=legacy)
        for q in rendered:
            r = imp.improve(q, ctx)
            outs[(tag, q["name"])] = (np.clip(r["rgb"], 0, 1) * 255 + 0.5).astype(np.uint8)
            res.setdefault(tag, {})[q["name"]] = r["stats"]
        imp.close()
    from pipeline.lite.segmodels import load
    seg, _, _ = load("m2f_vistas", "mps")
    rows = []
    for q in rendered:
        R = (np.clip(q["rgb"], 0, 1) * 255 + 0.5).astype(np.uint8)
        vin = np.isin(seg(R)[0], VEH)
        near_in = cv2.dilate(vin.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0
        tiles = [L.label(R / 255.0, f"probe {q['name']} (render)")]
        for tag in ("macgen", "macgen2"):
            o = outs[(tag, q["name"])]
            new = np.isin(seg(o)[0], VEH) & ~near_in
            res[tag][q["name"]]["new_vehicle_pct"] = round(100 * float(new.mean()), 3)
            vis = o.copy()
            vis[new] = (0.4 * vis[new] + 0.6 * np.array([255, 0, 255])).astype(np.uint8)
            tiles.append(L.label(vis / 255.0, f"{'MACGEN' if tag == 'macgen' else 'MACGEN2'}  new vehicle px {100 * new.mean():.2f} %"))
        rows.append(np.concatenate(tiles, 1))
    for tag in ("macgen", "macgen2"):
        res[tag]["_mean_new_vehicle_pct"] = round(float(np.mean([v["new_vehicle_pct"] for k, v in res[tag].items() if not k.startswith("_")])), 3)
    (a.out / "loopcheck.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    p, kb = save_small_png(np.concatenate(rows, 0), a.report / "macgen2-loop-probes.png", max_kb=390)
    print("sheet", p, round(kb), "kB")


if __name__ == "__main__":
    main()
