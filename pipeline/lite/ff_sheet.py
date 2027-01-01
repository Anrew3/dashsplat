"""Sheets for Task FF (pipeline/lite/FF.md): held-out photo | several splat npz files side by side (raw pose, as exported,
no colour fit, the same pinholes as splat_eval), and optionally a chase view row per time.

    PYTHONPATH=$THIRD/metalsplat-84e8c3a/src .venv/bin/python -m pipeline.lite.ff_sheet --root $RS --t0 20 --t1 25 \
        --npz "AnySplat as-is=a/splats.npz" "default 1k=b/splats.npz" --out pipeline/lite/report/ff-asis.png
"""
import argparse, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common.rig import Trajectory, load_rig  # noqa: E402
from pipeline.lite.common import GRID, save_small_png  # noqa: E402
from pipeline.lite.splat_compare import chase_pose, label  # noqa: E402
from pipeline.lite.splat_depth import SplatScene  # noqa: E402
from pipeline.lite.splat_eval import held_views, load_target  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--npz", nargs="+", required=True, help="label=path")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--t0", type=float, default=20.0)
    ap.add_argument("--t1", type=float, default=25.0)
    ap.add_argument("--views", default="front:3,left_pillar:2,right_repeater:2,back:3")
    ap.add_argument("--chase-t", default="", help="e.g. 22,24: add chase-view rows")
    ap.add_argument("--scale", type=float, default=0.5, help="downscale each tile")
    a = ap.parse_args(argv)
    import cv2
    rig = load_rig(a.root / "calib/rig.json")
    held = held_views(a.root, a.t0, a.t1, 8)
    scenes = [(s.split("=", 1)[0], SplatScene(Path(s.split("=", 1)[1]))) for s in a.npz]
    want = a.views.split(",")
    sm = lambda im: cv2.resize(im, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_AREA)  # noqa: E731
    rows = []
    for k, v in enumerate(held):
        key = f"{v['cam']}:{sum(1 for q in held[:k] if q['cam'] == v['cam'])}"
        if key not in want:
            continue
        K, tgt, sem, valid = load_target(a.root, rig, v)
        tiles = [label(tgt, f"photo {v['cam']} {v['t']:.1f}s")] + [label(sc.render(v["T"], K)[0], name) for name, sc in scenes]
        rows.append(np.concatenate([sm(t) for t in tiles], 1))
    if a.chase_t:
        traj = Trajectory(a.root / "poses/ego.npz")
        W, H = GRID
        Kc = np.array([[500.0, 0, W / 2], [0, 500.0, H / 2], [0, 0, 1]])
        for t in [float(x) for x in a.chase_t.split(",")]:
            T = chase_pose(traj, t)
            tiles = [np.zeros((H, W, 3), np.uint8) + 255] + [label(sc.render(T, Kc)[0], f"{name} chase {t:.0f}s") for name, sc in scenes]
            rows.append(np.concatenate([sm(t_) for t_ in tiles], 1))
    p, kb = save_small_png(np.concatenate(rows, 0), a.out, max_kb=390)
    print(p, kb)


if __name__ == "__main__":
    main()
