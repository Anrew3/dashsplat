"""Before / after sheets for two splat fits of the same window (pipeline/lite/SPLAT.md, "Quality pass").

    PYTHONPATH=$THIRD/metalsplat-84e8c3a/src OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pipeline.lite.splat_compare \
        --root $RS --before A/splats.npz --after B/splats.npz --out pipeline/lite/report/v1

Writes <out>-heldout.png (held-out photo | before | after, same pinhole and raw pose as splat_eval, renders as
exported, no colour fit) and <out>-chase.png (novel views 8 m behind / 3.5 m above the car at a few times, and a
45 deg side orbit: before | after). Each PNG < 400 KB.
"""
import argparse, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common.rig import Trajectory, load_rig  # noqa: E402
from pipeline.lite.common import GRID, save_small_png  # noqa: E402
from pipeline.lite.splat_depth import SplatScene  # noqa: E402
from pipeline.lite.splat_eval import held_views, load_target  # noqa: E402


def label(img, text):
    im = (np.clip(img, 0, 1) * 255).astype(np.uint8)[..., ::-1].copy()
    cv2.putText(im, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
    cv2.putText(im, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 255, 80), 2)
    return im


def chase_pose(traj, t, back=8.0, up=3.5, pitch=12.0, yaw=0.0):
    """camera-to-world for a camera behind / above the ego car (cam x right, y down, z forward)."""
    E = traj.T_world_ego(t)
    cy, sy = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    fwd = np.array([cy, sy, 0.0])
    pos = -back * fwd + np.array([0, 0, up])
    p = np.radians(pitch)
    z = np.cos(p) * fwd + np.array([0, 0, -np.sin(p)])
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    C = np.eye(4)
    C[:3, :3] = np.stack([x, y, z], 1)
    C[:3, 3] = pos
    return E @ C


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--before", type=Path, required=True)
    ap.add_argument("--after", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root-before", type=Path, help="root whose rig / poses the 'before' fit used (default --root)")
    ap.add_argument("--t0", type=float, default=20.0)
    ap.add_argument("--t1", type=float, default=30.0)
    ap.add_argument("--views", default="front:3,front:15,left_pillar:5,right_repeater:5,back:5")
    ap.add_argument("--chase-t", default="22,25,28")
    a = ap.parse_args(argv)
    rig = load_rig(a.root / "calib/rig.json")
    held = held_views(a.root, a.t0, a.t1, 8)
    held_b = held_views(a.root_before, a.t0, a.t1, 8) if a.root_before else held  # same keyframes, own poses
    A, B = SplatScene(a.before), SplatScene(a.after)
    want = a.views.split(",")
    rows = []
    for k, v in enumerate(held):
        key = f"{v['cam']}:{sum(1 for q in held[:k] if q['cam'] == v['cam'])}"
        if key not in want:
            continue
        K, tgt, sem, valid = load_target(a.root, rig, v)
        ra, rb = A.render(held_b[k]["T"], K)[0], B.render(v["T"], K)[0]
        rows.append(np.concatenate([label(tgt, f"photo {v['cam']} t={v['t']:.1f}s (held out)"),
                                    label(ra, "before"), label(rb, "after")], 1))
    p, kb = save_small_png(np.concatenate(rows, 0), a.out.with_name(a.out.name + "-heldout.png"), max_kb=390)
    print(p, kb)
    traj = Trajectory(a.root / "poses/ego.npz")
    W, H = GRID
    K = np.array([[500.0, 0, W / 2], [0, 500.0, H / 2], [0, 0, 1]])
    rows = []
    for t in [float(x) for x in a.chase_t.split(",")]:
        for yaw, tag in ((0.0, "chase"), (45.0, "orbit 45 deg")):
            T = chase_pose(traj, t, yaw=yaw)
            rows.append(np.concatenate([label(A.render(T, K)[0], f"before  {tag} t={t:.0f}s"),
                                        label(B.render(T, K)[0], f"after  {tag} t={t:.0f}s")], 1))
    p, kb = save_small_png(np.concatenate(rows, 0), a.out.with_name(a.out.name + "-chase.png"), max_kb=390)
    print(p, kb)


if __name__ == "__main__":
    main()
