"""Cross-frame consistency of per-keyframe depth: do static points keep their depth from frame to frame?

For reference keyframes of one lens, every static off-ground pixel (Cityscapes building, wall, fence, pole, light, sign, vegetation; not a dyn
mask; z < 40 m) is lifted with the
reference frame's depth, moved to the world with the trajectory, projected into the frames taken 2, 4, 6 and 8 m
of travel later (5 frames in all) and its implied z compared with that frame's own predicted z
(pipeline/depth/crosscam.py warp_pair). Reported per depth source and per offset: median AbsRel, share within
5 %, median ratio. Pose error enters both sources equally, so the comparison between sources is fair even where
the dead-reckoned poses are only approximate.

  .venv/bin/python -m pipeline.lite.depth_consistency --root $RS --cam front --t0 21 --t1 29 \
      --source lite=$RS/depth --source da3=$RS/work-splat/da3-rs/depth --out $RS/work-splat/depth-consistency.json
"""
import argparse, json, os, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--cam", default="front")
    ap.add_argument("--t0", type=float, default=21)
    ap.add_argument("--t1", type=float, default=29)
    ap.add_argument("--every", type=float, default=1.0)
    ap.add_argument("--offsets", default="2,4,6,8")
    ap.add_argument("--source", action="append", required=True, help="name=depth dir")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--structures", type=int, default=1, help="1: buildings, fences, poles, signs, vegetation only")
    a = ap.parse_args(argv)
    os.environ["RS"] = str(a.root)
    sys.path.insert(0, str(HERE.parents[1] / "depth"))
    import cv2
    from crosscam import Grid, warp_pair  # noqa: E402
    from pipeline.common.rig import Trajectory, load_rig

    rig = load_rig(a.root / "calib/rig.json")
    traj = Trajectory(a.root / "poses/ego.npz")
    cam = rig[a.cam]
    g = Grid(cam, (724, 469))
    kf = json.loads((a.root / "depth/keyframes.json").read_text())["frames"][a.cam]
    tl = np.load(a.root / "data/drive/timeline.npz")
    odo = np.concatenate([[0], np.cumsum(np.hypot(np.diff(tl["x"]), np.diff(tl["y"])))])
    offs = [float(x) for x in a.offsets.split(",")]

    def bad_of(n):
        bad = np.zeros((469, 724), bool)
        dp = a.root / f"masks/dyn/{a.cam}/{n:06d}.png"
        if dp.exists():
            bad |= cv2.dilate((cv2.imread(str(dp), cv2.IMREAD_UNCHANGED) > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        sp = a.root / f"masks/sky/{a.cam}/{n:06d}.png"
        if sp.exists():
            bad |= cv2.imread(str(sp), cv2.IMREAD_UNCHANGED) > 0
        if a.structures:
            # only built structures and vegetation: road / sidewalk / terrain depth is tied to the flat-ground fit
            # in the lite depth, so it would look consistent by construction
            sem = cv2.imread(str(a.root / f"masks/semantic/{a.cam}/{n:06d}.png"), cv2.IMREAD_UNCHANGED)
            bad |= ~np.isin(sem, [2, 3, 4, 5, 6, 7, 8])
        return bad

    res = {}
    for spec in a.source:
        name, d = spec.split("=", 1)
        d = Path(d)
        have = [f for f in kf if (d / a.cam / f"{f['n']:06d}.npy").exists()]
        ts = np.array([f["t"] for f in have])
        rows = {o: [] for o in offs}
        for t in np.arange(a.t0, a.t1, a.every):
            fa = have[int(np.argmin(np.abs(ts - t)))]
            if abs(fa["t"] - t) > 0.3:
                continue
            za = np.load(d / a.cam / f"{fa['n']:06d}.npy").astype(np.float32)
            ba = bad_of(fa["n"])
            for o in offs:
                tb = float(np.interp(np.interp(fa["t"], tl["t"], odo) + o, odo, tl["t"]))
                fb = have[int(np.argmin(np.abs(ts - tb)))]
                if abs(fb["t"] - tb) > 0.1 or fb["n"] == fa["n"]:
                    continue
                zb = np.load(d / a.cam / f"{fb['n']:06d}.npy").astype(np.float32)
                r = warp_pair(g, za, ba, fa["t"], g, zb, bad_of(fb["n"]), fb["t"], traj)
                if r:
                    rows[o].append(r)
        res[name] = {f"+{o:g}m": dict(pairs=len(v), absrel=round(float(np.median([r["absrel"] for r in v])), 4),
                                      within5=round(float(np.median([r["inlier5"] for r in v])), 3),
                                      ratio=round(float(np.median([r["ratio"] for r in v])), 3))
                     for o, v in rows.items() if v}
        for k, v in res[name].items():
            print(f"{name:6s} {a.cam} {k:5s} pairs {v['pairs']:3d}  AbsRel {100 * v['absrel']:.1f} %  "
                  f"within 5 % {100 * v['within5']:.0f} %  ratio {v['ratio']:.3f}", flush=True)
    if a.out:
        a.out.write_text(json.dumps(dict(cam=a.cam, window=[a.t0, a.t1], offsets_m=offs, sources=res), indent=1))


if __name__ == "__main__":
    main()
