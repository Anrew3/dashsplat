#!/usr/bin/env python3
"""Before / after previews of the semantic voxel map on real (lite) data.

    python -m pipeline.lite.fuse_report --a before/voxels.npz --b after/voxels.npz --labels "before|after" \
        --window 20,-25,85,40 --out-prefix pipeline/lite/report/fuse-real [--static-a s.json --static-b s.json]

Writes <prefix>-topdown.png (whole map, ground grey, everything else by class, objects as markers),
<prefix>-zoom.png (the same for the window) and
<prefix>-oblique.png (3D view of the window xmin,ymin,xmax,ymax), each with the two maps side by side and
per-class voxel counts in the titles. PNGs are palette-quantised to stay under 400 kB.
"""
import argparse, io, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.semantics.common import CLASSES, class_rgb, load_voxels, voxel_centres  # noqa: E402
from pipeline.lite.common import save_small_png  # noqa: E402

GROUND = (0, 1, 9)
SHOW = {2: "building", 4: "fence", 5: "pole", 6: "light", 7: "sign", 8: "veg"}
KIND_MARK = {"pole": ("^", "k"), "traffic_light": ("o", "orange"), "sign": ("s", "yellow"),
             "street_light": ("v", "c")}


def counts(v):
    lab = v["label"]
    return {n: int((lab == c).sum()) for c, n in SHOW.items()}


def _fig_to_png(fig, out):
    import cv2
    b = io.BytesIO()
    fig.savefig(b, format="png")
    img = cv2.imdecode(np.frombuffer(b.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    path, kb = save_small_png(img, out)
    print(f"{path} {kb:.0f} kB")


def topdown(sets, out, window=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lut = class_rgb() / 255.0
    P0 = voxel_centres(sets[0][1])
    ext = np.ptp(P0[:, :2], 0) if window is None else np.array([window[2] - window[0], window[3] - window[1]])
    h = float(np.clip(7 * ext[1] / ext[0] * (0.55 if window is None else 1.0), 3, 14)) + 1
    fig, axes = plt.subplots(1, len(sets), figsize=(7 * len(sets), h), dpi=80, squeeze=False)
    for ax, (name, v, objs) in zip(axes[0], sets):
        P, lab = voxel_centres(v), v["label"]
        g = np.isin(lab, GROUND)
        ax.scatter(P[g, 0], P[g, 1], c="0.72", s=0.3 if window is None else 2.5, marker="s", linewidths=0)
        o = np.nonzero(~g)[0]
        o = o[np.argsort(P[o, 2], kind="stable")]
        ax.scatter(P[o, 0], P[o, 1], c=lut[lab[o]], s=0.8 if window is None else 3.0, marker="s", linewidths=0)
        kinds = {}
        for ob in objs or []:
            m, col = KIND_MARK.get(ob["kind"], ("x", "r"))
            ax.scatter([ob["x"]], [ob["y"]], marker=m, s=22 if window is None else 60, facecolors="none", edgecolors=col, linewidths=0.9)
            kinds[ob["kind"]] = kinds.get(ob["kind"], 0) + 1
        c = counts(v)
        ax.set_title(f"{name}: " + ", ".join(f"{k} {n}" for k, n in c.items()) +
                     ("\nobjects " + ", ".join(f"{k} {n}" for k, n in sorted(kinds.items())) if objs else ""),
                     fontsize=8)
        ax.set_aspect("equal")
        if window is not None:
            ax.set_xlim(window[0], window[2])
            ax.set_ylim(window[1], window[3])
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    _fig_to_png(fig, out)
    plt.close(fig)


def oblique(sets, window, out, max_pts=60000):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lut = class_rgb() / 255.0
    x0, y0, x1, y1 = window
    fig = plt.figure(figsize=(7.5 * len(sets), 6.5), dpi=80)
    for k, (name, v, objs) in enumerate(sets):
        P, lab = voxel_centres(v), v["label"]
        w = (P[:, 0] >= x0) & (P[:, 0] < x1) & (P[:, 1] >= y0) & (P[:, 1] < y1) & (P[:, 2] < 15)
        idx = np.nonzero(w)[0]
        g = np.isin(lab[idx], GROUND)
        rng = np.random.default_rng(0)
        gi = idx[g]
        if len(gi) > max_pts // 2:
            gi = rng.choice(gi, max_pts // 2, replace=False)
        ni = idx[~g]
        if len(ni) > max_pts:
            ni = rng.choice(ni, max_pts, replace=False)
        ax = fig.add_subplot(1, len(sets), k + 1, projection="3d")
        ax.scatter(P[gi, 0], P[gi, 1], P[gi, 2], c=lut[lab[gi]] * 0.5 + 0.45, s=0.4, marker="s", linewidths=0)
        ax.scatter(P[ni, 0], P[ni, 1], P[ni, 2], c=lut[lab[ni]], s=1.6, marker="s", linewidths=0, depthshade=False)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_zlim(-1, 14)
        ax.set_box_aspect((x1 - x0, y1 - y0, 15))
        ax.view_init(elev=28, azim=-115)
        ax.set_title(f"{name}: window x {x0:g}..{x1:g}, y {y0:g}..{y1:g} ({len(idx)} voxels)", fontsize=9)
        ax.tick_params(labelsize=6)
    fig.tight_layout()
    _fig_to_png(fig, out)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--a", required=True, type=Path)
    ap.add_argument("--b", required=True, type=Path)
    ap.add_argument("--static-a", type=Path)
    ap.add_argument("--static-b", type=Path)
    ap.add_argument("--labels", default="before|after")
    ap.add_argument("--window", default="20,-25,85,40")
    ap.add_argument("--out-prefix", required=True)
    a = ap.parse_args(argv)
    la, lb = a.labels.split("|")
    st = lambda p: json.loads(p.read_text())["objects"] if p else None  # noqa: E731
    sets = [(la, load_voxels(a.a), st(a.static_a)), (lb, load_voxels(a.b), st(a.static_b))]
    for name, v, _ in sets:
        print(name, counts(v))
    win = [float(x) for x in a.window.split(",")]
    topdown(sets, f"{a.out_prefix}-topdown.png")
    topdown(sets, f"{a.out_prefix}-zoom.png", win)
    oblique(sets, win, f"{a.out_prefix}-oblique.png")


if __name__ == "__main__":
    main()
