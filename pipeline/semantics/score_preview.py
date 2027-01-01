"""Top-down truth vs result picture for a fixture run.

    python -m pipeline.semantics.score_preview --root <fixture> --out report/score-hw3.png [--title hw3]

Top: truth voxels (highest voxel per column, class colours), truth lanes, truth objects. Bottom: the same for
<root>/maps/semantics. Objects are drawn as rings (truth: black, found: red) with the matched ones connected.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.semantics.common import CLASSES, compare_objects, load_voxels, voxel_centres  # noqa: E402

LANE_COLOR = {"lane_solid": "#ffffff", "lane_dashed": "#ffe14d", "stop_line": "#ff3b30", "crosswalk": "#ff9500",
              "road_edge": "#34c759"}


def column_map(v, res, lo, shape):
    c = voxel_centres(v)
    img = np.full(shape + (3,), 24, np.uint8)
    top = np.full(shape, -1e9)
    ix = np.floor((c[:, 0] - lo[0]) / res).astype(int)
    iy = np.floor((c[:, 1] - lo[1]) / res).astype(int)
    ok = (ix >= 0) & (ix < shape[1]) & (iy >= 0) & (iy < shape[0])
    order = np.argsort(c[ok, 2])  # painter: highest last
    ix, iy, z, lab = ix[ok][order], iy[ok][order], c[ok, 2][order], v["label"][ok][order]
    pal = np.zeros((256, 3), np.uint8)
    for i, _, col in CLASSES:
        pal[i] = [int(col[k:k + 2], 16) for k in (1, 3, 5)]
    img[iy, ix] = pal[lab]
    top[iy, ix] = z
    return img


def draw(ax, v, lanes, objs, lo, hi, res, title, other=None):
    shape = (int(np.ceil((hi[1] - lo[1]) / res)), int(np.ceil((hi[0] - lo[0]) / res)))
    ax.imshow(column_map(v, res, lo, shape), origin="lower", extent=[lo[0], lo[0] + shape[1] * res, lo[1], lo[1] + shape[0] * res],
              interpolation="nearest")
    for ln in lanes["lines"]:
        p = np.asarray(ln["points"])
        ax.plot(p[:, 0], p[:, 1], color=LANE_COLOR.get(ln["kind"], "#fff"), lw=0.9, alpha=0.95)
    for o in objs:
        ax.plot(o["x"], o["y"], "o", mfc="none", mec="#ff2d55" if other is not None else "k", ms=7, mew=1.2)
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal")
    ax.tick_params(labelsize=7)


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--title", default="")
    ap.add_argument("--res", type=float, default=0.5)
    a = ap.parse_args(argv)
    r = a.root
    tv, fv = load_voxels(r / "truth/voxels_truth.npz"), load_voxels(r / "maps/semantics/voxels.npz")
    tl, fl = (json.loads((r / x).read_text()) for x in ("truth/lanes_truth.json", "maps/semantics/lanes.json"))
    to, fo = (json.loads((r / x).read_text())["objects"] for x in ("truth/static_truth.json", "maps/semantics/static.json"))
    allc = voxel_centres(tv)  # frame on the truth: the result also has stray far voxels outside it
    lo, hi = allc[:, :2].min(0) - 3, allc[:, :2].max(0) + 3
    cmp = compare_objects(fo, to)
    fig, axs = plt.subplots(2, 1, figsize=(14, 2 * (hi[1] - lo[1]) / (hi[0] - lo[0]) * 12.5 + 0.9), dpi=80)
    draw(axs[0], tv, tl, to, lo, hi, a.res, f"{a.title}: truth ({len(tv['ijk'])} voxels, {len(to)} objects)")
    draw(axs[1], fv, fl, fo, lo, hi, a.res,
         f"{a.title}: result ({len(fv['ijk'])} voxels, {len(fo)} objects, {cmp['matched']} matched, "
         f"median xy error {cmp['xy_err_median']} m)", other=True)
    fobj = {o["id"]: o for o in fo}
    tobj = {o["id"]: o for o in to}
    for m in cmp["matches"]:
        f, t = fobj[m["found"]], tobj[m["truth"]]
        axs[1].plot([t["x"], f["x"]], [t["y"], f["y"]], "-", color="#ff2d55", lw=0.8)
        axs[1].plot(t["x"], t["y"], "o", mfc="none", mec="k", ms=7, mew=0.8)
    handles = [plt.Line2D([], [], color=c, lw=2, label=k) for k, c in LANE_COLOR.items()]
    handles += [plt.Line2D([], [], marker="o", mfc="none", mec="k", ls="", label="truth object"),
                plt.Line2D([], [], marker="o", mfc="none", mec="#ff2d55", ls="", label="found object")]
    axs[0].legend(handles=handles, fontsize=6, loc="upper left", ncol=4, framealpha=0.8)
    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=80)
    print(a.out, a.out.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
