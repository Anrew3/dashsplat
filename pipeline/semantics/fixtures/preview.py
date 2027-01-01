"""Contact sheet of a generated fixture: RGB / semantic / depth per camera plus a top-down truth map."""

import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import world as W


def _sem_rgb(sem):
    pal = np.zeros((256, 3), np.uint8)
    for i, _, c in W.CLASSES:
        pal[i] = [int(c[k:k + 2], 16) for k in (1, 3, 5)]
    return pal[sem]


def preview(root, profile, out_png, t_pick=2.5):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(root)
    kf = json.loads((root / "depth/keyframes.json").read_text())["frames"]
    cams = list(kf)
    n = min((e["n"] for e in kf[cams[0]]), key=lambda n: abs(n / 36.0 - t_pick))
    fig = plt.figure(figsize=(17, 2.05 * len(cams) + 0.4), dpi=85)
    gs = fig.add_gridspec(len(cams), 5, width_ratios=[1, 1, 1, 0.05, 2.6], wspace=0.04, hspace=0.06)
    for r, c in enumerate(cams):
        rgb = cv2.imread(str(root / f"data/drive/frames/{c}/{n:06d}.jpg"))[..., ::-1]
        sem = np.array(Image.open(root / f"masks/semantic/{c}/{n:06d}.png"))
        dep = np.load(root / f"depth/{c}/{n:06d}.npy").astype(np.float32)
        ax = fig.add_subplot(gs[r, 0]); ax.imshow(rgb); ax.set_ylabel(c, fontsize=9)
        ax = fig.add_subplot(gs[r, 1]); ax.imshow(_sem_rgb(sem), interpolation="nearest")
        ax = fig.add_subplot(gs[r, 2])
        im = ax.imshow(np.ma.masked_equal(dep, 0), cmap="turbo", vmin=0, vmax=60, interpolation="nearest")
        if r == 0:
            for k, name in enumerate(["RGB (shaded)", "semantic (N1)", "depth z, m"]):
                fig.axes[-3 + k].set_title(name, fontsize=9)
    for ax in fig.axes:
        ax.set_xticks([]); ax.set_yticks([])
    cax = fig.add_subplot(gs[:, 3]); fig.colorbar(im, cax=cax)
    # top-down truth
    d = np.load(root / "truth/voxels_truth.npz")
    vs, org, ijk, lab = float(d["voxel_size"]), d["origin"], d["ijk"], d["label"]
    top = np.full((ijk[:, 0].max() + 1, ijk[:, 1].max() + 1), 255, np.uint8)
    zk = np.full(top.shape, -1)
    o = np.argsort(ijk[:, 2], kind="stable")
    top[ijk[o, 0], ijk[o, 1]] = lab[o]
    img = _sem_rgb(top).transpose(1, 0, 2)
    img[(top == 255).T] = 255
    ax = fig.add_subplot(gs[:, 4])
    ext = [org[0], org[0] + top.shape[0] * vs, org[1], org[1] + top.shape[1] * vs]
    ax.imshow(img, origin="lower", extent=ext, interpolation="nearest")
    lanes = json.loads((root / "truth/lanes_truth.json").read_text())["lines"]
    col = {"white": "w", "yellow": "#ffd800"}
    for l in lanes:
        p = np.array(l["points"])
        ax.plot(p[:, 0], p[:, 1], color=col[l["color"]], lw=0.8, ls="--" if l["kind"] == "lane_dashed" else "-")
    for o_ in json.loads((root / "truth/static_truth.json").read_text())["objects"]:
        ax.plot(o_["x"], o_["y"], "o", ms=4, mfc={"pole": "#999", "street_light": "#fff", "traffic_light": "#f90", "sign": "#ff0"}[o_["kind"]], mec="k", mew=0.5)
    tr = np.load(root / "poses/ego.npz")["T_world_ego"]
    ax.plot(tr[:, 0, 3], tr[:, 1, 3], "r-", lw=1.2)
    k = [i for i, e in enumerate(json.loads((root / "data/drive/cams/front.json").read_text())) if e["n"] == n][0]
    ax.plot(tr[k, 0, 3], tr[k, 1, 3], "r*", ms=11)
    ax.set_aspect("equal"); ax.set_title(f"{profile}: top-down truth voxels (class colours), lanes, objects, ego path (frame {n}, star)", fontsize=9)
    ax.set_xlim(org[0] + 5, org[0] + top.shape[0] * vs - 5)
    bio = io.BytesIO()
    fig.savefig(bio, format="png", bbox_inches="tight")
    plt.close(fig)
    im = Image.open(io.BytesIO(bio.getvalue())).convert("RGB").quantize(160, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    im.save(out_png, optimize=True)
    return out_png
