"""Difix training pairs from lite-recipe fits (job difix_pairs): (render, photo, reference photo) per view.

    python -m pipeline.cuda.session.pod.pairs --root <build root> --fits <dir with fit-<t0>/splats.npz> --out <dir>

Views are splat_eval's: held-out ones (k % 8 == 4, never trained on: the realistic degradation) and every 8th
training view (k % 8 == 0, milder). The reference is the photo of the neighbouring view of the same lens (a real
frame, as Difix-ref is used on the Mac). Where the photo shows something the splats cannot have (movers, sky), the
target pixel is replaced by the render, so Difix learns to repair geometry and texture, not to paint cars or sky.
Crops are 704x448 (multiples of 64, Difix's constraint), centred on the 724x469 grid. The last fit window is the
test split. Renders go through gsplat on CUDA (SplatScene picks it there).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from pipeline.common.rig import load_rig  # noqa: E402
from pipeline.lite.splat_depth import SplatScene  # noqa: E402
from pipeline.lite.splat_eval import held_views, load_target, psnr  # noqa: E402

CROP = (704, 448)


def crop(a, size=CROP):
    h, w = a.shape[:2]
    y, x = (h - size[1]) // 2, (w - size[0]) // 2
    return a[y:y + size[1], x:x + size[0]]


def to8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def build(root, fits, out, device="cuda"):
    root, out = Path(root), Path(out)
    rig = load_rig(root / "calib/rig.json")
    fit_dirs = sorted(Path(fits).glob("fit-*"), key=lambda p: float(p.name.split("-")[1]))
    data = {"train": {}, "test": {}}
    stats = dict(windows=[], device=device)
    for wi, fd in enumerate(fit_dirs):
        npz = fd / "splats.npz"
        if not npz.exists():
            continue
        t0 = float(fd.name.split("-")[1])
        split = "test" if wi == len(fit_dirs) - 1 else "train"
        S = SplatScene(npz, device=device)
        ps = []
        for kind in ("held", "train"):
            views = held_views(root, t0, t0 + 10, 8, split=kind)
            per = {}
            for v in views:
                per.setdefault(v["cam"], []).append(v)
            allv = held_views(root, t0, t0 + 10, 1, split="train")  # every view, for the neighbour reference
            for v in views:
                same = [q for q in allv if q["cam"] == v["cam"]]
                j = next((k for k, q in enumerate(same) if q["n"] == v["n"]), None)
                if j is None:
                    continue
                nb = same[j + 1] if j + 1 < len(same) else same[j - 1] if j > 0 else None
                if nb is None:
                    continue
                K, tgt, sem, valid = load_target(root, rig, v)
                _, ref, _, _ = load_target(root, rig, nb)
                pred, _, _ = S.render(v["T"], K)
                tgt_fixed = np.where(valid[..., None], tgt, pred)
                key = f"{fd.name}_{kind}_{v['cam']}_{v['n']:06d}"
                d = out / split
                d.mkdir(parents=True, exist_ok=True)
                paths = {}
                for name, img in (("image", pred), ("target_image", tgt_fixed), ("ref_image", ref)):
                    p = d / f"{key}_{name}.png"
                    cv2.imwrite(str(p), to8(crop(img))[..., ::-1])
                    paths[name] = str(p)
                data[split][key] = dict(**paths, prompt="remove degradation")
                ps.append(psnr(pred, tgt, valid))
        stats["windows"].append(dict(fit=fd.name, split=split, pairs=len(ps),
                                     render_psnr=round(float(np.mean(ps)), 3) if ps else None))
    (out / "pairs.json").write_text(json.dumps(data, indent=1))
    stats.update(train=len(data["train"]), test=len(data["test"]), crop=list(CROP))
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--fits", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stats", type=Path)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    st = build(a.root, a.fits, a.out, a.device)
    if a.stats:
        a.stats.parent.mkdir(parents=True, exist_ok=True)
        a.stats.write_text(json.dumps(st, indent=1))
        prev = a.stats.parent / "previews"
        prev.mkdir(exist_ok=True)
        for split in ("train", "test"):  # one small sheet per split
            ims = sorted((a.out / split).glob("*_image.png"))[:1]
            for p in ims:
                row = [cv2.resize(cv2.imread(str(p).replace("_image", n)), (352, 224))
                       for n in ("_image", "_target_image", "_ref_image")]
                cv2.imwrite(str(prev / f"pair-{split}.jpg"), np.concatenate(row, 1), [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(json.dumps(st))


if __name__ == "__main__":
    main()
