"""Far-field eval of viewer renders (V8 backdrop): per-range PSNR on splat_eval's held-out views.

    backdrop_eval.py views --root $RS --out views.json          # held-out views (k % 8 == 4 per lens), 5 lenses
    bun viewer/tools/demo.ts <scene> --scenes <dir> --rs $RS --roadeval views.json \
        --variants "off:photo=off;bd:" --out <renders>          # <renders>/<variant>/<cam>_<n>.png + .json (fov)
    backdrop_eval.py score --root $RS --renders <renders>/<variant> [--out scores.json] [--sheet <dir>]

Protocol as pipeline/lite/road_eval.py (the viewer drawn from the camera's own pose at 724x469, resampled to
splat_eval's virtual pinhole, same target and valid mask: no sky, no movers). Regions by the keyframe's DA-V2 depth
(perceive, metric z-depth; 0 = beyond 150 m or invalid, counted as far when no depth is around it):
  far   depth > 80 m (the haze zone of a lite render)          mid   35-80 m          near  < 35 m
  sky   the sky pixels (sem 10) inside the lens: the backdrop's skyline must not paint over sky
Scores: psnr_<region> raw, and _fit after a per-image affine colour fit over all valid pixels (one fit per view,
so a colour cast counts against neither variant). The backdrop for this eval must be built with --exclude-held 8.
"""
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common.rig import load_rig  # noqa: E402
from pipeline.lite.common import GRID  # noqa: E402
from pipeline.lite.splat_eval import affine_fit, held_views, load_target, psnr  # noqa: E402
from pipeline.lite.splat_fit import grid_maps  # noqa: E402

CAMS = ["front", "left_pillar", "right_pillar", "left_repeater", "right_repeater"]


def regions(root, v, gx, gy, okl):
    z = np.load(root / f"depth/{v['cam']}/{v['n']:06d}.npy").astype(np.float32)
    zf = np.where(z > 0, z, cv2.dilate(z, np.ones((9, 9), np.uint8)))
    zf = np.where(zf > 0, zf, 1e3)
    zr = cv2.remap(zf, gx, gy, cv2.INTER_NEAREST)
    sem = cv2.remap(cv2.imread(str(root / f"masks/semantic/{v['cam']}/{v['n']:06d}.png"), cv2.IMREAD_UNCHANGED),
                    gx, gy, cv2.INTER_NEAREST)
    return zr, okl & (sem == 10)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["views", "score"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--renders", type=Path)
    ap.add_argument("--sheet", type=Path)
    ap.add_argument("--t0", type=float, default=20.0)
    ap.add_argument("--t1", type=float, default=30.0)
    a = ap.parse_args(argv)
    root = a.root
    held = [v for v in held_views(root, a.t0, a.t1, 8) if v["cam"] in CAMS]
    if a.cmd == "views":
        out = [dict(cam=v["cam"], n=v["n"], t=v["t"]) for v in held]
        (a.out or Path("views.json")).write_text(json.dumps(out, indent=1))
        print(len(out), "views")
        return
    rig = load_rig(root / "calib/rig.json")
    W, H = GRID
    rows = []
    for v in held:
        key = f"{v['cam']}_{v['n']}"
        rp = a.renders / f"{key}.png"
        if not rp.exists():
            continue
        meta = json.loads((a.renders / f"{key}.json").read_text())
        cam = rig[v["cam"]]
        K, tgt, sem, valid = load_target(root, rig, v)
        gx, gy, okl = grid_maps(cam, K)
        zr, sky = regions(root, v, gx, gy, okl)
        im = cv2.imread(str(rp))[..., ::-1].astype(np.float32) / 255
        if im.shape[:2] != (H, W):
            im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
        s = K[0, 0] / ((H / 2) / np.tan(np.radians(meta["fov"]) / 2))
        M = np.array([[s, 0, W / 2 - s * W / 2], [0, s, H / 2 - s * H / 2]], np.float32)
        pred = cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        pf = affine_fit(pred, tgt, valid)
        reg = dict(far=valid & (zr > 80), mid=valid & (zr > 35) & (zr <= 80), near=valid & (zr <= 35), all=valid)
        r = dict(cam=v["cam"], n=v["n"], far_px=int(reg["far"].sum()))
        for k, m in reg.items():
            r[f"psnr_{k}"] = psnr(pred, tgt, m)
            r[f"psnr_{k}_fit"] = psnr(pf, tgt, m)
        # the sky must stay sky: compare against the photograph raw (no fit: the fit is over non-sky pixels)
        r["psnr_sky"] = psnr(pred, cv2.remap(cv2.resize(cv2.imread(str(root / f"data/drive/frames/{v['cam']}/{v['n']:06d}.jpg")), GRID, interpolation=cv2.INTER_AREA), gx, gy, cv2.INTER_LINEAR)[..., ::-1].astype(np.float32) / 255, sky)
        rows.append(r)
        if a.sheet:
            a.sheet.mkdir(parents=True, exist_ok=True)
            u8 = lambda x: (np.clip(x, 0, 1) * 255).astype(np.uint8)[..., ::-1]  # noqa: E731
            tint = u8(tgt).copy()
            tint[reg["far"]] = (tint[reg["far"]] * 0.5 + np.array([0, 0, 255]) * 0.5).astype(np.uint8)
            cv2.imwrite(str(a.sheet / f"{key}.jpg"), np.concatenate([u8(tgt), u8(pred), tint], 1))
    keys = [k for k in rows[0] if k.startswith("psnr")]

    def mean(rs, k):
        x = [r[k] for r in rs if r[k] is not None]
        return round(float(np.mean(x)), 3) if x else None
    out = dict(views=len(rows), views_with_far=sum(r["far_px"] > 50 for r in rows), all={k: mean(rows, k) for k in keys},
               per_lens={c: {k: mean([r for r in rows if r["cam"] == c], k) for k in keys}
                         for c in dict.fromkeys(r["cam"] for r in rows)}, rows=rows)
    if a.out:
        a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "per_lens")}, indent=1))


if __name__ == "__main__":
    main()
