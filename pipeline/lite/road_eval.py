"""Road compositing eval for the viewer's Live mode (V5): per-region PSNR and paint sharpness of *viewer renders*.

    road_eval.py views --root $RS --out views.json                  # held-out views (splat_eval's: k % 8 == 4 per lens)
    bun viewer/tools/roadeval.ts ...                                 # renders <dir>/<cam>_<n>.png (+ .json with the fov)
    road_eval.py score --root $RS --renders <dir> [--out scores.json] [--sheet <dir>]

The viewer is drawn from the camera's own pose (the viewer's "cams" mode) at 724x469; the render is resampled to
splat_eval's virtual pinhole (front f = 915) and compared with the same target and valid mask as splat_eval
(no sky, no movers). Scores per view, averaged:
  psnr_road / psnr_all      render vs photo, raw, and after a per-image affine colour fit (_fit)
  psnr_paint                the same on Vistas paint pixels (masks/paint) inside the road
  grad_ratio                gradient energy (mean |Sobel|^2 of luminance) of the render over the photo's on paint
                            pixels dilated by 3 px: 1 = as sharp as the photograph, < 1 blurred
  lap_ratio                 the same with the Laplacian variance over all road pixels (texture)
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

CAMS = ["front", "left_pillar", "right_pillar", "left_repeater", "right_repeater", "back"]   # V9: every lens (V5: front + repeaters)


def lum(x):
    return (x @ np.array([0.299, 0.587, 0.114], np.float32)).astype(np.float32)


def grad_e(x):
    g = lum(x)
    return cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) ** 2


def lap(x):
    return cv2.Laplacian(lum(x), cv2.CV_32F, ksize=3)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["views", "score"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--renders", type=Path)
    ap.add_argument("--sheet", type=Path)
    ap.add_argument("--t0", type=float, default=20.0)
    ap.add_argument("--t1", type=float, default=30.0)
    ap.add_argument("--cams", default=",".join(CAMS))
    a = ap.parse_args(argv)
    root = a.root
    cams = a.cams.split(",")
    held = [v for v in held_views(root, a.t0, a.t1, 8) if v["cam"] in cams]
    if a.cmd == "views":
        out = [dict(cam=v["cam"], n=v["n"], t=v["t"]) for v in held]
        (a.out or Path("views.json")).write_text(json.dumps(out, indent=1))
        print(len(out), "views")
        return
    rig = load_rig(root / "calib/rig.json")
    rows = []
    W, H = GRID
    for v in held:
        key = f"{v['cam']}_{v['n']}"
        rp = a.renders / f"{key}.png"
        if not rp.exists():
            continue
        meta = json.loads((a.renders / f"{key}.json").read_text())
        cam = rig[v["cam"]]
        K, tgt, sem, valid = load_target(root, rig, v)
        gx, gy, _ = grid_maps(cam, K)
        paint = cv2.remap(cv2.imread(str(root / f"masks/paint/{v['cam']}/{v['n']:06d}.png"), cv2.IMREAD_UNCHANGED), gx, gy, cv2.INTER_NEAREST) > 0
        im = cv2.imread(str(rp))[..., ::-1].astype(np.float32) / 255
        if im.shape[:2] != (H, W):
            im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
        s = K[0, 0] / ((H / 2) / np.tan(np.radians(meta["fov"]) / 2))
        M = np.array([[s, 0, W / 2 - s * W / 2], [0, s, H / 2 - s * H / 2]], np.float32)
        pred = cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        road = valid & (sem == 0)
        pd = (cv2.dilate((road & paint).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & road
        pf = affine_fit(pred, tgt, valid)
        rf = affine_fit(pred, tgt, road)
        ok_p, ok_r = pd.sum() > 50, road.sum() > 200
        rows.append(dict(cam=v["cam"], n=v["n"], road_px=int(road.sum()), paint_px=int(pd.sum()),
                         psnr_all=psnr(pred, tgt, valid), psnr_all_fit=psnr(pf, tgt, valid),
                         psnr_road=psnr(pred, tgt, road), psnr_road_fit=psnr(rf, tgt, road),
                         psnr_paint=psnr(pred, tgt, pd), psnr_paint_fit=psnr(rf, tgt, pd),
                         psnr_struct_fit=psnr(pf, tgt, valid & np.isin(sem, [2, 3, 4, 5, 6, 7])),
                         grad_ratio=float(grad_e(pred)[pd].mean() / grad_e(tgt)[pd].mean()) if ok_p else None,
                         lap_ratio=float(lap(pred)[road].var() / lap(tgt)[road].var()) if ok_r else None))
        if a.sheet:
            a.sheet.mkdir(parents=True, exist_ok=True)
            u8 = lambda x: (np.clip(x, 0, 1) * 255).astype(np.uint8)[..., ::-1]  # noqa: E731
            err = np.abs(rf - tgt).mean(-1)
            heat = cv2.applyColorMap((np.clip(err / 0.25, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            heat[~road] //= 4
            cv2.imwrite(str(a.sheet / f"{key}.png"), np.concatenate([u8(tgt), u8(pred), heat], 1))
    keys = [k for k in rows[0] if k not in ("cam", "n", "road_px", "paint_px")]
    mean = lambda rs, k: round(float(np.nanmean([r[k] if r[k] is not None else np.nan for r in rs])), 3)  # noqa: E731
    out = dict(views=len(rows), all={k: mean(rows, k) for k in keys},
               per_lens={c: {k: mean([r for r in rows if r["cam"] == c], k) for k in keys} for c in dict.fromkeys(r["cam"] for r in rows)}, rows=rows)
    if a.out:
        a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
