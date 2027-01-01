"""Fixed held-out protocol for lite splat fits (pipeline/lite/SPLAT.md, "Quality pass"): one number set for A/B.

    PYTHONPATH=$THIRD/metalsplat-84e8c3a/src OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pipeline.lite.splat_eval \
        --root $RS --npz $RS/work-splat/splats.npz --out eval.json [--diag <dir>] [--sheet-views front:3,left_pillar:5]

Views: splat_fit's held-out keyframes (every 8th per lens, k % 8 == 4; 77 on hf5min 20-30 s), never trained on,
rendered from the *exported* gaussians (splats.npz, what the viewer streams) with the raw dead-reckoned pose (the
viewer has no per-view pose corrections) on the 724x469 virtual pinholes of splat_fit (front f=915, sides f/2,
rear 300), black background. Target: the keyframe JPEG reduced to the 724x469 grid (INTER_AREA) and resampled to
the pinhole, exactly as splat_fit and texeval do. Valid pixels: inside the lens, not sky, not movers (dyn tracks or
classes 11-18, dilated 7 px).
Scores, averaged over views:
  psnr_raw   render vs photo as is (splat colours live in the front lens's space: side lenses pay their exposure)
  psnr_fit   after a per-image affine colour fit (gain + bias per channel; texeval's "fit", Task T's 22.67 dB)
  ssim_fit   SSIM (7x7 gaussian window, skimage) of the colour-fitted render, mean over valid pixels (eroded 3 px)
  per lens and per class group (road, side = sidewalk / terrain, struct = building..sign, veg = vegetation).
LPIPS is not reported: no LPIPS weights are available offline on this machine.

Protocol v2 (V7, --sky <scene>/sky.json from pipeline/lite/sky.py over the same window): v1 scores mixed tree / sky
pixels at the sky boundary against a render on black, so a correct half-transparent leaf edge counts as an error.
v2 adds two score sets next to v1 ("all" stays v1 so history is comparable):
  all_v2     the render composited over the measured sky (sky.png sampled along each pixel's world ray) before the
             colour fit; same valid pixels as v1
  all_band   black background as v1, but a 4 px band next to the sky mask is excluded from the valid pixels
V13 adds (with --sky): sky / per_lens_sky (sky-mask pixels >= 2 deg above the horizon: mean splat opacity, share of
pixels with opacity > 0.2, PSNR of the v2 composite there), and always road_colour / veg_colour (mean photo vs raw
render per lens). --wide F renders pinholes F x wider (focal / F; 2 = about the lens's whole field, as the
viewer's cams mode shows it; diagnostics, splat_fit trains on 1).
"""
import argparse, json, sys, time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common.rig import load_rig  # noqa: E402
from pipeline.lite.common import GRID, lens_artefacts, save_small_png  # noqa: E402
from pipeline.lite.splat_depth import SplatScene, view_list  # noqa: E402
from pipeline.lite.splat_fit import MOVERS, SKY, grid_maps, pinhole, ray_elevation, row_fraction, rs_means  # noqa: E402

GROUPS = {"road": [0], "side": [1, 9], "struct": [2, 3, 4, 5, 6, 7], "veg": [8]}


def psnr(a, b, m):
    if m.sum() < 50:
        return None
    return float(-10 * np.log10(max(((a[m] - b[m]) ** 2).mean(), 1e-10)))


def affine_fit(pred, tgt, m):
    out = pred.copy()
    if m.sum() < 50:
        return out
    for c in range(3):
        A = np.stack([pred[m][:, c], np.ones(m.sum())], 1)
        g, b = np.linalg.lstsq(A, tgt[m][:, c], rcond=None)[0]
        out[..., c] = pred[..., c] * g + b
    return np.clip(out, 0, 1)


def masked_ssim(a, b, m):
    from skimage.metrics import structural_similarity
    _, S = structural_similarity(a, b, channel_axis=2, data_range=1.0, gaussian_weights=True, sigma=1.5, full=True)
    me = cv2.erode(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    return float(S.mean(-1)[me].mean()) if me.sum() > 50 else None


class SkyMap:
    """the measured sky (pipeline/lite/sky.py): equirect sky.png, row 0 = zenith, u = 0.5 - azimuth / 2 pi"""

    def __init__(self, sky_json):
        p = Path(sky_json)
        self.img = cv2.imread(str(p.with_name(json.loads(p.read_text()).get("map", "sky.png"))))[..., ::-1].astype(np.float32) / 255

    def colour(self, K, T, size=GRID):
        W, H = size
        ys, xs = np.mgrid[:H, :W]
        d = np.stack([(xs + 0.5 - K[0, 2]) / K[0, 0], (ys + 0.5 - K[1, 2]) / K[1, 1], np.ones((H, W))], -1) @ T[:3, :3].T
        el = np.arctan2(d[..., 2], np.linalg.norm(d[..., :2], axis=-1))
        az = np.arctan2(d[..., 1], d[..., 0])
        h, w = self.img.shape[:2]
        mx = (((0.5 - az / (2 * np.pi)) % 1.0) * w - 0.5).astype(np.float32)
        my = np.clip((0.5 - el / np.pi) * h - 0.5, 0, h - 1).astype(np.float32)
        return cv2.remap(self.img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def held_views(root, t0, t1, holdout, split="held", dpose=None, sync=True, held_list=None):
    """split "held": the protocol views; "train": every 8th training view (k % 8 == 0), diagnostics only.
    dpose (n_views, 6) from a splat_fit checkpoint: render with the learned pose corrections (diagnostics only)."""
    from pipeline.lite.splat_depth import corrected_pose
    per = {}
    vl = view_list(root, t0, t1, sync=sync)
    if dpose is not None:
        for v, d in zip(vl, dpose):
            v["T"] = corrected_pose(v["T"], d[:3], d[3:])
    for v in vl:
        per.setdefault(v["cam"], []).append(v)
    if held_list is not None:   # V10: an explicit {cam: [n]} list (pipeline/lite/v10_hero.py held.json)
        return [v for v in vl if v["n"] in held_list.get(v["cam"], ())]
    r = holdout // 2 if split == "held" else 0
    return [v for vl in per.values() for k, v in enumerate(vl) if k % holdout == r]


def load_target(root, rig, v, wide=1.0, lens_mask=True, return_lens=False):
    """lens_mask (V14): pixels masks/lens calls lens artefacts (raindrops, dirt, vignette edges) are not scored: the
    photo there is not the scene. return_lens: also return that mask (on the pinhole) for the artefact metrics."""
    cam = rig[v["cam"]]
    K = pinhole(cam)
    K[:2, :2] /= wide  # --wide: a wider pinhole (diagnostics: the lens's field beyond what splat_fit trains on)
    gx, gy, okl = grid_maps(cam, K)
    img = cv2.imread(str(root / f"data/drive/frames/{v['cam']}/{v['n']:06d}.jpg"))
    img = cv2.resize(img, GRID, interpolation=cv2.INTER_AREA)
    tgt = cv2.remap(img, gx, gy, cv2.INTER_LINEAR)[..., ::-1].astype(np.float32) / 255
    near = lambda q: cv2.remap(q, gx, gy, cv2.INTER_NEAREST)  # noqa: E731
    sem = near(cv2.imread(str(root / f"masks/semantic/{v['cam']}/{v['n']:06d}.png"), cv2.IMREAD_UNCHANGED))
    dp = root / f"masks/dyn/{v['cam']}/{v['n']:06d}.png"
    dyn = near(cv2.imread(str(dp), cv2.IMREAD_UNCHANGED).astype(np.float32)) > 0 if dp.exists() else sem < 0
    mover = cv2.dilate((dyn | np.isin(sem, list(MOVERS))).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    lb = lens_artefacts(root, v["cam"], v["n"])
    lens = near(lb.astype(np.uint8)) > 0 if lb is not None else np.zeros(sem.shape, bool)
    valid = okl & ~mover & (sem != SKY) & ~(lens if lens_mask else False)
    return (K, tgt, sem, valid, lens & okl) if return_lens else (K, tgt, sem, valid)


def evaluate(root, npz, t0=20.0, t1=30.0, holdout=8, diag=None, sheet_views=(), device="mps", label="", split="held",
             ckpt=None, dpose_mode="lens", sync=True, rs=None, sky=None, band=4, held_list=None, wide=1.0, lens_mask=True):
    root = Path(root)
    T0 = time.time()
    rig = load_rig(root / "calib/rig.json")
    dpose = None
    if ckpt and str(ckpt).endswith(".npy"):
        # splat_fit's dpose.npy; diagnostics: every view gets the mean correction of its lens's *training* views
        # (a per-lens rig correction, nothing learned from the held-out photos)
        dpose = np.load(ckpt).astype(np.float64)
        vl = view_list(root, t0, t1)
        cams = np.array([v["cam"] for v in vl])
        k_in_lens = np.array([sum(1 for q in vl[:j] if q["cam"] == v["cam"]) for j, v in enumerate(vl)])
        tr = k_in_lens % holdout != holdout // 2
        for c in set(cams) if dpose_mode == "lens" else ():
            dpose[cams == c] = dpose[(cams == c) & tr].mean(0)
    elif ckpt:
        from pipeline.lite.splat_depth import load_dpose
        dpose = load_dpose(ckpt, len(view_list(root, t0, t1)))
    from pipeline.lite.splat_fit import load_held_list
    held = held_views(root, t0, t1, holdout, split, dpose, sync, load_held_list(held_list))
    S = SplatScene(npz, device=device)
    rsd = json.loads(Path(rs).read_text())["rs"] if rs else None  # a fit's summary.json: learned readout / offsets
    torch = S.torch
    skymap = SkyMap(sky) if sky else None
    rows, sheet = [], []
    for k, v in enumerate(held):
        K, tgt, sem, valid, lens = load_target(root, rig, v, wide, lens_mask, return_lens=True)
        model = None
        if rsd and rsd["mode"] != "off":
            ci = rsd["cams"].index(v["cam"])
            cam_t = S.camera(v["T"], K)
            f = lambda x: torch.tensor(np.asarray(x, np.float32), device=S.dev)  # noqa: E731
            with torch.no_grad():
                means = rs_means(S.m.means, cam_t, f(row_fraction(rig[v["cam"]], K)), f(rsd["offset_resid_ms"][ci] / 1e3),
                                 f(rsd["readout_ms"][ci] / 1e3), f(v["vel"]), f(v["omg"]))
            model = SimpleNamespace(**{**vars(S.m), "means": means})
        pred, _, alpha = S.render(v["T"], K, model=model)
        pf = affine_fit(pred, tgt, valid)
        r = dict(cam=v["cam"], n=v["n"], psnr_raw=psnr(pred, tgt, valid), psnr_fit=psnr(pf, tgt, valid),
                 ssim_fit=masked_ssim(pf, tgt, valid))
        for g, ids in GROUPS.items():
            r[f"psnr_fit_{g}"] = psnr(pf, tgt, valid & np.isin(sem, ids))
        if skymap is not None:
            # v2: (a) composite over the measured sky; (b) black background, sky-boundary band excluded
            comp = np.clip(pred + (1 - alpha[..., None]) * skymap.colour(K, v["T"]), 0, 1)
            cf = affine_fit(comp, tgt, valid)
            r.update(v2_psnr_raw=psnr(comp, tgt, valid), v2_psnr_fit=psnr(cf, tgt, valid), v2_ssim_fit=masked_ssim(cf, tgt, valid))
            for g, ids in GROUPS.items():
                r[f"v2_psnr_fit_{g}"] = psnr(cf, tgt, valid & np.isin(sem, ids))
            near_sky = cv2.dilate((sem == SKY).astype(np.uint8), np.ones((2 * band + 1, 2 * band + 1), np.uint8)) > 0
            vb = valid & ~near_sky
            bf = affine_fit(pred, tgt, vb)
            r.update(band_psnr_raw=psnr(pred, tgt, vb), band_psnr_fit=psnr(bf, tgt, vb), band_ssim_fit=masked_ssim(bf, tgt, vb))
            # V13: the sky itself (v1 / v2 never score it): pixels the masks call sky with the ray 2 deg or more above
            # the horizon. sky_alpha = mean splat opacity there (0 = nothing floats in front of the sky); sky_psnr =
            # the v2 composite (same affine fit as all_v2) against the photo there: smoky streaks and soot
            okl = grid_maps(rig[v["cam"]], K)[2]
            skp = (sem == SKY) & okl & (ray_elevation(K, v["T"]) >= 2.0)
            if skp.sum() > 200:
                r.update(sky_alpha=float(alpha[skp].mean()), sky_psnr=psnr(cf, tgt, skp),
                         sky_soot=float((alpha[skp] > 0.2).mean()))
        # V14: what the render draws where the lens had an artefact: lens_alpha = mean splat opacity on artefact pixels
        # the masks call sky (a raindrop / vignette edge fitted as geometry shows as dark shards against the sky; 0 =
        # nothing there), lens_px = share of the lens's pixels flagged
        r["lens_px"] = float(lens.mean())
        ls = lens & (sem == SKY)
        if ls.sum() > 50:
            r["lens_alpha"] = float(alpha[ls].mean())
        for g, ids in (("road", [0]), ("veg", [8])):
            gm = valid & np.isin(sem, ids)
            if gm.sum() > 200:
                r[f"{g}_photo"] = tgt[gm].mean(0).round(4).tolist()
                r[f"{g}_render"] = pred[gm].mean(0).round(4).tolist()
        rows.append(r)
        key = f"{v['cam']}:{sum(1 for q in held[:k] if q['cam'] == v['cam'])}"
        if key in sheet_views:
            sheet.append((key, tgt, pred, pf, valid, r))
    out = dict(npz=str(npz), label=label, wide=wide, views=len(rows), seconds=round(time.time() - T0), protocol="splat_eval v1",
               split=split, sync=sync, rs=rsd)
    keys = ["psnr_raw", "psnr_fit", "ssim_fit"] + [f"psnr_fit_{g}" for g in GROUPS]
    mean = lambda rs, k: round(float(np.mean([r[k] for r in rs if r.get(k) is not None])), 3) if any(r.get(k) is not None for r in rs) else None  # noqa: E731
    out["all"] = {k: mean(rows, k) for k in keys}
    if skymap is not None:
        out["protocol"] = "splat_eval v2 (all = v1; all_v2 = over the measured sky; all_band = sky band excluded)"
        out["sky"] = str(sky)
        out["all_v2"] = {k: mean(rows, "v2_" + k) for k in keys}
        out["all_band"] = {k: mean(rows, "band_" + k) for k in ("psnr_raw", "psnr_fit", "ssim_fit")}
        out["sky"] = {k: mean(rows, k) for k in ("sky_alpha", "sky_soot", "sky_psnr")}
        out["per_lens_sky"] = {c: {k: mean([r for r in rows if r["cam"] == c], k) for k in ("sky_alpha", "sky_soot", "sky_psnr")}
                               for c in dict.fromkeys(r["cam"] for r in rows)}
        out["per_lens_v2"] = {c: {k: mean([r for r in rows if r["cam"] == c], "v2_" + k) for k in ("psnr_raw", "psnr_fit", "ssim_fit")}
                              for c in dict.fromkeys(r["cam"] for r in rows)}
    out["lens_mask"] = bool(lens_mask)
    out["lens"] = {k: mean(rows, k) for k in ("lens_px", "lens_alpha")}
    out["per_lens_artefacts"] = {c: {k: mean([r for r in rows if r["cam"] == c], k) for k in ("lens_px", "lens_alpha")}
                                 for c in dict.fromkeys(r["cam"] for r in rows)}
    out["per_lens"] = {c: {k: mean([r for r in rows if r["cam"] == c], k) for k in ("psnr_raw", "psnr_fit", "ssim_fit")}
                       for c in dict.fromkeys(r["cam"] for r in rows)}
    for g in ("road", "veg"):  # mean colour per lens, photo vs raw render (no colour fit): casts
        out[f"{g}_colour"] = {c: dict(photo=np.mean([r[f"{g}_photo"] for r in rows if r["cam"] == c and f"{g}_photo" in r], 0).round(3).tolist(),
                                      render=np.mean([r[f"{g}_render"] for r in rows if r["cam"] == c and f"{g}_render" in r], 0).round(3).tolist())
                              for c in out["per_lens"] if any(f"{g}_photo" in r for r in rows if r["cam"] == c)}
    out["rows"] = rows
    if diag and sheet:
        Path(diag).mkdir(parents=True, exist_ok=True)
        for key, tgt, pred, pf, valid, r in sheet:
            err = np.abs(pf - tgt).mean(-1)
            heat = cv2.applyColorMap((np.clip(err / 0.25, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            heat[~valid] //= 4
            tiles = [(np.clip(x, 0, 1) * 255).astype(np.uint8)[..., ::-1].copy() for x in (tgt, pred)] + [heat]
            for im, lab in zip(tiles, ("photo", f"render raw {r['psnr_raw']:.1f}", f"|err| fit {r['psnr_fit']:.1f} dB")):
                cv2.putText(im, f"{key} {lab}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            np.save(Path(diag) / f"{key.replace(':', '_')}.npy", np.stack([tgt, pred]).astype(np.float16))
            cv2.imwrite(str(Path(diag) / f"{key.replace(':', '_')}.png"), np.concatenate(tiles, 1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--npz", type=Path, help="default $RS/work-splat/splats.npz")
    ap.add_argument("--t0", type=float, default=20.0)
    ap.add_argument("--t1", type=float, default=30.0)
    ap.add_argument("--holdout", type=int, default=8)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--label", default="")
    ap.add_argument("--diag", type=Path)
    ap.add_argument("--split", default="held", help="held (the protocol) | train (diagnostics)")
    ap.add_argument("--ckpt", type=Path, help="diagnostics: apply a checkpoint's (or dpose.npy's) pose corrections")
    ap.add_argument("--dpose-mode", default="lens", help="dpose.npy: lens (mean of the lens's training views) | view")
    ap.add_argument("--sync", type=int, default=1, help="pose at t + the rig's clock offset (as splat_fit; 0: v0)")
    ap.add_argument("--rs", type=Path, help="diagnostics: a fit's summary.json; render with its learned rolling shutter")
    ap.add_argument("--sky", type=Path, help="protocol v2: the window's sky.json (pipeline/lite/sky.py)")
    ap.add_argument("--held-list", type=Path, help="V10: held.json {cam: [n]}: score exactly these views")
    ap.add_argument("--wide", type=float, default=1.0, help="diagnostics: focal length / this (2: about the viewer's full "
                    "lens field in cams mode; splat_fit trains on 1)")
    ap.add_argument("--lens-mask", type=int, default=1, help="1 (V14): do not score masks/lens pixels (lens artefacts)")
    ap.add_argument("--sheet-views", default="front:3,front:15,left_pillar:5,right_repeater:5,back:5")
    ap.add_argument("--device", default="auto", help="auto: cuda (gsplat, GPU tier) if available, else mps (MetalSplat)")
    a = ap.parse_args(argv)
    if a.device == "auto":
        import torch
        a.device = "cuda" if torch.cuda.is_available() else "mps"
    out = evaluate(a.root, a.npz or a.root / "work-splat/splats.npz", a.t0, a.t1, a.holdout, a.diag,
                   set(a.sheet_views.split(",")), device=a.device, label=a.label,
                   split=a.split, ckpt=a.ckpt, dpose_mode=a.dpose_mode, sync=bool(a.sync), rs=a.rs, sky=a.sky,
                   held_list=a.held_list, wide=a.wide, lens_mask=bool(a.lens_mask))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
