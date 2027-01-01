"""MACGEN quality: Difix-ref on the Mac against held-out real photographs (pipeline/lite/MACGEN.md).

  fix     run MacDifix over a set from mac_realset.py: <set>/fix-<variant>/<id>.png for variants
          near-t199 (the original genfill setting), far-t199, near-t99 (gentle). Resumable.
  score   render vs each variant vs photo on the protocol's valid pixels (not sky, not movers, inside the lens):
          PSNR (raw and after splat_eval's per-channel affine fit), SSIM (fit), LPIPS-Alex (spatial, mean over valid
          pixels); also on holes (valid pixels the splats leave transparent, alpha < 0.5). -> <set>/scores.json
  flicker a consecutive run (mac_realset.py --seq): each frame's previous frame warped onto it through the render's
          depth and both poses (occlusion-tested), mean |difference| in RGB levels over valid rendered pixels, for
          the render, each fixed variant and the photos themselves. -> <set>/flicker.json
  sheet   pipeline/lite/report/macgen-real.png: photo | render | fixed (near t199) | reference, worst/best LPIPS gain

Runs in the genfill venv: OMP_NUM_THREADS=2 nice -n 10 $W/venvs/genfill/bin/python -m pipeline.genfill.mac_eval fix $SET
"""
import argparse, json, sys, time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

VARIANTS = {"near-t199": ("near", 199), "far-t199": ("far", 199), "near-t99": ("near", 99)}
# MACGEN2: the fixer's input is the viewer's composite (photo road atlas under the non-ground splats,
# render-atlas/), the observed atlas is restored afterwards (scored as <variant>+r), references are all >= 10 m:
#   A-far        MACGEN's far reference (same lens, nearest in time)       A-farclean   ... with its movers replaced
#   A-pose       chosen by viewpoint (refclean.pose_score, axes within 45 deg)  A-poseclean  ... with its movers replaced
# S-*: the same references on MACGEN's input (splats over the sky, render/); +r restores the render's own pixels on
# the atlas-observed road (the photo-supported reconstruction keeps its paint)
VARIANTS2 = {"A-far": ("far", 199), "A-farclean": ("far-clean", 199), "A-pose": ("pose", 199), "A-poseclean": ("pose-clean", 199),
             "A-poseclean-t99": ("pose-clean", 99), "S-poseclean": ("pose-clean", 199), "S-farclean": ("far-clean", 199)}


def restore(F, R, obs):
    """mac.py's rule: the observed textured road put back exactly (a 3 px erode + 1 px feather)"""
    A = cv2.GaussianBlur(cv2.erode(obs.astype(np.float32), np.ones((3, 3), np.uint8)), (0, 0), 1.0)[..., None]
    return F + A * (R - F)


def rgb(p):
    im = cv2.imread(str(p))
    return None if im is None else np.ascontiguousarray(im[:, :, ::-1])


def gray(p):
    return cv2.imread(str(p), cv2.IMREAD_UNCHANGED)


# splat_eval's metric definitions (copied: that module imports the renderer)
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


def fix(a):
    from pipeline.genfill.difix_mac import MacDifix
    s = a.set
    views = json.loads((s / "views.json").read_text())["views"]
    m = MacDifix()
    log = []
    for name in a.variants.split(","):
        which, t = VARIANTS[name] if name in VARIANTS else VARIANTS2[name]
        src = "render" if name in VARIANTS or name.startswith("S-") else "render-atlas"
        d = s / f"fix-{name}"
        d.mkdir(exist_ok=True)
        tic = time.time()
        n = 0
        for v in views:
            o = d / f"{v['id']}.png"
            ref = rgb(s / f"ref-{which}" / f"{v['id']}.png")
            if o.exists() or ref is None:
                continue
            y = m(rgb(s / src / f"{v['id']}.png"), ref, timestep=t)
            cv2.imwrite(str(o), y[:, :, ::-1])
            n += 1
        log.append(dict(variant=name, frames=n, seconds=round(time.time() - tic, 1), s_per_frame=round((time.time() - tic) / max(n, 1), 2)))
        print(json.dumps(log[-1]), flush=True)
    (s / f"fix-log-{int(time.time())}.json").write_text(json.dumps(dict(runs=log, peak=m.peak), indent=1))


class Lpips:
    def __init__(self):
        import lpips
        import torch
        self.torch = torch
        self.net = lpips.LPIPS(net="alex", spatial=True, verbose=False).eval()

    def __call__(self, a, b, m):
        t = lambda x: self.torch.tensor(x.transpose(2, 0, 1)[None] * 2 - 1, dtype=self.torch.float32)  # noqa: E731
        with self.torch.no_grad():
            d = self.net(t(a), t(b))[0, 0].numpy()
        return float(d[m].mean()) if m.sum() > 50 else None


def score(a):
    s = a.set
    views = json.loads((s / "views.json").read_text())["views"]
    lp = Lpips()
    tags = ["render"] + [f"fix-{n}" for n in VARIANTS if (s / f"fix-{n}").exists()]
    if (s / "render-atlas").exists():
        tags += ["render-atlas"] + (["fix-far-t199+r"] if (s / "fix-far-t199").exists() else [])
        for n in VARIANTS2:
            if (s / f"fix-{n}").exists():
                tags += [f"fix-{n}", f"fix-{n}+r"]
    if a.tags:   # exactly these (any fix folder, e.g. the stride outputs), plus the renders
        tags = [t for t in ("render", "render-atlas") if t in tags] + a.tags.split(",")
    lanes = Lanes(a.lanes) if a.lanes and Path(a.lanes).exists() else None
    rows = []
    for v in views:
        i = v["id"]
        photo = rgb(s / "photo" / f"{i}.png").astype(np.float32) / 255
        valid = gray(s / "valid" / f"{i}.png") > 0
        holes = valid & (gray(s / "alpha" / f"{i}.png") < 128)
        obs = gray(s / "obs" / f"{i}.png") > 0 if (s / "obs" / f"{i}.png").exists() else None
        r = dict(id=i, cam=v["cam"], obs_frac=None if obs is None else float(obs.mean()))
        lane_pts = None
        if lanes is not None:
            z = np.load(s / "z" / f"{i}.npy").astype(np.float32)
            lane_pts = lanes.points(np.array(v["T"]), np.array(v["K"]), z, valid)
            r["lane_pts"] = int(len(lane_pts[0]))
            pp = paint_on(photo, lane_pts)
        RA = rgb(s / "render-atlas" / f"{i}.png").astype(np.float32) if obs is not None else None
        for tag in tags:
            base = tag[:-2] if tag.endswith("+r") else tag
            p = s / base / f"{i}.png"
            if not p.exists():
                continue
            x = rgb(p).astype(np.float32)
            if tag.endswith("+r"):
                x = np.clip(restore(x, RA if base.startswith("fix-A") else rgb(s / "render" / f"{i}.png").astype(np.float32), obs), 0, 255)
            x = x / 255
            xf = affine_fit(x, photo, valid)
            r[tag] = dict(psnr_raw=psnr(x, photo, valid), psnr_fit=psnr(xf, photo, valid), ssim_fit=masked_ssim(xf, photo, valid),
                          lpips=lp(x, photo, valid), psnr_fit_holes=psnr(xf, photo, holes), lpips_holes=lp(x, photo, holes),
                          hole_frac=float(holes.sum() / max(valid.sum(), 1)))
            if lane_pts is not None and len(lane_pts[0]):
                po = paint_on(x, lane_pts)
                gap, dash = ~pp & lane_pts[2], pp & lane_pts[2]
                r[tag]["gap_n"], r[tag]["dash_n"] = int(gap.sum()), int(dash.sum())
                r[tag]["gap_painted"] = int((po & gap).sum())
                r[tag]["dash_painted"] = int((po & dash).sum())
            # road paint against the photo's (genfill REPORT.md section 4): false paint = output paint with no
            # photo paint within 3 px (a dashed line drawn solid, an arrow copied in); missed = the reverse
            if (s / "sem" / f"{i}.png").exists():
                road = valid & (gray(s / "sem" / f"{i}.png") == 0)
                pp2, po2 = paint_mask(photo, road), paint_mask(x, road)
                k3 = np.ones((7, 7), np.uint8)
                r[tag]["paint_out"], r[tag]["paint_photo"] = int(po2.sum()), int(pp2.sum())
                r[tag]["paint_false"] = int((po2 & ~(cv2.dilate(pp2.astype(np.uint8), k3) > 0)).sum())
                r[tag]["paint_missed"] = int((pp2 & ~(cv2.dilate(po2.astype(np.uint8), k3) > 0)).sum())
        rows.append(r)
        print(i, {t: round(r[t]["lpips"], 3) for t in tags if t in r}, flush=True)

    def mean(tag, k, cams=None):
        x = [r[tag][k] for r in rows if tag in r and r[tag][k] is not None and (cams is None or r["cam"] in cams)]
        return round(float(np.mean(x)), 4) if x else None

    def lane_rates(tag):
        g = sum(r[tag].get("gap_n", 0) for r in rows if tag in r)
        d = sum(r[tag].get("dash_n", 0) for r in rows if tag in r)
        if not g or not d:
            return None
        return dict(gap_painted=round(sum(r[tag].get("gap_painted", 0) for r in rows if tag in r) / g, 4),
                    dash_painted=round(sum(r[tag].get("dash_painted", 0) for r in rows if tag in r) / d, 4), gap_pts=g, dash_pts=d)

    keys = ["psnr_raw", "psnr_fit", "ssim_fit", "lpips", "psnr_fit_holes", "lpips_holes"]
    out = dict(set=str(s), views=len(rows), all={t: {k: mean(t, k) for k in keys} for t in tags},
               per_lens={c: {t: {k: mean(t, k, [c]) for k in ("psnr_fit", "lpips")} for t in tags}
                         for c in sorted({r["cam"] for r in rows})}, rows=rows)
    if lanes is not None:
        out["dashed_lanes"] = {t: lane_rates(t) for t in tags}

    def paint_rates(tag):
        S = lambda k: sum(r[tag].get(k, 0) for r in rows if tag in r)  # noqa: E731
        if not S("paint_out"):
            return None
        return dict(precision=round(1 - S("paint_false") / S("paint_out"), 4), recall=round(1 - S("paint_missed") / max(S("paint_photo"), 1), 4),
                    false_px_per_view=round(S("paint_false") / len(rows), 1))
    out["paint"] = {t: paint_rates(t) for t in tags}
    (s / a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out["all"], indent=1))
    print(json.dumps(out["paint"], indent=1))
    if lanes is not None:
        print(json.dumps(out["dashed_lanes"], indent=1))


class Lanes:
    """N4 lanes.json: the DASHED lane lines, sampled every 5 cm, for the paint check (did a dashed line turn solid?)"""

    def __init__(self, path, step=0.05):
        d = json.loads(Path(path).read_text())
        pts = []
        for ln in d["lines"]:
            if ln.get("kind") != "lane_dashed":
                continue
            P = np.asarray(ln["points"], np.float64)
            for p, q in zip(P[:-1], P[1:]):
                n = max(int(np.linalg.norm(q - p) / step), 1)
                pts.append(p + (q - p) * (np.arange(n)[:, None] / n))
        self.X = np.concatenate(pts) if pts else np.zeros((0, 3))

    def points(self, T, K, z, valid, near=4.0, far=35.0):
        """pixels of the dashed lines visible in a view (in front, 4-35 m, not behind rendered surface, valid)"""
        H, W = z.shape
        P = (self.X - T[:3, 3]) @ T[:3, :3]
        zc = P[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.floor(P[:, 0] / zc * K[0, 0] + K[0, 2]).astype(np.int64)
            v = np.floor(P[:, 1] / zc * K[1, 1] + K[1, 2]).astype(np.int64)
        ok = (zc > near) & (zc < far) & (u >= 2) & (u < W - 2) & (v >= 2) & (v < H - 2)
        u, v, zc = u[ok], v[ok], zc[ok]
        zr = z[v, u]
        vis = valid[v, u] & ~((zr > 0.3) & (zr < zc - np.maximum(0.5, 0.08 * zc)))
        return u, v, vis


def paint_mask(img, road, k=17, thr=0.08):
    """bright road paint: white top-hat of the luminance (k px) above thr, on the road pixels"""
    L = (img[..., 0] * 0.3 + img[..., 1] * 0.59 + img[..., 2] * 0.11).astype(np.float32)
    th = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return (th > thr) & road


def paint_on(img, pts, k=17, thr=0.07):
    """road paint at the lane pixels: white top-hat of the luminance (k px) above thr, max over 3x3 (the lanes'
    reconstruction is a few px off)"""
    u, v, _ = pts
    L = (img[..., 0] * 0.3 + img[..., 1] * 0.59 + img[..., 2] * 0.11).astype(np.float32)
    th = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    th = cv2.dilate(th, np.ones((3, 3), np.uint8))
    return th[v, u] > thr


def warp_prev(src, Ts, zs, Td, zd, K, far=5000.0):
    """sample src (the previous frame) at this frame's pixels through this frame's depth; occlusion-tested"""
    h, w = zd.shape
    ok = zd > 0.3
    xx, yy = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    ray = np.stack([(xx - K[0, 2]) / K[0, 0], (yy - K[1, 2]) / K[1, 1], np.ones_like(xx)], -1)
    X = (ray * np.where(ok, zd, far)[..., None]) @ Td[:3, :3].T + Td[:3, 3]
    v = (X - Ts[:3, 3]) @ Ts[:3, :3]
    zz = v[..., 2]
    u = (K[0, 0] * v[..., 0] / np.maximum(zz, 1e-3) + K[0, 2] - 0.5).astype("f")
    q = (K[1, 1] * v[..., 1] / np.maximum(zz, 1e-3) + K[1, 2] - 0.5).astype("f")
    ins = ok & (zz > 0.3) & (u >= 0) & (u <= w - 1) & (q >= 0) & (q <= h - 1)
    zsw = cv2.remap(np.where(zs > 0.3, zs, far).astype("f"), u, q, cv2.INTER_NEAREST)
    vis = ins & (np.abs(zsw - zz) < 0.05 * zz + 0.15)
    return cv2.remap(src, u, q, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), vis


def stride(a):
    """MACGEN2 speed-up on a consecutive run (mac_realset --seq): the fixer's output on every k-th frame only; the
    frames between get the correction (fixed - render) of BOTH neighbouring key frames, moved onto them through
    this frame's rendered depth and the two exact poses (warp_prev: occlusion-tested), blended by temporal
    distance; where neither key frame sees the pixel, the raw render. Restore of the observed atlas afterwards.
    Writes <set>/fix-<variant>+r-s<k>/ for k in --strides, and fix-<variant>+r-s1 (every frame) for comparison."""
    from pipeline.genfill.refclean import blend_between
    s = a.set
    views = json.loads((s / "views.json").read_text())["views"]
    src = "render-atlas"
    fixd = s / f"fix-{a.variant}"
    R = {v["id"]: rgb(s / src / f"{v['id']}.png").astype(np.float32) for v in views}
    # pixels without rendered surface (sky, far haze) warp as if at infinity (5 km): the fixer redraws the sky
    # too, and leaving it raw on in-between frames would blink against the key frames
    Z = {v["id"]: np.load(s / "z" / f"{v['id']}.npy").astype(np.float32) for v in views}
    Z = {k: np.where(z > 0.3, z, 5000.0).astype(np.float32) for k, z in Z.items()}
    O = {v["id"]: gray(s / "obs" / f"{v['id']}.png") > 0 for v in views}
    for k in [1] + [int(x) for x in a.strides.split(",")]:
        d = s / f"fix-{a.variant}+r-s{k}"
        d.mkdir(exist_ok=True)
        keys = [j for j in range(len(views)) if j % k == 0] + ([len(views) - 1] if (len(views) - 1) % k else [])
        stats = []
        for j, v in enumerate(views):
            i = v["id"]
            if j in keys:
                F = rgb(fixd / f"{i}.png").astype(np.float32)
                cover = 1.0
            else:
                lo, hi = max(q for q in keys if q < j), min(q for q in keys if q > j)
                warps, wts = [], []
                T, K = np.array(v["T"]), np.array(v["K"])
                for q in (lo, hi):
                    vq = views[q]
                    D = rgb(fixd / f"{vq['id']}.png").astype(np.float32) - R[vq["id"]]
                    Dw, vis = warp_prev(D, np.array(vq["T"]), Z[vq["id"]], T, Z[i], K)
                    m = cv2.GaussianBlur(vis.astype(np.float32), (0, 0), 1.0)
                    warps.append((Dw, m))
                    wts.append(1.0 / abs(q - j))
                F = blend_between(R[i], warps, wts)
                cover = float(np.mean(np.maximum(warps[0][1], warps[1][1])))
            F = np.clip(restore(F, R[i], O[i]) + 0.5, 0, 255).astype(np.uint8)
            cv2.imwrite(str(d / f"{i}.png"), F[:, :, ::-1])
            stats.append(cover)
        print(f"stride {k}: {len(keys)} key frames of {len(views)}, mean warped coverage of in-between frames "
              f"{np.mean([c for j, c in enumerate(stats) if j not in keys]) if k > 1 else 1:.3f}", flush=True)


def flicker(a):
    s = a.set
    views = json.loads((s / "views.json").read_text())["views"]
    tags = ["photo", "render"] + [f"fix-{n}" for n in VARIANTS if (s / f"fix-{n}").exists()]
    if (s / "render-atlas").exists():
        tags += ["render-atlas"] + sorted(p.name for p in s.glob("fix-A-*") if p.is_dir())
    if a.tags:
        tags = [t for t in tags if t in a.tags.split(",") or t in ("photo", "render", "render-atlas")]
    res = {}
    for tag in tags:
        errs, prev = [], None
        for v in views:
            i = v["id"]
            im = rgb(s / tag / f"{i}.png").astype(np.float32)
            z = np.load(s / "z" / f"{i}.npy").astype(np.float32)
            T, K = np.array(v["T"]), np.array(v["K"])
            valid = gray(s / "valid" / f"{i}.png") > 0
            if prev is not None:
                W, vis = warp_prev(prev[0], prev[1], prev[2], T, z, K)
                m = vis & valid & prev[3]
                if m.sum() > 500:
                    errs.append(float(np.abs(W - im).mean(-1)[m].mean()))
            # the previous frame's valid mask, carried as is (consecutive frames ~5 cm apart)
            prev = (im, T, z, valid)
        res[tag] = dict(depth_warp_levels=round(float(np.mean(errs)), 3), pairs=len(errs))
        print(tag, res[tag], flush=True)
    (s / "flicker.json").write_text(json.dumps(res, indent=1))


def label(img, text):
    im = np.ascontiguousarray(img.copy())
    cv2.putText(im, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(im, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def sheet(a):
    from pipeline.lite.common import save_small_png
    s = a.set
    sc = json.loads((s / "scores.json").read_text())
    rows = [r for r in sc["rows"] if "fix-near-t199" in r and r["render"]["lpips"] is not None]
    gain = lambda r: r["render"]["lpips"] - r["fix-near-t199"]["lpips"]  # noqa: E731
    rows.sort(key=gain)
    picks = rows[-3:][::-1] + rows[:1] if a.picks is None else [r for r in rows if r["id"] in a.picks.split(",")]
    small = lambda x: cv2.resize(x, (480, 311), interpolation=cv2.INTER_AREA)  # noqa: E731
    out = []
    for r in picks:
        i = r["id"]
        R, F = r["render"], r["fix-near-t199"]
        out.append(np.hstack([label(small(rgb(s / "photo" / f"{i}.png")), f"photo (held out) {i}"),
                              label(small(rgb(s / "render" / f"{i}.png")), f"render  PSNRfit {R['psnr_fit']:.1f}  LPIPS {R['lpips']:.3f}"),
                              label(small(rgb(s / "fix-near-t199" / f"{i}.png")), f"Difix-ref t199  {F['psnr_fit']:.1f}  {F['lpips']:.3f}"),
                              label(small(rgb(s / "ref-near" / f"{i}.png")), "reference (training photo >= 2 m away)")]))
    img = np.vstack(out)[:, :, ::-1]
    p, kb = save_small_png(img, Path(a.report) / f"macgen-{a.name}.png", max_kb=390)
    print("sheet", p, round(kb), "kB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fix", "score", "flicker", "sheet", "stride"])
    ap.add_argument("set", type=Path)
    ap.add_argument("--variants", default="near-t199,far-t199,near-t99")
    ap.add_argument("--report", default=str(Path(__file__).resolve().parents[1] / "lite" / "report"))
    ap.add_argument("--name", default="real")
    ap.add_argument("--picks")
    ap.add_argument("--lanes", help="score: N4 lanes.json for the dashed-lane paint check")
    ap.add_argument("--tags", help="score: only these tags (comma-separated)")
    ap.add_argument("--out", default="scores.json")
    ap.add_argument("--variant", default="A-poseclean", help="stride: the per-frame variant to propagate")
    ap.add_argument("--strides", default="2,3")
    a = ap.parse_args()
    dict(fix=fix, score=score, flicker=flicker, sheet=sheet, stride=stride)[a.cmd](a)
