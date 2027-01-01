#!/usr/bin/env python3
"""The real sky of a drive, measured from its photographs: a smooth equirectangular sky for the viewer.

    python -m pipeline.lite.sky --root $RS --scene <scene dir> [--t0 T --t1 T] [--stride 3] [--preview sky.png]

Reads calib/rig.json, poses/ego.npz, depth/keyframes.json, data/drive/frames/<cam>/<n>.jpg and
masks/sky/<cam>/<n>.png (255 = sky, 724 x 469). Writes <scene>/sky.json and <scene>/sky.png. The viewer
(viewer/src/render/sky.ts) shows it instead of its procedural dawn sky and cloud deck when the scene has one
(map.json `environment` wins), and the splats' haze takes its horizon colour.

Dashcams see the sky only up to about 25-35 degrees (pipeline/envmap/report: 78 % of the upper hemisphere was
invented there), so the sky is a model, not a mosaic:
1. Every --stride-th keyframe of every camera (each camera's exposure and tint levelled to the front camera's on
   the 4-12 degree band they all see): sky pixels (mask eroded by 2 px, so tree edges and wires drop out;
   then pixels darker than 80 % of that view's median sky luminance) are turned into world directions with the
   rig and the ego pose, and binned by elevation (1 degree) and azimuth (256 columns).
2. Gradient: per channel a straight line in sin(elevation) fitted to the bins (weighted by pixel counts) over the
   observed elevations; above them the line continues at half its slope, and every channel stays within
   0.75 - 1.15 x its horizon value (an overcast sky does not turn blue or black where nobody looked).
3. Azimuth: the observed brightness by direction (a brighter patch where the sun is behind the cloud), smoothed
   over 40 degrees, clamped to +-8 %, fading out towards the zenith.
4. Texture: where pixels were observed (>= --min-px per bin) the measured colour, blurred, is blended in by
   coverage (feathered) at 35 % (the cameras differ in exposure and tint: more shows their seams as a patchwork),
   so the real sky's banding shows faintly near the horizon; everything else is the model.
Rows below the horizon repeat the horizon colour (the viewer never shows them: its haze band is there).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common import rig as crig  # noqa: E402

GW, GH = 724, 469          # mask / depth grid
AZ = 256                   # azimuth bins
EL = 91                    # elevation bins 0..90 deg


def lum(c):
    return c @ np.array([0.2126, 0.7152, 0.0722])


def collect(root, rig, traj, kf, t0, t1, stride, stats, ref="front"):
    """Sky pixels binned by elevation / azimuth, per camera, then each camera's exposure and tint levelled to
    the reference camera's (ratio of their mean colours at 4-12 deg elevation, where all of them see sky; the
    pillars run up to 25 % brighter than the front camera on the same sky)."""
    per = {}
    rays = {}
    for cam_name, rows in kf.items():
        if cam_name not in rig:
            continue
        S = np.zeros((EL, AZ, 3))
        N = np.zeros((EL, AZ))
        per[cam_name] = (S, N)
        cam = rig[cam_name]
        if cam_name not in rays:
            j, i = np.meshgrid(np.arange(GW), np.arange(GH))
            uv = np.stack(((j + 0.5) * cam.width / GW, (i + 0.5) * cam.height / GH), -1).reshape(-1, 2)
            rays[cam_name] = cam.unproject(uv).reshape(GH, GW, 3)
        R = rays[cam_name]
        sel = [e for e in rows if (t0 is None or e["t"] >= t0) and (t1 is None or e["t"] <= t1)][::stride]
        for e in sel:
            n = int(e["n"])
            pm = root / "masks/sky" / cam_name / f"{n:06d}.png"
            pi = root / "data/drive/frames" / cam_name / f"{n:06d}.jpg"
            if not pm.exists() or not pi.exists():
                continue
            m = cv2.imread(str(pm), cv2.IMREAD_UNCHANGED)
            if m is None:
                continue
            m = cv2.erode((m > 127).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            m &= np.isfinite(R[..., 0])
            if m.sum() < 200:
                continue
            img = cv2.imread(str(pi), cv2.IMREAD_COLOR)
            img = cv2.resize(img, (GW, GH), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32) / 255
            px = img[m]
            L = lum(px)
            ok = L >= 0.8 * np.median(L)
            px = px[ok]
            T = crig.T_world_cam(cam, float(e["t"]), None, traj)
            d = R[m][ok] @ T[:3, :3].T
            el = np.degrees(np.arcsin(np.clip(d[:, 2], -1, 1)))
            up = el >= 0
            px, d, el = px[up], d[up], el[up]
            az = np.arctan2(d[:, 1], d[:, 0])
            # equirect column, viewer convention: u = 0.5 - azimuth / 2 pi (centre column faces east)
            col = np.clip(((0.5 - az / (2 * np.pi)) % 1.0 * AZ).astype(int), 0, AZ - 1)
            row = np.clip(np.round(el).astype(int), 0, EL - 1)
            np.add.at(S, (row, col), px)
            np.add.at(N, (row, col), 1)
            stats["views"] += 1
            stats["pixels"] += int(len(px))
    band = slice(4, 13)

    def band_mean(S, N):
        n = N[band].sum()
        return S[band].sum((0, 1)) / n if n > 500 else None
    if ref not in per or band_mean(*per[ref]) is None:
        ref = max(per, key=lambda c: per[c][1].sum())
    m_ref = band_mean(*per[ref])
    S = np.zeros((EL, AZ, 3))
    N = np.zeros((EL, AZ))
    stats["gains"] = {}
    for c, (Sc, Nc) in per.items():
        m = band_mean(Sc, Nc)
        g = np.clip(m_ref / m, 0.6, 1.6) if m is not None else np.ones(3)
        stats["gains"][c] = [round(float(v), 3) for v in g]
        S += Sc * g
        N += Nc
    stats["reference_camera"] = ref
    return S, N


def model(S, N, min_px):
    """Gradient line per channel in s = sin(elevation) over the observed rows, half slope above; per-azimuth
    gain; returns (EL, AZ, 3) model, horizon colour, observed elevation max."""
    rowN = N.sum(1)
    rowC = S.sum(1) / np.maximum(rowN, 1)[:, None]
    obs = rowN >= min_px * 4
    if obs.sum() < 2:
        raise SystemExit("[sky] too few sky pixels")
    e = np.arange(EL)
    s = np.sin(np.radians(e))
    w = rowN[obs]
    A = np.stack((np.ones(obs.sum()), s[obs]), 1) * np.sqrt(w)[:, None]
    coef = np.linalg.lstsq(A, rowC[obs] * np.sqrt(w)[:, None], rcond=None)[0]     # (2, 3)
    e_max = int(e[obs].max())
    s_max = s[e_max]
    grad = coef[0] + np.minimum(s, s_max)[:, None] * coef[1] + 0.5 * np.maximum(s - s_max, 0)[:, None] * coef[1]
    hor = coef[0].copy()
    grad = np.clip(grad, 0.75 * hor, 1.15 * hor)
    # azimuth gain from the observed low rows (0-20 deg), smoothed over 40 deg, +-8 %
    low = slice(0, min(21, EL))
    colL = lum(S[low].sum(0)) / np.maximum(N[low].sum(0), 1)
    colN = N[low].sum(0)
    ref = lum(grad[low]).mean()
    gain = np.where(colN > min_px, colL / max(ref, 1e-6), np.nan)
    sig = 40 / 360 * AZ
    k = np.exp(-0.5 * ((np.arange(AZ) - AZ // 2) / sig) ** 2)
    k = np.roll(k / k.sum(), -AZ // 2)
    valid = np.isfinite(gain)
    if valid.sum() > 4:
        num = np.real(np.fft.ifft(np.fft.fft(np.where(valid, gain, 0)) * np.fft.fft(k)))
        den = np.real(np.fft.ifft(np.fft.fft(valid.astype(float)) * np.fft.fft(k)))
        g = np.where(den > 0.05, num / np.maximum(den, 1e-6), 1.0)
        g = np.clip(g, 0.92, 1.08)
    else:
        g = np.ones(AZ)
    fade = 1 - np.clip((e - 10) / 50, 0, 1)
    gainmap = 1 + (g[None, :] - 1) * fade[:, None]
    M = grad[:, None, :] * gainmap[..., None]
    return M, hor, e_max, coef


def build(S, N, min_px):
    M, hor, e_max, coef = model(S, N, min_px)
    obs = S / np.maximum(N, 1)[..., None]
    w = np.clip(N / min_px, 0, 1)
    # blur the measured colour and its weight together (normalised), feather the weight
    sig = (3.0, 6.0)
    wb = cv2.GaussianBlur(w.astype(np.float32), (0, 0), sigmaX=sig[1], sigmaY=sig[0], borderType=cv2.BORDER_REFLECT)
    ob = cv2.GaussianBlur((obs * w[..., None]).astype(np.float32), (0, 0), sigmaX=sig[1], sigmaY=sig[0],
                          borderType=cv2.BORDER_REFLECT) / np.maximum(wb, 1e-4)[..., None]
    wf = cv2.GaussianBlur(np.clip(wb * 1.5, 0, 1), (0, 0), sigmaX=4, sigmaY=3) * (wb > 0.02)
    out = M + wf[..., None] * (np.nan_to_num(ob) - M) * 0.35
    return out, M, hor, e_max, coef, w


def to_equirect(rows, hor, W=512, H=256):
    """(EL rows 0..90 deg, AZ, 3) -> W x H equirect, row 0 = zenith; below the horizon the horizon colour."""
    out = np.empty((H, W, 3), np.float32)
    up = cv2.resize(rows.astype(np.float32), (W, EL * 4), interpolation=cv2.INTER_LINEAR)
    for r in range(H):
        el = 90 - (r + 0.5) * 180 / H
        if el < 0:
            out[r] = up[0]
        else:
            k = min(int(el / 90 * (EL * 4 - 1)), EL * 4 - 1)
            out[r] = up[k]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--scene", required=True, type=Path)
    ap.add_argument("--t0", type=float, default=None)
    ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--stride", type=int, default=3, help="every n-th keyframe per camera")
    ap.add_argument("--min-px", type=float, default=40, help="pixels a bin needs to count as observed")
    ap.add_argument("--preview", type=Path, default=None, help="contact sheet: measured bins, model, result")
    a = ap.parse_args(argv)
    t_start = time.perf_counter()
    root = a.root.resolve()
    rig = crig.load_rig(root / "calib/rig.json")
    traj = crig.Trajectory(root / "poses/ego.npz")
    kf = json.loads((root / "depth/keyframes.json").read_text())["frames"]
    stats = dict(views=0, pixels=0)
    S, N = collect(root, rig, traj, kf, a.t0, a.t1, a.stride, stats)
    rows, M, hor, e_max, coef, w = build(S, N, a.min_px)
    eq = to_equirect(rows, hor)
    a.scene.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.scene / "sky.png"), np.clip(eq[..., ::-1] * 255 + 0.5, 0, 255).astype(np.uint8))
    s_up = np.cos(np.radians(np.arange(EL)))           # solid-angle weight per elevation row
    observed = float((w >= 1).astype(float).mean(1) @ s_up / s_up.sum())
    zen = rows[-1].mean(0)
    doc = dict(format="dashsplat-sky", version=1, map="sky.png",
               horizon=[int(round(v * 255)) for v in rows[0].mean(0)],
               zenith=[int(round(v * 255)) for v in zen],
               gradient=dict(form="c(s) = a + b s, s = sin(elevation); half slope above observed",
                             a=[round(float(v), 4) for v in coef[0]], b=[round(float(v), 4) for v in coef[1]]),
               observed_elevation_max_deg=e_max, observed_upper_hemisphere=round(observed, 3),
               views=stats["views"], pixels=stats["pixels"], reference_camera=stats.get("reference_camera"),
               camera_gains=stats.get("gains"),
               source="pipeline/lite/sky.py (sky-masked photo pixels; the rest is a smooth model, not invented detail)")
    (a.scene / "sky.json").write_text(json.dumps(doc, indent=1))
    if a.preview:
        def tile(x):
            im = np.clip(x[::-1] * 255, 0, 255).astype(np.uint8)[..., ::-1]
            return cv2.resize(im, (512, 182), interpolation=cv2.INTER_NEAREST)
        meas = S / np.maximum(N, 1)[..., None]
        meas[N < 1] = 0
        sheet = np.vstack([tile(meas), np.full((4, 512, 3), 255, np.uint8), tile(M), np.full((4, 512, 3), 255, np.uint8),
                           tile(rows)])
        a.preview.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(a.preview), sheet)
    doc["seconds"] = round(time.perf_counter() - t_start, 1)
    print(json.dumps(doc))
    return doc


if __name__ == "__main__":
    main()
