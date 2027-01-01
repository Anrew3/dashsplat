#!/usr/bin/env python3
"""Banding metric for a ground atlas (V6): along-track luminance profile of the lane, its spectrum, and per-texel
owner maps.

    banding_eval.py --root $RS --ground <dir with ground.json> --t0 20 --t1 30 [--owner <owner dir>] \
        [--label v5] [--out result.json] [--png fig.png]

Profile: the ego path is resampled every 5 cm; at each station the median luminance over the lateral strip +-1.2 m is
taken from the atlas texels (alpha > 0.9, not lane paint, not within 1 % of black / white), then divided by its
5 m running median (relative, so a 1 % stripe is 1 % at any brightness). Banding shows as spectral power at the keyframe
spacing d (1.1 m at 20 m/s on hf): `peak_ratio` = max power within +-20 % of 1/d over the median power 0.2-4 cy/m,
`band_rms_pct` = rms (in % of the local mean) of the profile band-passed to 0.7/d .. 1.4/d, `hf_rms_pct` = 0.3-3 cy/m.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common.rig import Trajectory  # noqa: E402

TILE_M = 10.24


class Mosaic:
    def __init__(self, gdir):
        self.dir = Path(gdir)
        g = json.loads((self.dir / "ground.json").read_text())
        self.tiles = {t["id"]: t for t in g["tiles"]}
        self.cache = {}

    def tile(self, tid):
        if tid not in self.cache:
            t = self.tiles.get(tid)
            if t is None:
                self.cache[tid] = None
            else:
                rgba = np.asarray(Image.open(self.dir / t["texture"]).convert("RGBA"))
                pp = self.dir / t["paint"] if t.get("paint") else None
                paint = np.asarray(Image.open(pp)) if pp is not None and pp.exists() else None
                self.cache[tid] = (t, rgba, paint)
        return self.cache[tid]

    def sample(self, x, y):
        """x, y (n,) -> rgba (n,4) uint8 (zeros where no tile), paint (n,) 0..255"""
        out = np.zeros((len(x), 4), np.uint8)
        pnt = np.zeros(len(x), np.uint8)
        tx, ty = np.floor(x / TILE_M).astype(int), np.floor(y / TILE_M).astype(int)
        for key in set(zip(tx.tolist(), ty.tolist())):
            e = self.tile(f"{key[0]}_{key[1]}")
            if e is None:
                continue
            t, rgba, paint = e
            sel = (tx == key[0]) & (ty == key[1])
            ts, gut = t["texelSize"], t["gutter"]
            c = np.clip(((x[sel] - t["bounds"][0]) / ts + gut).astype(int), 0, rgba.shape[1] - 1)
            r = np.clip(((y[sel] - t["bounds"][1]) / ts + gut).astype(int), 0, rgba.shape[0] - 1)
            out[sel] = rgba[r, c]
            if paint is not None:
                pnt[sel] = paint[np.clip(r, 0, paint.shape[0] - 1), np.clip(c, 0, paint.shape[1] - 1)]
        return out, pnt


def keyframe_spacing(root, t0, t1):
    kf = json.loads((Path(root) / "depth/keyframes.json").read_text())["frames"]["front"]
    odo = np.array([e["odo"] for e in kf if t0 <= e["t"] <= t1])
    return float(np.median(np.diff(odo)))


def profile(root, gdir, t0, t1, half_w=1.2, ds=0.05, win_m=5.0):
    tr = Trajectory(Path(root) / "poses/ego.npz")
    ts = np.arange(t0, t1, 0.01)
    P = tr.T_world_ego(ts)[:, :2, 3]
    seg = np.hypot(*np.diff(P, axis=0).T)
    s_t = np.concatenate([[0], np.cumsum(seg)])
    s = np.arange(0, s_t[-1], ds)
    X = np.interp(s, s_t, P[:, 0])
    Y = np.interp(s, s_t, P[:, 1])
    hd = np.gradient(np.stack([X, Y], 1), axis=0)
    hd /= np.linalg.norm(hd, axis=1, keepdims=True) + 1e-9
    nrm = np.stack([-hd[:, 1], hd[:, 0]], 1)
    lat = np.arange(-half_w, half_w + 1e-9, 0.1)
    mos = Mosaic(gdir)
    px = (X[:, None] + nrm[:, 0:1] * lat[None]).ravel()
    py = (Y[:, None] + nrm[:, 1:2] * lat[None]).ravel()
    rgba, pnt = mos.sample(px, py)
    lum = (rgba[:, :3] @ np.array([0.299, 0.587, 0.114])).reshape(len(s), len(lat))
    ok = (rgba[:, 3].reshape(lum.shape) > 230) & (pnt.reshape(lum.shape) < 80) & (lum > 3) & (lum < 252)
    lm = np.where(ok, lum, np.nan)
    with np.errstate(all="ignore"):
        prof = np.nanmedian(lm, 1)
        n_ok = ok.sum(1)
    prof[n_ok < 8] = np.nan
    return s, prof


def spectrum_metrics(s, prof, d, ds=0.05, win_m=5.0):
    good = np.isfinite(prof)
    p = np.where(good, prof, np.nanmedian(prof))
    base = ndimage.median_filter(p, size=int(win_m / ds) | 1, mode="nearest")
    rel = np.where(good, p / np.maximum(base, 1.0) - 1.0, 0.0) * 100.0      # percent
    # analyse the longest-ish contiguous stretches: use whole record, gaps are zeros
    w = np.hanning(len(rel))
    F = np.fft.rfft(rel * w)
    f = np.fft.rfftfreq(len(rel), ds)
    P = (np.abs(F) ** 2) / (w ** 2).sum()
    f0 = 1.0 / d
    sel = (f > 0.2) & (f < 4)
    near = (f > 0.8 * f0) & (f < 1.2 * f0)
    peak_ratio = float(P[near].max() / np.median(P[sel]))
    def band_rms(lo, hi):
        G = F.copy()
        G[(f < lo) | (f > hi)] = 0
        x = np.fft.irfft(G, len(rel))
        return float(np.sqrt(np.mean(x[good] ** 2)))
    return dict(spacing_m=round(d, 3), f0_cpm=round(f0, 3), peak_ratio=round(peak_ratio, 2),
                band_rms_pct=round(band_rms(0.7 * f0, 1.4 * f0), 3), hf_rms_pct=round(band_rms(0.3, 3.0), 3),
                rms_pct=round(float(np.sqrt(np.mean(rel[good] ** 2))), 3)), f, P, rel


def owner_image(gdir, odir, x0, y0, x1, y1, res=0.04, atlas_views=None):
    """False-colour owner map of the region (hash of view index) beside the atlas colour."""
    mos = Mosaic(gdir)
    xs = np.arange(x0, x1, res)
    ys = np.arange(y0, y1, res)
    X, Y = np.meshgrid(xs, ys)
    rgba, _ = mos.sample(X.ravel(), Y.ravel())
    col = rgba[:, :3].reshape(X.shape + (3,))
    own = np.full(X.shape, 65535, np.uint16)
    tx, ty = np.floor(X / TILE_M).astype(int), np.floor(Y / TILE_M).astype(int)
    for key in set(zip(tx.ravel().tolist(), ty.ravel().tolist())):
        p = Path(odir) / f"{key[0]}_{key[1]}.png"
        e = mos.tile(f"{key[0]}_{key[1]}")
        if not p.exists() or e is None:
            continue
        o = np.asarray(Image.open(p))
        t = e[0]
        sel = (tx == key[0]) & (ty == key[1])
        c = np.clip(((X[sel] - t["bounds"][0]) / t["texelSize"] + t["gutter"]).astype(int), 0, o.shape[1] - 1)
        r = np.clip(((Y[sel] - t["bounds"][1]) / t["texelSize"] + t["gutter"]).astype(int), 0, o.shape[0] - 1)
        own[sel] = o[r, c]
    rng = np.random.default_rng(3)
    lut = rng.integers(40, 255, (65536, 3)).astype(np.uint8)
    lut[65535] = 0
    return col[::-1], lut[own][::-1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ground", required=True, nargs="+", help="one or more atlas dirs (compared)")
    ap.add_argument("--label", nargs="+")
    ap.add_argument("--t0", type=float, default=20.0)
    ap.add_argument("--t1", type=float, default=30.0)
    ap.add_argument("--out")
    ap.add_argument("--png")
    a = ap.parse_args(argv)
    labels = a.label or [Path(g).name for g in a.ground]
    d = keyframe_spacing(a.root, a.t0, a.t1)
    res, specs = {}, {}
    for lab, g in zip(labels, a.ground):
        s, prof = profile(a.root, g, a.t0, a.t1)
        m, f, P, rel = spectrum_metrics(s, prof, d)
        res[lab] = m
        specs[lab] = (s, rel, f, P)
        print(lab, json.dumps(m))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    if a.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 1, figsize=(9, 5.5))
        for lab, (s, rel, f, P) in specs.items():
            ax[0].plot(s, rel, lw=0.8, label=lab)
            k = (f > 0.1) & (f < 5)
            ax[1].semilogy(f[k], ndimage.uniform_filter1d(P[k], 5), lw=0.9, label=lab)
        ax[0].set_xlim(0, 25)
        ax[0].set_xlabel("along the drive (m), first 25 m")
        ax[0].set_ylabel("lane luminance, % of 5 m median")
        ax[0].legend(fontsize=7)
        ax[1].axvline(1 / d, color="k", ls=":", lw=0.8)
        ax[1].set_xlabel(f"spatial frequency (cycles/m); dotted = keyframe spacing {d:.2f} m")
        ax[1].set_ylabel("power")
        fig.tight_layout()
        fig.savefig(a.png, dpi=90)


if __name__ == "__main__":
    main()
