#!/usr/bin/env python3
"""Seam metric for a ground atlas (Task TOP: tile / patch seams seen from above).

    seam_eval.py --root $RS --ground <dir with ground.json> [<dir> ...] --t0 0 --t1 60 [--label a b] [--out r.json]

Measured on the tiles within `--band` m (default 15) of the ego path between t0 and t1, all atlases on the same tiles:

- **tile border step**: every 10.24 m tile border is cut into 0.64 m pieces; per piece the mean log-luminance of the
  strip 0-8 cm on either side (opaque texels only, alpha > 0.9 on both sides) and its absolute difference. The same is
  taken on control lines 2.56 m inside the tiles (same geometry, no border). `border_p90 / control_p90` near 1 means
  the borders are invisible; a seam shows as border steps above the control's texture-driven steps.
- **holes and hard edges**: within the band, the share of texels that are opaque (alpha > 0.9) and covered at all
  (alpha > 0.1), and the hard alpha edges: neighbouring 4 cm texels with alpha > 0.9 on one side and < 0.1 on the other,
  in metres of edge per 100 m2 (each one a cut between the atlas and the splat ground that shows from above).
- **low-frequency step**: log-luminance low-passed (sigma 0.12 m) on opaque texels away from lane paint; p99 of its
  gradient (per metre). Exposure steps between view patches (rotated rectangles) raise it; real edges (kerbs, grass
  borders) set a floor that is the same for every atlas of one drive.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common.rig import Trajectory  # noqa: E402
from pipeline.lite.banding_eval import Mosaic  # noqa: E402

TILE_M = 10.24
LUMA = np.array([0.299, 0.587, 0.114])


def band_tiles(root, t0, t1, band):
    tr = Trajectory(Path(root) / "poses/ego.npz")
    P = tr.T_world_ego(np.arange(t0, t1, 0.1))[:, :2, 3]
    from scipy.spatial import cKDTree
    tree = cKDTree(P)
    lo = np.floor((P.min(0) - band) / TILE_M).astype(int)
    hi = np.floor((P.max(0) + band) / TILE_M).astype(int)
    out = []
    for ty in range(lo[1], hi[1] + 1):
        for tx in range(lo[0], hi[0] + 1):
            g = np.stack(np.meshgrid(tx * TILE_M + np.linspace(0, TILE_M, 5), ty * TILE_M + np.linspace(0, TILE_M, 5)), -1)
            if tree.query(g.reshape(-1, 2))[0].min() < band:
                out.append((tx, ty))
    return out, tree


def _strip_means(M, xs, ys, nx, ny, depth=0.08, step=0.02, piece=0.64):
    """Mean log-luminance per piece along a line (xs, ys samples), on the side given by the normal (nx, ny).
    Returns (means, ok) arrays (n_pieces,)."""
    d = np.arange(step / 2, depth, step)
    X = xs[:, None] + nx * d[None]
    Y = ys[:, None] + ny * d[None]
    rgba, _ = M.sample(X.ravel(), Y.ravel())
    a = rgba[:, 3].reshape(X.shape) > 229
    L = np.log(np.maximum(rgba[:, :3] @ LUMA, 4.0)).reshape(X.shape)
    n_per = int(round(piece / step))
    k = len(xs) // n_per
    a = a[:k * n_per].reshape(k, -1)
    L = L[:k * n_per].reshape(k, -1)
    ok = a.all(1)
    return np.where(ok, L.mean(1), np.nan), ok


def border_steps(M, tiles):
    have = set(tiles)
    s = np.arange(0.01, TILE_M, 0.02)
    border, control = [], []
    for tx, ty in tiles:
        for dx, dy in ((1, 0), (0, 1)):
            if (tx + dx, ty + dy) not in have:
                continue
            for off, bucket in ((0.0, border), (-2.56, control), (2.56, control)):
                if dx:
                    xb = (tx + 1) * TILE_M + off
                    xs, ys = np.full_like(s, xb), ty * TILE_M + s
                    a, oka = _strip_means(M, xs, ys, -1, 0)
                    b, okb = _strip_means(M, xs, ys, 1, 0)
                else:
                    yb = (ty + 1) * TILE_M + off
                    xs, ys = tx * TILE_M + s, np.full_like(s, yb)
                    a, oka = _strip_means(M, xs, ys, 0, -1)
                    b, okb = _strip_means(M, xs, ys, 0, 1)
                ok = oka & okb
                bucket.extend(np.abs(a[ok] - b[ok]).tolist())
    return np.array(border), np.array(control)


def area_metrics(M, tiles, tree, band, res=0.04):
    n_band = n_op = n_cov = 0
    hard = 0
    grads = []
    for tx, ty in tiles:
        xs = tx * TILE_M + (np.arange(int(TILE_M / res)) + 0.5) * res
        ys = ty * TILE_M + (np.arange(int(TILE_M / res)) + 0.5) * res
        X, Y = np.meshgrid(xs, ys)
        inb = (tree.query(np.stack([X.ravel(), Y.ravel()], 1))[0] < band).reshape(X.shape)
        if not inb.any():
            continue
        rgba, paint = M.sample(X.ravel(), Y.ravel())
        a = rgba[:, 3].reshape(X.shape).astype(np.float32) / 255
        paint = paint.reshape(X.shape)
        n_band += inb.sum()
        n_op += (inb & (a > 0.9)).sum()
        n_cov += (inb & (a > 0.1)).sum()
        hi, lo_ = a > 0.9, a < 0.1
        e = (hi[:, 1:] & lo_[:, :-1]) | (lo_[:, 1:] & hi[:, :-1])
        hard += (e & inb[:, 1:]).sum()
        e = (hi[1:] & lo_[:-1]) | (lo_[1:] & hi[:-1])
        hard += (e & inb[1:]).sum()
        L = np.log(np.maximum(rgba[:, :3] @ LUMA, 4.0)).reshape(X.shape).astype(np.float32)
        op = (a > 0.9).astype(np.float32)
        sig = 0.12 / res
        num = ndimage.gaussian_filter(L * op, sig)
        den = ndimage.gaussian_filter(op, sig)
        Ls = num / np.maximum(den, 1e-3)
        gy, gx = np.gradient(Ls, res)
        g = np.hypot(gx, gy)
        good = inb & (ndimage.minimum_filter(op, int(3 * sig)) > 0) & (ndimage.maximum_filter(paint, int(3 * sig)) < 64)
        grads.append(g[good])
    area = n_band * res * res
    grads = np.concatenate(grads) if grads else np.zeros(1)
    return {"band_m2": round(float(area), 1), "opaque_pct": round(100 * n_op / max(n_band, 1), 2),
            "covered_pct": round(100 * n_cov / max(n_band, 1), 2),
            "hard_edge_m_per_100m2": round(float(hard * res / max(area, 1e-9) * 100), 2),
            "lowpass_grad_p99": round(float(np.percentile(grads, 99)), 3),
            "lowpass_grad_p999": round(float(np.percentile(grads, 99.9)), 3)}


def evaluate(root, gdir, t0, t1, band=15.0):
    tiles, tree = band_tiles(root, t0, t1, band)
    M = Mosaic(gdir)
    tiles = [t for t in tiles if f"{t[0]}_{t[1]}" in M.tiles]
    b, c = border_steps(M, tiles)
    q = lambda x, p: round(float(np.percentile(x, p)), 4) if len(x) else None
    r = {"tiles": len(tiles), "border_pieces": int(len(b)), "control_pieces": int(len(c)),
         "border_median": q(b, 50), "border_p90": q(b, 90), "control_median": q(c, 50), "control_p90": q(c, 90),
         "border_excess_p90": round(q(b, 90) / max(q(c, 90), 1e-6), 3) if len(b) and len(c) else None,
         "border_gt_5pct": round(float((b > 0.05).mean() * 100), 2) if len(b) else None,
         "control_gt_5pct": round(float((c > 0.05).mean() * 100), 2) if len(c) else None}
    r.update(area_metrics(M, tiles, tree, band))
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--ground", required=True, nargs="+")
    ap.add_argument("--label", nargs="+")
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=60.0)
    ap.add_argument("--band", type=float, default=15.0)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    labels = a.label or [Path(g).name for g in a.ground]
    res = {}
    for lab, g in zip(labels, a.ground):
        res[lab] = evaluate(a.root, g, a.t0, a.t1, a.band)
        print(lab, json.dumps(res[lab]))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
