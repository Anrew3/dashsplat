"""TOP: cross-tile seam levelling and hole feathering for the photo ground atlas (reality-ground v1, format unchanged).

Seen from above (the map / top-down camera) the atlas showed its 10.24 m tiles and its holes: a step in brightness at
many tile borders (seam_eval.py: border steps 2.2x the same measurement inside tiles) and hard cut-outs where the
atlas ends and the splat ground starts. The renderer's own fixes (ipm_atlas `top`: validity-aware view ranking, a per-
texel rank limit, a wide render margin) remove most of the causes; this pass levels what is left and softens the cuts:

1. **Border levelling.** For every shared border the mean log-colour of the strip 0-8 cm on either side (each tile's
   own texels, opaque only) is taken along the border, smoothed along it (sigma 0.4 m, validity-weighted), and the
   difference d(s) split: each tile moves half-way towards the other with a weight that eases from 1 at the border to
   0 at `reach` (2.5 m) inside. Both tiles compute the same d from the same texels, so they meet at the average:
   continuous at the border, untouched in the middle, texture and paint kept (an additive low-frequency log offset).
   Steps above 0.35 (log) are not content of one surface and are left alone. The gutter gets the border value.
2. **Hole feather.** Alpha is multiplied by a smoothstep of the distance (in the 3 x 3 tile neighbourhood, so it is
   continuous across borders) to the nearest uncovered texel (alpha < 0.5 or no tile) over `feather` (0.3 m): the
   atlas ends in a soft edge over the splat ground instead of a cut. Provenance and paint are unchanged.

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pipeline.lite.atlas_seams --ground <dir> [--out <dir>]
"""
import argparse
import io
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.lite.common import atomic_write_bytes, atomic_write_json  # noqa: E402

TILE_M = 10.24


class Tiles:
    """Original (uncorrected) tiles of one atlas, read lazily: from `raw/<id>.png` (lossless, written by Atlas.run in
    TOP mode) when present, else the published texture."""

    def __init__(self, gdir, man):
        self.dir = Path(gdir)
        self.t = {t["id"]: t for t in man["tiles"]}
        self.cache = {}

    def get(self, tid):
        if tid not in self.cache:
            t = self.t.get(tid)
            if t is None:
                self.cache[tid] = None
            else:
                raw = self.dir / "raw" / f"{tid}.png"
                src = raw if raw.exists() else self.dir / t["texture"]
                self.cache[tid] = np.asarray(Image.open(src).convert("RGBA"))
            if len(self.cache) > 40:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[tid]

    def sample(self, x, y):
        """nearest texel of the tile owning each world point -> rgba (n, 4) uint8 (zeros where no tile)."""
        out = np.zeros((len(x), 4), np.uint8)
        tx, ty = np.floor(x / TILE_M).astype(int), np.floor(y / TILE_M).astype(int)
        for key in set(zip(tx.tolist(), ty.tolist())):
            tid = f"{key[0]}_{key[1]}"
            im = self.get(tid)
            if im is None:
                continue
            t = self.t[tid]
            sel = (tx == key[0]) & (ty == key[1])
            ts, gut = t["texelSize"], t["gutter"]
            c = np.clip(((x[sel] - t["bounds"][0]) / ts + gut).astype(int), 0, im.shape[1] - 1)
            r = np.clip(((y[sel] - t["bounds"][1]) / ts + gut).astype(int), 0, im.shape[0] - 1)
            out[sel] = im[r, c]
        return out


def _gsmooth(v, w, sigma):
    num = cv2.GaussianBlur((v * w[:, None]).reshape(-1, 1, v.shape[1]).astype(np.float32), (1, 0), sigmaX=0, sigmaY=sigma)
    den = cv2.GaussianBlur(w.reshape(-1, 1).astype(np.float32), (1, 0), sigmaX=0, sigmaY=sigma)
    return num.reshape(v.shape) / np.maximum(den.reshape(-1, 1), 1e-4), den.reshape(-1)


def border_diff(T, t, side, depth=0.08, sigma_m=0.4, max_step=0.35):
    """d(s) (n, 3) log-colour (neighbour minus this tile) and weight v(s) (n,) along one side of tile t, sampled at the
    tile's texel centres along the border. side: 'w', 'e', 's', 'n'."""
    x0, y0, x1, y1 = t["bounds"]
    ts = t["texelSize"]
    s = (np.arange(int(round(TILE_M / ts))) + 0.5) * ts
    dd = np.arange(ts / 2, depth, ts)
    if side in "we":
        xb = x0 if side == "w" else x1
        nrm = -1.0 if side == "w" else 1.0             # outward
        Y = y0 + s[:, None] + 0 * dd[None]
        Xin, Xout = xb - nrm * dd[None] + 0 * s[:, None], xb + nrm * dd[None] + 0 * s[:, None]
        Yin = Yout = Y
    else:
        yb = y0 if side == "s" else y1
        nrm = -1.0 if side == "s" else 1.0
        X = x0 + s[:, None] + 0 * dd[None]
        Yin, Yout = yb - nrm * dd[None] + 0 * s[:, None], yb + nrm * dd[None] + 0 * s[:, None]
        Xin = Xout = X
    # nudge the samples off the border line so nearest-texel ownership is unambiguous
    a = T.sample(Xin.ravel(), Yin.ravel()).reshape(*Xin.shape, 4)
    b = T.sample(Xout.ravel(), Yout.ravel()).reshape(*Xout.shape, 4)
    oka, okb = (a[..., 3] > 229).all(1), (b[..., 3] > 229).all(1)
    la = np.log(np.maximum(a[..., :3].astype(np.float32), 2.0)).mean(1)
    lb = np.log(np.maximum(b[..., :3].astype(np.float32), 2.0)).mean(1)
    sig = sigma_m / ts
    ma, wa = _gsmooth(la, oka.astype(np.float32), sig)
    mb, wb = _gsmooth(lb, okb.astype(np.float32), sig)
    ok = (oka & okb).astype(np.float32)
    v = cv2.GaussianBlur(ok.reshape(-1, 1), (1, 0), sigmaX=0, sigmaY=sig).reshape(-1)
    d = mb - ma
    big = np.abs(d).max(1) > max_step
    v = np.where(big, 0.0, np.clip(v / 0.5, 0, 1) * np.clip(np.minimum(wa, wb) / 0.5, 0, 1))
    return np.where(np.isfinite(d), d, 0), v


def level_tile(T, t, reach=2.5):
    """log-colour offset field (N, N, 3) for tile t (array rows = y from south, gutter included)."""
    ts, gut = t["texelSize"], t["gutter"]
    p = int(round(TILE_M / ts))
    N = p + 2 * gut
    j = np.arange(N) - gut + 0.5                    # texel centre in texels from the west / south edge
    dist_w = np.clip(j * ts, 0, None)               # gutter beyond the border: distance 0 (border value)
    dist_e = np.clip((p - j) * ts, 0, None)
    f = lambda dist: (np.clip(1 - dist / reach, 0, 1) ** 2) * 1.0
    corr = np.zeros((N, N, 3), np.float32)
    idx = np.clip(np.floor(j).astype(int), 0, p - 1)  # position along the border for every texel row / column
    for side in "wens":
        d, v = border_diff(T, t, side)
        if not v.any():
            continue
        half = 0.5 * d * v[:, None]                  # (p, 3) along the border
        if side in "we":
            fw = f(dist_w if side == "w" else dist_e)  # (N,) across columns
            prof = half[idx]                          # (N, 3) along rows
            corr += prof[:, None, :] * fw[None, :, None]
        else:
            fw = f(dist_w if side == "s" else dist_e)  # (N,) across rows
            prof = half[idx]                          # (N, 3) along columns
            corr += prof[None, :, :] * fw[:, None, None]
    return corr


def fill_and_feather(T, t, feather=0.3, max_hole_m2=0.5):
    """Small holes (< max_hole_m2, enclosed by atlas: specks a mask rejected in every view, e.g. a leaf or a sign
    post's foot) are filled from the surrounding colour and flagged predicted; the remaining edges of the atlas get
    the alpha feather. Computed on the tile with its 3 x 3 neighbourhood, so it is continuous across borders.
    Returns fill (N,N) bool, fill_rgba (N,N,4) float, alpha factor (N,N)."""
    ts, gut = t["texelSize"], t["gutter"]
    p = int(round(TILE_M / ts))
    N = p + 2 * gut
    m = int(np.ceil(max(feather, 1.0) / ts)) + 2
    x0, y0 = t["bounds"][:2]
    c = x0 + (np.arange(-m, N + m) - gut + 0.5) * ts
    r = y0 + (np.arange(-m, N + m) - gut + 0.5) * ts
    X, Y = np.meshgrid(c, r)
    nb = T.sample(X.ravel(), Y.ravel()).reshape(*X.shape, 4).astype(np.float32)
    a = nb[..., 3]
    hole = (a < 128).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(hole, connectivity=8)
    H, W = hole.shape
    small = np.zeros(n, bool)
    if n > 1:
        area = st[1:, cv2.CC_STAT_AREA] * ts * ts
        x_, y_, w_, h_ = (st[1:, k] for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        inner = (x_ > 0) & (y_ > 0) & (x_ + w_ < W) & (y_ + h_ < H)
        small[1:] = (area < max_hole_m2) & inner
    fill = small[lab] & (hole > 0)
    out = np.zeros_like(nb)
    if fill.any():
        src = (a >= 128).astype(np.float32)
        pm = nb * src[..., None]
        todo = fill.copy()
        for sig in (2, 4, 8, 16, 32):
            num = cv2.GaussianBlur(pm, (0, 0), sig)
            den = cv2.GaussianBlur(src, (0, 0), sig)
            ok = todo & (den > 0.05)
            out[ok] = num[ok] / den[ok, None]
            todo &= ~ok
            if not todo.any():
                break
        fill &= ~todo
    cov = ((a >= 128) | fill).astype(np.uint8)
    dist = cv2.distanceTransform(cov, cv2.DIST_L2, 5) * ts
    u = np.clip((dist - 0.5 * ts) / feather, 0, 1)
    fa = u * u * (3 - 2 * u)
    sl = (slice(m, -m), slice(m, -m))
    return fill[sl], out[sl], fa[sl].astype(np.float32)


def seam_pass(gdir, out=None, quality=90, reach=2.5, feather=0.3, log=print):
    gdir = Path(gdir)
    out = Path(out) if out else gdir
    if out == gdir and not (gdir / "raw").is_dir():
        raise SystemExit("atlas_seams: in place needs the lossless raw/ tiles (Atlas.run in TOP mode); use --out")
    t0 = time.time()
    man = json.loads((gdir / "ground.json").read_text())
    T = Tiles(gdir, man)
    if out != gdir:
        out.mkdir(parents=True, exist_ok=True)
        for f in gdir.iterdir():
            if f.name in ("tiles", "raw", "ground.json"):
                continue
            dst = out / f.name
            if f.is_dir():
                shutil.copytree(f, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(f, dst)
    (out / "tiles").mkdir(parents=True, exist_ok=True)
    stats = []
    new = []
    provs = []
    n_fill = 0.0
    # order tiles spatially so the neighbour cache hits
    order = sorted(man["tiles"], key=lambda t: (t["bounds"][1], t["bounds"][0]))
    for t in order:
        im = T.get(t["id"])
        if im is None:
            continue
        corr = level_tile(T, t, reach)
        fill, frgba, fa = fill_and_feather(T, t, feather)
        src = im.astype(np.float32)
        src[fill] = frgba[fill]
        rgb = src[..., :3] * np.exp(corr)
        a = src[..., 3] * fa
        a8 = np.round(a).astype(np.uint8)
        rgb8 = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
        rgb8[a8 == 0] = 0
        if t.get("provenance"):
            pp = gdir / t["provenance"]
            prov = np.asarray(Image.open(pp)).copy() if pp.exists() else np.where(im[..., 3] > 0, 255, 0).astype(np.uint8)
            prov[fill & (a8 > 0)] = 127            # filled specks: predicted (FORMAT.md provenance)
            prov[a8 == 0] = 0
            prov[(a8 > 0) & (prov == 0)] = 255
            pb = io.BytesIO()
            Image.fromarray(prov).save(pb, "PNG", optimize=True)
            provs.append((t["provenance"], pb.getvalue(), t["id"]))
        n_fill += float(fill[gut_sl(t)].sum()) * t["texelSize"] ** 2
        b = io.BytesIO()
        Image.fromarray(np.dstack([rgb8, a8])).save(b, "WEBP", quality=quality, method=4, exact=True, alpha_quality=100)
        new.append((t["id"], b.getvalue()))
        op = im[..., 3] > 229
        stats.append((float(np.abs(corr[op]).mean()) if op.any() else 0.0, float(np.abs(corr).max())))
        if len(new) >= 16:          # write in batches (reads always come from the originals in gdir)
            for tid, data in new:
                atomic_write_bytes(out / f"tiles/{tid}.webp", data)
                _set_bytes(man, tid, len(data))
            new = []
            for rel, data, tid in provs:
                atomic_write_bytes(out / rel, data)
                _set_bytes(man, tid, len(data), "provenanceBytes")
            provs = []
    for tid, data in new:
        atomic_write_bytes(out / f"tiles/{tid}.webp", data)
        _set_bytes(man, tid, len(data))
    for rel, data, tid in provs:
        atomic_write_bytes(out / rel, data)
        _set_bytes(man, tid, len(data), "provenanceBytes")
    man["seams"] = {"source": "pipeline/lite/atlas_seams.py", "reach_m": reach, "feather_m": feather, "filled_holes_max_m2": 0.5}
    atomic_write_json(out / "ground.json", man)
    raw = gdir / "raw"
    if raw.is_dir() and out == gdir:
        shutil.rmtree(raw)
    s = np.array(stats) if stats else np.zeros((1, 2))
    info = {"tiles": len(stats), "filled_m2": round(n_fill, 1), "mean_abs_log_corr": round(float(s[:, 0].mean()), 4),
            "max_abs_log_corr": round(float(s[:, 1].max()), 4), "seconds": round(time.time() - t0, 1)}
    log(f"seam pass: {info}")
    return info


def gut_sl(t):
    g = t["gutter"]
    return (slice(g, -g), slice(g, -g))


def _set_bytes(man, tid, n, key="bytes"):
    for t in man["tiles"]:
        if t["id"] == tid:
            t[key] = n
            return


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ground", required=True, type=Path)
    ap.add_argument("--out", type=Path, help="write the levelled atlas here (default: in place)")
    ap.add_argument("--reach", type=float, default=2.5)
    ap.add_argument("--feather", type=float, default=0.3)
    ap.add_argument("--quality", type=int, default=90)
    a = ap.parse_args(argv)
    seam_pass(a.ground, a.out, a.quality, a.reach, a.feather)


if __name__ == "__main__":
    main()
