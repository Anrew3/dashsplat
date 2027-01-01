"""V6 de-banding for the photo ground atlas (ipm_atlas.Atlas, inherited by ground3d.HeightAtlas).

Why: with hard-ish per-texel view ownership the road shows a stripe across the lane for every keyframe (~1.1 m apart at
20 m/s): each keyframe has its own auto-exposure, its lens darkens towards the corners and a wet road reflects
differently from every viewpoint, so the strip a keyframe owns has its own tone. Three parts:

1. Frame exposure (`fit_exposure`): per view and colour channel a log gain, plus per lens a radial vignetting polynomial
   (c1 r^2 + c2 r^4, r = distance from the image centre over the half diagonal), by robust least squares over ground
   nodes seen by several views. Road pixels only (label 0, no paint, no movers, not saturated), colours from a blurred
   724x469 copy so a 1 px registration error does not matter, pairs among the 4 best-ranked views per node, Huber
   re-weighting. Gauge: the mean gain of the front-lens frames is 0 (cameras link through shared ground).
2. Blending (`blend_views`): low frequencies (Gaussian, sigma = hf_sigma_m) are averaged over the top-k views with a wide
   weight exp((score - best) / tau_low) x image-border feather x edge ramp, with a soft median step (views whose
   low-frequency log-luminance sits far from the weighted consensus, e.g. glare, lose weight); high frequencies
   (colour minus its low-pass, i.e. paint edges and texture) come from the nearest / sharpest views with the sharp
   weight exp((score - best) / feather) as before, so paint stays as sharp as the single best view.
3. Both are on by default (Atlas(deband=True)); `--no-deband` restores the V5 result.
"""
import math
import time

import cv2
import numpy as np
from scipy import sparse

from pipeline.lite.common import GRID, lens_artefacts


def radius2(uv, cam):
    """Squared normalised radius (1 at the image corner) of pixel positions uv (..., 2)."""
    cx, cy = cam.width / 2, cam.height / 2
    return (((uv[..., 0] - cx) / cx) ** 2 + ((uv[..., 1] - cy) / cy) ** 2) / 2


def view_gain(atlas, v, uv, cam):
    """Per-texel multiplicative gain (N, N, 3) of view v: frame exposure x vignetting correction."""
    g = np.exp(atlas.fgain.get((v.cam, v.n), np.zeros(3, np.float32)))[None, None, :]
    r2 = radius2(uv, cam)
    c = atlas.vig[v.cam]
    return (g * atlas.gain[v.cam][None, None, :] * np.exp(c[:, 0] * r2[..., None] + c[:, 1] * r2[..., None] ** 2)).astype(np.float32)


# ----------------------------------------------------------------------------- exposure fit
def _calib_loader(atlas):
    from pipeline.lite.ipm_atlas import Cache, _imread

    def load(key):
        cam, n = key
        lab = _imread(atlas.root / f"masks/semantic/{cam}/{n:06d}.png")
        ok = lab == 0
        dp = atlas.root / f"masks/dyn/{cam}/{n:06d}.png"
        if dp.exists():
            ok &= _imread(dp) == 0
        lb = lens_artefacts(atlas.root, cam, n)   # V14
        if lb is not None:
            ok &= ~lb
        pm = atlas.paintm((cam, n))
        if pm is not None:
            ok &= cv2.dilate((pm > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0
        ok = cv2.erode(ok.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        im = atlas.img_small(key).astype(np.float32)
        im = cv2.GaussianBlur(im, (0, 0), 1.5)
        return ok, im
    return Cache(load, 120)


def fit_exposure(atlas, tiles, every=2, node_step=2, min_ppm=6.0, topk=4, lam=0.02, iters=4, huber=0.04, vignette=True):
    """Fit atlas.fgain (per view) and atlas.vig (per lens). Returns a stats dict."""
    t_start = time.time()
    cl = _calib_loader(atlas)
    rows_i, rows_j, r2i, r2j, dd = [], [], [], [], []

    def tile_pairs(tile):
        tx, ty, fine, _ = tile
        out = []
        p, N, K, Xw, h = atlas.tile_geom(tx, ty, 0.04)
        cs = atlas.coarse_scores(Xw, h, atlas.candidates(Xw), select="score")
        if len(cs) < 2:
            return out
        ids, S, C, R2 = [], [], [], []
        for i, uv, s, z in cs:
            v = atlas.views[i]
            cam = atlas.rig[v.cam]
            s = np.where(s >= atlas.good_thr(v.cam, min_ppm), s, -np.inf)
            if not np.isfinite(s).any():
                continue
            road, im = cl((v.cam, v.n))
            g = uv * np.array([GRID[0] / cam.width, GRID[1] / cam.height]) - 0.5
            gx, gy = g[..., 0].astype(np.float32), g[..., 1].astype(np.float32)
            col = cv2.remap(im, gx, gy, cv2.INTER_LINEAR) * atlas.gain[v.cam]
            rd = cv2.remap(road.astype(np.uint8), gx, gy, cv2.INTER_NEAREST) > 0
            ok = np.isfinite(s) & rd & atlas.sample_valid(v, uv, z)
            ok &= (col.min(-1) > 12) & (col.max(-1) < 242)
            S.append(np.where(ok, s, -np.inf))
            ids.append(i)
            C.append(np.log(np.maximum(col, 1.0)))
            R2.append(radius2(uv, cam))
        if len(ids) < 2:
            return out
        S, C, R2, ids = np.stack(S), np.stack(C), np.stack(R2), np.array(ids)
        order = np.argsort(-S, axis=0)[:topk]
        top_s = np.take_along_axis(S, order, 0)
        sub = (slice(None), slice(None, None, node_step), slice(None, None, node_step))
        order, top_s = order[sub], top_s[sub]
        jj, ii = np.meshgrid(np.arange(order.shape[2]) * node_step, np.arange(order.shape[1]) * node_step)
        for a, b in ((0, 1), (0, 2), (0, 3), (1, 2)):
            if b >= order.shape[0]:
                continue
            m = np.isfinite(top_s[a]) & np.isfinite(top_s[b])
            if not m.any():
                continue
            va, vb = order[a][m], order[b][m]
            y, x = ii[m], jj[m]
            out.append((ids[va], ids[vb], R2[va, y, x], R2[vb, y, x], C[vb, y, x] - C[va, y, x]))  # log x_j - log x_i
        return out

    # serial on purpose (like calibrate_exposure): the warm image cache along the path is what makes this fast
    for res in map(tile_pairs, tiles[::every]):
        for a_, b_, ra, rb, d_ in res:
            rows_i.append(a_)
            rows_j.append(b_)
            r2i.append(ra)
            r2j.append(rb)
            dd.append(d_)
    if not dd:
        atlas.log("exposure fit: no overlaps")
        return {}
    I, J = np.concatenate(rows_i), np.concatenate(rows_j)
    R_i, R_j, D = np.concatenate(r2i), np.concatenate(r2j), np.concatenate(dd)
    keep = I != J
    I, J, R_i, R_j, D = I[keep], J[keep], R_i[keep], R_j[keep], D[keep]
    used = np.unique(np.concatenate([I, J]))
    col_of = {int(v): k for k, v in enumerate(used)}
    nv = len(used)
    cams = list(atlas.vig)
    cam_of_view = [atlas.views[int(v)].cam for v in used]
    vig_col = {c: nv + 2 * k for k, c in enumerate(cams)}
    n_unk = nv + 2 * len(cams)
    ii_ = np.array([col_of[int(v)] for v in I])
    jj_ = np.array([col_of[int(v)] for v in J])
    ci = np.array([vig_col[atlas.views[int(v)].cam] for v in I])
    cj = np.array([vig_col[atlas.views[int(v)].cam] for v in J])
    m = len(D)
    r = np.arange(m)
    # G_i - G_j + V_i(r_i) - V_j(r_j) = log x_j - log x_i
    A = sparse.coo_matrix((np.concatenate([np.ones(m), -np.ones(m), R_i, R_i ** 2, -R_j, -R_j ** 2]),
                           (np.tile(r, 6), np.concatenate([ii_, jj_, ci, ci + 1, cj, cj + 1]))), shape=(m, n_unk)).tocsr()
    # gauge: the mean frame gain of every lens is 0 (the per-lens gains from calibrate_exposure carry the cross-lens
    # colour match, the frame fit only the exposure differences between frames of one lens), ridge on everything
    gauge = np.zeros((n_unk, n_unk))
    for c in cams:
        sel = [k for k, cc in enumerate(cam_of_view) if cc == c]
        if sel:
            a_ = np.zeros(n_unk)
            a_[sel] = 1.0 / len(sel)
            gauge += 1e4 * np.outer(a_, a_)
    ridge = np.concatenate([np.full(nv, lam), np.full(2 * len(cams), 0.5 * lam)])
    if not vignette:
        ridge[nv:] = 1e7
    G = np.zeros((3, n_unk))
    resid0 = resid1 = None
    for ch in range(3):
        y = D[:, ch]
        w = np.ones(m)
        x = np.zeros(n_unk)
        for _ in range(iters):
            Aw = sparse.diags(np.sqrt(w)) @ A
            AtA = (Aw.T @ Aw).toarray() + np.diag(ridge * 2.0 * m / max(nv, 1)) + gauge
            Atb = Aw.T @ (np.sqrt(w) * y)
            x = np.linalg.solve(AtA, Atb)
            res = A @ x - y
            w = np.minimum(1.0, huber / np.maximum(np.abs(res), 1e-9))
        G[ch] = x
        if ch == 1:
            resid0 = float(np.median(np.abs(y)))
            resid1 = float(np.median(np.abs(res)))
    # frame gain is a luminance scalar; chroma (wet-road tints differ per view) is only a per-lens constant
    Gf = G[:, :nv].T.copy()
    sc = Gf.mean(1, keepdims=True)
    chroma = Gf - sc
    for c in cams:
        sel = [k for k, cc in enumerate(cam_of_view) if cc == c]
        if sel:
            chroma[sel] = chroma[sel].mean(0)
    Gf = sc + chroma
    for k, v in enumerate(used):
        vw = atlas.views[int(v)]
        atlas.fgain[(vw.cam, vw.n)] = Gf[k].astype(np.float32)
    for c in cams:
        atlas.vig[c] = np.stack([G[:, vig_col[c]], G[:, vig_col[c] + 1]], 1).astype(np.float32)
    # views without overlaps inherit the nearest frame of their lens in time
    for c in cams:
        have = [(v.t, atlas.fgain[(c, v.n)]) for v in atlas.views if v.cam == c and (c, v.n) in atlas.fgain]
        if not have:
            continue
        ts = np.array([h[0] for h in have])
        for v in atlas.views:
            if v.cam == c and (c, v.n) not in atlas.fgain:
                atlas.fgain[(c, v.n)] = have[int(np.argmin(np.abs(ts - v.t)))][1]
    for v in atlas.views:          # a lens with no overlaps at all keeps its per-lens gain only
        atlas.fgain.setdefault((v.cam, v.n), np.zeros(3, np.float32))
    g = np.array([atlas.fgain[(v.cam, v.n)] for v in atlas.views])
    cam_mean = {c: np.round(np.exp(np.mean([atlas.fgain[(v.cam, v.n)] for v in atlas.views if v.cam == c], 0)), 3).tolist() for c in cams
                if any(v.cam == c for v in atlas.views)}
    info = {"pairs": int(m), "views_fit": int(nv), "median_abs_dlog_before": round(resid0, 4), "median_abs_dlog_after": round(resid1, 4),
            "frame_gain_std_log": [round(float(x), 4) for x in g.std(0)],
            "cam_mean_gain": cam_mean,
            "vignetting_c1_c2_per_lens_green": {c: [round(float(x), 3) for x in atlas.vig[c][1]] for c in cams},
            "seconds": round(time.time() - t_start, 1)}
    atlas.log(f"exposure+vignetting fit: {m} pairs, {nv} views, |dlog| {resid0:.3f} -> {resid1:.3f}, "
              f"frame gain std {np.round(g.std(0), 3).tolist()} ({info['seconds']:.0f} s)")
    atlas.fit_info = info
    return info


# ----------------------------------------------------------------------------- blending
def _nblur(x, m, sigma):
    """Normalised Gaussian low-pass of x (N, N, 3) over the valid mask m (N, N) bool."""
    mf = m.astype(np.float32)
    num = cv2.GaussianBlur(x * mf[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(mf, (0, 0), sigma)
    return num / np.maximum(den, 1e-4)[..., None]


def border_feather(uv, cam, frac):
    """0..1 smoothstep of the distance of uv to the image border over frac x width."""
    d = np.minimum(np.minimum(uv[..., 0], cam.width - uv[..., 0]), np.minimum(uv[..., 1], cam.height - uv[..., 1]))
    t = np.clip(d / (frac * cam.width), 0, 1)
    return (t * t * (3 - 2 * t)).astype(np.float32)


def blend_views(items, ts, tau_hi, tau_low, sigma_m, median_scale=0.2, hf_top=0, paint_sharp=False, rank_k=0):
    """items: list of dict(col (N,N,3), m (N,N) bool, s (N,N), ramp (N,N), bf (N,N), i view index[, paint (N,N) or None]).
    hf_top > 0 (V9): high frequencies only from the hf_top best-scored views per texel (no ghosting from misregistered
    lower-ranked views). paint_sharp (V9): on lane paint (the sharp-weighted Vistas paint share, dilated 10 cm) the low
    band takes the sharp weights too: a 10-15 cm line lives largely below the 0.2 m low-pass, so the wide low-band
    blend smeared it (front paint grad 0.78 -> 0.72 in V6); banding_eval ignores paint, the road keeps the wide blend.
    rank_k > 0 (TOP): every weight only from the rank_k best-scored views per texel. The result then depends on the
    texel's own candidates only, not on which views the tile as a whole kept, so neighbouring tiles agree at the border.
    Returns rgb (N,N,3), have (N,N) bool, smax (N,N), owner (N,N) int32 (view index of the sharpest weight), whi (V,N,N)."""
    V = len(items)
    N = items[0]["m"].shape[0]
    S = np.stack([np.where(it["m"], it["s"], -np.inf) for it in items])
    smax = S.max(0)
    have = np.isfinite(smax)
    d = np.where(np.isfinite(S), S - np.where(have, smax, 0)[None], -np.inf)
    ramp = np.stack([it["ramp"] for it in items])
    bf = np.stack([it["bf"] for it in items])
    w_hi = np.exp(d / tau_hi) * ramp
    rank = None
    if (hf_top and V > hf_top) or (rank_k and V > rank_k):
        rank = np.argsort(np.argsort(-np.where(np.isfinite(S), S, -1e9), axis=0), axis=0)
    if hf_top and V > hf_top:
        w_hi = np.where(rank < hf_top, w_hi, 0)
    w_lo = np.exp(d / tau_low) * ramp * np.maximum(bf, 0.02)
    if rank_k and V > rank_k:
        # soft rank cut, continuous in space: full weight 0.15 above the (rank_k + 1)-th best score, none at or below
        Sf = np.where(np.isfinite(S), S, -1e9)
        s_next = -np.partition(-Sf, rank_k, axis=0)[rank_k]
        cut = np.clip((Sf - s_next[None]) / 0.15, 0, 1)
        tie = cut.sum(0) < 0.05          # all the best views tie (a stopped car's identical frames): blend them all
        cut[:, tie] = 1.0
        w_lo = w_lo * cut
        w_hi = w_hi * cut
    owner = np.array([it["i"] for it in items], np.int32)[np.argmax(np.where(np.isfinite(d), np.exp(d / tau_hi) * ramp, 0), 0)]
    sig = max(sigma_m / ts, 1.0)
    lo = np.empty((V, N, N, 3), np.float32)
    hi = np.empty_like(lo)
    for k, it in enumerate(items):
        lo[k] = _nblur(it["col"], it["m"], sig)
        hi[k] = it["col"] - lo[k]
    L = np.log(np.maximum(lo @ np.array([0.299, 0.587, 0.114], np.float32), 1.0))
    w = w_lo.copy()
    for _ in range(2):      # soft median: down-weight views far from the consensus low-pass luminance (glare)
        ref = (w * L).sum(0) / np.maximum(w.sum(0), 1e-12)
        w = w_lo / (1 + ((L - ref[None]) / median_scale) ** 2)
    low = (w[..., None] * lo).sum(0) / np.maximum(w.sum(0), 1e-12)[..., None]
    high = (w_hi[..., None] * hi).sum(0) / np.maximum(w_hi.sum(0), 1e-12)[..., None]
    if paint_sharp:
        pk = [k for k, it in enumerate(items) if it.get("paint") is not None]
        if pk:
            pw = sum(w_hi[k] for k in pk)
            P = sum(w_hi[k] * items[k]["paint"] for k in pk) / np.maximum(pw, 1e-12)
            r = max(1, int(round(0.10 / ts)))
            pm = cv2.dilate((P > 0.3).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
            a = np.clip(cv2.GaussianBlur(pm.astype(np.float32), (0, 0), r / 2), 0, 1)[..., None]
            if a.max() > 0:
                low_s = (w_hi[..., None] * lo).sum(0) / np.maximum(w_hi.sum(0), 1e-12)[..., None]
                low = (1 - a) * low + a * low_s
    return low + high, have, smax, owner, w_hi


class TopKBlend:
    """TOP: blend_views(rank_k=K) without holding every view: views are added one at a time and only the K best-scored
    contributions per texel are kept (plus the best score that did not make it, for the soft rank cut). A tile can then
    take every view that ranks in the top K at any of its nodes (often 50-90 on a curve: the quality score makes each
    view best near where it was taken), instead of the 16 best-scoring ones, which left texels with no valid source
    (holes) and made neighbouring tiles blend different views (steps at the tile borders)."""

    def __init__(self, N, K, ts, sigma_m):
        self.N, self.K, self.ts = N, K, ts
        self.sig = max(sigma_m / ts, 1.0)
        self.S = np.full((K, N, N), -np.inf, np.float32)
        self.lo = np.zeros((K, N, N, 3), np.float32)
        self.hi = np.zeros((K, N, N, 3), np.float32)
        self.ramp = np.zeros((K, N, N), np.float32)
        self.bf = np.zeros((K, N, N), np.float32)
        self.paint = np.full((K, N, N), np.nan, np.float32)
        self.idx = np.full((K, N, N), -1, np.int32)
        self.s_next = np.full((N, N), -np.inf, np.float32)

    def add(self, it):
        s = np.where(it["m"], it["s"], -np.inf).astype(np.float32)
        if not np.isfinite(s).any():
            return
        slot = np.argmin(self.S, 0)
        smin = np.take_along_axis(self.S, slot[None], 0)[0]
        upd = s > smin
        self.s_next = np.maximum(self.s_next, np.where(upd, smin, s))
        if not upd.any():
            return
        lo = _nblur(it["col"], it["m"], self.sig)
        hi = it["col"] - lo
        yy, xx = np.nonzero(upd)
        k = slot[yy, xx]
        self.S[k, yy, xx] = s[yy, xx]
        self.lo[k, yy, xx] = lo[yy, xx]
        self.hi[k, yy, xx] = hi[yy, xx]
        self.ramp[k, yy, xx] = it["ramp"][yy, xx]
        self.bf[k, yy, xx] = it["bf"][yy, xx]
        self.idx[k, yy, xx] = it["i"]
        p = it.get("paint")
        self.paint[k, yy, xx] = np.nan if p is None else p[yy, xx]

    def finish(self, tau_hi, tau_low, median_scale=0.2, hf_top=0, paint_sharp=False):
        """Returns rgb, have, smax, owner (as blend_views) and the paint share (N,N) or None (no view had a mask)."""
        S, ts = self.S, self.ts
        smax = S.max(0)
        have = np.isfinite(smax)
        d = np.where(np.isfinite(S), S - np.where(have, smax, 0)[None], -np.inf)
        w_hi = np.exp(d / tau_hi) * self.ramp
        if hf_top and self.K > hf_top:
            rank = np.argsort(np.argsort(-np.where(np.isfinite(S), S, -1e9), axis=0), axis=0)
            w_hi = np.where(rank < hf_top, w_hi, 0)
        w_lo = np.exp(d / tau_low) * self.ramp * np.maximum(self.bf, 0.02)
        with np.errstate(invalid="ignore"):
            cut = np.clip((S - self.s_next[None]) / 0.15, 0, 1)
        cut = np.where(np.isfinite(S), np.nan_to_num(cut, nan=1.0), 0)
        tie = cut.sum(0) < 0.05
        cut[:, tie] = np.isfinite(S[:, tie])
        w_lo, w_hi = w_lo * cut, w_hi * cut
        owner = np.take_along_axis(self.idx, np.argmax(np.where(np.isfinite(d), np.exp(d / tau_hi) * self.ramp, 0), 0)[None], 0)[0]
        lo, hi = self.lo, self.hi
        L = np.log(np.maximum(lo @ np.array([0.299, 0.587, 0.114], np.float32), 1.0))
        w = w_lo.copy()
        for _ in range(2):
            ref = (w * L).sum(0) / np.maximum(w.sum(0), 1e-12)
            w = w_lo / (1 + ((L - ref[None]) / median_scale) ** 2)
        low = (w[..., None] * lo).sum(0) / np.maximum(w.sum(0), 1e-12)[..., None]
        high = (w_hi[..., None] * hi).sum(0) / np.maximum(w_hi.sum(0), 1e-12)[..., None]
        hasp = np.isfinite(self.paint)
        P = None
        if hasp.any():
            pw = np.where(hasp, w_hi, 0).sum(0)
            P = np.where(hasp, w_hi * np.nan_to_num(self.paint), 0).sum(0) / np.maximum(pw, 1e-12)
            P = np.where(pw > 0, P, 0.0)
            if paint_sharp:
                r = max(1, int(round(0.10 / ts)))
                pm = cv2.dilate((P > 0.3).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
                a = np.clip(cv2.GaussianBlur(pm.astype(np.float32), (0, 0), r / 2), 0, 1)[..., None]
                if a.max() > 0:
                    low_s = (w_hi[..., None] * lo).sum(0) / np.maximum(w_hi.sum(0), 1e-12)[..., None]
                    low = (1 - a) * low + a * low_s
            P = np.where(pw > 0, P, -1.0)        # -1: no weighted view had a paint mask here
        return low + high, have, smax, owner, P
