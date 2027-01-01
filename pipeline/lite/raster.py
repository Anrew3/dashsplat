"""A small vectorised triangle rasteriser (numpy): triangle-id / depth / barycentric buffers for visibility tests,
texture-view selection and validation renders of textured meshes. No GPU, no extra packages.

rasterize(uv, z, F, W, H) takes vertices already projected to pixel coordinates (any lens model: projection is
per vertex, edges are straight in the image, fine for triangles small against the distortion) and returns
tri (H, W) int32 (-1 empty), depth (H, W) float32 (inf empty) and bary (H, W, 2) (weights of vertices 1 and 2).
Pixel (i, j) has its centre at (j + 0.5, i + 0.5). Depth is interpolated linearly in the image (small triangles).
Triangles whose bounding box exceeds `max_box` pixels on a side are split recursively in image space first.
"""
import numpy as np


def _split_big(uv, z, F, max_box):
    """Split triangles larger than max_box px into 4 (midpoints in image space), recursively. Returns new vertex
    arrays and faces with a map back to the original face index."""
    src = np.arange(len(F))
    uv, z = uv.copy(), z.copy()
    for _ in range(8):
        P = uv[F]
        ext = (P.max(1) - P.min(1)).max(1)
        big = ext > max_box
        if not big.any():
            break
        B = F[big]
        n0 = len(uv)
        nb = len(B)
        m01 = (uv[B[:, 0]] + uv[B[:, 1]]) / 2
        m12 = (uv[B[:, 1]] + uv[B[:, 2]]) / 2
        m20 = (uv[B[:, 2]] + uv[B[:, 0]]) / 2
        uv = np.concatenate([uv, m01, m12, m20])
        z = np.concatenate([z, (z[B[:, 0]] + z[B[:, 1]]) / 2, (z[B[:, 1]] + z[B[:, 2]]) / 2, (z[B[:, 2]] + z[B[:, 0]]) / 2])
        a, b, c = n0 + np.arange(nb), n0 + nb + np.arange(nb), n0 + 2 * nb + np.arange(nb)
        new = np.concatenate([np.stack([B[:, 0], a, c], 1), np.stack([a, B[:, 1], b], 1),
                              np.stack([c, b, B[:, 2]], 1), np.stack([a, b, c], 1)])
        F = np.concatenate([F[~big], new])
        src = np.concatenate([src[~big], np.tile(src[big], 4)])
    return uv, z, F, src


def rasterize(uv, z, F, W, H, vvalid=None, near=0.1, max_box=64, chunk_px=6_000_000, want_bary=False):
    uv = np.asarray(uv, np.float64)
    z = np.asarray(z, np.float64)
    F = np.asarray(F, np.int64)
    ok = np.ones(len(F), bool)
    if vvalid is not None:
        ok &= vvalid[F].all(1)
    ok &= (z[F] > near).all(1)
    P = uv[F]
    lo, hi = P.min(1), P.max(1)
    ok &= (hi[:, 0] >= 0) & (lo[:, 0] < W) & (hi[:, 1] >= 0) & (lo[:, 1] < H)
    ext = (hi - lo).max(1)
    ok &= ext < 4 * max(W, H)  # wrapped / behind-camera triangles
    fid = np.nonzero(ok)[0]
    F = F[fid]
    uv2, z2, F, src = _split_big(uv, z, F, max_box)
    src = fid[src]
    P = uv2[F]
    Z = z2[F]
    lo = np.floor(np.maximum(P.min(1) - 0.5, 0)).astype(np.int64)
    hi = np.minimum(np.ceil(P.max(1) - 0.5), [W - 1, H - 1]).astype(np.int64)
    bw, bh = hi[:, 0] - lo[:, 0] + 1, hi[:, 1] - lo[:, 1] + 1
    good = (bw > 0) & (bh > 0)
    best = np.full(W * H, np.inf)
    tri = np.full(W * H, -1, np.int64)
    bary = np.zeros((W * H, 2), np.float32) if want_bary else None
    # bucket by box size (next power of two) so each batch is a dense (n, bh, bw) block
    kw = np.ceil(np.log2(np.maximum(bw, 1))).astype(int)
    kh = np.ceil(np.log2(np.maximum(bh, 1))).astype(int)
    for a in np.unique(kw[good]):
        for b in np.unique(kh[good & (kw == a)]):
            sel = np.nonzero(good & (kw == a) & (kh == b))[0]
            gw, gh = 1 << a, 1 << b
            step = max(1, chunk_px // (gw * gh))
            jj, ii = np.meshgrid(np.arange(gw), np.arange(gh))
            for s0 in range(0, len(sel), step):
                q = sel[s0:s0 + step]
                px = lo[q, 0, None, None] + jj[None] + 0.5
                py = lo[q, 1, None, None] + ii[None] + 0.5
                x0, y0 = P[q, 0, 0, None, None], P[q, 0, 1, None, None]
                x1, y1 = P[q, 1, 0, None, None], P[q, 1, 1, None, None]
                x2, y2 = P[q, 2, 0, None, None], P[q, 2, 1, None, None]
                den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
                den = np.where(np.abs(den) < 1e-12, 1e-12, den)
                w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / den
                w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / den
                w2 = 1 - w0 - w1
                ins = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
                ins &= (px < lo[q, 0, None, None] + bw[q, None, None]) & (py < lo[q, 1, None, None] + bh[q, None, None])
                if not ins.any():
                    continue
                n_, i_, j_ = np.nonzero(ins)
                pix = (lo[q[n_], 1] + i_) * W + lo[q[n_], 0] + j_
                d = w0[n_, i_, j_] * Z[q[n_], 0] + w1[n_, i_, j_] * Z[q[n_], 1] + w2[n_, i_, j_] * Z[q[n_], 2]
                o = np.lexsort((d, pix))
                pix, d, n_s = pix[o], d[o], n_[o]
                first = np.ones(len(pix), bool)
                first[1:] = pix[1:] != pix[:-1]
                pix, d = pix[first], d[first]
                win = d < best[pix]
                pix, d = pix[win], d[win]
                best[pix] = d
                nn = n_s[first][win]
                tri[pix] = src[q[nn]]
                if want_bary:
                    ii_, jj_ = i_[o][first][win], j_[o][first][win]
                    bary[pix, 0] = w1[nn, ii_, jj_]
                    bary[pix, 1] = w2[nn, ii_, jj_]
    out = (tri.reshape(H, W).astype(np.int32), best.reshape(H, W).astype(np.float32))
    if want_bary:
        # barycentrics refer to the split triangle; recompute against the original face for texture lookups
        out = out + (bary.reshape(H, W, 2),)
    return out


def bary_original(uv, F, tri, H, W):
    """Barycentric weights (of vertices 1 and 2) of each pixel centre in its original triangle (from `tri`)."""
    i, j = np.nonzero(tri >= 0)
    f = F[tri[i, j]]
    P = uv[f]
    px, py = j + 0.5, i + 0.5
    x0, y0, x1, y1, x2, y2 = P[:, 0, 0], P[:, 0, 1], P[:, 1, 0], P[:, 1, 1], P[:, 2, 0], P[:, 2, 1]
    den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / den
    w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / den
    return i, j, f, np.clip(w0, 0, 1), np.clip(w1, 0, 1), np.clip(1 - w0 - w1, 0, 1)
