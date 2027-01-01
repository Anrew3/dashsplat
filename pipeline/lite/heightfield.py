"""Ground as real 3D: a 5 cm height field near the drive path fused from per-keyframe depth, with curbs.

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pipeline.lite.heightfield --root $RS --t0 20 --t1 30 \
        --out $RS/work-texture [--depth $RS/depth] [--preview pipeline/lite/report/x.png]

Inputs: calib/rig.json, poses/ego.npz, depth/keyframes.json, depth/<cam>/<n>.npy (z-depth, 724x469; --depth picks
another directory with the same contract, e.g. pipeline/lite/splat_depth.py's), masks/semantic (N1), masks/dyn.

Output <out>/heightfield.npz: `origin` (x, y of cell [0, 0]'s corner), `cell` (m), `h` float32 [rows, cols] (NaN =
unknown; rows run north), `n` (samples), `spread` (median absolute deviation of the samples, m), `label` (majority
of road 0 / sidewalk 1 / terrain 9, 255 unknown), `filled` (bool: small hole filled, not measured), `dpath` (distance
to the drive path). <out>/curbs.json: curb polylines (format "dashsplat-curbs" v1, see TEXTURE.md).

Method
1. Every depth pixel (stride --stride) labelled road / sidewalk / terrain, not a mover (dyn mask dilated 2 cells),
   with z < --max-range, is lifted with the keyframe's pose; points within --radius of the path go into 5 cm
   cells. Processed in path windows (--window m, views whose camera is within --window/2 + --max-range of it), so
   memory stays bounded on long drives. Per cell: median height, MAD spread, label votes.
2. Clean-up: cells with fewer than --min-n samples or a spread above 10 cm are dropped; holes up to --fill-m wide
   are filled by label-aware normalised convolution (marked `filled`); a 3x3 median removes speckle; heights are
   then smoothed with a Gaussian *within each label* (normalised convolution per label; sigma 0.6 m on the road,
   whose per-keyframe depth ripples of ~1 cm would otherwise shift the draped photo at grazing angles, 0.2 m on
   sidewalk and terrain), so steps at road / sidewalk / terrain boundaries stay sharp.
3. Curbs: every road cell next to a sidewalk / terrain cell is a boundary sample; its direction is the gradient of
   the smoothed non-road indicator. The step is median(height 15-45 cm into the non-road side) - median(height
   15-45 cm into the road side). Samples with a step of 8-25 cm (--curb-min/--curb-max) are curb candidates. They
   are grouped by side of the path and by path arclength (gap <= 1.5 m, lateral jump <= 0.6 m), each group is
   resampled at 0.5 m along the path (median x, y, road and top heights), and groups shorter than 2 m are
   dropped. The height field is then made crisp: cells within 12 cm of a curb line on the road side get the road
   height, on the other side the top height.
"""
import argparse, json, math, sys, time
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common import rig as crig  # noqa: E402
from pipeline.lite.common import GRID, atomic_write_json, save_small_png  # noqa: E402

CAMS = ["front", "back", "left_pillar", "right_pillar", "left_repeater", "right_repeater"]
GROUND = (0, 1, 9)


def path_samples(traj, t0, t1, step=0.25):
    ts = np.arange(t0, t1 + 1e-9, 0.02)
    P = traj.T_world_ego(ts)[:, :3, 3]
    keep = [0]
    for i in range(1, len(P)):
        if np.hypot(*(P[i, :2] - P[keep[-1], :2])) >= step:
            keep.append(i)
    P = P[keep]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))])
    return P, s, ts[keep]


class Path2D:
    """Drive path with arclength and signed lateral offset (left of travel > 0) for any xy."""

    def __init__(self, P, s):
        self.P, self.s = P[:, :2], s
        self.tree = cKDTree(self.P)
        d = np.gradient(self.P, axis=0)
        self.dir = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)

    def project(self, xy):
        dist, i = self.tree.query(xy)
        rel = xy - self.P[i]
        along = (rel * self.dir[i]).sum(-1)
        lat = self.dir[i, 0] * rel[..., 1] - self.dir[i, 1] * rel[..., 0]
        return self.s[i] + along, lat, dist


def list_views(root, cams, t0, t1, depth_dir):
    kf = json.loads((root / "depth/keyframes.json").read_text())["frames"]
    out = []
    for c in cams:
        for e in kf.get(c, []):
            if not (t0 <= e["t"] <= t1):
                continue
            n = e["n"]
            if (depth_dir / c / f"{n:06d}.npy").exists() and (root / f"masks/semantic/{c}/{n:06d}.png").exists():
                out.append((c, n, float(e["t"])))
    return out


def grid_rays(cam):
    W, H = GRID
    j, i = np.meshgrid(np.arange(W), np.arange(H))
    uv = np.stack([(j + 0.5) * cam.width / W, (i + 0.5) * cam.height / H], -1)
    r = cam.unproject(uv.reshape(-1, 2)).reshape(H, W, 3)
    ok = np.isfinite(r).all(-1) & (r[..., 2] > 0.05)
    return np.where(ok[..., None], r / np.where(ok, r[..., 2], 1)[..., None], 0), ok


def lift_view(root, rig, traj, depth_dir, c, n, t, rays, stride, max_range):
    """-> world points (M,3) float64 and labels (M,) for the ground pixels of one keyframe."""
    lab = cv2.imread(str(root / f"masks/semantic/{c}/{n:06d}.png"), cv2.IMREAD_UNCHANGED)
    z = np.load(depth_dir / c / f"{n:06d}.npy").astype(np.float32)
    ok = np.isin(lab, GROUND) & (z > 0.3) & (z < max_range) & rays[1]
    dp = root / f"masks/dyn/{c}/{n:06d}.png"
    if dp.exists():
        dyn = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED) > 0
        ok &= ~(cv2.dilate(dyn.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    sl = (slice(stride // 2, None, stride), slice(stride // 2, None, stride))
    ok = ok[sl]
    Xc = rays[0][sl][ok] * z[sl][ok][:, None]
    T = crig.T_world_cam(rig[c], t, trajectory=traj)
    return Xc @ T[:3, :3].T + T[:3, 3], lab[sl][ok]


def cell_stats(keys, z, lab):
    """Per unique key: median z, MAD, count, label votes (road, sidewalk, terrain)."""
    o = np.lexsort((z, keys))
    k, z, lab = keys[o], z[o], lab[o]
    uk, start, cnt = np.unique(k, return_index=True, return_counts=True)
    med = z[start + cnt // 2]
    dev = np.abs(z - np.repeat(med, cnt))
    o2 = np.lexsort((dev, np.repeat(np.arange(len(uk)), cnt)))
    mad = dev[o2][start + cnt // 2]
    votes = np.stack([np.add.reduceat((lab == g).astype(np.int32), start) for g in GROUND], 1)
    return uk, med, mad, cnt, votes


def fuse(root, depth_dir, t0, t1, cams, cell=0.05, radius=20.0, max_range=20.0, stride=2, window=40.0, log=print):
    rig = crig.load_rig(root / "calib/rig.json")
    traj = crig.Trajectory(root / "poses/ego.npz")
    cams = [c for c in cams if c in rig]
    P, s, _ = path_samples(traj, t0, t1)
    path = Path2D(P, s)
    views = list_views(root, cams, t0, t1, depth_dir)
    rays = {c: grid_rays(rig[c]) for c in cams}
    Vc = np.array([crig.T_world_cam(rig[c], t, trajectory=traj)[:3, 3] for c, n, t in views])
    vs, _, _ = path.project(Vc[:, :2])
    lo = P[:, :2].min(0) - radius - 1
    hi = P[:, :2].max(0) + radius + 1
    origin = np.floor(lo / cell) * cell
    cols, rows = (np.ceil((hi - origin) / cell)).astype(int)
    H = np.full((rows, cols), np.nan, np.float32)
    N = np.zeros((rows, cols), np.int32)
    MAD = np.full((rows, cols), np.nan, np.float32)
    VOT = np.zeros((rows, cols, 3), np.int32)
    log(f"{len(views)} views, path {s[-1]:.0f} m, grid {cols}x{rows} at {cell * 100:.0f} cm")
    T0 = time.time()
    n_pts = 0
    for w0 in np.arange(0, s[-1] + 1e-6, window):
        w1 = w0 + window
        sel = [k for k in range(len(views)) if w0 - max_range - 2 <= vs[k] <= w1 + max_range + 2]
        pts, labs = [], []
        for k in sel:
            c, n, t = views[k]
            X, L = lift_view(root, rig, traj, depth_dir, c, n, t, rays[c], stride, max_range)
            sa, lat, dist = path.project(X[:, :2])
            m = (dist <= radius) & (sa >= w0) & (sa < w1 if w1 < s[-1] else sa <= s[-1] + radius)
            pts.append(X[m])
            labs.append(L[m])
        if not pts:
            continue
        X = np.concatenate(pts)
        L = np.concatenate(labs)
        n_pts += len(X)
        ij = np.floor((X[:, :2] - origin) / cell).astype(np.int64)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < cols) & (ij[:, 1] >= 0) & (ij[:, 1] < rows)
        ij, X, L = ij[ok], X[ok], L[ok]
        keys = ij[:, 1] * cols + ij[:, 0]
        uk, med, mad, cnt, votes = cell_stats(keys, X[:, 2].astype(np.float32), L)
        r_, c_ = uk // cols, uk % cols
        H[r_, c_], MAD[r_, c_], N[r_, c_], VOT[r_, c_] = med, mad, cnt, votes
        log(f"  window {w0:.0f}-{w1:.0f} m: {len(sel)} views, {len(X) / 1e6:.1f} M points, "
            f"{len(uk)} cells, {time.time() - T0:.0f} s")
    gy, gx = np.mgrid[:rows, :cols]
    cxy = np.stack([origin[0] + (gx + 0.5) * cell, origin[1] + (gy + 0.5) * cell], -1).reshape(-1, 2)
    _, _, dpath = path.project(cxy)
    label = np.where(VOT.sum(-1) > 0, np.array(GROUND, np.uint8)[VOT.argmax(-1)], 255).astype(np.uint8)
    return dict(origin=origin, cell=cell, h=H, n=N, spread=MAD, label=label, votes=VOT,
                dpath=dpath.reshape(rows, cols).astype(np.float32), path=path, n_points=n_pts,
                seconds=time.time() - T0, views=len(views))


def norm_conv(h, w, sigma):
    num = ndimage.gaussian_filter(np.where(w > 0, h * w, 0), sigma)
    den = ndimage.gaussian_filter(w.astype(np.float32), sigma)
    return num / np.maximum(den, 1e-9), den


def clean(F, min_n=4, max_spread=0.10, fill_m=0.5, smooth_m=None):
    smooth_m = smooth_m or {0: 0.6, 1: 0.2, 9: 0.2}
    h, cell = F["h"].copy(), F["cell"]
    ok = np.isfinite(h) & (F["n"] >= min_n) & (F["spread"] <= max_spread)
    lab = np.where(ok, F["label"], 255)
    h = np.where(ok, h, np.nan)
    # speckle: 3x3 median of the measured cells
    st = np.stack([np.roll(np.roll(h, dy, 0), dx, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    with np.errstate(all="ignore"):
        hm = np.nanmedian(st, 0)
    del st
    h = np.where(ok, hm, np.nan)
    # small holes: label by nearest measured cell, heights by normalised convolution of the same label
    r = max(1, int(round(fill_m / cell / 2)))
    known = ok.copy()
    closed = ndimage.binary_closing(known, structure=np.ones((2 * r + 1, 2 * r + 1)), iterations=1)
    holes = closed & ~known
    _, (iy, ix) = ndimage.distance_transform_edt(~known, return_indices=True)
    lab_f = np.where(known, lab, lab[iy, ix])
    out = np.where(known, h, np.nan).astype(np.float32)
    for g in GROUND:
        sig = smooth_m[g] / cell
        m = (lab_f == g) & (known | holes)
        if not m.any():
            continue
        w = (known & (lab_f == g)).astype(np.float32)
        hs, den = norm_conv(np.nan_to_num(h), w, sig)
        hf, denf = norm_conv(np.nan_to_num(h), w, 3 * sig)
        val = np.where(den > 0.05, hs, np.where(denf > 1e-3, hf, np.nan))
        out = np.where(m, val, out)
    filled = holes & np.isfinite(out)
    lab_f = np.where(np.isfinite(out), lab_f, 255).astype(np.uint8)
    return out, lab_f, filled


def detect_curbs(h, lab, F, curb_min=0.08, curb_max=0.25, near=0.15, far=0.45, min_len=2.0, gap_m=3.0):
    cell, origin, path = F["cell"], F["origin"], F["path"]
    road = lab == 0
    other = np.isin(lab, (1, 9))
    ind = ndimage.gaussian_filter(other.astype(np.float32) - road.astype(np.float32), 2.0)
    gy, gx = np.gradient(ind)
    bnd = road & ndimage.binary_dilation(other, np.ones((3, 3))) & np.isfinite(h)
    ys, xs = np.nonzero(bnd)
    g = np.stack([gx[ys, xs], gy[ys, xs]], 1)
    gn = np.linalg.norm(g, axis=1)
    keep = gn > 1e-3
    ys, xs, g = ys[keep], xs[keep], g[keep] / gn[keep, None]
    offs = np.arange(near, far + 1e-6, cell) / cell

    def sample(sign):
        px = xs[:, None] + sign * g[:, :1] * offs[None]
        py = ys[:, None] + sign * g[:, 1:] * offs[None]
        pi, pj = np.clip(np.round(py).astype(int), 0, h.shape[0] - 1), np.clip(np.round(px).astype(int), 0, h.shape[1] - 1)
        v = h[pi, pj]
        lb = lab[pi, pj]
        good = (lb == 0) if sign < 0 else np.isin(lb, (1, 9))
        v = np.where(good, v, np.nan)
        with np.errstate(all="ignore"):
            return np.nanmedian(v, 1), np.isfinite(v).sum(1), (lb == 1).sum(1) / np.maximum(good.sum(1), 1)

    h_road, n_r, _ = sample(-1)
    h_top, n_t, sw_share = sample(+1)
    step = h_top - h_road
    ok = (n_r >= 3) & (n_t >= 3) & np.isfinite(step)
    xy = np.stack([origin[0] + (xs + 0.5) * cell, origin[1] + (ys + 0.5) * cell], 1)
    stats = dict(boundary_samples=int(ok.sum()),
                 step_hist={f"{a:.2f}..{b:.2f}": int(((step >= a) & (step < b) & ok).sum())
                            for a, b in [(-1, -0.05), (-0.05, 0.03), (0.03, 0.08), (0.08, 0.25), (0.25, 1)]})
    cur = ok & (step >= curb_min) & (step <= curb_max)
    sa, lat, _ = path.project(xy[cur])
    xy, hr, ht, gdir, sws = xy[cur], h_road[cur], h_top[cur], g[cur], sw_share[cur]
    lines = []
    for side in (1, -1):
        m = np.sign(lat) == side
        if m.sum() < 5:
            continue
        o = np.argsort(sa[m])
        S, LAT, XY, HR, HT, G, SW = sa[m][o], lat[m][o], xy[m][o], hr[m][o], ht[m][o], gdir[m][o], sws[m][o]
        # runs: samples linked when within gap_m along the path and 0.35 m across it (connected components)
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        Q = np.stack([S * (0.35 / gap_m), LAT], 1)
        pr = cKDTree(Q).query_pairs(0.35, output_type="ndarray")
        gid_n, grp = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(S),) * 2),
                                          directed=False)
        gid = gid_n - 1
        for gi in range(gid + 1):
            q = grp == gi
            if q.sum() < 8 or S[q].max() - S[q].min() < min_len:
                continue
            bins = np.floor((S[q] - S[q].min()) / 0.5).astype(int)
            pts = []
            for b in np.unique(bins):
                bb = bins == b
                if bb.sum() < 2:
                    continue
                pts.append([*np.median(XY[q][bb], 0), float(np.median(HR[q][bb])), float(np.median(HT[q][bb])),
                            *np.median(G[q][bb], 0)])
            if len(pts) < 4:
                continue
            pts = np.array(pts)
            # bins are noisy by a few cm across the curb: smooth along the line (Gaussian over 1 m position, 1.5 m height)
            pts[:, :2] = ndimage.gaussian_filter1d(pts[:, :2], 2.0, axis=0, mode="nearest")
            pts[:, 2:4] = ndimage.gaussian_filter1d(pts[:, 2:4], 3.0, axis=0, mode="nearest")
            tt = np.gradient(pts[:, :2], axis=0)
            tt /= np.maximum(np.linalg.norm(tt, axis=1, keepdims=True), 1e-9)
            nn = np.stack([-tt[:, 1], tt[:, 0]], 1)
            nn *= np.sign((nn * pts[:, 4:6]).sum(1, keepdims=True) + 1e-9)
            pts[:, 4:6] = nn
            share = float(np.mean(SW[q]))
            lines.append(dict(side="left" if side > 0 else "right", s0=float(S[q].min()), s1=float(S[q].max()),
                              points=pts[:, :2], h_road=pts[:, 2], h_top=pts[:, 3], toward_top=pts[:, 4:6],
                              n=int(q.sum()), sidewalk_share=share, curb=share >= 0.3))
    stats["curb_samples"] = int(cur.sum())
    return lines, stats


def sharpen(h, lines, F, band=0.12):
    """Cells within `band` of a curb line take the road height on the road side and the top height on the other."""
    cell, origin = F["cell"], F["origin"]
    h = h.copy()
    for L in lines:
        P = L["points"]
        for k in range(len(P) - 1):
            a, b = P[k], P[k + 1]
            lo = np.floor((np.minimum(a, b) - band - origin) / cell).astype(int)
            hi = np.ceil((np.maximum(a, b) + band - origin) / cell).astype(int)
            lo = np.maximum(lo, 0)
            hi = np.minimum(hi, [h.shape[1], h.shape[0]])
            if (hi <= lo).any():
                continue
            yy, xx = np.mgrid[lo[1]:hi[1], lo[0]:hi[0]]
            q = np.stack([origin[0] + (xx + 0.5) * cell, origin[1] + (yy + 0.5) * cell], -1)
            d = b - a
            tt = np.clip(((q - a) * d).sum(-1) / max((d * d).sum(), 1e-9), 0, 1)
            foot = a + tt[..., None] * d
            off = q - foot
            dist = np.linalg.norm(off, axis=-1)
            nrm = L["toward_top"][k]
            sgn = (off * nrm).sum(-1)
            hr = L["h_road"][k] * (1 - tt) + L["h_road"][k + 1] * tt
            htp = L["h_top"][k] * (1 - tt) + L["h_top"][k + 1] * tt
            m = dist <= band
            sub = h[lo[1]:hi[1], lo[0]:hi[0]]
            sub[m] = np.where(sgn[m] >= 0, htp[m], hr[m])
    return h


def curbs_json(lines):
    out = []
    for i, L in enumerate(lines):
        P = L["points"]
        ch = L["h_top"] - L["h_road"]
        out.append({"id": i, "kind": "road_edge", "curb": bool(L["curb"]), "sidewalk_share": round(L["sidewalk_share"], 2),
                    "side": L["side"], "curb_height": round(float(np.median(ch)), 3),
                    "curb_height_p10_p90": [round(float(x), 3) for x in np.percentile(ch, [10, 90])],
                    "length_m": round(float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()), 2),
                    "points": [[round(float(x), 3), round(float(y), 3), round(float(z), 3)]
                               for (x, y), z in zip(P, L["h_road"])],
                    "top": [round(float(z), 3) for z in L["h_top"]],
                    "toward_top": [[round(float(a), 3), round(float(b), 3)] for a, b in L["toward_top"]],
                    "samples": L["n"]})
    return {"format": "dashsplat-curbs", "version": 1, "lines": out}


def preview_png(F, h, lab, lines, out_png, crop=None, title=""):
    rows, cols = h.shape
    hv = np.clip((np.nan_to_num(h, nan=-9) + 0.15) / 0.45, 0, 1)
    img = cv2.applyColorMap((hv * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    shade = np.gradient(np.nan_to_num(h))[1] * 40
    img = np.clip(img.astype(np.float32) * (1 + np.clip(shade, -0.5, 0.5))[..., None], 0, 255).astype(np.uint8)
    img[~np.isfinite(h)] = 30
    img = img[::-1].copy()
    cell, origin = F["cell"], F["origin"]
    for L in lines:
        P = ((L["points"] - origin) / cell).astype(np.int32)
        P[:, 1] = rows - 1 - P[:, 1]
        cv2.polylines(img, [P.reshape(-1, 1, 2)], False, (255, 255, 255), 3)
        cv2.polylines(img, [P.reshape(-1, 1, 2)], False, (0, 0, 0), 1)
    if crop is not None:
        x0, y0, x1, y1 = crop
        c0, c1 = int((x0 - origin[0]) / cell), int((x1 - origin[0]) / cell)
        r0, r1 = rows - int((y1 - origin[1]) / cell), rows - int((y0 - origin[1]) / cell)
        img = img[max(r0, 0):r1, max(c0, 0):c1]
    if title:
        cv2.putText(img, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    save_small_png(img, out_png, max_kb=390)


def run(root, out, depth_dir=None, t0=0.0, t1=60.0, cams=CAMS, cell=0.05, radius=20.0, max_range=20.0, stride=2,
        min_n=4, curb_min=0.08, curb_max=0.25, log=print):
    root, out = Path(root), Path(out)
    depth_dir = Path(depth_dir) if depth_dir else root / "depth"
    F = fuse(root, depth_dir, t0, t1, cams, cell=cell, radius=radius, max_range=max_range, stride=stride, log=log)
    h, lab, filled = clean(F, min_n=min_n)
    lines, cstats = detect_curbs(h, lab, F, curb_min=curb_min, curb_max=curb_max)
    hs = sharpen(h, lines, F)
    out.mkdir(parents=True, exist_ok=True)
    meas = np.isfinite(F["h"]) & (F["n"] >= min_n)
    road = meas & (F["label"] == 0) & (F["dpath"] < 8)
    stats = dict(views=F["views"], points=int(F["n_points"]), seconds=round(F["seconds"], 1),
                 cells_measured=int(meas.sum()), cells_filled=int(filled.sum()),
                 spread_median_cm=round(float(np.nanmedian(F["spread"][meas])) * 100, 2),
                 spread_road_within_8m_cm=round(float(np.nanmedian(F["spread"][road])) * 100, 2) if road.any() else None,
                 road_roughness_cm=round(float(np.nanstd(h[road] - ndimage.uniform_filter(np.nan_to_num(h), 21)[road])) * 100, 2) if road.any() else None,
                 curbs=len(lines), curb_m=round(sum(float(np.linalg.norm(np.diff(L["points"], axis=0), axis=1).sum()) for L in lines), 1),
                 depth=str(depth_dir), **cstats)
    np.savez_compressed(out / "heightfield.npz", origin=F["origin"], cell=F["cell"], h=hs.astype(np.float32),
                        h_raw=F["h"], n=F["n"], spread=F["spread"], label=lab, filled=filled, dpath=F["dpath"])
    cj = curbs_json(lines)
    cj["stats"] = stats
    atomic_write_json(out / "curbs.json", cj, indent=1)
    log(json.dumps(stats))
    return F, hs, lab, lines, stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--depth", type=Path)
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=60.0)
    ap.add_argument("--cams", default=",".join(CAMS))
    ap.add_argument("--cell", type=float, default=0.05)
    ap.add_argument("--radius", type=float, default=20.0)
    ap.add_argument("--max-range", type=float, default=20.0)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--min-n", type=int, default=4)
    ap.add_argument("--curb-min", type=float, default=0.08)
    ap.add_argument("--curb-max", type=float, default=0.25)
    ap.add_argument("--preview", type=Path)
    ap.add_argument("--crop", help="xmin,ymin,xmax,ymax for --crop-preview")
    ap.add_argument("--crop-preview", type=Path)
    a = ap.parse_args(argv)
    F, hs, lab, lines, stats = run(a.root, a.out, a.depth, a.t0, a.t1, a.cams.split(","), a.cell, a.radius,
                                   a.max_range, a.stride, a.min_n, a.curb_min, a.curb_max)
    if a.preview:
        preview_png(F, hs, lab, lines, a.preview, title=f"height -0.15..0.30 m, {stats['curbs']} curbs")
    if a.crop_preview and a.crop:
        preview_png(F, hs, lab, lines, a.crop_preview, crop=[float(x) for x in a.crop.split(",")])


if __name__ == "__main__":
    main()
