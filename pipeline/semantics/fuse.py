"""Fuse per-camera semantic labels, metric depth and ego poses into a sparse grid of labelled voxels.

    python -m pipeline.semantics.fuse --root $RS [--voxel 0.25] [--stride 4] [--t0 T --t1 T]

Reads   calib/rig.json, poses/ego.npz, depth/keyframes.json, depth/<cam>/<n>.npy (z-depth),
        masks/semantic/<cam>/<n>.png (N1), masks/dyn/<cam>/<n>.png (optional)
Writes  maps/semantics/voxels.npz (N2) and maps/semantics/fuse.json (parameters and counts).

Two passes over the keyframes. Pass 1 lifts every stride-th pixel to the world and accumulates, per voxel,
distance-weighted class votes, a hit count and the number of views that hit it. Pass 2 casts a sparser set of
rays (carve stride) and counts free-space samples that fall into candidate voxels (voxels with enough hits).
A voxel is kept when hits >= --min-hits and hits / (hits + misses) >= --min-ratio; its label is the vote argmax
and conf the winning share. Sky and movable classes are dropped. See README.md in this folder.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common import rig as crig  # noqa: E402
from pipeline.semantics.common import (NC, DROP, atomic_write_json, save_voxels, load_voxels,  # noqa: E402
                                       compare_voxels, class_rgb, voxel_centres)

B = 1 << 18          # index offset in packed keys: 19 bits per axis, |i|,|j|,|k| < 2^18
M19 = (1 << 19) - 1


def pack(ijk):
    ijk = ijk.astype(np.int64) + B
    return (ijk[:, 0] << 38) | (ijk[:, 1] << 19) | ijk[:, 2]


def unpack(k):
    return np.stack(((k >> 38) - B, ((k >> 19) & M19) - B, (k & M19) - B), -1)


def imread(path, flags=None):
    import cv2
    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED if flags is None else flags)


class CamGrid:
    """Stride-subsampled pixel centres of the depth grid for one camera, with their camera rays."""

    def __init__(self, cam, W, H, stride, min_rz=0.25):
        ii = np.arange(stride // 2, H, stride)
        jj = np.arange(stride // 2, W, stride)
        I, J = np.meshgrid(ii, jj, indexing="ij")
        uv = np.stack(((J + 0.5) * cam.width / W, (I + 0.5) * cam.height / H), -1)
        with np.errstate(invalid="ignore"):
            r = cam.unproject(uv)
            ok = np.all(np.isfinite(r), -1) & (r[..., 2] >= min_rz) & cam.mask_at(uv)
        self.I, self.J = I[ok], J[ok]
        r = r[ok]
        self.f = r / r[:, 2:3]                     # camera point = f * z (z-depth)
        self.L = np.linalg.norm(self.f, axis=1)    # range per unit z-depth
        rows, self.row = np.unique(self.I, return_inverse=True)
        self.row_v = (rows + 0.5) * cam.height / H  # native image row, for the rolling-shutter pose


def list_views(root, cams, t0, t1):
    kf = json.loads((root / "depth/keyframes.json").read_text())
    out = []
    for c in cams:
        for e in kf["frames"].get(c, []):
            tk = e.get("t_key", e["t"])
            if (t0 is None or tk >= t0) and (t1 is None or tk <= t1):
                out.append((float(e["t"]), c, int(e["n"])))
    out.sort()
    return out


def load_view(root, cam, n, grid):
    """(z, label, dyn) at the grid samples; None when depth or labels are missing."""
    pd = root / "depth" / cam / f"{n:06d}.npy"
    ps = root / "masks/semantic" / cam / f"{n:06d}.png"
    if not pd.exists() or not ps.exists():
        return None
    z = np.load(pd)[grid.I, grid.J].astype(np.float32)
    sem = imread(ps)[grid.I, grid.J]
    pdyn = root / "masks/dyn" / cam / f"{n:06d}.png"
    dyn = imread(pdyn)[grid.I, grid.J] > 0 if pdyn.exists() else np.zeros(len(z), bool)
    return z, sem, dyn


def reduce_sum(keys, *vals):
    """Unique keys with summed values (keys need not be sorted)."""
    u, inv = np.unique(keys, return_inverse=True)
    return (u,) + tuple(np.bincount(inv, v, minlength=len(u)) for v in vals)


def march(orig, dirs, nk, step, lo, shape, slot, miss, cand=None, kz=None, batch=1 << 20, rv=None, sigma=None):
    """Add, for every sample k*step (k = 1..nk) along each ray (voxel units), one miss to the candidate it falls
    in. Samples inside the dense window (lo, shape) look their candidate up in `slot` (-1 = none); samples
    outside it (long fisheye rays: range = z / r_z reaches 4x the z-depth cap, plus the camera's offset from the
    ego) are looked up in the sorted candidate keys `cand` (packed ijk; kz = candidate k range [lo, hi)), so a
    candidate far from the ego still gets the misses of every ray that crosses it. Rays are processed in
    batches of about `batch` samples to bound memory.

    Depth-uncertainty weighting (sigma = relative depth sigma per ray, rv = measured range per ray in voxel
    units; None = off): a sample at distance d
    counts min(1, (rv (1 - 2 sigma) - d) / (2 sigma rv)) of a miss, i.e. full weight up to rv (1 - 4 sigma),
    falling to 0 where carving stops (the caller sets nk so it stops at rv (1 - 2 sigma))."""
    cum = np.cumsum(nk)
    start = 0
    while start < len(nk):
        base = cum[start - 1] if start else 0
        stop = max(int(np.searchsorted(cum, base + batch, "right")), start + 1)
        n = nk[start:stop]
        ray = np.repeat(np.arange(start, stop), n)
        kk = (np.arange(len(ray)) - np.repeat(np.cumsum(n) - n, n) + 1).astype(np.float32) * np.float32(step)
        lin = np.zeros(len(ray), np.int64)
        ok = np.ones(len(ray), bool)
        cs = []
        for a in range(3):
            c = np.floor(orig[ray, a] + dirs[ray, a] * kk).astype(np.int64)
            cs.append(c)
            c = c - lo[a]
            ok &= (c >= 0) & (c < shape[a])
            lin = lin * shape[a] + c
        wt = None
        if sigma is not None and rv is not None:
            r, sg = rv[ray], sigma[ray]
            wt = np.where(sg > 0, np.clip((r * (1 - 2 * sg) - kk) / np.maximum(2 * sg * r, 1e-6), 0, 1), 1.0)
        s = slot[lin[ok]]
        sel = s >= 0
        s = s[sel]
        if len(s):
            miss += np.bincount(s, None if wt is None else wt[ok][sel], minlength=len(miss))
        if cand is not None and len(cand):
            out = ~ok
            if kz is not None:
                out &= (cs[2] >= kz[0]) & (cs[2] < kz[1])
            if out.any():
                k = pack(np.stack([c[out] for c in cs], -1))
                pos = np.minimum(np.searchsorted(cand, k), len(cand) - 1)
                eq = cand[pos] == k
                hit = pos[eq]
                if len(hit):
                    miss += np.bincount(hit, None if wt is None else wt[out][eq], minlength=len(miss))
        start = stop


THIN = (5, 6, 7)  # pole, traffic light, traffic sign
GROUND_CLS = (0, 1, 9)  # road, sidewalk, terrain


class Fuser:
    def __init__(self, root, voxel=0.25, stride=4, carve_stride=8, max_depth=60.0, min_rz=0.25,
                 min_hits=3, min_ratio=0.4, thin_factor=0.25, chunk_m=40.0, cams=None, t0=None, t1=None, log=print,
                 depth_rel_sigma=0.0, depth_rel_sigma_ground=None, align_depth=False, align_range=0.2):
        self.root = Path(root)
        self.vs = float(voxel)
        self.stride, self.carve_stride = stride, carve_stride
        self.max_depth, self.min_rz = max_depth, min_rz
        self.min_hits, self.min_ratio = min_hits, min_ratio
        self.thin_factor = thin_factor
        # relative 1-sigma error of the per-view depth: carving stops at range * (1 - 2 sigma), misses fade out
        # over the last 2 sigma before that (0 = trust depth exactly: carve to one voxel short of the range)
        self.sigma = float(depth_rel_sigma)
        # rays that end on road / sidewalk / terrain: lite depth is fitted to the flat ground, so it is much better
        # there than on objects (None = same as depth_rel_sigma)
        self.sigma_ground = self.sigma if depth_rel_sigma_ground is None else float(depth_rel_sigma_ground)
        # per-view depth scale for non-ground pixels (view index -> factor), set by align()
        self.align_depth, self.align_range = bool(align_depth), float(align_range)
        self.scale = {}
        self.chunk_m = chunk_m
        self.log = log
        self.rig = crig.load_rig(self.root / "calib/rig.json")
        self.traj = crig.Trajectory(self.root / "poses/ego.npz", timeline=self.root / "data/drive/timeline.npz")
        self.cams = [c for c in (cams or self.rig) if c in self.rig]
        self.views = list_views(self.root, self.cams, t0, t1)
        if not self.views:
            raise SystemExit("no keyframes selected")
        # anchor: world offset (a voxel multiple) that keeps internal coordinates small
        p0 = self.traj.T_world_ego(self.views[0][0])[:3, 3]
        self.anchor = np.round(p0 / self.vs) * self.vs
        self.grids = {}
        # views: keyframe views selected; views_used: views that contributed points; a view without its depth
        # .npy or its semantic PNG (N1) is skipped and counted in views_missing_depth / views_missing_semantic
        self.stats = dict(views=len(self.views), views_used=0, views_missing_depth=0, views_missing_semantic=0,
                          points=0, carve_samples=0)

    def grid(self, cam, stride):
        key = (cam, stride)
        if key not in self.grids:
            d = next(self.root.glob(f"depth/{cam}/*.npy"), None)
            H, W = np.load(d).shape if d else (469, 724)
            self.grids[key] = CamGrid(self.rig[cam], W, H, stride, self.min_rz)
        return self.grids[key]

    def poses(self, cam, t, g):
        T = crig.T_world_cam(self.rig[cam], t, g.row_v, self.traj)
        T[:, :3, 3] -= self.anchor
        return T

    def chunks(self):
        """Split the time-sorted views into runs of about chunk_m metres of travel."""
        ts = np.array([v[0] for v in self.views])
        p = self.traj.T_world_ego(ts)[:, :3, 3]
        odo = np.concatenate(([0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))))
        cid = np.floor(odo / self.chunk_m).astype(int)
        return [np.nonzero(cid == c)[0] for c in np.unique(cid)], p

    def _load(self, vi, cam, n, g):
        d = load_view(self.root, cam, n, g)
        s = self.scale.get(vi)
        if d is None or s is None or s == 1.0:
            return d
        z, sem, dyn = d
        return np.where(np.isin(sem, GROUND_CLS), z, z * np.float32(s)), sem, dyn

    def align(self, vox, votes, hits, nobs, min_pts=40, n_scales=21):
        """Per-view depth scale of the non-ground pixels against the consensus map. Monocular depth is fitted to
        the flat ground per frame, so ground is consistent while objects drift by a per-frame factor. Consensus =
        voxels hit by >= 3 views whose vote winner is a static non-ground class; for each view the factor in
        exp([-r, r]) (r = align_range) that puts most of its non-ground points into consensus voxels is kept when
        it beats 1.0 by 10 % and 5 points (else 1.0). Sets self.scale; pass 1 is then rerun with it."""
        label = votes.argmax(1)
        cons = np.sort(vox[(nobs >= 3) & (hits >= self.min_hits) & ~np.isin(label, DROP) &
                           ~np.isin(label, GROUND_CLS)])
        if len(cons) < 100:
            return
        scales = np.exp(np.linspace(-self.align_range, self.align_range, n_scales))
        i1 = int(np.argmin(abs(scales - 1)))
        got = []
        for vi, (t, cam, n) in enumerate(self.views):
            g = self.grid(cam, self.stride)
            d = load_view(self.root, cam, n, g)
            if d is None:
                continue
            z, sem, dyn = d
            keep = (z > 0) & (z <= self.max_depth) & (sem != 255) & ~dyn & ~np.isin(sem, GROUND_CLS) & \
                ~np.isin(sem, DROP)
            if keep.sum() < min_pts:
                continue
            T = self.poses(cam, t, g)[g.row[keep]]
            RX = np.einsum("nij,nj->ni", T[:, :3, :3], g.f[keep] * z[keep, None])
            cnt = np.zeros(len(scales))
            for k, sc in enumerate(scales):
                key = pack(np.floor((RX * sc + T[:, :3, 3]) / self.vs).astype(np.int64))
                pos = np.minimum(np.searchsorted(cons, key), len(cons) - 1)
                cnt[k] = np.count_nonzero(cons[pos] == key)
            k = int(np.argmax(cnt))
            if cnt[k] >= max(1.1 * cnt[i1], cnt[i1] + 5) and cnt[k] >= min_pts // 4:
                self.scale[vi] = float(scales[k])
            got.append(self.scale.get(vi, 1.0))
        got = np.array(got)
        self.stats.update(align_views=int(len(got)), align_changed=int((got != 1.0).sum()),
                          align_scale_p10_p50_p90=[round(float(x), 3) for x in np.percentile(got, [10, 50, 90])])

    # -- pass 1 -----------------------------------------------------------------------------------
    def hits(self):
        acc = None          # (key<<5|cls, weight, count)
        nobs = None         # (key, views)
        chunks, _ = self.chunks()
        for idx in (c[i:i + 48] for c in chunks for i in range(0, len(c), 48)):   # merge every 48 views
            kc_l, w_l, n_l, vk_l = [], [], [], []
            for vi in idx:
                t, cam, n = self.views[vi]
                g = self.grid(cam, self.stride)
                d = self._load(vi, cam, n, g)
                if d is None:
                    if not (self.root / "depth" / cam / f"{n:06d}.npy").exists():
                        self.stats["views_missing_depth"] += 1
                    else:
                        self.stats["views_missing_semantic"] += 1
                    continue
                z, sem, dyn = d
                keep = (z > 0) & (z <= self.max_depth) & (sem != 255) & ~dyn
                if not keep.any():
                    continue
                T = self.poses(cam, t, g)[g.row[keep]]
                Xc = g.f[keep] * z[keep, None]
                Xw = np.einsum("nij,nj->ni", T[:, :3, :3], Xc) + T[:, :3, 3]
                k = pack(np.floor(Xw / self.vs).astype(np.int64))
                u, w, c = reduce_sum((k << 5) | sem[keep].astype(np.int64),
                                     1.0 / np.maximum(z[keep], 5.0), np.ones(keep.sum()))
                kc_l.append(u)
                w_l.append(w)
                n_l.append(c)
                vk_l.append(np.unique(u >> 5))
                self.stats["views_used"] += 1
                self.stats["points"] += int(keep.sum())
            if not kc_l:
                continue
            part = reduce_sum(np.concatenate(kc_l), np.concatenate(w_l), np.concatenate(n_l))
            vk = np.concatenate(vk_l)
            pv = reduce_sum(vk, np.ones(len(vk)))
            acc = part if acc is None else reduce_sum(*[np.concatenate(x) for x in zip(acc, part)])
            nobs = pv if nobs is None else reduce_sum(*[np.concatenate(x) for x in zip(nobs, pv)])
        if acc is None:
            raise SystemExit("no depth + semantic keyframes found")
        kc, w, c = acc
        vox, inv = np.unique(kc >> 5, return_inverse=True)
        votes = np.bincount(inv * NC + (kc & 31), w, minlength=len(vox) * NC).reshape(len(vox), NC)
        hits = np.bincount(inv, c, minlength=len(vox))
        assert np.array_equal(nobs[0], vox)
        return vox, votes, hits, nobs[1]

    # -- pass 2 -----------------------------------------------------------------------------------
    def carve(self, cand):
        """Free-space samples landing in each candidate voxel (sorted keys `cand`), scaled to pass-1 density."""
        miss = np.zeros(len(cand), np.float64)
        if not len(cand):
            return miss
        cijk = unpack(cand)
        step = self.vs / 2
        chunks, cpos = self.chunks()
        zlo, zhi = cijk[:, 2].min(), cijk[:, 2].max() + 1
        for idx in chunks:
            for sub in self._split(idx, cpos, cijk, zlo, zhi):
                lo, hi, slot = sub[1]
                for vi in sub[0]:
                    t, cam, n = self.views[vi]
                    g = self.grid(cam, self.carve_stride)
                    d = self._load(vi, cam, n, g)
                    if d is None:
                        continue
                    z, sem, dyn = d
                    rng = z * g.L
                    sig = None
                    if self.sigma > 0 or self.sigma_ground > 0:
                        sig = np.where(np.isin(sem, GROUND_CLS), self.sigma_ground, self.sigma).astype(np.float32)
                        rng = rng * (1 - 2 * sig)
                    nk = np.floor((rng - self.vs) / step).astype(np.int64)
                    keep = (z > 0) & (z <= self.max_depth) & ~dyn & (nk > 0)
                    if not keep.any():
                        continue
                    T = self.poses(cam, t, g)
                    rows = g.row[keep]
                    dirs = np.einsum("nij,nj->ni", T[rows, :3, :3], g.f[keep] / g.L[keep, None])
                    dirs = dirs.astype(np.float32)
                    orig = (T[rows, :3, 3] / self.vs).astype(np.float32)
                    nk = nk[keep]
                    tot = int(nk.sum())
                    rv = None if sig is None else (z[keep] * g.L[keep] / self.vs).astype(np.float32)
                    march(orig, dirs, nk, step / self.vs, lo, hi - lo, slot, miss, cand, (zlo, zhi),
                          rv=rv, sigma=None if sig is None else sig[keep])
                    self.stats["carve_samples"] += tot
        return miss * (step / self.vs) * (self.carve_stride / self.stride) ** 2

    def _split(self, idx, cpos, cijk, zlo, zhi, max_cells=48_000_000):
        """Dense candidate lookup windows around the ego positions of the views in idx (split if too large): the
        fast path for samples within max_depth of the ego; `march` looks samples outside it up sparsely."""
        p = (cpos[idx] - self.anchor) / self.vs
        r = self.max_depth / self.vs + 1
        lo = np.floor(p.min(0) - r).astype(np.int64)
        hi = np.ceil(p.max(0) + r).astype(np.int64) + 1
        lo[2], hi[2] = max(lo[2], zlo), min(hi[2], zhi)
        lo = np.maximum(lo, cijk.min(0))
        hi = np.maximum(np.minimum(hi, cijk.max(0) + 1), lo + 1)
        shape = hi - lo
        if np.prod(shape) > max_cells and len(idx) > 1:
            h = len(idx) // 2
            yield from self._split(idx[:h], cpos, cijk, zlo, zhi, max_cells)
            yield from self._split(idx[h:], cpos, cijk, zlo, zhi, max_cells)
            return
        slot = np.full(int(np.prod(shape)), -1, np.int32)
        q = cijk - lo
        ins = np.all((q >= 0) & (q < shape), axis=1)
        q = q[ins]
        slot[(q[:, 0] * shape[1] + q[:, 1]) * shape[2] + q[:, 2]] = np.nonzero(ins)[0]
        yield idx, (lo, hi, slot)

    def run(self):
        t0 = time.time()
        vox, votes, hits, nobs = self.hits()
        if self.align_depth:
            self.align(vox, votes, hits, nobs)
            self.stats.update(points=0, views_used=0, views_missing_depth=0, views_missing_semantic=0)
            vox, votes, hits, nobs = self.hits()
        t1 = time.time()
        label = votes.argmax(1)
        total = votes.sum(1)
        conf = votes[np.arange(len(vox)), label] / np.maximum(total, 1e-12)
        cand = (hits >= self.min_hits) & ~np.isin(label, DROP)
        miss = np.zeros(len(vox))
        miss[cand] = self.carve(vox[cand])
        t2 = time.time()
        ratio = hits / np.maximum(hits + miss, 1e-12)
        # Poles / lights / signs are thinner than a voxel: rays that pass beside them still cross their voxel and
        # count as misses, so they get a laxer ratio (without it whole poles are carved away).
        need = np.where(np.isin(label, THIN), self.min_ratio * self.thin_factor, self.min_ratio)
        keep = cand & (ratio >= need)
        ijk = unpack(vox[keep])
        base = ijk.min(0) if keep.any() else np.zeros(3, np.int64)
        origin = self.anchor + base * self.vs
        self.stats.update(voxels_hit=int(len(vox)), candidates=int(cand.sum()), carved=int((cand & ~keep).sum()),
                          voxels=int(keep.sum()), seconds_hits=round(t1 - t0, 1), seconds_carve=round(t2 - t1, 1),
                          per_class={int(c): int(n) for c, n in zip(*np.unique(label[keep], return_counts=True))})
        return dict(voxel_size=self.vs, origin=origin, ijk=ijk - base, label=label[keep].astype(np.uint8),
                    conf=conf[keep], n_obs=np.minimum(nobs[keep], 65535).astype(np.uint16))


# ------------------------------------------------------------------------------------------------
# Previews


def preview(v, out, truth=None, title="", window_m=40.0):
    """Top-down class map of the whole map, plus an oblique 3D view of a window_m square around the map's
    centre; fused and truth side by side when truth is given."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from pipeline.semantics.common import CLASSES
    lut = class_rgb() / 255.0
    sets = [("fused", v)] + ([("truth", truth)] if truth is not None else [])
    P0 = voxel_centres(v)
    ext = np.ptp(P0[:, :2], 0) if len(P0) else np.ones(2)
    aspect = float(np.clip(ext[1] / max(ext[0], 1e-6), 0.12, 1.0))
    ncol = len(sets)
    fig = plt.figure(figsize=(9 * ncol, 9 * aspect + 7), dpi=72)
    gs = fig.add_gridspec(2, ncol, height_ratios=(9 * aspect + 0.8, 6.2))
    centre = np.median(P0[:, :2], 0) if len(P0) else np.zeros(2)
    for col, (name, d) in enumerate(sets):
        P = voxel_centres(d)
        ax = fig.add_subplot(gs[0, col])
        o = np.argsort(P[:, 2], kind="stable")          # draw low first so the top voxel wins
        ax.scatter(P[o, 0], P[o, 1], c=lut[d["label"][o]], s=0.6, marker="s", linewidths=0)
        ax.set_aspect("equal")
        ax.set_title(f"{name}: top-down class map, {len(P)} voxels {title}", fontsize=10)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        w = np.all(np.abs(P[:, :2] - centre) < window_m / 2, 1)
        ax.add_patch(plt.Rectangle(centre - window_m / 2, window_m, window_m, fill=False, ec="k", lw=0.8))
        ax3 = fig.add_subplot(gs[1, col], projection="3d")
        Q, lab = P[w], d["label"][w]
        sel = np.random.default_rng(0).permutation(len(Q))[:80000]
        ax3.scatter(Q[sel, 0], Q[sel, 1], Q[sel, 2], c=lut[lab[sel]], s=2, marker="s", linewidths=0,
                    depthshade=False)
        ax3.view_init(elev=30, azim=-60)
        ax3.set_xlim(centre[0] - window_m / 2, centre[0] + window_m / 2)
        ax3.set_ylim(centre[1] - window_m / 2, centre[1] + window_m / 2)
        zr = (np.percentile(Q[:, 2], 0.5), np.percentile(Q[:, 2], 99.5)) if len(Q) else (0, 1)
        ax3.set_zlim(*zr)
        ax3.set_box_aspect((1, 1, max((zr[1] - zr[0]) / window_m, 0.1)))
        ax3.set_title(f"{name}: oblique view of the boxed {window_m:.0f} m window", fontsize=10)
    present = sorted(set(np.unique(v["label"]).tolist()))
    fig.legend(handles=[Patch(color=lut[i], label=n) for i, n, _ in CLASSES if i in present],
               loc="lower center", ncol=min(len(present), 8), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, type=Path, help="install root ($RS)")
    ap.add_argument("--voxel", type=float, default=0.25, help="voxel edge (m)")
    ap.add_argument("--stride", type=int, default=4, help="pixel stride for label votes")
    ap.add_argument("--carve-stride", type=int, default=8, help="pixel stride for free-space rays (0 = off)")
    ap.add_argument("--max-depth", type=float, default=60.0)
    ap.add_argument("--min-hits", type=int, default=3)
    ap.add_argument("--min-ratio", type=float, default=0.4)
    ap.add_argument("--thin-factor", type=float, default=0.25, help="min-ratio multiplier for pole/light/sign voxels")
    ap.add_argument("--depth-rel-sigma", type=float, default=0.0,
                    help="relative depth error (1 sigma) of the per-view depth: carve only to range*(1-2 sigma) and "
                         "fade misses out over the last 2 sigma (0 = exact depth; monocular lite depth ~0.1)")
    ap.add_argument("--depth-rel-sigma-ground", type=float, default=None,
                    help="the same for rays ending on road / sidewalk / terrain (default: --depth-rel-sigma)")
    ap.add_argument("--align-depth", action="store_true",
                    help="per-view scale of non-ground depth against the multi-view consensus (monocular depth)")
    ap.add_argument("--cams", default=None, help="comma list (default: all cameras in the rig)")
    ap.add_argument("--t0", type=float, default=None)
    ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--out", type=Path, default=None, help="default <root>/maps/semantics/voxels.npz")
    ap.add_argument("--truth", type=Path, default=None, help="truth voxels.npz to score against")
    ap.add_argument("--preview", type=Path, default=None, help="write a preview PNG here")
    a = ap.parse_args(argv)
    root = a.root.resolve()
    out = a.out or root / "maps/semantics/voxels.npz"
    f = Fuser(root, a.voxel, a.stride, a.carve_stride, a.max_depth, min_hits=a.min_hits, min_ratio=a.min_ratio, thin_factor=a.thin_factor,
              cams=a.cams.split(",") if a.cams else None, t0=a.t0, t1=a.t1, depth_rel_sigma=a.depth_rel_sigma,
              depth_rel_sigma_ground=a.depth_rel_sigma_ground, align_depth=a.align_depth)
    if a.carve_stride <= 0:
        f.carve = lambda cand: np.zeros(len(cand))
    v = f.run()
    save_voxels(out, **v)
    summary = dict(params=dict(voxel=a.voxel, stride=a.stride, carve_stride=a.carve_stride, max_depth=a.max_depth,
                               min_hits=a.min_hits, min_ratio=a.min_ratio, t0=a.t0, t1=a.t1, cams=f.cams),
                   **f.stats)
    if a.depth_rel_sigma or a.depth_rel_sigma_ground or a.align_depth:
        summary["params"].update(depth_rel_sigma=a.depth_rel_sigma, depth_rel_sigma_ground=f.sigma_ground,
                                 align_depth=a.align_depth)
    truth = None
    if a.truth:
        truth = load_voxels(a.truth)
        summary["vs_truth"] = compare_voxels(load_voxels(out), truth)
    atomic_write_json(out.with_name("fuse.json"), summary, indent=1)
    print(json.dumps({k: summary[k] for k in summary if k != "params"}, indent=1))
    if a.preview:
        preview(load_voxels(out), a.preview, truth)


if __name__ == "__main__":
    main()
