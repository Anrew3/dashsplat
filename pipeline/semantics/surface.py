"""Smooth labelled surfaces of the static scene (TSDF fusion + marching cubes), with photo colours and building
massing, for the viewer's Clean and Real looks.

    python -m pipeline.semantics.surface --root $RS --scene <scene dir> [--near-voxel 0.08] [--far-voxel 0.25]

Reads   calib/rig.json, poses/ego.npz, depth/keyframes.json, depth/<cam>/<n>.npy (z-depth, 724x469),
        masks/semantic/<cam>/<n>.png (N1), masks/dyn/<cam>/<n>.png (optional), data/drive/frames/<cam>/<n>.jpg
        (optional: without frames the surface has class colours only)
Writes  <scene>/semantics/surface.json and surface-*.bin (N7, see SURFACE.md)

Two truncated signed distance layers are fused in one pass over the keyframes (time order): a near layer at
--near-voxel (0.08 m) from depth up to --near-range (35 m) whose surface is kept within --near-radius (25 m) of the
drive path, and a far layer at --far-voxel (0.25 m) from depth up to 60 m (120 m for building and vegetation
pixels) kept beyond it. Space is cut into square xy regions; a region is meshed and freed as soon as no later
keyframe can see it, so memory follows the regions around the car, not the drive length. Per region: marching
cubes, a class per vertex (majority label of the nearest voxels), road / sidewalk / terrain dropped except curb
faces, small floaters dropped, a photo colour per vertex (median of the three best views: frontal, near, and
depth-consistent within 3 %), and an adaptive quadric vertex-clustering decimation to the triangle budget.
At the end building surfaces are turned into massing blocks (footprint hull extruded to the observed height).
"""
import argparse
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common import rig as crig  # noqa: E402
from pipeline.semantics.common import CLASSES, NC, DROP, atomic_write_bytes, atomic_write_json  # noqa: E402

GROUND = (0, 1, 9)            # road, sidewalk, terrain: drawn by the textured ground atlas
BUILDING, VEG = 2, 8
LONG_RANGE = (BUILDING, VEG)
OBJECT_CLASSES = (5, 6, 7, 8)  # pole, traffic light, sign, vegetation: written as separate "-objects" chunks  # classes integrated by the far layer out to --far-range
B = 1 << 18
M19 = (1 << 19) - 1
RB = 1 << 20                  # region index offset in packed region keys


def pack(ijk):
    ijk = ijk.astype(np.int64) + B
    return (ijk[:, 0] << 38) | (ijk[:, 1] << 19) | ijk[:, 2]


def unpack(k):
    return np.stack(((k >> 38) - B, ((k >> 19) & M19) - B, (k & M19) - B), -1)


def imread(path, flags=None):
    import cv2
    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED if flags is None else flags)


class CamGrid:
    """Stride-subsampled pixel centres of the depth grid with their camera rays (as in fuse.py)."""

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
        self.u = r                                 # unit ray
        rows, self.row = np.unique(self.I, return_inverse=True)
        self.row_v = (rows + 0.5) * cam.height / H


def list_views(root, cams):
    kf = json.loads((root / "depth/keyframes.json").read_text())
    out = [(float(e["t"]), c, int(e["n"])) for c in cams for e in kf["frames"].get(c, [])]
    out.sort()
    return out


def reduce_sum(keys, *vals):
    u, inv = np.unique(keys, return_inverse=True)
    return (u,) + tuple(np.bincount(inv, v, minlength=len(u)) for v in vals)


# ------------------------------------------------------------------------------------------------
# TSDF layer


class Layer:
    """Sparse TSDF at one voxel size, accumulated per xy region of R x R voxels. A region owns voxel indices
    [r*R, r*R + R] on x and y (one voxel of overlap with the next region), so neighbouring regions mesh the same
    boundary plane from the same data and their seams weld exactly."""

    def __init__(self, name, vs, trunc_vox, region_vox, max_range, band, weight_floor, min_tris, trunc_rel=0.02,
                 trunc_max=1.0):
        self.name, self.vs = name, float(vs)
        self.trunc = trunc_vox * self.vs
        self.trunc_rel, self.trunc_max = trunc_rel, trunc_max
        self.rng = np.random.default_rng(0)
        self.K = int(trunc_vox)
        self.R = int(region_vox)
        self.max_range = max_range          # (256,) per-class range limit (m)
        self.band = band                    # (lo, hi) path distance kept in the output
        self.weight_floor = weight_floor
        self.min_tris = min_tris
        self.acc = {}                       # region key -> dict of lists / reduced arrays
        self.pending = 0
        self.samples = 0

    def region_keys(self, ijk):
        """(sample index, region key) pairs. Region r meshes voxels [r*R, r*R + R] and keeps one more voxel on
        each side for hole filling, so voxels near a region edge are duplicated into the neighbour."""
        R = self.R
        n = np.arange(len(ijk))
        rr, dd = [], []
        for a in (0, 1):
            r = ijk[:, a] // R
            m = ijk[:, a] - r * R
            dd.append(np.where(m <= 1, -1, np.where(m == R - 1, 1, 0)))
            rr.append(r)
        idx, rk = [], []
        for ox in (0, 1):
            for oy in (0, 1):
                sel = np.ones(len(n), bool)
                if ox:
                    sel &= dd[0] != 0
                if oy:
                    sel &= dd[1] != 0
                s_ = np.nonzero(sel)[0]
                if not len(s_):
                    continue
                x = rr[0][s_] + (dd[0][s_] if ox else 0)
                y = rr[1][s_] + (dd[1][s_] if oy else 0)
                idx.append(s_)
                rk.append(((x + RB) << 21) | (y + RB))
        return np.concatenate(idx), np.concatenate(rk)

    def integrate(self, o, d, rng, z, sem, rz, nrm, cos):
        """Rays from o (n,3) along unit d (n,3) hitting a surface at range rng; z-depth z; label sem; rz the
        ray's cosine to the optical axis; nrm the surface normal at the hit (unit, facing the camera) and cos its
        cosine to the ray."""
        sel = rng <= self.max_range[sem]
        if not sel.any():
            return
        o, d, rng, z, sem, rz, nrm, cos = (x[sel] for x in (o, d, rng, z, sem, rz, nrm, cos))
        vs = self.vs
        # weight 1/z^2 (depth noise grows with z), times the view angle to the surface, times the ray's angle to
        # the optical axis (fisheye edges and off-axis monocular depth are the least reliable); 1 at z = floor
        wr = ((self.weight_floor / np.maximum(z, self.weight_floor)) ** 2 * np.clip(rz, 0.25, 1.0)
              * np.clip(cos, 0.2, 1.0)).astype(np.float32)
        # truncation grows with depth (monocular depth is a few % off and inconsistent between frames)
        tr = np.clip(self.trunc_rel * z, self.trunc, self.trunc_max).astype(np.float32)
        # point-to-plane signed distance: samples along the surface normal through the hit point, the distance of
        # each voxel centre to the local tangent plane (unlike the distance along the ray this does not blow up
        # for surfaces seen at a grazing angle, e.g. facades from the front camera)
        K = self.K
        n_s = 2 * K + 1
        # 2K+1 samples spread over the whole band; jittered per ray so that, over many rays, every voxel layer
        # parallel to a surface is reached even where the band is wider than 2K+1 voxels
        step = tr / K
        ks = np.arange(-K, K + 1, dtype=np.float32)[None, :] + self.rng.uniform(-0.5, 0.5, (len(z), 1)).astype(np.float32)
        ks[:, K] = 0                                                                     # the hit voxel itself
        h = o + d * rng[:, None]
        p = h[:, None, :] + nrm[:, None, :] * (ks * step[:, None])[..., None]             # (n, 2K+1, 3)
        ijk = np.floor(p / vs).astype(np.int64)
        c = (ijk + 0.5) * vs
        sdf = np.einsum("nkc,nc->nk", c - h[:, None, :], nrm)                           # >0 in front
        tsdf = np.clip(sdf / tr[:, None], -1, 1).astype(np.float32)
        # free space counts less than the surface itself, so one view's (possibly wrong) free space cannot erase a
        # surface several views agree on; behind the surface counts less still (thin objects)
        wk = np.where(sdf > vs, 0.5, np.where(sdf >= 0, 1.0, 0.6)).astype(np.float32)
        w = (wr[:, None] * wk).ravel()
        ijk_f = ijk.reshape(-1, 3)
        keys = pack(ijk_f)
        # label votes from the voxel each ray ends in
        vij = ijk[:, K, :]
        vkeys = (pack(vij) << 5) | sem.astype(np.int64)
        self._scatter(ijk_f, (keys, tsdf.ravel() * w, w, np.ones(len(w), np.float32)), 0)
        self._scatter(vij, (vkeys, wr), 1)
        self.samples += len(keys)

    def _scatter(self, ijk, arrays, slot):
        idx, rk = self.region_keys(ijk)
        order = np.argsort(rk, kind="stable")
        idx, rk = idx[order], rk[order]
        cut = np.nonzero(np.diff(rk))[0] + 1
        starts = np.r_[0, cut]
        ends = np.r_[cut, len(rk)]
        for a, b in zip(starts, ends):
            r = int(rk[a])
            ent = self.acc.get(r)
            if ent is None:
                ent = self.acc[r] = dict(new=True, lists=([], []), red=[None, None])
            ii = idx[a:b]
            ent["lists"][slot].append(tuple(x[ii] for x in arrays))
            self.pending += b - a

    def _reduce_region(self, ent):
        for slot in (0, 1):
            L = ent["lists"][slot]
            if not L:
                continue
            parts = list(zip(*L))
            if ent["red"][slot] is not None:
                parts = [p + (r,) for p, r in zip(parts, ent["red"][slot])]
            cat = [np.concatenate(p) for p in parts]
            out = reduce_sum(cat[0], *cat[1:])
            ent["red"][slot] = (out[0],) + tuple(x.astype(np.float32) for x in out[1:])
            ent["lists"][slot].clear()

    def maybe_reduce(self, limit=6_000_000):
        if self.pending > limit:
            for ent in self.acc.values():
                self._reduce_region(ent)
            self.pending = 0

    def take(self, r):
        ent = self.acc.pop(r)
        self._reduce_region(ent)
        return ent["red"]

    @staticmethod
    def region_xy(r):
        return (r >> 21) - RB, (r & ((1 << 21) - 1)) - RB


# ------------------------------------------------------------------------------------------------
# Photo colours


class Photos:
    """Per-vertex photo colours: for every vertex the three best views (frontal, near, depth-consistent), then
    the per-channel median of their colours. Views are cached (LRU) since regions finalize in time order."""

    def __init__(self, root, rig, traj, views, anchor, max_views_per_cam=10, cache=48):
        self.root, self.rig, self.traj, self.views, self.anchor = root, rig, traj, views, anchor
        self.max_per_cam = max_views_per_cam
        self.cache = OrderedDict()
        self.cache_n = cache
        self.enabled = any((root / "data/drive/frames" / c).is_dir() for c in rig)
        ts = np.array([v[0] for v in views])
        self.T = {}
        self.pos = np.zeros((len(views), 3))
        for i, (t, cam, n) in enumerate(views):
            T = crig.T_world_cam(rig[cam], t, None, traj).copy()
            T[:3, 3] -= anchor
            self.T[i] = T
            self.pos[i] = T[:3, 3]
        self.loads = 0

    def _view(self, i):
        if i in self.cache:
            self.cache.move_to_end(i)
            return self.cache[i]
        import cv2
        t, cam, n = self.views[i]
        pj = self.root / "data/drive/frames" / cam / f"{n:06d}.jpg"
        pd = self.root / "depth" / cam / f"{n:06d}.npy"
        ps = self.root / "masks/semantic" / cam / f"{n:06d}.png"
        out = None
        if pj.exists() and pd.exists():
            c = self.rig[cam]
            # decode at about 724-1000 px wide: the colour is a median of three views per vertex anyway
            flags = (cv2.IMREAD_REDUCED_COLOR_4 if c.width > 2800 else cv2.IMREAD_REDUCED_COLOR_2 if c.width > 1400
                     else cv2.IMREAD_COLOR)
            img = cv2.imread(str(pj), flags)
            if img is not None:
                dep = np.load(pd).astype(np.float16)
                bad = np.zeros(dep.shape, bool)
                if ps.exists():
                    sem = imread(ps)
                    bad |= np.isin(sem, DROP)
                pdyn = self.root / "masks/dyn" / cam / f"{n:06d}.png"
                if pdyn.exists():
                    bad |= imread(pdyn) > 0
                out = (img[..., ::-1].copy(), dep, bad)
                self.loads += 1
        self.cache[i] = out
        if len(self.cache) > self.cache_n:
            self.cache.popitem(last=False)
        return out

    def candidates(self, centre, radius):
        d = np.linalg.norm(self.pos[:, :2] - centre[None, :2], axis=1)
        out = []
        for cam in self.rig:
            ii = [i for i in np.argsort(d) if d[i] <= radius and self.views[i][1] == cam][: self.max_per_cam]
            out.extend(ii)
        return out

    def colour(self, V, N, centre, radius, tol=0.03, abs_tol=0.05):
        """V, N (n,3) in anchor coordinates. Returns rgb uint8 (n,3) and a mask of vertices with a colour."""
        n = len(V)
        S = np.full((n, 3), -np.inf, np.float32)
        Cs = np.zeros((n, 3, 3), np.float32)
        if not self.enabled or n == 0:
            return np.zeros((n, 3), np.uint8), np.zeros(n, bool)
        for i in self.candidates(centre, radius):
            v = self._view(i)
            if v is None:
                continue
            img, dep, bad = v
            cam = self.rig[self.views[i][1]]
            T = self.T[i]
            D = V - T[:3, 3]
            dist = np.linalg.norm(D, axis=1)
            cos = -np.einsum("nc,nc->n", N, D) / np.maximum(dist, 1e-6)
            m = (cos > 0.15) & (dist < radius + 20)
            if not m.any():
                continue
            idx = np.nonzero(m)[0]
            Xc = D[idx] @ T[:3, :3]
            uv, ok = cam.project(Xc)
            if not ok.any():
                continue
            idx, uv, zc = idx[ok], uv[ok], Xc[ok, 2]
            gh, gw = dep.shape
            gi = np.clip((uv[:, 1] * gh / cam.height).astype(int), 0, gh - 1)
            gj = np.clip((uv[:, 0] * gw / cam.width).astype(int), 0, gw - 1)
            zd = dep[gi, gj].astype(np.float32)
            vis = (zd > 0) & (np.abs(zc - zd) < tol * zd + abs_tol) & ~bad[gi, gj]
            if not vis.any():
                continue
            idx, uv = idx[vis], uv[vis]
            ih, iw = img.shape[:2]
            px = img[np.clip((uv[:, 1] * ih / cam.height).astype(int), 0, ih - 1),
                     np.clip((uv[:, 0] * iw / cam.width).astype(int), 0, iw - 1)].astype(np.float32)
            sc = (cos[idx] / np.maximum(dist[idx], 1.0)).astype(np.float32)
            # insert into the per-vertex top 3
            allS = np.concatenate((S[idx], sc[:, None]), 1)
            allC = np.concatenate((Cs[idx], px[:, None, :]), 1)
            o = np.argsort(-allS, axis=1)[:, :3]
            S[idx] = np.take_along_axis(allS, o, 1)
            Cs[idx] = np.take_along_axis(allC, o[..., None], 1)
        have = np.isfinite(S)
        k = have.sum(1)
        col = np.zeros((n, 3), np.float32)
        three = k == 3
        col[three] = np.median(Cs[three], axis=1)
        two = k == 2
        col[two] = Cs[two, :2].mean(1)
        one = k == 1
        col[one] = Cs[one, 0]
        return np.clip(np.round(col), 0, 255).astype(np.uint8), k > 0


# ------------------------------------------------------------------------------------------------
# Mesh helpers


def face_normals(V, F):
    cr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    a2 = np.linalg.norm(cr, axis=1)
    return cr / np.maximum(a2, 1e-20)[:, None], a2 / 2


def vertex_normals(V, F):
    cr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        for c in range(3):
            N[:, c] += np.bincount(F[:, k], cr[:, c], minlength=len(V))
    return N / np.maximum(np.linalg.norm(N, axis=1), 1e-20)[:, None]


def compact(V, F, *attrs):
    used = np.zeros(len(V), bool)
    used[F.ravel()] = True
    remap = np.cumsum(used) - 1
    return (V[used], remap[F].astype(np.int64)) + tuple(a[used] for a in attrs)


def drop_small_components(F, nv, min_tris):
    """Faces whose connected component has fewer than min_tris faces are dropped."""
    if not len(F):
        return np.zeros(0, bool)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    r = np.r_[F[:, 0], F[:, 1], F[:, 2]]
    c = np.r_[F[:, 1], F[:, 2], F[:, 0]]
    g = coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(nv, nv))
    _, lab = connected_components(g, directed=False)
    fl = lab[F[:, 0]]
    cnt = np.bincount(fl)
    return cnt[fl] >= min_tris


def taubin(V, F, fixed, iters=6, lam=0.5, mu=-0.53):
    """Taubin lambda|mu smoothing (no shrinkage) with uniform weights; fixed vertices stay."""
    n = len(V)
    i = np.r_[F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]]
    j = np.r_[F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]]
    deg = np.bincount(i, minlength=n).astype(np.float64)
    move = (~fixed) & (deg > 0)
    for k in range(2 * iters):
        f = lam if k % 2 == 0 else mu
        avg = np.stack([np.bincount(i, V[j, c], minlength=n) for c in range(3)], 1) / np.maximum(deg, 1)[:, None]
        V = V.copy()
        V[move] += f * (avg[move] - V[move])
    return V


def fill_colours(C, has, F, iters=30):
    """Vertices no view coloured take the mean colour of their coloured mesh neighbours, spreading inwards."""
    if has.all() or not has.any():
        return C, has
    n = len(C)
    i = np.r_[F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]]
    j = np.r_[F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]]
    Cf = C.astype(np.float64)
    has = has.copy()
    for _ in range(iters):
        w = has[j].astype(np.float64)
        cnt = np.bincount(i, w, minlength=n)
        new = (~has) & (cnt > 0)
        if not new.any():
            break
        for c in range(3):
            Cf[new, c] = (np.bincount(i, Cf[j, c] * w, minlength=n) / np.maximum(cnt, 1))[new]
        has |= new
    return np.clip(np.round(Cf), 0, 255).astype(np.uint8), has


def tri_class(L, F):
    a, b, c = L[F[:, 0]], L[F[:, 1]], L[F[:, 2]]
    return np.where((a == b) | (a == c), a, np.where(b == c, b, a))


def decimate(V, F, L, C, fixed, vs, budget, tol_g=None, tol_c=10.0, cos_tol=0.985, levels=(8, 4, 2)):
    """Adaptive quadric vertex clustering. Vertices are grouped in cubic cells of levels[i] * vs (coarse first)
    split by class; a cell is collapsed when it is flat (area-weighted normals agree to cos_tol, every vertex
    within tol_g of the cell plane) and evenly coloured (luminance spread < tol_c); else its vertices try the next
    finer level, and are kept as they are after the last. A collapsed cell's vertex is placed at the minimum of
    its summed plane quadrics (sharp edges stay sharp), its colour is the area-weighted mean. `fixed` vertices
    (region seams) are never moved. Tolerances are loosened until the mesh is within `budget` triangles."""
    tol_g = 0.25 * vs if tol_g is None else tol_g
    n = len(V)
    if not len(F):
        return V, F, L, C, fixed
    fn, fa = face_normals(V, F)
    d = -np.einsum("nc,nc->n", fn, V[F[:, 0]])
    q = np.concatenate([(fn[:, :, None] * fn[:, None, :]).reshape(-1, 9), fn * d[:, None], (d * d)[:, None]], 1)
    q *= fa[:, None]
    Q = np.zeros((n, 13))
    VN = np.zeros((n, 3))
    VA = np.zeros(n)
    for k in range(3):
        for j in range(13):
            Q[:, j] += np.bincount(F[:, k], q[:, j], minlength=n)
        for j in range(3):
            VN[:, j] += np.bincount(F[:, k], fn[:, j] * fa, minlength=n)
        VA += np.bincount(F[:, k], fa / 3, minlength=n)
    VA = np.maximum(VA, 1e-12)
    VNu = VN / np.maximum(np.linalg.norm(VN, axis=1), 1e-20)[:, None]
    Y = C.astype(np.float64) @ np.array([0.299, 0.587, 0.114])

    def attempt(tg, tc, ct):
        cid = np.full(n, -1, np.int64)
        nid = 0
        for li, lvl in enumerate(levels):
            idx = np.nonzero((cid < 0) & ~fixed)[0]
            if not len(idx):
                break
            s = lvl * vs
            key = (pack(np.floor(V[idx] / s).astype(np.int64)) << 5) | L[idx].astype(np.int64)
            u, inv = np.unique(key, return_inverse=True)
            w = VA[idx]
            ws = np.bincount(inv, w)
            cnt = np.bincount(inv)
            nm = np.stack([np.bincount(inv, VNu[idx, j] * w) for j in range(3)], 1) / ws[:, None]
            nlen = np.linalg.norm(nm, axis=1)
            nmu = nm / np.maximum(nlen, 1e-12)[:, None]
            cen = np.stack([np.bincount(inv, V[idx, j] * w) for j in range(3)], 1) / ws[:, None]
            dev = np.abs(np.einsum("nc,nc->n", V[idx] - cen[inv], nmu[inv]))
            dmax = np.zeros(len(u))
            np.maximum.at(dmax, inv, dev)
            ym = np.bincount(inv, Y[idx] * w) / ws
            ysd = np.sqrt(np.maximum(np.bincount(inv, Y[idx] ** 2 * w) / ws - ym ** 2, 0))
            ok = (cnt >= 2) & (nlen > ct) & (dmax < tg) & (ysd < tc)
            take = ok[inv]
            rank = np.cumsum(ok) - 1
            cid[idx[take]] = nid + rank[inv[take]]
            nid += int(ok.sum())
        single = cid < 0
        cid[single] = nid + np.arange(single.sum())
        nid += int(single.sum())
        F2 = cid[F]
        good = (F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 0] != F2[:, 2])
        F2 = F2[good]
        srt = np.sort(F2, axis=1)
        _, first = np.unique((srt[:, 0] * nid + srt[:, 1]) * nid + srt[:, 2], return_index=True)
        return cid, nid, F2[np.sort(first)]

    tg, tc, ct = tol_g, tol_c, cos_tol
    for _ in range(6):
        cid, nid, F2 = attempt(tg, tc, ct)
        if len(F2) <= budget:
            break
        tg, tc, ct = tg * 1.6, tc * 1.6, 1 - (1 - ct) * 2.0
    # cluster positions: quadric minimiser regularised towards the area-weighted centroid
    wsum = np.bincount(cid, VA, minlength=nid)
    cen = np.stack([np.bincount(cid, V[:, j] * VA, minlength=nid) for j in range(3)], 1) / wsum[:, None]
    QA = np.stack([np.bincount(cid, Q[:, j], minlength=nid) for j in range(13)], 1)
    A = QA[:, :9].reshape(-1, 3, 3)
    b = QA[:, 9:12]
    lam = 1e-3 * np.trace(A, axis1=1, axis2=2) / 3 + 1e-12
    X = np.linalg.solve(A + lam[:, None, None] * np.eye(3), (-b + lam[:, None] * cen)[..., None])[..., 0]
    far = np.linalg.norm(X - cen, axis=1) > levels[0] * vs
    X[far] = cen[far]
    cnt = np.bincount(cid, minlength=nid)
    one = cnt == 1
    X[one] = 0
    np.add.at(X, cid[one[cid]], V[one[cid]])          # singletons keep their exact position
    col = np.stack([np.bincount(cid, C[:, j] * VA, minlength=nid) for j in range(3)], 1) / wsum[:, None]
    lab = np.zeros(nid, L.dtype)
    lab[cid] = L
    fx = np.zeros(nid, bool)
    fx[cid[fixed]] = True
    V2, F3, lab, col, fx = compact(X, F2, lab, np.clip(np.round(col), 0, 255).astype(np.uint8), fx)
    return V2, F3, lab, col, fx


# ------------------------------------------------------------------------------------------------
# Surface builder


class Surface:
    def __init__(self, root, near_voxel=0.08, far_voxel=0.25, near_radius=25.0, near_range=35.0, far_depth=60.0,
                 far_range=120.0, stride=2, far_stride=4, trunc=3, budget_km=1.5e6, colours=True, cams=None,
                 min_rz=0.25, trunc_rel=0.025, trunc_max=0.6, t0=None, t1=None, log=print):
        self.root = Path(root)
        self.log = log
        self.rig = crig.load_rig(self.root / "calib/rig.json")
        self.traj = crig.Trajectory(self.root / "poses/ego.npz", timeline=self.root / "data/drive/timeline.npz")
        self.cams = [c for c in (cams or self.rig) if c in self.rig]
        self.views = [v for v in list_views(self.root, self.cams)
                      if (t0 is None or v[0] >= t0) and (t1 is None or v[0] <= t1)]
        if not self.views:
            raise SystemExit("no keyframes")
        self.stride, self.far_stride, self.min_rz = stride, far_stride, min_rz
        p0 = self.traj.T_world_ego(self.views[0][0])[:3, 3]
        self.anchor = np.round(p0 / 2.0) * 2.0          # a multiple of both voxel sizes
        ts = np.array([v[0] for v in self.views])
        self.cam_pos = np.array([crig.T_world_cam(self.rig[c], t, None, self.traj)[:3, 3] for t, c, _ in self.views])
        self.cam_pos -= self.anchor
        tt = np.unique(ts)
        path = self.traj.T_world_ego(np.linspace(tt[0], tt[-1], max(2, int((tt[-1] - tt[0]) * 10))))[:, :3, 3]
        self.path = path - self.anchor
        seg = np.linalg.norm(np.diff(self.path[:, :2], axis=0), axis=1)
        self.path_km = float(seg.sum()) / 1000
        from scipy.spatial import cKDTree
        self.path_tree = cKDTree(self.path[:, :2])
        self.cam_tree = cKDTree(self.cam_pos[:, :2])
        near_r = np.full(256, near_range)
        far_r = np.full(256, far_depth)
        far_r[list(LONG_RANGE)] = far_range
        self.layers = [
            Layer("near", near_voxel, trunc, 128, near_r, (-1.0, near_radius), 2.0, 40, trunc_rel, trunc_max),
            Layer("far", far_voxel, trunc, 64, far_r, (near_radius - 0.5, 1e9), 5.0, 12, trunc_rel, 2 * trunc_max),
        ]
        self.near_radius = near_radius
        self.budget_km = budget_km
        self.photos = Photos(self.root, self.rig, self.traj, self.views, self.anchor) if colours else None
        self.grids = {}
        self.ray_grid = {}
        self._zfull = (None, None)
        self.meshes = {l.name: [] for l in self.layers}
        self.ground = {}                                  # 1 m cell -> ground z samples (anchor coords)
        self.stats = dict(views=len(self.views), path_km=round(self.path_km, 4))
        self.last = {}

    def grid(self, cam, stride):
        key = (cam, stride)
        if key not in self.grids:
            d = next(self.root.glob(f"depth/{cam}/*.npy"), None)
            H, W = np.load(d).shape if d else (469, 724)
            self.grids[key] = CamGrid(self.rig[cam], W, H, stride, self.min_rz)
        return self.grids[key]

    def rays(self, cam, shape):
        """Full-grid camera rays f with camera point = f * z (NaN outside the lens)."""
        if cam not in self.ray_grid:
            H, W = shape
            I, J = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
            c = self.rig[cam]
            uv = np.stack(((J + 0.5) * c.width / W, (I + 0.5) * c.height / H), -1)
            with np.errstate(invalid="ignore", divide="ignore"):
                r = c.unproject(uv)
                f = r / r[..., 2:3]
                f[~(np.isfinite(f).all(-1) & (r[..., 2] > 0.05))] = np.nan
            self.ray_grid[cam] = f.astype(np.float32)
        return self.ray_grid[cam]

    def normals(self, cam, n, g, spacing=2, edge=0.06):
        """Surface normals (camera frame, facing the camera) at the grid samples from the full depth map by
        central differences `spacing` pixels apart; where a neighbour is missing or across a depth edge
        (relative step > `edge`) the normal falls back to the reversed ray. Returns (normal, cos to the ray, ok):
        ok is False for surfaces seen at a grazing angle (cos < 0.1)."""
        key = (cam, n)
        if self._zfull[0] != key:
            self._zfull = (key, np.load(self.root / "depth" / cam / f"{n:06d}.npy").astype(np.float32))
        Z = self._zfull[1]
        H, W = Z.shape
        F = self.rays(cam, Z.shape)
        I, J = g.I, g.J
        s = spacing
        jm, jp = np.clip(J - s, 0, W - 1), np.clip(J + s, 0, W - 1)
        im, ip = np.clip(I - s, 0, H - 1), np.clip(I + s, 0, H - 1)
        z0 = Z[I, J]
        zs = [Z[I, jm], Z[I, jp], Z[im, J], Z[ip, J]]
        okn = np.ones(len(I), bool)
        for zz in zs:
            okn &= (zz > 0) & (np.abs(zz - z0) < edge * np.maximum(z0, 1e-3))
        dx = F[I, jp] * zs[1][:, None] - F[I, jm] * zs[0][:, None]
        dy = F[ip, J] * zs[3][:, None] - F[im, J] * zs[2][:, None]
        nrm = np.cross(dx, dy)
        ln = np.linalg.norm(nrm, axis=1)
        okn &= np.isfinite(ln) & (ln > 1e-12)
        nrm = nrm / np.where(okn, ln, 1)[:, None]
        u = g.u
        flip = np.einsum("nc,nc->n", nrm, u) > 0
        nrm[flip] *= -1
        nrm[~okn] = -u[~okn]
        cos = -np.einsum("nc,nc->n", nrm, u)
        return nrm, cos.astype(np.float32), cos >= 0.1

    def load(self, cam, n, g):
        pd = self.root / "depth" / cam / f"{n:06d}.npy"
        ps = self.root / "masks/semantic" / cam / f"{n:06d}.png"
        if not pd.exists() or not ps.exists():
            return None
        z = np.load(pd)[g.I, g.J].astype(np.float32)
        sem = imread(ps)[g.I, g.J]
        pdyn = self.root / "masks/dyn" / cam / f"{n:06d}.png"
        dyn = imread(pdyn)[g.I, g.J] > 0 if pdyn.exists() else np.zeros(len(z), bool)
        return z, sem, dyn

    def last_view(self, layer, r):
        """Index of the last keyframe whose camera can see region r of this layer."""
        key = (layer.name, r)
        if key not in self.last:
            rx, ry = Layer.region_xy(r)
            side = layer.R * layer.vs
            c = (np.array([rx, ry]) + 0.5) * side
            rad = float(layer.max_range.max()) + side * 0.75 + 2
            ii = self.cam_tree.query_ball_point(c, rad)
            self.last[key] = max(ii) if ii else -1
        return self.last[key]

    def run(self):
        t0 = time.time()
        timing = dict(integrate=0.0, mesh=0.0, colour=0.0, decimate=0.0)
        self.timing = timing
        nv = len(self.views)
        for vi, (t, cam, n) in enumerate(self.views):
            ti = time.time()
            for layer, stride in zip(self.layers, (self.stride, self.far_stride)):
                g = self.grid(cam, stride)
                d = self.load(cam, n, g)
                if d is None:
                    continue
                z, sem, dyn = d
                ok = (z > 0) & (sem != 255) & ~np.isin(sem, DROP) & ~dyn
                if not ok.any():
                    continue
                nc, cos, good = self.normals(cam, n, g)
                ok &= good
                if not ok.any():
                    continue
                T = crig.T_world_cam(self.rig[cam], t, g.row_v, self.traj)
                T[:, :3, 3] -= self.anchor
                rows = g.row[ok]
                R = T[rows, :3, :3]
                dirs = np.einsum("nij,nj->ni", R, g.u[ok])
                nw = np.einsum("nij,nj->ni", R, nc[ok])
                rng = z[ok] * g.L[ok]
                layer.integrate(T[rows, :3, 3].astype(np.float32), dirs.astype(np.float32), rng.astype(np.float32),
                                z[ok], sem[ok], g.u[ok, 2], nw.astype(np.float32), cos[ok])
                layer.maybe_reduce()
            timing["integrate"] += time.time() - ti
            if vi % 8 == 7 or vi == nv - 1:
                for layer in self.layers:
                    done = [r for r in layer.acc if vi == nv - 1 or self.last_view(layer, r) <= vi]
                    for r in sorted(done, key=lambda r: Layer.region_xy(r)):
                        self.finalize(layer, r)
            if vi % 100 == 0:
                self.log(f"surface: view {vi + 1}/{nv}, {time.time() - t0:.0f} s, "
                         + ", ".join(f"{l.name} {len(l.acc)} regions" for l in self.layers))
        self.stats["seconds"] = {k: round(v, 1) for k, v in timing.items()}
        self.stats["seconds"]["total"] = round(time.time() - t0, 1)
        self.stats["samples"] = {l.name: int(l.samples) for l in self.layers}
        self.stats["photo_views_loaded"] = self.photos.loads if self.photos else 0
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        self.stats["peak_mb"] = round(rss / (1 << 20) if sys.platform == "darwin" else rss / 1024)

    # -- per region ---------------------------------------------------------------------------------
    def finalize(self, layer, r):
        tm = time.time()
        red = layer.take(r)
        if red[0] is None:
            return
        keys, tw, w, cnt = red[0]
        ijk = unpack(keys)
        obs = cnt >= 1
        rx, ry = Layer.region_xy(r)
        R = layer.R
        z0 = int(ijk[obs, 2].min()) - 1
        z1 = int(ijk[obs, 2].max()) + 1
        nz = z1 - z0 + 1
        org = np.array([rx * R - 1, ry * R - 1, z0])
        loc = ijk - org
        shape = (R + 3, R + 3, nz)
        inside = np.all((loc >= 0) & (loc < np.array(shape)), 1)
        li = loc[inside]
        TW = np.zeros(shape, np.float32)
        Wd = np.zeros(shape, np.float32)
        Cd = np.zeros(shape, np.float32)
        TW[li[:, 0], li[:, 1], li[:, 2]] = tw[inside]
        Wd[li[:, 0], li[:, 1], li[:, 2]] = w[inside]
        Cd[li[:, 0], li[:, 1], li[:, 2]] = cnt[inside]
        # normalised Gaussian smoothing (sigma 0.8 voxel, radius 1): fills the gaps sparse far rays leave between
        # voxel layers and takes the stair steps out of the zero level; the seam voxels see the same
        # neighbourhood in both regions, so the values agree there
        from scipy.ndimage import gaussian_filter
        TWs, Ws, Cs = (gaussian_filter(x, 0.8, mode="constant", truncate=1.5) for x in (TW, Wd, Cd))
        om = Cs >= 0.5
        vol = np.ones(shape, np.float32)
        vol[om] = TWs[om] / np.maximum(Ws[om], 1e-12)
        vol, om = vol[1:R + 2, 1:R + 2], om[1:R + 2, 1:R + 2]
        org = org + np.array([1, 1, 0])
        shape = vol.shape
        if not om.any() or vol[om].min() >= 0 or vol[om].max() <= 0:
            return
        cell = om[:-1, :-1, :-1] & om[1:, :-1, :-1] & om[:-1, 1:, :-1] & om[:-1, :-1, 1:] \
            & om[1:, 1:, :-1] & om[1:, :-1, 1:] & om[:-1, 1:, 1:] & om[1:, 1:, 1:]
        mask = np.zeros(shape, bool)
        mask[:-1, :-1, :-1] = cell
        if not cell.any():
            return
        from skimage.measure import marching_cubes
        try:
            verts, faces, _, _ = marching_cubes(vol, 0.0, mask=mask, allow_degenerate=False)
        except (ValueError, RuntimeError):
            return
        if not len(faces):
            return
        # labels: vote argmax per voxel, then the nearest labelled voxel per vertex
        lab = np.full(shape, 255, np.uint8)
        if red[1] is not None:
            vk, vw = red[1]
            vox, inv = np.unique(vk >> 5, return_inverse=True)
            votes = np.zeros((len(vox), 32), np.float32)
            np.add.at(votes, (inv, (vk & 31).astype(int)), vw)
            vl = votes.argmax(1).astype(np.uint8)
            q = unpack(vox) - org
            ins = np.all((q >= 0) & (q < np.array(shape)), 1)
            lab[q[ins, 0], q[ins, 1], q[ins, 2]] = vl[ins]
        L = np.full(len(verts), 255, np.uint8)
        offs = sorted(((a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)),
                      key=lambda o: o[0] ** 2 + o[1] ** 2 + o[2] ** 2)
        base = np.round(verts).astype(int)
        for o in offs:
            need = L == 255
            if not need.any():
                break
            p = base[need] + np.array(o)
            ok = np.all((p >= 0) & (p < np.array(shape)), 1)
            got = np.full(need.sum(), 255, np.uint8)
            got[ok] = lab[p[ok, 0], p[ok, 1], p[ok, 2]]
            L[need] = got
        fixed = (verts[:, 0] <= 0) | (verts[:, 0] >= R) | (verts[:, 1] <= 0) | (verts[:, 1] >= R)
        V = (verts.astype(np.float64) + org + 0.5) * layer.vs   # anchor coords
        F = faces.astype(np.int64)
        fn, fa = face_normals(V, F)
        tc = tri_class(L, F)
        cen = V[F].mean(1)
        keep = tc != 255
        # ground: remember its height; keep only raised steep faces (curbs)
        gtri = np.isin(tc, GROUND)
        flat = gtri & (np.abs(fn[:, 2]) > 0.8)
        gz = self._ground_map(cen[flat], fa[flat])
        if gtri.any():
            h = cen[gtri, 2] - gz(cen[gtri])
            curb = (np.abs(fn[gtri, 2]) < 0.35) & (h > 0.06) & (h < 0.4)
            keep[gtri] = curb
        pd, _ = self.path_tree.query(cen[:, :2])
        keep &= (pd > layer.band[0]) & (pd <= layer.band[1])
        F = F[keep]
        if len(F):
            F = F[drop_small_components(F, len(V), layer.min_tris)]
        if not len(F):
            return
        V, F, L, fixed = compact(V, F, L, fixed)
        V = taubin(V, F, fixed)
        self.timing["mesh"] += time.time() - tm
        # colours
        tc0 = time.time()
        N = vertex_normals(V, F)
        side = R * layer.vs
        centre = (np.array([rx, ry]) + 0.5) * side
        if self.photos is not None:
            C, has = self.photos.colour(V, N, centre, float(layer.max_range.max()) if layer.name == "near" else 60.0)
        else:
            C, has = np.zeros((len(V), 3), np.uint8), np.zeros(len(V), bool)
        C, has = fill_colours(C, has, F)
        self.stats["uncoloured"] = self.stats.get("uncoloured", 0) + int((~has).sum())
        self.stats["coloured"] = self.stats.get("coloured", 0) + int(has.sum())
        from pipeline.semantics.common import class_rgb
        C[~has] = class_rgb()[L[~has]]
        self.timing["colour"] += time.time() - tc0
        td = time.time()
        n_in = len(F)
        area = side * side
        share = 0.8 if layer.name == "near" else 0.2
        band_area = 2 * (self.near_radius if layer.name == "near" else 95.0) * 1000
        budget = max(200, int(self.budget_km * share / band_area * area))
        V, F, L, C, fixed = decimate(V, F, L, C, fixed, layer.vs, budget)
        self.timing["decimate"] += time.time() - td
        if not len(F):
            return
        self.meshes[layer.name].append(dict(V=V, F=F, L=L, C=C, fixed=fixed, region=(rx, ry), tris_in=n_in))

    def _ground_map(self, P, A):
        """Record flat ground samples in 1 m cells; return a function giving the local ground height (the lowest
        cell median in the 3x3 neighbourhood, so a curb top is measured from the road below it)."""
        if len(P):
            cell = np.floor(P[:, :2]).astype(np.int64)
            key = cell[:, 0] * 1_000_003 + cell[:, 1]
            u, inv = np.unique(key, return_inverse=True)
            for k, zs in zip(u, np.split(P[np.argsort(inv, kind="stable"), 2], np.cumsum(np.bincount(inv))[:-1])):
                self.ground.setdefault(int(k), []).append(float(np.median(zs)))

        def at(Q):
            c = np.floor(Q[:, :2]).astype(np.int64)
            out = np.full(len(Q), np.nan)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    k = (c[:, 0] + dx) * 1_000_003 + (c[:, 1] + dy)
                    z = np.array([min(self.ground[int(x)]) if int(x) in self.ground else np.nan for x in k])
                    out = np.fmin(out, z)
            return np.where(np.isfinite(out), out, -1e9)    # unknown ground: never call a face a curb
        return at

    # -- massing --------------------------------------------------------------------------------------
    def massing(self, depth=10.0, cell=0.5, min_height=2.0, min_verts=30, min_area=40.0):
        """Buildings as blocks: building-class vertices are rasterised in xy, split into 8-connected components
        (after a 1 m closing), each footprint is the convex hull of its points and the same points pushed
        `depth` metres away from the drive path (the camera sees only the street face), simplified, and extruded
        from the local ground to the observed top (98th percentile height) with a flat roof."""
        from scipy import ndimage
        from scipy.spatial import ConvexHull
        P = [m["V"][m["L"] == BUILDING] for ms in self.meshes.values() for m in ms]
        P = np.concatenate(P) if P else np.zeros((0, 3))
        if len(P) < min_verts:
            return None
        lo = np.floor(P[:, :2].min(0) / cell).astype(int) - 4
        ij = np.floor(P[:, :2] / cell).astype(int) - lo
        occ = np.zeros(ij.max(0) + 5, bool)
        occ[ij[:, 0], ij[:, 1]] = True
        occ = ndimage.binary_closing(occ, np.ones((3, 3)), iterations=2) | occ
        lab, n = ndimage.label(occ, np.ones((3, 3)))
        comp = lab[ij[:, 0], ij[:, 1]]
        from scipy.spatial import cKDTree
        # the measured building surface, sampled densely (decimated vertices are up to a cell apart)
        rng = np.random.default_rng(0)
        Q = [sample_mesh(m["V"], m["F"][tri_class(m["L"], m["F"]) == BUILDING], 16, rng)[0]
             for ms in self.meshes.values() for m in ms if (tri_class(m["L"], m["F"]) == BUILDING).any()]
        S_ = np.concatenate(Q + [np.zeros((0, 3))])
        seen = cKDTree(np.concatenate((S_, P)))
        # measured building area per component (16 samples per m2)
        sij = np.floor(S_[:, :2] / cell).astype(int) - lo
        okij = np.all((sij >= 0) & (sij < np.array(occ.shape)), 1)
        area = np.bincount(lab[sij[okij, 0], sij[okij, 1]], minlength=n + 1) / 16.0
        Vs, Fs = [], []
        nv = 0
        blocks = []
        for c in range(1, n + 1):
            Q = P[comp == c]
            if len(Q) < min_verts or area[c] < min_area:
                continue
            gz = self._ground_at(Q[:, :2])
            z0 = float(np.nanmedian(gz)) if np.isfinite(gz).any() else float(Q[:, 2].min())
            top = float(np.percentile(Q[:, 2], 98))
            if top - z0 < min_height:
                continue
            _, pi = self.path_tree.query(Q[:, :2])
            away = Q[:, :2] - self.path[pi, :2]
            away /= np.maximum(np.linalg.norm(away, axis=1), 1e-9)[:, None]
            pts = np.concatenate((Q[:, :2], Q[:, :2] + away * depth))
            try:
                h = ConvexHull(pts)
            except Exception:
                continue
            poly = simplify_ring(pts[h.vertices], 0.25)
            if len(poly) < 3:
                continue
            # never over the road: a block whose footprint reaches within 4 m of the drive path is dropped
            from matplotlib.path import Path as MPath
            near_path = self.path[self.path_tree.query_ball_point(poly.mean(0), float(np.ptp(poly, 0).max()) + 4)]
            if len(near_path) and (MPath(poly).contains_points(near_path[:, :2]).any()
                                   or ring_distance(poly, near_path[:, :2]).min() < 4.0):
                continue
            v, f = extrude(poly, z0, top, piece=1.0)
            # observed geometry wins: pieces of the block within 0.6 m of a measured building surface are left out
            far = seen.query(v[f].mean(1), distance_upper_bound=0.75)[0] > 0.75
            far = np.repeat(far[0::2] & far[1::2], 2)        # whole quads (faces come in pairs)
            f = f[far]
            if not len(f):
                continue
            used = np.unique(f)
            remap = np.full(len(v), -1)
            remap[used] = np.arange(len(used))
            v, f = v[used], remap[f]
            Vs.append(v)
            Fs.append(f + nv)
            nv += len(v)
            blocks.append(dict(footprint=len(poly), z0=round(z0, 2), height=round(top - z0, 2), triangles=int(len(f))))
        if not Vs:
            return None
        V = np.concatenate(Vs)
        F = np.concatenate(Fs)
        from pipeline.semantics.common import class_rgb
        L = np.full(len(V), BUILDING, np.uint8)
        C = np.tile(class_rgb()[BUILDING], (len(V), 1))
        self.stats["massing"] = blocks
        return dict(V=V, F=F, L=L, C=C, fixed=np.zeros(len(V), bool))

    def _ground_at(self, xy):
        c = np.floor(xy).astype(np.int64)
        k = c[:, 0] * 1_000_003 + c[:, 1]
        return np.array([np.median(self.ground[int(x)]) if int(x) in self.ground else np.nan for x in k])


def ring_distance(poly, Q):
    """Distance of points Q (n,2) to the edges of a closed polygon."""
    a = poly
    b = np.roll(poly, -1, 0)
    ab = b - a
    t = np.clip(np.einsum("nec,ec->ne", Q[:, None, :] - a[None], ab) / np.maximum((ab ** 2).sum(1), 1e-12), 0, 1)
    p = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(Q[:, None, :] - p, axis=2).min(1)


def simplify_ring(P, tol):
    """Drop ring vertices closer than tol to the line through their neighbours (repeat until stable)."""
    P = np.asarray(P, float)
    changed = True
    while changed and len(P) > 3:
        changed = False
        for i in range(len(P)):
            a, b, c = P[i - 1], P[i], P[(i + 1) % len(P)]
            ab = c - a
            L = np.hypot(*ab)
            d = abs(ab[0] * (b[1] - a[1]) - ab[1] * (b[0] - a[0])) / max(L, 1e-9)
            if d < tol or np.hypot(*(b - a)) < tol:
                P = np.delete(P, i, 0)
                changed = True
                break
    return P


def extrude(poly, z0, z1, piece=None):
    """Counter-clockwise footprint polygon -> walls + flat roof, unshared vertices per quad (flat shading). With
    `piece` (m) walls and roof are cut into pieces of about that size, so parts can be dropped one by one."""
    from matplotlib.path import Path as MPath
    poly = np.asarray(poly, float)
    if np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]) < 0:
        poly = poly[::-1]
    V, F = [], []

    def quad(a, b, c, d):
        k = len(V)
        V.extend([a, b, c, d])
        F.extend([[k, k + 1, k + 2], [k, k + 2, k + 3]])

    nzs = 1 if piece is None else max(1, int(np.ceil((z1 - z0) / piece)))
    zs = np.linspace(z0, z1, nzs + 1)
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        ns = 1 if piece is None else max(1, int(np.ceil(np.hypot(*(b - a)) / piece)))
        for u in range(ns):
            p, q = a + (b - a) * u / ns, a + (b - a) * (u + 1) / ns
            for w in range(nzs):
                quad([p[0], p[1], zs[w]], [q[0], q[1], zs[w]], [q[0], q[1], zs[w + 1]], [p[0], p[1], zs[w + 1]])
    if piece is None:
        k = len(V)
        V.extend([[p[0], p[1], z1] for p in poly])
        F.extend([[k, k + i, k + i + 1] for i in range(1, len(poly) - 1)])   # convex: a fan
    else:
        path = MPath(poly)
        lo, hi = poly.min(0), poly.max(0)
        xs = np.arange(lo[0], hi[0] + piece, piece)
        ys = np.arange(lo[1], hi[1] + piece, piece)
        for x in xs[:-1]:
            for y in ys[:-1]:
                if path.contains_point((x + piece / 2, y + piece / 2)):
                    quad([x, y, z1], [x + piece, y, z1], [x + piece, y + piece, z1], [x, y + piece, z1])
    return np.array(V, float), np.array(F, np.int64)


# ------------------------------------------------------------------------------------------------
# Output (N7)


def weld(V, F, fixed, q=1e-4):
    """Merge seam vertices that coincide (to q metres)."""
    idx = np.nonzero(fixed)[0]
    if not len(idx):
        return V, F
    key = np.round(V[idx] / q).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    remap = np.arange(len(V))
    remap[idx] = idx[first[inv.ravel()]]
    F = remap[F]
    used = np.zeros(len(V), bool)
    used[F.ravel()] = True
    r2 = np.cumsum(used) - 1
    return V[used], r2[F]


def write_surface(scene, surf, chunk_m=51.2):
    out = Path(scene) / "semantics"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("surface-*.bin"):
        old.unlink()
    chunks = []
    groups = {}
    for name, ms in surf.meshes.items():
        for m in ms:
            c = np.floor(m["V"][:, :2].mean(0) / chunk_m).astype(int)
            # vegetation and street furniture go to their own chunks ("<layer>-objects"): they are reconstructed
            # per instance elsewhere, so the viewer leaves these out by default instead of drawing them twice
            obj = np.isin(tri_class(m["L"], m["F"]), OBJECT_CLASSES)
            for part, sel in ((name, ~obj), (name + "-objects", obj)):
                if sel.any():
                    sub = dict(m, F=m["F"][sel])
                    sub["V"], sub["F"], sub["L"], sub["C"], sub["fixed"] = compact(m["V"], m["F"][sel], m["L"], m["C"], m["fixed"])
                    groups.setdefault((part, int(c[0]), int(c[1])), []).append(sub)
    mass = surf.massing()
    if mass is not None:
        groups[("massing", 0, 0)] = [mass]
    tris = {}
    for (name, cx, cy), ms in sorted(groups.items()):
        offs = np.cumsum([0] + [len(m["V"]) for m in ms])
        V = np.concatenate([m["V"] for m in ms])
        F = np.concatenate([m["F"] + o for m, o in zip(ms, offs)])
        L = np.concatenate([m["L"] for m in ms])
        C = np.concatenate([m["C"] for m in ms])
        fx = np.concatenate([m["fixed"] for m in ms])
        keep_attr = np.arange(len(V))
        V2, F2 = weld(V, F, fx)
        if len(V2) != len(V):        # carry attributes through the weld
            idx = np.nonzero(fx)[0]
            key = np.round(V[idx] / 1e-4).astype(np.int64)
            _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
            remap = np.arange(len(V))
            remap[idx] = idx[first[inv.ravel()]]
            used = np.zeros(len(V), bool)
            used[remap[F].ravel()] = True
            keep_attr = np.nonzero(used)[0]
        V, F, L, C = V2, F2, L[keep_attr], C[keep_attr]
        Vw = V + surf.anchor
        origin = np.floor(Vw.min(0))
        fname = f"surface-{name}-{len(chunks)}.bin"
        buf = b"".join([
            (Vw - origin).astype("<f4").tobytes(),
            np.ascontiguousarray(C, np.uint8).tobytes(),
            np.ascontiguousarray(L, np.uint8).tobytes(),
            F.astype("<u4").tobytes(),
        ])
        atomic_write_bytes(out / fname, buf)
        chunks.append(dict(file=fname, layer=name, origin=[float(x) for x in origin],
                           bounds=[[round(float(x), 3) for x in Vw.min(0)], [round(float(x), 3) for x in Vw.max(0)]],
                           vertices=int(len(V)), triangles=int(len(F)), predicted=name == "massing"))
        tris[name] = tris.get(name, 0) + int(len(F))
    surf.stats["triangles"] = tris
    surf.stats["triangles_per_km"] = int(sum(tris.values()) / max(surf.path_km, 1e-3))
    surf.stats["triangles_before_decimation"] = {k: int(sum(m["tris_in"] for m in ms)) for k, ms in surf.meshes.items()}
    doc = dict(format="dashsplat-surface", version=1, colors="photo" if surf.photos and surf.photos.enabled else "class",
               voxel=dict(near=surf.layers[0].vs, far=surf.layers[1].vs), near_radius=surf.near_radius,
               classes=[dict(id=i, name=n, color=c) for i, n, c in CLASSES], chunks=chunks, stats=surf.stats)
    atomic_write_json(out / "surface.json", doc, indent=1)
    return doc


def read_surface(scene):
    """Chunks of an N7 surface as (layer, V world (n,3) float64, F (m,3), rgb, class)."""
    d = Path(scene) / "semantics"
    doc = json.loads((d / "surface.json").read_text())
    out = []
    for c in doc["chunks"]:
        b = (d / c["file"]).read_bytes()
        nv, nt = c["vertices"], c["triangles"]
        V = np.frombuffer(b, "<f4", nv * 3, 0).reshape(-1, 3).astype(np.float64) + np.array(c["origin"])
        C = np.frombuffer(b, np.uint8, nv * 3, nv * 12).reshape(-1, 3)
        L = np.frombuffer(b, np.uint8, nv, nv * 15)
        F = np.frombuffer(b, "<u4", nt * 3, nv * 16).reshape(-1, 3).astype(np.int64)
        out.append((c["layer"], V, F, C, L))
    return doc, out


# ------------------------------------------------------------------------------------------------
# Evaluation


def sample_mesh(V, F, density, rng):
    """Points on the triangles, about `density` per m2 (at least one per triangle)."""
    _, a = face_normals(V, F)
    k = np.maximum(1, rng.poisson(a * density))
    fi = np.repeat(np.arange(len(F)), k)
    u, v = rng.random(len(fi)), rng.random(len(fi))
    s = u + v > 1
    u[s], v[s] = 1 - u[s], 1 - v[s]
    A, Bv, Cv = V[F[fi, 0]], V[F[fi, 1]], V[F[fi, 2]]
    return A + (Bv - A) * u[:, None] + (Cv - A) * v[:, None], fi


def voxel_faces(origin, vs, ijk, n_per_edge=3):
    """Points on the exposed faces of a voxel set (the surface of drawing the voxels as boxes)."""
    key = set(map(tuple, ijk.tolist()))
    g = (np.arange(n_per_edge) + 0.5) / n_per_edge
    pts = []
    for ax in range(3):
        for sgn in (-1, 1):
            off = np.zeros(3, int)
            off[ax] = sgn
            nb = ijk + off
            exposed = np.array([tuple(x) not in key for x in nb.tolist()])
            e = ijk[exposed]
            if not len(e):
                continue
            o1, o2 = [a for a in range(3) if a != ax]
            A, Bg = np.meshgrid(g, g, indexing="ij")
            local = np.zeros((A.size, 3))
            local[:, ax] = 0.5 + 0.5 * sgn
            local[:, o1], local[:, o2] = A.ravel(), Bg.ravel()
            pts.append((e[:, None, :] + local[None]).reshape(-1, 3))
    return origin + np.concatenate(pts) * vs if pts else np.zeros((0, 3))


def chamfer(A, Bp):
    from scipy.spatial import cKDTree
    da, _ = cKDTree(Bp).query(A, workers=2)
    db, _ = cKDTree(A).query(Bp, workers=2)
    pct = lambda x: dict(mean=round(float(x.mean()), 3), median=round(float(np.median(x)), 3),
                         p90=round(float(np.percentile(x, 90)), 3))
    return dict(accuracy=pct(da), completeness=pct(db), chamfer=round(float(da.mean() + db.mean()) / 2, 3))


def score(scene, truth_npz, fused_npz=None, near_radius=25.0, classes=(2, 3, 4, 8), path=None):
    """Chamfer distances of the surface (near layer, non-ground classes, within near_radius of the path) against
    the surfaces of the truth voxels (exposed faces). With fused_npz, the same for the fused voxels drawn as
    boxes (what Clean mode drew before), for comparison."""
    from pipeline.semantics.common import load_voxels
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(0)
    doc, chunks = read_surface(scene)
    V = [ch for ch in chunks if ch[0] != "massing"]
    pts, labs = [], []
    for _, Vv, F, _, L in V:
        p, fi = sample_mesh(Vv, F, 100, rng)
        pts.append(p)
        labs.append(tri_class(L, F)[fi])
    S = np.concatenate(pts)
    SL = np.concatenate(labs)
    tree = cKDTree(path[:, :2]) if path is not None else None

    def near(P):
        return tree.query(P[:, :2])[0] <= near_radius if tree is not None else np.ones(len(P), bool)

    t = load_voxels(truth_npz)
    tm = np.isin(t["label"], classes)
    T = voxel_faces(t["origin"], t["voxel_size"], t["ijk"][tm])
    T = T[near(T)]
    S = S[np.isin(SL, classes)]
    S = S[near(S)]
    out = dict(surface=chamfer(S, T))
    if fused_npz is not None:
        f = load_voxels(fused_npz)
        fm = np.isin(f["label"], classes) & (f["conf"] >= 0.3)
        Fb = voxel_faces(f["origin"], f["voxel_size"], f["ijk"][fm])
        Fb = Fb[near(Fb)]
        out["voxel_boxes"] = chamfer(Fb, T)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--scene", required=True, type=Path, help="viewer scene folder (writes <scene>/semantics/)")
    ap.add_argument("--near-voxel", type=float, default=0.08)
    ap.add_argument("--far-voxel", type=float, default=0.25)
    ap.add_argument("--near-radius", type=float, default=25.0, help="near surface kept within this path distance")
    ap.add_argument("--near-range", type=float, default=35.0, help="max depth range for the near layer")
    ap.add_argument("--far-depth", type=float, default=60.0, help="max depth range for the far layer")
    ap.add_argument("--far-range", type=float, default=120.0, help="far layer range for building / vegetation")
    ap.add_argument("--stride", type=int, default=2, help="pixel stride, near layer")
    ap.add_argument("--far-stride", type=int, default=4)
    ap.add_argument("--budget", type=float, default=1.5e6, help="triangles per km of drive")
    ap.add_argument("--no-colour", action="store_true", help="skip photo colours (class colours only)")
    ap.add_argument("--trunc-rel", type=float, default=0.025,
                    help="truncation as a share of depth (at least 3 voxels); ~0.08 for monocular depth")
    ap.add_argument("--trunc-max", type=float, default=0.6, help="largest near-layer truncation (m); far: twice")
    ap.add_argument("--cams", default=None)
    ap.add_argument("--t0", type=float, default=None)
    ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--truth", type=Path, default=None, help="truth voxels.npz: Chamfer scores into surface.json")
    a = ap.parse_args(argv)
    s = Surface(a.root.resolve(), a.near_voxel, a.far_voxel, a.near_radius, a.near_range, a.far_depth, a.far_range,
                a.stride, a.far_stride, budget_km=a.budget, colours=not a.no_colour,
                cams=a.cams.split(",") if a.cams else None, trunc_rel=a.trunc_rel, trunc_max=a.trunc_max, t0=a.t0, t1=a.t1)
    s.run()
    doc = write_surface(a.scene, s)
    if a.truth:
        fused = a.root / "maps/semantics/voxels.npz"
        sc = score(a.scene, a.truth, fused if fused.exists() else None, s.near_radius, path=s.path + s.anchor)
        doc["stats"]["vs_truth"] = sc
        atomic_write_json(Path(a.scene) / "semantics/surface.json", doc, indent=1)
    print(json.dumps(doc["stats"], indent=1))


if __name__ == "__main__":
    main()
