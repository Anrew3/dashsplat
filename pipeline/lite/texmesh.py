"""Photo-textured meshes for what a flat ground atlas and soft splats draw badly: curbs (vertical face + top) and
planar structures (fences, walls, building facades), with per-triangle view selection over every keyframe of the
window, exposure levelling and one packed WebP texture atlas per chunk. Trees stay splats; the ground is the
photo atlas draped on the height field (pipeline/lite/ground3d.py).

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pipeline.lite.texmesh --root $RS --t0 20 --t1 30 \
        --work $RS/work-texture --scene $SCENE [--facades] [--chunk-m 50]

Inputs: the lite $RS (rig, poses, keyframes, full-resolution keyframe JPEGs, masks/semantic + dyn, depth),
<work>/heightfield.npz and <work>/curbs.json (pipeline/lite/heightfield.py), optionally <scene>/ground/atlas.json
(per-camera exposure gains of the ground atlas, so mesh textures match the ground).

Output (format "dashsplat-texmesh" v1, see TEXTURE.md): <scene>/texmesh/texmesh.json and per chunk
<id>.bin + <id>.webp. texmesh.json is rewritten after every finished chunk (sliding window along the path), so a
viewer can open the first chunks while later ones build.

Geometry
- Curbs: for each curb line of curbs.json with `curb: true`, a vertical face from the road height to the top height
  along the line (0.5 m segments) and a 0.25 m wide top strip at the top height on the sidewalk side.
- Facades: structure pixels (Cityscapes building / wall / fence) of every keyframe are lifted with the depth into
  a 10 cm xy density image within 25 m of the path; probabilistic Hough line segments (>= 2.5 m) on it are vertical
  planes, trimmed to the points' extent along the segment, from the ground height (height field) to the 90th
  percentile of the points' heights (capped at 12 m), cut into 0.5 m quads. Monocular depth scatters a fence's
  points along the viewing rays; the plane sits at the density ridge, which is far steadier than a TSDF of the
  same points (TEXTURE.md: torn sheets).

Texturing
1. Every keyframe view (all lenses) within 35 m of a chunk projects the mesh; a triangle-id buffer on the 724x469
   grid (pipeline/lite/raster.py) gives self-occlusion; a view is valid for a triangle when >= 50 % of its pixels
   win the z-test, its centroid is not on sky / a mover (classes 10-18 or a dyn track), the depth map does not put
   something (trees, poles: splat-only content) clearly in front (depth < 0.8 z - 0.3 m), and it faces the camera
   (cos > 0.15).
2. Data term = log(projected area in native pixels) (resolution x frontality in one number) + log(sharpness), the
   sharpness being the local Laplacian energy of the view at the centroid relative to the best view (motion blur
   on the side lenses at speed); smoothness: ICM over edge neighbours, a label change costs --smooth.
3. Exposure: per-camera, per-channel gains of the ground atlas (atlas.json), then a per-view gain from the
   triangles that several views see (least squares in log space, pulled to 1).
4. Charts = edge-connected triangles with the same view; each chart's crop of the full-resolution JPEG (bounding
   box + 2 px gutter of real image) is resized to at most --max-ppm texels per metre and shelf-packed into one
   atlas (<= --atlas px square, shrunk until it fits); UVs are the vertices' projected pixel positions mapped into
   the atlas, so the photo is exact at the vertices.
"""
import argparse, io, json, math, sys, time
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common import rig as crig  # noqa: E402
from pipeline.lite.common import GRID, atomic_write_bytes, atomic_write_json  # noqa: E402
from pipeline.lite.heightfield import CAMS, Path2D, grid_rays, list_views, path_samples  # noqa: E402
from pipeline.lite.ground3d import HeightField  # noqa: E402
from pipeline.lite.raster import rasterize  # noqa: E402

KIND = {"curb_face": 1, "curb_top": 2, "facade": 3}
STRUCT = (2, 3, 4)


# ------------------------------------------------------------------ geometry
def curb_mesh(curbs, top_w=0.25):
    P, F, K = [], [], []
    for L in curbs["lines"]:
        if not L.get("curb", True):
            continue
        pts = np.array(L["points"], np.float64)
        top = np.array(L["top"], np.float64)
        nrm = np.array(L["toward_top"], np.float64)
        n = len(pts)
        b = pts.copy()
        t = np.c_[pts[:, :2], top]
        t2 = np.c_[pts[:, :2] + nrm * top_w, top]
        o = sum(len(p) for p in P)
        P.append(np.concatenate([b, t, t2]))
        for k in range(n - 1):
            i0, i1 = o + k, o + k + 1
            j0, j1 = o + n + k, o + n + k + 1
            q0, q1 = o + 2 * n + k, o + 2 * n + k + 1
            F += [[i0, i1, j1], [i0, j1, j0], [j0, j1, q1], [j0, q1, q0]]
            K += [KIND["curb_face"]] * 2 + [KIND["curb_top"]] * 2
    if not P:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0, np.uint8)
    P = np.concatenate(P)
    F = np.array(F, np.int64)
    # orient: face normals of the vertical faces point to the road (away from toward_top), tops up
    return P, F, np.array(K, np.uint8)


def structure_points(root, views, rig, traj, depth_dir, path, radius=25.0, max_range=30.0, stride=3):
    pts = []
    rays = {}
    for c, n, t in views:
        if c not in rays:
            rays[c] = grid_rays(rig[c])
        lab = cv2.imread(str(root / f"masks/semantic/{c}/{n:06d}.png"), cv2.IMREAD_UNCHANGED)
        z = np.load(depth_dir / c / f"{n:06d}.npy").astype(np.float32)
        ok = np.isin(lab, STRUCT) & (z > 0.5) & (z < max_range) & rays[c][1]
        sl = (slice(1, None, stride), slice(1, None, stride))
        ok = ok[sl]
        if not ok.any():
            continue
        Xc = rays[c][0][sl][ok] * z[sl][ok][:, None]
        T = crig.T_world_cam(rig[c], t, trajectory=traj)
        X = Xc @ T[:3, :3].T + T[:3, 3]
        _, _, d = path.project(X[:, :2])
        pts.append(X[d < radius].astype(np.float32))
    return np.concatenate(pts) if pts else np.zeros((0, 3), np.float32)


def facade_mesh(X, H, cell=0.1, min_len=2.5, quad=0.5, max_h=12.0, min_pts=150, accept=None):
    if len(X) < min_pts:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0, np.uint8), []
    lo = X[:, :2].min(0) - 1
    ij = ((X[:, :2] - lo) / cell).astype(int)
    shape = ij.max(0) + 2
    D = np.zeros((shape[1], shape[0]), np.float32)
    np.add.at(D, (ij[:, 1], ij[:, 0]), 1)
    Ds = ndimage.gaussian_filter(D, 1.0)
    thr = max(np.percentile(Ds[Ds > 0], 75), 1.0)
    B = ((Ds > thr) * 255).astype(np.uint8)
    segs = cv2.HoughLinesP(B, 1, np.pi / 180, threshold=25, minLineLength=int(min_len / cell), maxLineGap=int(1.0 / cell))
    if segs is None:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0, np.uint8), []
    segs = segs.reshape(-1, 4).astype(np.float64)
    tree = cKDTree(X[:, :2])
    cand = []
    for x0, y0, x1, y1 in segs:
        a = lo + (np.array([x0, y0]) + 0.5) * cell
        b = lo + (np.array([x1, y1]) + 0.5) * cell
        L = np.linalg.norm(b - a)
        if L < min_len:
            continue
        d = (b - a) / L
        idx = tree.query_ball_point((a + b) / 2, L / 2 + 0.5)
        if len(idx) < min_pts:
            continue
        Q = X[idx]
        rel = Q[:, :2] - a
        along = rel @ d
        perp = rel @ np.array([-d[1], d[0]])
        m = (np.abs(perp) < 0.35) & (along > -0.5) & (along < L + 0.5)
        if m.sum() < min_pts:
            continue
        # recentre the plane on the points' median offset, trim to their extent
        off = np.median(perp[m])
        s0, s1 = np.percentile(along[m], [3, 97])
        if s1 - s0 < min_len:
            continue
        a2 = a + d * s0 + np.array([-d[1], d[0]]) * off
        b2 = a + d * s1 + np.array([-d[1], d[0]]) * off
        top = float(np.percentile(Q[m, 2], 90))
        cand.append(dict(a=a2, b=b2, top=top, support=int(m.sum()), dir=d))
    # non-maximum suppression: drop segments near-parallel and overlapping a better one
    cand.sort(key=lambda c: -c["support"])
    keep = []
    for c in cand:
        dup = False
        for k in keep:
            if abs(np.dot(c["dir"], k["dir"])) < math.cos(math.radians(12)):
                continue
            mid = (c["a"] + c["b"]) / 2
            rel = mid - k["a"]
            perp = abs(rel @ np.array([-k["dir"][1], k["dir"][0]]))
            al = rel @ k["dir"]
            if perp < 0.6 and -1 < al < np.linalg.norm(k["b"] - k["a"]) + 1:
                dup = True
                break
        if not dup:
            keep.append(c)
    P, F, planes = [], [], []
    for c in keep:
        L = np.linalg.norm(c["b"] - c["a"])
        nu = max(1, int(round(L / quad)))
        s = np.linspace(0, 1, nu + 1)
        xy = c["a"][None] + s[:, None] * (c["b"] - c["a"])[None]
        g = H(xy[:, 0], xy[:, 1])
        top = min(c["top"], max_h)
        if top - g.max() < 0.8:
            continue
        score = None
        if accept is not None:
            ok, score = accept(c["a"], c["b"], g, top)
            if not ok:
                continue
        nv = max(1, int(round((top - g.min()) / quad)))
        o = sum(len(p) for p in P)
        grid = []
        for k in range(nv + 1):
            z = g + (top - g) * k / nv
            grid.append(np.c_[xy, z])
        P.append(np.concatenate(grid))
        W = nu + 1
        for k in range(nv):
            for u in range(nu):
                i00 = o + k * W + u
                F += [[i00, i00 + 1, i00 + W + 1], [i00, i00 + W + 1, i00 + W]]
        planes.append(dict(a=c["a"].round(3).tolist(), b=c["b"].round(3).tolist(), top=round(top, 2),
                           length=round(float(L), 2), support=c["support"], ncc=score))
    if not P:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0, np.uint8), []
    F = np.array(F, np.int64)
    return np.concatenate(P), F, np.full(len(F), KIND["facade"], np.uint8), planes


class PlaneCheck:
    """Photo-consistency of a candidate facade plane: points on it (0.25 m grid) are sampled in up to 8 views that
    see it frontally (cos > 0.3, 3-30 m, not sky / movers); the median normalised cross-correlation over view pairs
    (grey levels of the 724x469 grid images, each view's samples standardised) must reach `min_ncc`, and the median
    share of its samples labelled building / wall / fence must reach `min_label`. A wrong plane (trees, scattered
    depth, a ghost across the road) samples unrelated pixels in each view and scores near 0."""

    def __init__(self, views, path, min_ncc=0.35, min_path_m=2.0, min_label=0.5):
        self.views, self.path, self.min_ncc, self.min_path, self.min_label = views, path, min_ncc, min_path_m, min_label
        self.C = np.array([v.T[:3, 3] for v in views])
        self.cache = {}
        self.log = []

    def grey(self, vi):
        if vi not in self.cache:
            if len(self.cache) > 300:
                self.cache.pop(next(iter(self.cache)))
            v = self.views[vi]
            im = cv2.imread(str(v.root / f"data/drive/frames/{v.c}/{v.n:06d}.jpg"), cv2.IMREAD_REDUCED_GRAYSCALE_2)
            im = cv2.resize(im, GRID, interpolation=cv2.INTER_AREA).astype(np.float32)
            lab = cv2.imread(str(v.root / f"masks/semantic/{v.c}/{v.n:06d}.png"), cv2.IMREAD_UNCHANGED)
            self.cache[vi] = (im, (lab >= 10) & (lab <= 18), np.isin(lab, STRUCT))
        return self.cache[vi]

    def __call__(self, a, b, g, top):
        L = np.linalg.norm(b - a)
        _, _, d = self.path.project(np.stack([a, b, (a + b) / 2]))
        if d.min() < self.min_path:
            return False, None
        su = np.linspace(0.1, 0.9, max(4, int(L / 0.25)))
        xy = a[None] + su[:, None] * (b - a)[None]
        gz = np.interp(su, np.linspace(0, 1, len(g)), g)
        sv = np.linspace(0.1, 0.9, max(3, int((top - gz.min()) / 0.25)))
        Q = np.concatenate([np.c_[xy, gz + (top - gz) * t] for t in sv])
        nrm = np.array([-(b - a)[1], (b - a)[0], 0]) / L
        mid = Q.mean(0)
        dv = mid - self.C
        dist = np.linalg.norm(dv, axis=1)
        cos = np.abs(dv @ nrm) / np.maximum(dist, 1e-9)
        cand = np.nonzero((dist > 3) & (dist < 30) & (cos > 0.3))[0]
        if len(cand) < 2:
            return False, None
        cand = cand[np.argsort(dist[cand] / cos[cand])][:8]
        S, shares = [], []
        for vi in cand:
            v = self.views[vi]
            uv, ok, _ = v.project(Q)
            gq = uv * [GRID[0] / v.cam.width, GRID[1] / v.cam.height]
            ok &= (gq[:, 0] >= 0) & (gq[:, 0] < GRID[0] - 1) & (gq[:, 1] >= 0) & (gq[:, 1] < GRID[1] - 1)
            if ok.mean() < 0.6:
                continue
            im, bad, struct = self.grey(vi)
            gi, gj = gq[:, 1].astype(int).clip(0, GRID[1] - 1), gq[:, 0].astype(int).clip(0, GRID[0] - 1)
            ok &= ~bad[gi, gj]
            shares.append(struct[gi, gj][ok].mean() if ok.any() else 0.0)
            val = cv2.remap(im, gq[:, :1].astype(np.float32), gq[:, 1:].astype(np.float32), cv2.INTER_LINEAR)[:, 0]
            S.append(np.where(ok, val, np.nan))
        if len(S) < 2:
            return False, None
        S = np.array(S)
        nc = []
        for i in range(len(S)):
            for j in range(i + 1, len(S)):
                m = np.isfinite(S[i]) & np.isfinite(S[j])
                if m.sum() < 12:
                    continue
                x, y = S[i][m] - S[i][m].mean(), S[j][m] - S[j][m].mean()
                den = np.sqrt((x * x).sum() * (y * y).sum())
                if den > 1e-6:
                    nc.append(float((x * y).sum() / den))
        if not nc:
            return False, None
        score = float(np.median(nc))
        share = float(np.median(shares))
        self.log.append(score)
        # semantic check: a real facade projects onto building / wall / fence pixels in the views that see it
        return score >= self.min_ncc and share >= self.min_label, round(score, 3)


# ------------------------------------------------------------------ views
class ViewData:
    def __init__(self, root, depth_dir, rig, traj, c, n, t):
        self.c, self.n, self.t = c, n, t
        self.cam = rig[c]
        self.T = crig.T_world_cam(self.cam, t, trajectory=traj)
        self.Ti = np.linalg.inv(self.T)
        self.root, self.depth_dir = root, depth_dir

    def masks(self):
        lab = cv2.imread(str(self.root / f"masks/semantic/{self.c}/{self.n:06d}.png"), cv2.IMREAD_UNCHANGED)
        bad = (lab >= 10) & (lab <= 18)
        dp = self.root / f"masks/dyn/{self.c}/{self.n:06d}.png"
        if dp.exists():
            bad |= cv2.imread(str(dp), cv2.IMREAD_UNCHANGED) > 0
        bad = cv2.dilate(bad.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        zp = self.depth_dir / self.c / f"{self.n:06d}.npy"
        z = np.load(zp).astype(np.float32) if zp.exists() else np.zeros(lab.shape, np.float32)
        return bad, z

    def sharpness(self):
        im = cv2.imread(str(self.root / f"data/drive/frames/{self.c}/{self.n:06d}.jpg"), cv2.IMREAD_REDUCED_GRAYSCALE_2)
        im = cv2.resize(im, GRID, interpolation=cv2.INTER_AREA).astype(np.float32)
        lap = np.abs(cv2.Laplacian(im, cv2.CV_32F, ksize=3))
        return cv2.blur(lap, (9, 9)) + 1.0

    _inner = {}

    def inner(self, uv, margin=24):
        """uv (native px) at least `margin` px inside the lens's calibration mask (no vignette in a crop)."""
        m = ViewData._inner.get(self.c)
        if m is None:
            m = ViewData._inner[self.c] = cv2.erode(self.cam.mask.astype(np.uint8), np.ones((2 * margin + 1,) * 2, np.uint8)) > 0
        x = np.clip(uv[..., 0].astype(int), 0, m.shape[1] - 1)
        y = np.clip(uv[..., 1].astype(int), 0, m.shape[0] - 1)
        return m[y, x] & (uv[..., 0] >= 0) & (uv[..., 1] >= 0) & (uv[..., 0] < m.shape[1]) & (uv[..., 1] < m.shape[0])

    def project(self, P):
        Xc = P @ self.Ti[:3, :3].T + self.Ti[:3, 3]
        uv, ok = self.cam.project(Xc)
        return uv, ok & (Xc[:, 2] > 0.3), Xc


def candidates(views, P, F, min_cos=0.15):
    """-> list of (face idx array, view idx, score array, native uv of the view (V,2))."""
    nrm = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    area_m2 = 0.5 * np.linalg.norm(nrm, axis=1)
    nrm /= np.maximum(2 * area_m2[:, None], 1e-12)
    cen = P[F].mean(1)
    out = []
    sx, sy = None, None
    for vi, v in enumerate(views):
        uv, ok, Xc = v.project(P)
        if not ok.any():
            continue
        cam = v.cam
        sx, sy = GRID[0] / cam.width, GRID[1] / cam.height
        g = uv * [sx, sy]
        ok &= v.inner(uv)
        fok = ok[F].all(1)
        if not fok.any():
            continue
        tri, dep = rasterize(g, Xc[:, 2], F, GRID[0], GRID[1], vvalid=ok)
        cnt = np.bincount(tri[tri >= 0], minlength=len(F))
        U = g[F]
        a_grid = 0.5 * np.abs((U[:, 1, 0] - U[:, 0, 0]) * (U[:, 2, 1] - U[:, 0, 1]) - (U[:, 2, 0] - U[:, 0, 0]) * (U[:, 1, 1] - U[:, 0, 1]))
        cg = U.mean(1)
        ci = np.clip(cg[:, 1].astype(int), 0, GRID[1] - 1)
        cj = np.clip(cg[:, 0].astype(int), 0, GRID[0] - 1)
        inside = fok & (cg[:, 0] >= 0) & (cg[:, 0] < GRID[0]) & (cg[:, 1] >= 0) & (cg[:, 1] < GRID[1])
        vis = inside & ((cnt >= 0.5 * a_grid) & (cnt > 0) | ((a_grid < 2) & (tri[ci, cj] == np.arange(len(F)))))
        if not vis.any():
            continue
        vd = cen - v.T[:3, 3]
        dist = np.linalg.norm(vd, axis=1)
        cos = -(nrm * vd).sum(1) / np.maximum(dist, 1e-9)
        vis &= np.abs(cos) > min_cos
        if not vis.any():
            continue
        bad, zmap = v.masks()
        zc = (cen @ v.Ti[:3, :3].T + v.Ti[:3, 3])[:, 2]
        zd = zmap[ci, cj]
        vis &= ~bad[ci, cj] & ~((zd > 0) & (zd < 0.8 * zc - 0.3))
        if not vis.any():
            continue
        f = np.nonzero(vis)[0]
        a_nat = a_grid[f] / (sx * sy)
        sh = v.sharpness()[ci[f], cj[f]]
        out.append((f, vi, np.log(np.maximum(a_nat, 1e-3)), np.log(sh), uv))
    return out


def face_neighbours(F):
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fi = np.tile(np.arange(len(F)), 3)
    es = np.sort(e, 1)
    key = es[:, 0] * (F.max() + 1) + es[:, 1]
    o = np.argsort(key)
    key, fi = key[o], fi[o]
    same = key[1:] == key[:-1]
    a, b = fi[:-1][same], fi[1:][same]
    nb = np.full((len(F), 3), -1, np.int64)
    fill = np.zeros(len(F), int)
    for x, y in ((a, b), (b, a)):
        for u, w in zip(x, y):
            if fill[u] < 3:
                nb[u, fill[u]] = w
                fill[u] += 1
    return nb


def select_views(nF, cands, nb, smooth=1.0, sharp_w=1.0, iters=6):
    if not cands:
        return np.full(nF, -1), {}
    f = np.concatenate([c[0] for c in cands])
    v = np.concatenate([np.full(len(c[0]), c[1]) for c in cands])
    a = np.concatenate([c[2] for c in cands])
    s = np.concatenate([c[3] for c in cands])
    # sharpness relative to the sharpest view of the same face
    smax = np.full(nF, -np.inf)
    np.maximum.at(smax, f, s)
    score = a + sharp_w * (s - smax[f])
    lab = np.full(nF, -1)
    best = np.full(nF, -np.inf)
    o = np.lexsort((-score, f))
    first = np.ones(len(o), bool)
    first[1:] = f[o][1:] != f[o][:-1]
    lab[f[o][first]] = v[o][first]
    best[f[o][first]] = score[o][first]
    for _ in range(iters):
        nl = np.where(nb >= 0, lab[np.maximum(nb, 0)], -2)
        agree = (nl[f] == v[:, None]).sum(1)
        tot = score + smooth * agree
        o = np.lexsort((-tot, f))
        first = np.ones(len(o), bool)
        first[1:] = f[o][1:] != f[o][:-1]
        lab[f[o][first]] = v[o][first]
    return lab, dict(f=f, v=v, score=score)


def view_gains(views, cands, lab, cam_gain, images_small, P, F, reg=4.0):
    """Per-view RGB gain from faces several views see: log c_v - log c_w ~ g_w - g_v, pulled to 0."""
    nV = len(views)
    cen = P[F].mean(1)
    samples = {}
    for f, vi, *_ in cands:
        v = views[vi]
        uv, ok, _ = v.project(cen[f])
        im = images_small(vi)
        g = uv * [GRID[0] / v.cam.width, GRID[1] / v.cam.height]
        gi = np.clip(g[:, 1].astype(int), 0, GRID[1] - 1)
        gj = np.clip(g[:, 0].astype(int), 0, GRID[0] - 1)
        col = im[gi, gj].astype(np.float32) * cam_gain[v.c]
        good = ok & (col.min(1) > 8) & (col.max(1) < 245)
        for ff, cc in zip(f[good], col[good]):
            samples.setdefault(int(ff), []).append((vi, np.log(cc)))
    rows, rhs = [], []
    for ff, lst in samples.items():
        if len(lst) < 2:
            continue
        for k in range(1, len(lst)):
            (va, la), (vb, lb) = lst[0], lst[k]
            r = np.zeros(nV)
            r[va], r[vb] = 1, -1
            rows.append(r)
            rhs.append(-(la - lb))
    G = np.zeros((nV, 3))
    if rows:
        A = np.concatenate([np.array(rows), np.sqrt(reg) * np.eye(nV)])
        Y = np.concatenate([np.array(rhs), np.zeros((nV, 3))])
        G = np.linalg.lstsq(A, Y, rcond=None)[0]
    return np.exp(np.clip(G, -0.4, 0.4)), len(rows)


# ------------------------------------------------------------------ atlas
def shelf_pack(sizes, W):
    order = np.argsort([-h for w, h in sizes])
    pos = [None] * len(sizes)
    x = y = shelf_h = 0
    for i in order:
        w, h = sizes[i]
        if x + w > W:
            y += shelf_h
            x = shelf_h = 0
        pos[i] = (x, y)
        x += w
        shelf_h = max(shelf_h, h)
    return pos, y + shelf_h


def build_chunk(P, F, K, views, lab, gains, cam_gain, images_full, max_ppm=100.0, atlas=4096, pad=2):
    """-> positions, uvs, kinds, faces (unshared per chart), RGB atlas image, stats."""
    have = lab >= 0
    Fi = np.nonzero(have)[0]
    # charts: edge-connected faces with the same view
    nb = face_neighbours(F)
    a, b = [], []
    for k in range(3):
        m = (nb[:, k] >= 0) & have & have[np.maximum(nb[:, k], 0)] & (lab == lab[np.maximum(nb[:, k], 0)])
        a.append(np.nonzero(m)[0])
        b.append(nb[m, k])
    a, b = np.concatenate(a), np.concatenate(b)
    nch, comp = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(F), len(F))), directed=False)
    charts = {}
    for f in Fi:
        charts.setdefault(comp[f], []).append(f)
    items = []
    for cid, fl in charts.items():
        fl = np.array(fl)
        vi = lab[fl[0]]
        v = views[vi]
        vids = np.unique(F[fl])
        uv, ok, _ = v.project(P[vids])
        if not ok.all():
            continue
        lo = np.floor(uv.min(0)) - pad
        hi = np.ceil(uv.max(0)) + pad
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, [v.cam.width - 1, v.cam.height - 1])
        if (hi <= lo).any():
            continue
        # texels per metre in the photo for this chart
        A_m = 0.5 * np.linalg.norm(np.cross(P[F[fl, 1]] - P[F[fl, 0]], P[F[fl, 2]] - P[F[fl, 0]]), axis=1).sum()
        loc = np.searchsorted(vids, F[fl])
        Q = uv[loc]
        A_px = float(0.5 * np.abs((Q[:, 1, 0] - Q[:, 0, 0]) * (Q[:, 2, 1] - Q[:, 0, 1])
                                  - (Q[:, 2, 0] - Q[:, 0, 0]) * (Q[:, 1, 1] - Q[:, 0, 1])).sum())
        ppm = math.sqrt(max(A_px, 1e-6) / max(A_m, 1e-6))
        s = min(1.0, max_ppm / max(ppm, 1e-6))
        s = min(s, 1024 / max(hi - lo))
        items.append(dict(faces=fl, vi=vi, vids=vids, uv=uv, lo=lo, hi=hi, s=s))
    if not items:
        return None
    scale = 1.0
    for _ in range(30):
        sizes = [(int(math.ceil((it["hi"][0] - it["lo"][0]) * it["s"] * scale)) + 2 * pad,
                  int(math.ceil((it["hi"][1] - it["lo"][1]) * it["s"] * scale)) + 2 * pad) for it in items]
        Wd = min(atlas, max(256, int(2 ** math.ceil(math.log2(math.sqrt(sum(w * h for w, h in sizes) * 1.15))))))
        pos, Ht = shelf_pack(sizes, Wd)
        if Ht <= atlas and max(w for w, h in sizes) <= Wd:
            break
        scale *= 0.85
    Ha = int(2 ** math.ceil(math.log2(max(Ht, 1))))
    img = np.zeros((Ha, Wd, 3), np.uint8)
    used = np.zeros((Ha, Wd), bool)
    Po, UVo, Ko, Fo = [], [], [], []
    off = 0
    for it, (x, y), (w, h) in zip(items, pos, sizes):
        v = views[it["vi"]]
        full = images_full(it["vi"])
        x0, y0 = int(it["lo"][0]), int(it["lo"][1])
        x1, y1 = int(it["hi"][0]) + 1, int(it["hi"][1]) + 1
        crop = full[y0:y1, x0:x1].astype(np.float32) * (cam_gain[v.c] * gains[it["vi"]])[::-1]  # BGR image
        sc = it["s"] * scale
        tw, th = w - 2 * pad, h - 2 * pad
        crop = cv2.resize(np.clip(crop, 0, 255).astype(np.uint8), (max(tw, 1), max(th, 1)), interpolation=cv2.INTER_AREA)
        crop = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        img[y:y + h, x:x + w] = crop[:h, :w]
        used[y:y + h, x:x + w] = True
        fl = it["faces"]
        Fl = np.searchsorted(it["vids"], F[fl])
        u = ((it["uv"][:, 0] - x0) * (tw / max(x1 - x0, 1)) + pad + x) / Wd
        vv = ((it["uv"][:, 1] - y0) * (th / max(y1 - y0, 1)) + pad + y) / Ha
        Po.append(P[it["vids"]])
        UVo.append(np.stack([u, vv], 1))
        Fo.append(Fl + off)
        Ko.append(K[fl])
        off += len(it["vids"])
    if used.any():   # empty atlas space: the charts' mean colour, so filtering never bleeds black into a chart
        img[~used] = img[used].mean(0).astype(np.uint8)
    stats = dict(charts=len(items), atlas=[Wd, Ha], texel_scale=round(scale, 3))
    return np.concatenate(Po), np.concatenate(UVo), np.concatenate(Ko), np.concatenate(Fo), img, stats


def chunk_bytes(Pl, UV, K, F, vkind):
    """float32[V][3] position rel. origin | float32[V][2] uv | uint8[V] kind (+pad to 4) | uint32[T][3]."""
    V = len(Pl)
    pad = (-V) % 4
    return b"".join([Pl.astype("<f4").tobytes(), UV.astype("<f4").tobytes(), vkind.astype(np.uint8).tobytes(),
                     b"\0" * pad, F.astype("<u4").tobytes()])


# ------------------------------------------------------------------ main
def run(root, work, scene, t0, t1, cams=CAMS, chunk_m=50.0, reach_m=35.0, facades=True, smooth=1.0,
        max_ppm=100.0, atlas=4096, quality=88, depth_dir=None, min_ncc=0.45, log=print):
    from PIL import Image
    T0 = time.time()
    root, work, scene = Path(root), Path(work), Path(scene)
    depth_dir = Path(depth_dir) if depth_dir else root / "depth"
    rig = crig.load_rig(root / "calib/rig.json")
    traj = crig.Trajectory(root / "poses/ego.npz")
    cams = [c for c in cams if c in rig]
    Ps, s, _ = path_samples(traj, t0, t1)
    path = Path2D(Ps, s)
    H = HeightField(work / "heightfield.npz", path_xyz=Ps)
    curbs = json.loads((work / "curbs.json").read_text())
    vlist = list_views(root, cams, t0, t1, depth_dir)
    views = [ViewData(root, depth_dir, rig, traj, c, n, t) for c, n, t in vlist]
    vs, _, _ = path.project(np.array([v.T[:2, 3] for v in views]))
    cam_gain = {c: np.ones(3, np.float32) for c in CAMS}
    ap = scene / "ground/atlas.json"
    if ap.exists():
        for c, g in json.loads(ap.read_text()).get("gains", {}).items():
            cam_gain[c] = np.array(g, np.float32)
    # geometry
    Pc, Fc, Kc = curb_mesh(curbs)
    meshes = [(Pc, Fc, Kc)]
    planes = []
    if facades:
        X = structure_points(root, [(v.c, v.n, v.t) for v in views], rig, traj, depth_dir, path)
        chk = PlaneCheck(views, path, min_ncc=min_ncc)
        Pf, Ff, Kf, planes = facade_mesh(X, H, accept=chk)
        nc = np.array(chk.log)
        log(f"facade plane check: {len(nc)} candidates, NCC median {np.median(nc) if len(nc) else 0:.2f}, "
            f"kept {len(planes)} (NCC >= {min_ncc})")
        meshes.append((Pf, Ff, Kf))
        log(f"facades: {len(X)} structure points -> {len(planes)} planes, {len(Ff)} triangles")
    P = np.concatenate([m[0] for m in meshes])
    offs = np.cumsum([0] + [len(m[0]) for m in meshes])
    F = np.concatenate([m[1] + o for m, o in zip(meshes, offs)])
    K = np.concatenate([m[2] for m in meshes])
    log(f"mesh: {len(P)} vertices, {len(F)} triangles (curb {int(np.isin(K, (1, 2)).sum())}, facade "
        f"{int((K == 3).sum())}); {len(views)} views; {time.time() - T0:.0f} s")
    out = scene / "texmesh"
    out.mkdir(parents=True, exist_ok=True)
    cen = P[F].mean(1)
    fs, _, _ = path.project(cen[:, :2])
    doc = {"format": "dashsplat-texmesh", "version": 1, "source": "pipeline/lite/texmesh.py", "window": [t0, t1],
           "kinds": KIND, "chunk_m": chunk_m, "chunks": [], "complete": False, "planes": planes}
    small_cache, full_cache = {}, {}

    def images_small(vi):
        if vi not in small_cache:
            v = views[vi]
            im = cv2.imread(str(root / f"data/drive/frames/{v.c}/{v.n:06d}.jpg"), cv2.IMREAD_REDUCED_COLOR_2)
            small_cache[vi] = cv2.resize(im, GRID, interpolation=cv2.INTER_AREA)[..., ::-1]
        return small_cache[vi]

    def images_full(vi):
        if vi not in full_cache:
            if len(full_cache) > 24:
                full_cache.pop(next(iter(full_cache)))
            v = views[vi]
            full_cache[vi] = cv2.imread(str(root / f"data/drive/frames/{v.c}/{v.n:06d}.jpg"))
        return full_cache[vi]

    stats_all = []
    for ci, c0 in enumerate(np.arange(0, s[-1] + 1e-6, chunk_m)):
        c1 = c0 + chunk_m
        fsel = np.nonzero((fs >= c0) & ((fs < c1) | ((ci + 1) * chunk_m > s[-1])))[0]
        if len(fsel) == 0:
            continue
        T1 = time.time()
        vids = np.unique(F[fsel])
        vmap = -np.ones(len(P), np.int64)
        vmap[vids] = np.arange(len(vids))
        Pk, Fk, Kk = P[vids], vmap[F[fsel]], K[fsel]
        vsel = [i for i in range(len(views)) if c0 - reach_m <= vs[i] <= c1 + reach_m]
        cv_ = [views[i] for i in vsel]
        cands = candidates(cv_, Pk, Fk)
        nb = face_neighbours(Fk)
        lab, _ = select_views(len(Fk), cands, nb, smooth=smooth)
        small_cache.clear()
        g, n_pairs = view_gains(cv_, cands, lab, cam_gain, images_small, Pk, Fk)
        res = build_chunk(Pk, Fk, Kk, cv_, lab, g, cam_gain, images_full, max_ppm=max_ppm, atlas=atlas)
        full_cache.clear()
        if res is None:
            continue
        Po, UV, Ko, Fo, img, st = res
        origin = np.floor(Po.min(0)).astype(np.float64)
        cid = f"tm-{ci}"
        vk = np.zeros(len(Po), np.uint8)
        vk[Fo.ravel()] = np.repeat(Ko, 3)
        atomic_write_bytes(out / f"{cid}.bin", chunk_bytes(Po - origin, UV, Ko, Fo, vk))
        b = io.BytesIO()
        Image.fromarray(img[..., ::-1]).save(b, "WEBP", quality=quality, method=4)
        atomic_write_bytes(out / f"{cid}.webp", b.getvalue())
        used = np.bincount(lab[lab >= 0], minlength=len(cv_))
        st.update(dict(id=cid, file=f"{cid}.bin", texture=f"{cid}.webp", origin=origin.round(3).tolist(),
                       bounds=[Po.min(0).round(3).tolist(), Po.max(0).round(3).tolist()], vertices=len(Po),
                       triangles=len(Fo), s=[round(float(c0), 1), round(float(c1), 1)],
                       textured_share=round(float((lab >= 0).mean()), 3), views_considered=len(cv_),
                       views_used=int((used > 0).sum()), gain_pairs=n_pairs, texture_bytes=b.tell(),
                       kinds={k: int((Ko == v).sum()) for k, v in KIND.items()},
                       lens_share={c: round(float(sum(used[i] for i in range(len(cv_)) if cv_[i].c == c) / max(used.sum(), 1)), 3)
                                   for c in cams},
                       seconds=round(time.time() - T1, 1)))
        doc["chunks"].append(st)
        stats_all.append(st)
        atomic_write_json(out / "texmesh.json", doc, indent=1)   # incremental: early chunks are usable
        log(f"  chunk {cid} s {c0:.0f}-{c1:.0f} m: {len(Fo)} tris, {st['charts']} charts, atlas {st['atlas']}, "
            f"{b.tell() / 1e3:.0f} kB, textured {st['textured_share']:.0%}, {st['seconds']} s")
    doc["complete"] = True
    doc["seconds"] = round(time.time() - T0, 1)
    atomic_write_json(out / "texmesh.json", doc, indent=1)
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True, help="dir with heightfield.npz + curbs.json")
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--depth", type=Path)
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=60.0)
    ap.add_argument("--cams", default=",".join(CAMS))
    ap.add_argument("--chunk-m", type=float, default=50.0)
    ap.add_argument("--reach-m", type=float, default=35.0)
    ap.add_argument("--smooth", type=float, default=1.0)
    ap.add_argument("--max-ppm", type=float, default=100.0, help="texels per metre cap (100 = 1 cm)")
    ap.add_argument("--atlas", type=int, default=4096)
    ap.add_argument("--facades", action="store_true", help="also planar facades (off by default on the lite tier: "
                    "TEXTURE.md, per-triangle patchwork on monocular-depth planes)")
    ap.add_argument("--min-ncc", type=float, default=0.45, help="facade plane photo-consistency threshold")
    a = ap.parse_args(argv)
    doc = run(a.root, a.work, a.scene, a.t0, a.t1, a.cams.split(","), a.chunk_m, a.reach_m, a.facades,
              a.smooth, a.max_ppm, a.atlas, depth_dir=a.depth, min_ncc=a.min_ncc)
    print(json.dumps({k: v for k, v in doc.items() if k not in ("chunks", "planes")}))


if __name__ == "__main__":
    main()
