"""Lane / road-marking extraction from the ground atlas (interface N4).

Classical computer vision, no learned model.  The atlas tiles (pipeline/groundtex/FORMAT.md) are mosaicked into a
single top-down raster at a 4 cm working pitch, only *observed* texels (provenance 255, alpha > 0) are kept, paint is
found with a white top-hat on luminance plus a yellow test in HSV, and the paint is turned into polylines:

  paint mask -> crosswalk stripe groups (closed polygons)
             -> skeleton, split at junctions into branches
             -> branches chained along their heading (dashes, pieces split by junctions or seams)
             -> chains classified: stop_line / lane_dashed / lane_solid
  road_edge  -> boundary of the asphalt-coloured region next to the markings

Run:  python -m pipeline.semantics.lanes --ground <scene>/ground/ground.json --out maps/semantics/lanes.json
      [--truth lanes_truth.json] [--preview overlay.png]

Mosaic raster: row 0 = south, column 0 = west, texel (col,row) centre = (x0, y0) + PITCH * (col + 0.5, row + 0.5).
A lane_dashed line is ONE polyline through all dashes of the line (gaps are the straight connectors between dashes).
A crosswalk polygon repeats its first point at the end.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

PITCH = 0.04  # working pitch, metres
TILE_M = 10.24

# tunables (metres / degrees unless noted)
TOPHAT_M = 0.8          # white top-hat structuring element; must exceed the widest stripe (stop line / crosswalk bar)
TOPHAT_FLOOR = 25       # luminance floor for the threshold (uint8 levels)
TOPHAT_CAP = 90         # cap for Otsu so a sea of bright paint cannot raise the threshold forever
MIN_AREA_M2 = 0.04
MAX_WIDTH_M = 0.9
MIN_BRANCH_M = 0.24
GAP_MAX_M = 12.5       # dash gaps up to this (inclusive): the common 3 m paint / 9 m gap pattern fits
HEADING_TOL_DEG = 10.0
REAL_GAP_MIN_M = 0.8    # an observed, unpainted gap at least this long is a real dash gap
DASH_MAX_M = 8.0        # painted segments longer than this are not dashes
SINGLE_DASH_MAX_M = 4.5
MIN_LINE_M = 1.0
STOP_MIN_M, STOP_MAX_M = 2.5, 14.0
STOP_PERP_TOL_DEG = 25.0
DP_EPS_M = 0.05


# --------------------------------------------------------------------------------------------------------------
# mosaic

@dataclass
class Tile:
    id: str
    bounds: tuple
    pixels: int
    grid: dict


@dataclass
class Mosaic:
    rgb: np.ndarray            # (H,W,3) uint8
    obs: np.ndarray            # (H,W) bool, observed (alpha>0 and provenance 255)
    sup: np.ndarray            # (H,W) bool, any coverage
    x0: float
    y0: float
    tiles: dict = field(default_factory=dict)   # (tileX, tileY) -> Tile
    paint: np.ndarray | None = None   # (H,W) float 0..1 Vistas lane-paint share (ipm_atlas paint tiles), or None
    paint_cov: np.ndarray | None = None   # (H,W) bool, texels whose tile has a paint channel

    def to_world(self, xy_px):
        a = np.asarray(xy_px, dtype=np.float64)
        return np.stack([self.x0 + PITCH * (a[..., 0] + 0.5), self.y0 + PITCH * (a[..., 1] + 0.5)], axis=-1)

    def to_px(self, xy_world):
        a = np.asarray(xy_world, dtype=np.float64)
        return np.stack([(a[..., 0] - self.x0) / PITCH - 0.5, (a[..., 1] - self.y0) / PITCH - 0.5], axis=-1)


def load_mosaic(ground_json: str | Path) -> Mosaic:
    gj = Path(ground_json)
    man = json.loads(gj.read_text())
    if man.get("format") != "reality-ground" or man.get("version") != 1:
        raise ValueError(f"{gj}: not a reality-ground v1 manifest")
    tiles = man["tiles"]
    if not tiles:
        raise ValueError(f"{gj}: no tiles")
    x0 = min(t["bounds"][0] for t in tiles)
    y0 = min(t["bounds"][1] for t in tiles)
    x1 = max(t["bounds"][2] for t in tiles)
    y1 = max(t["bounds"][3] for t in tiles)
    W = int(round((x1 - x0) / PITCH))
    H = int(round((y1 - y0) / PITCH))
    prem = np.zeros((H, W, 3), np.float32)      # alpha-weighted colour
    alpha = np.zeros((H, W), np.float32)
    obsf = np.zeros((H, W), np.float32)
    pnt = np.zeros((H, W), np.float32)
    pcov = np.zeros((H, W), bool)
    has_prov = bool(man.get("provenance")) or any(t.get("provenance") for t in tiles)
    out_tiles = {}
    for t in tiles:
        g = int(t["gutter"])
        p = int(t["pixels"])
        ts = float(t["texelSize"])
        a = np.asarray(Image.open(gj.parent / t["texture"]).convert("RGBA"))
        if a.shape[0] != p + 2 * g or a.shape[1] != p + 2 * g:
            raise ValueError(f"tile {t['id']}: texture {a.shape[:2]} != {p}+2*{g}")
        a = a[g:g + p, g:g + p].astype(np.float32)          # interior only: gutters duplicate neighbours
        al = a[..., 3] / 255.0
        if t.get("provenance") and has_prov:
            pv = np.asarray(Image.open(gj.parent / t["provenance"]).convert("L"))[g:g + p, g:g + p]
            ob = ((pv == 255) & (al > 0)).astype(np.float32)
        else:
            ob = (al > 0).astype(np.float32)
        pt = None
        if t.get("paint") and (gj.parent / t["paint"]).is_file():
            pt = np.asarray(Image.open(gj.parent / t["paint"]).convert("L"))[g:g + p, g:g + p].astype(np.float32) / 255.0
        feat = np.concatenate([a[..., :3] * al[..., None], al[..., None], ob[..., None],
                               (pt if pt is not None else np.zeros_like(al))[..., None],
                               np.full_like(al, 1.0 if pt is not None else 0.0)[..., None]], axis=-1)
        if ts < PITCH - 1e-6:
            f = int(round(PITCH / ts))
            q = p // f
            feat = feat[:q * f, :q * f].reshape(q, f, q, f, 7).mean(axis=(1, 3))
        elif ts > PITCH + 1e-6:
            f = int(round(ts / PITCH))
            feat = np.repeat(np.repeat(feat, f, axis=0), f, axis=1)
        n = feat.shape[0]
        c0 = int(round((t["bounds"][0] - x0) / PITCH))
        r0 = int(round((t["bounds"][1] - y0) / PITCH))
        prem[r0:r0 + n, c0:c0 + n] = feat[..., :3]
        alpha[r0:r0 + n, c0:c0 + n] = feat[..., 3]
        obsf[r0:r0 + n, c0:c0 + n] = feat[..., 4]
        pnt[r0:r0 + n, c0:c0 + n] = feat[..., 5]
        pcov[r0:r0 + n, c0:c0 + n] = feat[..., 6] > 0.5
        tx = int(math.floor(t["bounds"][0] / TILE_M + 1e-6))
        ty = int(math.floor(t["bounds"][1] / TILE_M + 1e-6))
        out_tiles[(tx, ty)] = Tile(t["id"], tuple(t["bounds"]), p, t["grid"])
    rgb = np.clip(prem / np.maximum(alpha, 1e-6)[..., None], 0, 255).astype(np.uint8)
    sup = alpha >= 0.5
    # a block is observed when it is covered and most of its covered texels are observed
    obs = sup & (obsf >= 0.5 * np.maximum(alpha, 1e-6))
    return Mosaic(rgb, obs, sup, x0, y0, out_tiles, pnt if pcov.any() else None, pcov if pcov.any() else None)


def surface_z(mos: Mosaic, x: float, y: float) -> float:
    """Height from the tile's 9x9 grid using the viewer's mesh split (SW-NE diagonal); nearest tile if absent."""
    tx, ty = int(math.floor(x / TILE_M)), int(math.floor(y / TILE_M))
    t = mos.tiles.get((tx, ty))
    if t is None:
        if not mos.tiles:
            return 0.0
        k = min(mos.tiles, key=lambda k: (k[0] - tx) ** 2 + (k[1] - ty) ** 2)
        t = mos.tiles[k]
    gr = t.grid
    cols, rows, z = gr["cols"], gr["rows"], gr["z"]
    x0, y0, x1, y1 = t.bounds
    u = min(max((x - x0) / (x1 - x0), 0.0), 1.0) * (cols - 1)
    v = min(max((y - y0) / (y1 - y0), 0.0), 1.0) * (rows - 1)
    c, r = min(int(u), cols - 2), min(int(v), rows - 2)
    s, q = u - c, v - r
    sw, se = z[r * cols + c], z[r * cols + c + 1]
    nw, ne = z[(r + 1) * cols + c], z[(r + 1) * cols + c + 1]
    if s >= q:   # triangle (SW, SE, NE)
        return float(sw + s * (se - sw) + q * (ne - se))
    return float(sw + s * (ne - nw) + q * (nw - sw))   # triangle (SW, NE, NW)


# --------------------------------------------------------------------------------------------------------------
# paint detection

PAINT_GATE_VOTE = 0.3      # share of weighted views whose Vistas paint mask covers a texel
PAINT_GATE_DILATE_M = 0.25 # Vistas masks are coarse (724 px wide): keep classical paint within this of them


def paint_gate(mos: Mosaic):
    """Texels where classical paint may be kept: near Vistas lane paint, or in a tile without a paint channel."""
    if mos.paint is None:
        return None
    r = int(round(PAINT_GATE_DILATE_M / PITCH))
    near = cv2.dilate((mos.paint >= PAINT_GATE_VOTE).astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    return near | ~mos.paint_cov


def detect_paint(mos: Mosaic, gate: bool = True):
    """Returns (paint bool mask, yellow bool mask, tophat uint8). With gate (default) and a Vistas paint channel in
    the atlas (masks/paint via ipm_atlas), classical paint far from any Vistas paint is dropped."""
    rgb, obs = mos.rgb, mos.obs
    lum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lum = cv2.GaussianBlur(lum, (0, 0), 1.0)
    obs_e = cv2.erode(obs.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    fill = int(np.median(lum[obs])) if obs.any() else 128
    work = np.where(obs, lum, fill).astype(np.uint8)
    k = int(round(TOPHAT_M / PITCH)) | 1
    th = cv2.morphologyEx(work, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    th[~obs_e] = 0
    vals = th[obs_e]
    thr = TOPHAT_FLOOR
    if vals.size and vals.max() > TOPHAT_FLOOR:
        otsu, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = int(min(max(otsu, TOPHAT_FLOOR), TOPHAT_CAP))
    paint = th >= thr
    hsv = cv2.cvtColor(cv2.GaussianBlur(rgb, (0, 0), 1.0), cv2.COLOR_RGB2HSV)
    yellow = (hsv[..., 0] >= 15) & (hsv[..., 0] <= 38) & (hsv[..., 1] >= 90) & (hsv[..., 2] >= 110) & obs_e
    paint |= yellow & (th >= max(TOPHAT_FLOOR // 2, thr // 2))
    paint &= obs_e
    gt = paint_gate(mos) if gate else None
    if gt is not None:
        paint &= gt
    m = paint.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    small = np.nonzero(stats[:, cv2.CC_STAT_AREA] < MIN_AREA_M2 / PITCH ** 2)[0]
    m[np.isin(lab, small[small > 0])] = 0
    return m.astype(bool), yellow, th


# --------------------------------------------------------------------------------------------------------------
# crosswalks

def _unit(a):
    n = np.linalg.norm(a)
    return a / n if n > 0 else a


def _ang(a, b):
    return math.degrees(math.acos(float(np.clip(np.dot(a, b), -1, 1))))


def _angdiff_axis(a, b):
    """Angle in degrees between two undirected axes given as unit vectors."""
    return math.degrees(math.acos(min(1.0, abs(float(np.dot(a, b))))))


def find_crosswalks(mos: Mosaic, paint: np.ndarray):
    """Groups of >= 3 parallel rectangular stripes, spaced across their long axis. Returns (polygons, used_mask)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(paint.astype(np.uint8), connectivity=8)
    cand = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 0.1 / PITCH ** 2 or max(w, h) * PITCH > 7.5:
            continue
        ys, xs = np.nonzero(labels[y:y + h, x:x + w] == i)
        pts = np.stack([xs + x, ys + y], 1).astype(np.float64)
        c = pts.mean(0)
        ev, evec = np.linalg.eigh(np.cov((pts - c).T))
        L = math.sqrt(12 * max(ev[1], 1e-9)) * PITCH
        Wd = math.sqrt(12 * max(ev[0], 1e-9)) * PITCH
        fill = area * PITCH ** 2 / max(L * Wd, 1e-9)
        if 1.5 <= L <= 6.5 and 0.15 <= Wd <= MAX_WIDTH_M and 0.7 <= fill <= 1.3 and L / Wd >= 2.0:
            cand.append(dict(id=i, c=c, u=evec[:, 1], L=L, W=Wd))
    m = len(cand)
    parent = list(range(m))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a in range(m):
        for b in range(a + 1, m):
            A, B = cand[a], cand[b]
            if _angdiff_axis(A["u"], B["u"]) > 12:
                continue
            if abs(A["L"] - B["L"]) > 0.3 * max(A["L"], B["L"]) or abs(A["W"] - B["W"]) > 0.3 * max(A["W"], B["W"]):
                continue                      # stripes of one crosswalk share length and width (a dash does not)
            u = _unit(A["u"] + (B["u"] if np.dot(A["u"], B["u"]) >= 0 else -B["u"]))
            d = (B["c"] - A["c"]) * PITCH
            along = abs(float(np.dot(d, u)))
            normal = abs(float(d[0] * -u[1] + d[1] * u[0]))
            if along <= 0.8 and 0.3 <= normal <= 1.8:
                parent[find(a)] = find(b)
    groups = {}
    for a in range(m):
        groups.setdefault(find(a), []).append(a)
    polys, used = [], np.zeros(paint.shape, bool)
    for g in groups.values():
        if len(g) < 3:
            continue
        sel = np.isin(labels, [cand[a]["id"] for a in g])
        used |= sel
        ys, xs = np.nonzero(sel)
        hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.float32))
        hull = cv2.approxPolyDP(hull, 3.0, True)[:, 0, :].astype(np.float64)
        wpts = mos.to_world(hull)
        fm = np.zeros(paint.shape, np.uint8)
        cv2.fillPoly(fm, [hull.astype(np.int32)], 1)
        frac = float(mos.obs[fm.astype(bool)].mean()) if fm.any() else 0.0
        polys.append((np.vstack([wpts, wpts[:1]]), frac, "white"))
    return polys, used


# --------------------------------------------------------------------------------------------------------------
# skeleton -> branches

@dataclass
class Seg:
    pts: np.ndarray            # (n,2) pixel coords (x=col, y=row), simplified, ordered
    length: float              # metres
    width: float               # metres
    yellow: float              # fraction of yellow pixels

    def end_info(self, e: int):
        """(position, outward unit tangent) at end e (0 start, 1 end), px coordinates."""
        seq = self.pts if e == 0 else self.pts[::-1]
        pos = seq[0]
        target = min(1.0, 0.5 * self.length) / PITCH
        acc, far = 0.0, seq[-1]
        for a, b in zip(seq[:-1], seq[1:]):
            acc += float(np.linalg.norm(b - a))
            if acc >= target:
                far = b
                break
        return pos, _unit(pos - far)


def _trace(pixels: np.ndarray):
    """Order 8-connected skeleton branch pixels (row, col) into the longest path; None for closed loops."""
    n = len(pixels)
    if n == 1:
        return pixels.astype(np.float64)
    idx = {(int(r), int(c)): k for k, (r, c) in enumerate(pixels)}
    adj = [[] for _ in range(n)]
    for k, (r, c) in enumerate(pixels):
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr or dc:
                    j = idx.get((int(r) + dr, int(c) + dc))
                    if j is not None:
                        adj[k].append(j)
    ends = [k for k in range(n) if len(adj[k]) == 1]
    if not ends:
        return None

    def bfs(s):
        prev = {s: -1}
        order = [s]
        for u in order:
            for v in adj[u]:
                if v not in prev:
                    prev[v] = u
                    order.append(v)
        return order[-1], prev

    a, _ = bfs(ends[0])
    b, prev = bfs(a)
    path, k = [], b
    while k != -1:
        path.append(k)
        k = prev[k]
    return pixels[path].astype(np.float64)


def extract_segments(paint: np.ndarray, yellow: np.ndarray) -> list[Seg]:
    if not paint.any():
        return []
    sk = skeletonize(paint)
    skb = sk.astype(np.uint8)
    nb = cv2.filter2D(skb, -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - skb
    junction = sk & (nb >= 3)
    jd = cv2.dilate(junction.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    lab, nl = ndi.label(sk & ~jd, structure=np.ones((3, 3)))
    if nl == 0:
        return []
    dt = cv2.distanceTransform(paint.astype(np.uint8), cv2.DIST_L2, 3)
    segs = []
    eps_px = DP_EPS_M / PITCH
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        rr, cc = np.nonzero(lab[sl] == i)
        rr = rr + sl[0].start
        cc = cc + sl[1].start
        if len(rr) * PITCH < MIN_BRANCH_M:
            continue
        path = _trace(np.stack([rr, cc], 1))
        if path is None or len(path) < 2:
            continue
        xy = path[:, ::-1].astype(np.float32)           # (x=col, y=row)
        simp = cv2.approxPolyDP(xy.reshape(-1, 1, 2), eps_px, False)[:, 0, :].astype(np.float64)
        if len(simp) < 2:
            continue
        length = float(np.sum(np.linalg.norm(np.diff(simp, axis=0), axis=1))) * PITCH
        if length < MIN_BRANCH_M:
            continue
        width = float(np.median(2 * dt[rr, cc] - 1)) * PITCH
        segs.append(Seg(simp, length, max(width, PITCH), float(yellow[rr, cc].mean())))
    return segs


# --------------------------------------------------------------------------------------------------------------
# chaining

def _line_obs_frac(mos: Mosaic, p0, p1):
    n = max(2, int(np.linalg.norm(p1 - p0) / 2))
    t = np.linspace(0, 1, n)
    xs = np.rint(p0[0] + (p1[0] - p0[0]) * t).astype(int)
    ys = np.rint(p0[1] + (p1[1] - p0[1]) * t).astype(int)
    H, W = mos.obs.shape
    ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    v = np.zeros(n, bool)
    v[ok] = mos.obs[ys[ok], xs[ok]]
    return float(v.mean())


@dataclass
class Chain:
    pts: np.ndarray       # px polyline through segments and connectors
    painted: float        # painted length m
    extent: float         # path length m incl. connectors
    width: float
    yellow: bool
    nseg: int
    real_gaps: int
    seg_lengths: list


def chain_segments(mos: Mosaic, segs: list[Seg]) -> list[Chain]:
    """Greedy chaining of segment ends along their heading (gap <= 12.5 m, heading diff < 10 deg)."""
    ends, pos, tan = [], [], []
    for si, s in enumerate(segs):
        for e in (0, 1):
            p, t = s.end_info(e)
            ends.append((si, e))
            pos.append(p)
            tan.append(t)
    links = []
    if pos:
        pos, tan = np.array(pos), np.array(tan)
        for a, b in cKDTree(pos).query_pairs(GAP_MAX_M / PITCH):
            sa, sb = ends[a][0], ends[b][0]
            if sa == sb or (segs[sa].yellow >= 0.5) != (segs[sb].yellow >= 0.5):
                continue
            v = pos[b] - pos[a]
            d = float(np.linalg.norm(v)) * PITCH
            ta, tb = tan[a], tan[b]
            head = _ang(ta, -tb)
            if head > HEADING_TOL_DEG:
                continue
            ang = 0.0
            if d > 0.3:
                vu = _unit(v)
                ang = max(_ang(ta, vu), _ang(tb, -vu))
                if ang > HEADING_TOL_DEG:
                    continue
                lat = max(abs(v[0] * ta[1] - v[1] * ta[0]), abs(v[0] * tb[1] - v[1] * tb[0])) * PITCH
                if lat > 0.6:
                    continue
            real = False
            if d >= REAL_GAP_MIN_M:
                real = _line_obs_frac(mos, pos[a], pos[b]) >= 0.7
                if real and (segs[sa].length > DASH_MAX_M or segs[sb].length > DASH_MAX_M):
                    continue
            links.append((d + 0.1 * (head + ang), a, b, d, real))
    links.sort()
    parent = list(range(len(segs)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    taken = set()
    adj = {si: [] for si in range(len(segs))}     # seg -> [(other seg, my end, their end, gap, real)]
    for _, a, b, d, real in links:
        if a in taken or b in taken:
            continue
        ra, rb = find(ends[a][0]), find(ends[b][0])
        if ra == rb:
            continue
        parent[ra] = rb
        taken.update((a, b))
        (sa, ea), (sb, eb) = ends[a], ends[b]
        adj[sa].append((sb, ea, eb, d, real))
        adj[sb].append((sa, eb, ea, d, real))
    seen, chains = set(), []
    for si in range(len(segs)):
        if si in seen:
            continue
        comp, stack = [], [si]
        mark = {si}
        while stack:
            u = stack.pop()
            comp.append(u)
            for v, *_ in adj[u]:
                if v not in mark:
                    mark.add(v)
                    stack.append(v)
        seen |= mark
        start = next((u for u in comp if len(adj[u]) <= 1), comp[0])
        entry = 1 - adj[start][0][1] if adj[start] else 0      # enter through the end that has no link
        order, gaps, cur, prev = [], [], start, None
        while True:
            order.append((cur, entry == 1))                    # reversed when entered through its end
            hops = [h for h in adj[cur] if h[1] == 1 - entry and h[0] != prev]
            if not hops or len(order) > len(comp):
                break
            v, _, e2, d, real = hops[0]
            gaps.append((d, real))
            prev, cur, entry = cur, v, e2
        pts = np.vstack([segs[s].pts[::-1] if rev else segs[s].pts for s, rev in order])
        lens = [segs[s].length for s, _ in order]
        extent = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))) * PITCH
        w = float(np.average([segs[s].width for s, _ in order], weights=lens))
        yel = float(np.average([segs[s].yellow for s, _ in order], weights=lens)) >= 0.5
        chains.append(Chain(pts, float(sum(lens)), extent, w, yel, len(lens), sum(1 for _, r in gaps if r), lens))
    return chains


def _resample(poly: np.ndarray, step: float):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))]
    if d[-1] == 0:
        return poly[:1]
    s = np.arange(0, d[-1] + 1e-9, step)
    return np.stack([np.interp(s, d, poly[:, 0]), np.interp(s, d, poly[:, 1])], 1)


def classify(mos: Mosaic, chains: list[Chain]):
    """Returns list of (kind, Chain)."""
    ref_pts, ref_dir = [], []
    for c in chains:
        if c.extent >= 10.0 or c.nseg >= 3:
            r = _resample(mos.to_world(c.pts), 1.0)
            for k in range(len(r)):
                ref_pts.append(r[k])
                ref_dir.append(_unit(r[min(len(r) - 1, k + 2)] - r[max(0, k - 2)]))
    ref_tree = cKDTree(np.array(ref_pts)) if ref_pts else None
    out = []
    for c in chains:
        if c.painted < MIN_LINE_M or c.width > MAX_WIDTH_M or c.painted / max(c.width, 1e-3) < 4:
            continue
        w = mos.to_world(c.pts)
        straight = float(np.linalg.norm(w[-1] - w[0])) / max(c.extent, 1e-6)
        kind = None
        if (STOP_MIN_M <= c.extent <= STOP_MAX_M and c.real_gaps == 0 and straight >= 0.92 and c.width <= 0.8
                and ref_tree is not None and not (c.extent >= 10.0 or c.nseg >= 3)):
            dist, k = ref_tree.query(w.mean(0))
            if dist <= 40.0 and abs(_angdiff_axis(_unit(w[-1] - w[0]), ref_dir[k]) - 90.0) <= STOP_PERP_TOL_DEG:
                kind = "stop_line"
        if kind is None:
            if c.nseg >= 2 and c.real_gaps >= 1 and float(np.median(c.seg_lengths)) <= DASH_MAX_M:
                kind = "lane_dashed"
            elif c.nseg == 1 and c.painted < SINGLE_DASH_MAX_M:
                kind = "lane_dashed"
            else:
                kind = "lane_solid"
        out.append((kind, c))
    return out


# --------------------------------------------------------------------------------------------------------------
# road edge

def find_road_edges(mos: Mosaic, lane_chains: list[Chain], paint: np.ndarray):
    """Boundary of the asphalt-coloured region around the markings; runs touching unobserved texels are dropped."""
    if not lane_chains:
        return []
    rgb = cv2.GaussianBlur(mos.rgb, (0, 0), 2.0).astype(np.float32)
    seed = np.zeros(paint.shape, np.uint8)
    for c in lane_chains:
        cv2.polylines(seed, [np.rint(c.pts).astype(np.int32).reshape(-1, 1, 2)], False, 1, int(round(1.5 / PITCH)))
    pd = cv2.dilate(paint.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    near = (seed > 0) & mos.obs & ~pd
    if near.sum() < 200:
        return []
    road = np.median(rgb[near], axis=0)
    spread = float(np.median(np.linalg.norm(rgb[near] - road, axis=-1)))
    tau = max(18.0, 4.0 * spread)
    m = (np.linalg.norm(rgb - road, axis=-1) < tau) & mos.obs
    halo = cv2.dilate(paint.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))).astype(bool)
    m = (m | (halo & mos.obs)).astype(np.uint8)      # paint and its blur halo belong to the road
    k = int(round(0.6 / PITCH)) | 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = cv2.medianBlur(m * 255, 15) // 255
    m = m.astype(np.uint8)
    n, lab = cv2.connectedComponents(m, connectivity=8)
    keep = np.unique(lab[seed.astype(bool) & (m > 0)])
    m = np.isin(lab, keep[keep > 0]).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    bad = ~cv2.erode(mos.obs.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    r = int(0.3 / PITCH)
    bad = cv2.dilate(bad.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool)
    H, W = m.shape
    out = []
    for cnt in cnts:
        pts = cnt[:, 0, :]
        if len(pts) < 50:
            continue
        isbad = bad[pts[:, 1], pts[:, 0]] | (pts[:, 0] < 3) | (pts[:, 1] < 3) | (pts[:, 0] >= W - 3) | (pts[:, 1] >= H - 3)
        if isbad.all():
            continue
        roll = int(np.argmax(isbad))
        pts, isbad = np.roll(pts, -roll, axis=0), np.roll(isbad, -roll)
        runs, run = [], []
        for p, b in zip(pts, isbad):
            if b:
                if len(run) > 1:
                    runs.append(np.array(run))
                run = []
            else:
                run.append(p)
        if len(run) > 1:
            runs.append(np.array(run))
        for rn in runs:
            simp = cv2.approxPolyDP(rn.astype(np.float32).reshape(-1, 1, 2), 3 * DP_EPS_M / PITCH, False)[:, 0, :]
            simp = simp.astype(np.float64)
            if float(np.sum(np.linalg.norm(np.diff(simp, axis=0), axis=1))) * PITCH >= 5.0:
                out.append(simp)
    return out


# --------------------------------------------------------------------------------------------------------------
# driver

def _obs_fraction(mos: Mosaic, poly_px: np.ndarray) -> float:
    r = _resample(poly_px, 2.5)
    xs, ys = np.rint(r[:, 0]).astype(int), np.rint(r[:, 1]).astype(int)
    H, W = mos.obs.shape
    ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    v = np.zeros(len(r), bool)
    v[ok] = mos.obs[ys[ok], xs[ok]]
    return float(v.mean())


def extract(mos: Mosaic, road_edges: bool = True, gate: bool = True) -> dict:
    paint, yellow, _ = detect_paint(mos, gate)
    cross, used = find_crosswalks(mos, paint)
    segs = extract_segments(paint & ~used, yellow)
    classified = classify(mos, chain_segments(mos, segs))
    lines = []

    def emit(kind, color, width, wpts, frac):
        pts = [[round(float(x), 3), round(float(y), 3), round(surface_z(mos, float(x), float(y)), 3)] for x, y in wpts]
        lines.append(dict(id=len(lines), kind=kind, color=color, width_m=round(float(width), 3), points=pts,
                          observed_frac=round(float(frac), 3)))

    for kind, c in classified:
        emit(kind, "yellow" if c.yellow else "white", c.width, mos.to_world(c.pts), _obs_fraction(mos, c.pts))
    for poly, frac, color in cross:
        emit("crosswalk", color, 0.0, poly, frac)
    if road_edges:
        for e in find_road_edges(mos, [c for k, c in classified if k.startswith("lane")], paint):
            emit("road_edge", "white", 0.15, mos.to_world(e), _obs_fraction(mos, e))
    return dict(format="dashsplat-lanes", version=1, lines=lines)


# --------------------------------------------------------------------------------------------------------------
# evaluation + preview

def _dense(poly, step=0.02):
    a = np.asarray(poly, float)[:, :2]
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))] if len(a) > 1 else np.zeros(1)
    if d[-1] == 0:
        return a[:1]
    s = np.minimum(np.arange(0, d[-1] + step, step), d[-1])
    return np.stack([np.interp(s, d, a[:, 0]), np.interp(s, d, a[:, 1])], 1)


def evaluate(pred: dict, truth: dict, mos: Mosaic | None = None, tol: float = 0.15) -> dict:
    """Point-to-polyline precision / recall (samples every 5 cm, polylines densified to 2 cm).
    recall_observed counts only truth samples on observed texels (the extractor cannot see the rest)."""
    def samples(lines):
        P, K = [], []
        for ln in lines:
            d = _dense(ln["points"], 0.05)
            P.append(d)
            K += [ln["kind"]] * len(d)
        return (np.vstack(P) if P else np.zeros((0, 2))), np.array(K)

    def tree(lines, kind=None):
        pts = [_dense(l["points"], 0.02) for l in lines if kind is None or l["kind"] == kind]
        return cKDTree(np.vstack(pts)) if pts else None

    tp, tk = samples(truth["lines"])
    pp, pk = samples(pred["lines"])
    tobs = np.ones(len(tp), bool)
    if len(tp) and mos is not None:
        px = np.rint(mos.to_px(tp)).astype(int)
        H, W = mos.obs.shape
        ok = (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
        tobs = np.zeros(len(tp), bool)
        tobs[ok] = mos.obs[px[ok, 1], px[ok, 0]]
    res = {}
    for name, kind in [("all", None)] + [(k, k) for k in sorted(set(tk) | set(pk))]:
        tsel = np.ones(len(tp), bool) if kind is None else tk == kind
        psel = np.ones(len(pp), bool) if kind is None else pk == kind
        pt, tt = tree(pred["lines"], kind), tree(truth["lines"], kind)
        rec = float((pt.query(tp[tsel])[0] <= tol).mean()) if pt is not None and tsel.any() else 0.0
        reco = tsel & tobs
        rec_o = float((pt.query(tp[reco])[0] <= tol).mean()) if pt is not None and reco.any() else 0.0
        prec = float((tt.query(pp[psel])[0] <= tol).mean()) if tt is not None and psel.any() else 0.0
        res[name] = dict(precision=round(prec, 4), recall=round(rec, 4), recall_observed=round(rec_o, 4),
                         n_truth=int(tsel.sum()), n_pred=int(psel.sum()))
    ok_p = 0
    for kind in set(pk):
        t = tree(truth["lines"], kind)
        if t is not None:
            ok_p += int((t.query(pp[pk == kind])[0] <= tol).sum())
    res["kind_aware_precision"] = round(ok_p / max(len(pp), 1), 4)
    return res


KIND_COLOR = {  # BGR
    "lane_solid": (255, 0, 255), "lane_dashed": (255, 255, 0), "stop_line": (0, 0, 255),
    "crosswalk": (0, 140, 255), "road_edge": (0, 220, 0),
}


def render_preview(mos: Mosaic, lanes: dict, path, truth: dict | None = None, max_dim=2400):
    H, W = mos.obs.shape
    scale = min(4.0, max_dim / max(H, W))
    img = mos.rgb.astype(np.float32)
    img = img * np.where(mos.obs[..., None], 1.0, 0.45) * np.where(mos.sup[..., None], 1.0, 0.15)
    img = img + (mos.sup & ~mos.obs)[..., None] * np.array([0, 0, 60], np.float32)
    img = np.ascontiguousarray(np.clip(img, 0, 255)[::-1].astype(np.uint8))          # north up
    if scale != 1:
        img = cv2.resize(img, (int(W * scale), int(H * scale)),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    def to_img(wxy):
        p = mos.to_px(np.asarray(wxy)[:, :2])
        return np.rint(np.stack([p[:, 0] * scale, (H - 1 - p[:, 1]) * scale], 1)).astype(np.int32).reshape(-1, 1, 2)

    if truth:
        for ln in truth["lines"]:
            cv2.polylines(bgr, [to_img(ln["points"])], False, (255, 255, 255), 1, cv2.LINE_AA)
    for ln in lanes["lines"]:
        cv2.polylines(bgr, [to_img(ln["points"])], False, KIND_COLOR[ln["kind"]], 2, cv2.LINE_AA)
    y = 18
    for k, col in KIND_COLOR.items():
        cv2.putText(bgr, k, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        y += 18
    if truth:
        cv2.putText(bgr, "truth (thin white)", (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), bgr)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ground", required=True, help="path to ground/ground.json")
    ap.add_argument("--out", required=True, help="lanes.json to write")
    ap.add_argument("--truth", help="lanes_truth.json: print precision/recall")
    ap.add_argument("--preview", help="write an overlay PNG")
    ap.add_argument("--no-road-edges", action="store_true")
    ap.add_argument("--no-paint-gate", dest="gate", action="store_false",
                    help="do not gate the classical paint with the atlas's Vistas paint channel")
    a = ap.parse_args(argv)
    mos = load_mosaic(a.ground)
    lanes = extract(mos, road_edges=not a.no_road_edges, gate=a.gate)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(lanes))
    kinds = {}
    for ln in lanes["lines"]:
        kinds[ln["kind"]] = kinds.get(ln["kind"], 0) + 1
    print(f"{out}: {len(lanes['lines'])} lines {kinds}")
    truth = json.loads(Path(a.truth).read_text()) if a.truth else None
    if truth:
        print(json.dumps(evaluate(lanes, truth, mos), indent=1))
    if a.preview:
        render_preview(mos, lanes, a.preview, truth)
        print("preview", a.preview)
    return 0


if __name__ == "__main__":
    sys.exit(main())
