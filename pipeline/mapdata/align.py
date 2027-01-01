"""Align the map to the observations. Never moves the drive: the map is shifted.

Evidence (all from the reconstruction, world ENU metres):
  * building / wall voxels of N2 (maps/semantics/voxels.npz, classes 2 and 3), projected to 2D points,
  * N4 lane lines (maps/semantics/lanes.json: lane_solid, lane_dashed, road_edge).
Map side:
  * building footprint edges (sampled every 0.5 m, with outward normals),
  * predicted road-marking lines: for each road the carriageway edges at +-width/2 and the lane boundaries every
    lane width (OSM `lanes`, else 2 lanes; 3.4 m per lane), as polylines with normals.

2D rigid ICP with point-to-line residuals (research/09 B3): every observed point is matched to the nearest map
sample inside a gate that shrinks from 6 m to 2 m, residual r = n . (q - o) along the map line normal, solved for
a translation and a small rotation about the route centre (Gauss-Newton on the small-angle model, Huber/trimmed).
Lane lines only constrain the cross-track direction, buildings (corners, cross streets) constrain both; the
along-track error is weakly observable, which the reported covariance (`sigma`) shows. A result is rejected when
the shift exceeds `max_shift` (8 m) or the rotation 3 degrees; then the map stays where it is.
"""
import json
import math
import os

import numpy as np
from scipy.spatial import cKDTree

LANE_W = 3.4


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def sample_polyline(pts, step=0.5):
    """Points and left normals every `step` m along a polyline (N,2)."""
    pts = np.asarray(pts, np.float64)
    seg = pts[1:] - pts[:-1]
    ln = np.hypot(seg[:, 0], seg[:, 1])
    P, N = [], []
    for a, d, l in zip(pts[:-1], seg, ln):
        if l < 1e-6:
            continue
        k = max(1, int(math.ceil(l / step)))
        s = (np.arange(k) + 0.5) / k
        P.append(a + d * s[:, None])
        N.append(np.tile([-d[1] / l, d[0] / l], (k, 1)))
    if not P:
        return np.zeros((0, 2)), np.zeros((0, 2))
    return np.concatenate(P), np.concatenate(N)


def footprint_samples(rings, step=0.5):
    Ps, Ns = [], []
    for r in rings:
        r = np.asarray(r, np.float64)
        P, N = sample_polyline(np.vstack([r, r[:1]]), step)
        Ps.append(P)
        Ns.append(N)
    if not Ps:
        return np.zeros((0, 2)), np.zeros((0, 2))
    return np.concatenate(Ps), np.concatenate(Ns)


def offset_polyline(pts, d):
    """Polyline shifted by d metres to its left (mitred average of the two adjacent segment normals)."""
    pts = np.asarray(pts, np.float64)
    seg = _unit(pts[1:] - pts[:-1])
    nrm = np.stack([-seg[:, 1], seg[:, 0]], 1)
    vn = np.zeros_like(pts)
    vn[:-1] += nrm
    vn[1:] += nrm
    vn = _unit(vn)
    return pts + vn * d


def lane_boundary_lines(roads):
    """Predicted painted lines for each road: [(pts, kind)] with kind 'edge' or 'lane'. A road is a dict with
    'pts' (N,2 ENU), optional 'lanes', 'width', 'oneway', 'highway'."""
    out = []
    for r in roads:
        if r.get('highway') in ('footway', 'path', 'steps', 'cycleway', 'pedestrian', 'service', 'track', 'corridor'):
            continue
        pts = np.asarray(r['pts'], np.float64)
        if len(pts) < 2:
            continue
        lanes = int(r.get('lanes') or (2 if not r.get('oneway') else 1))
        lanes = max(1, lanes)
        w = float(r.get('width') or lanes * LANE_W)
        lw = w / lanes
        for k in range(lanes + 1):
            d = (k - lanes / 2.0) * lw
            out.append((offset_polyline(pts, d), 'edge' if k in (0, lanes) else 'lane'))
    return out


def building_evidence(voxels_npz, z_band=(0.5, 4.0), ground_z=0.0, labels=(2, 3), cell=0.25):
    """2D points (xy) of building/wall voxels in a height band above ground_z, one per 0.25 m cell."""
    z = np.load(voxels_npz)
    size = float(z['voxel_size'])
    org = np.asarray(z['origin'], np.float64)
    c = org + (z['ijk'].astype(np.float64) + 0.5) * size
    m = np.isin(z['label'], labels) & (c[:, 2] - ground_z >= z_band[0]) & (c[:, 2] - ground_z <= z_band[1])
    xy = c[m][:, :2]
    if not len(xy):
        return xy
    key = np.unique(np.round(xy / cell).astype(np.int64), axis=0)
    return key * cell


def lane_evidence(lanes_json, kinds=('lane_solid', 'lane_dashed', 'road_edge'), step=0.5):
    d = json.load(open(lanes_json)) if isinstance(lanes_json, (str, os.PathLike)) else lanes_json
    P = []
    for ln in d.get('lines', []):
        if ln['kind'] in kinds and len(ln['points']) >= 2:
            p, _ = sample_polyline(np.asarray(ln['points'])[:, :2], step)
            P.append(p)
    return np.concatenate(P) if P else np.zeros((0, 2))


def _apply(P, N, theta, t, c):
    cs, sn = math.cos(theta), math.sin(theta)
    R = np.array([[cs, -sn], [sn, cs]])
    return (P - c) @ R.T + c + t, N @ R.T


def _solve(rows, c):
    """rows: list of (q, n, o, w). Minimise sum w (n.(q - o) + n.dt + dth n.perp(q-c))^2. Returns dt, dth, cov."""
    if not rows:
        return np.zeros(2), 0.0, None
    q = np.concatenate([r[0] for r in rows])
    n = np.concatenate([r[1] for r in rows])
    o = np.concatenate([r[2] for r in rows])
    w = np.concatenate([r[3] for r in rows])
    r0 = np.sum(n * (q - o), 1)
    v = q - c
    perp = np.stack([-v[:, 1], v[:, 0]], 1)
    A = np.concatenate([n, np.sum(n * perp, 1, keepdims=True)], 1)
    AtW = A.T * w
    H = AtW @ A + np.diag([1e-6, 1e-6, 1e-3])
    g = -AtW @ r0
    x = np.linalg.solve(H, g)
    res = r0 + A @ x
    s2 = float(np.sum(w * res ** 2) / max(1.0, w.sum() - 3))
    cov = s2 * np.linalg.inv(H)
    return x[:2], float(x[2]), cov


def _huber(r, k):
    a = np.abs(r)
    return np.where(a <= k, 1.0, k / np.maximum(a, 1e-9))


def align(map_rings, map_roads, obs_building_xy, obs_lane_xy, center=None, max_shift=8.0, max_rot_deg=3.0,
          gates=(6.0, 4.0, 3.0, 2.0, 2.0), iters_per_gate=3, step=0.5, trim=0.85):
    """Estimate a rigid 2D transform of the map that best matches the observations.

    Returns dict(ok, theta, t, center, sigma, residual_before/after per class, n_inliers, reason). The transform
    is q = R(theta) (p - center) + center + t, to be applied to every map coordinate."""
    ev_b = np.asarray(obs_building_xy, np.float64).reshape(-1, 2)
    ev_l = np.asarray(obs_lane_xy, np.float64).reshape(-1, 2)
    Pb, Nb = footprint_samples(map_rings, step)
    lines = lane_boundary_lines(map_roads)
    Pl_list, Nl_list = zip(*[sample_polyline(p, step) for p, _ in lines]) if lines else ([], [])
    Pl = np.concatenate(Pl_list) if len(Pl_list) else np.zeros((0, 2))
    Nl = np.concatenate(Nl_list) if len(Nl_list) else np.zeros((0, 2))
    if center is None:
        allp = np.concatenate([e for e in (ev_b, ev_l) if len(e)] or [np.zeros((1, 2))])
        center = allp.mean(0)
    c = np.asarray(center, np.float64)
    if (len(ev_b) < 20 or not len(Pb)) and (len(ev_l) < 20 or not len(Pl)):
        return dict(ok=False, reason='not enough evidence', theta=0.0, t=[0.0, 0.0], center=c.tolist())

    def residuals(theta, t):
        out = {}
        for name, ev, P, N in (('buildings', ev_b, Pb, Nb), ('lanes', ev_l, Pl, Nl)):
            if len(ev) and len(P):
                q, n = _apply(P, N, theta, t, c)
                d, i = cKDTree(q).query(ev)
                ok = d < gates[0]
                if ok.sum():
                    r = np.abs(np.sum(n[i[ok]] * (q[i[ok]] - ev[ok]), 1))
                    out[name] = dict(median=float(np.median(r)), n=int(ok.sum()))
        return out

    before = residuals(0.0, np.zeros(2))
    theta, t = 0.0, np.zeros(2)
    cov = None
    n_in = {}
    for g in gates:
        for _ in range(iters_per_gate):
            rows = []
            n_in = {}
            for name, ev, P, N, gate in (('buildings', ev_b, Pb, Nb, g), ('lanes', ev_l, Pl, Nl, min(g, LANE_W / 2 - 0.1))):
                if not len(ev) or not len(P):
                    continue
                # lane lines repeat every lane width: only trust them once buildings brought the map close
                if name == 'lanes' and g > 3.0 and len(ev_b) >= 20 and len(Pb):
                    continue
                q, n = _apply(P, N, theta, t, c)
                d, i = cKDTree(q).query(ev, distance_upper_bound=gate)
                ok = np.isfinite(d)
                if not ok.any():
                    continue
                e, qq, nn = ev[ok], q[i[ok]], n[i[ok]]
                r = np.sum(nn * (qq - e), 1)
                keep = np.abs(r) <= np.quantile(np.abs(r), trim)
                w = _huber(r[keep], max(0.3, gate / 4)) / (1.0 if name == 'buildings' else 1.0)
                # weight classes by 1/sqrt(count) so a dense facade set does not drown the lane lines
                w = w / math.sqrt(max(1, keep.sum()))
                rows.append((qq[keep], nn[keep], e[keep], w))
                n_in[name] = int(keep.sum())
            dt, dth, cov_i = _solve(rows, c)
            if cov_i is not None:
                cov = cov_i
            cs, sn = math.cos(dth), math.sin(dth)
            R = np.array([[cs, -sn], [sn, cs]])
            t = R @ t + dt
            theta += dth
    after = residuals(theta, t)
    ok = float(np.hypot(*t)) <= max_shift and abs(math.degrees(theta)) <= max_rot_deg
    sigma = None
    if cov is not None:
        sigma = [float(math.sqrt(max(cov[0, 0], 0))), float(math.sqrt(max(cov[1, 1], 0))),
                 float(math.degrees(math.sqrt(max(cov[2, 2], 0))))]
    return dict(ok=bool(ok), reason='' if ok else 'shift or rotation over the limit, map left in place',
                theta=float(theta if ok else 0.0), t=[float(v) for v in (t if ok else (0.0, 0.0))],
                found_theta=float(theta), found_t=[float(v) for v in t], center=c.tolist(), sigma=sigma,
                residual_before=before, residual_after=after, n_inliers=n_in)


def apply_transform(xy, tr):
    """Apply an align() result to map coordinates (N,2)."""
    xy = np.asarray(xy, np.float64)
    if not tr or not tr.get('ok'):
        return xy
    q, _ = _apply(xy, np.zeros_like(xy), tr['theta'], np.asarray(tr['t']), np.asarray(tr['center']))
    return q
