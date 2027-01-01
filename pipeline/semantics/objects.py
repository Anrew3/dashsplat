"""Cluster pole / traffic light / traffic sign voxels of the semantic voxel map into static objects.

    python -m pipeline.semantics.objects --root $RS [--voxels maps/semantics/voxels.npz] [--out .../static.json]

Reads maps/semantics/voxels.npz (N2) and writes maps/semantics/static.json (N3). Algorithm (README.md):
26-connected components of the pole / sign voxels (classes 5 and 7), found sparsely from packed voxel keys so
memory follows the voxel count, not the map's extent; inside each component, vertical "trunks" (xy columns with a
long vertical run) are found and the component is split by nearest trunk; each part becomes a pole, sign or
street light (street_light = pole taller than --street-light-h with an overhang of more than --overhang metres).
Traffic light voxels (class 6) are clustered into lamp heads on their own; every head is hung on the nearest post
within --max-arm metres, which then becomes ONE traffic_light object (base at the post, yaw from the post towards
its farthest head, `head` = that head's centre, `arm_length`, `lamps` = the centre of every head on the mast).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.semantics.common import (POLE, LIGHT, SIGN, GROUND, load_voxels, atomic_write_json,  # noqa: E402
                                       compare_objects)

_B = 1 << 20          # packed key offset: 21 bits per axis, |i|, |j|, |k| < 2^20


def _pack(ijk):
    q = np.asarray(ijk, np.int64) + _B
    return (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]


def components(ijk, z_gap=0):
    """26-connected component id per voxel (ijk int (N,3)) without a dense grid: neighbour pairs are found by
    looking the packed keys of the offset voxels up in the sorted key array (memory O(N), independent of the
    map's extent) and labelled with scipy.sparse.csgraph. z_gap > 0 also joins voxels separated by up to
    2*z_gap empty voxels vertically (gaps in thin poles), as a vertical dilation by z_gap before labelling would."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(ijk)
    if not n:
        return np.zeros(0, int), 0
    keys = _pack(ijk)
    order = np.argsort(keys, kind="stable")
    sk = keys[order]
    dz = 1 + 2 * int(z_gap)
    offs = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in range(-dz, dz + 1)
            if (a, b, c) > (0, 0, 0)]                     # half of the symmetric neighbourhood
    src, dst = [np.arange(n)], [np.arange(n)]           # self loops keep isolated voxels in the graph
    for a, b, c in offs:
        nk = keys + ((a << 42) + (b << 21) + c)
        pos = np.minimum(np.searchsorted(sk, nk), n - 1)
        hit = sk[pos] == nk
        if hit.any():
            src.append(np.nonzero(hit)[0])
            dst.append(order[pos[hit]])
    src, dst = np.concatenate(src), np.concatenate(dst)
    g = coo_matrix((np.ones(len(src), np.int8), (src, dst)), shape=(n, n))
    ncomp, lab = connected_components(g, directed=False)
    return lab, ncomp


def trunks(q, vs, min_run_m, z_gap=0):
    """xy cells (of one component, local ijk q) with a vertical run >= min_run_m, grouped into 8-connected
    trunk clusters. Returns list of (M,2) arrays of cells."""
    if not len(q):
        return []
    order = np.lexsort((q[:, 2], q[:, 1], q[:, 0]))
    s = q[order]
    new_col = np.r_[True, np.any(s[1:, :2] != s[:-1, :2], 1)]
    gap = np.r_[True, s[1:, 2] - s[:-1, 2] > 1 + 2 * z_gap]
    run_id = np.cumsum(new_col | gap) - 1
    starts = np.r_[0, np.nonzero(np.diff(run_id))[0] + 1]
    run_len = np.maximum.reduceat(s[:, 2], starts) - np.minimum.reduceat(s[:, 2], starts) + 1
    ok_run = run_len * vs >= min_run_m
    cells = np.unique(s[ok_run[run_id], :2], axis=0)
    if not len(cells):
        return []
    cl, n = components(np.c_[cells, np.zeros(len(cells), np.int64)])
    return [cells[cl == k] for k in range(n)]


class Ground:
    """Ground height lookup: median top of the ground voxels (road / sidewalk / terrain) within a radius, from a
    KD-tree over their xy, built once (memory O(ground voxels))."""

    def __init__(self, v, centres):
        from scipy.spatial import cKDTree
        g = np.isin(v["label"], GROUND)
        self.z = centres[g, 2]
        self.tree = cKDTree(centres[g, :2]) if g.any() else None
        self.half = float(v["voxel_size"]) / 2

    def __call__(self, x, y, fallback, radius=2.5):
        if self.tree is None:
            return fallback
        near = self.tree.query_ball_point((float(x), float(y)), radius)
        if len(near) < 3:
            return fallback
        return float(np.median(self.z[near]) + self.half)


def ground_z(v, centres, x, y, fallback, radius=2.5):
    """Top of the median ground voxel (road / sidewalk / terrain) within radius of (x, y)."""
    return Ground(v, centres)(x, y, fallback, radius)


def sign_normal(h, base_xy, view=None):
    """Facing (unit xy) of a sign plate from its voxels' xy `h`: the least-variance eigenvector of the xy spread,
    signed to point to the side the cameras saw it from. `view` = (nearest trajectory point, ego heading there or
    None); the reference direction is unit(point - base) - unit(heading). For a plate across the road (normal
    along the drive) the heading term decides, so the face is the side the ego came from (what the front cameras
    saw head-on); for a plate parallel to the road the first term decides, so it faces the road."""
    c = h - h.mean(0)
    _, vec = np.linalg.eigh(c.T @ c + 1e-9 * np.eye(2))
    nrm = vec[:, 0]
    if view is not None:
        p, head = view
        d = np.asarray(p, float) - base_xy
        ref = d / max(float(np.linalg.norm(d)), 1e-6)
        if head is not None:
            hd = np.asarray(head, float)
            ref = ref - hd / max(float(np.linalg.norm(hd)), 1e-6)
        if np.dot(nrm, ref) < 0:
            nrm = -nrm
    return nrm


def _box(o, P, vs):
    """Round the fields and add size = [across yaw, along yaw, height] covering the voxels P."""
    c, s = np.cos(o["yaw"]), np.sin(o["yaw"])
    loc = (P[:, :2] - (o["x"], o["y"])) @ np.array([[c, -s], [s, c]])     # (along yaw, across)
    w_ = float(np.ptp(loc[:, 1]) + vs) if len(P) else vs
    d_ = float(np.ptp(loc[:, 0]) + vs) if len(P) else vs
    out = dict(kind=o["kind"], x=round(float(o["x"]), 3), y=round(float(o["y"]), 3), z=round(float(o["z"]), 3),
               height=round(float(o["height"]), 3), yaw=round(float(o["yaw"]), 4),
               size=[round(w_, 3), round(d_, 3), round(float(o["height"]), 3)], n_voxels=int(o["n_voxels"]),
               conf=round(float(o["conf"]), 3))
    for k in ("head", "arm_length", "lamps"):
        if k in o:
            out[k] = o[k]
    return out


def describe(P, lab, conf, base_xy, ground, vs, street_light_h, overhang_m, view=None):
    """One pole / sign / street light from its voxel centres P (world), labels and confidences."""
    n = len(P)
    n_sign = int((lab == SIGN).sum())
    bottom = ground
    top = float(P[:, 2].max() + vs / 2)
    height = top - bottom
    dist = np.linalg.norm(P[:, :2] - base_xy, axis=1)
    upper = P[:, 2] > bottom + 0.6 * height
    reach = float(dist[upper].max()) if upper.any() else 0.0
    if n_sign >= max(2, 0.1 * n):
        kind, head = "sign", lab == SIGN
    elif height > street_light_h and reach > overhang_m:
        kind, head = "street_light", upper & (dist > overhang_m / 2)
    else:
        kind, head = "pole", None
    # yaw: from the post towards its arm head; for a flat sign plate, the plate's facing
    yaw = 0.0
    if head is not None and head.any():
        if kind == "sign":
            nrm = sign_normal(P[head, :2], base_xy, view)
            yaw = float(np.arctan2(nrm[1], nrm[0]))
        else:
            m = P[head, :2].mean(0) - base_xy
            if np.linalg.norm(m) > vs / 2:
                yaw = float(np.arctan2(m[1], m[0]))
    return _box(dict(kind=kind, x=base_xy[0], y=base_xy[1], z=bottom, height=height, yaw=yaw, n_voxels=n,
                     conf=float(np.mean(conf))), P, vs)


def lamp_heads(v, z_gap):
    """Clusters of traffic light voxels: list of voxel index arrays."""
    li = np.nonzero(v["label"] == LIGHT)[0]
    comp, n = components(v["ijk"][li], z_gap)
    return [li[comp == k] for k in range(n)]


def merge_close(groups, pts, merge_m):
    """Single-linkage clusters of items whose points pts (n, 2) lie within merge_m: list of index lists."""
    if merge_m <= 0 or len(groups) < 2:
        return [[i] for i in range(len(groups))]
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    pr = cKDTree(np.asarray(pts, float)).query_pairs(merge_m, output_type="ndarray")
    n = len(groups)
    g = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n)) if len(pr) else coo_matrix((n, n))
    _, lab = connected_components(g, directed=False)
    return [list(np.nonzero(lab == k)[0]) for k in range(lab.max() + 1)]


def _merge_kind(objs, parts, kinds, merge_m, make):
    """Merge objects of the given kinds whose bases lie within merge_m (single linkage); a merged object is
    re-described from the union of its parts' voxels, its base the voxel-weighted mean of the bases."""
    si = [i for i, o in enumerate(objs) if o["kind"] in kinds]
    if merge_m <= 0 or len(si) < 2:
        return objs, parts
    drop = set()
    for c in merge_close(si, [(objs[i]["x"], objs[i]["y"]) for i in si], merge_m):
        if len(c) < 2:
            continue
        ids = [si[k] for k in c]
        ix = np.concatenate([parts[i] for i in ids])
        w = np.array([len(parts[i]) for i in ids], float)
        base = (np.array([(objs[i]["x"], objs[i]["y"]) for i in ids]) * w[:, None]).sum(0) / w.sum()
        objs[ids[0]], parts[ids[0]] = make(ix, base), ix
        drop.update(ids[1:])
    return ([o for i, o in enumerate(objs) if i not in drop], [p for i, p in enumerate(parts) if i not in drop])


def hang_lights(objs, parts, heads, centres, conf, vs, ground, min_voxels, max_arm, merge_m=0.0):
    """Turn posts carrying lamp heads into single traffic_light objects; a head with no post within max_arm (a
    span wire, or a post the cameras missed) becomes a traffic_light of its own. objs[i] was built from the
    voxel indices parts[i]. Free heads whose centres lie within merge_m of each other (one lamp seen at slightly
    different depths by different views) become one traffic_light."""
    out = list(objs)
    post_ok = [o["kind"] in ("pole", "street_light") and o["height"] >= 2.5 for o in objs]
    hung, free = {}, []
    for hv in heads:
        if len(hv) < min_voxels:
            continue
        c = centres[hv].mean(0)
        bottom = float(centres[hv, 2].min() - vs / 2)
        best, bd = None, max_arm
        for i, o in enumerate(objs):
            if not post_ok[i] or o["z"] + o["height"] < bottom:
                continue
            d = float(np.hypot(o["x"] - c[0], o["y"] - c[1]))
            if d <= bd:
                best, bd = i, d
        if best is None:
            free.append(hv)
        else:
            hung.setdefault(best, []).append(hv)
    if merge_m > 0 and len(free) > 1:
        cl = merge_close(free, [centres[hv, :2].mean(0) for hv in free], merge_m)
        free = [np.concatenate([free[i] for i in c]) for c in cl]
    r3 = lambda a: [round(float(x), 3) for x in a]  # noqa: E731
    for i, hvs in hung.items():
        o = objs[i]
        base = np.array([o["x"], o["y"]])
        cs = [centres[hv].mean(0) for hv in hvs]
        arms = [float(np.linalg.norm(c[:2] - base)) for c in cs]
        far = int(np.argmax(arms))
        hx = cs[far]
        yaw = float(np.arctan2(hx[1] - base[1], hx[0] - base[0])) if arms[far] > vs / 2 else o["yaw"]
        idx = np.concatenate([parts[i]] + hvs)
        P = centres[idx]
        out[i] = _box(dict(kind="traffic_light", x=o["x"], y=o["y"], z=o["z"], height=o["height"], yaw=yaw,
                           n_voxels=len(idx), conf=float(np.mean(conf[idx])), head=r3(hx),
                           arm_length=round(arms[far], 3), lamps=[r3(c) for c in cs]), P, vs)
    for hv in free:
        P = centres[hv]
        c = P.mean(0)
        gz = ground(c[0], c[1], float(P[:, 2].min() - vs / 2))
        out.append(_box(dict(kind="traffic_light", x=c[0], y=c[1], z=gz, height=float(P[:, 2].max() + vs / 2) - gz,
                             yaw=0.0, n_voxels=len(hv), conf=float(np.mean(conf[hv])), head=r3(c), arm_length=0.0,
                             lamps=[r3(c)]), P, vs))
    return out


def extract(v, min_voxels=3, min_height=1.0, trunk_m=1.5, street_light_h=7.0, overhang_m=1.0, path_xy=None,
            z_gap_m=0.5, max_arm=10.0, path_heading=None, merge_m=1.5, min_views=3):
    """Static objects (N3 entries) from a loaded N2 voxel map. path_xy (M,2) and path_heading (M,2): the ego
    trajectory and its forward direction, used to decide which side of a sign plate is its face.
    Duplicates from inconsistent per-view depth: signs, poles / street lights (bases) and free lamp heads
    (centres) within merge_m of another of their kind are merged; a part (pole / sign / lamp head) is dropped unless one of its voxels was
    hit from at least min_views camera views (n_obs)."""
    vs = float(v["voxel_size"])
    centres = v["origin"] + (v["ijk"] + 0.5) * vs
    conf = np.asarray(v["conf"], np.float32)
    zg = int(round(z_gap_m / vs))
    ground = Ground(v, centres)
    path_tree = None
    if path_xy is not None and len(path_xy):
        from scipy.spatial import cKDTree
        path_tree = cKDTree(path_xy)
    sel = np.nonzero(np.isin(v["label"], (POLE, SIGN)))[0]
    comp, ncomp = components(v["ijk"][sel], zg)
    order = np.argsort(comp, kind="stable")
    bounds = np.searchsorted(comp[order], np.arange(ncomp + 1))
    n_obs = np.asarray(v["n_obs"]) if "n_obs" in v else None
    if n_obs is not None and (len(n_obs) == 0 or n_obs.max() <= 1):
        n_obs = None                    # a map without view counts (load_voxels fills ones): no view filter
    seen = (lambda ix: True) if n_obs is None or min_views <= 1 else (lambda ix: int(n_obs[ix].max()) >= min_views)

    def make(ix, base):
        Pg = centres[ix]
        gz = ground(base[0], base[1], float(Pg[:, 2].min() - vs / 2))
        view = None
        if path_tree is not None:
            m = int(path_tree.query(base)[1])
            view = (path_xy[m], None if path_heading is None else path_heading[m])
        return describe(Pg, v["label"][ix], conf[ix], base, gz, vs, street_light_h, overhang_m, view)

    objs, parts = [], []
    for k in range(ncomp):
        idx = sel[order[bounds[k]:bounds[k + 1]]]
        if len(idx) < min_voxels:
            continue
        q = v["ijk"][idx]
        P = centres[idx]
        tr = trunks(q, vs, trunk_m, zg)
        if len(tr) >= 2:
            # one object per trunk: every voxel goes to the nearest trunk axis in xy
            axes = np.array([t.mean(0) for t in tr])
            d = np.linalg.norm(q[:, None, :2] - axes[None], axis=2)
            part = d.argmin(1)
            groups = [(np.nonzero(part == i)[0], axes[i]) for i in range(len(tr))]
        elif len(tr) == 1:
            groups = [(np.arange(len(idx)), tr[0].mean(0))]
        else:
            groups = [(np.arange(len(idx)), None)]
        for g, axis in groups:
            if len(g) < min_voxels or not seen(idx[g]):
                continue
            Pg = P[g]
            base = Pg[:, :2].mean(0) if axis is None else v["origin"][:2] + (axis + 0.5) * vs
            objs.append(make(idx[g], base))
            parts.append(idx[g])
    # duplicates: one plate or post seen at different depths becomes several components close together; signs
    # merge with signs, poles with poles / street lights (a sign next to a pole stays separate)
    for kinds in (("sign",), ("pole", "street_light")):
        objs, parts = _merge_kind(objs, parts, kinds, merge_m, make)
    heads = [h for h in lamp_heads(v, zg) if seen(h)]
    objs = hang_lights(objs, parts, heads, centres, conf, vs, ground, min_voxels, max_arm, merge_m)
    objs = [o for o in objs if o["height"] >= min_height]
    objs.sort(key=lambda o: (o["x"], o["y"]))
    return [dict(id=i + 1, **o) for i, o in enumerate(objs)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--voxels", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--min-voxels", type=int, default=3)
    ap.add_argument("--min-height", type=float, default=1.0)
    ap.add_argument("--street-light-h", type=float, default=7.0)
    ap.add_argument("--overhang", type=float, default=1.0)
    ap.add_argument("--max-arm", type=float, default=10.0, help="farthest a lamp head may hang from its post (m)")
    ap.add_argument("--merge", type=float, default=1.5, help="merge signs / poles / free lamp heads closer than this (m)")
    ap.add_argument("--min-views", type=int, default=3, help="drop parts no voxel of which was seen by this many views")
    ap.add_argument("--truth", type=Path, default=None, help="static_truth.json to score against")
    a = ap.parse_args(argv)
    root = a.root.resolve()
    vp = a.voxels or root / "maps/semantics/voxels.npz"
    out = a.out or vp.with_name("static.json")
    path_xy = heading = None
    pp = root / "poses/ego.npz"
    if pp.exists():
        with np.load(pp) as d:
            path_xy = d["T_world_ego"][:, :2, 3]
            heading = d["T_world_ego"][:, :2, 0]
    objs = extract(load_voxels(vp), a.min_voxels, a.min_height, street_light_h=a.street_light_h,
                   overhang_m=a.overhang, path_xy=path_xy, max_arm=a.max_arm, path_heading=heading,
                   merge_m=a.merge, min_views=a.min_views)
    atomic_write_json(out, dict(format="dashsplat-static", version=1, objects=objs), indent=1)
    kinds = {}
    for o in objs:
        kinds[o["kind"]] = kinds.get(o["kind"], 0) + 1
    print(f"{len(objs)} static objects {kinds} -> {out}")
    if a.truth:
        r = compare_objects(objs, json.loads(a.truth.read_text())["objects"])
        print(json.dumps({k: r[k] for k in r if k != "matches"}))


if __name__ == "__main__":
    main()
