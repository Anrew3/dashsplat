"""Alignment on the real dev map (not a unit test: needs a built scene).

Treats the built map as truth, fabricates the evidence a drive would give (building faces within 35 m of the route,
lane lines of the roads within 40 m, 10 cm noise), shifts the map by a known offset and recovers it.

  python -m pipeline.mapdata.tests.devmap_align <scene dir> [dx dy deg]
"""
import json
import math
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

from pipeline.mapdata import align


def main(scene, dx=3.2, dy=-2.1, deg=0.4):
    d = os.path.join(scene, 'mapdata')
    b = json.load(open(os.path.join(d, 'buildings.json')))['items']
    r = json.load(open(os.path.join(d, 'roads.json')))['items']
    rings = [np.asarray(x['ring']).reshape(-1, 2) for x in b]
    roads = [dict(pts=np.asarray(x['pts']).reshape(-1, 3)[:, :2], lanes=x['lanes'], width=x['width'], oneway=x['oneway'],
                  highway=x['hw']) for x in r]
    dr = json.load(open(os.path.join(scene, 'drive.json')))
    route = np.stack([dr['x'], dr['y']], 1)
    tree = cKDTree(route)
    rng = np.random.default_rng(0)
    P, _ = align.footprint_samples(rings, 0.25)
    dist, _ = tree.query(P)
    eb = P[dist < 35] + rng.normal(0, 0.1, (int((dist < 35).sum()), 2))
    L = []
    for pts, _ in align.lane_boundary_lines([x for x in roads if x['highway'] in ('primary', 'secondary', 'tertiary')]):
        p, _ = align.sample_polyline(pts, 1.0)
        L.append(p[tree.query(p)[0] < 40])
    el = np.concatenate(L)
    el = el + rng.normal(0, 0.1, el.shape)
    c = route.mean(0)
    th = math.radians(deg)
    mr = [align._apply(x, np.zeros_like(x), th, np.array([dx, dy]), c)[0] for x in rings]
    mroads = [dict(x, pts=align._apply(x['pts'], np.zeros_like(x['pts']), th, np.array([dx, dy]), c)[0]) for x in roads]
    res = align.align(mr, [x for x in mroads if x['highway'] not in ('footway', 'path')], eb, el, center=c)
    back = align.apply_transform(np.vstack(mr), res)
    err = np.hypot(*(back - np.vstack(rings)).T)
    print(json.dumps(dict(
        applied_offset=[dx, dy, deg], evidence=dict(buildings=len(eb), lanes=len(el)), ok=res['ok'],
        recovered_t=[round(v, 3) for v in res['t']], recovered_deg=round(math.degrees(res['theta']), 3),
        sigma=res['sigma'], residual_before=res['residual_before'], residual_after=res['residual_after'],
        map_error_after_m=dict(median=round(float(np.median(err)), 3), p95=round(float(np.percentile(err, 95)), 3),
                               max=round(float(err.max()), 3))), indent=1))


if __name__ == '__main__':
    a = sys.argv[1:]
    main(a[0], *[float(v) for v in a[1:4]])
