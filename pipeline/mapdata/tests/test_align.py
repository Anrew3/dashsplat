"""Alignment unit tests on a synthetic city: shift the map by a known offset and recover it.

Run: ~/orca/dashsplat/.venv/bin/python -m pytest pipeline/mapdata/tests -q
"""
import math

import numpy as np

from pipeline.mapdata import align


def make_city():
    """main road along x (2 lanes, 7 m), a cross street at x=200 (2 lanes); lots of 22 x 14 m buildings."""
    roads = [dict(pts=np.array([[-20.0, 0.0], [420.0, 0.0]]), lanes=2, width=7.0, highway='primary'),
             dict(pts=np.array([[200.0, -150.0], [200.0, 150.0]]), lanes=2, width=7.0, highway='residential')]
    rings = []
    for x0 in np.arange(0, 400, 34.0):
        for side in (-1, 1):
            if abs(x0 + 11 - 200) < 14:
                continue
            y0 = 10.0 if side > 0 else -24.0
            rings.append(np.array([[x0, y0], [x0 + 22, y0], [x0 + 22, y0 + 14], [x0, y0 + 14]]))
    # buildings on the cross street, flush at 12 m
    for y0 in (30.0, 70.0, -60.0, -100.0):
        for x0 in (212.0, 166.0):
            rings.append(np.array([[x0, y0], [x0 + 22, y0], [x0 + 22, y0 + 25], [x0, y0 + 25]]))
    return roads, rings


def make_evidence(rings, roads, rng, noise=0.1):
    """Observed building faces: edge samples within 14 m of a road centreline; lane lines at the true boundaries."""
    P, _ = align.footprint_samples(rings, 0.25)
    near = np.zeros(len(P), bool)
    for r in roads:
        Pc, _ = align.sample_polyline(r['pts'], 0.5)
        d, _ = __import__('scipy.spatial', fromlist=['cKDTree']).cKDTree(Pc).query(P)
        near |= d < 14.0
    b = P[near] + rng.normal(0, noise, (int(near.sum()), 2))
    ls = []
    for pts, _ in align.lane_boundary_lines(roads):
        p, _ = align.sample_polyline(pts, 1.0)
        ls.append(p)
    lanes = np.concatenate(ls) + rng.normal(0, noise, (sum(len(x) for x in ls), 2))
    return b, lanes


def shifted(rings, roads, theta, t, c):
    q = [align._apply(r, np.zeros_like(r), theta, t, c)[0] for r in rings]
    rd = [dict(r, pts=align._apply(r['pts'], np.zeros_like(r['pts']), theta, t, c)[0]) for r in roads]
    return q, rd


def check(theta, t, tol_m=0.3, tol_deg=0.25, use_lanes=True, seed=0):
    rng = np.random.default_rng(seed)
    roads, rings = make_city()
    eb, el = make_evidence(rings, roads, rng)
    c = np.array([200.0, 0.0])
    mr, mroads = shifted(rings, roads, theta, np.asarray(t), c)
    res = align.align(mr, mroads, eb, el if use_lanes else np.zeros((0, 2)), center=c)
    assert res['ok'], res
    # applying the result to the shifted map must land it back on the truth
    back = align.apply_transform(mr[0], res)
    err = np.hypot(*(back - rings[0]).T).max()
    assert err < tol_m, (err, res)
    assert abs(math.degrees(res['theta'] + theta)) < tol_deg, res
    return res


def test_recover_translation():
    res = check(0.0, (3.1, -2.4))
    assert res['residual_after']['buildings']['median'] < 0.2
    assert res['residual_after']['buildings']['median'] < res['residual_before']['buildings']['median']


def test_recover_translation_and_rotation():
    check(math.radians(0.6), (-4.2, 3.3))


def test_recover_gps_size_shifts():
    for t in [(1.0, 1.0), (-5.0, 2.0), (0.0, -4.0), (4.0, 4.0)]:
        check(0.0, t)


def test_buildings_only():
    check(0.0, (2.5, -3.5), tol_m=0.4, use_lanes=False)


def test_zero_shift_stays_zero():
    res = check(0.0, (0.0, 0.0))
    assert np.hypot(*res['t']) < 0.15


def test_reject_large_shift():
    rng = np.random.default_rng(1)
    roads, rings = make_city()
    eb, el = make_evidence(rings, roads, rng)
    c = np.array([200.0, 0.0])
    mr, mroads = shifted(rings, roads, 0.0, np.array([0.0, 9.5]), c)
    res = align.align(mr, mroads, eb, el, center=c, max_shift=8.0)
    # either it could not converge from 9.5 m or it was rejected: the map must not be moved by a bad estimate
    assert (not res['ok']) or np.hypot(*res['t']) <= 8.0
    if not res['ok']:
        assert res['theta'] == 0.0 and res['t'] == [0.0, 0.0]


def test_not_enough_evidence():
    roads, rings = make_city()
    res = align.align(rings, roads, np.zeros((0, 2)), np.zeros((0, 2)))
    assert not res['ok']
