"""Synthetic checks for pipeline/lite/refine.py: injected per-camera clock offsets (+12 ms, -7 ms) and rolling-shutter
readout are recovered from point tracks of a turning, accelerating rig (no footage needed)."""
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipeline.lite import refine as Q  # noqa: E402


def _rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _cam_R(yaw_deg):
    """Camera axes (right, down, forward) in the ego frame (x fwd, y left, z up), looking along yaw."""
    fwd = np.array([1.0, 0, 0])
    right = np.array([0, -1.0, 0])
    down = np.array([0, 0, -1.0])
    R0 = np.stack([right, down, fwd], 1)
    return _rot_z(np.radians(yaw_deg)) @ R0


def _fake_state(offsets, readouts, noise=0.3, seed=0):
    rng = np.random.default_rng(seed)
    names = ["front", "left", "right"]
    yaws = [0.0, 75.0, -75.0]
    cs = object.__new__(Q.CamState)
    cs.names = names
    cs.H = np.full(3, 940.0)
    cs.W = np.full(3, 1448.0)
    cs.Rec0 = np.array([_cam_R(y) for y in yaws])
    cs.pec0 = np.array([[1.7, 0, 1.4], [0.9, 0.7, 1.3], [0.9, -0.7, 1.3]])
    cs.f0 = np.full(3, 1000.0)
    cs.cx0, cs.cy0 = np.full(3, 724.0), np.full(3, 470.0)
    cs.k10, cs.k20 = np.full(3, -0.05), np.zeros(3)
    cs.o0, cs.r0 = np.zeros(3), np.full(3, 0.015)
    cs.x = np.zeros((3, Q.NP))
    true = cs.x.copy()
    true[:, 0] = offsets
    true[:, 1] = np.array(readouts) - 0.015
    # trajectory: speed 8..14 m/s, yaw rate varying (a turn), knots every 0.125 s
    kt = np.arange(0, 12.0 + 1e-9, 0.125)
    tt = np.linspace(0, 12, 4801)
    v = 8 + 0.5 * tt
    w = np.radians(18) * np.sin(tt / 12 * 2 * np.pi) ** 2 * np.sign(np.sin(tt / 6 * np.pi))
    yaw = np.concatenate([[0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(tt))])
    x = np.concatenate([[0], np.cumsum(v[1:] * np.cos(yaw[1:]) * np.diff(tt))])
    y = np.concatenate([[0], np.cumsum(v[1:] * np.sin(yaw[1:]) * np.diff(tt))])
    yk, xk, yyk = (np.interp(kt, tt, q) for q in (yaw, x, y))
    K = Q.Knots(kt, np.array([_rot_z(a) for a in yk]), np.stack([xk, yyk, 0 * xk], 1))
    # world points around the path
    s = rng.uniform(-10, 140, 3000)
    side = rng.choice([-1, 1], 3000) * rng.uniform(3, 15, 3000)
    ys = np.interp(s, x, yaw)
    P = np.stack([np.interp(s, x, x) - np.sin(ys) * side, np.interp(s, x, y) + np.cos(ys) * side,
                  rng.uniform(0, 5, 3000)], 1)
    ct = cs.unpack(true)
    cols = {k: [] for k in ("cam", "pt", "tf", "u", "v")}
    for ci in range(3):
        for tf in np.arange(0.2, 11.8, 1 / 18):
            # iterate row time: v depends on the projection at the row time
            vrow = np.full(len(P), 470.0)
            for _ in range(3):
                tau = tf + ct["o"][ci] + (vrow / 940.0 - 0.5) * ct["r"][ci]
                a = K.index(tau)
                Rt, pt = Q.pose_at(K.t, K.R, K.p, a, tau)
                Xe = np.einsum("nji,nj->ni", Rt, P - pt)
                Xc = (Xe - ct["pec"][ci]) @ ct["Rec"][ci]
                uv = Q.fisheye_project(Xc, 1000.0, 724.0, 470.0, -0.05, 0.0)
                vrow = uv[:, 1]
            d = np.linalg.norm(Xc, axis=1)
            vis = (Xc[:, 2] > 0.3 * d) & (d < 40) & (uv[:, 0] > 0) & (uv[:, 0] < 1448)
            vis &= (uv[:, 1] > 0) & (uv[:, 1] < 940)
            idx = np.nonzero(vis)[0]
            cols["cam"].append(np.full(len(idx), ci)); cols["pt"].append(idx + ci * len(P))
            cols["tf"].append(np.full(len(idx), tf))
            cols["u"].append(uv[idx, 0] + rng.normal(0, noise, len(idx)))
            cols["v"].append(uv[idx, 1] + rng.normal(0, noise, len(idx)))
    o = types.SimpleNamespace(**{k: np.concatenate(v) for k, v in cols.items()})
    o.cam, o.pt = o.cam.astype(int), o.pt.astype(int)
    # compact point ids, keep points with >= 3 observations
    ids, o.pt = np.unique(o.pt, return_inverse=True)
    o.npt = len(ids)
    o.uv = np.stack([o.u, o.v], 1)
    o.ok = np.bincount(o.pt)[o.pt] >= 3
    o.pt_cam = ids // len(P)
    Xtrue = P[ids % len(P)]
    o.a = K.index(o.tf + ct["o"][o.cam])
    S = types.SimpleNamespace(D=types.SimpleNamespace(cams=names), obs=o, K=K, cs=cs, sig_px=np.full(3, noise),
                              prior_mu=np.zeros((3, Q.NP)),
                              lm_obs=None, lm_X=np.zeros((0, 3)), X=Xtrue + rng.normal(0, 0.05, Xtrue.shape))
    return S


def test_recover_injected_offsets_and_readout():
    S = _fake_state([0.0, 0.012, -0.007], [0.015, 0.020, 0.012])
    free = np.zeros((3, Q.NP), bool)
    free[1:, 0] = True       # offsets (front = reference)
    free[:, 1] = True        # readout
    free[1:, 2:5] = True     # rotation corrections
    sig = np.ones((3, Q.NP))
    sig[:, 0], sig[:, 1], sig[:, 2:5] = 0.02, 0.01, np.radians(2)
    P = Q.RigBA(S, free, sig, pts_per_cam=1500)
    r = P.solve(30)
    cx, _, _ = P.unpack(r.x)
    sd = P.sigmas(r)
    assert abs(cx[1, 0] - 0.012) < 0.002, cx[1, 0]
    assert abs(cx[2, 0] + 0.007) < 0.002, cx[2, 0]
    assert abs(cx[1, 1] + 0.015 - 0.020) < 0.004, cx[1, 1]
    assert np.all(sd[:2] < 0.002)


# ----------------------------------------------------------------------------- acceptance gate
def _arc(turn_deg, n=200, length=300.0, scale=1.0):
    """Straight, then a turn of `turn_deg` over the middle third, then straight; 4x4 poses over 30 s."""
    th = np.zeros(n)
    a, b = n // 3, 2 * n // 3
    th[a:b] = np.radians(turn_deg) * np.linspace(0, 1, b - a)
    th[b:] = np.radians(turn_deg)
    step = scale * length / n
    p = np.zeros((n, 2))
    for i in range(1, n):
        p[i] = p[i - 1] + step * np.array([np.cos(th[i]), np.sin(th[i])])
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, 0, 0], T[:, 0, 1], T[:, 1, 0], T[:, 1, 1] = np.cos(th), -np.sin(th), np.sin(th), np.cos(th)
    T[:, :2, 3] = p
    return np.linspace(0, 30, n), T


def test_gate_adopts_consistent_refinement():
    t, Ti = _arc(65)
    _, Tr = _arc(66.5, scale=1.005)
    v = Q.assess_refinement(t, Ti, Tr, {"front": 1.4, "back": 4.9}, {"front": 0.9, "back": 1.0})
    assert v["adopt"], v["reasons"]


def test_gate_rejects_hw3_like_refinement():
    t, Ti = _arc(65)
    _, Tr = _arc(84, scale=0.965)   # 84 deg turn instead of 65, path 3.5 % shorter, reprojection better
    v = Q.assess_refinement(t, Ti, Tr, {"front": 1.35, "back": 4.9}, {"front": 0.9, "back": 0.9})
    assert not v["adopt"]
    assert any("heading" in r for r in v["reasons"]) and any("path length" in r for r in v["reasons"])


def test_gate_rejects_when_reprojection_does_not_improve():
    t, Ti = _arc(65)
    v = Q.assess_refinement(t, Ti, Ti.copy(), {"front": 1.0}, {"front": 1.2})
    assert not v["adopt"] and any("reprojection" in r for r in v["reasons"])


def test_gate_dash_period_and_tolerances():
    t, Ti = _arc(65)
    ok = Q.assess_refinement(t, Ti, Ti.copy(), {"f": 2.0}, {"f": 1.0}, dash_period=(12.1, 12.2))
    bad = Q.assess_refinement(t, Ti, Ti.copy(), {"f": 2.0}, {"f": 1.0}, dash_period=(12.1, 11.5))
    assert ok["adopt"] and not bad["adopt"]
    _, Tr = _arc(65, scale=1.03)
    assert not Q.assess_refinement(t, Ti, Tr, {"f": 2.0}, {"f": 1.0})["adopt"]
    assert Q.assess_refinement(t, Ti, Tr, {"f": 2.0}, {"f": 1.0}, tol=dict(max_len_frac=0.05))["adopt"]


def test_gate_input_uses_median_not_inlier_rms():
    """demo-hf60 60 s window: back inlier RMS 2.74 -> 6.72 px, median 9.2 -> 4.6 px. The gate compares medians."""
    before = {"back": dict(rms_px=2.74, median_px=9.2), "front": dict(rms_px=2.9, median_px=6.9)}
    after = {"back": dict(rms_px=6.72, median_px=4.6), "front": dict(rms_px=1.9, median_px=1.5)}
    assert Q.reproj_px(before) == {"back": 9.2, "front": 6.9}
    t, Ti = _arc(65)
    assert Q.assess_refinement(t, Ti, Ti.copy(), Q.reproj_px(before), Q.reproj_px(after))["adopt"]
    rms_b, rms_a = {c: v["rms_px"] for c, v in before.items()}, {c: v["rms_px"] for c, v in after.items()}
    rms_a["front"] = 3.0
    assert not Q.assess_refinement(t, Ti, Ti.copy(), rms_b, rms_a)["adopt"]
