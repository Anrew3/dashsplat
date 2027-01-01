"""Unit tests for the video-only ingest clock and the VO geometry helpers (no footage needed)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipeline.ingest import video_only as V  # noqa: E402
from pipeline.lite import vo  # noqa: E402


def test_frame_times_pulldown_36_to_24():
    t = V.frame_times(7, 24.0, 36.0, 0)
    assert np.allclose(t * 36, [0, 1, 3, 4, 6, 7, 9])
    t1 = V.frame_times(5, 24.0, 36.0, 1)
    assert np.allclose(t1 * 36, [0, 2, 3, 5, 6])
    assert np.allclose(V.frame_times(4, 24.0, 0.0), np.arange(4) / 24)
    # every second frame is exactly 3 source frames apart, whatever the phase
    assert np.allclose(np.diff(t[::2]), 3 / 36)


def test_pulldown_phase_detects_short_intervals():
    e = np.tile([2.0, 1.0], 50)  # e[i] = motion i-1 -> i: small into odd frames
    assert V.pulldown_phase(e)[0] == 0
    assert V.pulldown_phase(np.tile([1.0, 2.0], 50))[0] == 1


def test_kabsch_and_rotvec_roundtrip():
    rng = np.random.default_rng(1)
    R = vo.Rmat([0.02, -0.05, 0.01])
    a = rng.normal(size=(50, 3))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    assert np.allclose(vo.kabsch(a, a @ R.T), R, atol=1e-9)
    assert np.allclose(vo.rodrigues(vo.rotvec(R)[None])[0], R, atol=1e-9)


def test_triangulate_midpoint_recovers_points():
    rng = np.random.default_rng(2)
    X = rng.uniform([-3, -1, 5], [3, 2, 20], size=(40, 3))
    R, t = vo.Rmat([0.0, 0.03, 0.0]), np.array([0.1, 0.0, -1.0])  # X_b = R X_a + t
    ra = X / np.linalg.norm(X, axis=1, keepdims=True)
    Xb = X @ R.T + t
    rb = Xb / np.linalg.norm(Xb, axis=1, keepdims=True)
    Xt, ang, s, u = vo.triangulate(ra, rb, R, t)
    assert np.allclose(Xt, X, atol=1e-6) and (ang > 0).all()


def test_lag_fit_finds_offset():
    tf = np.arange(0, 30, 1 / 12)
    yf = np.sin(tf / 2) * np.exp(-((tf - 10) / 4) ** 2)
    true = 0.35
    tc = np.arange(0, 29, 1 / 12)
    yc = np.interp(tc + true, tf, yf)
    o, e, _ = vo.lag_fit(tf, yf, tc, yc, max_s=1.0)
    assert abs(o - true) < 0.01


def test_ypr_roundtrip_with_rig_prior_convention():
    from pipeline.lite.rig_prior import T_ego_cam
    for ypr in [(0.0, 1.1, 0.0), (142.8, -2.0, 0.5), (-141.8, -3.0, -0.3)]:
        R = T_ego_cam(np.zeros(3), *ypr)[:3, :3]
        assert np.allclose(vo.ypr_of(R), ypr, atol=1e-6)
