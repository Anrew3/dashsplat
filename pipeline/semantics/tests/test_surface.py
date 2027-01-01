"""Surface (TSDF + marching cubes, N7) on the tiny analytic street of synth.py: facades at |y| = 14 m, 10 m tall."""
import numpy as np
import pytest

from pipeline.semantics import surface as S
from pipeline.semantics.tests import synth

CAMS = ("front", "left_repeater", "right_repeater")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("surf")
    synth.make_scene(root, cams=CAMS, seconds=6, size=(362, 234), moving=True, depth_noise=0.01, label_noise=0.01)
    # the test cameras are coarse (362 px across a fisheye), so a 0.1 m near grid and every depth pixel
    s = S.Surface(root, near_voxel=0.1, stride=1, far_stride=2, colours=False, log=lambda *a: None)
    s.run()
    doc = S.write_surface(root / "scene", s)
    return root, s, doc


def test_facades_are_smooth_and_in_place(built):
    root, s, doc = built
    _, chunks = S.read_surface(root / "scene")
    V = np.concatenate([c[1] for c in chunks if c[0] == "near"])
    L = np.concatenate([c[4] for c in chunks if c[0] == "near"])
    b = V[(L == S.BUILDING) & (V[:, 2] > 0.5) & (V[:, 2] < 9.0)]
    assert len(b) > 100
    err = np.abs(np.abs(b[:, 1]) - synth.BUILD_Y)
    assert np.median(err) < 0.05 and np.percentile(err, 90) < 0.15


def test_normals_face_the_street(built):
    root, s, doc = built
    _, chunks = S.read_surface(root / "scene")
    for layer, V, F, C, L in chunks:
        if layer != "near":
            continue
        fn, a = S.face_normals(V, F)
        tc = S.tri_class(L, F)
        c = V[F].mean(1)
        sel = tc == S.BUILDING
        if sel.sum() > 20:
            # facade at +y faces -y and vice versa: the area-weighted normal points to the street
            f = fn[sel, 1] * np.sign(c[sel, 1])
            assert np.sum(f * a[sel]) / a[sel].sum() < -0.6


def test_ground_and_movers_left_out(built):
    root, s, doc = built
    _, chunks = S.read_surface(root / "scene")
    for layer, V, F, C, L in chunks:
        if layer == "massing":
            continue
        tc = S.tri_class(L, F)
        assert not np.isin(tc, (13, 10)).any()          # no car, no sky
        # the flat street is left to the ground atlas (the test street has no curbs; a few label-noise faces)
        assert np.isin(tc, S.GROUND).mean() < 0.05


def test_decimation_and_massing(built):
    root, s, doc = built
    st = doc["stats"]
    assert st["triangles"]["near"] < st["triangles_before_decimation"]["near"]
    m = [c for c in doc["chunks"] if c["layer"] == "massing"]
    assert m and st["massing"]
    assert max(b["height"] for b in st["massing"]) == pytest.approx(synth.BUILD_H, abs=0.6)


def test_decimate_keeps_a_cube_sharp():
    # a finely tessellated unit cube: clustering must collapse the faces but keep the corners
    n = 12
    g = np.linspace(0, 1, n + 1)
    Vs, Fs = [], []
    for ax in range(3):
        for side in (0, 1):
            o1, o2 = [a for a in range(3) if a != ax]
            A, B = np.meshgrid(g, g, indexing="ij")
            P = np.zeros((A.size, 3))
            P[:, ax] = side
            P[:, o1], P[:, o2] = A.ravel(), B.ravel()
            idx = np.arange(A.size).reshape(n + 1, n + 1) + sum(len(v) for v in Vs)
            q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
            Fs.append(np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]))
            Vs.append(P)
    V, F = np.concatenate(Vs), np.concatenate(Fs)
    L = np.full(len(V), 2, np.uint8)
    C = np.full((len(V), 3), 128, np.uint8)
    V2, F2, L2, C2, _ = S.decimate(V, F, L, C, np.zeros(len(V), bool), 1 / n, budget=10 ** 6)
    assert len(F2) < len(F) / 2
    # every original corner is still (nearly) a vertex
    for c in np.array(np.meshgrid([0, 1], [0, 1], [0, 1])).reshape(3, -1).T:
        assert np.min(np.linalg.norm(V2 - c, axis=1)) < 0.03


def test_extrude_and_simplify():
    ring = np.array([[0, 0], [5, 0], [5, 0.01], [10, 0], [10, 8], [0, 8]], float)
    p = S.simplify_ring(ring, 0.1)
    assert len(p) == 4
    V, F = S.extrude(p, 0.0, 6.0)
    assert V[:, 2].max() == 6.0 and len(F) == 4 * 2 + 2
