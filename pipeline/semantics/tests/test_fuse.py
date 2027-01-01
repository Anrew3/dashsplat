"""Voxel fusion, static objects and export on the tiny analytic street of synth.py.

    .venv/bin/python -m pytest pipeline/semantics/tests -q
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipeline.semantics import export, fuse, objects  # noqa: E402
from pipeline.semantics.common import load_voxels, voxel_centres, compare_voxels  # noqa: E402
from pipeline.semantics.tests import synth  # noqa: E402

CAMS = ("front", "left_repeater", "right_repeater", "back")


@pytest.fixture(scope="module")
def street(tmp_path_factory):
    root = tmp_path_factory.mktemp("street")
    synth.make_scene(root, cams=CAMS, seconds=14, moving=True, depth_noise=0.01, label_noise=0.01)
    fuse.main(["--root", str(root)])
    objects.main(["--root", str(root)])
    return root


def test_voxel_schema(street):
    with np.load(street / "maps/semantics/voxels.npz") as d:
        assert d["voxel_size"].dtype == np.float32 and float(d["voxel_size"]) == 0.25
        assert d["origin"].dtype == np.float32 and d["origin"].shape == (3,)
        assert d["ijk"].dtype == np.int32 and d["ijk"].shape[1] == 3
        n = len(d["ijk"])
        assert d["label"].dtype == np.uint8 and d["label"].shape == (n,)
        assert d["conf"].dtype == np.float16 and d["n_obs"].dtype == np.uint16
        assert len(json.loads(str(d["classes"]))) == 19
        assert d["ijk"].min() >= 0
        assert not np.isin(d["label"], (10,) + tuple(range(11, 19))).any()
        assert (d["conf"] > 0).all() and (d["conf"] <= 1).all() and (d["n_obs"] >= 1).all()


def test_geometry_and_classes(street):
    v = load_voxels(street / "maps/semantics/voxels.npz")
    P = voxel_centres(v)
    lab = v["label"]
    road = P[lab == 0]
    assert len(road) > 1000
    # the road lies in the voxel layers around z = 0 (1 % label noise leaves a handful of strays)
    assert (np.abs(road[:, 2]) > 0.25).mean() < 0.002
    assert (np.abs(road[:, 1]) > synth.ROAD_HALF + 0.5).mean() < 0.002
    bld = P[lab == 2]
    assert len(bld) > 1000 and np.all(np.abs(np.abs(bld[:, 1]) - synth.BUILD_Y) < 0.5)
    assert np.median(v["conf"][lab == 2]) > 0.9
    # each pole has pole voxels within one voxel of its axis
    for x, y, h, r, kind in synth.POLES:
        near = (lab == 5) & (np.hypot(P[:, 0] - x, P[:, 1] - y) < r + 0.36)
        assert near.sum() >= 4 * h / 2, (x, y, near.sum())


def test_dynamic_and_movable_dropped(street):
    v = load_voxels(street / "maps/semantics/voxels.npz")
    P = voxel_centres(v)
    above = P[:, 2] > 0.3
    # parked car (label car, dropped as movable): nothing solid left inside its box
    (x0, x1), (y0, y1), (z0, z1) = synth.PARKED
    inside = above & (P[:, 0] > x0 + 0.3) & (P[:, 0] < x1 - 0.3) & (P[:, 1] > y0 + 0.3) & (P[:, 1] < y1 - 0.3)
    assert inside.sum() <= 2
    # moving car (dyn mask) never leaves voxels in its lane
    lane = above & (P[:, 1] > -4.5) & (P[:, 1] < -2.7) & (P[:, 2] < 1.6)
    assert lane.sum() <= 2


def test_carving_removes_floaters(tmp_path):
    synth.make_scene(tmp_path, cams=("front",), seconds=8)
    rng = np.random.default_rng(1)
    for f in sorted((tmp_path / "depth/front").glob("*.npy")):
        z = np.load(f).astype(np.float32)
        m = rng.random(z.shape) < 0.03                 # 3 % outliers pulled towards the camera
        z[m] *= rng.uniform(0.3, 0.8, m.sum())
        np.save(f, z.astype(np.float16))
    counts = {}
    for carve in (8, 0):
        out = tmp_path / f"v{carve}.npz"
        fuse.main(["--root", str(tmp_path), "--carve-stride", str(carve), "--out", str(out)])
        v = load_voxels(out)
        P = voxel_centres(v)
        air = (P[:, 2] > 0.75) & (np.abs(P[:, 1]) < 6) & ~((P[:, 0] > 29) & (P[:, 0] < 35))
        counts[carve] = int(air.sum())
    assert counts[8] == 0 and counts[0] > counts[8]


def test_static_objects(street):
    doc = json.loads((street / "maps/semantics/static.json").read_text())
    assert doc["format"] == "dashsplat-static" and doc["version"] == 1
    objs = doc["objects"]
    truth = [dict(id=i, kind=k, x=x, y=y, z=0.0, height=h) for i, (x, y, h, r, k) in enumerate(synth.POLES)]
    from pipeline.semantics.common import compare_objects
    r = compare_objects(objs, truth, max_dist=1.0)
    assert r["found"] == 4 and r["matched"] == 4 and r["kind_correct"] == 4, r
    assert r["xy_err_max"] < 0.3
    for m in r["matches"]:
        assert abs(m["height_err"]) <= 0.5 and m["z_err"] <= 0.25
    by = {o["kind"]: o for o in objs}
    assert abs(abs(by["street_light"]["yaw"]) - np.pi / 2) < 0.3   # arm along +y
    assert abs(by["sign"]["yaw"] + np.pi / 2) < 0.3                  # plate faces the road (-y from y = +8)
    base = {"id", "kind", "x", "y", "z", "height", "yaw", "size", "n_voxels", "conf"}
    for o in objs:
        assert set(o) == base | ({"head", "arm_length", "lamps"} if o["kind"] == "traffic_light" else set())


def test_split_merged_poles():
    """Two poles joined by a sign spanning them become two objects."""
    vs = 0.25
    ijk = [(i, 0, k) for i in (0, 12) for k in range(20)] + [(i, 0, k) for i in range(13) for k in (14, 15)]
    ijk = np.array(ijk)
    lab = np.where(ijk[:, 2] >= 14, 7, 5).astype(np.uint8)
    lab[(ijk[:, 0] == 0) | (ijk[:, 0] == 12)] = 5
    v = dict(voxel_size=vs, origin=np.zeros(3), ijk=ijk, label=lab, conf=np.ones(len(ijk), np.float32),
             n_obs=np.ones(len(ijk)))
    objs = objects.extract(v)
    assert len(objs) == 2
    xs = sorted(o["x"] for o in objs)
    assert abs(xs[0] - 0.125) < 0.01 and abs(xs[1] - 3.125) < 0.01


def read_n5(d, doc):
    """(centres, records) of every chunk of an N5 version 2 export"""
    P, R = [], []
    for c in doc["voxel"]["chunks"]:
        raw = (d / c["file"]).read_bytes()
        assert len(raw) == 8 * c["count"]
        rec = np.frombuffer(raw, export.RECORD)
        q = np.stack([rec["i"], rec["j"], rec["k"]], 1)
        assert q.min() >= 0
        P.append(np.asarray(c["origin"]) + (q + 0.5) * doc["voxel"]["size"])
        R.append(rec)
    return np.concatenate(P), np.concatenate(R)


@pytest.mark.parametrize("chunk", [1024, 64])
def test_export(street, tmp_path, chunk):
    scene = tmp_path / "scene"
    doc = export.export(street, scene, chunk=chunk)
    d = scene / "semantics"
    assert json.loads((d / "semantics.json").read_text()) == doc
    assert doc["format"] == "dashsplat-semantics" and doc["version"] == 2
    assert doc["lanes"] == "lanes.json" and doc["static"] == "static.json"
    assert all(set(c) == {"id", "name", "color"} and len(c["color"]) == 7 for c in doc["classes"])
    ch = doc["voxel"]["chunks"]
    assert (len(ch) == 1) == (chunk == 1024) and sum(c["count"] for c in ch) == doc["voxel"]["count"]
    assert sorted(p.name for p in d.glob("voxels*.bin")) == sorted(c["file"] for c in ch)
    P, rec = read_n5(d, doc)
    v = load_voxels(street / "maps/semantics/voxels.npz")
    a = np.lexsort(np.round(voxel_centres(v), 3).T)
    b = np.lexsort(np.round(P, 3).T)
    assert np.allclose(voxel_centres(v)[a], P[b], atol=1e-3)
    assert np.array_equal(v["label"][a], rec["label"][b])
    assert np.abs(rec["conf"][b] / 255 - v["conf"][a]).max() <= 0.5 / 255 + 1e-3
    assert (d / "static.json").read_bytes() == (street / "maps/semantics/static.json").read_bytes()
    assert json.loads((d / "lanes.json").read_text()) == dict(format="dashsplat-lanes", version=1, lines=[])


def test_compare_voxels_self(street):
    v = load_voxels(street / "maps/semantics/voxels.npz")
    r = compare_voxels(v, v, tol=0)
    assert r["_occupancy"] == dict(precision=1.0, recall=1.0) and r["_labelled"]["precision"] == 1.0


def test_export_long_drive(tmp_path):
    """A 12 km map (beyond int16 at 0.25 m) exports as several chunks, each within int16."""
    vs = 0.25
    i = np.arange(0, 48000, 7)
    ijk = np.stack([i, i % 300, np.zeros_like(i)], 1).astype(np.int32)
    root = tmp_path / "rs"
    from pipeline.semantics.common import save_voxels
    save_voxels(root / "maps/semantics/voxels.npz", vs, np.array([-5000.0, 20.0, -1.0]), ijk,
                np.full(len(i), 2, np.uint8), np.ones(len(i)), np.ones(len(i)))
    doc = export.export(root, tmp_path / "scene")
    assert len(doc["voxel"]["chunks"]) == 47
    P, rec = read_n5(tmp_path / "scene/semantics", doc)
    want = np.array([-5000.0, 20.0, -1.0]) + (ijk + 0.5) * vs
    assert np.allclose(np.sort(P[:, 0]), np.sort(want[:, 0]), atol=1e-3)


def test_components_sparse():
    """Sparse labelling matches 26-connectivity with the vertical gap rule, and stays small on a 3 km map."""
    ijk = np.array([(0, 0, 0), (1, 1, 1), (3, 0, 0), (3, 0, 4), (3, 0, 9), (12000, 12000, 0), (12000, 12001, 1)])
    lab, n = objects.components(ijk, z_gap=0)
    assert n == 5 and lab[0] == lab[1] and lab[5] == lab[6] and len({lab[2], lab[3], lab[4]}) == 3
    lab, n = objects.components(ijk, z_gap=2)       # joins vertical gaps of up to 4 empty voxels
    assert n == 3 and lab[2] == lab[3] == lab[4]
    # 3 km x 3 km of scattered poles: a dense box grid would be 12000 x 12000 x 40 cells
    import tracemalloc
    rng = np.random.default_rng(0)
    xy = rng.integers(0, 12000, (4000, 2))
    ijk = np.concatenate([np.c_[np.repeat(xy, 24, 0), np.tile(np.arange(24), 4000)],
                          np.c_[xy + 2, np.zeros(4000, int)]]).astype(np.int32)
    lab = np.r_[np.full(4000 * 24, 5), np.zeros(4000, int)].astype(np.uint8)
    v = dict(voxel_size=0.25, origin=np.zeros(3), ijk=ijk, label=lab, conf=np.ones(len(ijk), np.float32),
             n_obs=np.ones(len(ijk)))
    tracemalloc.start()
    objs = objects.extract(v)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(objs) >= 3900 and peak < 200e6, (len(objs), peak)


def plate(x, y, normal_axis, half=0.5, z0=1.9):
    """sign voxels of a plate whose normal is along x (normal_axis 0) or y (1), on a post."""
    vs = 0.25
    i0, j0 = int(x / vs), int(y / vs)
    pts = [(i0, j0, k) for k in range(int(z0 / vs))]
    span = range(-int(half / vs), int(half / vs) + 1)
    for s_ in span:
        for k in range(int(z0 / vs), int(z0 / vs) + 3):
            pts.append((i0, j0 + s_, k) if normal_axis == 0 else (i0 + s_, j0, k))
    ijk = np.array(pts)
    lab = np.where(ijk[:, 2] >= int(z0 / vs), 7, 5).astype(np.uint8)
    lab[(ijk[:, 0] == i0) & (ijk[:, 1] == j0) & (ijk[:, 2] < int(z0 / vs))] = 5
    return ijk, lab


@pytest.mark.parametrize("direction", [1, -1])
def test_sign_facing(direction):
    """A plate across the road faces the approaching ego; a plate along the road faces the road."""
    path = np.stack([np.linspace(-50, 150, 401), np.zeros(401)], 1)[::direction]
    head = np.tile([direction, 0.0], (len(path), 1))
    for (x, y, axis), want in (((84.0, -7.8, 0), np.pi if direction > 0 else 0.0),
                               ((52.0, 8.0, 1), -np.pi / 2), ((30.0, -8.0, 1), np.pi / 2)):
        ijk, lab = plate(x, y, axis)
        v = dict(voxel_size=0.25, origin=np.zeros(3), ijk=ijk, label=lab, conf=np.ones(len(ijk), np.float32),
                 n_obs=np.ones(len(ijk)))
        (o,) = objects.extract(v, path_xy=path, path_heading=head)
        assert o["kind"] == "sign"
        assert abs(np.angle(np.exp(1j * (o["yaw"] - want)))) < 0.2, (x, y, o["yaw"], want)


def test_traffic_light_one_per_mast():
    """Post + arm (pole voxels) + two lamp heads, one hung below the arm and one beyond its end: one object."""
    vs = 0.25
    pts, lab = [], []
    for k in range(24):                                   # 6 m post at (0, 0)
        pts.append((0, 0, k)); lab.append(5)
    for j in range(1, 21):                                # arm to y = 5 m at z ~ 5.9
        pts.append((0, j, 23)); lab.append(5)
    for jc in (12, 26):                                   # heads at y = 3.1 and 6.6 m (the second off the arm)
        for k in range(18, 22):
            for dj in (0, 1):
                pts.append((0, jc + dj, k)); lab.append(6)
    v = dict(voxel_size=vs, origin=np.zeros(3), ijk=np.array(pts), label=np.array(lab, np.uint8),
             conf=np.ones(len(pts), np.float32), n_obs=np.ones(len(pts)))
    (o,) = objects.extract(v)
    assert o["kind"] == "traffic_light" and abs(o["x"] - 0.125) < 0.01 and abs(o["y"] - 0.125) < 0.01
    assert abs(o["height"] - 6.0) < 0.01 and abs(o["yaw"] - np.pi / 2) < 0.05
    assert abs(o["head"][1] - 6.75) < 0.01 and abs(o["arm_length"] - 6.625) < 0.01 and len(o["lamps"]) == 2
    assert o["size"][1] > 6.5


def test_carve_wide_angle_ray():
    """A fisheye ray far off-axis (range = 4 x z-depth) crosses a candidate outside the dense window: it still
    gets its misses from the sparse lookup."""
    lo, shape = np.array([-10, -10, -2]), np.array([20, 20, 4])      # dense window: |x|, |y| < 10 voxels
    cand = np.sort(fuse.pack(np.array([[5, 0, 0], [30, 0, 0], [60, 0, 0]])))
    slot = np.full(int(np.prod(shape)), -1, np.int32)
    q = fuse.unpack(cand) - lo
    ins = np.all((q >= 0) & (q < shape), 1)
    slot[(q[ins, 0] * shape[1] + q[ins, 1]) * shape[2] + q[ins, 2]] = np.nonzero(ins)[0]
    orig = np.array([[0.5, 0.5, 0.5]], np.float32)
    dirs = np.array([[1.0, 0.0, 0.0]], np.float32)
    nk = np.array([2 * 50])                                            # 50 voxels of free space, step 0.5
    miss = np.zeros(len(cand))
    fuse.march(orig, dirs, nk, 0.5, lo, shape, slot, miss, cand, (-2, 2))
    assert miss.tolist() == [2, 2, 0]                                  # 30 is beyond the window, 60 beyond the ray
    miss[:] = 0
    fuse.march(orig, dirs, nk, 0.5, lo, shape, slot, miss)             # dense window only: the old behaviour
    assert miss.tolist() == [2, 0, 0]
