"""Per-instance reconstruction (instances.py) on the tiny analytic street of synth.py.

    .venv/bin/python -m pytest pipeline/semantics/tests/test_instances.py -q
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipeline.semantics import fuse, instances as I, objects  # noqa: E402
from pipeline.semantics.common import class_rgb  # noqa: E402
from pipeline.semantics.tests import synth  # noqa: E402

CAMS = ("front", "left_repeater", "right_repeater", "back")


@pytest.fixture(scope="module")
def street(tmp_path_factory):
    root = tmp_path_factory.mktemp("inst")
    synth.make_scene(root, cams=CAMS, seconds=14, size=(362, 234), depth_noise=0.01, label_noise=0.01)
    # frame tables + JPEGs (class colours) for the keyframes, as an ingest would write them
    lut = class_rgb()
    kf = json.loads((root / "depth/keyframes.json").read_text())["frames"]
    for c in CAMS:
        (root / "data/drive/cams").mkdir(parents=True, exist_ok=True)
        (root / "data/drive/frames" / c).mkdir(parents=True, exist_ok=True)
        rows = [dict(n=e["n"], t=e["t"], clip="", idx=e["n"]) for e in kf[c]]
        (root / "data/drive/cams" / f"{c}.json").write_text(json.dumps(rows))
        for e in kf[c]:
            lab = cv2.imread(str(root / "masks/semantic" / c / f"{e['n']:06d}.png"), cv2.IMREAD_UNCHANGED)
            cv2.imwrite(str(root / "data/drive/frames" / c / f"{e['n']:06d}.jpg"), lut[lab][..., ::-1])
    fuse.main(["--root", str(root)])
    objects.main(["--root", str(root)])
    # a false seed (no pole there): the multi-view check must reject it
    st = json.loads((root / "maps/semantics/static.json").read_text())
    st["objects"].append(dict(id=999, kind="pole", x=58.0, y=-5.0, z=0.0, height=5.0, yaw=0.0, size=[0.4, 0.4, 5.0],
                              n_voxels=10, conf=0.5))
    (root / "maps/semantics/static.json").write_text(json.dumps(st))
    I.main(["--root", str(root), "--scene", str(root / "scene"), "--kinds", "pole,street_light,sign",
            "--depth-sigma", "0.01", "--max-views", "40"])
    return root


def test_poles_reconstructed(street):
    d = json.loads((street / "maps/semantics/instances.json").read_text())
    recs = d["instances"]
    for x, y, h, r, kind in synth.POLES:
        if kind != "pole":
            continue
        near = [q for q in recs if q["status"] == "observed" and "axis" in q
                and np.hypot(q["axis"]["p"][0] - x, q["axis"]["p"][1] - y) < 0.3]
        assert near, f"pole at {x},{y} not reconstructed"
        q = near[0]
        assert abs(q["z1"] - h) < 0.5, q["z1"]
        assert q["base_radius"] < 0.35
        assert q["consistency"]["precision"] > 0.55
        assert q["n_observed"] > 0.5 * q["n_points"]


def test_false_seed_rejected(street):
    d = json.loads((street / "maps/semantics/instances.json").read_text())
    fake = [q for q in d["instances"] if q["seed"]["id"] == 999]
    assert fake and fake[0]["status"] != "observed"


def test_n9_written(street):
    meta = json.loads((street / "scene/semantics/instances.json").read_text())
    assert meta["format"] == "dashsplat-instances" and meta["version"] == 1
    raw = (street / "scene/semantics/instances.bin").read_bytes()
    assert len(raw) == meta["points"]["count"] * I.REC.itemsize
    rec = np.frombuffer(raw, I.REC)
    assert set(np.unique(rec["flags"])) <= {I.FLAG_OBSERVED, I.FLAG_PREDICTED}
    obs = [i for i in meta["instances"] if i["status"] == "observed"]
    assert obs and all("points" in i for i in obs)
    n = sum(i["points"]["count"] for i in obs)
    assert n == len(rec)
    # normals are unit-ish, points lie inside their instance's bbox (+1 cell)
    nn = np.linalg.norm(np.stack([rec["nx"], rec["ny"], rec["nz"]], 1).astype(float), axis=1) / 127
    assert np.median(nn) > 0.9
    o = np.array(meta["origin"])
    for i in obs:
        p = rec[i["points"]["offset"]:i["points"]["offset"] + i["points"]["count"]]
        X = np.stack([p["x"], p["y"], p["z"]], 1) + o
        lo, hi = np.array(i["bbox"][:3]), np.array(i["bbox"][3:])
        assert np.all(X > lo - 0.1) and np.all(X < hi + 0.1)


def test_tree_seeds_split_touching_crowns():
    vs = 0.25
    pts = []
    for cx in (0.0, 4.5):                               # two crowns 4.5 m apart, radius 2.5 m, overlapping
        g = np.mgrid[-2.5:2.6:vs, -2.5:2.6:vs, -2.5:2.6:vs].reshape(3, -1).T
        g = g[np.linalg.norm(g, axis=1) <= 2.5]
        pts.append(g + [cx, 10.0, 5.0])
        pts.append(np.stack([np.full(10, cx), np.full(10, 10.0), np.arange(10) * vs], 1))   # trunk
    P = np.concatenate(pts)
    gx, gy = np.meshgrid(np.arange(-6, 11, vs), np.arange(4, 16, vs))
    ground = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], 1)
    X = np.concatenate([P, ground])
    lab = np.r_[np.full(len(P), I.VEG), np.zeros(len(ground))].astype(np.uint8)
    origin = np.array([-10.0, 0.0, -vs / 2])
    ijk = np.unique(np.floor((X - origin) / vs).astype(int), axis=0, return_index=True)
    v = dict(voxel_size=vs, origin=origin, ijk=ijk[0], label=lab[ijk[1]])
    path = np.stack([np.linspace(-10, 15, 50), np.zeros(50)], 1)
    seeds = I.tree_seeds(v, path, max_dist=20)
    assert len(seeds) == 2
    xs = sorted(s.base[0] for s in seeds)
    assert abs(xs[0] - 0.0) < 1.0 and abs(xs[1] - 4.5) < 1.0


def test_select_views_spreads_directions():
    ang = np.radians(np.r_[np.linspace(0, 20, 50), np.linspace(160, 180, 50)])
    cands = [dict(dir=np.array([np.cos(a), np.sin(a), 0.0]), dist=10.0, key=True) for a in ang]
    sel = I.select_views(cands, max_views=4)
    a = sorted(np.degrees(np.arctan2(c["dir"][1], c["dir"][0])) for c in sel)
    assert a[0] < 5 and a[-1] > 175           # both ends of both groups are used
    assert any(x > 90 for x in a) and any(x < 90 for x in a)
