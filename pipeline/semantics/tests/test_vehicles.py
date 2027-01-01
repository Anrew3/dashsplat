"""Tracked road users (vehicles.py) on the analytic street of synth.py and, when present, the Task A fixtures.

    .venv/bin/python -m pytest pipeline/semantics/tests/test_vehicles.py -q
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipeline.semantics import vehicles  # noqa: E402
from pipeline.semantics.tests import synth  # noqa: E402

CAMS = ("front", "left_repeater", "right_repeater", "back")
FIXTURES = Path(os.environ.get("DASHSPLAT_FIXTURES", Path(__file__).resolve().parents[3] / "work-fixtures"))


def synth_truth():
    t = np.arange(0, 14.01, 0.05)
    (x0, x1), (y0, y1), _ = synth.PARKED
    return [dict(id="parked", size=[4.5, 1.8, 1.5], parked=True,
                 track=dict(t=[0, 14], x=[(x0 + x1) / 2] * 2, y=[(y0 + y1) / 2] * 2, yaw=[0, 0])),
            dict(id="moving", size=[4.5, 1.8, 1.5],
                 track=dict(t=t.tolist(), x=(10 + synth.MOVING_LEN / 2 + 12 * t).tolist(), y=[-3.6] * len(t),
                            yaw=[0] * len(t)))]


@pytest.fixture(scope="module")
def street(tmp_path_factory):
    root = tmp_path_factory.mktemp("vstreet")
    synth.make_scene(root, cams=CAMS, seconds=14, moving=True, depth_noise=0.01, label_noise=0.01)
    (root / "truth.json").write_text(json.dumps(dict(objects=synth_truth())))
    scene = root / "scene"
    # the street's depth has 1 % noise (the default 8 % is for monocular depth on real footage)
    doc = vehicles.main(["--root", str(root), "--scene", str(scene), "--truth", str(root / "truth.json"),
                         "--depth-sigma", "0.02"])
    return root, scene, doc


def test_synth_tracks(street):
    _, _, doc = street
    s = {r["truth"]: r for r in doc["scores"]["per_truth"]}
    assert doc["scores"]["false_tracks"] == 0
    for k in ("parked", "moving"):
        assert s[k]["found"] and s[k]["id_switches"] == 0
        assert s[k]["pos_err_median"] < 0.4
        assert s[k]["yaw_err_median_deg"] < 5
        assert max(abs(v) for v in s[k]["size_err"]) < 0.4
    objs = {o["parked"]: o for o in doc["objects"]}
    assert objs[True]["track"]["speed"][0] == 0
    assert abs(np.median(objs[False]["track"]["speed"]) - 12) < 1.0


def test_viewer_format(street):
    _, scene, doc = street
    j = json.loads((scene / "objects.json").read_text())
    assert len(j["objects"]) == len(doc["objects"])
    for o in j["objects"]:
        tr = o["track"]
        n = len(tr["t"])
        assert set(tr) == {"t", "x", "y", "z", "yaw", "state"}
        assert all(len(tr[k]) == n for k in tr) and n >= 2
        assert np.all(np.diff(tr["t"]) > 0)
        assert o["t_first"] == tr["t"][0] and o["t_last"] == tr["t"][-1]
        assert set(tr["state"]) <= {0, 1}
        assert len(o["size"]) == 3 and o["class"] in ("car", "truck", "bus")
        # the viewer only fetches a splat `file` when the name carries no colour (render/vehicles.ts namedPaint)
        assert "file" not in o and o["name"].split()[0] in ("white", "silver", "grey", "black", "red", "orange",
                                                            "yellow", "green", "blue", "burgundy")


def test_fit_box_l_shape():
    """An L of points (rear + right side of a car at 30 degrees) gives the box, its yaw and size."""
    rng = np.random.default_rng(1)
    yaw, L, W = np.deg2rad(30), 4.6, 1.85
    c, s = np.cos(yaw), np.sin(yaw)
    Rm = np.array([[c, -s], [s, c]])
    side = np.stack((np.linspace(-L / 2, L / 2, 80), np.full(80, -W / 2)), 1)
    rear = np.stack((np.full(40, -L / 2), np.linspace(-W / 2, W / 2, 40)), 1)
    centre = np.array([20.0, 5.0])
    p = (np.vstack((side, rear)) @ Rm.T) + centre + rng.normal(0, 0.03, (120, 2))
    cam = centre + Rm @ np.array([-12.0, -8.0])
    ctr, yw, Lf, Wf, faces, obs = vehicles.fit_box(p, cam, "car", 0.05, ego_yaw=0.0)
    assert faces == 2 and obs == (True, True)
    assert np.linalg.norm(ctr - centre) < 0.25
    assert abs(vehicles.wrap(2 * (yw - yaw))) / 2 < np.deg2rad(3)
    assert abs(Lf - L) < 0.3 and abs(Wf - W) < 0.2


def test_fit_box_rear_only():
    """Only the rear face visible: length runs along the line of sight, the box extends away from the camera."""
    p = np.stack((np.full(50, 30.0), np.linspace(-0.9, 0.9, 50)), 1)
    ctr, yw, Lf, Wf, faces, _ = vehicles.fit_box(p, np.array([0.0, 0.0]), "car", 0.05, ego_yaw=0.0)
    assert faces == 1 and abs(yw) < 0.05
    assert abs(ctr[0] - (30 + Lf / 2)) < 0.1 and abs(ctr[1]) < 0.1


def test_merge_and_stitch():
    """Two views of one car at one time merge; a track that drops out for 1 s and comes back is one track."""
    a = vehicles.parser().parse_args(["--root", "."])
    def mk(t, x, cam=(0.0, 0.0)):
        return dict(t=t, cam="front", cls="car", group="vehicle", xy=np.array([x, 4.0]), yaw=0.0, L=4.7, W=1.9,
                    H=1.5, faces=2, obs=(True, True), npts=100, range=float(np.hypot(x, 4)), sigma=0.3,
                    cam_xy=np.array(cam))
    m = vehicles.merge_batch([mk(0, 20.0), mk(0, 20.6, (1.0, 0.0))])
    assert len(m) == 1
    batches = []
    for k in range(40):
        t = k * 0.1
        if 1.0 <= t < 2.0:
            batches.append((t, []))
            continue
        batches.append((t, vehicles.merge_batch([mk(t, 20.0 + 10 * t + 0.1 * np.sin(k))])))
    tracks = vehicles.stitch(vehicles.track(batches, a), a)
    assert len(tracks) == 1


@pytest.mark.parametrize("profile", ["hw3", "hw4"])
def test_fixture(profile, tmp_path):
    root = FIXTURES / profile
    if not (root / "masks/semantic").is_dir():
        pytest.skip("fixture not generated")
    from pipeline.semantics.fixtures import world
    truth = []
    for k, s in enumerate((48, 85, 124)):
        x, y, psi = world.at(s, -5.25)
        truth.append(dict(id=k, size=[4.5, 1.9, 1.75], parked=True,
                          track=dict(t=[0, 20], x=[float(x)] * 2, y=[float(y)] * 2, yaw=[float(psi)] * 2)))
    a = vehicles.parser().parse_args(["--root", str(root), "--out", str(tmp_path / "vehicles.json")])
    doc, _ = vehicles.run(a)
    sc = vehicles.evaluate(doc["objects"], truth)
    assert sc["false_tracks"] == 0
    for r in sc["per_truth"]:
        assert r["found"] and r["id_switches"] == 0
        assert r["pos_err_median"] < 0.3 and r["yaw_err_median_deg"] < 3
    assert all(o["parked"] for o in doc["objects"])


def test_far_prior_boxes_keep_road_heading():
    """Boxes without visible faces (the prior along the ego heading) must not turn a standing track to yaw 0."""
    import argparse
    a = argparse.Namespace(yaw_speed=2.0)
    yaw = np.radians(76)
    mem = [dict(yaw=yaw, npts=30, faces=0) for _ in range(5)]
    X = np.zeros((4, 4))

    class Traj:
        def T_world_ego(self, t):
            T = np.tile(np.eye(4), (len(t), 1, 1))
            T[:, 0, 0] = T[:, 1, 1] = np.cos(yaw)
            T[:, 1, 0], T[:, 0, 1] = np.sin(yaw), -np.sin(yaw)
            return T
    out = vehicles._yaw_legacy(X, np.zeros(4), mem, np.arange(4.0), Traj(), a)
    assert np.allclose(out, yaw, atol=1e-6)


def test_range_continuity():
    assert vehicles.range_continuous(20, 22, 0.1)
    assert not vehicles.range_continuous(56, 16, 1.5)      # a far car, then the lorry on the same bearing
