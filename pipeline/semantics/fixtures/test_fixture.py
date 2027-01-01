"""Fixture self-checks: the generated tree loads through pipeline/common/rig.py unchanged, a known world point
projects to the pixel where depth and labels say it is, and the on-disk files have the documented schemas.

Generates a small fixture (key spacing 20 m) into a tmp dir for each profile.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pipeline.common import rig as rigmod
from pipeline.semantics.fixtures import generate as gen
from pipeline.semantics.fixtures import world as W

GRID = gen.GRID


@pytest.fixture(scope="module", params=["hw3", "hw4"])
def fx(request, tmp_path_factory):
    out = tmp_path_factory.mktemp(request.param)
    gen.generate(request.param, out, seconds=20.0, key_spacing=20.0, workers=1, log=lambda *_: None)
    return request.param, out


def test_rig_and_trajectory_load(fx):
    profile, out = fx
    cams = rigmod.load_rig(out / "calib/rig.json")
    assert list(cams) == gen.PROFILES[profile]["cams"]
    traj = rigmod.Trajectory(out / "poses/ego.npz")
    assert traj.t[0] == 0 and traj.t[-1] == pytest.approx(20.0)
    assert (np.diff(traj.t) > 0).all()


def test_known_world_point_projects_into_every_camera(fx):
    """A pole base / crown point placed in front of each camera lands on the pixel whose depth and label say so."""
    profile, out = fx
    cams = rigmod.load_rig(out / "calib/rig.json")
    traj = rigmod.Trajectory(out / "poses/ego.npz")
    kf = json.loads((out / "depth/keyframes.json").read_text())["frames"]
    n = kf["front"][2]["n"]  # keyframe at ~40 m of odometry
    t = n / gen.FPS
    for name, cam in cams.items():
        T = rigmod.T_world_cam(cam, t, trajectory=traj)
        # a ground point 6 m away along the optical axis (projected on the road plane): pick a world point on z=0
        ax = T[:3, 2].copy()
        ax[2] = 0
        ax /= np.linalg.norm(ax)
        X = T[:3, 3] + 8.0 * ax
        X[2] = 0.0
        Xc = np.linalg.inv(T) @ np.append(X, 1)
        uv, ok = cam.project(Xc[:3])
        assert ok, name
        # pixel on the 724x469 grid
        j = int(uv[0] * GRID[0] / cam.width)
        i = int(uv[1] * GRID[1] / cam.height)
        d = np.load(out / f"depth/{name}/{n:06d}.npy").astype(np.float32)
        # depth is noisy (1 %) and the neighbouring pixel may straddle a cell; take the median of a 3x3 patch
        patch = d[i - 1:i + 2, j - 1:j + 2]
        assert abs(np.median(patch) - Xc[2]) < 0.05 * Xc[2] + 0.1, (name, np.median(patch), Xc[2])
        sem = np.array(Image.open(out / f"masks/semantic/{name}/{n:06d}.png"))
        s, dd = W.sd(*X[:2])
        want = W.ground_label(np.array([X[0]]), np.array([X[1]]))[0]
        votes = sem[i - 1:i + 2, j - 1:j + 2].ravel()
        assert (votes == want).sum() >= 6, (name, votes, want)


def test_unproject_depth_reconstructs_world_points(fx):
    """Back-projecting depth with the z-depth formula lands on ground z ~ 0 for road-labelled pixels."""
    profile, out = fx
    cams = rigmod.load_rig(out / "calib/rig.json")
    traj = rigmod.Trajectory(out / "poses/ego.npz")
    n = json.loads((out / "depth/keyframes.json").read_text())["frames"]["front"][3]["n"]
    for name, cam in cams.items():
        d = np.load(out / f"depth/{name}/{n:06d}.npy").astype(np.float32)
        sem = np.array(Image.open(out / f"masks/semantic/{name}/{n:06d}.png"))
        ii, jj = np.nonzero((sem == W.ROAD) & (d > 0) & (d < 40))
        sel = np.arange(0, len(ii), max(1, len(ii) // 400))
        ii, jj = ii[sel], jj[sel]
        uv = np.stack([(jj + 0.5) * cam.width / GRID[0], (ii + 0.5) * cam.height / GRID[1]], -1)
        r = cam.unproject(uv)
        Xc = r * (d[ii, jj] / r[:, 2])[:, None]
        T = rigmod.T_world_cam(cam, n / gen.FPS, trajectory=traj)
        Xw = Xc @ T[:3, :3].T + T[:3, 3]
        assert np.median(np.abs(Xw[:, 2])) < 0.15, (name, np.median(np.abs(Xw[:, 2])))


def test_files_and_schemas(fx):
    profile, out = fx
    n = json.loads((out / "depth/keyframes.json").read_text())["frames"]["front"][1]["n"]
    for c in gen.PROFILES[profile]["cams"]:
        assert np.load(out / f"depth/{c}/{n:06d}.npy").shape == (GRID[1], GRID[0])
        for k in ("sky", "road", "semantic"):
            assert np.array(Image.open(out / f"masks/{k}/{c}/{n:06d}.png")).shape == (GRID[1], GRID[0])
        assert (out / f"data/drive/frames/{c}/{n:06d}.jpg").exists()
        assert (out / f"masks/dyn/{c}/{n:06d}.json").exists()
        rows = json.loads((out / f"data/drive/cams/{c}.json").read_text())
        assert {"n", "clip", "idx", "pts", "seq", "t"} <= set(rows[0])
    v = np.load(out / "truth/voxels_truth.npz")
    assert v["ijk"].shape[1] == 3 and v["label"].dtype == np.uint8 and v["conf"].dtype == np.float16
    assert v["n_obs"].dtype == np.uint16 and v["origin"].dtype == np.float32
    assert len(json.loads(str(v["classes"]))) == 19
    assert not np.isin(v["label"], [10, 11, 12, 13, 14, 15, 16, 17, 18]).any()
    objs = json.loads((out / "truth/static_truth.json").read_text())["objects"]
    assert {o["kind"] for o in objs} == {"pole", "traffic_light", "sign", "street_light"}
    man = json.loads((out / "scene/ground/ground.json").read_text())
    assert man["format"] == "reality-ground" and man["tiles"]
    prov = np.concatenate([np.array(Image.open(out / "scene/ground" / t["provenance"])).ravel() for t in man["tiles"]])
    frac_pred = (prov == 127).sum() / (prov > 0).sum()
    assert 0.3 < frac_pred < 0.55, frac_pred
    lanes = json.loads((out / "truth/lanes_truth.json").read_text())["lines"]
    assert {"lane_solid", "lane_dashed", "stop_line", "crosswalk", "road_edge"} <= {l["kind"] for l in lanes}
