"""Calibration library: merge maths, outlier rejection, rig round trip, builder flag wiring (dry run).

    .venv/bin/python -m pytest pipeline/common/tests/test_caliblib.py -q
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from pipeline.common import caliblib as L  # noqa: E402

DEG = np.pi / 180


def rig(dx=0.0, dyaw=0.0, do=0.0):
    R = L.rot_from_vec([0.3, -1.1, 0.7])
    R = L.rot_from_vec([0, 0, dyaw * DEG]) @ R
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, [1.75 + dx, 0.04, 1.45]
    cam = dict(model="OPENCV_FISHEYE", width=1448, height=938, params=[1040.0, 1040.0, 724.0, 469.0, -0.08, 0, 0, 0],
               T_ego_cam=T.tolist(), time_offset_s=0.005 + do, rs_readout_s=0.02, mask="mask_front.png")
    return dict(format="dashsplat-rig", cameras={"front": cam})


@pytest.fixture
def entry(monkeypatch, tmp_path):
    monkeypatch.setenv("DASHSPLAT_CALIB_LIB", str(tmp_path / "lib"))
    return L.rig_to_entry(rig(), "test-key", profile="hw4-modely")


def test_round_trip_rig(entry):
    back = L.entry_to_rig(entry)["cameras"]["front"]
    src = rig()["cameras"]["front"]
    assert np.allclose(back["T_ego_cam"], src["T_ego_cam"], atol=1e-9)
    assert back["params"] == src["params"] and back["time_offset_s"] == src["time_offset_s"]
    assert back["rs_readout_s"] == src["rs_readout_s"] and back["mask"] == "mask_front.png"
    L.save(entry)
    assert L.load("test-key") == entry and L.keys() == ["test-key"]


def test_merge_moves_mean_and_shrinks_sigma(entry):
    s0 = entry["cameras"]["front"]["t_ego_cam"]["translation"][0]["sigma"]
    for i in range(6):
        L.merge(entry, rig(dx=0.004 * (i % 2 * 2 - 1)), drive_id=f"d{i}")
    t = entry["cameras"]["front"]["t_ego_cam"]["translation"][0]
    assert abs(t["mean"] - 1.75) < 0.004 and t["n"] == 7 and entry["n_drives"] == 7
    assert FLOOR_OK(t["sigma"]) and t["sigma"] <= s0
    assert len(entry["provenance"]) == 6 and all(p["accepted"] for p in entry["provenance"])


def FLOOR_OK(sig):
    return sig >= L.FLOOR["pos"] - 1e-12


def test_sigma_floors_never_broken(entry):
    for i in range(200):
        L.merge(entry, rig(), drive_id=f"d{i}")
    c = entry["cameras"]["front"]
    assert min(s["sigma"] for s in c["t_ego_cam"]["translation"]) >= L.FLOOR["pos"] - 1e-12
    assert min(s["sigma"] for s in c["t_ego_cam"]["rotvec"]) >= L.FLOOR["rot"] - 1e-12
    assert c["time_offset_s"]["sigma"] >= L.FLOOR["time_offset_s"] - 1e-12
    assert c["rs_readout_s"]["sigma"] >= L.FLOOR["rs_readout_s"] - 1e-12


def test_outlier_rejection_over_3_sigma(entry):
    before = copy.deepcopy(entry["cameras"])
    rep = L.merge(entry, rig(dx=0.5), drive_id="bad")           # 50 cm: far beyond 3 sigma
    assert "flagged" in rep["front"] and "t_x" in rep["front"]["flagged"]
    assert entry["cameras"] == before                            # nothing of that camera merged
    assert entry["n_drives"] == 1
    assert entry["provenance"][-1]["accepted"] is False and entry["provenance"][-1]["flagged"]
    rep = L.merge(entry, rig(dyaw=5.0), drive_id="bad2")        # 5 degrees
    assert "flagged" in rep["front"]


def test_outlier_does_not_move_robust_mean(entry):
    for i in range(5):
        L.merge(entry, rig(do=0.0005 * (i - 2)), drive_id=f"g{i}")
    m = entry["cameras"]["front"]["time_offset_s"]["mean"]
    L.merge(entry, rig(do=0.4), drive_id="x")
    assert entry["cameras"]["front"]["time_offset_s"]["mean"] == m


def test_huber_downweights_moderate_innovation():
    st = L._stat(0.0, 0.01, 0.001, 0.01)
    plain = L.merge_scalar(st, 0.02, 0.01, 0.001)[0]["mean"]     # z ~ 1.4 -> weight just below 1
    far = L.merge_scalar(st, 0.04, 0.01, 0.001)[0]["mean"]       # z ~ 2.8, Huber weight 0.48
    assert 0 < plain < 0.02 and far < 0.04 * 0.5


def test_same_drive_merged_once(entry):
    L.merge(entry, rig(dx=0.003), drive_id="same")
    n = entry["n_drives"]
    assert "_skipped" in L.merge(entry, rig(dx=0.003), drive_id="same") and entry["n_drives"] == n


def test_rotation_merge_is_in_tangent_space(entry):
    for i in range(4):
        L.merge(entry, rig(dyaw=0.05), drive_id=f"r{i}")
    R = L.rot_from_vec([s["mean"] for s in entry["cameras"]["front"]["t_ego_cam"]["rotvec"]])
    R0 = np.array(rig()["cameras"]["front"]["T_ego_cam"])[:3, :3]
    ang = np.degrees(np.linalg.norm(L.rotvec(R @ R0.T)))
    assert 0.01 < ang < 0.06


def test_prior_sigma_tightens_only(entry, tmp_path):
    ps = L.prior_sigma(entry)["cameras"]["front"]
    assert 0 < ps["rot"] < 0.1 and 0 < ps["pos"] < 0.5
    # refine.py clips with min(): a library sigma wider than the default does not loosen it
    from pipeline.lite.refine import apply_prior_sigma
    arr = np.full((1, 13), 0.01)
    f = tmp_path / "ps.json"
    f.write_text(json.dumps(dict(cameras=dict(front=dict(pos=5.0, rot=0.001)))))
    apply_prior_sigma(arr, ["front"], f)
    assert arr[0, 5] == 0.01 and arr[0, 2] == 0.001


def test_gate(tmp_path):
    (tmp_path / "calib").mkdir()
    rj = rig()
    rj["cameras"]["front"]["refine_q"] = {}
    (tmp_path / "calib/rig.json").write_text(json.dumps(rj))
    good = dict(offsets_ms={"front": [0, 0.5]}, before={"front": dict(rms_px=3.0)},
                rounds=[dict(reprojection={"front": dict(rms_px=1.5, median_px=1.0, inlier_pct=95)})])
    (tmp_path / "calib/sync.json").write_text(json.dumps(good))
    assert L.gate(tmp_path)[0]
    bad = dict(good, status="NOT ADOPTED: ...")
    (tmp_path / "calib/sync.json").write_text(json.dumps(bad))
    assert not L.gate(tmp_path)[0]
    worse = copy.deepcopy(good)
    worse["rounds"][0]["reprojection"]["front"]["median_px"] = 4.0
    (tmp_path / "calib/sync.json").write_text(json.dumps(worse))
    assert not L.gate(tmp_path)[0]


def test_learn_merges_only_when_gate_passes(entry, tmp_path):
    L.save(entry)
    root = tmp_path / "b"
    (root / "calib").mkdir(parents=True)
    rj = rig(dx=0.003)
    rj["cameras"]["front"]["refine_q"] = {}
    (root / "calib/rig.json").write_text(json.dumps(rj))
    sync = dict(offsets_ms={"front": [0, 0.5]}, before={"front": dict(rms_px=3.0)},
                rounds=[dict(reprojection={"front": dict(rms_px=1.5, median_px=1.0, inlier_pct=95)})],
                status="NOT ADOPTED")
    (root / "calib/sync.json").write_text(json.dumps(sync))
    msgs = []
    assert not L.learn(root, "test-key", log=msgs.append)["merged"]
    assert L.load("test-key")["n_drives"] == 1 and len(L.load("test-key")["provenance"]) == 0
    del sync["status"]
    (root / "calib/sync.json").write_text(json.dumps(sync))
    assert L.learn(root, "test-key", log=msgs.append)["merged"]
    e = L.load("test-key")
    assert e["n_drives"] == 2 and e["provenance"][0]["accepted"] and e["provenance"][0]["residual_px"] == 1.0


def test_shipped_entries_load():
    for k in ("modely-hw4-hfexport", "model3-hw3-app"):
        e = json.loads((ROOT / "calib/library" / f"{k}.json").read_text())
        assert e["format"] == L.FORMAT and e["cameras"] and e["provenance"]
        s = json.dumps(e)
        assert "/Users" not in s and "lat" not in e and "gps" not in s.lower()
        assert all(len(p["drive_id"]) == 12 for p in e["provenance"])


def test_builder_flag_wiring_dry_run(tmp_path, monkeypatch):
    from pipeline.build import __main__ as B
    from pipeline.build import sources, stages
    lib = tmp_path / "lib"
    monkeypatch.setenv("DASHSPLAT_CALIB_LIB", str(lib))
    L.save(L.rig_to_entry(rig(), "test-key", profile="hw4-modely"))
    ns = B.parse(["x", "--name", "n", "--vehicle", "test-key"])
    assert ns.vehicle == "test-key" and ns.calib_learn is True
    assert B.parse(["x", "--name", "n", "--vehicle", "k", "--no-calib-learn"]).calib_learn is False
    assert "--vehicle" in B._extra(ns)
    d = tmp_path / "hf"
    (d / "videos").mkdir(parents=True)
    (d / "data").mkdir()
    (d / "videos/metadata.jsonl").write_text(json.dumps(dict(camera="front", start_s=0.0, num_frames=360, fps=36)) + "\n")
    (d / "data/telemetry.parquet").write_bytes(b"x")
    s = sources.detect([d])
    ctx = stages.Ctx(s, "n", "lite", tmp_path / "rs", tmp_path / "sc", vehicle="test-key")
    rp = stages.plan_rig(ctx)
    assert [st.fn is not None for st in rp.steps] == [False, True] and "--no-refine" in rp.steps[0].argv
    assert rp.key["vehicle"] == "test-key"
    pp = stages.plan_pose_refine(ctx)
    labels = [st.label for st in pp.steps]
    assert any("library priors" in x for x in labels) and any("merge the refined rig" in x for x in labels)
    refine = next(st for st in pp.steps if st.argv)
    assert "--prior-sigma" in refine.argv
    ctx2 = stages.Ctx(s, "n", "lite", tmp_path / "rs", tmp_path / "sc", vehicle="test-key", calib_learn=False)
    assert not any("merge the refined rig" in st.label for st in stages.plan_pose_refine(ctx2).steps)
    ctx3 = stages.Ctx(s, "n", "lite", tmp_path / "rs", tmp_path / "sc")          # no --vehicle: unchanged
    assert not any("library" in st.label for st in stages.plan_pose_refine(ctx3).steps)
    assert len(stages.plan_rig(ctx3).steps) == 1
    # dry run writes nothing
    assert not (tmp_path / "rs").exists()


def test_gate_compares_medians_not_inlier_rms(tmp_path):
    """demo-hf60 back camera: inlier RMS 2.74 -> 6.72 px (the inlier cut widened with the fit) while the median fell
    9.2 -> 1.9 px and the inliers rose 37 -> 96 %: that is an improvement, not a rejection."""
    (tmp_path / "calib").mkdir()
    rj = rig()
    rj["cameras"]["front"]["refine_q"] = {}
    (tmp_path / "calib/rig.json").write_text(json.dumps(rj))
    sync = dict(offsets_ms={"front": [0, 0.5]}, before={"front": dict(rms_px=2.74, median_px=9.2)},
                rounds=[dict(reprojection={"front": dict(rms_px=6.72, median_px=1.9, inlier_pct=96)})])
    (tmp_path / "calib/sync.json").write_text(json.dumps(sync))
    assert L.gate(tmp_path)[0], L.gate(tmp_path)[1]
    sync["rounds"][0]["reprojection"]["front"]["median_px"] = 9.5
    (tmp_path / "calib/sync.json").write_text(json.dumps(sync))
    assert not L.gate(tmp_path)[0]
