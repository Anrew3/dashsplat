"""HW3 safe layer: HW4 lists/order/constants must stay exactly what the stages had before, HW3 selects a subset."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from pipeline.common import cameras as C  # noqa: E402
from pipeline.ingest import ingest as ING  # noqa: E402
from pipeline.run import raw as RAW  # noqa: E402

# literal copies of the lists as they were before this change
OLD_INGEST = ['front', 'back', 'left_repeater', 'right_repeater', 'left_pillar', 'right_pillar']
OLD_DEPTH = ["front", "back", "left_pillar", "right_pillar", "left_repeater", "right_repeater"]
OLD_ATLAS = ["front", "left_pillar", "right_pillar", "back", "left_repeater", "right_repeater"]
OLD_PRODUCE = ("front,left_pillar,right_pillar", "left_repeater,right_repeater,back",
               "front,left_pillar,right_pillar,left_repeater,right_repeater,back")
HW3_FIXTURE = (Path.home() / "orca/dashsplat/work-fixtures/hw3/calib/rig.json")


def rig_of(names):
    return {"cameras": {c: {"width": 1, "height": 1} for c in names}}


def test_hw4_constants_unchanged():
    assert C.HW4_CAMS == OLD_INGEST and ING.CAMS == OLD_INGEST
    assert C.HW4_ORDER_DEPTH == OLD_DEPTH
    assert C.HW4_ORDER_ATLAS == OLD_ATLAS
    assert C.HW3_CAMS == ["front", "back", "left_repeater", "right_repeater"]


def test_profiles_and_orderings():
    assert C.profile_of(OLD_DEPTH) == "hw4" and C.profile_of(C.HW3_CAMS) == "hw3"
    assert C.profile_of(OLD_DEPTH[:5]) is None
    assert C.cams_from_rig(rig_of(OLD_DEPTH)) == OLD_INGEST
    assert C.cams_from_rig(rig_of(OLD_DEPTH), C.HW4_ORDER_DEPTH) == OLD_DEPTH
    assert C.cams_from_rig(rig_of(OLD_DEPTH), C.HW4_ORDER_ATLAS) == OLD_ATLAS
    assert C.cams_from_rig(rig_of(C.HW3_CAMS), C.HW4_ORDER_ATLAS) == ["front", "back", "left_repeater", "right_repeater"]
    with pytest.raises(ValueError):
        C.cams_from_rig(rig_of(["front", "back"]))


def test_active_cams_only_changes_for_hw3(tmp_path):
    assert C.active_cams(OLD_DEPTH) == OLD_DEPTH
    assert C.active_cams(OLD_DEPTH, tmp_path / "missing.json") == OLD_DEPTH
    p = tmp_path / "rig.json"
    p.write_text(json.dumps(rig_of(OLD_DEPTH)))
    assert C.active_cams(OLD_DEPTH, p) == OLD_DEPTH
    p.write_text(json.dumps(rig_of(["front", "back"])))
    assert C.active_cams(OLD_DEPTH, p) == OLD_DEPTH  # unknown set: HW4 behaviour, not a silent subset
    p.write_text(json.dumps(rig_of(C.HW3_CAMS)))
    assert C.active_cams(OLD_DEPTH, p) == ["front", "back", "left_repeater", "right_repeater"]


def _clips(root, names):
    d = root / "clips" / "c1"
    d.mkdir(parents=True)
    for n in names:
        (d / f"c1-{n}.mp4").write_bytes(b"")
    return ["c1"]


def test_discover_cams_hw4_six_files_keep_order(tmp_path):
    clips = _clips(tmp_path, reversed(OLD_INGEST))
    assert ING.discover_cams(str(tmp_path), clips) == OLD_INGEST


def test_discover_cams_hw3_and_errors(tmp_path):
    clips = _clips(tmp_path / "a", C.HW3_CAMS)
    assert ING.discover_cams(str(tmp_path / "a"), clips) == C.HW3_CAMS
    clips = _clips(tmp_path / "b", OLD_INGEST[:-1])  # missing pillar: clear message, not an av.open crash
    with pytest.raises(SystemExit, match="HW4 set"):
        ING.discover_cams(str(tmp_path / "b"), clips)


def test_check_sei(capsys):
    row = lambda v: {"seq": 1, "lat": 0.0, "ver": v}
    raw = {c: [row(1)] for c in C.HW3_CAMS}
    assert ING.check_sei(raw, C.HW3_CAMS) == {1: 4}
    assert "WARNING" not in capsys.readouterr().out
    raw["back"] = [row(9)]
    ING.check_sei(raw, C.HW3_CAMS)
    assert "unknown SEI version" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="telemetry"):
        ING.check_sei({c: [{"n": 0}] for c in C.HW3_CAMS}, C.HW3_CAMS)


def test_raw_gate_follows_rig(tmp_path):
    def run(rig_names, files):
        d = tmp_path / str(len(list(tmp_path.iterdir())))
        d.mkdir()
        for n in files:
            (d / f"2020-01-01_00-00-00-{n}.mp4").write_bytes(b"")
        rp = d / "rig.json"
        rp.write_text(json.dumps(rig_of(rig_names)))
        return RAW.inventory(d, None, rp)

    with pytest.raises(ValueError, match="six-camera rig: .* missing"):
        run(OLD_INGEST, OLD_INGEST[:-1])
    with pytest.raises(ValueError, match="four-camera rig: .* missing"):
        run(C.HW3_CAMS, C.HW3_CAMS[:-1])
    with pytest.raises(ValueError, match="unsupported camera set"):
        run(["front"], ["front"])


def _py(code, rs):
    env = dict(os.environ, RS=str(rs))
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=ROOT).stdout.strip()


def test_depth_stage_lists(tmp_path):
    code = ("import sys; sys.path.insert(0,'pipeline/depth'); import rscommon, produce, json; "
            "print(json.dumps([rscommon.CAMS, produce.FRONT_SIDES, produce.REAR, produce.ALL]))")
    assert json.loads(_py(code, tmp_path)) == [OLD_DEPTH, *OLD_PRODUCE]  # no rig at all: HW4
    (tmp_path / "calib").mkdir()
    (tmp_path / "calib" / "rig.json").write_text(json.dumps(rig_of(OLD_DEPTH)))
    assert json.loads(_py(code, tmp_path)) == [OLD_DEPTH, *OLD_PRODUCE]
    (tmp_path / "calib" / "rig.json").write_text(json.dumps(rig_of(C.HW3_CAMS)))
    got = json.loads(_py(code, tmp_path))
    assert got == [["front", "back", "left_repeater", "right_repeater"], "front",
                   "left_repeater,right_repeater,back", "front,left_repeater,right_repeater,back"]


@pytest.mark.skipif(not HW3_FIXTURE.exists(), reason="no hw3 fixture")
def test_hw3_fixture_rig():
    assert C.cams_from_rig(HW3_FIXTURE) == C.HW3_CAMS
