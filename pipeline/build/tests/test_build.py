"""pipeline.build: source detection, camera assignment, receipts / resume, plans. Fast (synthetic inputs only).

    .venv/bin/python -m pytest pipeline/build/tests -q
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipeline.build import __main__ as B  # noqa: E402
from pipeline.build import camid, sources, stages  # noqa: E402
from pipeline.build.tests.teslacam_fixture import write as teslacam  # noqa: E402


@pytest.fixture(scope="module")
def tc(tmp_path_factory):
    return teslacam(tmp_path_factory.mktemp("tc") / "TeslaCam", "hw4", seconds=1.0)


def test_detect_teslacam_sei(tc):
    s = sources.detect([tc])
    assert s.kind == "teslacam" and s.gps and s.profile() == "hw4" and len(s.files) == 1
    assert set(next(iter(s.files.values()))) == set(s.cams)


def test_detect_hf_layout(tmp_path):
    (tmp_path / "videos").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "videos/metadata.jsonl").write_text(json.dumps(dict(
        camera="front", start_s=0.0, num_frames=360, fps=36)) + "\n")
    (tmp_path / "data/telemetry.parquet").write_bytes(b"x")
    s = sources.detect([tmp_path])
    assert s.kind == "hf" and not s.gps
    ctx = stages.Ctx(s, "x", "lite", tmp_path / "rs", tmp_path / "scenes")
    assert ctx.span() == (0.0, 10.0)


def test_detect_app_with_override(tmp_path):
    for n in ("a.MP4", "b.MP4", "c.MP4", "d.MP4"):
        (tmp_path / n).write_bytes(b"")
    s = sources.detect([tmp_path], "front=a.MP4,back=b.MP4,left_repeater=c.MP4,right_repeater=d.MP4")
    assert s.kind == "app" and s.files["back"].name == "b.MP4" and s.cams == ["front", "back", "left_repeater",
                                                                               "right_repeater"]
    with pytest.raises(SystemExit):
        sources.detect([tmp_path], "front=a.MP4,back=b.MP4")


def test_camid_assignment_from_cues():
    C = [dict(body_left=0.0, body_right=0.0, body_bottom=0.0, flow_radial=-0.6),   # back
         dict(body_left=0.2, body_right=0.0, body_bottom=0.0, flow_radial=-0.4),   # left repeater
         dict(body_left=0.01, body_right=0.01, body_bottom=0.85, flow_radial=0.9),  # front
         dict(body_left=0.0, body_right=0.12, body_bottom=0.1, flow_radial=-0.3)]  # right repeater
    perm, margin = camid.assign(C, camid.HW3_APP)
    assert [camid.HW3_APP[p] for p in perm] == ["back", "left_repeater", "front", "right_repeater"]
    assert margin > 0.3


def test_splat_windows():
    assert stages.splat_windows(20, 30) == [(20, 30)]
    w = stages.splat_windows(0, 45)
    assert len(w) == 5 and w[0][0] == 0 and w[-1][1] == 45 and all(a < b for a, b in w)


def test_splat_cull_own_rule():
    """V13: a gaussian belongs to the window the car passes it in; the span's outer ends keep everything"""
    from pipeline.lite.splat_cull import own_rule
    import numpy as np
    t = np.array([-5.0, 9.0, 10.5, 15.0, 19.9, 20.2, 31.0])
    assert own_rule(t, 10, 20, (0, 60), 0.0).tolist() == [True, True, False, False, False, True, True]
    assert own_rule(t, 10, 20, (0, 60), 0.5).tolist() == [True, True, False, False, False, False, True]
    assert own_rule(t, 0, 10, (0, 60), 0.0).tolist() == [False, False, True, True, True, True, True]
    assert not own_rule(t, 0, 60, (0, 60), 0.0).any()
    gap = np.array([3.0, 0.2, 0, 0, 0, 2.0, 0.4])  # the window's own path within 0.5 m: kept (car standing still)
    assert own_rule(t, 10, 20, (0, 60), 0.0, gap).tolist() == [True, False, False, False, False, True, False]


def test_dry_run_and_resume(tc, tmp_path, capsys):
    work = tmp_path / "work"
    assert B.main([str(tc), "--name", "t", "--work", str(work), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "pipeline.ingest.ingest" in out and not (work / "t").exists()
    assert B.main([str(tc), "--name", "t", "--work", str(work), "--stages", "ingest"]) == 0
    r1 = json.loads((work / "t/build/receipts/ingest.json").read_text())
    assert r1["status"] == "done" and (work / "t/poses/ego.npz").is_file()
    assert B.main([str(tc), "--name", "t", "--work", str(work), "--stages", "ingest", "--resume"]) == 0
    assert "[ingest] cached" in (work / "t/build/build.log").read_text()
    # a different window changes the keyframe step's inputs -> ingest runs again
    assert B.main([str(tc), "--name", "t", "--work", str(work), "--stages", "ingest", "--resume",
                   "--window", "0", "0.5"]) == 0
    r2 = json.loads((work / "t/build/receipts/ingest.json").read_text())
    assert r2["inputs_hash"] != r1["inputs_hash"]


def test_full_tier_dry_run_prints_pod_command(tc, tmp_path, capsys):
    assert B.main([str(tc), "--name", "t", "--work", str(tmp_path), "--tier", "full", "--dry-run"]) == 0
    out = capsys.readouterr().out
    if not B.have_cuda():
        assert "RS_PROFILE=build" in out and "did NOT start" in out and "--device cuda" in out


def test_merge_maps(tmp_path):
    for k in range(2):
        d = tmp_path / "splat" / f"w{k:02d}"
        d.mkdir(parents=True)
        (d / "map.json").write_text(json.dumps(dict(t_end=10.0 * (k + 1), tiles=[dict(id="g_0_1",
                                                                                        file="tiles/g_0_1.ply")])))

    class R:
        def say(self, m):
            pass
    stages.merge_maps(tmp_path, 2, R())
    m = json.loads((tmp_path / "map.json").read_text())
    assert [t["id"] for t in m["tiles"]] == ["w00_g_0_1", "w01_g_0_1"] and m["t_end"] == 20.0
    assert m["tiles"][1]["file"] == "splat/w01/tiles/g_0_1.ply"


def test_demo_stages_ground3d_backdrop(tc, tmp_path, capsys):
    """--demo: heightfield -> ground3d (V6 deband + V9 selection) -> texmesh is a real builder stage, and so is the
    V8 backdrop; without --demo both are skipped."""
    args = [str(tc), "--name", "d", "--work", str(tmp_path), "--dry-run", "--stages", "atlas,ground3d,backdrop"]
    assert B.main(args + ["--demo"]) == 0
    out = capsys.readouterr().out
    for mod in ("pipeline.lite.heightfield", "pipeline.lite.ground3d", "pipeline.lite.texmesh",
                "pipeline.lite.backdrop"):
        assert mod in out
    assert out.count("--v9") >= 2          # atlas and ground3d both get the V6/V9 flags
    assert B.main(args) == 0
    out = capsys.readouterr().out
    assert "pipeline.lite.heightfield" not in out and "pipeline.lite.backdrop" not in out
    assert [n for n, _, _ in stages.STAGES].index("ground3d") < [n for n, _, _ in stages.STAGES].index("splats")
