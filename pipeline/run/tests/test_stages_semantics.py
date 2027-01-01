import json
import os
import sys
from pathlib import Path

import pytest

RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN))
os.environ.setdefault("RS_INSTALL", str(RUN.parents[1]))
stages = pytest.importorskip("stages")


def fail_checked():
    raise FileNotFoundError("no atlas")


def test_semantics_failure_is_nonfatal_and_leaves_receipt(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(stages, "semantics_checked", fail_checked)
    stages.semantics()
    r = json.loads(Path("work/run/semantics-receipt.json").read_text())
    assert r["status"] == "failed" and r["skipped"]
    assert Path("maps/semantics").is_dir() and Path("work/run/semantics-scene").is_dir()
    assert "SKIPPED" in capsys.readouterr().out


def _setup(tmp_path, monkeypatch, views, used):
    monkeypatch.chdir(tmp_path)
    Path("work/run/atlas").mkdir(parents=True)
    Path("work/run/atlas/ground.json").write_text("{}")
    Path("masks/semantic/front").mkdir(parents=True)
    Path("masks/semantic/front/000000.png").write_bytes(b"x")
    Path("maps/semantics").mkdir(parents=True)
    Path("maps/semantics/fuse.json").write_text(json.dumps(dict(views=views, views_used=used)))
    d = Path("work/run/semantics-scene/semantics")
    d.mkdir(parents=True)
    (d / "v.bin").write_bytes(b"\0" * 8)
    for n in ("l.json", "s.json"):
        (d / n).write_text('{"format": 1}')
    (d / "semantics.json").write_text(
        json.dumps(dict(voxel=dict(count=1, file="v.bin"), lanes="l.json", static="s.json"))
    )
    monkeypatch.setattr(stages, "mod", lambda *a, **k: None)


def test_view_ratio_thresholds(tmp_path, monkeypatch, capsys):
    _setup(tmp_path, monkeypatch, 100, 95)
    assert stages.semantics_checked() == dict(views=100, views_used=95)
    assert "WARNING" not in capsys.readouterr().out
    Path("maps/semantics/fuse.json").write_text(json.dumps(dict(views=100, views_used=70)))
    stages.semantics_checked()
    assert "WARNING" in capsys.readouterr().out
    Path("maps/semantics/fuse.json").write_text(json.dumps(dict(views=100, views_used=40)))
    with pytest.raises(ValueError):
        stages.semantics_checked()
    stages.semantics()  # non-fatal
    assert json.loads(Path("work/run/semantics-receipt.json").read_text())["status"] == "failed"
