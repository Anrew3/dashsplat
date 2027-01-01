"""CPU-only tests of the RunPod session kit (no network, no key, no GPU). Run by preflight.py and by
    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pytest -q pipeline/cuda/session/tests
"""
import io
import json
import os
import subprocess
import sys
import tarfile
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from pipeline.cuda.session import apikey, guard, plan, runpod_api, sync  # noqa: E402
from pipeline.cuda.session.pod import distill as D  # noqa: E402

KIT = REPO / "pipeline/cuda/session"
FAKE_KEY = "rpa_TESTKEY0123456789abcdefABCDEF"


# ------------------------------------------------------------------------------------------------ plan
def test_default_plan_fits_budget_and_hours():
    s = plan.Session()
    p = plan.build(s)
    assert p["usd"] < s.guard.cap_usd
    assert (p["wall_min"] + s.boot_min) / 60 <= s.guard.max_hours
    ids = [r["id"] for r in p["schedule"]]
    assert ids[0] == "bootstrap" and ids[-1] == "package"
    for r in p["schedule"]:  # needs finish before a job starts
        for n in plan.BY_ID[r["id"]].needs:
            dep = next(x for x in p["schedule"] if x["id"] == n)
            assert dep["end"] <= r["start"] + 1e-6


def test_trimming_drops_lowest_value_first():
    s = plan.Session(guard=plan.Guardrails(max_hours=2.5))
    p = plan.build(s)
    kept = {r["id"] for r in p["schedule"]}
    assert "dseg" in kept and "ref60" in kept
    assert "nurec_fixer" not in kept
    assert p["dropped"]


def test_vram_overlap_respected():
    s = plan.Session()
    p = plan.build(s)
    rows = p["schedule"]
    for a in rows:
        for b in rows:
            if a is b or "setup" in (a["lane"], b["lane"]) or a["lane"] == b["lane"]:
                continue
            if a["start"] < b["end"] and b["start"] < a["end"]:
                assert plan.BY_ID[a["id"]].vram_gb + plan.BY_ID[b["id"]].vram_gb <= 48 * 0.9


def test_every_job_is_pinned_and_runnable():
    from pipeline.cuda.session.pod import jobs
    lock = json.loads((KIT / "lock.json").read_text())
    envs = {".venv", "envs/genfill", "envs/student", "envs/fixer"}
    for j in plan.JOBS:
        assert j.id in jobs.JOBS, j.id
        assert j.id in jobs.JOB_PY, j.id
        for m in j.models:
            assert len(lock["models"][m]["revision"]) == 40, m
        assert set(j.envs) <= envs, j.envs
    for g in lock["git"].values():
        assert len(g["commit"]) == 40
    assert "@sha256:" in lock["image"]["ref"]
    for env in ("student", "fixer"):
        for req in lock["pip"][env]:
            assert "==" in req or req in ("decord", "einops-exts", "ninja", "fvcore", "boto3", "loguru", "natsort",
                                          "imageio", "imageio-ffmpeg", "hydra-core", "mediapy", "ftfy",
                                          "sentencepiece", "attrs", "webdataset", "pynvml", "better-profanity",
                                          "ipdb", "pycocotools", "termcolor", "einops>=0.8.1"), req


def test_pod_spec_has_no_owner_key_and_guard_env():
    s = plan.Session()
    spec = plan.pod_spec(s, "x", "ssh-ed25519 AAAA", (KIT / "pod/selfguard.sh").read_text())
    blob = json.dumps(spec)
    assert FAKE_KEY not in blob and "RUNPOD_API_KEY=" not in blob
    assert spec["env"]["DS_MAX_S"] == str(4 * 3600) and spec["volumeInGb"] > 0
    assert spec["imageName"].startswith("nvcr.io/nvidia/pytorch:25.03-py3@sha256:")


def test_plan_cli_dry_run(capsys, tmp_path):
    plan.main(["--json", str(tmp_path / "p.json")])
    out = capsys.readouterr().out
    assert "DRY RUN" in out and "guardrails" in out
    assert json.loads((tmp_path / "p.json").read_text())["schedule"]


# ------------------------------------------------------------------------------------------------ guard
def state(**kw):
    base = dict(created=0.0, rate=1.0, cap=10.0, max_hours=4.0, reserve_min=5.0, idle_min=10.0,
                boot_deadline_min=20.0, grace_min=10.0, ssh_up_at=60.0, last_poll_ok=None, controller_alive_at=None)
    base.update(kw)
    return guard.State(**base)


def test_guard_conditions():
    assert guard.decide(state(), 600)[0] is None
    assert guard.decide(state(), 4 * 3600)[0] == "terminate"                      # wall clock
    assert "cap" in guard.decide(state(rate=3.0, last_poll_ok=11800), 3.3 * 3600)[1]   # 3.3 h x $3 + reserve > $10
    assert guard.decide(state(start_balance=20.0, balance=9.5), 700)[0] == "terminate"   # measured spend
    assert guard.decide(state(ssh_up_at=None), 21 * 60)[0] == "terminate"        # boot deadline
    assert guard.decide(state(ssh_up_at=None), 5 * 60)[0] is None
    assert guard.decide(state(heartbeat_age_s=601, last_poll_ok=3000), 3100)[0] == "terminate"  # idle
    assert guard.decide(state(done_at=1000.0, last_poll_ok=1500), 1000 + 601)[0] == "terminate"
    assert guard.decide(state(controller_alive_at=100.0, last_poll_ok=700), 701)[0] == "terminate"
    assert guard.decide(state(last_poll_ok=100.0), 100 + 16 * 60)[0] == "stop"    # unreachable: keep the volume


def test_guard_loop_terminates_via_api(tmp_path):
    (tmp_path / "guard.json").write_text(json.dumps(dict(created=0.0, rate=1.0, cap=10.0, max_hours=1.0,
                                                         reserve_min=5.0, idle_min=10.0, boot_deadline_min=20.0,
                                                         grace_min=10.0)))
    (tmp_path / "pod.json").write_text(json.dumps(dict(id="pod123")))
    (tmp_path / "progress.json").write_text(json.dumps(dict(ssh_up_at=10.0, last_poll_ok=3500.0)))
    calls = []
    api = types.SimpleNamespace(terminate_pod=lambda i: calls.append(("terminate", i)),
                                stop_pod=lambda i: calls.append(("stop", i)), balance=lambda: (0, 0))
    why = guard.run(tmp_path, api, clock=lambda: 3700.0, sleep=lambda s: None, log=lambda m: None)
    assert calls == [("terminate", "pod123")] and "wall clock" in why
    assert json.loads((tmp_path / "guard.result.json").read_text())["action"] == "terminate"


# ------------------------------------------------------------------------------------------------ secrets / API
def test_key_from_env_and_keychain():
    assert apikey.get_api_key({"RUNPOD_API_KEY": FAKE_KEY})[0] == FAKE_KEY

    def kc(argv, **kw):
        assert argv[:2] == ["security", "find-generic-password"] and FAKE_KEY not in " ".join(argv)
        return subprocess.CompletedProcess(argv, 0, FAKE_KEY + "\n", "")
    if sys.platform == "darwin":
        assert apikey.get_api_key({}, runner=kc) == (FAKE_KEY, "keychain")
    none = lambda argv, **kw: subprocess.CompletedProcess(argv, 44, "", "not found")  # noqa: E731
    with pytest.raises(apikey.NoKey) as e:
        apikey.get_api_key({}, runner=none)
    assert "Keychain" in str(e.value)
    with pytest.raises(apikey.NoKey) as e:
        apikey.get_api_key({"RUNPOD_API_KEY": "bad key with spaces"})
    assert "bad key" not in str(e.value)


def test_redaction_and_argv_guard():
    r = apikey.Redactor(FAKE_KEY)
    assert FAKE_KEY not in r(f"error {FAKE_KEY} and {FAKE_KEY[:12]}")
    with pytest.raises(RuntimeError):
        apikey.assert_not_in_argv(["curl", f"-H=Bearer {FAKE_KEY}"], FAKE_KEY)
    assert "RUNPOD_API_KEY" not in apikey.child_env_without_key({"RUNPOD_API_KEY": FAKE_KEY, "A": "1"})


def test_api_uses_header_never_url():
    t = runpod_api.FakeTransport([(200, {"id": "p1", "costPerHr": 0.79}), (200, {"data": {"myself": {
        "clientBalance": 19.5, "currentSpendPerHr": 0.79}}}), (500, {"error": f"bad {FAKE_KEY}"})])
    api = runpod_api.RunPod(FAKE_KEY, transport=t)
    assert api.create_pod({"name": "x"})["id"] == "p1"
    assert api.balance() == (19.5, 0.79)
    with pytest.raises(runpod_api.ApiError) as e:
        api.terminate_pod("p1")
    assert FAKE_KEY not in str(e.value)
    for c in t.calls:
        assert FAKE_KEY not in c["url"] and c["headers"]["Authorization"] == f"Bearer {FAKE_KEY}"
        assert c["url"].startswith("https://")


def test_api_shape_errors():
    api = runpod_api.RunPod(FAKE_KEY, transport=runpod_api.FakeTransport([(200, {"nope": 1})]))
    with pytest.raises(runpod_api.ApiShape):
        api.create_pod({})
    assert runpod_api.ssh_endpoint({"publicIp": "1.2.3.4", "portMappings": {"22": 40022}}) == ("1.2.3.4", 40022)
    assert runpod_api.ssh_endpoint({"runtime": {"ports": [{"privatePort": 22, "isIpPublic": True, "ip": "5.6.7.8",
                                                           "publicPort": 1}]}}) == ("5.6.7.8", 1)
    assert runpod_api.ssh_endpoint({}) is None


def test_no_secrets_or_query_keys_in_kit():
    for p in KIT.rglob("*"):
        if p.suffix in (".py", ".sh", ".md", ".json") and "tests" not in p.parts:
            t = p.read_text()
            assert "?api_key=" not in t, p
            assert "rpa_" not in t, p


# ------------------------------------------------------------------------------------------------ sync
@pytest.mark.parametrize("path,size,ok", [
    ("pipeline/lite/splat_fit.py", 10, True), ("viewer/public/models/car.glb", 3_000_000, True),
    ("pipeline/lite/report/v10.png", 10, False), ("pipeline/movers/report/x.json", 10, False),
    ("pipeline/x/HW3_Video/clip.mp4", 10, False), ("pipeline/data/frame.jpg", 10, False),
    ("pipeline/big.json", 3_000_000, False), ("calib/library/modely-hw4-hfexport.json", 100, True),
])
def test_upload_rules(path, size, ok):
    assert sync.upload_ok(path, size)[0] is ok


def test_code_bundle_and_audit(tmp_path):
    repo = tmp_path / "repo"
    for f, data in {"pipeline/a.py": b"print(1)", "pipeline/lite/report/x.png": b"PNG", "pipeline/b.jpg": b"J"}.items():
        (repo / f).parent.mkdir(parents=True, exist_ok=True)
        (repo / f).write_bytes(data)
    info = sync.code_bundle(tmp_path / "b.tgz", repo=repo, files=["pipeline/a.py", "pipeline/lite/report/x.png",
                                                                  "pipeline/b.jpg"], extra=[("plan.json", b"{}")])
    assert info["files"] == 1 and sum(info["skipped"].values()) == 2
    assert sync.audit_bundle(tmp_path / "b.tgz")
    with tarfile.open(tmp_path / "bad.tgz", "w:gz") as t:
        ti = tarfile.TarInfo("pipeline/frames/front.jpg")
        ti.size = 1
        t.addfile(ti, io.BytesIO(b"x"))
    with pytest.raises(sync.PrivacyError):
        sync.audit_bundle(tmp_path / "bad.tgz")


def test_real_bundle_is_clean(tmp_path):
    info = sync.code_bundle(tmp_path / "code.tgz")
    assert sync.audit_bundle(tmp_path / "code.tgz")
    assert info["bytes"] < 40e6 and info["files"] > 100


def test_manifest_verify_and_tamper(tmp_path):
    out = tmp_path / "out"
    (out / "dseg").mkdir(parents=True)
    (out / "dseg/model.safetensors").write_bytes(b"w" * 100)
    (out / "dseg/metrics.json").write_text("{}")
    m = sync.manifest(out)
    st = tmp_path / "st"
    import shutil
    shutil.copytree(out, st)
    (st / "dseg/metrics.json").write_text('{"tampered": 1}')
    (st / "dseg/extra.sh").write_text("rm -rf /")
    good, problems = sync.verify(st, m)
    assert good == ["dseg/model.safetensors"]
    why = dict(problems)
    assert why["dseg/metrics.json"] == "checksum mismatch" and why["dseg/extra.sh"] == "not in manifest"
    assert not (st / "dseg/extra.sh").exists()


def test_safe_extract_blocks_traversal(tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for name in ("../evil.txt", "/abs.txt", "ok/fine.txt"):
            ti = tarfile.TarInfo(name)
            ti.size = 2
            t.addfile(ti, io.BytesIO(b"hi"))
        ln = tarfile.TarInfo("ok/link")
        ln.type, ln.linkname = tarfile.SYMTYPE, "/etc/passwd"
        t.addfile(ln)
    buf.seek(0)
    sync.safe_extract(buf, tmp_path / "d")
    assert (tmp_path / "d/ok/fine.txt").exists()
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path / "d/ok/link").exists()


# ------------------------------------------------------------------------------------------------ gsplat adapter
@pytest.fixture
def fake_gsplat(monkeypatch):
    from pipeline.cuda.session.tests import fake_gsplat as fg
    mod = types.ModuleType("gsplat")
    mod.rasterization = fg.rasterization
    monkeypatch.setitem(sys.modules, "gsplat", mod)
    return mod


def test_gsplat_adapter_conventions(fake_gsplat):
    """The adapter's aux fields on a (fake) gsplat: the same check the smoke job runs on the real one."""
    from pipeline.cuda.session.pod.gsplat_check import run
    out = run(dev="cpu")
    for k in range(3):
        assert out[f"splat{k}"]["peak_err_px"] <= 1.5


def test_gsplat_adapter_passes_mode_and_units(fake_gsplat, monkeypatch):
    import torch
    from pipeline.lite.splat_fit import gsplat_render
    from pipeline.cuda.session.pod.gsplat_check import scene
    seen = {}
    real = fake_gsplat.rasterization

    def spy(*a, **kw):
        seen.update(kw)
        return real(*a, **kw)
    monkeypatch.setattr(fake_gsplat, "rasterization", spy)
    model, cam = scene(torch, "cpu")
    acc = torch.zeros(3)
    r = gsplat_render(model, cam, background=torch.zeros(3), return_aux=True, abs_grad_accum=acc)
    r.image.sum().backward()
    r.post_backward()
    assert seen["render_mode"] == "RGB+D" and seen["rasterize_mode"] == "antialiased" and seen["absgrad"] is True
    g = r.means2d.absgrad[0].norm(dim=-1)
    assert torch.allclose(acc, g), "AbsGS accumulator must be in pixel units (metalsplat's)"


# ------------------------------------------------------------------------------------------------ distill units
def test_topk_soft_roundtrip():
    import torch
    p = torch.softmax(torch.randn(65, 6, 8), 0)
    idx, pk = D.topk_soft(p)
    assert idx.shape == (4, 6, 8) and pk.dtype == np.float16
    q = D.soft_target(idx, pk, 65)
    assert np.allclose(q.sum(0), 1, atol=1e-3)
    assert (q.argmax(0) == p.argmax(0).numpy()).all()


def test_seg_loss_prefers_teacher():
    import torch
    idx = torch.zeros(1, 4, 4, 4, dtype=torch.long)
    idx[:, 1:] = torch.tensor([1, 2, 3])[None, :, None, None]
    p = torch.tensor([0.9, 0.05, 0.03, 0.02])[None, :, None, None].expand(1, 4, 4, 4).contiguous()
    good = torch.zeros(1, 65, 4, 4)
    good[:, 0] = 5
    bad = torch.zeros(1, 65, 4, 4)
    bad[:, 7] = 5
    assert D.seg_loss(good, idx, p, torch) < D.seg_loss(bad, idx, p, torch)
    pad = torch.zeros_like(p)
    assert torch.isfinite(D.seg_loss(bad, idx, pad, torch))


def test_fuse_disp_and_alignment():
    rng = np.random.default_rng(0)
    ref = 0.05 + rng.random((20, 30)).astype(np.float32)
    v = np.ones_like(ref, bool)
    other = (ref - 0.1) / 2.0   # same scene, other scale / shift
    bad = rng.random((20, 30)).astype(np.float32)
    s, t = D.align_ls(other, ref, v)
    assert abs(s - 2.0) < 1e-3 and abs(t - 0.1) < 1e-3
    fused, mask, conf, params = D.fuse_disp([ref, other, bad], [v, v, v])
    assert np.allclose(fused[mask > 0], ref[mask > 0], rtol=0.1)
    assert mask.mean() > 0.8
    m1 = D.depth_metrics(ref * 3 + 0.2, ref, np.ones_like(ref, np.uint8))
    assert m1["absrel"] < 1e-3 and m1["delta1"] == 1.0


def test_depth_loss_zero_when_equal():
    import torch
    t = torch.rand(2, 16, 24) + 0.1
    m = torch.ones(2, 16, 24, dtype=torch.uint8)
    assert float(D.depth_loss(t * 2 + 1, t, m, torch)) < 1e-5   # scale/shift invariant
    assert float(D.depth_loss(torch.rand(2, 16, 24), t, m, torch)) > 0.1


def test_splits():
    assert D.split_of(25.0) == "test" and D.split_of(250.0) == "test" and D.split_of(155.0) == "val"
    assert D.split_of(50.0) == "train"


# ------------------------------------------------------------------------------------------------ tiny end-to-end
def test_tiny_plan_end_to_end(tmp_path, monkeypatch):
    """The whole plan on CPU with random tiny models: runner, lanes, checkpoints, outputs, manifest, resume."""
    env = dict(os.environ, DS_ROOT=str(tmp_path), DS_RS=str(REPO), PYTHONPATH=str(REPO), OMP_NUM_THREADS="2",
               DS_DSEG_STEPS="12", DS_DDEPTH_STEPS="8", DS_STOP_AT=str(4e9))
    env.pop("RUNPOD_API_KEY", None)
    p = plan.build(plan.Session())
    pj = tmp_path / "plan.json"
    pj.write_text(json.dumps(p))
    r = subprocess.run([sys.executable, "-m", "pipeline.cuda.session.pod.jobs", "run-plan", str(pj), "--tiny"],
                       env=env, cwd=REPO, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-3000:]
    st = json.loads((tmp_path / "session/status.json").read_text())
    bad = {k: v for k, v in st["jobs"].items() if v["state"] != "done"}
    logs = {k: (tmp_path / f"session/{k}.log").read_text()[-1500:] for k in bad}
    assert not bad, logs
    assert (tmp_path / "session/done").exists()
    for f in ("dseg/model.safetensors", "dseg/metrics.json", "dseg/STUDENT_CARD.md", "ddepth/model.safetensors",
              "ddepth/metrics.json", "MANIFEST.json", "teach_seg/teach_seg_stats.json"):
        assert (tmp_path / "out" / f).exists(), f
    m = json.loads((tmp_path / "out/dseg/metrics.json").read_text())
    assert m["train"]["step"] == 12 and m["eval"]["frames"] > 0
    # resume: more steps continue from the checkpoint instead of starting over
    env["DS_DSEG_STEPS"] = "14"
    r = subprocess.run([sys.executable, "-m", "pipeline.cuda.session.pod.jobs", "job", "dseg", "--plan", str(pj),
                        "--tiny"], env=env, cwd=REPO, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "resumed at step 12" in r.stdout + r.stderr


def test_shell_scripts_parse():
    for sh in (KIT / "pod").glob("*.sh"):
        assert subprocess.run(["bash", "-n", str(sh)]).returncode == 0, sh


def test_bootstrap_dry(tmp_path):
    p = plan.build(plan.Session())
    pj = tmp_path / "plan.json"
    pj.write_text(json.dumps(p))
    r = subprocess.run(["bash", str(KIT / "pod/bootstrap.sh"), str(pj)], capture_output=True, text=True, timeout=120,
                       env=dict(os.environ, DS_DRY="1", DS_ROOT=str(tmp_path), DS_RS=str(REPO), DS_PY=sys.executable))
    assert r.returncode == 0, r.stderr
    for step in ("drive_env", "student_env", "genfill_extra", "fixer_env", "models", "dataset"):
        assert f"== {step}" in r.stdout, step
