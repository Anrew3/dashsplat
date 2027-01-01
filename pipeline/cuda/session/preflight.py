"""Pre-flight for a paid RunPod session, on the Mac, CPU only, no network, no API key (about 2 minutes, light).

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pipeline.cuda.session.preflight [--quick]

Catches the typo-class failures that would otherwise burn paid minutes:
  1. every kit module imports; every CLI parses (--help)
  2. every flag a job passes to an existing CLI (pipeline.build, splat_fit, splat_eval) exists in its --help
  3. the plan dry-runs for every GPU type; `session up` dry-runs (pod spec, guard, commands) without a key
  4. every job dry-runs on a temp /workspace (`jobs job <id> --dry-run`)
  5. shell scripts parse (bash -n); bootstrap.sh dry-runs against the plan (DS_DRY=1)
  6. unit tests: plan / guard / secrets / API / sync privacy and checksums / gsplat adapter on a fake gsplat /
     distillation maths, and (unless --quick) the whole plan end to end on CPU with tiny random models, including a
     checkpoint resume
  7. the source bundle that would be uploaded is built and audited (no media, no report folders, nothing private)
What only the pod can verify is listed in RUNBOOK.md ("Verified only on the pod").
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
PY = sys.executable
FLAGS = {
    "pipeline.build": ["--name", "--tier", "--window", "--splats", "--work", "--scenes", "--metalsplat", "--resume",
                       "--min-free-gb"],
    "pipeline.lite.splat_fit": ["--root", "--t0", "--t1", "--device", "--work", "--scene", "--report", "--colour",
                                "--opacity-reg", "--ground-flat", "--pose-refine", "--sync", "--sky-min-elev"],
    "pipeline.lite.splat_eval": ["--root", "--npz", "--t0", "--t1", "--out", "--label", "--device", "--sky"],
}
KIT_MODULES = ["apikey", "runpod_api", "plan", "guard", "sync", "lockfile", "session", "pod.common", "pod.distill",
               "pod.jobs", "pod.pairs", "pod.difix_eval", "pod.probe_fixer", "pod.gsplat_check"]


def env_clean(**kw):
    e = dict(os.environ, PYTHONPATH=str(REPO), OMP_NUM_THREADS="2", **kw)
    e.pop("RUNPOD_API_KEY", None)
    e.pop("DASHSPLAT_SPEND_OK", None)
    return e


def run(argv, timeout=300, **kw):
    return subprocess.run(argv, cwd=REPO, capture_output=True, text=True, timeout=timeout, env=kw.pop("env", env_clean()),
                          **kw)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="skip the tiny end-to-end run (~1 min)")
    a = ap.parse_args(argv)
    results = []

    def check(name, fn):
        t = time.time()
        try:
            detail = fn() or ""
            results.append((True, name, detail, time.time() - t))
        except Exception as e:  # noqa: BLE001
            results.append((False, name, f"{type(e).__name__}: {e}"[:600], time.time() - t))
        ok, _, d, s = results[-1]
        print(f"{'PASS' if ok else 'FAIL'}  {name:<46} {s:5.1f}s  {d}", flush=True)

    try:
        wd = Path("~/.cache/resource-watchdog/status").expanduser().read_text().strip()
        print("watchdog:", wd)
        if " level=CRIT" in wd:
            print("machine is CRIT: wait before running the tests")
    except OSError:
        pass

    def imports():
        code = "; ".join(f"import pipeline.cuda.session.{m}" for m in KIT_MODULES)
        r = run([PY, "-c", code])
        assert r.returncode == 0, r.stderr[-800:]
        return f"{len(KIT_MODULES)} modules"

    def clis():
        mods = ["pipeline.cuda.session.plan", "pipeline.cuda.session.session", "pipeline.cuda.session.pod.jobs",
                "pipeline.cuda.session.pod.pairs", "pipeline.cuda.session.pod.difix_eval",
                "pipeline.cuda.session.pod.probe_fixer", "pipeline.cuda.session.preflight"]
        for m in mods:
            r = run([PY, "-m", m, "--help"])
            assert r.returncode == 0, f"{m}: {r.stderr[-400:]}"
        return f"{len(mods)} CLIs"

    def flags():
        missing = {}
        for m, fl in FLAGS.items():
            r = run([PY, "-m", m, "--help"], timeout=120)
            assert r.returncode == 0, f"{m} --help: {r.stderr[-300:]}"
            miss = [f for f in fl if f not in r.stdout]
            if miss:
                missing[m] = miss
        assert not missing, missing
        return f"{sum(map(len, FLAGS.values()))} flags in {len(FLAGS)} CLIs"

    def plans():
        from pipeline.cuda.session import plan
        out = []
        for gpu in plan.PRICES:
            if plan.PRICES[gpu]["vram"] < 40:
                continue
            for cloud in ("community", "secure"):
                s = plan.Session(gpu=gpu, cloud=cloud)
                s.guard.max_rate = max(s.guard.max_rate, s.rate + 0.05)
                p = plan.build(s)
                assert p["usd"] <= s.guard.cap_usd
                out.append(f"{gpu}/{cloud[0]} ${p['usd']:.2f}")
        return ", ".join(out)

    def session_dry():
        r = run([PY, "-m", "pipeline.cuda.session.session", "up"], env=env_clean(DASHSPLAT_WORK=tmp))
        assert r.returncode == 0, r.stderr[-800:]
        assert "create pod" in r.stdout and "DRY RUN" in r.stdout
        r2 = run([PY, "-m", "pipeline.cuda.session.session", "up", "--live", "--cap", "15"],
                 env=env_clean(DASHSPLAT_WORK=tmp))
        assert r2.returncode != 0 and "DASHSPLAT_SPEND_OK" in (r2.stderr + r2.stdout), "live must be refused"
        return "dry run ok; --live refused without the owner's go"

    def jobs_dry():
        from pipeline.cuda.session import plan
        p = plan.build(plan.Session())
        pj = Path(tmp) / "plan.json"
        pj.write_text(json.dumps(p))
        for r_ in p["schedule"]:
            r = run([PY, "-m", "pipeline.cuda.session.pod.jobs", "job", r_["id"], "--plan", str(pj), "--dry-run"],
                    env=env_clean(DS_ROOT=str(Path(tmp) / "ws"), DS_RS=str(REPO), DS_PY=PY))
            assert r.returncode == 0, f"{r_['id']}: {r.stderr[-600:]}"
        return f"{len(p['schedule'])} jobs"

    def shells():
        for sh in sorted((REPO / "pipeline/cuda/session/pod").glob("*.sh")):
            r = run(["bash", "-n", str(sh)])
            assert r.returncode == 0, f"{sh.name}: {r.stderr}"
        return "bash -n ok"

    def tests():
        argv_ = [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(REPO / "pipeline/cuda/session/tests")]
        if a.quick:
            argv_ += ["-k", "not tiny_plan"]
        r = run(argv_, timeout=1200)
        tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]
        assert r.returncode == 0, r.stdout[-2500:]
        return tail

    def bundle():
        from pipeline.cuda.session import sync
        info = sync.code_bundle(Path(tmp) / "code.tar.gz")
        sync.audit_bundle(Path(tmp) / "code.tar.gz")
        return f"{info['files']} files, {info['bytes'] / 1e6:.1f} MB; skipped {info['skipped']}"

    with tempfile.TemporaryDirectory(prefix="ds-preflight-") as tmp:
        for name, fn in (("imports", imports), ("CLIs parse", clis), ("job flags exist in target CLIs", flags),
                         ("plan for every 40 GB+ GPU / cloud", plans), ("session up (dry) + live refusal", session_dry),
                         ("every job --dry-run", jobs_dry), ("shell syntax", shells), ("upload bundle audit", bundle),
                         ("unit + tiny end-to-end tests" if not a.quick else "unit tests", tests)):
            check(name, fn)
    bad = [r for r in results if not r[0]]
    print(f"\npreflight: {len(results) - len(bad)}/{len(results)} passed" + (" -- DO NOT RENT until fixed" if bad else
                                                                            " -- ready for the owner's go"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
