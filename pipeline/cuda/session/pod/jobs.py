"""Pod-side runner and the job implementations of the session plan (pipeline/cuda/session/plan.py).

    python3 -m pipeline.cuda.session.pod.jobs run-plan /workspace/session/plan.json      # on the pod, under nohup
    python3 -m pipeline.cuda.session.pod.jobs job dseg --plan plan.json                    # one job (the runner does this)
    python3 -m pipeline.cuda.session.pod.jobs job dseg --plan plan.json --dry-run          # print what it would run
    python3 -m pipeline.cuda.session.pod.jobs job dseg --plan plan.json --tiny             # CPU, random tiny models

run-plan: lanes A and B in parallel threads, `needs` respected, each job in its own process (the env's python) with a
hard time box, a failed job skips only its dependants. Deadline-aware: no job starts if its time box would end after
(boot + max_hours - 15 min); at that point running jobs get SIGTERM (training loops also watch DS_STOP_AT and exit
after a checkpoint), `package` runs, /workspace/session/done is written. Progress -> /workspace/session/heartbeat
(pod/selfguard.sh), status -> /workspace/session/status.json (the Mac polls it).

Everything a job returns goes to /workspace/out/<job>/ (receipt.json + results); checkpoints to /workspace/ckpt/<job>/
(pod volume: survives a spot stop). Job outputs are re-entrant: a rerun resumes from what exists.
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from pipeline.cuda.session.pod.common import Paths, beat, read_json, write_json  # noqa: E402

LOCK = json.loads((Path(__file__).resolve().parents[1] / "lock.json").read_text())
CAMS = ["front", "back", "left_pillar", "right_pillar", "left_repeater", "right_repeater"]
STOP_MARGIN_S = 15 * 60
JOB_PY = {  # which interpreter runs a job (relative to the repo on the pod)
    "bootstrap": "python3", "smoke": "python3", "frames": "envs/student/bin/python",
    "teach_seg": "envs/student/bin/python", "dseg": "envs/student/bin/python",
    "teach_depth": "envs/student/bin/python", "ddepth": "envs/student/bin/python", "ref60": ".venv/bin/python",
    "difix_pairs": ".venv/bin/python", "difix_lora": "envs/genfill/bin/python", "nurec_fixer": "envs/fixer/bin/python",
    "package": "python3",
}
REF = dict(name="ref60", window=(20.0, 80.0))
PAIR_WINDOWS = ((30.0, 40.0), (50.0, 60.0), (70.0, 80.0))   # last one = Difix test pairs


class Ctx:
    def __init__(self, plan, tiny=False, dry=False, log=print):
        self.plan, self.tiny, self.dry, self.log = plan, tiny, dry, log
        self.P = Paths().mk()
        self.dev = "cpu" if tiny else "cuda"
        boot = read_json(self.P.session / "boot_epoch") or time.time()
        hours = plan["session"]["guard"]["max_hours"]
        self.stop_at = float(os.environ.get("DS_STOP_AT", float(boot) + hours * 3600 - STOP_MARGIN_S))

    def py(self, job):
        exe = JOB_PY.get(job, "python3")
        return sys.executable if self.tiny or exe == "python3" else str(self.P.rs / exe)

    def sh(self, argv, env=None, timeout=None, cwd=None):
        argv = [str(a) for a in argv]
        self.log("$ " + " ".join(argv))
        if self.dry:
            return 0
        e = dict(os.environ, PYTHONPATH=str(self.P.rs), HF_HOME=str(self.P.rs / "third_party/hf"),
                 TORCH_HOME=str(self.P.rs / "third_party/torch"), **(env or {}))
        return subprocess.run(argv, env=e, timeout=timeout, cwd=cwd or self.P.rs, check=True).returncode


# ================================================================================================ jobs
def job_bootstrap(c):
    plan_path = c.P.session / "plan.json"
    if not plan_path.exists():
        write_json(plan_path, c.plan)
    env = {"DS_DRY": "1"} if c.dry or c.tiny else {}
    c.dry, dry = False, c.dry
    try:
        c.sh(["bash", c.P.rs / "pipeline/cuda/session/pod/bootstrap.sh", plan_path], env=env)
    finally:
        c.dry = dry
    return dict(state=sorted(p.stem for p in c.P.state.glob("*.ok")))


SMOKE_PY = r"""
import json, sys, time
r = {}
def t(name, f):
    t0 = time.time()
    try:
        v = f(); r[name] = dict(ok=True, s=round(time.time() - t0, 2), **(v or {}))
    except Exception as e:
        r[name] = dict(ok=False, error=f"{type(e).__name__}: {e}"[:400])
"""


def job_smoke(c):
    """Fast checks of every env and model the plan needs; a failing check fails the job (and its dependants)."""
    out = c.P.out_dir("smoke")
    checks = {
        ".venv": "import torch, gsplat, cv2; assert torch.cuda.is_available(); "
                 "from pipeline.cuda.session.pod.gsplat_check import run; print(json.dumps(run()))",
        "envs/student": "import torch, transformers, peft; assert torch.cuda.is_available(); "
                        "from pipeline.cuda.session.pod.distill import build_seg_student, build_depth_student; "
                        "print(json.dumps(dict(transformers=transformers.__version__)))",
        "envs/genfill": "import torch, diffusers, lpips; print(json.dumps(dict(diffusers=diffusers.__version__)))",
        "envs/fixer": "import torch, diffusers; print(json.dumps(dict(diffusers=diffusers.__version__)))",
    }
    needed = {e for j in c.plan["jobs"] for e in j["envs"]}
    res = {}
    for env, code in checks.items():
        if env not in needed:
            continue
        exe = sys.executable if c.tiny else str(c.P.rs / env / "bin/python")
        if c.tiny:
            res[env] = dict(ok=True, skipped="tiny")
            continue
        c.log(f"smoke: {env}")
        if c.dry:
            continue
        p = subprocess.run([exe, "-c", "import json\n" + code], capture_output=True, text=True, timeout=900,
                           env=dict(os.environ, PYTHONPATH=str(c.P.rs), HF_HUB_OFFLINE="1",
                                    HF_HOME=str(c.P.rs / "third_party/hf")))
        res[env] = dict(ok=p.returncode == 0, out=p.stdout[-800:], err=p.stderr[-1500:])
    # Difix training flags exist (before 40 paid minutes find out they do not)
    if any(j["id"] == "difix_lora" for j in c.plan["jobs"]) and not c.tiny and not c.dry:
        script = c.P.rs / "third_party/Difix3D" / LOCK["difix_train"]["script"]
        p = subprocess.run([str(c.P.rs / "envs/genfill/bin/python"), str(script), "--help"], capture_output=True,
                           text=True, timeout=300, cwd=script.parent)
        flags = [a for a in LOCK["difix_train"]["args"] if a.startswith("--")] + ["--output_dir", "--dataset_path"]
        missing = [f for f in flags if f not in p.stdout]
        res["difix_flags"] = dict(ok=not missing, missing=missing)
    write_json(out / "smoke.json", res)
    bad = [k for k, v in res.items() if not v.get("ok", True)]
    if bad:
        raise SystemExit(f"smoke failed: {bad} (see out/smoke/smoke.json)")
    return dict(checked=sorted(res))


def frame_rows(c):
    """(clip, cam, video path, frame_seq_no list) from the dataset's parquet; tiny: synthetic."""
    if c.tiny:
        return None
    import pandas as pd
    src = c.P.data / "hf5min"
    cf = pd.read_parquet(src / "data/camera_frames.parquet")
    seq0 = int(cf[cf.camera == "front"].frame_seq_no.min())
    out = []
    for (clip, cam), g in cf.groupby(["clip_id", "camera"]):
        g = g.sort_values("frame_index")
        out.append(dict(clip=clip, cam=cam, video=str(src / "videos" / clip / f"{cam}.mp4"),
                        seq=g.frame_seq_no.astype(int).tolist(), seq0=seq0))
    return out


def job_frames(c, fps_keep=2.0):
    """Decode every video once (PyAV, threaded), keep frames at fps_keep on the shared clock, native-ish size:
    front halved to 1448x938 (perceive's native pass), others native 1448x938. JPEG q95."""
    from pipeline.cuda.session.pod.distill import split_of
    idx_path = c.P.frames / "index.json"
    if c.tiny:
        import cv2
        import numpy as np
        rows = []
        rng = np.random.default_rng(0)
        for k, t in enumerate([5.0, 12.0, 22.0, 25.0, 40.0, 155.0, 250.0, 70.0]):
            for cam in CAMS[:2]:
                p = c.P.frames / cam / f"{1000 + k}.jpg"
                p.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(p), rng.integers(0, 255, (94, 145, 3), dtype=np.uint8))
                rows.append(dict(cam=cam, seq=1000 + k, t=t, split=split_of(t), path=str(p)))
        index = dict(frames=rows, seg_in=[144, 96], seg_lab=[36, 24], dep_in=[140, 84], tiny=True)
        write_json(idx_path, index)
        return dict(frames=len(rows))
    step = int(round(36 / fps_keep))
    if c.dry and not (c.P.data / "hf5min/data/camera_frames.parquet").exists():
        c.log(f"frames: would decode the 30 pinned videos in {c.P.data / 'hf5min'} keeping every {step}th frame "
              f"(2 fps), front halved to 1448x938, JPEG q95 -> {c.P.frames}")
        return {}
    import av
    import cv2
    rows = []
    for v in frame_rows(c):
        done = c.P.frames / v["cam"] / f".{v['clip']}.ok"
        keep = {i for i, s in enumerate(v["seq"]) if (s - v["seq0"]) % step == 0}
        if c.dry:
            c.log(f"decode {v['video']} keep {len(keep)}")
            continue
        (c.P.frames / v["cam"]).mkdir(parents=True, exist_ok=True)
        if not done.exists():
            with av.open(v["video"]) as ct:
                st = ct.streams.video[0]
                st.thread_type = "AUTO"
                for i, fr in enumerate(ct.decode(st)):
                    if i in keep:
                        im = fr.to_ndarray(format="bgr24")
                        if im.shape[1] > 1448:
                            im = cv2.resize(im, (1448, 938), interpolation=cv2.INTER_AREA)
                        cv2.imwrite(str(c.P.frames / v["cam"] / f"{v['seq'][i]}.jpg"), im,
                                    [cv2.IMWRITE_JPEG_QUALITY, 95])
            done.touch()
            beat(c.P)
        for i in sorted(keep):
            t = (v["seq"][i] - v["seq0"]) / 36.0
            rows.append(dict(cam=v["cam"], seq=v["seq"][i], t=round(t, 4), split=split_of(t),
                             path=str(c.P.frames / v["cam"] / f"{v['seq'][i]}.jpg")))
    if c.dry:
        return {}
    rows.sort(key=lambda r: (r["t"], r["cam"]))
    write_json(idx_path, dict(frames=rows, fps_keep=fps_keep, dataset=LOCK["dataset"]))
    return dict(frames=len(rows), by_split={s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")})


def index(c):
    ix = read_json(c.P.frames / "index.json")
    if ix is None:
        raise SystemExit("no frames index (job frames)")
    return ix


def model_ref(key):
    m = LOCK["models"][key]
    return m["repo"], m["revision"]


def job_teach_seg(c):
    from pipeline.cuda.session.pod import distill as D
    if c.dry:
        c.log("teach_seg: Mask2Former Vistas native pass -> labels/seg/<cam>_<seq>.npz (top-4, 1/4 res)")
        return {}
    st = D.teach_seg(index(c), c.P.labels / "seg", c.dev, tiny=c.tiny, log=c.log)
    write_json(c.P.out_dir("teach_seg") / "teach_seg_stats.json", {k: v for k, v in st.items() if k != "id2label"})
    return {k: v for k, v in st.items() if k != "id2label"}


def job_dseg(c):
    from pipeline.cuda.session.pod import distill as D
    out = c.P.out_dir("dseg")
    steps = int(os.environ.get("DS_DSEG_STEPS", 30 if c.tiny else 8000))
    if c.dry:
        c.log(f"dseg: SegFormer-B2 <- {model_ref('segformer_b2_city')} {steps} steps -> out/dseg/")
        return {}
    ix = index(c)
    crop = (128, 64) if c.tiny else (1024, 512)
    tr = D.train_seg(ix, c.P.labels / "seg", c.P.ckpt_dir("dseg"), out, c.dev, steps=steps,
                     batch=2 if c.tiny else 8, tiny=c.tiny, init=model_ref("segformer_b2_city"), log=c.log,
                     ckpt_every=10 if c.tiny else 500, crop=crop, stop_at=c.stop_at)
    ev = D.eval_seg(ix, c.P.labels / "seg", out, c.dev, tiny=c.tiny, base=model_ref("segformer_b2_city"), log=c.log)
    m = dict(train=tr, eval=ev)
    write_json(out / "metrics.json", m)
    (out / "STUDENT_CARD.md").write_text(D.student_card("segmentation (DSEG)", ["m2f_vistas", "segformer_b2_city"],
                                                        m, LOCK["models"]))
    return m


DEPTH_TEACHERS = (("moge2", "envs/student/bin/python", "moge2_vitl"), ("da3", ".venv/bin/python", "da3_giant"),
                  ("depthpro2", "envs/student/bin/python", "depthpro2"))


def job_teach_depth(c):
    """One process per teacher (each in the env its code needs), then the fusion."""
    from pipeline.cuda.session.pod import distill as D
    every = 2  # 1 fps subset
    done = []
    for name, exe, key in DEPTH_TEACHERS:
        code = ("import json,sys; from pipeline.cuda.session.pod import distill as D; "
                "from pipeline.cuda.session.pod.common import read_json; "
                f"ix=read_json({str(c.P.frames / 'index.json')!r}); "
                f"print(json.dumps(D.teach_depth(ix, {str(c.P.labels / 'depth')!r}, {name!r}, {c.dev!r}, "
                f"every={every}, tiny={c.tiny!r}, lock={LOCK['models'][key]!r})))")
        try:
            c.sh([sys.executable if c.tiny else c.P.rs / exe, "-c", code], env={"HF_HUB_OFFLINE": "1"})
            done.append(name)
        except subprocess.CalledProcessError as e:
            c.log(f"teach_depth: teacher {name} failed (rc {e.returncode}); continuing with the others")
    if c.dry:
        return {}
    if not done:
        raise SystemExit("teach_depth: every teacher failed")
    st = D.fuse_all(index(c), c.P.labels / "depth", done, every=every)
    write_json(c.P.out_dir("teach_depth") / "teach_depth_stats.json", dict(teachers_ok=done, fused=st))
    return dict(teachers_ok=done, fused=st)


def job_ddepth(c):
    from pipeline.cuda.session.pod import distill as D
    out = c.P.out_dir("ddepth")
    steps = int(os.environ.get("DS_DDEPTH_STEPS", 20 if c.tiny else 6000))
    if c.dry:
        c.log(f"ddepth: DA-V2-Small <- {model_ref('dav2_small')} {steps} steps -> out/ddepth/")
        return {}
    ix = index(c)
    tr = D.train_depth(ix, c.P.labels / "depth", c.P.ckpt_dir("ddepth"), out, c.dev, steps=steps,
                       batch=2 if c.tiny else 8, tiny=c.tiny, init=model_ref("dav2_small"), log=c.log,
                       ckpt_every=10 if c.tiny else 500, stop_at=c.stop_at)
    ev = D.eval_depth(ix, c.P.labels / "depth", out, c.dev, tiny=c.tiny, base=model_ref("dav2_small"), log=c.log)
    ok = read_json(c.P.out / "teach_depth/teach_depth_stats.json", {}).get("teachers_ok", [])
    m = dict(train=tr, eval=ev, teachers=ok)
    write_json(out / "metrics.json", m)
    keys = {"moge2": "moge2_vitl", "da3": "da3_giant", "depthpro2": "depthpro2"}
    (out / "STUDENT_CARD.md").write_text(D.student_card("depth (DDEPTH)", [keys[t] for t in ok] + ["dav2_small"], m,
                                                        LOCK["models"]))
    return m


def build_root(c):
    return c.P.work / REF["name"]


def job_ref60(c):
    """pipeline.build --tier full over 60 s of the public HW4 drive, then the fixed eval protocol per window."""
    out = c.P.out_dir("ref60")
    a, b = REF["window"]
    ms = c.P.rs / "third_party/metalsplat/src"
    argv = [c.py("ref60"), "-m", "pipeline.build", c.P.data / "hf5min", "--name", REF["name"], "--tier", "full",
            "--window", a, b, "--splats", "--work", c.P.work, "--scenes", c.P.work / "scenes", "--metalsplat", ms,
            "--resume", "--min-free-gb", 10]
    if c.tiny:
        c.dry = True
    c.sh(argv, timeout=None)
    from pipeline.build.stages import splat_windows  # the builder's own window list -> work-splat/wNN
    wins = splat_windows(a, b)
    for k, (w0, w1) in enumerate(wins):
        npz = build_root(c) / ("work-splat" if len(wins) == 1 else f"work-splat/w{k:02d}") / "splats.npz"
        (out / "eval").mkdir(parents=True, exist_ok=True)
        c.sh([c.py("ref60"), "-m", "pipeline.lite.splat_eval", "--root", build_root(c), "--npz", npz,
              "--t0", w0, "--t1", w1, "--out", out / "eval" / f"splat_eval_w{k:02d}.json",
              "--label", f"ref60 w{k:02d} {w0}-{w1}", "--device", "cuda",
              *(["--sky", build_root(c) / "scene/sky.json"] if (build_root(c) / "scene/sky.json").exists() else [])],
             env={"PYTHONPATH": f"{c.P.rs}:{ms}"})
    if c.dry:
        return {}
    scene = build_root(c) / "scene"
    if scene.exists():
        shutil.copytree(scene, out / "scene", dirs_exist_ok=True, symlinks=False,
                        ignore=shutil.ignore_patterns("*.jpg", "*.mp4"))
    rec = build_root(c) / "build/receipts"
    if rec.exists():
        shutil.copytree(rec, out / "receipts", dirs_exist_ok=True)
    return dict(evals=sorted(p.name for p in (out / "eval").glob("*.json")))


def job_difix_pairs(c):
    """Fits with the Mac's lite recipe (what Difix will have to fix on the Mac), then (render, photo, reference)
    triples of held-out and training views -> pairs.json in Difix3D's training format."""
    out = c.P.out_dir("difix_pairs")
    root = build_root(c)
    ms = c.P.rs / "third_party/metalsplat/src"
    pairs_dir = c.P.work / "difix_pairs"
    lite = ["--colour", "render", "--opacity-reg", "0.01", "--ground-flat", "1", "--pose-refine", "0", "--sync", "1",
            "--sky-min-elev", "-2"]
    for a, b in PAIR_WINDOWS:
        wd = pairs_dir / f"fit-{int(a)}"
        if c.dry or c.tiny or not (wd / "splats.npz").exists():
            c.dry = c.dry or c.tiny
            c.sh([c.py("difix_pairs"), "-m", "pipeline.lite.splat_fit", "--root", root, "--t0", a, "--t1", b,
                  "--device", "cuda", "--work", wd, "--scene", wd / "scene", "--report", wd / "report", *lite],
                 env={"PYTHONPATH": f"{c.P.rs}:{ms}"})
    c.sh([c.py("difix_pairs"), "-m", "pipeline.cuda.session.pod.pairs", "--root", root, "--fits", pairs_dir,
          "--out", pairs_dir / "pairs", "--stats", out / "stats.json"], env={"PYTHONPATH": f"{c.P.rs}:{ms}"})
    return read_json(out / "stats.json", {})


def job_difix_lora(c):
    out = c.P.out_dir("difix_lora")
    steps = int(os.environ.get("DS_DIFIX_STEPS", 5000))
    src = c.P.rs / "third_party/Difix3D/src"
    ck = c.P.ckpt_dir("difix_lora")
    args = [a.replace("{steps}", str(steps)) for a in LOCK["difix_train"]["args"]]
    c.sh([c.py("difix_lora"), src / "train_difix.py", "--output_dir", ck, "--dataset_path",
          c.P.work / "difix_pairs/pairs/pairs.json", *args], cwd=src) if not c.tiny else c.log("difix_lora: tiny skip")
    c.sh([c.py("difix_lora"), "-m", "pipeline.cuda.session.pod.difix_eval", "--ckpt-dir", ck, "--pairs",
          c.P.work / "difix_pairs/pairs/pairs.json", "--out", out], cwd=c.P.rs) if not c.tiny else None
    return read_json(out / "metrics.json", {})


def job_nurec_fixer(c):
    out = c.P.out_dir("nurec_fixer")
    c.sh([c.py("nurec_fixer"), "-m", "pipeline.cuda.session.pod.probe_fixer", "--pairs",
          c.P.work / "difix_pairs/pairs/pairs.json", "--out", out, "--nurec-minutes", 20]) if not c.tiny else None
    return read_json(out / "report.json", {})


def job_package(c):
    from pipeline.cuda.session.sync import manifest
    m = manifest(c.P.out)
    return dict(files=len(m["files"]), bytes=m["total_bytes"])


JOBS = {k[4:]: v for k, v in globals().items() if k.startswith("job_")}


def run_job(jid, plan, tiny=False, dry=False):
    c = Ctx(plan, tiny=tiny, dry=dry)
    t0 = time.time()
    res = JOBS[jid](c)
    rec = dict(job=jid, seconds=round(time.time() - t0, 1), result=res, tiny=tiny, dry=dry)
    try:
        import torch
        if torch.cuda.is_available():
            rec.update(gpu=torch.cuda.get_device_name(0), peak_alloc_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
    except Exception:  # noqa: BLE001
        pass
    if not dry:
        write_json(c.P.out_dir(jid) / "receipt.json", rec)
    print(json.dumps({"receipt": "job_done", **{k: v for k, v in rec.items() if k != "result"}}), flush=True)
    return rec


# ================================================================================================ runner
def gpu_busy():
    try:
        u = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10).stdout.split()
        return any(float(x) > 5 for x in u)
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


def run_plan(plan, tiny=False, poll=5.0):
    P = Paths().mk()
    write_json(P.session / "plan.json", plan)
    (P.session / "done").unlink(missing_ok=True)
    ids = [r["id"] for r in plan["schedule"]]
    jobs = {j["id"]: j for j in plan["jobs"]}
    lane = {r["id"]: r["lane"] for r in plan["schedule"]}
    st = read_json(P.session / "status.json") or {}
    status = {i: (st.get("jobs", {}).get(i) if st.get("jobs", {}).get(i, {}).get("state") == "done" else
                  dict(state="pending")) for i in ids}
    c = Ctx(plan, tiny=tiny)
    lock = threading.Lock()
    running = {}

    def save(done=False):
        with lock:
            write_json(P.session / "status.json", dict(jobs=status, updated=time.time(), done=done,
                                                       stop_at=c.stop_at))

    def start(i):
        logf = open(P.session / f"{i}.log", "ab", buffering=0)
        argv = [c.py(i), "-m", "pipeline.cuda.session.pod.jobs", "job", i, "--plan", str(P.session / "plan.json")]
        if tiny:
            argv.append("--tiny")
        env = dict(os.environ, PYTHONPATH=str(P.rs), DS_STOP_AT=str(c.stop_at), HF_HUB_OFFLINE="1" if i not in (
            "bootstrap", "nurec_fixer") else "0", HF_HOME=str(P.rs / "third_party/hf"))
        if i == "bootstrap":
            env.pop("HF_HUB_OFFLINE")
        proc = subprocess.Popen(argv, stdout=logf, stderr=subprocess.STDOUT, cwd=P.rs, env=env, start_new_session=True)
        running[i] = (proc, time.time(), logf)
        status[i] = dict(state="running", start=time.time(), log=f"session/{i}.log")
        save()

    def finish(i, state, rc=None):
        proc, t0, logf = running.pop(i)
        logf.close()
        status[i].update(state=state, end=time.time(), rc=rc, minutes=round((time.time() - t0) / 60, 1))
        save()

    def blocked(i):
        return any(status[n]["state"] in ("failed", "timeout", "skipped") for n in jobs[i]["needs"] if n in status)

    def ready(i):
        return all(status[n]["state"] == "done" for n in jobs[i]["needs"] if n in status)

    hb_t = 0.0
    while True:
        now = time.time()
        for i, (proc, t0, logf) in list(running.items()):
            rc = proc.poll()
            box = jobs[i]["timebox_min"] * 60
            if rc is not None:
                finish(i, "done" if rc == 0 else "failed", rc)
            elif now - t0 > box or now > c.stop_at + 60:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                finish(i, "timeout", None)
        for i in ids:
            if status[i]["state"] == "pending" and blocked(i):
                status[i] = dict(state="skipped", why="a needed job did not finish")
                save()
        lanes_busy = {lane[i] for i in running}
        for i in ids:
            if status[i]["state"] != "pending" or i == "package" or not ready(i):
                continue
            L = lane[i]
            if L == "setup" and running or L != "setup" and ("setup" in lanes_busy or L in lanes_busy):
                continue
            if any(lane[k] == "setup" and status[k]["state"] == "pending" and ids.index(k) < ids.index(i)
                   for k in ids if k != "package"):
                continue  # setup jobs run in order before lane jobs that come after them
            if (P.session / f"skip-{i}").exists():  # the operator dropped it (RUNBOOK "While it runs")
                status[i] = dict(state="skipped", why="skipped by the operator")
                save()
                continue
            if now + jobs[i]["timebox_min"] * 60 > c.stop_at and jobs[i]["value"] > 0:
                status[i] = dict(state="skipped", why="would end after the session deadline")
                save()
                continue
            start(i)
            lanes_busy.add(L)
        if now - hb_t > 30:
            hb_t = now
            grew = any(now - os.path.getmtime(P.session / f"{i}.log") < 120 for i in running
                       if (P.session / f"{i}.log").exists())
            if running and (grew or (not tiny and gpu_busy())):
                beat(P)
        if not running and not any(status[i]["state"] == "pending" and ready(i) for i in ids if i != "package"):
            for i in ids:
                if i != "package" and status[i]["state"] == "pending":
                    status[i] = dict(state="skipped", why="a needed job did not finish")
            break
        time.sleep(poll)
    if "package" in status:
        start("package")
        proc = running["package"][0]
        rc = proc.wait(timeout=1800)
        finish("package", "done" if rc == 0 else "failed", rc)
    save(done=True)
    (P.session / "done").touch()
    return status


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run-plan")
    r.add_argument("plan", type=Path)
    r.add_argument("--tiny", action="store_true")
    j = sub.add_parser("job")
    j.add_argument("id", choices=sorted(JOBS))
    j.add_argument("--plan", type=Path, required=True)
    j.add_argument("--tiny", action="store_true")
    j.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    plan = json.loads(a.plan.read_text())
    if a.cmd == "run-plan":
        st = run_plan(plan, tiny=a.tiny)
        print(json.dumps({k: v["state"] for k, v in st.items()}))
    else:
        run_job(a.id, plan, tiny=a.tiny, dry=a.dry_run)


if __name__ == "__main__":
    main()
