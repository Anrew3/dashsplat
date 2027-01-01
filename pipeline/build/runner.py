"""Stage execution for pipeline.build: receipts, one log file, progress with ETA, nice 10 and watchdog throttling.

Receipts: <root>/build/receipts/<stage>.json = {stage, tier, inputs_hash, inputs, outputs {path: [files, bytes,
mtime]}, steps [{label, wall_s, rc}], wall_s, started, finished, status}. `inputs_hash` chains the stage's
commands, the source fingerprint, the code of the modules it calls and the previous stage's inputs_hash, so a
changed source, option or module re-runs that stage and everything after it. With --resume a stage whose receipt
has the same inputs_hash and whose outputs all exist is not run again.

Throttling: every child runs under `nice -n 10` with OMP/MKL/vecLib threads at 2, in its own process group.
The resource watchdog (~/.cache/resource-watchdog/status) is read before each stage and every 10 s while one
runs: at CRIT (or load > 20 or swap > 80 % with level WARN) the stage waits before starting, and a running child
is paused with SIGSTOP until the level is back below CRIT (SIGCONT). Ctrl-C stops the child group; nothing is
left running.
"""
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

WATCHDOG = Path("~/.cache/resource-watchdog/status").expanduser()
REPO = Path(__file__).resolve().parents[2]


def default_work():
    """$DASHSPLAT_WORK, else the nearest 'dashsplat-work' beside the checkout (also from a git worktree)."""
    if os.environ.get("DASHSPLAT_WORK"):
        return Path(os.environ["DASHSPLAT_WORK"])
    for d in REPO.parents:
        if (d / "dashsplat-work").is_dir():
            return d / "dashsplat-work"
    return REPO.parent / "dashsplat-work"


def watchdog():
    """(level, load, swap %) from the watchdog status line; ('?', 0, 0) when there is none."""
    try:
        s = WATCHDOG.read_text().split()
    except OSError:
        return "?", 0.0, 0.0
    kv = dict(x.split("=", 1) for x in s if "=" in x)
    try:
        return kv.get("level", "?"), float(kv.get("load", 0)), float(kv.get("swap", "0").rstrip("%"))
    except ValueError:
        return kv.get("level", "?"), 0.0, 0.0


def busy():
    lvl, load, swap = watchdog()
    return lvl == "CRIT", f"{lvl} load {load:.1f} swap {swap:.0f}%"


def fmt_s(s):
    if s is None:
        return "?"
    s = int(round(s))
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


def sig(path):
    """[files, bytes, latest mtime] of a file or directory tree, None if missing."""
    p = Path(path)
    if p.is_file():
        st = p.stat()
        return [1, st.st_size, int(st.st_mtime)]
    if p.is_dir():
        n = b = m = 0
        for dp, _, fs in os.walk(p):
            for f in fs:
                try:
                    st = os.stat(os.path.join(dp, f))
                except OSError:
                    continue
                n, b, m = n + 1, b + st.st_size, max(m, int(st.st_mtime))
        return [n, b, m] if n else None
    return None


def code_digest(modules):
    h = hashlib.sha256()
    for m in sorted(set(modules)):
        p = REPO / (m.replace(".", "/") + ".py")
        if not p.is_file():
            p = REPO / m.replace(".", "/") / "__main__.py"
        h.update(m.encode())
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()



def _sig(pgid, sig):
    """killpg that tolerates a group that just exited (macOS answers EPERM for a reaped/zombie group)."""
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass


class Step:
    """One command (argv list) or one in-process callable."""

    def __init__(self, label, argv=None, fn=None, env=None, module=None, retry_exit=None, fallback=None):
        self.fallback = fallback  # argv to run instead (with a warning) when this one exits non-zero
        self.label, self.argv, self.fn, self.env = label, argv, fn, env or {}
        self.module = module
        self.retry_exit = retry_exit or {}  # exit code -> argv for the retry (e.g. splat_fit guard abort: 3)

    def show(self):
        if self.fn:
            return f"(in-process) {self.label}"
        env = " ".join(f"{k}={v}" for k, v in self.env.items())
        return (env + " " if env else "") + " ".join(_q(str(a)) for a in self.argv)


def _q(a):
    return a if a and all(c.isalnum() or c in "-_=./,:+@%" for c in a) else "'" + a.replace("'", "'\\''") + "'"


class Runner:
    def __init__(self, root, tier, log_path, min_free_gb=20.0, console=True):
        self.root, self.tier = Path(root), tier
        self.receipts = self.root / "build/receipts"
        self.log_path = Path(log_path)
        self.min_free_gb = min_free_gb
        self.child = None
        self.console = console
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.logf = open(self.log_path, "a", buffering=1)

    # ------------------------------------------------------------------ logging
    def say(self, msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        if self.console:
            print(line, flush=True)
        self.logf.write(line + "\n")

    # ------------------------------------------------------------------ receipts
    def receipt(self, stage):
        p = self.receipts / f"{stage}.json"
        try:
            return json.loads(p.read_text())
        except (OSError, ValueError):
            return None

    def write_receipt(self, stage, doc):
        self.receipts.mkdir(parents=True, exist_ok=True)
        tmp = self.receipts / f".{stage}.json.tmp"
        tmp.write_text(json.dumps(doc, indent=1))
        tmp.replace(self.receipts / f"{stage}.json")

    @staticmethod
    def inputs_hash(stage, plan, chain, fingerprint):
        h = hashlib.sha256()
        h.update(json.dumps(dict(stage=stage, steps=[s.show() for s in plan.steps], key=plan.key,
                                 fingerprint=fingerprint, chain=chain), sort_keys=True).encode())
        h.update(code_digest(plan.modules).encode())
        return h.hexdigest()

    def valid(self, stage, ih, outputs):
        r = self.receipt(stage)
        if not r or r.get("status") != "done" or r.get("inputs_hash") != ih:
            return False
        return all((self.root / o).exists() for o in outputs)

    # ------------------------------------------------------------------ throttling
    def wait_quiet(self, what):
        t0, said = time.time(), False
        while True:
            crit, state = busy()
            if not crit:
                if said:
                    self.say(f"  watchdog: {state}, starting {what} after {fmt_s(time.time() - t0)}")
                return
            if not said:
                self.say(f"  watchdog CRIT ({state}): waiting before {what}")
                said = True
            time.sleep(15)

    def check_disk(self):
        free = shutil.disk_usage(self.root).free / 1e9
        if free < self.min_free_gb:
            raise SystemExit(f"only {free:.0f} GB free on the work disk (need >= {self.min_free_gb:.0f} GB): "
                             "free space or pass --min-free-gb")
        return free

    # ------------------------------------------------------------------ execution
    def run_step(self, step, stage, t_stage, est, eta_after):
        if step.fn:
            self.say(f"  {step.label}")
            t = time.time()
            step.fn(self)
            return 0, time.time() - t
        env = dict(os.environ)
        env.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", VECLIB_MAXIMUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                   PYTHONUNBUFFERED="1", PYTHONPATH=os.pathsep.join([str(REPO)] + [p for p in env.get(
                       "PYTHONPATH", "").split(os.pathsep) if p]))
        if self.tier == "lite":   # lite reuses the cached model weights; never download on this machine
            env.setdefault("HF_HUB_OFFLINE", "1")
            env.setdefault("TRANSFORMERS_OFFLINE", "1")
        env.update(step.env)
        argv = list(step.argv)
        attempt = 0
        t = time.time()
        while True:
            self.say(f"  $ {Step(step.label, argv, env=step.env).show()}")
            self.logf.write(f"--- {stage}: {step.label} (attempt {attempt + 1})\n")
            rc = self._spawn(argv, env, stage, t_stage, est, eta_after)
            if rc in step.retry_exit and attempt < 6:
                attempt += 1
                self.say(f"  {step.label} stopped by its own resource guard (exit {rc}); resuming when quiet")
                self.wait_quiet(step.label)
                time.sleep(30)
                argv = list(step.retry_exit[rc])
                continue
            if rc and step.fallback and argv != list(step.fallback):
                self.say(f"  WARNING: {step.label} failed (exit {rc}); falling back")
                argv = list(step.fallback)
                continue
            return rc, time.time() - t

    def _spawn(self, argv, env, stage, t_stage, est, eta_after):
        def lower():
            os.nice(10)
        self.child = subprocess.Popen(argv, cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      stdin=subprocess.DEVNULL, start_new_session=True, preexec_fn=lower,
                                      bufsize=1, text=True, errors="replace")
        import threading
        last = [""]

        def pump():
            for line in self.child.stdout:
                self.logf.write(line)
                s = line.strip()
                if s and "objc[" not in s and "One of the duplicates" not in s:
                    last[0] = s
        th = threading.Thread(target=pump, daemon=True)
        th.start()
        paused, tick = False, 0
        next_beat = time.time() + 30
        try:
            while self.child.poll() is None:
                time.sleep(1)
                tick += 1
                if tick % 10 == 0:
                    crit, state = busy()
                    if crit and not paused:
                        _sig(self.child.pid, signal.SIGSTOP)
                        paused = True
                        self.say(f"  paused {stage} (watchdog {state})")
                    elif paused and not crit:
                        _sig(self.child.pid, signal.SIGCONT)
                        paused = False
                        self.say(f"  resumed {stage} (watchdog {state})")
                if time.time() >= next_beat:
                    el = time.time() - t_stage
                    left = max(0.0, (est or 0) - el)
                    self.say(f"  [{stage}] {fmt_s(el)} / ~{fmt_s(est)}  total ETA {fmt_s(left + eta_after)}"
                             f"{'  PAUSED' if paused else ''}  | {last[0][:110]}")
                    next_beat = time.time() + 60
        except KeyboardInterrupt:
            self.stop_child()
            raise
        finally:
            if paused and self.child.poll() is None:
                _sig(self.child.pid, signal.SIGCONT)
        th.join(timeout=5)
        rc = self.child.returncode
        self.child = None
        return rc

    def stop_child(self):
        c = self.child
        if c and c.poll() is None:
            try:
                os.killpg(c.pid, signal.SIGCONT)
                os.killpg(c.pid, signal.SIGTERM)
                c.wait(timeout=20)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(c.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        self.child = None
