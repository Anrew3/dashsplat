"""Controller for one RunPod session (runs on the Mac). DRY RUN unless --live; --live spends the owner's money.

    python -m pipeline.cuda.session.session preflight             # CPU-only checks (no network, no key needed)
    python -m pipeline.cuda.session.session up                    # dry run: plan, pod spec, every command
    DASHSPLAT_SPEND_OK=15 python -m pipeline.cuda.session.session up --live --cap 15    # the real thing
    python -m pipeline.cuda.session.session watch --live --sess <dir>   # re-attach (another terminal / after a crash)
    python -m pipeline.cuda.session.session sync  --live --sess <dir>   # pull finished results now
    python -m pipeline.cuda.session.session down  --live --sess <dir>   # terminate now (pulls first unless --no-sync)
    python -m pipeline.cuda.session.session status --live --sess <dir>

--live needs all of: the API key (env RUNPOD_API_KEY or Keychain service 'dashsplat-runpod', apikey.py), and
DASHSPLAT_SPEND_OK set to the same $ cap as --cap (the owner's explicit go for this amount). Agents never set it.

`up --live`: refuses if any pod is already running (pass --allow-other-pods to override) or the pod's price is above
the plan's max rate; starts the controller guard (guard.py) BEFORE creating the pod; creates one pod (pod volume,
no network volume) whose start command is pod/selfguard.sh; waits for SSH; uploads the source bundle (sync.py,
privacy-checked) and the plan; starts pod/jobs.py run-plan under nohup; then watches (the same as `watch`):
polls status every 60 s, pulls each finished job's results (checksummed), and on completion pulls everything and
terminates the pod. Ctrl-C detaches (the guards keep running and end the pod on their own conditions).
Session files: <work>/gpu-session/<id>/ (mode 700): plan.json, pod.json, guard.*, progress.json, results/.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipeline.cuda.session import plan as planmod  # noqa: E402
from pipeline.cuda.session import sync  # noqa: E402
from pipeline.cuda.session.apikey import NoKey, assert_not_in_argv, child_env_without_key, get_api_key  # noqa: E402
from pipeline.cuda.session.runpod_api import FakeTransport, RunPod, cost_per_hr, ssh_endpoint  # noqa: E402

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("DASHSPLAT_WORK") or (Path.home() / "orca/dashsplat-work"
                                                   if (Path.home() / "orca/dashsplat-work").exists()
                                                   else HERE.parents[3] / "dashsplat-work"))
POLL_S = 60
PULL_EVERY_S = 20 * 60


class Ctl:
    def __init__(self, a, sess_dir=None):
        self.a, self.live = a, a.live
        self.key = None
        if self.live:
            cap_ok = os.environ.get("DASHSPLAT_SPEND_OK")
            if cap_ok is None or abs(float(cap_ok) - a.cap) > 1e-9:
                raise SystemExit("--live needs DASHSPLAT_SPEND_OK equal to --cap (the owner's go for this amount)")
            try:
                self.key, src = get_api_key()
            except NoKey as e:
                raise SystemExit(str(e)) from None
            self.say(f"API key loaded from the {src} (not printed, not written)")
            self.api = RunPod(self.key)
        else:
            self.api = RunPod("dry-run-no-key", transport=FakeTransport())
        self.sess = Path(sess_dir) if sess_dir else WORK / "gpu-session" / time.strftime("%Y%m%d-%H%M%S")
        self.ssh_key = Path(os.environ.get("RS_SSH_KEY", "~/.ssh/id_ed25519")).expanduser()

    def say(self, m):
        print(("" if self.live else "[dry] ") + str(m), flush=True)

    # ---- processes (the key is never in argv; children get an env without it)
    def run(self, argv, **kw):
        assert_not_in_argv(argv, self.key)
        if not self.live:
            self.say("$ " + " ".join(shlex.quote(str(x)) for x in argv))
            return subprocess.CompletedProcess(argv, 0, b"", b"")
        return subprocess.run(argv, env=child_env_without_key(), **kw)

    def ssh(self, ip="POD_IP", port="POD_PORT"):
        return ["ssh", "-i", str(self.ssh_key), "-p", str(port), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
                "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={self.sess / 'known_hosts'}",
                "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=4", "-o", "ConnectTimeout=8",
                f"root@{ip}"]

    def write(self, name, obj):
        if self.live:
            p = self.sess / name
            p.write_text(json.dumps(obj, indent=1))
        else:
            self.say(f"write {self.sess / name}: {json.dumps(obj)[:300]}")

    def read(self, name, default=None):
        try:
            return json.loads((self.sess / name).read_text())
        except (OSError, ValueError):
            return default

    def alive(self):
        if self.live:
            (self.sess / "controller.alive").touch()

    def progress(self, **kw):
        p = self.read("progress.json", {}) or {}
        p.update(kw)
        self.write("progress.json", p)


def make_plan(a):
    sess = planmod.session_from_args(a)
    skip = [s for s in (a.skip or "").split(",") if s]
    return sess, planmod.build(sess, only=a.only.split(",") if a.only else None, skip=skip)


def cmd_up(a):
    c = Ctl(a)
    sess, plan = make_plan(a)
    print(planmod.show(plan))
    if plan["usd"] > a.cap:
        raise SystemExit("plan exceeds the cap")
    if c.live:
        c.sess.mkdir(parents=True, exist_ok=False, mode=0o700)
    c.write("plan.json", plan)
    if not c.ssh_key.with_suffix(".pub").exists() and c.live:
        raise SystemExit(f"no SSH public key at {c.ssh_key}.pub (set RS_SSH_KEY)")
    pub = c.ssh_key.with_suffix(".pub").read_text().strip() if c.ssh_key.with_suffix(".pub").exists() else "ssh-ed25519 AAAA... (dry)"
    # 1. account state
    pods = c.api.list_pods()
    running = [p for p in pods if str(p.get("desiredStatus", "RUNNING")).upper() == "RUNNING"]
    if running and not a.allow_other_pods:
        raise SystemExit(f"{len(running)} pod(s) already running on the account; refusing (--allow-other-pods)")
    try:
        bal = c.api.balance()[0] if c.live else None
    except Exception as e:  # noqa: BLE001
        bal = None
        c.say(f"balance unavailable ({type(e).__name__}); the guard uses rate x time only")
    if bal is not None and bal < a.cap:
        c.say(f"note: balance ${bal:.2f} is below the session cap ${a.cap:.2f}; the account limit stops first")
    # 2. guard first
    g = sess.guard
    created = time.time()
    c.write("guard.json", dict(created=created, rate=sess.rate, cap=g.cap_usd, max_hours=g.max_hours,
                               reserve_min=g.reserve_min, idle_min=g.idle_min, boot_deadline_min=g.boot_deadline_min,
                               grace_min=g.finish_grace_min, start_balance=bal))
    c.alive()
    if c.live:
        log = open(c.sess / "guard.out", "a")
        gp = subprocess.Popen([sys.executable, "-m", "pipeline.cuda.session.guard", str(c.sess)], stdin=subprocess.PIPE,
                              stdout=log, stderr=log, start_new_session=True, cwd=str(HERE.parents[2]),
                              env=dict(child_env_without_key(), PYTHONPATH=str(HERE.parents[2])), text=True)
        gp.stdin.write(c.key + "\n")
        gp.stdin.close()
        c.write("guard.pid.json", dict(pid=gp.pid))
    else:
        c.say("start guard: python -m pipeline.cuda.session.guard <sess>  (API key on stdin)")
    # 3. the pod
    name = "dashsplat-" + uuid.uuid4().hex[:10]
    spec = planmod.pod_spec(sess, name, pub, (HERE / "pod/selfguard.sh").read_text())
    shown = dict(spec, env=dict(spec["env"], PUBLIC_KEY=spec["env"]["PUBLIC_KEY"][:24] + "..."),
                 dockerStartCmd=["/bin/bash", "-c", "<pod/selfguard.sh>"])
    c.say("create pod: " + json.dumps(shown))
    if not c.live:
        _dry_rest(c, plan)
        return
    pod = c.api.create_pod(spec)
    rate = cost_per_hr(pod) + (sess.container_gb + sess.volume_gb) * planmod.VOLUME_RATE
    c.write("pod.json", dict(id=pod["id"], name=name, costPerHr=cost_per_hr(pod), rate=rate, created=created,
                             fields=sorted(pod)))
    c.progress(rate=rate)
    c.say(f"created pod {pod['id']} at ${rate:.3f}/h incl. disk (response fields: {sorted(pod)})")
    if rate > g.max_rate:
        c.api.terminate_pod(pod["id"])
        raise SystemExit(f"pod rate ${rate:.3f}/h above max ${g.max_rate}/h: terminated")
    # 4. SSH
    ep, t_end = None, time.time() + g.boot_deadline_min * 60
    while time.time() < t_end:
        c.alive()
        ep = ssh_endpoint(c.api.get_pod(pod["id"]))
        if ep and c.run(c.ssh(*ep) + ["true"], stderr=subprocess.DEVNULL).returncode == 0:
            break
        ep = None
        time.sleep(10)
    if not ep:
        c.api.terminate_pod(pod["id"])
        raise SystemExit("SSH never came up: terminated")
    c.write("ssh.json", dict(ip=ep[0], port=ep[1]))
    c.progress(ssh_up_at=time.time(), last_poll_ok=time.time())
    # 5. code + plan up (source only; privacy-checked twice)
    bundle = c.sess / "code.tar.gz"
    info = sync.code_bundle(bundle, extra=[("plan.json", json.dumps(plan).encode())])
    sync.audit_bundle(bundle)
    c.say(f"bundle: {info['files']} files, {info['bytes'] / 1e6:.1f} MB; skipped {info['skipped']}")
    with open(bundle, "rb") as f:
        c.run(c.ssh(*ep) + ["mkdir -p /workspace/rs /workspace/session && tar xzf - -C /workspace/rs && "
                            "mv /workspace/rs/plan.json /workspace/session/plan.json"], stdin=f, check=True,
              timeout=600)
    c.run(c.ssh(*ep) + ["cd /workspace/rs && (nohup python3 -m pipeline.cuda.session.pod.jobs run-plan "
                        "/workspace/session/plan.json >/workspace/session/runner.log 2>&1 &) && echo started"],
          check=True, timeout=60)
    c.say("runner started on the pod; watching (Ctrl-C detaches; guards stay on)")
    watch(c)


def _dry_rest(c, plan):
    s = c.ssh()
    c.run(s + ["true"])
    c.say("bundle: git-tracked source only (sync.code_bundle + audit_bundle); plan.json added")
    c.run(s + ["mkdir -p /workspace/rs /workspace/session && tar xzf - -C /workspace/rs && mv ... plan.json"])
    c.run(s + ["cd /workspace/rs && nohup python3 -m pipeline.cuda.session.pod.jobs run-plan "
               "/workspace/session/plan.json &"])
    c.say("watch: every 60 s cat /workspace/session/status.json + heartbeat age; pull finished jobs "
          "(sync.pull: tar over SSH, MANIFEST sha256, extension/size allow-list); on done: final pull, terminate, "
          "verify the pod list is empty")


def poll(c, ep):
    r = c.run(c.ssh(*ep) + ["cat /workspace/session/status.json 2>/dev/null || echo '{}'; echo; "
                            "echo $(( $(date +%s) - $(stat -c %Y /workspace/session/heartbeat 2>/dev/null || "
                            "date +%s) ))"], capture_output=True, timeout=60)
    if r.returncode != 0:
        return None, None
    lines = r.stdout.decode().strip().splitlines()
    try:
        return json.loads("\n".join(lines[:-1]) or "{}"), float(lines[-1])
    except ValueError:
        return None, None


def pull(c, ep, jobs=None):
    rep = sync.pull(c.ssh(*ep), c.sess / "results", jobs=jobs)
    c.say(f"pulled {rep['files']} files" + (f"; PROBLEMS {rep['problems'][:5]}" if rep["problems"] else ""))
    return rep


def watch(c):
    pod = c.read("pod.json")
    ep = tuple(c.read("ssh.json", {}).values()) or None
    if not pod or not ep:
        raise SystemExit("no pod/ssh in the session folder")
    seen, last_pull = {}, time.time()
    try:
        while True:
            c.alive()
            st, hb_age = poll(c, ep)
            if st is not None:
                c.progress(last_poll_ok=time.time(), heartbeat_age_s=hb_age)
                jobs = st.get("jobs", {})
                changed = [j for j, v in jobs.items() if seen.get(j) != v.get("state")]
                for j in changed:
                    c.say(f"{time.strftime('%H:%M')} {j}: {jobs[j].get('state')} {jobs[j].get('minutes', '')}")
                    seen[j] = jobs[j].get("state")
                newly_done = [j for j in changed if jobs[j].get("state") == "done"]
                if newly_done or time.time() - last_pull > PULL_EVERY_S:
                    try:
                        pull(c, ep, [j for j, v in jobs.items() if v.get("state") == "done"])
                    except Exception as e:  # noqa: BLE001 — a failed pull is retried at the end
                        c.say(f"pull failed ({type(e).__name__}); will retry")
                    last_pull = time.time()
                if st.get("done"):
                    c.progress(done_at=time.time())
                    c.say("plan finished: final pull, then terminate")
                    pull(c, ep)
                    down(c, sync_first=False)
                    return
            g = c.read("guard.result.json")
            if g:
                c.say(f"guard ended the pod: {g['action']}: {g['reason']}")
                return
            time.sleep(POLL_S)
    except KeyboardInterrupt:
        c.say("detached; the guards keep running. Re-attach: session watch --live --sess " + str(c.sess))


def down(c, sync_first=True):
    pod = c.read("pod.json")
    if not pod:
        raise SystemExit("no pod.json")
    ep = tuple(c.read("ssh.json", {}).values()) or None
    if sync_first and ep:
        try:
            pull(c, ep)
        except Exception as e:  # noqa: BLE001
            c.say(f"pull before terminate failed ({type(e).__name__}); terminating anyway")
    (c.sess / "guard.stop").touch()
    for _ in range(6):
        try:
            c.api.terminate_pod(pod["id"])
            break
        except Exception as e:  # noqa: BLE001
            c.say(f"terminate failed ({type(e).__name__}); retrying")
            time.sleep(10)
    left = [p for p in c.api.list_pods() if p.get("id") == pod["id"]]
    el = time.time() - pod["created"]
    summary = dict(pod=pod["id"], terminated=not left, hours=round(el / 3600, 3),
                   usd_upper=round(pod["rate"] * el / 3600, 3))
    c.write("summary.json", summary)
    c.say(f"terminated: {summary}")


def cmd_watch(a):
    watch(Ctl(a, a.sess))


def cmd_sync(a):
    c = Ctl(a, a.sess)
    pull(c, tuple(c.read("ssh.json").values()))


def cmd_down(a):
    down(Ctl(a, a.sess), sync_first=not a.no_sync)


def cmd_status(a):
    c = Ctl(a, a.sess)
    st, hb = poll(c, tuple(c.read("ssh.json").values()))
    print(json.dumps(dict(status=st, heartbeat_age_s=hb, guard=c.read("guard.result.json"),
                          pods=[dict(id=p.get("id"), status=p.get("desiredStatus")) for p in c.api.list_pods()]),
                     indent=1))


def cmd_preflight(a):
    from pipeline.cuda.session import preflight
    sys.exit(preflight.main([]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("up", cmd_up), ("watch", cmd_watch), ("sync", cmd_sync), ("down", cmd_down),
                     ("status", cmd_status), ("preflight", cmd_preflight)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--live", action="store_true", help="really call RunPod (spends money)")
        planmod.add_args(p)
        p.add_argument("--sess", type=Path, help="session folder (watch / sync / down / status)")
        p.add_argument("--allow-other-pods", action="store_true")
        p.add_argument("--no-sync", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd in ("watch", "sync", "down", "status") and not a.sess:
        ap.error("--sess <session folder> is required")
    a.fn(a)


if __name__ == "__main__":
    main()
