"""Controller-side guard: a detached process on the Mac that terminates the pod on any stop condition.

Started by session.py *before* the pod is created (so a crash between create and the first poll is covered). It
gets the API key on stdin (never argv, never a file) and the pod id through a file it waits for. It is independent
of the pod's own pod/selfguard.sh: either one alone ends the bill.

Stop conditions (decide() below, unit-tested):
  wall clock       elapsed since create >= max_hours                                      -> terminate
  cap              max(rate x elapsed, measured balance drop) + reserve >= cap               -> terminate
  boot             no SSH within boot_deadline_min                                         -> terminate
  idle             pod reports no progress (heartbeat age) for idle_min                    -> terminate
  finished/failed  plan done or failed, and finish_grace_min passed (sync had its chance)  -> terminate
  controller gone  session.py's alive-file not touched for 10 min                          -> terminate
  unreachable      no successful status poll for idle_min + 5 min (pod may hold results)   -> STOP (keeps the volume;
                   `session.py down --live` terminates it after a manual sync)
"""
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

CONTROLLER_TIMEOUT_S = 600


@dataclass
class State:
    created: float            # epoch seconds of the create call
    rate: float               # $/h, from the create response (GPU + disk)
    cap: float
    max_hours: float
    reserve_min: float
    idle_min: float
    boot_deadline_min: float
    grace_min: float
    start_balance: float = None
    balance: float = None
    ssh_up_at: float = None
    last_poll_ok: float = None
    heartbeat_age_s: float = None   # from the pod: seconds since its runner last saw progress
    done_at: float = None           # plan finished or failed (pod status)
    controller_alive_at: float = None


def projected_usd(s, now):
    by_rate = s.rate * max(0.0, now - s.created) / 3600
    by_balance = (s.start_balance - s.balance) if (s.start_balance is not None and s.balance is not None) else 0.0
    return max(by_rate, by_balance)


def decide(s, now):
    """-> (action, reason) with action in {None, 'terminate', 'stop'}."""
    el = now - s.created
    if el >= s.max_hours * 3600:
        return "terminate", f"wall clock {el / 3600:.2f} h >= {s.max_hours} h"
    spend = projected_usd(s, now) + s.rate * s.reserve_min / 60
    if spend >= s.cap:
        return "terminate", f"cap: projected ${spend:.2f} (incl. {s.reserve_min:.0f} min reserve) >= ${s.cap:.2f}"
    if s.ssh_up_at is None:
        if el >= s.boot_deadline_min * 60:
            return "terminate", f"no SSH after {el / 60:.0f} min (boot deadline)"
        return None, ""
    if s.done_at is not None and now - s.done_at >= s.grace_min * 60:
        return "terminate", "plan finished; grace for the final sync is over"
    if s.controller_alive_at is not None and now - s.controller_alive_at >= CONTROLLER_TIMEOUT_S:
        return "terminate", f"controller silent for {(now - s.controller_alive_at) / 60:.0f} min"
    if s.heartbeat_age_s is not None and s.heartbeat_age_s >= s.idle_min * 60 and s.done_at is None:
        return "terminate", f"idle: no progress for {s.heartbeat_age_s / 60:.0f} min"
    last = s.last_poll_ok or s.ssh_up_at
    if now - last >= (s.idle_min + 5) * 60:
        return "stop", f"pod unreachable for {(now - last) / 60:.0f} min (stopped, volume kept for a manual sync)"
    return None, ""


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return default


def run(sess_dir, api, poll_s=20, clock=time.time, sleep=time.sleep, log=print):
    """Main loop. sess_dir holds: guard.json (State fields), pod.json (id; written once created), progress.json
    (written by session.py after each poll), controller.alive (mtime), guard.stop (session.py asks to end)."""
    d = Path(sess_dir)
    cfg = read_json(d / "guard.json")
    s = State(**cfg)
    pod_id = None
    while True:
        now = clock()
        if pod_id is None:
            pod = read_json(d / "pod.json")
            pod_id = pod and pod.get("id")
            if pod_id is None and now - s.created > 600:
                log("guard: no pod was created; exiting")
                return "no pod"
        prog = read_json(d / "progress.json", {})
        for k in ("ssh_up_at", "last_poll_ok", "heartbeat_age_s", "done_at", "start_balance", "rate"):
            if prog.get(k) is not None:
                setattr(s, k, prog[k])
        try:
            s.controller_alive_at = (d / "controller.alive").stat().st_mtime
        except OSError:
            pass
        if s.start_balance is not None and pod_id:
            try:
                s.balance = api.balance()[0]
            except Exception as e:  # noqa: BLE001  (the rate-based projection still holds)
                log(f"guard: balance unknown ({type(e).__name__})")
        action, why = decide(s, now)
        if (d / "guard.stop").exists():
            action, why = "terminate", "session asked to end"
        if action and pod_id:
            log(f"guard: {action}: {why}")
            for attempt in range(8):
                try:
                    (api.stop_pod if action == "stop" else api.terminate_pod)(pod_id)
                    break
                except Exception as e:  # noqa: BLE001
                    log(f"guard: {action} attempt {attempt + 1} failed: {type(e).__name__}")
                    sleep(10)
            (d / "guard.result.json").write_text(json.dumps(dict(action=action, reason=why, at=now, pod=pod_id,
                                                                  projected_usd=round(projected_usd(s, now), 3))))
            return why
        if action and not pod_id:
            log(f"guard: {why} (no pod yet)")
        sleep(poll_s)


def main():
    """python -m pipeline.cuda.session.guard <sess_dir>   (API key on stdin, one line)"""
    from pipeline.cuda.session.runpod_api import RunPod
    key = sys.stdin.readline().strip()
    sys.stdin.close()
    sess = Path(sys.argv[1])
    log_f = open(sess / "guard.log", "a", buffering=1)

    def log(m):
        log_f.write(time.strftime("%H:%M:%S ") + str(m) + "\n")
    api = RunPod(key)
    try:
        log(f"guard: {run(sess, api, log=log)}")
    except Exception as e:  # noqa: BLE001 — last resort: terminate whatever pod we know about
        log(f"guard crashed ({type(e).__name__}: {api.redact(e)}); terminating")
        pod = read_json(sess / "pod.json")
        if pod and pod.get("id"):
            for _ in range(5):
                try:
                    api.terminate_pod(pod["id"])
                    break
                except Exception:  # noqa: BLE001
                    time.sleep(10)


if __name__ == "__main__":
    os.nice(5)
    main()
