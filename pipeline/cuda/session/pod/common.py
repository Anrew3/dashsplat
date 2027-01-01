"""Pod-side paths, checkpoints and the heartbeat. Root is $DS_ROOT (default /workspace, the pod volume, which
survives a spot stop); tests point it at a temp dir."""
import json
import os
import random
import time
from pathlib import Path


class Paths:
    def __init__(self, root=None):
        self.root = Path(root or os.environ.get("DS_ROOT", "/workspace"))
        self.rs = Path(os.environ.get("DS_RS", self.root / "rs"))
        self.data = self.root / "data"
        self.frames = self.root / "frames"
        self.labels = self.root / "labels"
        self.ckpt = self.root / "ckpt"
        self.out = self.root / "out"
        self.state = self.root / "state"
        self.session = self.root / "session"
        self.work = self.root / "work"
        self.hf = self.root / "hf"

    def mk(self):
        for p in (self.data, self.frames, self.labels, self.ckpt, self.out, self.state, self.session, self.work):
            p.mkdir(parents=True, exist_ok=True)
        return self

    def out_dir(self, job):
        d = self.out / job
        d.mkdir(parents=True, exist_ok=True)
        return d

    def ckpt_dir(self, job):
        d = self.ckpt / job
        d.mkdir(parents=True, exist_ok=True)
        return d


def beat(paths):
    """Progress signal for pod/selfguard.sh and the controller guard."""
    p = paths.session / "heartbeat"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.touch()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def save_ckpt(path, torch, **state):
    """Atomic: a kill during the write leaves the previous checkpoint intact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state["rng"] = dict(py=random.getstate(), torch=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    state["saved_at"] = time.time()
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_ckpt(path, torch):
    path = Path(path)
    if not path.exists():
        return None
    st = torch.load(path, map_location="cpu", weights_only=False)
    rng = st.get("rng") or {}
    if rng.get("py") is not None:
        random.setstate(rng["py"])
    if rng.get("torch") is not None:
        torch.set_rng_state(rng["torch"])
    if rng.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
    return st


class Every:
    """Run a callback at most every `s` seconds (checkpoints, heartbeats)."""

    def __init__(self, s):
        self.s, self.t = s, time.monotonic()

    def __call__(self):
        if time.monotonic() - self.t >= self.s:
            self.t = time.monotonic()
            return True
        return False
