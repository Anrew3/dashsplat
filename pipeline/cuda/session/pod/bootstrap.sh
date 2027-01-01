#!/bin/bash
# Pod setup for a session (job "bootstrap"; pod/jobs.py runs it). Idempotent: every step leaves
# $W/state/<step>.ok and is skipped on a rerun (spot restart, second attempt). All pins come from
# pipeline/cuda/session/lock.json (via lockfile.py); nothing is fetched at a floating revision.
#   bash pipeline/cuda/session/pod/bootstrap.sh <plan.json>          (on the pod, in /workspace/rs)
#   DS_DRY=1 bash .../bootstrap.sh <plan.json>                        (print the steps only; preflight runs this)
set -euo pipefail
PLAN=${1:?plan.json}
W=${DS_ROOT:-/workspace}; RS=${DS_RS:-$W/rs}
cd "$RS"
[[ -f /root/rs-ngc-paths ]] && source /root/rs-ngc-paths
export HF_HOME="$RS/third_party/hf" TORCH_HOME="$RS/third_party/torch" PIP_NO_CACHE_DIR=1 PYTHONPATH="$RS" \
       PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 MAX_JOBS=${MAX_JOBS:-4}
mkdir -p "$W/state" "$W/data" "$W/models" "$HF_HOME"
PY=${DS_PY:-python3}
L() { "$PY" -m pipeline.cuda.session.lockfile "$@"; }
read -r -a ENVS <<<"$(L needs "$PLAN" | sed -n 's/^envs //p')"
read -r -a MODELS <<<"$(L needs "$PLAN" | sed -n 's/^models //p')"
has_env() { local e; for e in "${ENVS[@]}"; do [[ $e == "$1" ]] && return 0; done; return 1; }

step() {  # step <name> <command...>
  local name=$1; shift
  if [[ -f "$W/state/$name.ok" ]]; then echo "bootstrap: skip $name (done)"; return 0; fi
  echo "bootstrap: == $name"
  if [[ -n "${DS_DRY:-}" ]]; then echo "  would run: $*"; return 0; fi
  local t0=$SECONDS
  "$@"
  touch "$W/state/$name.ok"
  echo "{\"receipt\":\"bootstrap_step\",\"step\":\"$name\",\"s\":$((SECONDS - t0))}"
}

drive_env() {  # .venv (drive / build / DA3 / gsplat 1.5.3) + envs/genfill (Difix), validated on this image
  bash pipeline/cuda/setup-drive.sh
}

student_env() {
  test -x envs/student/bin/python || python -m venv --system-site-packages envs/student
  mapfile -t req < <(L pip student)
  envs/student/bin/pip install -c envs/ngc.txt "${req[@]}"
  mapfile -t req < <(L pip student_git)
  envs/student/bin/pip install -c envs/ngc.txt "${req[@]}"
  mapfile -t req < <(L pip student_nodeps)
  envs/student/bin/pip install --no-deps "${req[@]}"
  envs/student/bin/python -c 'import transformers, peft, av, cv2, moge, depth_pro_2; print("student env", transformers.__version__)'
}

genfill_extra() {
  mapfile -t req < <(L pip genfill_extra)
  envs/genfill/bin/pip install -c envs/ngc.txt "${req[@]}"
}

fixer_env() {  # same pins as pipeline/cuda/round3_worker.sh fixer_setup (measured in ROUND3.md)
  read -r url commit <<<"$(L git fixer)"
  if ! test -d third_party/Fixer/.git; then
    git init -q third_party/Fixer; git -C third_party/Fixer fetch -q --depth 1 "$url" "$commit"
    git -C third_party/Fixer checkout -q --detach FETCH_HEAD
  fi
  test "$(git -C third_party/Fixer rev-parse HEAD)" = "$commit"
  test -x envs/fixer/bin/python || python -m venv --system-site-packages envs/fixer
  mapfile -t req < <(L pip fixer)
  envs/fixer/bin/pip install -c envs/ngc.txt "${req[@]}"
  mapfile -t req < <(L pip fixer_nodeps)
  envs/fixer/bin/pip install -c envs/ngc.txt --no-deps --no-build-isolation "${req[@]}"
}

clone_pinned() {  # clone_pinned <lock git key> <dir>
  read -r url commit <<<"$(L git "$1")"
  if ! test -d "$2/.git"; then git init -q "$2"; git -C "$2" fetch -q --depth 1 "$url" "$commit"; git -C "$2" checkout -q --detach FETCH_HEAD; fi
  test "$(git -C "$2" rev-parse HEAD)" = "$commit"
}

models() {  # pinned snapshots into the shared HF cache; refs/main -> the pinned revision (offline jobs resolve it)
  envs/student/bin/python - "${MODELS[@]}" <<'PY'
import json, sys
from pathlib import Path
from huggingface_hub import list_repo_files, snapshot_download
lock = json.loads(Path("pipeline/cuda/session/lock.json").read_text())["models"]
for key in sys.argv[1:]:
    if key in ("fixer", "instant_nurec"):   # fetched by their own job into $W/models (local_dir layout)
        continue
    m = lock[key]
    files = list_repo_files(m["repo"], revision=m["revision"])
    ign = ["*.h5", "*.msgpack", "*.onnx", "onnx/*", "*.ot", "*.mlpackage/*", "*.mlmodelc/*"]
    if any(f.endswith(".safetensors") for f in files):
        ign.append("*.bin")
    p = Path(snapshot_download(m["repo"], revision=m["revision"], ignore_patterns=ign))
    assert p.name == m["revision"], (key, p.name)
    refs = p.parent.parent / "refs"; refs.mkdir(exist_ok=True); (refs / "main").write_text(m["revision"])
    print(json.dumps({"receipt": "model", "key": key, "repo": m["repo"], "revision": m["revision"], "licence": m["licence"]}), flush=True)
PY
}

dataset() {  # public HF dataset, pinned revision, straight from Hugging Face to the pod (nothing from the Mac)
  read -r repo rev <<<"$(L dataset)"
  envs/student/bin/python - "$repo" "$rev" "$W/data/hf5min" <<'PY'
import hashlib, json, sys
from pathlib import Path
from huggingface_hub import snapshot_download
repo, rev, dst = sys.argv[1:]
snapshot_download(repo, repo_type="dataset", revision=rev, local_dir=dst,
                  allow_patterns=["videos/*", "data/*", "README.md"])
sums = {}
for p in sorted(Path(dst).rglob("*")):
    if p.is_file() and ".cache" not in p.parts:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        sums[str(p.relative_to(dst))] = h.hexdigest()
n = sum(1 for k in sums if k.endswith(".mp4"))
assert n == 30, f"expected 30 videos, got {n}"
Path(dst, "SHA256SUMS.json").write_text(json.dumps(dict(repo=repo, revision=rev, files=sums), indent=1))
print(json.dumps({"receipt": "dataset", "repo": repo, "revision": rev, "videos": n}), flush=True)
PY
}

has_env .venv && step drive_env drive_env
has_env envs/student && step student_env student_env
has_env envs/genfill && step genfill_extra genfill_extra
has_env envs/fixer && step fixer_env fixer_env
step difix3d clone_pinned difix3d third_party/Difix3D
step models models
step dataset dataset
echo '{"receipt":"bootstrap_done"}'
