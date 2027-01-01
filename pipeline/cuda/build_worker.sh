#!/bin/bash
# In-pod worker for RS_PROFILE=build (pipeline/cuda/run_pod.py): finish a `python -m pipeline.build --tier full`
# whose CPU stages ran on the Mac. Input (streamed by run_pod.py) lands in /root/rs/build-input/: the build root
# <name>/ (receipts, frames, rig, poses) and the source footage; build-input/<name>/build/pod-args.json holds the
# pipeline.build arguments with pod paths. Output: bench/results/scene-<name>.tar (the published scene folder).
set -euo pipefail
source /root/rs-ngc-paths
cd "$RS"; export RS_INSTALL="$PWD" HF_HOME="$PWD/third_party/hf" TORCH_HOME="$PWD/third_party/torch" PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MAX_JOBS=3
mkdir -p bench/results
args=$(ls build-input/*/build/pod-args.json | head -1)
name=$(basename "$(dirname "$(dirname "$args")")")
echo '{"receipt":"build_start","name":"'"$name"'"}'
if [[ ! -f bench/results/setup.ok ]]; then
  if bash pipeline/cuda/setup-drive.sh >bench/results/setup.log 2>&1; then touch bench/results/setup.ok; else tail -45 bench/results/setup.log >&2; echo '{"receipt":"setup_failed"}'; exit 1; fi
fi
.venv/bin/python - "$args" <<'PY'
import json, subprocess, sys
argv = json.load(open(sys.argv[1]))
sys.exit(subprocess.call([".venv/bin/python", "-m", "pipeline.build", *argv]))
PY
cp "build-input/$name/build/build.log" bench/results/build.log
tar cf "bench/results/scene-$name.tar" -C "build-input/$name" scene build/receipts
echo '{"receipt":"build_done","name":"'"$name"'"}'
