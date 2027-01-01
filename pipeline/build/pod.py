"""The RunPod command for the full tier's GPU stages. pipeline.build never starts a pod: renting costs the owner
money, so this only prints (and, outside --dry-run, writes the pod's argument file next to the receipts).

The pod (pipeline/cuda/run_pod.py, RS_PROFILE=build) gets the source tree (git archive) as profile.tar and, as
its private input stream, this build root plus the source footage under build-input/. pipeline/cuda/build_worker.sh
runs setup-drive.sh and then `python -m pipeline.build ... --tier full --resume`, so the stages that already
ran here are cache hits (receipt hashes are path independent) and only the GPU stages and what follows run there.
"""
import json
import shlex
import sys
from pathlib import Path

from pipeline.build.runner import REPO

GPU = "NVIDIA L40S"          # pipeline/cuda/README.md and SPLAT.md measured / planned on L40S (48 GB)
RATE_CAP = 1.2               # $/h incl. disk; L40S secure measured $1.112/h


def pod_args(ctx, argv_extra):
    """pipeline.build arguments with the paths the pod sees."""
    s = ctx.src
    # hf: the public dataset goes along (instances reads every native frame); other sources resume from the
    # build root's build/source.json: the original videos are not sent, only what ingest extracted
    src = [f"build-input/src/{s.root.name}"] if s.kind == "hf" else [f"build-input/{ctx.name}"]
    a = [*src, "--name", ctx.name, "--tier", "full", "--root", f"build-input/{ctx.name}",
         "--scenes", "build-input/scenes", "--resume", *argv_extra]
    if ctx.window:
        a += ["--window", str(ctx.window[0]), str(ctx.window[1])]
    if ctx.rig:
        a += ["--rig", f"build-input/{ctx.name}/calib/rig.json"]
    return a


def command(ctx, gpu_stages, argv_extra=()):
    s = ctx.src
    job = ctx.root / "build/pod-job"
    work, name = ctx.root.parent, ctx.root.name
    parts, subst = [f"-C {shlex.quote(str(work))} {shlex.quote(name)}"], [f"-s ,^{name},build-input/{name},"]
    srcs = [s.root] if s.kind == "hf" else []
    for p in srcs:
        parts.append(f"-C {shlex.quote(str(p.parent))} {shlex.quote(p.name)}")
        subst.append(f"-s ,^{p.name},build-input/src/{p.name},")
    # bsdtar (macOS) -s: the first matching substitution renames each member
    stream = "tar cf - " + " ".join(shlex.quote(x) for x in subst) + " " + " ".join(parts)
    lines = [
        f"# Full tier: {', '.join(gpu_stages)} need an NVIDIA GPU (CUDA); this Mac has none.",
        "# Renting a pod costs money: the owner approves before this is run. pipeline.build did NOT start one.",
        f"# Expected: {gpu_estimate(ctx)}",
        *([] if s.kind == "hf" else [
            "# PRIVACY: this sends the frames extracted from your footage (not the original files) to the rented "
            "machine; results come back and the pod is deleted."]),
        f"mkdir -p {shlex.quote(str(job))}",
        f"git -C {shlex.quote(str(REPO))} archive --format=tar -o {shlex.quote(str(job))}/profile.tar HEAD",
        f"RS_PROFILE=build RS_JOB_DIR={shlex.quote(str(job))} GPU={shlex.quote(GPU)} CLOUD=SECURE "
        f"RS_MAX_GPU_RATE={RATE_CAP} RS_CONTAINER_GB=120 RS_STUDIO_SSH='sh -c' \\\n"
        f"  RS_STUDIO_STREAM={shlex.quote(stream)} \\\n"
        f"  {shlex.quote(sys.executable)} {shlex.quote(str(REPO / 'pipeline/cuda/run_pod.py'))}",
        "# afterwards: the scene comes back in the results archive",
        f"tar xzf {shlex.quote(str(job))}/rs-build-*-results.tar.gz -C {shlex.quote(str(job))} && "
        f"tar xf {shlex.quote(str(job))}/results/scene-{name}.tar -C {shlex.quote(str(ctx.root))}",
        f"# pod-side arguments ({ctx.root / 'build/pod-args.json'}): " + " ".join(map(shlex.quote,
                                                                                     pod_args(ctx, argv_extra))),
    ]
    return "\n".join(lines)


def write_args(ctx, argv_extra=()):
    p = ctx.root / "build/pod-args.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(pod_args(ctx, list(argv_extra))))
    return p


def gpu_estimate(ctx):
    """Planning numbers from pipeline/lite/SPLAT.md (GPU plan) and pipeline/cuda/README.md, not measurements."""
    sec = ctx.seconds()
    hours = 0.25 + sec * (12 + 2.5 * 15 / 6 + 1) / 3600   # setup + splats 12 s/s + depth + masks
    return (f"about {hours:.1f} GPU-h on an {GPU} for {sec:.0f} s of driving "
            f"(~${hours * 1.11:.2f} at $1.11/h; SPLAT.md: $5-14 for the splats of a 5-minute drive)")
