"""One-command builder: footage in, viewer scene out.

    python -m pipeline.build <clips...> --name <scene> [--tier lite|full] [--window t0 t1] [--stages a,b,...]
                             [--resume] [--dry-run] [--cams front=FILE,...] [--rig calib/rig.json] [--splats]

<clips> is a TeslaCam folder (or files), a folder of Tesla-app MP4 exports, or the Hugging Face dataset folder.
Outputs go to <work>/<name>/ (the $RS layout every stage reads and writes; default work dir
../dashsplat-work, or $DASHSPLAT_WORK) and the viewer scene is linked as <scenes>/<name> (default
<work>/scenes), with <scenes>/index.json updated. One log: <work>/<name>/build/build.log.
See docs/BUILD.md.
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.build import pod, sources  # noqa: E402
from pipeline.build.runner import REPO, Runner, default_work, fmt_s, watchdog  # noqa: E402
from pipeline.build.stages import NAMES, STAGES, Ctx  # noqa: E402


def have_cuda():
    return sys.platform.startswith("linux") and shutil.which("nvidia-smi") is not None


def parse(argv):
    ap = argparse.ArgumentParser(prog="python -m pipeline.build", description=__doc__.split("\n")[0])
    ap.add_argument("clips", nargs="+", type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tier", choices=["lite", "full"], default="lite")
    ap.add_argument("--window", nargs=2, type=float, metavar=("T0", "T1"), help="seconds on the drive clock")
    ap.add_argument("--stages", default=None, help=f"comma list of stages to run (of {','.join(NAMES)})")
    ap.add_argument("--resume", action="store_true", help="skip stages whose receipt matches (same inputs)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and commands, run nothing")
    ap.add_argument("--cams", default=None, help="app exports: camera map front=FILE,back=FILE,... (overrides "
                                                 "the image-cue identification)")
    ap.add_argument("--group", default=None, help="TeslaCam without SEI: the one recording to use")
    ap.add_argument("--rig", type=Path, default=None, help="calibrated calib/rig.json to use instead of the prior")
    ap.add_argument("--vehicle", default=None, metavar="KEY",
                    help="calibration library entry (calib/library/KEY.json, docs/CALIBRATION.md): rig prior + refine "
                         "priors from it instead of rig_prior tables")
    ap.add_argument("--no-calib-learn", dest="calib_learn", action="store_false",
                    help="with --vehicle: do not merge the refined rig back into the library")
    ap.add_argument("--splats", dest="splats", action="store_true", default=None)
    ap.add_argument("--no-splats", dest="splats", action="store_false")
    ap.add_argument("--surface", action="store_true", help="also build the TSDF surface")
    ap.add_argument("--loop", type=int, default=0, metavar="N",
                    help="opt-in: up to N rounds of the reconstruct -> generate -> re-fit loop after each splat window "
                         "(pipeline/lite/LOOP.md; full tier: NVIDIA Fixer pseudo-views, lite: SymmetryImprover; a round "
                         "is kept only if held-out real views do not get worse)")
    ap.add_argument("--no-refine", dest="refine", action="store_false", help="skip visual pose refinement")
    ap.add_argument("--no-instances", dest="instances", action="store_false")
    ap.add_argument("--vobj", dest="vobj", action="store_true", default=None,
                    help="vehicle objects refined over the whole drive (pipeline/lite/vobj.py; on with --demo)")
    ap.add_argument("--no-vobj", dest="vobj", action="store_false")
    ap.add_argument("--side-every", type=int, default=None, help="perceive every k-th side keyframe (lite 2)")
    ap.add_argument("--work", type=Path, default=default_work(), help="work folder (default: %(default)s)")
    ap.add_argument("--root", type=Path, default=None, help="build root (default <work>/<name>)")
    ap.add_argument("--scenes", type=Path, default=None, help="viewer scenes folder (default <work>/scenes)")
    ap.add_argument("--init", default="depth", metavar="depth|ff:MODEL",
                    help="splat init: depth = the lite depth cloud (default); ff:anysplat (or ff:cut3r, "
                         "ff:drivingforward) = a feed-forward model's first draft in its own venv (pipeline/lite/FF.md)")
    ap.add_argument("--metalsplat", type=Path, default=None, help="MetalSplat src folder (pipeline/lite/SPLAT.md)")
    ap.add_argument("--demo", action="store_true",
                    help="every merged capability on (docs/FEATURES.md): all side keyframes, RF-DETR vehicles + "
                         "SigLIP type/colour, instances, splats for the whole window; a failing stage is logged and "
                         "the build goes on to publish")
    ap.add_argument("--no-paint-gate", dest="paint_gate", action="store_false",
                    help="lanes: do not gate the classical paint detector with the Vistas paint mask")
    ap.add_argument("--no-deband", dest="deband", action="store_false",
                    help="atlas: V5 blending (per-camera gains, near-hard view ownership) instead of the V6 frame-exposure, "
                         "vignetting and multi-view low-frequency blend")
    ap.add_argument("--no-quality-select", dest="quality_select", action="store_false",
                    help="atlas: V6 source choice (pixels per metre + front bonus) instead of V9's measured per-pixel quality "
                         "(GSD, fisheye periphery, motion blur, lens calibration / clock sigma), top-3 high frequencies, sharp paint")
    ap.add_argument("--place", default=None, help="place label for the viewer HUD (default none: hidden)")
    ap.add_argument("--min-free-gb", type=float, default=20.0)
    return ap.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    if a.window and not 0 <= a.window[0] < a.window[1]:
        raise SystemExit("--window: need 0 <= t0 < t1")
    root = (a.root or a.work / a.name).resolve()
    scenes = (a.scenes or a.work / "scenes").resolve()
    sel = a.stages.split(",") if a.stages else None
    if sel and set(sel) - set(NAMES):
        raise SystemExit(f"--stages: unknown {sorted(set(sel) - set(NAMES))}; stages are {','.join(NAMES)}")

    src = sources.detect(a.clips, a.cams, a.group)
    print(f"source: {src.summary()}")
    for n in src.notes:
        print(f"  note: {n}")
    if src.kind == "app":
        from pipeline.build.camid import print_table
        print_table(src.camera_map, src.map_margin, override=bool(a.cams))
    ctx = Ctx(src, a.name, a.tier, root, scenes, a.window, a.splats, a.surface, a.rig, a.metalsplat, a.refine,
              side_every=a.side_every, instances=a.instances, demo=a.demo, paint_gate=a.paint_gate, deband=a.deband,
              vehicle=a.vehicle, calib_learn=a.calib_learn, quality_select=a.quality_select)
    ctx.place = a.place
    ctx.vobj = a.vobj
    ctx.loop = max(0, a.loop)
    if a.init != "depth" and not a.init.startswith("ff:"):
        ap.error("--init: depth or ff:<model>")
    ctx.init = a.init
    t0, t1 = ctx.span()
    print(f"tier {a.tier}; window {'%.1f-%.1f s' % (t0, t1) if t0 is not None else 'whole drive'}; "
          f"root {root}; scene {scenes / a.name}")
    lvl, load, swap = watchdog()
    print(f"watchdog: {lvl} load {load:.1f} swap {swap:.0f}%; free disk {shutil.disk_usage(root.parent if root.parent.exists() else '/').free / 1e9:.0f} GB")
    cuda = have_cuda()
    plans = {name: fn(ctx) for name, fn, _ in STAGES}

    def chosen(name):
        return sel is None or name in sel

    # ---------------------------------------------------------------- plan table
    first_gpu = next((n for n in NAMES if chosen(n) and not plans[n].skip and plans[n].gpu and not cuda), None)
    after = NAMES[NAMES.index(first_gpu):] if first_gpu else []
    print(f"\n{'stage':12s} {'est':>7s}  {'what':42s} plan")
    for name, _, what in STAGES:
        P = plans[name]
        if not chosen(name):
            st = "not selected"
        elif P.skip:
            st = "skip: " + P.skip
        elif P.gpu and not cuda:
            st = "GPU: on a RunPod pod"
        elif name in after:
            st = "on the pod, after the GPU stages"
        else:
            st = "run" + (f" ({P.note})" if P.note else "")
        est = fmt_s(P.est_s) if not P.skip and chosen(name) else ""
        print(f"{name:12s} {est:>7s}  {what[:42]:42s} {st}")
    run_names = [n for n in NAMES if chosen(n) and not plans[n].skip]
    local = [n for n in run_names if n not in after]
    gpu = [n for n in run_names if plans[n].gpu and not cuda]
    print(f"estimated {fmt_s(sum(plans[n].est_s for n in local))} here"
          + (f"; on a pod: {', '.join(n for n in run_names if n in after)} (GPU: {', '.join(gpu)})" if gpu else ""))

    if a.dry_run:
        print("\ncommands (dry run, nothing is executed):")
        for name in NAMES:
            P = plans[name]
            if not chosen(name) or P.skip:
                continue
            print(f"[{name}]{' (GPU)' if P.gpu else ''}")
            for s in P.steps:
                print("   ", s.show())
        if gpu:
            print("\n" + pod.command(ctx, gpu, _extra(a)))
        return 0

    # ---------------------------------------------------------------- run
    root.mkdir(parents=True, exist_ok=True)
    (root / "report").mkdir(exist_ok=True)
    run = Runner(root, a.tier, root / "build/build.log", a.min_free_gb)
    run.say(f"=== pipeline.build {' '.join(sys.argv[1:] if argv is None else argv)}")
    if not src.stored_fp:
        src.save(root)
    if src.kind == "app":
        (root / "build").mkdir(parents=True, exist_ok=True)
        (root / "build/camera_map.json").write_text(json.dumps(dict(
            map={c: Path(p).name for c, p in src.files.items()}, cues=src.camera_map, margin=src.map_margin,
            override=bool(a.cams)), indent=1))
    subst = {str(root): "$RS", str(scenes): "$SCENES", str(REPO): "$REPO", sys.executable: "$PY",
             str(src.root): "$SRC"}

    def norm(txt):
        for k in sorted(subst, key=len, reverse=True):
            txt = txt.replace(k, subst[k])
        return txt
    fp = src.fingerprint()
    chain = "start"
    failed = []
    T0 = time.time()
    try:
        for i, name in enumerate(NAMES):
            P = STAGES[i][1](ctx)          # re-plan now that the previous stages' outputs exist
            plans[name] = P
            eta_after = sum(plans[n].est_s for n in NAMES[i + 1:] if n in local)
            if not chosen(name):
                r = run.receipt(name)
                chain = r["inputs_hash"] if r and r.get("inputs_hash") else chain
                continue
            if P.skip:
                run.say(f"[{name}] skipped: {P.skip}")
                run.write_receipt(name, dict(stage=name, tier=a.tier, status="skipped", skip=P.skip,
                                             finished=time.strftime("%Y-%m-%dT%H:%M:%S")))
                continue
            if P.gpu and not cuda:
                rest = [n for n in NAMES[i:] if chosen(n) and not plans[n].skip]
                p = pod.write_args(ctx, _extra(a))
                run.say(f"[{name}] needs an NVIDIA GPU; stopping here. Pod arguments: {p}")
                run.say("\n" + pod.command(ctx, [n for n in rest if plans[n].gpu], _extra(a)))
                return 2
            ih = Runner.inputs_hash(name, _Norm(P, norm), chain, fp)
            chain = ih
            if a.resume and run.valid(name, ih, P.outputs):
                run.say(f"[{name}] cached (receipt matches)")
                continue
            run.check_disk()
            if P.est_s > 30:
                run.wait_quiet(name)
            run.say(f"[{name}] start, est {fmt_s(P.est_s)}; total ETA {fmt_s(P.est_s + eta_after)}")
            t_stage, steps, started = time.time(), [], time.strftime("%Y-%m-%dT%H:%M:%S")
            stage_failed = False
            for s in P.steps:
                try:
                    rc, wall = run.run_step(s, name, t_stage, P.est_s, eta_after)
                except Exception as e:   # in-process step raised
                    if not a.demo:
                        raise
                    run.say(f"[{name}] step raised {type(e).__name__}: {e}")
                    rc, wall = 1, time.time() - t_stage
                steps.append(dict(label=s.label, wall_s=round(wall, 1), rc=rc, cmd=norm(s.show())))
                if rc:
                    run.write_receipt(name, dict(stage=name, tier=a.tier, status="failed", inputs_hash=ih,
                                                 steps=steps, started=started))
                    run.say(f"[{name}] FAILED (exit {rc}) in {s.label}; see {run.log_path}")
                    if not a.demo:
                        return 1
                    failed.append(name)
                    run.say(f"[{name}] --demo: continuing with the next stage")
                    stage_failed = True
                    break
            if stage_failed:
                continue
            wall = time.time() - t_stage
            from pipeline.build.runner import sig
            run.write_receipt(name, dict(stage=name, tier=a.tier, status="done", inputs_hash=ih,
                                         inputs=dict(fingerprint=fp, key=P.key, modules=P.modules),
                                         outputs={o: sig(root / o) for o in P.outputs}, steps=steps,
                                         wall_s=round(wall, 1), started=started,
                                         finished=time.strftime("%Y-%m-%dT%H:%M:%S")))
            run.say(f"[{name}] done in {fmt_s(wall)} (est {fmt_s(P.est_s)})")
    except KeyboardInterrupt:
        run.stop_child()
        run.say("interrupted; rerun with --resume to continue")
        return 130
    finally:
        run.stop_child()
    run.say(f"=== done in {fmt_s(time.time() - T0)}" + (f"; stages that FAILED (--demo went on): {', '.join(failed)}"
                                                         if failed else ""))
    if a.demo and "publish" in failed:
        return 1
    if (scenes / a.name / "drive.json").is_file():
        run.say(f"scene {scenes / a.name}; view: bun deploy/serve.ts viewer/dist {scenes} 8090 127.0.0.1  ->  "
            f"http://127.0.0.1:8090/?scene={a.name}&t={(t0 or 0) + 1:.0f}")
    return 0


class _Norm:
    """A plan whose step strings are path-normalised for the receipt hash (same hash here and on a pod)."""

    def __init__(self, P, norm):
        self.key, self.modules = P.key, P.modules
        self.steps = [_S(norm(s.show())) for s in P.steps]


class _S:
    def __init__(self, txt):
        self.txt = txt

    def show(self):
        return self.txt


def _extra(a):
    x = []
    if a.splats is True:
        x.append("--splats")
    if a.splats is False:
        x.append("--no-splats")
    if a.surface:
        x.append("--surface")
    if not a.refine:
        x.append("--no-refine")
    if not a.instances:
        x.append("--no-instances")
    if a.vobj is not None:
        x.append("--vobj" if a.vobj else "--no-vobj")
    if a.vehicle:
        x += ["--vehicle", a.vehicle]
    if not a.calib_learn:
        x.append("--no-calib-learn")
    if a.loop:
        x += ["--loop", str(a.loop)]
    if a.init != "depth":
        x += ["--init", a.init]
    return x


if __name__ == "__main__":
    sys.exit(main())
