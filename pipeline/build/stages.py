"""The stage graph of pipeline.build, per tier. Every stage calls an existing module's CLI (or, for the two
glue steps, its functions); nothing here re-implements a stage.

    ingest -> rig -> sync -> poses -> pose_refine -> perceive [-> depth] -> atlas -> semantics -> instances
           -> splats -> surface -> mapdata -> publish

(The rig comes before sync because video-only sync, pipeline/lite/vo.py step sync, rotates each camera's
motion into the ego frame with the rig prior; with SEI or the HF dataset the clock is already shared at ingest.)

Each plan_<stage>(ctx) returns a Plan built lazily right before the stage runs, so it can read what the
previous stages wrote (meta.json, the drive duration). Full-tier stages marked gpu=True need an NVIDIA GPU.
"""
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pipeline.build.runner import REPO, Step, default_work

MOVING_KEYFRAMES_PER_S = 15.0   # ETA only: keyframes every 1 m at a typical 15 m/s


@dataclass
class Plan:
    steps: list = field(default_factory=list)
    outputs: list = field(default_factory=list)
    modules: list = field(default_factory=list)
    skip: str = None
    est_s: float = 0.0
    gpu: bool = False
    key: dict = field(default_factory=dict)
    note: str = ""


class Ctx:
    def __init__(self, src, name, tier, root, scenes, window=None, splats=None, surface=False, rig=None,
                 metalsplat=None, refine=True, py=None, side_every=None, instances=True, demo=False, paint_gate=True,
                 vehicle=None, calib_learn=True, deband=True, quality_select=True):
        import sys
        self.src, self.name, self.tier = src, name, tier
        self.root, self.scenes = Path(root), Path(scenes)
        self.window, self.splats, self.surface, self.rig = window, splats, surface, rig
        self.metalsplat, self.refine, self.instances = metalsplat, refine, instances
        self.py = py or sys.executable
        self.demo, self.paint_gate, self.deband = demo, paint_gate, deband
        self.quality_select = quality_select     # V9 atlas source choice by measured quality (pipeline/lite/quality.py)
        self.vehicle, self.calib_learn = vehicle, calib_learn   # calibration library key (calib/library/<key>.json)
        # --demo: every merged capability on (docs/FEATURES.md): all side keyframes, splats for the whole window
        self.side_every = side_every or (1 if tier == "full" or demo else 2)
        self.scene = self.root / "scene"
        self.report = self.root / "report"

    # ---------------------------------------------------------------- helpers
    def m(self, module, *args):
        return [self.py, "-m", module, *map(str, args)]

    def meta(self):
        p = self.root / "data/drive/meta.json"
        return json.loads(p.read_text()) if p.is_file() else None

    def duration(self):
        m = self.meta()
        if m and m.get("duration_s"):
            return float(m["duration_s"])
        if self.src.kind == "hf":
            end = 0.0
            for line in (self.src.root / "videos/metadata.jsonl").read_text().splitlines():
                r = json.loads(line)
                if r["camera"] == "front":
                    end = max(end, r["start_s"] + r["num_frames"] / r["fps"])
            return end
        if self.src.kind == "app":
            return _video_seconds(next(iter(self.src.files.values())))
        if self.src.kind.startswith("teslacam"):
            return 60.0 * len(self.src.files)
        return None

    def span(self):
        if self.window:
            return tuple(self.window)
        d = self.duration()
        return (0.0, round(d, 3)) if d else (None, None)

    def tw(self):
        """--t0 a --t1 b, or nothing for the whole drive."""
        if not self.window:
            return []
        return ["--t0", self.window[0], "--t1", self.window[1]]

    def seconds(self):
        a, b = self.span()
        return (b - a) if a is not None else 60.0

    def cams(self):
        return list(self.src.cams)

    def gps(self):
        if self.src.kind != "teslacam":
            return False
        p = self.root / "data/drive/timeline.npz"
        if p.is_file():
            tl = np.load(p)
            return "lat" in tl.files and bool(np.any(np.abs(tl["lat"]) > 1e-6))
        return self.src.gps

    def keyframes(self):
        p = self.root / "depth/keyframes.json"
        if not p.is_file():
            return None
        return {c: len(v) for c, v in json.loads(p.read_text())["frames"].items()}

    def n_views(self):
        """Keyframe views perceive will process (estimate before ingest)."""
        kf = self.keyframes()
        a, b = self.span()
        cams = self.cams()
        if kf and a is not None:
            rows = json.loads((self.root / "depth/keyframes.json").read_text())["frames"]
            n = 0
            for c in cams:
                k = sum(1 for e in rows.get(c, []) if a - 0.5 <= e.get("t_key", e["t"]) <= b + 0.5
                        and e.get("kind") != "time")
                n += k if c == "front" else k / self.side_every
            return n
        k = self.seconds() * MOVING_KEYFRAMES_PER_S
        return k * (1 + (len(cams) - 1) / self.side_every)

    def splats_on(self):
        if self.splats is not None:
            return self.splats, "--splats" if self.splats else "--no-splats"
        if self.tier == "full":
            return True, "full tier"
        if self.demo:
            return True, "--demo: whole window (checkpointed; ~90-120 s of compute per driving second)"
        if self.window and self.seconds() <= 20:
            return True, f"window {self.seconds():.0f} s <= 20 s"
        return False, "lite: splats cost ~90-120 s per driving second here; use --window <= 20 s or --splats"


def _video_seconds(path):
    import av
    with av.open(str(path)) as con:  # stream header only
        st = con.streams.video[0]
        if st.frames and st.average_rate:
            return float(st.frames / st.average_rate)
        return float(st.duration * st.time_base) if st.duration else None


def _mod_exists(module):
    p = REPO / module.replace(".", "/")
    return p.with_suffix(".py").is_file() or (p / "__main__.py").is_file()


# ===================================================================== stages
def plan_ingest(ctx):
    s, R, P = ctx.src, ctx.root, Plan()
    P.outputs = ["data/drive/meta.json", "data/drive/cams", "depth/keyframes.json"]
    if s.kind == "hf":
        a, b = ctx.span()
        step = 0.5 if ctx.tier == "full" else 1.0
        P.steps.append(Step("hf_dataset: tables, dead-reckoned poses, keyframe JPEGs", ctx.m(
            "pipeline.ingest.hf_dataset", "--src", s.root, "--out", R, "--t0", a, "--t1", b, "--step", step,
            "--trajectory-png", ctx.report / "trajectory.png")))
        P.modules = ["pipeline.ingest.hf_dataset"]
        P.outputs += ["poses/ego.npz", "data/drive/timeline.npz"]
        P.est_s = 20 + 6 * b
        P.key = dict(step=step)
    elif s.kind == "teslacam":
        def link(run):
            for g, cams in s.files.items():
                d = R / "data/clips" / g
                d.mkdir(parents=True, exist_ok=True)
                for c, p in cams.items():
                    q = d / f"{g}-{c}.mp4"
                    if q.is_symlink() or q.exists():
                        q.unlink()
                    q.symlink_to(Path(p).resolve())
        P.steps.append(Step(f"link {len(s.files)} TeslaCam group(s) into data/clips", fn=link))
        P.steps.append(Step("ingest.py: decode every frame, SEI telemetry, per-camera seq offsets",
                            ctx.m("pipeline.ingest.ingest", R / "data"), env=dict(RS_INGEST_WORKERS="2")))
        P.steps.append(Step("telemetry dead reckoning -> poses/ego.npz; keyframes every 1 m",
                            fn=lambda run: sei_poses_keyframes(ctx, run)))
        P.modules = ["pipeline.ingest.ingest", "pipeline.ingest.hf_dataset", "pipeline.build.stages"]
        P.outputs += ["poses/ego.npz", "data/drive/timeline.npz", "data/drive/frames"]
        P.est_s = 300 * len(s.files)
        P.key = dict(window=ctx.window, step=0.5 if ctx.tier == "full" else 1.0)
    else:  # app / teslacam-nosei: video only
        files = s.files if s.kind == "app" else next(iter(s.files.values()))

        def link(run):
            d = R / "build/src"
            d.mkdir(parents=True, exist_ok=True)
            for c, p in files.items():
                q = d / f"{c}.mp4"
                if q.is_symlink() or q.exists():
                    q.unlink()
                q.symlink_to(Path(p).resolve())
        P.steps.append(Step("link the videos as <camera>.mp4 (camera map: build/camera_map.json)", fn=link))
        P.steps.append(Step("video_only: every frame, provisional motion-energy sync", ctx.m(
            "pipeline.ingest.video_only", "--src", R / "build/src", "--out", R,
            "--map", ",".join(f"{c}={c}.mp4" for c in files), "--sync-png", ctx.report / "sync-energy.png")))
        P.modules = ["pipeline.ingest.video_only"]
        P.outputs += ["data/drive/frames"]
        P.est_s = 15
        P.key = dict(camera_map={c: Path(p).name for c, p in files.items()})
    return P


def sei_poses_keyframes(ctx, run):
    """TeslaCam SEI: ingest.py wrote timeline.npz (dead-reckoned x, y, yaw from speed + heading) and frame tables
    with every frame; write poses/ego.npz and depth/keyframes.json the way hf_dataset does (same functions)."""
    from pipeline.ingest import hf_dataset as H
    R = ctx.root
    tl = np.load(R / "data/drive/timeline.npz")
    t, x, y, yaw, speed = tl["t"], tl["x"], tl["y"], tl["yaw"], tl["speed"]
    odo = H.write_planar_poses(str(R), t, x, y, yaw, speed)
    tables = {}
    for c in ctx.cams():
        rows = json.loads((R / "data/drive/cams" / f"{c}.json").read_text())
        tables[c] = (rows, np.array([r["t"] for r in rows]))
    a, b = ctx.span()
    B = dict(t=t, odo=odo, speed=speed, tables=tables)
    H.write_keyframes(str(R), B, a, b, 0.5 if ctx.tier == "full" else 1.0, 1.0, 1.0, cams=ctx.cams())
    run.say(f"  poses/ego.npz: {len(t)} poses, {odo[-1]:.0f} m dead reckoned; keyframes {ctx.keyframes()}")


def plan_rig(ctx):
    P, s = Plan(outputs=["calib/rig.json"]), ctx.src
    given = ctx.rig or (None if s.stored_fp or ctx.vehicle else next(
        (p for p in (s.root / "calib/rig.json", s.root / "rig.json") if p.is_file()), None))
    if given:
        given = Path(given).resolve()

        def copy(run):
            (ctx.root / "calib").mkdir(parents=True, exist_ok=True)
            if given != (ctx.root / "calib/rig.json").resolve():
                shutil.copy2(given, ctx.root / "calib/rig.json")
            if (given.parent / "masks").is_dir():
                shutil.copytree(given.parent / "masks", ctx.root / "calib/masks", dirs_exist_ok=True)
            run.say(f"  calibrated rig from {given}")
        P.steps.append(Step("copy the calibrated rig", fn=copy))
        import hashlib
        P.key = dict(rig=hashlib.sha256(given.read_bytes()).hexdigest())
        P.est_s = 1
        return P
    a, b = ctx.span()
    if ctx.vehicle:
        return _plan_rig_library(ctx, P)
    if s.kind in ("app", "teslacam-nosei"):
        P.steps.append(Step("rig_prior --profile hw3-app (prior + body masks; vo.py calib refines it)", ctx.m(
            "pipeline.lite.rig_prior", "--root", ctx.root, "--profile", "hw3-app", "--no-refine")))
        P.est_s = 30
    elif ctx.src.profile() == "hw4":
        args = ["--root", ctx.root, "--overlay", ctx.report / "rig-overlay.png",
                "--overlay-t", round((a + b) / 2, 1)]
        if a is not None:
            args += ["--windows", f"{a}-{b}"]
        P.steps.append(Step("rig_prior: Model Y HW4 prior, masks, photometric ground refinement",
                            ctx.m("pipeline.lite.rig_prior", *args)))
        P.est_s = 300
    else:
        P.skip = ("no rig: HW3 TeslaCam (1280x960) has no lite prior profile; pass --rig calib/rig.json "
                  "(pipeline/calib) for this car")
        return P
    P.modules = ["pipeline.lite.rig_prior"]
    return P


def _plan_rig_library(ctx, P):
    """--vehicle KEY: the calibration library entry replaces the rig_prior tables and the photometric ground
    refinement (the 300 s step). Masks still come from rig_prior.py --no-refine (body masks of the footage; the
    library holds no imagery). calib/rig_prior.json is written as with rig_prior, so refine.py starts from it."""
    from pipeline.common import caliblib
    entry = caliblib.load(ctx.vehicle)
    prof = entry.get("profile", "hw4-modely")
    P.key = dict(vehicle=ctx.vehicle, library=caliblib.digest(entry))

    def apply(run):
        calib = ctx.root / "calib"
        rig = caliblib.entry_to_rig(entry, cams=set(ctx.cams()), masks_from=calib / "rig.json")
        missing = set(ctx.cams()) - set(rig["cameras"])
        if missing:
            raise RuntimeError(f"library entry {ctx.vehicle} has no camera {sorted(missing)}")
        (calib / "rig.json").write_text(json.dumps(rig, indent=1))
        shutil.copy2(calib / "rig.json", calib / "rig_prior.json")
        run.say(f"  rig from calibration library '{ctx.vehicle}' ({entry['n_drives']} drive(s)); rig_prior.json written")

    P.steps.append(Step(f"rig_prior --profile {prof} --no-refine (body masks only)", ctx.m(
        "pipeline.lite.rig_prior", "--root", ctx.root, "--profile", prof, "--no-refine")))
    P.steps.append(Step(f"rig from calibration library '{ctx.vehicle}' (replaces the prior tables)", fn=apply))
    P.modules = ["pipeline.lite.rig_prior", "pipeline.common.caliblib"]
    P.est_s = 30
    return P


def plan_sync(ctx):
    P = Plan()
    if ctx.src.kind == "teslacam":
        P.skip = "SEI frame seq: per-camera offsets were measured at ingest (meta.json seq_offsets)"
    elif ctx.src.kind == "hf":
        P.skip = "dataset frame_seq_no: shared clock from ingest"
    else:
        P.steps.append(Step("vo seg, track, sync: per-camera clock offset from each camera's yaw rate", ctx.m(
            "pipeline.lite.vo", "--root", ctx.root, "--steps", "seg,track,sync", "--report", ctx.report)))
        P.modules = ["pipeline.lite.vo"]
        P.outputs = ["data/drive/cams", "vo"]
        P.est_s = 530   # measured: HW3 app clip, 30 s, 8m52s
    return P


def plan_poses(ctx):
    P = Plan()
    if ctx.src.kind in ("teslacam", "hf"):
        P.skip = "telemetry dead reckoning (poses/ego.npz written at ingest)"
        return P
    P.steps.append(Step("vo init, ba, calib, write, check: 6-DoF visual odometry, keyframes every 1 m", ctx.m(
        "pipeline.lite.vo", "--root", ctx.root, "--steps", "init,ba,calib,ba2,write,check", "--report",
        ctx.report)))
    P.modules = ["pipeline.lite.vo"]
    P.outputs = ["poses/ego.npz", "data/drive/timeline.npz", "depth/keyframes.json"]
    P.est_s = 930   # measured: HW3 app clip, 30 s, 15m27s
    return P


def plan_pose_refine(ctx):
    P = Plan()
    if not _mod_exists("pipeline.lite.refine"):
        P.skip = "optional: pipeline/lite/refine.py (visual pose refinement, Task Q) is not on this branch yet"
        return P
    if not ctx.refine:
        P.skip = "--no-refine"
        return P
    extra = []
    if ctx.vehicle:
        from pipeline.common import caliblib
        P.key = dict(vehicle=ctx.vehicle, library=caliblib.digest(caliblib.load(ctx.vehicle)), learn=ctx.calib_learn)
        psf = ctx.root / "calib/prior_sigma.json"

        def write_priors(run):
            doc = caliblib.prior_sigma(caliblib.load(ctx.vehicle), cams=set(ctx.cams()))
            psf.write_text(json.dumps(doc, indent=1))
            run.say(f"  library sigmas of '{ctx.vehicle}' -> {psf.name} (refine.py priors)")
        P.steps.append(Step(f"library priors: '{ctx.vehicle}' sigmas for refine.py", fn=write_priors))
        extra = ["--prior-sigma", psf]
    P.steps.append(Step("refine: windowed BA over all cameras + per-camera time offsets",
                        ctx.m("pipeline.lite.refine", "--root", ctx.root, *ctx.tw(), *extra)))
    if ctx.vehicle and ctx.calib_learn:
        def learn(run):
            caliblib.learn(ctx.root, ctx.vehicle, log=run.say)
        P.steps.append(Step(f"calibration library: merge the refined rig into '{ctx.vehicle}' if the gate passes", fn=learn))
    P.modules = ["pipeline.lite.refine"]
    P.outputs = ["poses/ego.npz", "calib/rig.json"]
    P.est_s = 30 * ctx.seconds()
    return P


def plan_perceive(ctx):
    P = Plan(gpu=ctx.tier == "full")
    args = ["--root", ctx.root, "--cams", ",".join(ctx.cams()), *ctx.tw(), "--side-every", ctx.side_every,
            "--seg-model", "m2f_vistas"]
    P.steps.append(Step("perceive: Mask2Former Vistas labels + DA-V2-Small depth scaled to the ground",
                        ctx.m("pipeline.lite.perceive", *args)))
    a, b = ctx.span()
    if a is not None:
        P.steps.append(Step("perceive preview sheet", ctx.m(
            "pipeline.lite.perceive", "--root", ctx.root, "--preview", ctx.report / "perceive.png",
            "--preview-t", round((a + b) / 2, 1))))
    P.modules = ["pipeline.lite.perceive", "pipeline.lite.segmodels"]
    P.outputs = ["masks/semantic", "depth/front"]
    # PERF (docs/PERFORMANCE.md): native Mask2Former fp16 batch 2 + DA-V2, pipelined: 1.1 s per view on a quiet
    # M5 GPU, 1.7-2.0 s with other GPU jobs (was 3.4-4.2 s in fp32)
    P.est_s = 15 + 1.5 * ctx.n_views() * (0.2 if ctx.tier == "full" else 1)
    return P


def plan_lens(ctx):
    """V14: per-lens static image artefacts (raindrops, dirt, glare, vignette edges that stay put in the image while
    the scene moves) -> masks/lens, which the atlas, backdrop, splat fit and vehicle textures leave out
    (pipeline/lite/lens_artefacts.py; SPLAT.md "V14"). About 0.25 s per keyframe view."""
    P = Plan()
    P.steps.append(Step("lens artefacts: raindrops / dirt / vignette edges static in the image (masks/lens)",
                        ctx.m("pipeline.lite.lens_artefacts", "--root", ctx.root, "--cams", ",".join(ctx.cams()), *ctx.tw(),
                              "--sheet", ctx.report / "lens_artefacts.png")))
    P.modules = ["pipeline.lite.lens_artefacts"]
    P.outputs = ["masks/lens/summary.json"]
    P.est_s = 10 + 0.25 * ctx.n_views()
    return P


def plan_depth(ctx):
    """Full tier only: pose-conditioned DA3 / MapAnything depth (pipeline/depth/run_depth.py --model auto)."""
    P = Plan()
    if ctx.tier != "full":
        P.skip = "lite: DA-V2-Small depth from perceive"
        return P
    P.gpu = True
    P.steps.append(Step("run_depth --model auto: DA3 posed (front/rear) + MapAnything (sides), road scale", [
        ctx.py, str(REPO / "pipeline/depth/run_depth.py"), "--cams", ",".join(ctx.cams()), "--model", "auto",
        "--scale", "road", "--overwrite", *ctx.tw()], env=dict(RS=str(ctx.root))))
    P.modules = ["pipeline.depth.run_depth"]
    P.outputs = ["depth/front"]
    P.est_s = 2.5 * ctx.n_views() / max(1, len(ctx.cams()))
    return P


def atlas_flags(ctx):
    """V6 de-banding (default) and V9 quality-scored source choice (default; TEXTURE.md 'V9')."""
    if not ctx.deband:
        return ["--no-deband"] + (["--select", "quality"] if getattr(ctx, "quality_select", True) else [])
    return ["--v9"] if getattr(ctx, "quality_select", True) else []


def plan_atlas(ctx):
    P = Plan()
    a, b = ctx.span()
    P.steps.append(Step("ipm_atlas: photo ground atlas (2 cm near the path, 4 cm to 40 m), pitch refinement",
                        ctx.m("pipeline.lite.ipm_atlas", "--root", ctx.root, "--t0", a, "--t1", b,
                              "--cams", ",".join(ctx.cams()), "--refine-pitch", "--out", ctx.scene / "ground",
                              *atlas_flags(ctx))))
    P.modules = ["pipeline.lite.ipm_atlas"]
    P.outputs = ["scene/ground/ground.json"]
    P.est_s = 30 + 17 * ctx.seconds()
    return P


B2_PY = default_work() / "venvs/b2/bin/python"   # rfdetr 1.12 + trackers: kept out of the shared venv (research/10)


def plan_semantics(ctx):
    P = Plan()
    args = ["--root", ctx.root, "--scene", ctx.scene, "--ground", ctx.scene / "ground/ground.json",
            "--depth-rel-sigma", "0.1", "--depth-rel-sigma-ground", "0.02", *ctx.tw()]
    if not ctx.paint_gate:
        args += ["--no-paint-gate"]
    P.modules = ["pipeline.semantics.run", "pipeline.semantics.fuse", "pipeline.semantics.objects",
                 "pipeline.semantics.lanes", "pipeline.semantics.export", "pipeline.semantics.vehicles"]
    if not ctx.demo:
        P.steps.append(Step("semantics.run: fuse voxels, static objects, lanes, export, vehicles",
                            ctx.m("pipeline.semantics.run", *args)))
    else:
        # --demo: vehicles as their own steps: RF-DETR-Seg detections (b2 venv) with the mask tracker as the
        # fallback, then SigLIP body type + Lab colour into the object names (viewer vehicle catalog)
        P.steps.append(Step("semantics.run: fuse voxels, static objects, lanes (paint-gated), export",
                            ctx.m("pipeline.semantics.run", *args, "--no-vehicles")))
        veh = ["--root", ctx.root, "--scene", ctx.scene, *ctx.tw()]
        mask = ctx.m("pipeline.semantics.vehicles", *veh)
        if B2_PY.is_file():
            P.steps.append(Step("vehicles: RF-DETR-Seg detections + 3D tracker (venvs/b2), mask fallback",
                                [str(B2_PY), "-m", "pipeline.semantics.vehicles", *map(str, veh), "--detector", "rfdetr"],
                                fallback=mask))
        else:
            P.steps.append(Step(f"WARNING: {B2_PY} missing: vehicles from masks (mask detector)", mask))
        P.steps.append(Step("vehicle_id: SigLIP 2 body type + Lab colour -> object names",
                            ctx.m("pipeline.semantics.vehicle_id", "--root", ctx.root, "--scene", ctx.scene)))
        # photo faces per vehicle (rear / front / sides from the best views, mirrored side flagged predicted)
        P.steps.append(Step("vehicle_tex: photo-textured vehicles (scene/vehicles/<id>.webp, objects.json texture)",
                            ctx.m("pipeline.semantics.vehicle_tex", "--root", ctx.root, "--scene", ctx.scene)))
        # the real sky from the sky-masked photographs instead of the viewer's stock cloud deck
        P.steps.append(Step("sky: measured sky gradient + equirect (scene/sky.json, sky.png)",
                            ctx.m("pipeline.lite.sky", "--root", ctx.root, "--scene", ctx.scene, *ctx.tw())))
        P.modules += ["pipeline.semantics.vehicle_id", "pipeline.semantics.vehicle_tex", "pipeline.lite.sky"]
    P.outputs = ["maps/semantics/voxels.npz", "maps/semantics/static.json", "scene/semantics/semantics.json"]
    P.est_s = 30 + 4 * ctx.seconds() + (60 + 12 * ctx.seconds() if ctx.demo else 0)
    return P


def plan_instances(ctx):
    P = Plan(gpu=ctx.tier == "full")
    if not ctx.instances:
        P.skip = "--no-instances"
        return P
    args = ["--root", ctx.root, "--scene", ctx.scene, "--kinds", "pole,street_light,traffic_light,sign"]
    if ctx.tier == "full" and ctx.src.kind == "hf":
        args += ["--video", ctx.src.root / "videos"]   # every native frame of the whole drive
    elif ctx.tier != "full":
        args += ["--ratio", "0.75"]                    # lite: keyframes only, the documented lite vote
    P.steps.append(Step("instances: visual-hull poles, signs, lights (trees are left to the splats)",
                        ctx.m("pipeline.semantics.instances", *args)))
    P.modules = ["pipeline.semantics.instances"]
    P.outputs = ["scene/semantics/instances.json"]
    P.est_s = 60 + 10 * ctx.seconds()
    return P


def plan_ground3d(ctx):
    """--demo only (Task T): 5 cm height field + curbs, the photo atlas re-projected at the real heights (replaces
    scene/ground), photo-textured curb meshes. Facades stay off."""
    P = Plan()
    if not ctx.demo:
        P.skip = "optional: --demo (5 cm height field, 3D photo atlas, textured curbs; pipeline/lite/TEXTURE.md)"
        return P
    a, b = ctx.span()
    cams = ",".join(ctx.cams())
    work = ctx.root / "work-texture"
    P.steps.append(Step("heightfield: 5 cm ground heights + curb lines", ctx.m(
        "pipeline.lite.heightfield", "--root", ctx.root, "--t0", a, "--t1", b, "--cams", cams, "--out", work,
        "--preview", ctx.report / "heightfield.png")))
    # PERF: the atlas stage already searched the lane pitch of this window (same root, same keyframes, seeded
    # RANSAC): reuse its table instead of searching again (identical offsets; docs/PERFORMANCE.md M12)
    pitch = ctx.scene / "ground/pitch.json"
    pitch_args = ["--pitch-from", pitch] if pitch.is_file() else ["--refine-pitch"]
    P.steps.append(Step("ground3d: photo atlas projected at the measured heights (replaces the flat atlas)", ctx.m(
        "pipeline.lite.ground3d", "--root", ctx.root, "--t0", a, "--t1", b, "--cams", cams,
        "--heights", work / "heightfield.npz", *pitch_args, "--out", ctx.scene / "ground",
        *atlas_flags(ctx))))
    P.steps.append(Step("texmesh: view-selected photo-textured curb meshes (no facades)", ctx.m(
        "pipeline.lite.texmesh", "--root", ctx.root, "--t0", a, "--t1", b, "--cams", cams, "--work", work,
        "--scene", ctx.scene)))
    P.modules = ["pipeline.lite.heightfield", "pipeline.lite.ground3d", "pipeline.lite.texmesh"]
    P.outputs = ["work-texture/heightfield.npz", "scene/ground/ground.json", "scene/texmesh/texmesh.json"]
    P.est_s = 60 + 25 * ctx.seconds()
    return P


def _metalsplat(ctx):
    for p in ([Path(ctx.metalsplat)] if ctx.metalsplat else []) + [
            REPO / "third_party/metalsplat/src", default_work() / "third_party/metalsplat-84e8c3a/src"]:
        if (p / "metalsplat").is_dir() or p.is_dir() and any(p.glob("*/__init__.py")):
            return p
    return None


def splat_windows(a, b, size=10.0):
    """Non-overlapping windows of about `size` s covering [a, b] (one window when b - a <= 20 s)."""
    if b - a <= 20:
        return [(a, b)]
    n = int(np.ceil((b - a) / size))
    e = np.linspace(a, b, n + 1)
    return [(round(float(e[i]), 3), round(float(e[i + 1]), 3)) for i in range(n)]


def plan_splats(ctx):
    on, why = ctx.splats_on()
    P = Plan(gpu=ctx.tier == "full", note=why)
    if not on:
        P.skip = why
        return P
    ms = _metalsplat(ctx)
    if ms is None:
        P.skip = "MetalSplat not found (pipeline/lite/SPLAT.md setup; or --metalsplat DIR)"
        return P
    a, b = ctx.span()
    full = ctx.tier == "full"
    wins = splat_windows(a, b)
    for k, (w0, w1) in enumerate(wins):
        sub = ctx.scene if len(wins) == 1 else ctx.scene / "splat" / f"w{k:02d}"
        work = ctx.root / ("work-splat" if len(wins) == 1 else f"work-splat/w{k:02d}")
        base = ["--root", ctx.root, "--t0", w0, "--t1", w1, "--cams", ",".join(ctx.cams()),
                # lite: 0 = auto, 18 x the window's training views in 5 000 - 10 000 (SPLAT.md "V7")
                "--steps", 30000 if full else 0, "--max-points", 3000000 if full else 1000000,
                "--work", work, "--scene", sub, "--report", ctx.report]
        if full:
            base += ["--device", "cuda"]
        ff = getattr(ctx, "init", "depth")
        if ff.startswith("ff:"):
            # Task FF: a feed-forward model's first draft of the window as the init (pipeline/lite/FF.md)
            ffo = work / "ff" / "splats.npz"
            P.steps.append(Step(f"ff init {ff[3:]} {w0}-{w1} s (its own venv, MPS)", ctx.m(
                "pipeline.lite.ff_init", "auto", "--model", ff[3:], "--root", ctx.root, "--t0", w0, "--t1", w1,
                "--cams", ",".join(ctx.cams()), "--out", ffo)))
            base += ["--init-npz", ffo]
        argv = ctx.m("pipeline.lite.splat_fit", *base)
        P.steps.append(Step(f"splat_fit {w0}-{w1} s ({'gsplat CUDA' if full else 'MetalSplat MPS'})", argv,
                            env=dict(PYTHONPATH=str(ms)), retry_exit={3: argv + ["--resume", "1"]}))
        if getattr(ctx, "loop", 0):
            # opt-in generative loop (pipeline/lite/LOOP.md): render novel probes, improve them (full: NVIDIA
            # Fixer; lite: the non-generative SymmetryImprover), re-fit with down-weighted pseudo-views, keep a
            # round only if the held-out real views do not get worse; publishes the accepted round into `sub`
            la = ["--root", ctx.root, "--t0", w0, "--t1", w1, "--base", work / "splats.npz", "--work", work / "loop",
                  "--scene", sub, "--rounds", ctx.loop, "--improver", "fixer" if full else "symmetry",
                  "--report", ctx.report, "--tag", f"{ctx.name}-w{k:02d}"]
            if (ctx.scene / "sky.json").is_file():
                la += ["--sky", ctx.scene / "sky.json"]
            if (ctx.scene / "semantics/instances.json").is_file():
                la += ["--instances", ctx.scene / "semantics/instances.json"]
            if full:
                la += ["--device", "cuda", "--steps", 6000]
            P.steps.append(Step(f"loop x{ctx.loop} {w0}-{w1} s ({'Fixer' if full else 'symmetry'} pseudo-views, real-view gate)",
                                ctx.m("pipeline.lite.loop", *la), env=dict(PYTHONPATH=str(ms))))
    if len(wins) > 1:
        # V13: each window keeps only what the car passes inside it (SPLAT.md "V13"): a window's fringe (seen from
        # afar or from its edge) lay over the neighbouring window's reconstruction as haze and dark smoke
        for k, (w0, w1) in enumerate(wins):
            P.steps.append(Step(f"splat_cull {w0}-{w1} s (window ownership)", ctx.m(
                "pipeline.lite.splat_cull", "--root", ctx.root, "--work", ctx.root / f"work-splat/w{k:02d}",
                "--scene", ctx.scene / "splat" / f"w{k:02d}", "--t0", w0, "--t1", w1, "--span", a, b,
                "--rules", "own"), env=dict(PYTHONPATH=str(ms))))
        P.steps.append(Step("merge the window tile lists into scene/map.json",
                            fn=lambda run: merge_maps(ctx.scene, len(wins), run)))
    # task TOP: per-splat class from the perception labels + the crown impostor for views from above (the viewer
    # fades the crown splats out as the camera looks down; viewer/README.md "Vegetation from above")
    P.steps.append(Step("canopy: per-splat class, tree crowns from above (scene/semantics/canopy.json)",
                        ctx.m("pipeline.lite.canopy", "--root", ctx.root, "--scene", ctx.scene)))
    P.modules = (["pipeline.lite.splat_fit", "pipeline.lite.splat_cull", "pipeline.lite.canopy"]
                 + (["pipeline.lite.loop"] if getattr(ctx, "loop", 0) else []))
    P.outputs = ["scene/map.json"]
    # a loop round: lite about 10 min per 10 s window (2 000-step re-fit + evals), full about 3 min (LOOP.md)
    P.est_s = (12 if full else 120) * (b - a) + getattr(ctx, "loop", 0) * (18 if full else 60) * (b - a)
    P.key = dict(windows=wins, loop=getattr(ctx, "loop", 0))
    if getattr(ctx, "init", "depth") != "depth":   # only then: existing receipts stay valid
        P.key["init"] = ctx.init
    return P


def merge_maps(scene, n, run):
    tiles, t_end = [], 0.0
    for k in range(n):
        d = scene / "splat" / f"w{k:02d}"
        m = json.loads((d / "map.json").read_text())
        t_end = max(t_end, m.get("t_end", 0))
        for t in m["tiles"]:
            t = dict(t, id=f"w{k:02d}_{t['id']}", file=f"splat/w{k:02d}/{t['file']}")
            tiles.append(t)
    doc = json.loads((scene / "splat/w00/map.json").read_text())
    doc.update(tiles=tiles, t_end=t_end)
    (scene / "map.json").write_text(json.dumps(doc, indent=1))
    run.say(f"  map.json: {len(tiles)} tiles from {n} windows")


def plan_surface(ctx):
    P = Plan()
    if not ctx.surface:
        P.skip = "optional: --surface (photo-coloured TSDF mesh, pipeline/semantics/surface.py)"
        return P
    P.steps.append(Step("surface: TSDF near/far mesh with photo colours", ctx.m(
        "pipeline.semantics.surface", "--root", ctx.root, "--scene", ctx.scene, "--cams", ",".join(ctx.cams()),
        *ctx.tw())))
    P.modules = ["pipeline.semantics.surface"]
    P.outputs = ["scene/semantics/surface.json"]
    P.est_s = 60 + 6 * ctx.seconds()
    return P


def plan_mapdata(ctx):
    P = Plan()
    if not ctx.gps():
        P.skip = "no GPS in this source (map data is only fetched for drives with SEI GPS)"
        return P
    mod = next((m for m in ("pipeline.mapdata", "pipeline.mapdata.build", "pipeline.mapdata.run")
                if (REPO / m.replace(".", "/")).with_suffix(".py").is_file()
                or (REPO / m.replace(".", "/") / "__main__.py").is_file()), None)
    if mod is None:
        P.skip = "pipeline/mapdata (Task M) has no entry point on this branch yet"
        return P
    P.steps.append(Step("mapdata: OSM / Overture / 3DEP around the GPS track, aligned to the semantic map",
                        ctx.m(mod, "--root", ctx.root, "--scene", ctx.scene)))
    P.modules = [mod]
    P.outputs = ["scene/mapdata/mapdata.json"]
    P.est_s = 120
    return P


def plan_vobj(ctx):
    """VOBJ (pipeline/lite/vobj.py): every vehicle with enough views (>= 12, >= 2 sides) as one object refined
    over the whole drive: canonical splats in its own frame from a body template, fitted to all its views at once
    with its track; scene/vehicles/obj/<id>.ply + objects.json `vobj`. On with --demo (or --vobj), off with
    --no-vobj; the vehicles without enough views keep the clean template + photo faces."""
    P = Plan()
    on = getattr(ctx, "vobj", None)
    if on is False or (on is None and not ctx.demo):
        P.skip = "optional: --demo or --vobj (vehicle objects; pipeline/lite/vobj.py)"
        return P
    ms = _metalsplat(ctx)
    if not ms:
        P.skip = "MetalSplat not found (pipeline/lite/SPLAT.md setup; or --metalsplat DIR)"
        return P
    P.steps.append(Step("vobj: vehicle objects (evidence crops, template init, joint fit with the track, mirror "
                        "completion, export scene/vehicles/obj)",
                        ctx.m("pipeline.lite.vobj", "all", "--root", ctx.root, "--scene", ctx.scene),
                        env=dict(PYTHONPATH=str(ms))))
    P.modules = ["pipeline.lite.vobj"]
    P.outputs = ["work-vobj/evidence.json", "work-vobj/fit.json"]
    P.est_s = 60 + 50 * ctx.seconds()
    return P


def plan_backdrop(ctx):
    """--demo only (V8): the far-field photographic backdrop (pipeline/lite/backdrop.py): ibr.json + backdrop/,
    the treelines, buildings and horizon beyond the splats' ~80 m, drawn by the viewer's photo layers."""
    P = Plan()
    if not ctx.demo:
        P.skip = "optional: --demo (far-field photo backdrop, scene/ibr.json; pipeline/lite/backdrop.py)"
        return P
    P.steps.append(Step("backdrop: far-field photo curtains every 8 m (scene/ibr.json, scene/backdrop/)",
                        ctx.m("pipeline.lite.backdrop", "--root", ctx.root, "--scene", ctx.scene, *ctx.tw())))
    P.modules = ["pipeline.lite.backdrop"]
    P.outputs = ["scene/ibr.json"]
    P.est_s = 20 + 9 * ctx.seconds()
    return P


def plan_publish(ctx):
    P = Plan()
    P.steps.append(Step("drive.json from the timeline + poses", [
        ctx.py, str(REPO / "pipeline/scene/export_drive.py"), ctx.root, ctx.name, "--out", ctx.scene,
        *(["--place", ctx.place] if getattr(ctx, "place", None) is not None else [])]))
    # V14: the scene's own colour grade (front-lens photo layers -> the six lenses' consensus white balance),
    # scene/grade.json, which the viewer's Natural grade uses instead of its live road estimate
    P.steps.append(Step("grade.json: per-scene white balance from the scene's own photographs",
                        ctx.m("pipeline.lite.scene_grade", "--root", ctx.root, "--scene", ctx.scene, *ctx.tw())))
    P.steps.append(Step(f"rig.json, map.json, build.json; link {ctx.scenes / ctx.name}; scenes/index.json",
                        fn=lambda run: publish(ctx, run)))
    P.modules = ["pipeline.scene.export_drive", "pipeline.build.stages", "pipeline.lite.scene_grade"]
    P.outputs = ["scene/drive.json", "scene/rig.json"]
    P.est_s = 5
    return P


def publish(ctx, run):
    sc = ctx.scene
    shutil.copy2(ctx.root / "calib/rig.json", sc / "rig.json")
    if not (sc / "map.json").is_file():   # no splats: an empty tile list (the photo ground + layers still draw)
        (sc / "map.json").write_text(json.dumps(dict(t_end=ctx.duration() or 0.0, tiles=[]), indent=1))
    a, b = ctx.span()
    rec = {}
    for p in sorted((ctx.root / "build/receipts").glob("*.json")):
        r = json.loads(p.read_text())
        rec[r["stage"]] = dict(status=r.get("status"), wall_s=r.get("wall_s"), skip=r.get("skip"))
    (sc / "build.json").write_text(json.dumps(dict(
        format="dashsplat-build", version=1, name=ctx.name, tier=ctx.tier, source=ctx.src.kind,
        window=[a, b], cameras=ctx.cams(), gps=ctx.gps(), stages=rec), indent=1))
    ctx.scenes.mkdir(parents=True, exist_ok=True)
    link = ctx.scenes / ctx.name
    if link.is_symlink():
        link.unlink()
    if not link.exists():
        link.symlink_to(sc.resolve())
    elif link.resolve() != sc.resolve():
        raise SystemExit(f"{link} exists and is not this build's scene; pick another --name")
    write_index(ctx.scenes)
    run.say(f"  scene {link} -> {sc}")


def write_index(scenes):
    """scenes/index.json in deploy/serve.ts's listScenes() form, for static hosts (serve.ts lists live)."""
    out = []
    for d in sorted(Path(scenes).iterdir()):
        if not (d / "drive.json").is_file():
            continue
        try:
            m = json.loads((d / "map.json").read_text())
            tiles = m.get("tiles") or []
        except (OSError, ValueError):
            tiles = []
        out.append(dict(name=d.name, url=f"/scenes/{d.name}/", hasMap=len(tiles) > 0, tiles=len(tiles),
                        splats=sum(t.get("count", 0) for t in tiles)))
    (Path(scenes) / "index.json").write_text(json.dumps(dict(scenes=out), indent=1))


STAGES = [
    ("ingest", plan_ingest, "decode, frame tables, keyframes"),
    ("rig", plan_rig, "camera rig"),
    ("sync", plan_sync, "camera clocks"),
    ("poses", plan_poses, "ego trajectory"),
    ("pose_refine", plan_pose_refine, "visual pose refinement (optional)"),
    ("perceive", plan_perceive, "semantic labels + metric depth"),
    ("lens", plan_lens, "lens artefact masks (raindrops, dirt, vignette)"),
    ("depth", plan_depth, "multi-view depth (full tier)"),
    ("atlas", plan_atlas, "photo ground atlas"),
    ("semantics", plan_semantics, "voxels, objects, lanes, vehicles, export"),
    ("instances", plan_instances, "poles / signs / lights in 3D"),
    ("ground3d", plan_ground3d, "5 cm ground, 3D photo atlas, textured curbs (--demo)"),
    ("splats", plan_splats, "Gaussian splats"),
    ("surface", plan_surface, "TSDF surface (optional)"),
    ("mapdata", plan_mapdata, "OSM / Overture / 3DEP (GPS only)"),
    ("vobj", plan_vobj, "vehicle objects refined over the drive (--demo)"),
    ("backdrop", plan_backdrop, "far-field photo backdrop (--demo)"),
    ("publish", plan_publish, "viewer scene"),
]
NAMES = [s[0] for s in STAGES]
