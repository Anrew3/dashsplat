"""Declarative plan for one focused RunPod session whose purpose is to make the MAC version better and faster.

    python -m pipeline.cuda.session.plan                         # dry run: jobs, schedule, cost, guardrails
    python -m pipeline.cuda.session.plan --gpu A100-80-PCIe --cloud community --max-hours 3 --cap 10
    python -m pipeline.cuda.session.plan --skip nurec_fixer --json plan.json   # the file the pod runner executes

Nothing here touches the network. Every number is a planning estimate with its basis written next to it
(measurements from pipeline/cuda/README.md, PROFILE.md, ROUND3.md, pipeline/lite/SPLAT.md, LOOP.md, research/13);
the pod's receipts replace them after the session (RUNBOOK.md "After the session").

Scheduling: two GPU lanes run at once on one 48 GB card ("A": the reference build and the Difix work, up to ~30 GB;
"B": teachers and students, up to ~14 GB), research/08 + PERFORMANCE.md "Concurrent jobs". A job starts when its
lane is free and its `needs` are done. If the schedule does not fit `--max-hours` (with a 5 % reserve) or the cap,
the lowest-value optional jobs (highest `value` number) and their dependants are dropped, and the dry run says so.
At run time the pod runner is deadline-aware as well (pod/jobs.py): it starts no job whose time box would end after
max_hours - 15 min, and at that point it stops running jobs (they checkpoint), packages and reports done, so the
guards' hard stop never lands before the results are packed.
"""
import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

LOCK = json.loads((Path(__file__).with_name("lock.json")).read_text())

# $/h per GPU, RunPod pricing page fetched 2026-11-25 (research/08 section 6), billed per second.
# speed: throughput relative to an L40S for this workload [inference, research/08 table; replace after a session].
PRICES = {
    "L40S":         dict(gpu_id="NVIDIA L40S", vram=48, secure=1.09, community=0.79, speed=1.0),
    "A100-80-PCIe": dict(gpu_id="NVIDIA A100 80GB PCIe", vram=80, secure=2.09, community=1.19, speed=1.4),
    "A100-80-SXM":  dict(gpu_id="NVIDIA A100-SXM4-80GB", vram=80, secure=2.19, community=1.39, speed=1.5),
    "H100-PCIe":    dict(gpu_id="NVIDIA H100 PCIe", vram=80, secure=2.89, community=1.99, speed=2.0),
    "H100-SXM":     dict(gpu_id="NVIDIA H100 80GB HBM3", vram=80, secure=4.39, community=2.69, speed=2.5),
    "RTX4090":      dict(gpu_id="NVIDIA GeForce RTX 4090", vram=24, secure=0.89, community=0.34, speed=0.8),
    "A6000":        dict(gpu_id="NVIDIA RTX A6000", vram=48, secure=0.69, community=0.33, speed=0.55),
}
VOLUME_RATE = 0.10 / 720      # $/GB-hour, pod volume / container disk while running (research/08)
NETWORK_VOLUME_RATE = 0.07    # $/GB-month (research/08); not used by default, see PERFORMANCE.md


@dataclass(frozen=True)
class Job:
    id: str
    title: str
    purpose: str
    lane: str            # "A" | "B" (GPU lanes that may overlap) | "setup" (exclusive, first)
    gpu_min: float       # estimated wall minutes on an L40S
    vram_gb: float
    value: int           # 1 = most valuable; 0 = mandatory plumbing
    needs: tuple = ()
    envs: tuple = ()
    models: tuple = ()
    outputs: tuple = ()  # what comes back to the Mac (all under /workspace/out/<id>/)
    basis: str = ""
    mac_gain: str = ""   # what the Mac gets from it
    checkpoint: str = "" # how an interruption resumes

    @property
    def timebox_min(self):
        """Hard per-job timeout: 1.6 x estimate + 5 min (the job is killed, the plan continues without it)."""
        return round(self.gpu_min * 1.6 + 5)


JOBS = [
    Job("bootstrap", "pod setup: envs, pinned weights, HF dataset", "everything later jobs import", "setup", 22, 0, 0,
        envs=(".venv", "envs/genfill", "envs/student"),
        models=("m2f_vistas", "segformer_b2_city", "dav2_small", "moge2_vitl", "da3_giant", "depthpro2", "difix_ref",
                "sd_turbo"),
        basis="setup-drive.sh (apt + Ceres + gsplat JIT ~6 min, SPLAT.md) + ~25 GB weights + 1.7 GB dataset over "
              "the datacenter link; image pull excluded (billed from pod start, counted in the 'boot' overhead)",
        checkpoint="each env / model / dataset has its own .ok marker in /workspace/state; a rerun skips done parts"),
    Job("smoke", "smoke test on the pod", "catch API/version surprises in minutes, before paid hours", "setup", 4, 8, 0,
        needs=("bootstrap",), envs=(".venv", "envs/student", "envs/genfill"),
        outputs=("smoke.json",),
        basis="imports, CUDA, 1 gsplat forward/backward vs the MPS-free reference, 1 image per teacher, 1 student step, "
              "Difix train --help flag check",
        checkpoint="stateless"),
    Job("frames", "2 fps keyframes of all 6 cameras, 5 clips (public HW4)", "teacher/student inputs", "B", 6, 0, 0,
        needs=("bootstrap",), envs=("envs/student",), outputs=("frames_index.json",),
        basis="PyAV threaded decode of 30 MP4s (64 800 frames decoded, 3 600 kept); CPU-bound on the pod's vCPUs",
        checkpoint="one done-marker per (clip, camera)"),
    Job("teach_seg", "Mask2Former Swin-L Vistas soft labels (top-4, 1/4 res)", "DSEG supervision", "B", 14, 10, 1,
        needs=("frames", "smoke"), envs=("envs/student",), models=("m2f_vistas",),
        outputs=("teach_seg_stats.json", "previews/"),
        basis="A40 masks 0.843 s per 6-camera keyframe = 0.14 s/frame (pipeline/cuda/README.md) x 3 600 frames = "
              "8.4 min; + soft-label extraction and writes",
        checkpoint="one .npz per frame; existing files are skipped"),
    Job("dseg", "DSEG: SegFormer-B2 student distilled from the Vistas teacher", "Vistas-quality masks at SegFormer "
        "speed on the Mac (research/13 D.1)", "B", 35, 14, 1, needs=("teach_seg",), envs=("envs/student",),
        models=("segformer_b2_city",),
        outputs=("dseg/model.safetensors", "dseg/config.json", "dseg/metrics.json", "dseg/STUDENT_CARD.md", "previews/"),
        basis="8 000 steps, batch 8, 1024x512 crops, bf16 [inference: ~4 it/s on L40S for a 27 M SegFormer]",
        mac_gain="perceive at 0.3 s/frame with thin classes (poles/curb/paint) near the 8.6 s EoMT / 0.28 s M2F teacher",
        checkpoint="last.pt every 500 steps (model, optimiser, schedule, step, RNG); resumes on restart"),
    Job("teach_depth", "teacher depth: MoGe-2-L + DA3-Giant + Depth Pro 2, fused", "DDEPTH supervision", "B", 30, 14, 2,
        needs=("frames", "smoke"), envs=("envs/student", ".venv"), models=("moge2_vitl", "da3_giant", "depthpro2"),
        outputs=("teach_depth_stats.json", "previews/"),
        basis="1 800 frames (1 fps) x (MoGe-2-L ~0.1 s + DA3-Giant ~0.35 s + Depth Pro 2 ~0.5 s) [inference from "
              "official A100 latencies, research/13 A.1]",
        checkpoint="one .npz per frame; existing files are skipped"),
    Job("ddepth", "DDEPTH: DA-V2-Small student on fused teacher depth", "sharper, rig-consistent depth on the Mac "
        "(research/13 D.2)", "B", 25, 12, 2, needs=("teach_depth",), envs=("envs/student",), models=("dav2_small",),
        outputs=("ddepth/model.safetensors", "ddepth/config.json", "ddepth/metrics.json", "ddepth/STUDENT_CARD.md"),
        basis="6 000 steps, batch 8, 518x798, bf16 [inference: 25 M ViT-S]",
        mac_gain="same 25 M model and cost as today's perceive depth, trained on our rig",
        checkpoint="last.pt every 500 steps"),
    Job("ref60", "full-quality reference build, 60 s HW4 (20-80 s)", "the target the Mac lite build aims at; source "
        "of render/photo pairs", "A", 105, 28, 1, needs=("smoke",), envs=(".venv",),
        outputs=("ref60/scene/", "ref60/eval/", "ref60/receipts/"),
        basis="splats 12-20 min per 10 s window at 30 000 steps / 3 M gaussians (SPLAT.md GPU plan) x 6 + perceive, "
              "depth, instances, atlas (~20 min, builder estimates)",
        mac_gain="held-out PSNR / road_eval targets, a scene to compare side by side, settings that transfer",
        checkpoint="pipeline.build receipts (--resume) and splat_fit --resume 1 per window"),
    Job("difix_pairs", "render<->photo pairs from Mac-like fits", "Difix LoRA data (research/13 C.3)", "A", 16, 8, 3,
        needs=("ref60",), envs=(".venv",), outputs=("difix_pairs/stats.json", "previews/"),
        basis="3 windows of the lite recipe (auto steps, 724 grid) on gsplat ~3 min each + rendering held-out and "
              "training views",
        checkpoint="per window; pairs.json written last"),
    Job("difix_lora", "Difix-ref adapted to our renders", "better redraw on the Mac (MACGEN, LOOP)", "A", 40, 16, 3,
        needs=("difix_pairs",), envs=("envs/genfill",), models=("difix_ref", "sd_turbo"),
        outputs=("difix_lora/adapter.safetensors", "difix_lora/metrics.json", "previews/"),
        basis="5 000 steps of the Difix recipe (512 px, batch 1) [inference ~3 it/s on L40S bf16]",
        mac_gain="same Difix-ref cost on MPS, tuned to our artefacts; gate: held-out LPIPS better, PSNR within 0.3 dB",
        checkpoint="Difix checkpoint every 500 steps; restart resumes from the newest"),
    Job("nurec_fixer", "Instant NuRec + NVIDIA Fixer probe", "research/12 D.2: feed-forward init and Fixer timing", "B",
        25, 34, 4, needs=("difix_pairs",), envs=("envs/fixer",), models=("fixer", "instant_nurec"),
        outputs=("nurec_fixer/report.json", "previews/"),
        basis="Fixer 576x1024 ~0.13-0.26 s/frame measured (ROUND3.md), 5 min; NuRec: NCore V4 conversion untested, "
              "time-boxed to 20 min",
        checkpoint="none needed (short, exploratory)"),
    Job("package", "manifest + checksums of everything that goes back", "artifact sync", "setup", 3, 0, 0,
        needs=(), outputs=("MANIFEST.json",), basis="sha256 over /workspace/out", checkpoint="stateless"),
]
BY_ID = {j.id: j for j in JOBS}


@dataclass
class Guardrails:
    max_hours: float = 4.0         # hard wall clock from pod creation, then terminate
    cap_usd: float = 15.0          # projected spend (rate x elapsed + reserve) that triggers terminate
    idle_min: float = 10.0         # no progress (no job output, GPU < 5 %) for this long -> terminate
    finish_grace_min: float = 10.0 # after the plan finishes: time for the final sync, then the pod kills itself
    boot_deadline_min: float = 20.0  # SSH must answer by then (image pull), else terminate
    reserve_min: float = 5.0       # billing delay + delete latency kept under the cap
    max_rate: float = 1.30         # refuse a pod whose $/h (GPU + disk) is above this


@dataclass
class Session:
    gpu: str = "L40S"
    cloud: str = "community"       # community is 28 % cheaper; checkpoints make interruptions cheap (PERFORMANCE.md)
    interruptible: bool = False    # spot: price not in research/08; needs --rate, see PERFORMANCE.md
    container_gb: int = 80
    volume_gb: int = 150           # pod volume at /workspace: survives a spot stop; NOT a network volume
    boot_min: float = 8.0          # image pull + container start, billed
    guard: Guardrails = field(default_factory=Guardrails)
    jobs: list = field(default_factory=lambda: [j.id for j in JOBS])
    rate_override: float = 0.0

    @property
    def rate(self):
        if self.rate_override:
            return self.rate_override
        return PRICES[self.gpu][self.cloud] + (self.container_gb + self.volume_gb) * VOLUME_RATE


def closure(ids):
    """ids plus everything they need."""
    out, todo = set(), list(ids)
    while todo:
        j = todo.pop()
        if j in out:
            continue
        out.add(j)
        todo.extend(BY_ID[j].needs)
    return out


def dependants(jid, ids):
    out = {jid}
    changed = True
    while changed:
        changed = False
        for j in ids:
            if j not in out and any(n in out for n in BY_ID[j].needs):
                out.add(j)
                changed = True
    return out


def schedule(ids, speed=1.0, vram=48):
    """List schedule in plan order. 'setup' jobs run alone; lanes A and B overlap only while the two running jobs'
    VRAM estimates fit in 90 % of the card (otherwise the later job waits). -> rows, wall minutes, any overlap."""
    ids = [j.id for j in JOBS if j.id in ids]
    limit = vram * 0.9
    done_at, rows = {}, []
    lane_free = {"A": 0.0, "B": 0.0}
    setup_free = 0.0
    for i in [x for x in ids if x != "package"]:
        j = BY_ID[i]
        ready = max([done_at[n] for n in j.needs if n in ids], default=0.0)
        dur = j.gpu_min / (1.0 if j.id == "bootstrap" else speed)
        if j.lane == "setup":
            start = max(ready, setup_free, lane_free["A"], lane_free["B"])
            setup_free = lane_free["A"] = lane_free["B"] = start + dur
            lane = "setup"
        else:
            lane = j.lane
            start = max(ready, lane_free[lane], setup_free)
            while True:  # push past any job on the other lane that would not fit next to this one
                clash = [r for r in rows if r["lane"] not in (lane, "setup") and r["start"] < start + dur
                         and r["end"] > start and BY_ID[r["id"]].vram_gb + j.vram_gb > limit]
                if not clash:
                    break
                start = max(r["end"] for r in clash)
            lane_free[lane] = start + dur
        done_at[i] = start + dur
        rows.append(dict(id=i, lane=lane, start=round(start, 1), end=round(start + dur, 1), minutes=round(dur, 1)))
    end = max([r["end"] for r in rows], default=0.0)
    if "package" in ids:
        rows.append(dict(id="package", lane="setup", start=end, end=end + BY_ID["package"].gpu_min,
                         minutes=BY_ID["package"].gpu_min))
        end += BY_ID["package"].gpu_min
    overlap = any(a["lane"] != b["lane"] and "setup" not in (a["lane"], b["lane"]) and a["start"] < b["end"]
                  and b["start"] < a["end"] for a in rows for b in rows)
    return rows, end, overlap


def cost(sess, wall_min):
    hours = (wall_min + sess.boot_min) / 60
    return hours, hours * sess.rate


def build(sess, only=None, skip=()):
    """-> dict: the final plan (after trimming) with schedule, cost and what was dropped and why."""
    want = set(only) if only else set(sess.jobs)
    gone = set()
    for x in skip:
        gone |= dependants(x, set(BY_ID))
    want = (closure(want - gone) - gone) | {"bootstrap", "smoke", "package"}
    p = PRICES[sess.gpu]
    dropped = []
    limit_min = sess.guard.max_hours * 60 * 0.95 - sess.boot_min
    while True:
        rows, wall, overlap = schedule(want, p["speed"], p["vram"])
        hours, usd = cost(sess, wall)
        fits = wall <= limit_min and usd + sess.rate * sess.guard.reserve_min / 60 <= sess.guard.cap_usd * 0.9
        if fits:
            break
        optional = [j for j in JOBS if j.id in want and j.value > 0]
        if not optional:
            raise SystemExit(f"even the mandatory jobs do not fit: {wall:.0f} min, ${usd:.2f} "
                             f"(max {sess.guard.max_hours} h, cap ${sess.guard.cap_usd})")
        worst = max(optional, key=lambda j: (j.value, j.gpu_min))
        gone = dependants(worst.id, want)
        want -= gone
        dropped.append(dict(ids=sorted(gone), why=f"over budget ({wall:.0f} min / ${usd:.2f}); value {worst.value}"))
    for r in rows:
        r["usd"] = round(r["minutes"] / 60 * sess.rate, 2)
    return dict(session=dict(asdict(sess), rate=round(sess.rate, 4)), jobs=[asdict(BY_ID[r["id"]]) | {
                "timebox_min": BY_ID[r["id"]].timebox_min} for r in rows],
                schedule=rows, wall_min=round(wall, 1), billed_hours=round(hours, 2), usd=round(usd, 2),
                lanes_overlap=overlap, dropped=dropped, lock=dict(image=LOCK["image"]["ref"],
                                                                   dataset=LOCK["dataset"]))


def pod_spec(sess, name, public_key, selfguard_script):
    """The REST create body. The owner's API key is NOT in it; the pod uses RunPod's own injected pod key."""
    g = sess.guard
    return {
        "name": name,
        "imageName": LOCK["image"]["ref"],
        "gpuTypeIds": [PRICES[sess.gpu]["gpu_id"]],
        "gpuCount": 1,
        "cloudType": sess.cloud.upper(),
        "interruptible": sess.interruptible,
        "containerDiskInGb": sess.container_gb,
        "volumeInGb": sess.volume_gb,
        "volumeMountPath": "/workspace",
        "ports": ["22/tcp"],
        "supportPublicIp": True,
        "env": {"PUBLIC_KEY": public_key, "DS_MAX_S": str(int(g.max_hours * 3600)),
                "DS_IDLE_S": str(int(g.idle_min * 60)), "DS_GRACE_S": str(int(g.finish_grace_min * 60))},
        "dockerEntrypoint": ["/opt/nvidia/nvidia_entrypoint.sh"],
        "dockerStartCmd": ["/bin/bash", "-c", selfguard_script],
    }


def show(plan):
    s = plan["session"]
    g = s["guard"]
    out = [f"RunPod session plan (DRY RUN: nothing is started, no API is called)",
           f"  GPU {s['gpu']} {s['cloud']}{' interruptible' if s['interruptible'] else ''}: "
           f"${s['rate']:.3f}/h incl. {s['container_gb']} GB container + {s['volume_gb']} GB pod volume",
           f"  image {plan['lock']['image']}",
           f"  dataset {plan['lock']['dataset']['repo']}@{plan['lock']['dataset']['revision'][:10]} "
           f"({plan['lock']['dataset']['licence'].split(';')[0]}), downloaded ON the pod; nothing private is sent",
           "", f"  {'job':<12} {'lane':<5} {'start':>6} {'end':>6} {'min':>5} {'$':>6} {'box':>4}  value  what"]
    for r in plan["schedule"]:
        j = BY_ID[r["id"]]
        out.append(f"  {r['id']:<12} {r['lane']:<5} {r['start']:>6.0f} {r['end']:>6.0f} {r['minutes']:>5.0f} "
                   f"{r['usd']:>6.2f} {j.timebox_min:>4}  {j.value if j.value else 'must':>5}  {j.title}")
    out += ["", f"  wall {plan['wall_min']:.0f} min + boot {s['boot_min']:.0f} min = {plan['billed_hours']:.2f} h billed"
                f" -> ${plan['usd']:.2f}  (lanes A/B overlap: {'yes' if plan['lanes_overlap'] else 'no, serial'})"]
    for d in plan["dropped"]:
        out.append(f"  DROPPED {', '.join(d['ids'])}: {d['why']}")
    out += ["", "  guardrails (controller guard on the Mac AND pod/selfguard.sh on the pod, independent):",
            f"    terminate at {g['max_hours']} h wall clock, at projected ${g['cap_usd']:.2f} "
            f"(rate x elapsed + {g['reserve_min']:.0f} min reserve), after {g['idle_min']:.0f} min without progress,",
            f"    {g['finish_grace_min']:.0f} min after the plan finishes or fails, if SSH is not up within "
            f"{g['boot_deadline_min']:.0f} min, and if the controller vanishes for 10 min;",
            f"    refuse to create a pod above ${g['max_rate']:.2f}/h or when any other pod is running."]
    out += ["", "  basis of each estimate:"] + [f"    {j['id']}: {j['basis']}" for j in plan["jobs"]]
    return "\n".join(out)


def session_from_args(a):
    g = Guardrails(max_hours=a.max_hours, cap_usd=a.cap, idle_min=a.idle_min)
    s = Session(gpu=a.gpu, cloud=a.cloud, interruptible=a.interruptible, guard=g, rate_override=a.rate or 0.0)
    if s.rate > g.max_rate and not a.rate:
        g.max_rate = round(s.rate + 0.05, 2)  # an explicit pricier GPU choice raises the refusal threshold with it
    return s


def add_args(ap):
    ap.add_argument("--gpu", default="L40S", choices=sorted(PRICES))
    ap.add_argument("--cloud", default="community", choices=["community", "secure"])
    ap.add_argument("--interruptible", action="store_true", help="spot pod (needs --rate: spot prices vary)")
    ap.add_argument("--rate", type=float, help="$/h to plan with (spot, or a price change); GPU + disk")
    ap.add_argument("--max-hours", type=float, default=4.0)
    ap.add_argument("--cap", type=float, default=15.0, help="$ cap for this session (the owner's account limit is "
                                                            "the outer bound; keep this below it)")
    ap.add_argument("--idle-min", type=float, default=10.0)
    ap.add_argument("--only", help="comma list of jobs (their needs are added)")
    ap.add_argument("--skip", default="", help="comma list of jobs to leave out (their dependants go too)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(ap)
    ap.add_argument("--json", type=Path, help="write the plan (input of pod/jobs.py run-plan)")
    a = ap.parse_args(argv)
    if a.interruptible and not a.rate:
        ap.error("--interruptible needs --rate (spot prices are not in research/08)")
    sess = session_from_args(a)
    skip = [s for s in a.skip.split(",") if s]
    for x in skip + (a.only.split(",") if a.only else []):
        if x not in BY_ID:
            ap.error(f"unknown job {x!r} (known: {', '.join(BY_ID)})")
    plan = build(sess, only=a.only.split(",") if a.only else None, skip=skip)
    print(show(plan))
    if a.json:
        a.json.write_text(json.dumps(plan, indent=1))
        print(f"\nwrote {a.json}")
    return plan


if __name__ == "__main__":
    main()
