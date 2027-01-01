"""Run the whole semantic chain: voxel fusion -> static objects -> lanes -> viewer export.

    python -m pipeline.semantics.run --root $RS --scene <viewer scene dir> [--ground ground.json]
                                     [--truth <fixture>/truth] [fuse options, e.g. --stride 4]

Writes <root>/maps/semantics/{voxels.npz, fuse.json, static.json, lanes.json, vehicles.json, run.json},
<scene>/semantics/ and <scene>/objects.json (vehicles step, --no-vehicles to skip). `run.json` holds the wall
time of every step, the keyframe views selected / used by fuse (`views`,
`views_used`, `views_missing_semantic`, `views_missing_depth`) and, with --truth, the scores
(per-class voxel precision/recall, object matching, lane precision/recall by kind).
Unknown options are passed on to `fuse`.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.semantics import export as export_mod  # noqa: E402
from pipeline.semantics import fuse as fuse_mod  # noqa: E402
from pipeline.semantics import lanes as lanes_mod  # noqa: E402
from pipeline.semantics import objects as objects_mod  # noqa: E402
from pipeline.semantics import vehicles as vehicles_mod  # noqa: E402
from pipeline.semantics.common import atomic_write_json, compare_objects, compare_voxels, load_voxels  # noqa: E402


def find_ground(root, scene):
    for p in (Path(scene) / "ground/ground.json", Path(root) / "work/run/atlas/ground.json"):
        if p.is_file():
            return p
    raise FileNotFoundError("no ground atlas: pass --ground")


def run(root, scene, ground=None, truth=None, fuse_args=(), vehicles=None, paint_gate=True):
    root, scene = Path(root).resolve(), Path(scene).resolve()
    out = root / "maps/semantics"
    out.mkdir(parents=True, exist_ok=True)
    truth = Path(truth) if truth else None
    ground = Path(ground) if ground else find_ground(root, scene)
    timings, scores = {}, {}

    def step(name, fn):
        t = time.perf_counter()
        r = fn()
        timings[name] = round(time.perf_counter() - t, 2)
        print(f"[semantics] {name}: {timings[name]} s", flush=True)
        return r

    step("fuse", lambda: fuse_mod.main(["--root", str(root), *map(str, fuse_args)]))
    step("objects", lambda: objects_mod.main(["--root", str(root)]))
    step("lanes", lambda: lanes_mod.main(["--ground", str(ground), "--out", str(out / "lanes.json"),
                                                     *([] if paint_gate else ["--no-paint-gate"])]))
    doc = step("export", lambda: export_mod.export(root, scene))
    # tracked road users -> maps/semantics/vehicles.json + <scene>/objects.json (vehicles.py); default on when
    # there are instance or semantic masks to find them in
    if vehicles is None:
        vehicles = (root / "masks/dyn").is_dir() or (root / "masks/semantic").is_dir()
    if vehicles:
        step("vehicles", lambda: vehicles_mod.main(["--root", str(root), "--scene", str(scene)]))
    if truth:
        scores["voxels"] = compare_voxels(load_voxels(out / "voxels.npz"), load_voxels(truth / "voxels_truth.npz"))
        found = json.loads((out / "static.json").read_text())["objects"]
        scores["objects"] = compare_objects(found, json.loads((truth / "static_truth.json").read_text())["objects"])
        lanes = json.loads((out / "lanes.json").read_text())
        scores["lanes"] = lanes_mod.evaluate(lanes, json.loads((truth / "lanes_truth.json").read_text()),
                                             lanes_mod.load_mosaic(ground))
    fz = json.loads((out / "fuse.json").read_text())
    res = dict(timings_s=timings, total_s=round(sum(timings.values()), 2), voxel_count=doc["voxel"]["count"],
               views=fz.get("views"), views_used=fz.get("views_used"),
               views_missing_semantic=fz.get("views_missing_semantic"),
               views_missing_depth=fz.get("views_missing_depth"), scores=scores)
    atomic_write_json(out / "run.json", res, indent=1)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--scene", required=True, type=Path)
    ap.add_argument("--ground", type=Path, default=None)
    ap.add_argument("--truth", type=Path, default=None,
                    help="folder with voxels_truth.npz, static_truth.json, lanes_truth.json")
    ap.add_argument("--vehicles", dest="vehicles", action="store_true", default=None,
                    help="track road users (default: on when masks/dyn or masks/semantic exist)")
    ap.add_argument("--no-vehicles", dest="vehicles", action="store_false")
    ap.add_argument("--no-paint-gate", dest="paint_gate", action="store_false",
                    help="lanes: do not gate classical paint with the atlas's Vistas paint channel")
    a, rest = ap.parse_known_args(argv)
    r = run(a.root, a.scene, a.ground, a.truth, rest, a.vehicles, a.paint_gate)
    print(json.dumps({k: r[k] for k in ("timings_s", "total_s", "voxel_count", "views", "views_used")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
