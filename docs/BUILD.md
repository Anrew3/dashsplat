# One-command builder: `python -m pipeline.build`

Footage in, viewer scene out. The builder finds out what kind of footage it got, runs the existing stages in
order (it calls their CLIs; no stage logic lives in `pipeline/build/`), keeps a receipt per stage so a rerun
resumes, and publishes a scene folder the viewer opens.

```sh
py=.venv/bin/python
$py -m pipeline.build ~/TeslaCam/SavedClips/2026-01-02_03-04-05 --name my-drive               # lite (this Mac)
$py -m pipeline.build ~/Downloads/HW3_Video/Video_1 --name hw3 --dry-run                       # plan only
$py -m pipeline.build ../datasets/tesla-fsd-drive-5min --name hf --window 20 30 --resume       # resume / window
$py -m pipeline.build <clips> --name x --tier full --dry-run                                   # GPU tier plan
bun deploy/serve.ts viewer/dist ../dashsplat-work/scenes 8090 127.0.0.1    # then http://127.0.0.1:8090/?scene=x
```

Options: `--tier lite|full`, `--window T0 T1` (seconds on the drive clock), `--stages a,b` (run only these),
`--resume` (skip stages whose receipt matches), `--dry-run`, `--cams front=FILE,back=FILE,...` (app exports),
`--group NAME` (TeslaCam without SEI), `--rig calib/rig.json` (a calibrated rig instead of the prior), `--vehicle KEY` (calibration library entry as the rig prior and refine priors, merged back after an accepted refinement; `--no-calib-learn` to only read; docs/CALIBRATION.md),
`--splats / --no-splats`, `--surface`, `--no-refine`, `--no-instances`, `--side-every K`, `--work DIR`
(default `../dashsplat-work` or `$DASHSPLAT_WORK`), `--root`, `--scenes`, `--metalsplat DIR`, `--min-free-gb 20`.

Layout: everything for one build lives in `<work>/<name>/` (the usual `$RS` layout: `data/`, `calib/`, `poses/`,
`depth/`, `masks/`, `maps/`, `scene/`), plus `build/build.log` (the one log: runner lines and every child's
output), `build/receipts/<stage>.json`, `build/source.json`, `build/camera_map.json` (app exports) and `report/`
(preview PNGs of the stages; private footage stays out of git). The scene is `<work>/<name>/scene/`, linked as
`<scenes>/<name>`; `<scenes>/index.json` is rewritten in the form `deploy/serve.ts` serves (for static hosts).

## Sources

| detected as | how | ingest | clock | poses | GPS / map data |
|---|---|---|---|---|---|
| TeslaCam with SEI (HW4 six / HW3 four cameras) | `<YYYY-MM-DD_HH-MM-SS>-<camera>.mp4`, Tesla SEI with a frame seq in the front stream | `pipeline/ingest/ingest.py` (every frame, 2 workers) | SEI frame seq | telemetry dead reckoning (`hf_dataset.write_planar_poses`) | yes, if the SEI has lat/lon |
| TeslaCam without SEI (HW3 four) | same names, no SEI | `video_only.py`, one `--group` | yaw-rate match (`vo.py sync`) | visual odometry (`vo.py`) | no |
| Tesla-app export | unlabelled MP4s | `video_only.py` | yaw-rate match | visual odometry | no |
| Hugging Face dataset | `videos/metadata.jsonl` + `data/telemetry.parquet` | `hf_dataset.py` (keyframe JPEGs of the window) | dataset frame_seq_no | telemetry dead reckoning | no (removed by the uploader) |

App exports: the cameras are identified from image cues (`pipeline/build/camid.py`): static bodywork on the image's
left / right edge (repeaters), the static hood band at the bottom and an expanding optical flow (front), a
contracting flow (back). The table is printed every time; `--cams` overrides it. On the HW3 clips it gives the same
map that was checked by eye (front, left / right repeater, back; margin 0.83 to the next-best assignment, 5 s).

Privacy: only the video streams are read (packets and decoded frames). Container metadata, including the
QuickTime location tag, and TeslaCam `event.json` files are never opened, printed or copied.

## Stage graph

`ingest -> rig -> sync -> poses -> pose_refine -> perceive -> lens -> depth -> atlas -> semantics -> instances ->
ground3d -> splats -> surface -> mapdata -> backdrop -> publish`

| stage | lite (this Mac) | full (NVIDIA GPU) |
|---|---|---|
| ingest | see Sources; HF keyframes every 1 m | keyframes every 0.5 m |
| rig | `--rig` or `calib/rig.json` beside the clips; `--vehicle KEY`: calibration library prior (masks only from `rig_prior --no-refine`, no photometric refinement); else `rig_prior` (HW4 Model Y prior + ground refinement over the window; app exports: `--profile hw3-app`, refined later by `vo.py calib`). HW3 TeslaCam (1280x960) has no prior: needs `--rig` | same |
| sync | SEI / dataset: done at ingest (skipped with a note); video only: `vo.py --steps seg,track,sync` | same |
| poses | telemetry: done at ingest; video only: `vo.py --steps init,ba,calib,ba2,write,check` | same |
| pose_refine | `pipeline/lite/refine.py` (Task Q). Acceptance gate: refined poses replace the input only if the median reprojection (not the inlier RMS, whose 5-sigma cut moves with the fit) improves AND every 8 s of heading change is within 5 deg of the input and the path length within 1.5 % (lane-dash period within 1.5 % when measured); otherwise the input poses and rig stay, the refined ones go to `poses/ego_refined.npz` / `calib/rig_refined.json` and the reasons to `calib/sync.json` (`adopted`, `acceptance`) | same |
| ground3d | `--demo` only: `heightfield.py` (5 cm heights, curbs) -> `ground3d.py` (photo atlas at real heights, replaces scene/ground) -> `texmesh.py` (textured curbs, no facades) | same |
| perceive | `perceive.py` Mask2Former Vistas + DA-V2-Small, side lenses every 2nd keyframe | GPU, every keyframe |
| lens | V14: `lite/lens_artefacts.py`, per-lens static image artefacts (raindrops, dirt, vignette edges that stay put in the image while the predicted scene motion crosses them) -> `masks/lens/`, left out by the atlas, backdrop, splat fit, splat_eval and vehicle textures; ~0.25 s per keyframe view; `report/lens_artefacts.png` | same |
| perceive | `perceive.py` Mask2Former Vistas (native 1448 px pass, fp16, 2 frames per forward pass) + DA-V2-Small, pipelined I/O, side lenses every 2nd keyframe (docs/PERFORMANCE.md M3, M10) | GPU, every keyframe |
| depth | (skipped) | GPU: `run_depth.py --model auto --scale road` (DA3 posed + MapAnything) |
| atlas | `ipm_atlas.py --refine-pitch` | same |
| semantics | `semantics.run` (fuse with lite depth sigmas, objects, lanes, export, vehicles) | same |
| instances | `instances.py` poles / signs / lights from keyframes (`--ratio 0.75`); trees are left to the splats | GPU, `--video` every native frame (HF) |
| splats | only with `--window` <= 20 s or `--splats` (90-120 s of compute per driving second here); MetalSplat, auto steps (18 x the window's training views, 5 000-10 000) with the quality-pass defaults (`--colour render --opacity-reg 0.01 --ground-flat 1 --pose-refine 0 --sync 1 --sky-min-elev -2`, `lite/SPLAT.md` V1 / V4 / V7) | GPU: `splat_fit --device cuda --steps 30000 --max-points 3000000`, 10 s windows merged into one `map.json` |
|  | longer spans: 10 s windows, each window then keeps only what the car passes inside it (`lite/splat_cull.py`, rule `own`; V13: the windows' far-seen fringes overlapped as haze and dark smoke) before the tile lists merge | same |
| surface | `--surface` only | same |
| mapdata | only for SEI drives with GPS and when `pipeline/mapdata` (Task M) has an entry point; never without GPS | same |
| backdrop | `--demo` only: `lite/backdrop.py`, far-field photo curtains every 8 m (`scene/ibr.json`, `scene/backdrop/`, ~2 MB per driving second, ~12 s of compute per driving second, 1.7 GB RSS); the viewer draws them with its photo layers. V14: holes a mover left (a lead truck the lenses never saw past) are inpainted from the scenery around instead of showing the sky through a vehicle-shaped window | same |
| publish | `drive.json` (`pipeline/scene/export_drive.py`, origin 0,0 without GPS), `grade.json` (V14, `lite/scene_grade.py`: the viewer's Natural-grade white balance from the scene's own photographs), `rig.json`, `map.json` (empty tile list without splats), `build.json`, scenes link + index | same |

Parallel CPU work inside a stage (docs/PERFORMANCE.md M11-M15, all byte-identical to serial): atlas / ground3d tiles
and the lane-pitch search on `RS_ATLAS_WORKERS` (2) forked workers, instances on `RS_INSTANCE_WORKERS` (2); ground3d
reuses the atlas stage's `scene/ground/pitch.json`. Every child runs under `nice -n 10` with 2 math threads, in its own process group, with the Hugging Face hub
offline in the lite tier (cached weights only). Before each stage the resource watchdog is read: at `CRIT` the
stage waits; while a stage runs a `CRIT` reading pauses it (SIGSTOP) until the level drops (SIGCONT). The splat
fitter's own swap guard (exit 3) is resumed automatically with `--resume 1` once the machine is quiet. Free disk
below `--min-free-gb` (20) stops the build. Ctrl-C stops the running child; nothing is left behind.

Receipts: `inputs_hash` chains the stage's commands (with paths normalised, so a pod computes the same hash), the
source fingerprint (file names, sizes, mtimes), the source code of the modules the stage calls and the previous
stage's hash. `--resume` skips a stage whose hash matches and whose outputs exist; anything changed upstream
re-runs the rest. Progress: a line per minute per stage with elapsed / estimate and the total ETA (estimates from
the rates measured below).

## Full tier on a rented GPU

`--tier full` runs the CPU stages here (ingest, rig, sync, poses, pose refinement), stops at the first GPU stage
and prints the RunPod command, writing `build/pod-args.json`. It never starts a pod: the owner approves spending.
The command uses `pipeline/cuda/run_pod.py` with the new `RS_PROFILE=build` (same budget guards and self-delete as
the drive profile), streams the build root (and, for the public HF dataset, the dataset) to the pod, and runs
`pipeline/cuda/build_worker.sh`: `setup-drive.sh`, then `python -m pipeline.build build-input/<name> --tier full
--resume` (the source is re-loaded from `build/source.json`; the CPU stages are cache hits), then returns
`scene-<name>.tar`. For private footage the printed command says that the extracted frames (not the original
files) go to the rented machine. The gsplat adapter and this pod profile have not been run (no CUDA here).

## Measured (this 16 GB Mac, shared with other jobs; watchdog OK, load 3-6, swap ~70 %)

Wall time per stage, `nice -n 10`, two math threads, the two builds running at the same time:

| stage | HF dataset, t = 20-30 s (`--window 20 30`, 6 cameras) | HW3 app export, whole 30 s clip (4 cameras) |
|---|---:|---:|
| ingest | 17 s (keyframe JPEGs of the window) | 8 s (every frame) |
| rig | 4 m 53 s (prior + refinement over 20-30 s) | 1 s (hw3-app prior) |
| sync | (SEI-free shared clock) | 8 m 52 s (`vo` seg, track, sync) |
| poses | (dead reckoning at ingest) | 15 m 27 s (`vo` init ... check) |
| pose_refine | skipped (not on main yet) | skipped |
| perceive | 7 m 48 s | 7 m 45 s |
| atlas | 3 m 19 s (141 tiles, 1.1 MB) | 1 m 08 s (358 tiles) |
| semantics | 28 s: 126 991 voxels, 33 objects, 139 lane lines, 61 tracks | 24 s: 229 910 voxels, 76 objects, 121 lane lines, 84 tracks |
| instances | 39 s: 7 observed, 6 fallback, 20 rejected of 33 | 1 m 28 s: 17 observed, 27 fallback, 29 rejected of 76 |
| splats | 20 m 29 s with `--splats` (MetalSplat, 10 000 steps, 556 k splats, held-out PSNR 24.4 dB raw pose / 25.0 aligned, RSS 2.8 GB, no swap growth) | skipped (30 s > 20 s window) |
| publish | 1 s | 1 s |
| **total** | **17 m 25 s** without splats, + 20 m 30 s for the splats | **35 m 14 s** of stage time (first run; a `--resume` after a failed atlas re-ran only atlas ... publish in 3 m 02 s) |

Disk: 660 MB (HF window, incl. splat tiles 31 MB) and 650 MB (HW3, every frame as JPEG). Resume: rerunning with
`--resume` printed `cached` for every finished stage and took under a second per stage. Both scenes open in the
viewer (`scenes/hf-p`, `scenes/hw3-p`): photo atlas, vehicles and, in Clean mode, voxels, poles, signs and lane
lines; the HF window also streams its splats in Live mode.

Fixes found by these runs (outside `pipeline/build/`): `vo.py step seg` broke when perceive's default head became
Mask2Former (it now asks for SegFormer explicitly); `ipm_atlas.py --refine-pitch` crashed on four-camera rigs
(looked up pillar keyframes); `perceive.py` and `instances.py` prefer CUDA when present (GPU tier);
`hf_dataset.py` exposes `write_planar_poses` and a `cams` argument to `write_keyframes` (output unchanged, tests
pass) so the SEI path reuses them; `ingest.py` takes `RS_INGEST_WORKERS` (default 12 unchanged);
`export_drive.py` accepts `--out` and sources without GPS / CAN signals.

Not run here: TeslaCam with SEI beyond ingest (no such footage on this machine; a synthetic SEI fixture,
`pipeline/build/tests/teslacam_fixture.py`, checks detection, ingest, dead reckoning, keyframes and resume), the
full tier's GPU stages and the pod profile. Tests: `.venv/bin/python -m pytest pipeline/build/tests -q` (8, 3 s).
