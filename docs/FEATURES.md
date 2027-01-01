# Features: what exists, what the builder runs, what was tested

State of `main` plus task DEMO-1. Columns: **lite** = on by default in `python -m pipeline.build --tier lite`;
**demo** = on in `--tier lite --demo`; **real data** = run on real footage (hf5min = the Hugging Face Model Y HW4
dataset; HW3 app = the owner's Tesla-app clips, private); **fixture** = synthetic only. Q (pose refinement) and M
(map data) are not on main: their slots are kept.

`--demo` turns on: every side keyframe in perceive (`--side-every 1`), splats for the whole window (checkpointed,
windows of 10 s), instances, RF-DETR vehicles (when `dashsplat-work/venvs/b2` exists, else the mask detector with a
warning), SigLIP body type + Lab colour, photo-textured vehicles, the measured sky, paint-gated lanes. A failing stage is logged and the build still publishes.

| capability | code | lite | demo | flag | real data | known issue |
|---|---|---|---|---|---|---|
| ingest: HF dataset (keyframes, telemetry dead reckoning) | `ingest/hf_dataset.py` | yes | yes | `--window` | hf5min | no GPS (stripped by the uploader) |
| ingest: TeslaCam with SEI (HW4 6 / HW3 4 cams) | `ingest/ingest.py` | yes | yes | | fixture only (no such footage here) | untested on a real file |
| ingest: TeslaCam without SEI, app exports | `ingest/video_only.py` | yes | yes | `--group`, `--cams` | HW3 app | |
| camera identification (app exports) | `build/camid.py` | yes | yes | `--cams` overrides | HW3 app (margin 0.83) | 4 cameras only |
| rig prior + ground refinement | `lite/rig_prior.py` | yes | yes | `--rig` | hf5min, HW3 app | approximate; HW3 TeslaCam 1280x960 has no prior |
| sync: per-camera clock | `lite/vo.py sync` | video-only | video-only | | HW3 app | 9 min per 30 s clip |
| poses: dead reckoning / VO | `hf_dataset`, `lite/vo.py` | yes | yes | | both | VO 15 min per 30 s clip; planar z = 0 for the dataset |
| pose refinement (Task Q) | `lite/refine.py` | slot | slot | `--no-refine` | | not on main: skipped with a message |
| perceive: Mask2Former Vistas + DA-V2-Small | `lite/perceive.py` | yes (sides every 2nd) | yes, every keyframe | `--side-every`, `--seg-model` | hf5min, HW3 app | Vistas weights are non-commercial (owner decision); 450 side views had no depth with `--side-every 2` |
| perceive: native resolution (V11) | `lite/native.py`, `lite/v11_eval.py` | opt-in | opt-in | `--native`, `--tile 1024`, `--depth-model depthpro2-s\|depthpro2-b`, `--depth-width`, `--front-every`, `--depth-only`; `vehicles.py --rfdetr-tile 1024` | v11 bake-off on hf5min t=20-30 | Finding: the lite Vistas run is fed a 384x384 squash (HF processor default). One pass at 1448x938 fixes most of it (4 s/frame vs 0.7). Depth Pro 2 is research-only |
| self-training pilot (V12): 3D-map pseudo-labels + LoRA on Mask2Former, held-out gate | `lite/selftrain.py`, `lite/SELFTRAIN.md` | no | no | `--stage infer\|fuse\|labels\|train\|score\|sheets` | hf5min: train t=0-40, held-out t=42-60 + bake-off boxes | **adapter rejected**: +2 hand boxes but fatter masks (paint on-edge 0.90 -> 0.70, sign IoU -0.015); not wired into perceive / build. Held-out set is small (42 views) and its reference is the base model's own 3D map |
| paint masks (`masks/paint`) | `perceive.py`, `segmodels.py` | yes (Vistas only) | yes | | hf5min | 724 px wide: coarse |
| ipm_atlas: photo ground (+ paint channel `paint/<tile>.png`) | `lite/ipm_atlas.py` | yes | yes | `--refine-pitch` | hf5min, HW3 app | flat-ground assumption: tall things smear |
| fuse / objects / export | `semantics/fuse.py`, `objects.py`, `export.py` | yes | yes | | hf5min, HW3 app | monocular depth noise: voxels are thick |
| lanes (classical) gated by Vistas paint | `semantics/lanes.py` | yes | yes | `--no-paint-gate` | hf5min t = 20-30 s | dashes drawn solid by Vistas are not used for the class, only as a gate; road_edge count rises (see below) |
| vehicles: mask components + 3D tracker | `semantics/vehicles.py` | yes | fallback | `--detector mask` | hf5min, HW3 app | id splits on blob flicker (110 ids for 10-15 cars at 2D level) |
| vehicles: RF-DETR-Seg + 3D tracker | `semantics/vehicles.py --detector rfdetr` | no | yes (venv b2) | `--detector rfdetr` | hf5min t = 20-40 s | not truth-scored; Objects365 pretraining licence question (research/10 s0); ByteTrack is image-space and only in the bake-off, the 3D BEV tracker does the association |
| SigLIP 2 body type + Lab colour to names | `semantics/vehicle_id.py` | no | yes | | hf5min t = 20-30 s | type right on roughly 2 of 3; pillar crops are fisheye and noisy; make not estimated |
| vehicle track cleanup: road-direction yaw, parallax-checked parking, overlap merge, evidence, reprojection phantom check | `semantics/vehicles.py` | yes | yes | `--no-road-yaw`, `--merge-overlap 1`, `--no-phantom-check` | hf-p (hf5min t = 20-30 s) | far boxes are still the prior size; a lorry's box can sit ~0.5 m sideways |
| photo-textured vehicles (per-face atlas from the best views, mirrored unseen side) | `semantics/vehicle_tex.py`, `viewer/src/render/vehicles.ts` | no | yes | `?vehiclePhotos=0` | hf-p: 12 of 27 vehicles | box projection onto the model: car photos on a Model 3 body are approximate; sides seen only at grazing angles stay paint |
| measured sky (gradient + equirect from sky-masked pixels) | `lite/sky.py`, `viewer/src/render/sky.ts` | no | yes | `?skyModel=0` | hf-p: sky bands 45 -> 10 (0-255) off the photos | cameras see <= 25 deg; above that it is the fitted line, not observed |
| viewer vehicle catalog (pick by type, repaint) | `viewer/src/render/vehicleCatalog.ts` | viewer | viewer | | screenshot below | the catalog holds one CC-BY milk truck: sedans/SUVs keep the Model 3 / procedural body, repainted |
| instances (poles, signs, lights; trees left to splats) | `semantics/instances.py` | yes | yes | `--no-instances` | hf5min, HW3 app | few survive the vote (7 of 33 observed on hf window); shown in Clean mode only |
| splat_fit (MetalSplat) | `lite/splat_fit.py` | only window <= 20 s | whole window | `--splats/--no-splats`, `--metalsplat` | hf5min t = 20-30 s (held-out 22.98 dB / SSIM 0.780 on the fixed protocol `lite/splat_eval.py`, was 22.67 / 0.778; SPLAT.md "Quality pass") | 90-120 s per driving second (5 000 steps with the ground prior); 2.9 GB RSS; trees and the repeaters' near road stay soft |
| surface (TSDF, Real mode) | `semantics/surface.py` | no | no | `--surface` | hf5min t = 0-60 s | soft and noisy with monocular depth: off unless it helps |
| mapdata (Task M) | `pipeline/mapdata` | slot | slot | | | not on main; needs GPS |
| publish: drive.json (`place`), rig, map, build.json | `scene/export_drive.py` | yes | yes | `--place` | all | |
| viewer modes: Live (default, photo), Real, Clean, Stitched, Memory | `viewer/src/main.ts` | | | `?mode=` | hf-p, hw3-p | Real only with a surface; Clean with semantics |
| Live road compositing + Live layers | `viewer/src/render/liveConfig.ts`, `splatShader.ts`, `groundAtlas.ts`, `lite/road_eval.py` | | | `?road=a/b/c`, `?instances=live`, map.json `live` | hf-v5, demo-hw3 | default b: sharper paint (grad 0.44 to 0.78) but raw road PSNR -0.7 dB; the atlas banding is not fixed; instances off in Live (viewer README "Live road") |
| generative loop: novel probe views -> Improver (Null / Symmetry; Fixer on the GPU tier) -> down-weighted, coverage-masked pseudo-views -> warm re-fit -> real-view gate; `observed / predicted / generated` per splat | `lite/loop.py`, `lite/LOOP.md`, `splat_fit --init-npz --seeds --pseudo`, viewer `?gen=1` | no | no | `pipeline.build --loop N` (opt-in; full tier: FixerImprover) | hf5min t = 20-30 s, SymmetryImprover (see LOOP.md) | probe holes almost vanish, but the pseudo-views cost real-view PSNR against a plain re-fit; no round passed the gate; the Fixer path is untested (no CUDA here) |
| far-field photo backdrop (photo-layers v1 curtains every 8 m, beyond ~35-42 m) | `lite/backdrop.py`, `viewer/src/render/photo.ts` (unchanged), `lite/backdrop_eval.py` | no | yes (stage `backdrop`) | `?photo=off`, `?layers=` | hf-v8 (hf5min t = 20-30 s): front held-out far field 14.8 -> 25.2 dB | side-lens eval renders are misregistered in the viewer's cams mode (pre-existing), so only the front lens is scored; a curtain is one radius (70 m): near-field parallax in orbit views; a tree cut by a lens's field of view can show a straight edge from the side |
| viewer `?instances=0` | `main.ts` | | | now default on when `instances.json` exists | | affects Clean mode only |
| viewer HUD place label | `hud.ts`, `drive.ts` | | | `drive.json` `place` | | hidden unless `place` is set or the drive has GPS matching `streets.json` (was "Jacksonville" for every scene) |

## Lane paint gate, measured

hf5min t = 20-30 s, scene `hf-p`, atlas re-rendered with the paint channel (141 tiles, +2 MB of paint PNGs):

| | lines | lane_dashed | lane_solid | road_edge |
|---|---:|---:|---:|---:|
| classical only (`--no-paint-gate`) | 140 | 97 | 36 | 7 |
| gated by Vistas paint | 86 | 54 | 12 | 20 |

The ungated overlay has solid-line scribbles on the grass verge (top right) and extra dashes on the verge; the
gated one keeps the road's solid and dashed lines and drops those. The gate also removes paint at the edges of
the road, so `find_road_edges` (which subtracts paint) traces more grass boundaries: road_edge went 7 to 20 and
several are wobbly. Treat road_edge as low confidence.

## Realism layers of the original viewer: what lite builds feed (V8, HW4)

Evidence: every lite real-vs-render sheet (e.g. `dashsplat-work/hf-v6/scene/demo/compare/sheet.jpg`) showed blank haze
beyond ~80 m where the photographs have treelines, buildings and the horizon. The original viewer drew those from
photographs (`pipeline/ibr`, "photo-layers" v1). Inputs a lite build already has: keyframe JPEGs of all lenses,
DA-V2 metric depth, Mask2Former/SegFormer labels, dyn tracks, the measured sky (`sky.json`), clock-synced poses.

| layer (viewer README section) | needs | lite produced it? | effort to produce | V8 |
|---|---|---|---|---|
| Backdrop curtains (Photographic layers; `photo.ts`) | `ibr.json` + per-knot 360 deg far RGB + matte, knot origins, lens records | **no** (only ibr-v1, from the full pipeline) | low: re-project far pixels (depth, labels) onto per-knot cylinders | **done**: `lite/backdrop.py`, `backdrop` stage under `--demo`, viewer unchanged except `defaultLayers` |
| Photographed sky (Photographic layers) | sky panorama per knot | partly: `lite/sky.py` measured sky (demo) | none: the backdrop's ibr.json points at it re-mapped | referenced, off by default: the measured-sky path is closer to the photos (front held-out sky mean 0.554/0.661/0.611 vs photo 0.555/0.646/0.603; photo-sky path R +0.03) |
| Haze over photo layers (Look; Photographic layers "Haze") | an own or borrowed ibr.json | no (no ibr.json: 50 -> 140 m grey haze) | none once a backdrop exists | **on**: splats fade 60 -> 118 m (objects 38 -> 72 m) into the backdrop instead of grey |
| Measured sky + haze colour (Look "Measured sky") | `sky.json`, `sky.png` | yes (demo) | - | unchanged; fog colour stays its horizon |
| Natural grade / white balance (Look "Grade") | road splat colours (live) or `rsb/index.json` gains | yes, estimated live (no rsb cache in lite scenes) | low: run `bun run cache` in publish to store gains | not done; backdrop colours are levelled to the front lens with `sky.json` camera gains and take the photo grade (WB + saturation, no S-curve); front held-out road mean within 0.02 of the photo |
| Contact shadows (Look "Car"; `contactShadow.ts`) | ego car + `objects.json` vehicles | yes: vehicles.ts uses the same AO texture for every vehicle | - | nothing to do |
| Car IBL / reflections (`environment.ts`) | sky + live frame capture | yes (automatic) | - | - |
| Cut-outs (static cards: poles, lights, signs, buildings, vegetation) | per-object plane, footprint, atlas from the best view, lifetimes | no (instances.json has poles/signs/lights as visual hulls, no cards) | medium: card per instance from its best keyframe + matte | not done (next candidate: sharp poles/signs in the 30-70 m band) |
| Movers (per-exposure cards) | tracked masks per exposure + depth | no (photo-textured vehicle models instead, demo) | medium-high | not needed: vehicle_tex covers it |
| Textured ground (`groundAtlas.ts`) | `ground/ground.json` atlas | yes (`ipm_atlas`, ground3d under demo) | - | - |
| Per-splat time (`splatShader.ts`) | tile `t_birth/t_death` | static tiles only (t_min..t_max); movers are objects | - | - |
| Streaming / rsb tile cache | `bun run cache <scene>` | no (PLY loaded directly) | low (one command in publish) | not done; matters only for long demos |
| Generative mode (`generative.ts`, `pipeline/genfill`) | `generated.json` clips from Difix-ref repairs of chase renders | no | **GPU tier only**: Difix peaks ~14 GB of Metal/CUDA memory (fp16), more than this 16 GB Mac can spare beside the build; run `pipeline/genfill` (views chase -> fix_views -> consistency -> clip) on the Studio or a rented 24 GB GPU, copy `generated/*.mp4` + `generated.json` into the scene | out of scope here |

Far-field measurement (`lite/backdrop_eval.py`; hf-v8 = hf-v6's scene and inputs; backdrop built with
`--exclude-held 8` so the scored keyframes were not used; viewer drawn from the camera's own pose at 724x469; 22
front held-out views; regions by DA-V2 depth):

| front lens, PSNR dB | far > 80 m | mid 35-80 m | near < 35 m | all | sky |
|---|---:|---:|---:|---:|---:|
| photo layers off (before) | 14.76 | 21.64 | 23.63 | 19.67 | 27.62 |
| lite backdrop (after) | **25.22** | **23.64** | 23.63 | **23.81** | 27.69 |

Side lenses (pillars, repeaters) are not comparable: the viewer's cams-mode renders for them are misregistered
(sky PSNR 9.6-13.9 dB with or without the backdrop), a pre-existing issue. Sheets: `dashsplat-work/hf-v8/demo-before`
and `demo-after` (stills, compare), `hf-v8/farfield/` (scores, per-view sheets).

## Standard export (EXP)

`python -m pipeline.scene.export_std <scene dir> --out <dir> [--t0 --t1] [--no-splats] [--clip ...] [--clip-path M] [--ply-frame enu|gltf]` writes `scene.glb` (glTF 2.0: ground atlas tiles, curb chunks, animated vehicles, ego rig and cameras, sky dome), `splats.ply` (INRIA 3DGS layout), `splats.glb` (KHR_gaussian_splatting) and a README with the ENU to glTF Y-up conversion and Blender / Unreal / CARLA notes. `python -m pipeline.scene.validate_export <dir>` checks the result.
