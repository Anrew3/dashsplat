# Third-party models, assets and libraries

dashsplat's own code is under the Apache License 2.0 ([LICENSE](LICENSE)). That licence covers only the code
written for this project. It grants nothing for the models, weights, assets and libraries below, which keep their
own terms. **Several of the models the default pipeline uses are licensed for non-commercial use only.** Running
the pipeline with them, or using what they produce, is bound by those terms whatever licence the code is under.

No model weights are included in this repository. They are downloaded from Hugging Face at the pinned revisions
below (on Linux by `pipeline/cuda/drive_models.py`, which prints each licence line before downloading; on a Mac by
each stage's own loader or setup script). Licence lines were read from the model cards and upstream repositories on
21 and 22 November 2026 (see [research/06-hugging-face.md](research/06-hugging-face.md) section 3 and
[pipeline/cuda/PORT.md](pipeline/cuda/PORT.md)). Check them again before relying on them: model terms change.

## Models used by the one-command pipeline

| Stage | Model and source | Licence (as stated upstream) | What it means |
|---|---|---|---|
| Panoptic masks (sky, road, vehicles, people) | [facebook/mask2former-swin-large-cityscapes-panoptic](https://huggingface.co/facebook/mask2former-swin-large-cityscapes-panoptic) @ `544d76fe` | Card: "license: other". Mask2Former code: MIT. Trained on Cityscapes, whose terms are non-commercial | Treat the weights as non-commercial |
| Metric depth, posed (front and rear; all six cameras in the runner) | [depth-anything/DA3-LARGE-1.1](https://huggingface.co/depth-anything/DA3-LARGE-1.1) @ `0e109ae3`; code [ByteDance-Seed/Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3) @ `3d835ec1` | The card says Apache-2.0; the official Depth Anything 3 README lists CC BY-NC 4.0 | Conflicting labels: treat as non-commercial until the authors say otherwise |
| Depth fallback for short baselines | [depth-anything/DA3METRIC-LARGE](https://huggingface.co/depth-anything/DA3METRIC-LARGE) @ `4010e39f` | Apache-2.0 | Permissive |
| Depth, four side cameras (depth stage `--model auto`, live map) | [facebook/map-anything](https://huggingface.co/facebook/map-anything) @ `a1d87e90`; code [facebookresearch/map-anything](https://github.com/facebookresearch/map-anything) @ `3d10cf7a` | Weights: CC BY-NC 4.0. Its encoder loads [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) through Torch Hub (Apache-2.0) @ `7764ea0f` | Non-commercial |
| Vehicle check on macOS | Apple Vision `VNClassifyImageRequest` (built into macOS; `pipeline/movers/classify.swift` calls it) | Proprietary, part of the operating system; no separate weights | Runs only on macOS; nothing to redistribute |
| Vehicle check elsewhere | [google/siglip2-base-patch16-224](https://huggingface.co/google/siglip2-base-patch16-224) @ `75de2d55` | Apache-2.0 | Permissive |
| Generated chase frames (one-step fixer) | [nvidia/difix_ref](https://huggingface.co/nvidia/difix_ref) @ `d4830559`; code [nv-tlabs/Difix3D](https://github.com/nv-tlabs/Difix3D) @ `c76edc59` | "Ready for research and development/non-commercial use only", NVIDIA License, for both model and code; built on [stabilityai/sd-turbo](https://huggingface.co/stabilityai/sd-turbo) and subject to the Stability AI Community License | Non-commercial. The generated frames in the reports and any you make come from this model. On the Mac (MACGEN: `pipeline/genfill/difix_mac.py`, `mac.py`, loop `DifixImprover`) the same pinned revisions run in fp16 on MPS, in their own venv (diffusers 0.25.1, transformers 4.38.0, peft 0.9.0) |

Permissive replacements and what each costs in quality are compared in
[research/06-hugging-face.md](research/06-hugging-face.md) section 3.6 (for example DA3-BASE, MapAnything-apache and
NVIDIA Fixer). None of them is wired in as a switch yet.

## Models used only in experiments and benchmarks

These appear in stage reports and scripts but not in `pipeline/run`.

| Where | Model | Licence (as stated upstream) |
|---|---|---|
| Depth bake-off (`pipeline/depth`) | depth-anything/DA3-BASE, DA3-SMALL | Apache-2.0 |
| Depth bake-off | depth-anything/DA3NESTED-GIANT-LARGE-1.1 | CC BY-NC 4.0 |
| Depth bake-off | facebook/map-anything-apache | Apache-2.0 |
| Depth bake-off | Ruicheng/moge-2-vitl-normal, moge-2-vitb-normal | MIT code; weights per model card |
| Depth bake-off | lpiccinelli/unidepth-v2-vitl14 | CC BY-NC 4.0 |
| Fixer survey (`pipeline/genfill`) | nvidia/difix (no reference image) | NVIDIA License, non-commercial |
| MACGEN quality (`pipeline/genfill/mac_eval.py`) | LPIPS ([richzhang/PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity), `lpips` 0.1.4 with its bundled linear weights) over torchvision's ImageNet AlexNet | LPIPS: BSD-2-Clause; torchvision weights: BSD-3-Clause (ImageNet terms for the training data) |
| Fixer comparison (`pipeline/cuda/ROUND3.md`) | [nvidia/Fixer](https://huggingface.co/nvidia/Fixer) | NVIDIA Open Model License (commercial use allowed); code Apache-2.0 |
| Ground refinement test (`pipeline/genfill/ground`) | Real-ESRGAN x2plus, loaded with spandrel | BSD-3-Clause; spandrel MIT |
| Video diffusion (`pipeline/genvideo`) | [StreetNVS](https://github.com/StreetNVS/StreetNVS) @ `fd002eaf` with Wan2.2-TI2V-5B and umt5-xxl | StreetNVS code Apache-2.0, parts of its preprocessing research/non-profit only, trained on Waymo data (likely non-commercial); Wan2.2 and umt5 Apache-2.0 |
| Video diffusion round 2 | VACE-Wan2.1 1.3B through DiffSynth-Studio | Apache-2.0 |
| Video diffusion round 2, prepared but not run | nvidia-cosmos/cosmos-transfer2.5 | Code Apache-2.0; weights NVIDIA Open Model License |
| Sky fill (`pipeline/envmap`) | kandinsky-community/kandinsky-2-2-decoder-inpaint and kandinsky-2-2-prior | Apache-2.0 |
| Sky fill bake-off | diffusers/stable-diffusion-xl-1.0-inpainting-0.1 | CreativeML OpenRAIL++-M |
| Image metrics | LPIPS (AlexNet) | BSD-2-Clause |
| Lite perception (`pipeline/lite/perceive.py`) | [nvidia/segformer-b2-finetuned-cityscapes-1024-1024](https://huggingface.co/nvidia/segformer-b2-finetuned-cityscapes-1024-1024) @ `d633b207` | Card: "license: other", pointing to the [NVIDIA SegFormer licence](https://github.com/NVlabs/SegFormer/blob/master/LICENSE) (non-commercial, research use only); trained on Cityscapes (non-commercial dataset terms) |
| Lite perception (`pipeline/lite/perceive.py`) | [depth-anything/Depth-Anything-V2-Small-hf](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) @ `5426e4f0` | Apache-2.0 (the Small model only; Base, Large and Giant are CC BY-NC 4.0) |
| Perception bake-off (`pipeline/lite/bakeoff`, research/10) | [tue-mps/cityscapes_semantic_eomt_large_1024](https://huggingface.co/tue-mps/cityscapes_semantic_eomt_large_1024) (`--seg-model eomt`) | Card and code (tue-mps/eomt): MIT; DINOv2 backbone Apache-2.0; trained on Cityscapes, whose terms are non-commercial. Read on the model card 2026-11-25 |
| Default lite segmenter (**non-commercial**) | [facebook/mask2former-swin-large-mapillary-vistas-semantic](https://huggingface.co/facebook/mask2former-swin-large-mapillary-vistas-semantic) (`--seg-model m2f_vistas`) | Card: "license: other", no model card written by the authors; Mapillary Vistas terms could not be read (mapillary.com returned no licence text). Treat as non-commercial. Default by the owner's decision (2026-11-25: dashsplat is non-commercial), as the original's Cityscapes model is |
| Vehicle detection (`pipeline/semantics/vehicles.py --detector rfdetr`, bake-off) | [roboflow/rf-detr](https://github.com/roboflow/rf-detr) 1.12.1, RF-DETR-Seg Small weights (`rf-detr-seg-small.pt`) | Apache-2.0 for code and for N/S/M/L detection and all Seg sizes (README, 2026-11-25; Atto/Femto/Pico/XL/2XL detection are the Roboflow Platform Model Licence and are not used). Trained on COCO (annotations CC BY 4.0; images under their Flickr licences); whether the pretraining also used Objects365 (research-only terms) was not verified |
| RunPod session teachers, prepared not run (`pipeline/cuda/session`, pins in its lock.json) | facebook/mask2former-swin-large-mapillary-vistas-semantic @ `4772b6bf`; Ruicheng/moge-2-vitl-normal @ `cb0e8bbd`; depth-anything/DA3NESTED-GIANT-LARGE-1.1 @ `b2359bdf`; apple/DepthPro2-H @ `68426c78` | As above (Vistas: treat as non-commercial; MoGe-2: MIT tag; DA3 Giant: CC BY-NC 4.0; Depth Pro 2: research-only). The DSEG / DDEPTH **students** trained from their labels carry a card naming these teachers and are non-commercial |
| RunPod session students' starting weights | nvidia/segformer-b2-finetuned-cityscapes-1024-1024 @ `d633b207`; depth-anything/Depth-Anything-V2-Small-hf @ `5426e4f0`; nvidia/difix_ref @ `d4830559` (+ stabilityai/sd-turbo @ `b261bac6`) | As above; SD-Turbo: Stability AI non-commercial research community licence |
| RunPod session probe | nvidia/instant-nurec @ `73536a97`, code NVIDIA/instant-nurec @ `f2ecafcd` | Weights NVIDIA Open Model License; code Apache-2.0 |
| Tracking bake-off | [roboflow/trackers](https://github.com/roboflow/trackers) 2.7.0 (ByteTrack, BoT-SORT) and supervision 0.32.2 | Apache-2.0 (package metadata) and MIT |
| Vehicle type and colour bake-off | [google/siglip2-base-patch16-224](https://huggingface.co/google/siglip2-base-patch16-224) @ `75de2d55` | Apache-2.0 (already listed above) |

## Datasets

| Where | Dataset | Licence |
|---|---|---|
| Lite path test drive (`pipeline/ingest/hf_dataset.py`, `pipeline/lite`) | [cfahlgren1/tesla-fsd-drive-5min](https://huggingface.co/datasets/cfahlgren1/tesla-fsd-drive-5min) | CC BY 4.0, credit "cfahlgren1/tesla-fsd-drive-5min". Images in `pipeline/lite/report/` and `pipeline/ingest/report/` are derived from it |

## Map data (`pipeline/mapdata`, the viewer's map layer)

Fetched at run time for drives that carry GPS, cached in `$RS/mapdata/cache`, never committed. The viewer shows
"Map data: © OpenStreetMap contributors (ODbL), Overture Maps Foundation, U.S. Geological Survey" on screen for as
long as the layer is on, and the same strings are in `mapdata.json` `attribution`.

| Source | Used for | Licence and terms |
|---|---|---|
| [OpenStreetMap](https://www.openstreetmap.org/copyright) through the Overpass API (`overpass-api.de`, mirrors as fallback) | Buildings (height, `building:levels`, `roof:shape`), roads, crossings, signals, street lamps, trees | ODbL 1.0, credit "© OpenStreetMap contributors". Overpass fair use: at most one query per second, client name `dashsplat-mapdata/0.1`, 30 s back-off after 429/502, results cached. A rendered view is a Produced Work; `buildings.json` / `roads.json` / `pois.json` are a derived database, so scenes that ship them are ODbL for that data |
| [Overture Maps](https://docs.overturemaps.org/attribution/) buildings and transportation (public GeoParquet on `s3://overturemaps-us-west-2`, anonymous) | Footprints, heights, floors, roof shape, road segments | Buildings and transportation are ODbL (building sources include OpenStreetMap, Esri Community Maps CC BY, Microsoft ML Buildings ODbL, and USGS lidar for some heights); credit "Overture Maps Foundation" |
| [USGS 3D Elevation Program](https://www.usgs.gov/3d-elevation-program) bare-earth DEM (National Map ImageServer: 1 m where available, else 1/3 arc-second) | Terrain mesh, building base heights | US Government work, public domain; credit "U.S. Geological Survey" |
| USGS 3DEP LiDAR (Entwine Point Tiles, `s3://usgs-lidar-public`, anonymous), only with `--lidar` | Points within 60 m of the route | Public domain; credit "U.S. Geological Survey" |
| USGS National Map NAIP image service, only with `--aerial` | Median roof colour per footprint | USDA Farm Service Agency imagery, public domain; credit "NAIP imagery, USDA Farm Service Agency" (added to the on-screen line when used). Requester-pays AWS NAIP buckets are not used |

Google Photorealistic 3D Tiles are not used: their terms forbid offline use and machine analysis.

## Assets

| File | What | Licence and attribution |
|---|---|---|
| `viewer/public/models/model3.glb` | The ego car and the body of every saloon in the viewer; point-sampled in the film | **"2024 Tesla Model 3" by RBLXSupercars (the credit embedded in the file; the project's notes also recorded "Tesla model 3 2024" by brandonleong28)**, [Sketchfab](https://sketchfab.com/3d-models/tesla-model-3-2024-36c52f3f89f6439c90310f14e8ff33f2), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Modified: baked into the car's frame, wheels split into separate nodes, materials renamed, textures resized, meshopt-compressed (`viewer/tools/prepare-car.ts`). CC BY covers the model's copyright only; the car's design and the Tesla and Model 3 names belong to Tesla, Inc. |
| `viewer/public/models/vehicles/cesium-milk-truck.glb` | Curated catalogue model for box trucks (`viewer/public/models/vehicles/manifest.json`; picked only when its proportions fit a tracked box) | **"CesiumMilkTruck" by Cesium, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)**, from [KhronosGroup/glTF-Sample-Assets](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/CesiumMilkTruck) (README legal text: "(c) 2017, Cesium. Creative Commons Attribution 4.0 International"). Unmodified file; the viewer repaints its `truck` material |
| `viewer/public/streets.json` | Street names along the drive for the HUD | Data © OpenStreetMap contributors, from Nominatim, [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) |
| Inter Variable (`@fontsource-variable/inter`, installed by `bun install`) | The viewer's typeface | SIL Open Font License 1.1 |
| Berkeley Mono | The film's typeface | Commercial licence from U.S. Graphics Company, held by the author. **Not included.** See below |

### The film's fonts

`film/render` compiles every file in `film/render/media/` into the renderer (`include_media_dir!` in
`film/render/src/lib.rs`) and draws all lettering in Berkeley Mono. That folder is ignored by git because the fonts
are licensed to the author. To build the film without them:

1. Create `film/render/media/` and put the TTF files of any monospaced font you may use there (JetBrains Mono and
   IBM Plex Mono are free under the SIL Open Font License; regular, bold and black weights are used).
2. Change the family name in `film/render/src/draw.rs` (`pub const MONO: &str = "Berkeley Mono";`) and in
   `film/render/src/main.rs` (`default_font: "Berkeley Mono"`) to that font's family name.

Letter widths differ between fonts, so some labels may need new positions. `CLEAN=1` renders the film with no
lettering at all.

## Libraries

The libraries that matter most, with their licences. Exact versions are pinned in `viewer/bun.lock`,
`film/render/Cargo.lock`, `pipeline/cuda/constraints-*.txt` and `pipeline/cuda/setup-drive.sh`.

| Library | Used for | Licence |
|---|---|---|
| [three.js](https://github.com/mrdoob/three.js) | Viewer rendering | MIT |
| [Spark](https://github.com/sparkjsdev/spark) (`@sparkjsdev/spark` 2.4.0) | Gaussian splats in three.js | MIT |
| Vite, TypeScript, Bun | Viewer build, scripts, tile cache, local host | MIT, Apache-2.0, MIT |
| glTF Transform, meshoptimizer, sharp | Preparing the car model | MIT, MIT, Apache-2.0 (sharp ships libvips, LGPL-3.0) |
| [MetalSplat](https://github.com/tchauffi/metalsplat) @ `84e8c3a4` (`msplat` 1.1.4) | Differentiable splat fit on Apple GPUs; its projection is reused by the CUDA fit | MIT |
| PyTorch, torchvision | Models and the splat fit | BSD-3-Clause |
| Hugging Face transformers, diffusers, huggingface_hub, peft, accelerate | Loading and running models | Apache-2.0 |
| NumPy, SciPy, OpenCV, Pillow | Image and geometry work throughout | BSD-3-Clause, BSD-3-Clause, Apache-2.0, MIT-CMU |
| PyAV and FFmpeg | Decoding dashcam video and reading its SEI telemetry; encoding clips | PyAV BSD-3-Clause; FFmpeg LGPL-2.1 or GPL depending on the build (x264 is GPL) |
| [Ceres Solver](http://ceres-solver.org), Eigen | Calibration and trajectory bundle adjustment | BSD-3-Clause, MPL-2.0 |
| [fframes](https://crates.io/crates/fframes) 1.2.0 | The film renderer | MIT. The film enables its `libav-agree-gpl` feature, so a compiled renderer binary carries FFmpeg's GPL terms |
| [Depth Pro 2](https://huggingface.co/apple/DepthPro2) S and B (Apple, `apple/DepthPro2-S`, `-B`) | Optional metric depth, `perceive.py --depth-model depthpro2-s/-b` (V11) | **Research-only** (apple-amlr: non-commercial scientific research and academic development), code and weights. Fine for this non-commercial project; do not ship or sell output derived from it without a new licence |

Tesla's dashcam tools (`teslamotors/dashcam`) document the SEI telemetry format. That repository has no licence
file, so none of its code is copied here; `pipeline/ingest/ingest.py` reads the format with its own code.
