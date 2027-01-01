# 08 · Geometry, splats, surfaces, generative fill and web delivery: what to build the pipeline from (late 2026)

Researched 2026-11-25 (web reading only; nothing downloaded or run). Extends 02 (feed-forward/online), 03 (offline/whole-drive), 04 (compute/viewer), 05 (diffusion). I do not repeat those; where they already cover a model I only say so and add what is new or what changes the decision.

Labels: **[official]** repo/README/vendor page; **[paper]** arXiv/venue page; **[community]** blog, press, aggregator; **[inference]** my reasoning or arithmetic (treat as hypothesis); **unverified** = searched, not confirmed. The search tool here returns summaries, so several licence and number checks are second-hand; those are flagged. Check any licence at the source before shipping.

---

## 0. TL;DR

1. **Your torn-mesh problem is a depth-source problem, not a TSDF problem.** Per-frame monocular depth with per-frame affine fits cannot be multi-view consistent. Three fixes, in order of value: (a) get depth from a *multi-view* model run on windows with your poses and rig as inputs (MapAnything-apache, DA3), (b) fuse TSDF from depth *rendered by a splat model that was trained to be multi-view consistent* (2DGS/PGSR/MILo-style geometry regularisation inside 3DGUT training), the standard route in the surface papers, (c) temporal smoothing with Video Depth Anything-Small (Apache) only as a cheap Mac fallback. See §1, §3.
2. **Pose drift: use the SEI telemetry only as a prior, and let a rig-aware global SfM + photometric refinement own the result.** COLMAP 4.x (rig + pose priors + GLOMAP + GPU BA) is the main tool (already in 03). Nothing off the shelf estimates per-camera time offsets and rolling shutter jointly for a car rig; the practical route is to add a per-camera time-offset parameter to the splat/BA optimiser [inference], §1.3.
3. **Rasteriser: gsplat/3DGRUT 3DGUT stays the answer for fisheye + rolling shutter, CUDA only.** New since 03: 3DGRUT v2.0 (Jun 2026, Neural Harmonic Textures), NCore v4 input, PPISP, Apache-2.0, §2.
4. **Surfaces: do not run a separate mesh method on a 60-second drive.** Train splats with a geometry regulariser (PGSR-style or MILo) on the full tier and extract mesh from rendered depth with TSDF, then texture/vertex-colour from photos. Licences are the trap: GOF/MILo/PGSR inherit the Inria 3DGS licence (research only) unless the repo says otherwise, §3.
5. **Unseen regions and trees/vehicles:** TRELLIS.2 (MIT code, 24 GB+, 17 s per 1024^3 asset on H100) is the best permissive object generator; SAM 3D Objects (SAM License, single image + mask) is the best per-instance prior from a driving frame. Both are single-image, not multi-view, so back sides are plausible, not measured; flag them `predicted`, §4.
6. **Web:** Spark is now 2.4.x (MIT) with LoD trees and streamable `.RAD` chunks (budget 0.5-2.5 M splats/frame, 16 M splat page table). SOG (MIT tooling) has a streamed multi-LOD variant. glTF `KHR_gaussian_splatting` reached release-candidate in Feb 2026 and one source says ratified Sep 2026 (single source, verify). Meshes: glTF + KTX2 + meshopt, §5.
7. **Cost (inference):** about 3-5 GPU-hours per minute of driving for the whole full-tier chain, i.e. roughly **$3-6 per minute on an L40S** (secure $1.09/h) and $5-10 on an H100, §6.

---

## 1. Poses and consistent multi-view depth

What 02/03 already settled: VGGT/VGGT-Omega/Pi3X/WorldMirror are non-commercial; MapAnything-apache, DA3-Small/Base, AnySplat, DVGT are permissive; MLX ports exist for VGGT-Omega, MapAnything, DA3; COLMAP 4.x has rigs, pose priors, GLOMAP, GPU BA (Caspar). Not repeated here.

### 1.1 What is new or missing

| Item | What it solves for us | Evidence | Licence | Memory / speed | CUDA / MPS | Maturity / integration |
|---|---|---|---|---|---|---|
| **Depth Anything 3** pose-conditioned multi-view depth (see 02 §1.4) | Window-consistent depth that accepts your poses; the direct cure for torn TSDF | Paper claims large pose and geometry gains over VGGT (35.7% pose, 23.6% geometry in v1 abstract; 44.3%/25.1% in listing; versions differ) [paper] https://arxiv.org/abs/2511.10647v1 ; ICLR 2026 oral https://iclr.cc/virtual/2026/oral/10006532 . Third-party summary: DA3-Giant AUC3 80.3 vs VGGT 49.1 on HiRoom [community, unverified] https://raw.githubusercontent.com/changh95/visual-slam-roadmap/main/level-05-deep-learning/depth-anything-3.md | Small/Base permissive, Large/Giant non-commercial (per 02) | see 02 | MLX/MPS exist (02) | Medium; no driving benchmark found |
| **MegaSaM** | Camera poses + *consistent* video depth for dynamic, casual video (DROID-SLAM-style tracking, consistent depth once cameras known) | CVPR 2025 oral [paper] https://arxiv.org/html/2412.04463v2 | Code Apache-2.0, non-software CC-BY 4.0; weights not stated, and it downloads DepthAnything ViT-L, UniDepth and RAFT checkpoints with their own terms [official] https://github.com/mega-sam/mega-sam | Not stated; tested CUDA 11.8 / PyTorch 2.0.1 [official] | CUDA only | Research code, old stack, pinhole. Useful as a *design* (mono-depth prior + flow-based consistency optimisation); I would not adopt it wholesale |
| **Video Depth Anything** | Cheap temporal consistency for per-frame depth on the Mac | Small 28.4 M params, 7.5 ms FP16 and 6.8 GB on A100 for a 32x518x518 clip; streaming mode is "experimental" with a quality drop (ScanNet d1 0.926 -> 0.836); metric variants exist, streaming metric added 2025-09-12 [official] https://github.com/DepthAnything/Video-Depth-Anything | **Small Apache-2.0; Base/Large CC-BY-NC-4.0** (same page) | 6.8 GB (Small, FP16, A100 number) | PyTorch; MPS untested (unverified) | Easy drop-in for `pipeline/lite/perceive.py` as a smoother; still affine/relative unless the metric variant is used, so you must still fit scale to road and rig. It reduces flicker, it does not give multi-view consistency |
| **DPVO / DPV-SLAM** | Learned visual odometry with loop closure for the front camera, as an independent drift check | MIT; Ubuntu + CUDA 11/12; `LOOP_CLOSURE True` option [official] https://github.com/princeton-vl/DPVO . No KITTI/fps numbers on the page (read the repo logs) | MIT | not stated | CUDA only | Good as a sanity check of COLMAP, not a rig solver |
| **MASt3R-SLAM** (02 has context) | Dense monocular SLAM with optional calibration | Calibrated or uncalibrated, runs on an RTX 4090 [official] https://github.com/rmurai0610/MASt3R-SLAM . Licence not shown on the page; checkpoints governed by Naver's CHECKPOINTS_NOTICE (non-commercial family, per 02) | non-commercial family | not stated | CUDA | Skip for production |
| **DVGT / DVGT-2** (02) | Driving-specific: ego-frame metric point map + poses from unposed multi-camera sequences | trained on nuScenes, Waymo, KITTI, DDAD, Apache (02) | Apache (02) | see 02 | CUDA | Closest "driving-native" geometry model; test with fisheye cameras undistorted to virtual pinholes |

### 1.2 What to feed them (inference)

- Give MapAnything/DA3 your **SEI-derived poses and rig extrinsics** as conditioning, windows of about 8-16 keyframes from several cameras that overlap in time. This turns each window into a joint multi-camera, multi-time reconstruction, so the depth of a tree seen from three frames agrees with itself. Fisheyes: undistort to virtual pinholes (or pass per-pixel rays to MapAnything, whose training on distorted rays is unverified, 02 §1.3).
- Fuse windows with a *confidence-weighted* TSDF and **drop voxels observed by a single window** unless the depth confidence is high; torn surfaces come from single-view voxels. [inference]
- Mono depth stays useful only as (a) sky/far-field prior and (b) a regulariser inside splat training.

### 1.3 Multi-camera rolling shutter and per-camera time offsets

- **No maintained off-the-shelf tool does joint rig + rolling shutter + time-offset from driving footage.** What exists: Kalibr extensions for rolling-shutter readout time use a calibration target and continuous-time B-splines (Huai et al. 2021, code on a Kalibr fork) [paper] https://arxiv.org/abs/2108.07200 ; multi-camera BA with synchronisation + rolling shutter (Nguyen and Lhuillier, BMVC 2016) [paper] https://www.bmva-archive.org.uk/bmvc/2016/papers/paper062/paper062.pdf ; an ECCV 2026 rolling-shutter self-calibration with BA that is single-camera and does not estimate rig time offsets [community summary] https://encov.ip.uca.fr/publications/pubfiles/2026_Zhang_etal_ECCV_selfcalibration.pdf (I could not read the PDF text; treat the scope as unverified). No Basalt or OpenMVG support found.
- COLMAP has no rolling-shutter model (03 §2.4). gsplat/3DGUT takes start and end pose per image (`rolling_shutter`, `viewmats_rs`), see 03 and https://raw.githubusercontent.com/nerfstudio-project/gsplat/main/docs/3dgut.md .
- **Practical plan [inference]:** (1) keep camera clocks as SEI `frame_seq_no`/timestamps and treat each camera's offset `dt_c` as a scalar; (2) with the trajectory as a spline in time, estimate `dt_c` by minimising feature-track/photometric residuals between cameras (search a grid of +-100 ms, refine by Gauss-Newton), the way continuous-time calibrators do; (3) put `dt_c` and a per-camera readout time as **learnable parameters in the splat optimiser** alongside per-image pose deltas, since the photometric loss is the strongest signal you have. This is a few hundred lines on top of gsplat; the gsplat fork used by SplatAD/IDSplat already exposes per-camera rolling-shutter time (03).

---

## 2. Driving-scene Gaussian splatting with dynamic actors

03 already has the method table (IDSplat, D2GS, AD-GS, DIAL-GS, DeSiRe-GS) and the gsplat/3DGUT finding. New facts:

| Option | Fits our case | Numbers | Licence | GPU | CUDA/MPS | Notes |
|---|---|---|---|---|---|---|
| **3DGRUT repo (3DGRT, 3DGUT, hybrid)** | Distorted cameras and rolling shutter in a rasteriser; PPISP; USD/NuRec export | RTX 5090: 3DGUT MipNeRF360 (MCMC) 27.78 PSNR / 0.822 SSIM, 597 s, 308 FPS; ScanNet++ 29.22 PSNR, 321 s [official] https://github.com/nv-tlabs/3dgrut | Apache-2.0 | Needs RT cores for 3DGRT; 3DGUT is plain rasterisation | CUDA 11.8-13.0 (13.0 experimental), Linux/Windows | v2.0.0 Jun 2026 added Neural Harmonic Textures (NHT; NHT+3DGUT 28.08 PSNR on L40 but 4558 s, so slower); NCore v4 training since Mar 2026; PPISP Jan 2026. The README lists fisheye only as a ScanNet++ preprocessing note, so for Kannala-Brandt/f-theta use gsplat's 3DGUT path from 03 |
| **gsplat 3DGUT** (03) | Same, with external (windshield) distortion, multi-GPU | 03 | Apache-2.0 | 03 | CUDA | Still the pick for the trainer |
| **DriveStudio** (OmniRe, PVG, Street Gaussians, DeformableGS) | Reference implementations incl. pedestrians (SMPL) and cyclists | OmniRe Waymo: full-image PSNR 34.25 / SSIM 0.954; vehicle PSNR 28.91; human PSNR 28.15; PVG 32.37; EmerNeRF 31.93; StreetGS 29.08 (those used boxes, some LiDAR). OmniRe ~1 h per scene on one RTX 4090, 30k iters [paper] https://arxiv.org/html/2408.16760v2 | MIT [official] https://github.com/ziyc/drivestudio | 24 GB class (4090) | CUDA | Datasets: Waymo, nuScenes, NuPlan, Argoverse2, PandaSet, KITTI. Needs 3D boxes + tracks; those come from your detector/tracker, which is the real work. The Tesla rig (6 cams incl. fisheye) is a new dataset adapter |
| **Street Gaussians / PVG / EmerNeRF / S3Gaussian / DrivingGaussian** | Dynamic-actor baselines | Above table; EmerNeRF self-supervised, PVG needs no boxes | see repos (not re-checked) | | CUDA | PVG is the no-boxes fallback (inference: loses vehicle detail, 24.06 human PSNR vs OmniRe 28.15) |
| **Feed-forward driving (2026)** | Fast, no per-scene training | MCSplat (arXiv 2610.25345), ReconDrive (2603.07552), WorldSplat (ICLR 2026) [community search result; not read] | not checked | | | Interesting for lite tier later; none verified with fisheye. 02 already has UniSplat/DGGT/STORM |
| **Mac trainers** | Lite tier | **msplat** 3DGS on Metal: 7k-iter wall times 59-80 s on M4 Max, 30k garden 700 s vs gsplat ~2149 s on a TITAN RTX; PSNR mixed (bicycle 23.23 vs 23.71); no fisheye/2DGS/MCMC mentioned [official] https://github.com/rayanht/msplat ; Apache-2.0 | Apache-2.0 | no memory figures | macOS 14+, Apple Silicon | Brush: Apache-2.0; one team reports msplat ~5x faster per step than Brush (one developer, anecdotal) [community] https://radiancefields.com/i-tried-to-make-gaussian-splatting-1-000×-faster . No Mac trainer found with rolling shutter, fisheye or dynamic actors; undistort to virtual pinholes (consistent with 03) |

**NVIDIA NuRec / Cosmos (new since 05):** Cosmos 3 announced June 2026 as an open model for robots and AVs; NVIDIA OmniDreams (Jun 2026) is an action-conditioned real-time driving world model post-trained from Cosmos and run with Alpamayo 1 and AlpaSim; "NuRec Fixer" fills gaps in neural reconstructions [community/vendor, summaries] https://research.nvidia.com/labs/sil/projects/omnidreams-blog/ , https://axios.com/2026/06/01/nvidia-ai-push-cosmos-3-world-model . Licence of OmniDreams/NuRec Fixer weights not found: **unverified, assume NVIDIA licence (non-commercial/limited) until read.**

**Recommendation:** the actor stack for the full tier is DriveStudio-OmniRe-style node graph (static background + per-vehicle rigid nodes + deformable cyclists, pedestrians as non-rigid) running on the **gsplat 3DGUT rasteriser** rather than DriveStudio's pinhole rasteriser; the detector/tracker and box refinement from 03 §3.2 feed it. Expect two weeks of integration [inference]. If time-boxed, use PVG as an unboxed background-only baseline and keep vehicles as separately generated assets (§4).

---

## 3. Surfaces and textured meshes

| Method | Role | Numbers | Licence | Time | Notes |
|---|---|---|---|---|---|
| **PGSR** (planar-based GS, multi-view geometric consistency) | Best-fit regulariser for *depth you then TSDF-fuse*; produces rendered unbiased depth | Tanks&Temples mean F1 0.50 (paper) / 0.51 (code v1); Barn 0.66, Truck 0.60, Courthouse 0.21; TnT 1.2 h paper / 45 min code v1 on its hardware [official] https://github.com/zju3dv/PGSR | LICENSE.md linked, type not shown on the page (derived from Inria 3DGS: **treat as research-only**, unverified) | ~1 h per scene | CUDA; Mip-NeRF 360 supported; pinhole only |
| **GOF** (Gaussian Opacity Fields, marching tetrahedra) | Unbounded outdoor meshes | six TnT scenes about 24 min, bicycle about 45 min after 2024 speedup [official] https://github.com/autonomousvision/gaussian-opacity-fields | LICENSE.md, not shown; Inria-derived, research-only likely | | CGAL + GMP build; heavy meshes |
| **MILo** (mesh-in-the-loop) | Mesh and splats trained together; an order of magnitude fewer vertices than GOF/RaDe-GS; meshes 60-400 MB; 103 k-684 k Gaussians in the gallery [official] https://anttwo.github.io/milo/ | no F1 numbers on the page | Gaussian-Splatting licence for inherited parts; a wiki claims Apache for new code, **unverified** https://github.com/AntixK/MILo | not reported | Page demos `scene_type='indoor'`, no outdoor/unbounded claim. Needs a test on a driving clip |
| **2DGS, RaDe-GS** | Older surfel/depth-regularised variants (covered in 03/04) | | 2DGS is Inria-derived | | msplat/MetalSplat advertise 2DGS on Mac [community] https://radiancefields.com/metalsplat-v0.3.0-trains-3dgs-and-2dgs-on-apple-silicon (not read) |
| **RoGS / BEV-GS (road surface)** | Ground/curb height field: road as mesh-grid 2D surfels with height supervision (RoGS), or BEV grid Gaussians with elevation (BEV-GS) | none read | not checked | | [paper] https://arxiv.org/html/2405.14342v1 , https://arxiv.org/html/2504.13207v1 . **No method found that models curbs explicitly.** |
| **OpenMVS** | Mesh + **texturing** (sharp texture mapped to mesh); splits large scenes into sub-scenes | | **AGPL-3.0**; CI on Windows/Ubuntu/macOS x64, Apple Silicon not stated [official] https://github.com/cdcseacave/openMVS | CPU-heavy | AGPL is a distribution problem if you ship it |
| **mvs-texturing** (Let There Be Color) | View-selection texturing of a triangle mesh from registered images | | **BSD-3-Clause**, 187 commits [official] https://github.com/nmoehrle/mvs-texturing | CPU | Simplest permissive route to atlas textures from your own mesh + poses |

**Recommended surface chain [inference]:**
1. Train splats with PGSR-style multi-view depth/normal consistency (re-implemented in gsplat if the PGSR licence blocks use) plus the actor nodes; keep the road as its own sub-model: a **height-field grid** (RoGS-like) initialised from road masks and fitted to splat depth. Curbs are the 10-20 cm step in that height field, so use a **5 cm grid with a robust step-preserving smoother (median / TV)**, not 25 cm voxels; check against the SegFormer curb/sidewalk boundary. This is my design; no paper found for curbs specifically.
2. Fuse **rendered** depth (not mono depth) into the TSDF, per class: roads and buildings from the splat model, trees/poles by instance (§4).
3. Texture: per-vertex colour is what you have now. For atlas textures use mvs-texturing (BSD) on the decimated mesh, then compress to KTX2. Use OpenMVS texturing only if AGPL is acceptable.

---

## 4. Generative completion, novel views, 3D assets

05 covers StreetCrafter, FreeVS, GEN3C, ViewCrafter, Cosmos-Transfer cost. Additions and corrections:

| Tool | Solves | Facts | Licence | GPU | Verdict |
|---|---|---|---|---|---|
| **Difix3D+** | Single-step fixer on rendered images, progressive 3D distillation | Single step, `timesteps=[199]`; inputs: degraded render, optional reference image; code released 2025-11-06 [official] https://github.com/nv-tlabs/Difix3D ; no Waymo numbers on the page | **NVIDIA License** (plus sd-turbo licence): commercial use unverified | memory/time not stated | Keep as the final polish; run on novel-view renders only, never write back into measured regions |
| **StreetCrafter** | LiDAR-conditioned video diffusion for lane-shift views | Needs LiDAR renderings as conditioning; 0.2 fps at 576x1024 reported by search summary; project page shows no numbers [paper] https://arxiv.org/html/2412.13188v3 , https://zju3dv.github.io/street_crafter ; repo link on page returned 404 for me | unverified | | Our "LiDAR" would be splat/TSDF depth renders; unproven; not first choice |
| **Cosmos 3 / OmniDreams / NuRec Fixer** | AV-post-trained generative models (Jun 2026) | see §2 | unverified | | Check the licence before planning around them |
| **TRELLIS.2** (4B) | Single image to PBR textured mesh (GLB) for trees/vehicles/street furniture | **>=24 GB VRAM**; H100: ~3 s at 512^3, ~17 s at 1024^3, ~60 s at 1536^3; verified on A100/H100; output GLB with PBR; WebP textures [official] https://github.com/microsoft/TRELLIS.2 | **MIT** code (and HF card MIT); nvdiffrast and nvdiffrec carry their own licences | 24+ GB | **Best permissive generator.** Single-image; no multi-view input mentioned |
| **SAM 3D Objects** | Image + mask to object shape, texture and layout (Gaussian PLY export in the example) | Released 2025-11-19; code and checkpoints under the **SAM License**, summarised as free for commercial use except in trade-restricted countries [official] https://github.com/facebookresearch/sam-3d-objects , https://huggingface.co/facebook/sam-3d-objects ; summary of terms [community] https://www.deeplearning.ai/the-batch/metas-sam-3-image-segmentation-suite-analyzes-and-creates-3d-bodies-and-other-objects ; a community MLX port exists https://huggingface.co/appautomaton/sam-3d-objects-mlx | SAM License (read text) | not stated | Good for **layout-aware vehicles** from occluded crops; MLX port makes a lite tier plausible |
| **Hunyuan3D 2.1** | PBR textured mesh from images | Licence excludes the **EU, UK and South Korea**; reported ~10 GB shape, 21 GB texture, 29 GB both [community, unverified] https://www.eachlabs.ai/blog/hunyuan3d-things-to-know ; licence text mirror https://gitserver.onethingai.com/ai-models/Hunyuan3D-2.1/raw/branch/main/LICENSE | Tencent community licence, territory-restricted | 29 GB | Skip if you may ship to Europe |
| **Stable Fast 3D** | Fast single-image mesh | Stability Community licence: free under about $1M annual revenue, enterprise licence above [official] https://stability.ai/license | Stability Community | small | Fast Mac-friendly fallback, lower quality |

**How to get trees and poles "with back sides":** nothing generates *measured* back sides. Practical order [inference]:
1. Reconstruct from multi-view where the car passed (side cameras see trunks from 2-3 aspects across frames) by an **instance-level TSDF or small splat per tree/pole**, using masks plus tracked world position; this is the real reconstruction.
2. Where coverage of an instance is below a threshold (say < 120 degrees of azimuth) complete with a TRELLIS.2/SAM 3D prior **conditioned on the best crop**, align by Procrustes/ICP to the measured partial points, keep measured geometry, and mark the generated part `predicted` (violet in the viewer, consistent with the existing flag).
3. Vehicles: same, with SAM 3D Objects for layout, TRELLIS.2 for textured mesh, scaled to detected 3D box.

---

## 5. Web delivery

| Piece | Facts | Licence | Use |
|---|---|---|---|
| **Spark 2.x** (World Labs) | Package page pins 2.4.0; three.js r180; formats PLY, SPZ, SPLAT, KSPLAT, SOG [official] https://github.com/sparkjsdev/spark . 2.0 added a LoD tree and `.RAD` streaming: budget 0.5-2.5 M splats per frame, default example 1.5 M, GPU page table of 16 M splats in 64 K-splat pages, first 64 K coarse splats shown quickly, 3 web workers fetch chunks; LoD tree adds 30-40% size; WebGL2 means CPU sorting; mobile GPU memory caps limit world size [official] https://www.worldlabs.ai/blog/spark-2.0 ; docs https://sparkjs.dev/docs/lod-getting-started/ . `build-lod --rad-chunked` makes `.RAD` + `.RADC` | MIT (repo page) | Primary splat viewer; convert with `build-lod`; keep each drive as one `.RAD` with the chunk order = distance along path |
| **SOG / splat-transform** (PlayCanvas) | `.sog` single file or `meta.json` + WebP; streamed multi-LOD `lod-meta.json` (chunk default 512 K Gaussians, 16 m extent); SOG v3 default; read/write ply/sog/lod-meta [official] https://github.com/playcanvas/splat-transform | MIT | Alternative if you leave Spark; compression ratio not given on the page |
| **glTF `KHR_gaussian_splatting`** | RC announced Feb 2026 and billed as a key component of OGC 3D Tiles 2.0; one source says marked "Complete, Ratified" 2026-09-03 but reports no press release; SPZ compression lives in a nested extension still in draft [community] https://digitalproduction.com/2026/02/04/gltf-learns-to-splat-without-losing-the-plot/ , https://radiancefields.com/platforms/the-khronos-group (single source, **verify in the Khronos registry**) | open standard | Future-proof export target, not needed for Spark today |
| **Textured mesh LOD** | glTF + KTX2 (Basis) textures + meshopt or Draco compression; chunk by 50-100 m path segments with 2-3 LODs [inference; I did not fetch the Khronos pages in this session] | n/a | Replace per-vertex colour binaries in `surface.json` with chunked GLB for the Real look once atlases exist; the current chunk format stays valid for lite |
| **Gaussian LOD** | Spark's tree LOD (above) and `splat-transform` streamed SOG are the shipping options; research LOD methods (Octree-GS, CityGS) not evaluated here | | |

---

## 6. Recommended FULL-tier pipeline (RunPod)

Prices fetched 2026-11-25 from https://www.runpod.io/pricing (billed per second): **L40S 48 GB $1.09 secure / $0.79 community; A100 80 GB PCIe $2.09 / $1.19, SXM $2.19 / $1.39; H100 PCIe $2.89 / $1.99, SXM $4.39 / $2.69; RTX 4090 $0.89 / $0.34; RTX 5090 $1.39 / $0.69; A6000 $0.69 / $0.33.** Storage: volume disk $0.10/GB-month running, $0.20 idle; network volume $0.07/GB-month. The listing shows one price per GPU; the community figures came from the page's structured data. Earlier 05 table used community H100 SXM $2.69, consistent.

Basis: 1 minute of driving, 6 cameras, keyframes at 5 Hz = 300 keyframes x 6 = 1800 images, plus 30 fps for photometric refinement. All times are **[inference]** extrapolated from the cited papers (OmniRe about 1 h per 20-s Waymo scene on a 4090); replace with measurements from the bake-off.

| # | Stage | Tool | Licence | GPU-h per minute of driving (L40S) | Notes |
|---|---|---|---|---|---|
| 1 | Ingest, SEI telemetry, prior trajectory, time stamps | existing `pipeline/ingest` | ours | 0 | |
| 2 | Rig + poses | COLMAP 4.x rig + pose priors + GLOMAP, GPU BA; SEI as prior; DPVO as drift check | BSD (COLMAP), MIT | 0.2-0.4 | fisheyes with EUCM/tangent-Sampson model (03) |
| 3 | Window depth for init and masks | MapAnything-apache or DA3-Base, pose-conditioned, virtual pinholes | Apache / permissive | 0.1 | confidence output kept |
| 4 | Perception: masks, boxes, tracks, SAM2 | existing lite stack + detector | various | 0.1 | |
| 5 | Time offsets, readout time, pose deltas | learnable in the splat optimiser | ours | included in 6 | |
| 6 | Splat training | gsplat 3DGUT + MCMC + PPISP, OmniRe-style actor nodes, PGSR-style geometry losses, height-field road | Apache + MIT (DriveStudio) | 1.5-3.0 | 48 GB is enough, 80 GB for larger crops |
| 7 | Mesh | rendered-depth TSDF, per-instance trees/poles, road height field | ours | 0.2 | CPU mostly |
| 8 | Fix and fill | Difix3D+ on novel renders; TRELLIS.2 / SAM 3D for under-observed instances (about 30 assets x 17 s on H100) | NVIDIA lic. (check), MIT, SAM License | 0.3 | flag `predicted` |
| 9 | Pack | `build-lod` to `.RAD`; GLB + KTX2 + meshopt; atlas via mvs-texturing | MIT, BSD | 0.05 | |
| | **Total** | | | **about 2.5-4.5 GPU-h/min** | |

| GPU | $/h (secure) | Speed vs L40S [inference] | $ per driving minute |
|---|---:|---|---|
| L40S 48 GB | 1.09 | 1.0x | **$2.7-4.9** (community $0.79: $2.0-3.6) |
| A100 80 GB PCIe | 2.09 | ~1.3-1.5x | $3.7-7.2 (community $1.19: $2.1-4.1) |
| H100 SXM | 4.39 | ~2.5x | $4.4-7.9 (community $2.69: $2.7-4.8) |

L40S community/secure is the best value for this workload; use H100 only for TRELLIS.2 batches or when wall time matters. Add about $0.5-1 per minute for storage and failed runs. A 6-minute drive is therefore **about $15-30 on L40S** (inference). Before renting, follow the machine rule: nothing here runs locally except reading.

---

## 7. LITE-tier pipeline (16 GB Apple Silicon)

1. Poses: SEI dead-reckoning + MapAnything MLX/DA3-Small MLX pose-conditioned windows for the front and pillar cameras; run COLMAP on a sparse keyframe set only if time allows. Accept 1-2 m drift and show it as uncertainty rather than hide it.
2. Depth: pose-conditioned multi-view depth from MapAnything MLX or DA3-Small (replace per-frame DA-V2-Small), with Video Depth Anything-Small as optional temporal smoother. Keep the road-plane scale fit already in `perceive.py` as a constraint, not the only depth source.
3. Fusion: single-observation voxels dropped; confidence-weighted TSDF; road as a 5 cm height field; per-vertex colour (current Real mode).
4. Splats (optional): msplat or Brush on undistorted virtual pinholes, a 10-20 s segment at a time; no fisheye or actors.
5. Objects: instance TSDF for trees/poles; SAM 3D Objects MLX for vehicles (check the 16 GB fit; unverified); TRELLIS.2 will not fit (24 GB+), use the rented GPU.
6. Delivery: existing `surface.json` chunks; Spark `.RAD` for any splats.

---

## 8. Ranked bake-off / test plan

Use one 30-60 s clip from the hf5min drive with a turn, one tree-lined stretch, and a curb. Measure on the lite machine before/after resource checks. Record: tear count (holes per 100 m^2 of mesh), reprojection/photometric error on held-out keyframes, and PSNR/LPIPS on held-out cameras. Hold out the pillar cameras to test geometry honestly.

| Rank | Test | Question | Cost | Decision |
|---|---|---|---|---|
| 1 | **Depth source swap** into current TSDF: per-frame DA-V2 vs MapAnything-pose-conditioned vs DA3-Small pose-conditioned vs Video Depth Anything-Small | Do tears fall by half? (cheapest, fixes the stated pain) | Mac, hours | adopt winner for lite |
| 2 | **COLMAP 4.x rig + SEI priors vs SEI only**, then with learnable per-camera time offsets in the optimiser | Pose drift in turns, time sync ms | CUDA 1-2 h, about $2 | decides full-tier pose stage |
| 3 | **gsplat 3DGUT on the 6-camera rig** (fisheye + rolling shutter + PPISP) with/without PGSR-style depth/normal loss | Held-out PSNR, depth/geometry consistency | L40S 2-3 h, about $3 | confirms rasteriser and regulariser |
| 4 | **Rendered-depth TSDF vs mono-depth TSDF** from the model in test 3 | Mesh tears, thin objects, curb height | CPU + 0.3 GPU-h | decides mesh source |
| 5 | **Road height-field (RoGS-style) with step-preserving smoothing**: curb height error vs measured at 5-10 curbs | Curb 3D | CPU | adopt or fallback to TSDF |
| 6 | **Instance trees/poles**: measured-only vs + TRELLIS.2/SAM 3D completion, scored by held-out side views | Back-side plausibility and flagging | H100 1 h, about $3 | decides object stage |
| 7 | **OmniRe-style actor nodes** vs PVG on the rig | Vehicle PSNR | 6-10 GPU-h, about $10 | big integration; defer if 1-6 succeed |
| 8 | **Difix3D+** on lane-shift renders, with licence reading | FID/visible fixes | 1 h | final polish, only if licence permits |
| 9 | **Spark `.RAD` LoD** on a 10-30 M splat drive in desktop and phone | Frame rate, memory, load time | 1 h | confirms web path |
| 10 | **Mesh formats**: GLB + KTX2 + meshopt vs current binary chunks | Size/load | 1 h | defer until atlas exists |

---

## 9. Licence summary (flag non-commercial)

- Permissive: gsplat, 3DGRUT (Apache-2.0), DriveStudio (MIT), MegaSaM code (Apache-2.0), DPVO (MIT), Spark (MIT), splat-transform (MIT), TRELLIS.2 code (MIT, check nvdiffrast/nvdiffrec), msplat (Apache-2.0), Brush (Apache-2.0, community source), Video Depth Anything-Small (Apache-2.0), mvs-texturing (BSD-3).
- Restricted: Video Depth Anything Base/Large (CC-BY-NC-4.0), Difix3D+ (NVIDIA licence), Hunyuan3D 2.1 (excludes EU/UK/South Korea), SAM 3D Objects (SAM License, trade-restriction clause), Stable Fast 3D (revenue cap), OpenMVS (AGPL-3.0), MASt3R-SLAM (non-commercial checkpoints), PGSR/GOF/MILo (Inria-derived; type not shown on the pages I read).
- Unknown: MegaSaM weights, StreetCrafter, NuRec Fixer, OmniDreams, Cosmos 3.

## 10. Open questions and gaps

- I could not read the ECCV 2026 rolling-shutter paper PDF or any Waymo/KITTI-360 numbers for DA3, VGGT-Omega or MapAnything on driving data; no cited driving depth benchmark exists in this note for them. The bake-off test 1 is the substitute.
- RunPod page does not say what differs between Secure and Community besides price.
- Curb-specific reconstruction: nothing found; my height-field design is untested.
- KHR_gaussian_splatting ratification date rests on one source.
