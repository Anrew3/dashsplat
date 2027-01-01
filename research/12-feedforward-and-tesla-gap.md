# 12 · Closing the gap to Tesla's feed-forward Reality View (state of the art, 2026-11-25)

Extends [02](02-feedforward-and-online.md) (do not re-read for the geometry foundation models: VGGT-Ω, Pi3X, MapAnything, DA3, WorldMirror, DGGT, UniSplat, STORM, FreeForward4D are covered there). This file adds: (A) what is new and runnable, with input/licence/MPS detail, (B) per-frame redraw cost, (C) what training our own would take, and a ranked plan.

Labels: [official] vendor page or repo README/model card, [paper], [community], [inference] = my reasoning from cited numbers (a hypothesis, not a measurement). Web reading only: nothing was downloaded or run. Page text was read through a summarising fetcher; anything it did not state is written "not stated", not guessed. PSNR numbers from different papers use different resolutions and splits and are **not comparable** to our ~25 dB held-out figure (feed-forward papers evaluate at 160x240 to 352x640).

---

## 0. Headline

1. **The biggest new fact since doc 02 is NVIDIA Instant NuRec** (arXiv 2607.14203, July 2026): a feed-forward surround-rig to 3DGS model, **code Apache-2.0, weights on Hugging Face (NVIDIA Open Model License, "commercial/non-commercial use")**, 202 M parameters, input = calibrated rig + per-image 6-DoF poses, output = PLY splats + sky cubemap + per-camera ISP corrections, "about 1.5 s" for a 10-20 s multi-camera scene. It is the closest public thing to Tesla's approach (train once on ~40 K driving clips, run in seconds). It needs a CUDA GPU with **30 GB+ VRAM**, so it is a RunPod test, not a Mac one. [paper] https://arxiv.org/abs/2607.14203 , [official] https://github.com/NVIDIA/instant-nurec , [official] https://huggingface.co/nvidia/instant-nurec
2. **Nothing public handles a Tesla-style 6-camera rig with five fisheyes zero-shot.** Instant NuRec itself says rigs that differ a lot from training (low-mounted, fisheye-only) "currently require fine-tuning" and gives no recipe. Everything else was trained on Waymo (5 pinhole) or nuScenes (6 pinhole). [paper] https://arxiv.org/html/2607.14203
3. **The Mac can run the small geometry layer, not the full feed-forward splat model.** Honest options at <= 6 GB MPS: DA3-Small/Base or MapAnything-apache depth/pose to seed the per-drive fit (already in 02), and possibly AnySplat's network if its rasteriser can be bypassed [inference]. Driving-specific feed-forward models need CUDA rasterisers or 30 GB.
4. **The Tesla gap is mostly data and a fixed rig, not an architecture secret** [inference]: Tesla trains one network on one camera rig over a fleet; we have one rig too, which is an advantage if we build a single-rig model, but only a few drives of data. Our per-drive full-tier fits can be the labels (doc 11 section E, auto-labelling idea), see C.

---

## A. Feed-forward reconstruction models, released code and weights

### A.1 Driving-specific

| Model | Input | Poses needed | Train data / licence of data | Reported quality | Speed / memory | Code, weights, licence | MPS plausible? | Use for us |
|---|---|---|---|---|---|---|---|---|
| **Instant NuRec** (NVIDIA, Jul 2026) | NCore V4 clip. Profiles: `pa-front` 18 frames of a front-wide cam at 784x448; `pa-multiview` 1, 3 or 5 cams at 504x280; `pq-front` | **Yes**, 6-DoF per image + intrinsics; optional cuboid tracks for dynamics | ~40 K internal NVIDIA AV clips, up to 5 cams, 300-600 frames/cam at 30 Hz; backbone init from Depth-Anything-3 ViT-B; ~6 days on 8 nodes (GPU count/type not stated) | Waymo 28.26 dB vs 26.25 dB for DGGT (2-s windows, 4 context frames, 240x160); dynamic regions 24.93 vs 21.76 | ~1.5 s per 10-20 s scene (paper); 202 M params; **inference needs 30 GB+ VRAM, CC 8.0+, 32 GB RAM; tested H100, A100, RTX 5090**; ~351 K Gaussians per context view dense (~6.3 M per 18-frame scene), default merge to 2 M | Code Apache-2.0; weights NVIDIA Open Model License; the `render`/`training` extras pull nvdiffrast under an NVIDIA licence limited to non-commercial research for non-NVIDIA users; first calibrated render JIT-compiles CUDA kernels | **No** (30 GB, CUDA JIT, nvdiffrast) | RunPod test #1. PLY output is the seed for our per-drive fit (README says its PLY can initialise NuRec refinement) |
| **UniSplat** (ICLR 2026) | Waymo 5 cams + LiDAR-projected sparse depth + sky/dynamic masks; `.npz` with intrinsics, cam2world, distortion | Yes | Waymo (non-commercial terms, see below) | not stated on repo; see 02 | not stated; example training launch uses 8 GPUs | Apache-2.0 code; Waymo weights on HF; needs LiDAR depth for inputs; compiled `diff-gaussian-rasterization-feature` and `simple-knn-v2`; scene-completion demo still "soon" (Dec 2025 note) | No (compiled CUDA submodules) | Design reference only; needs LiDAR we do not have |
| **DGGT** (CVPR 2026) | Unposed RGB, 1 or 3 views, sequence length 4 default | **No** (predicts poses) | Waymo, nuScenes, AV2 | beaten by Instant NuRec by 2.0 dB on Waymo [paper] | not stated | Code Apache-2.0 (some VGGT-derived files); only a Waymo 1-view checkpoint + diffusion refiner + TAPIP3D listed; weights licence not stated here (02 found CC-BY-NC-4.0); needs compiled `pointops2` | No | Only unposed driving option; weak on our rig |
| **DrivingForward** (AAAI 2025) | 6 surround cams, 352x640 | Pose net only used in training; inference uses depth net + Gaussian net with intrinsics and the fixed cam-to-vehicle transforms | nuScenes (6 pinhole cams, ~10 % overlap); trained on one A6000, 10 epochs, ~3 days, 40 GB training memory | nuScenes 26.06 dB / SSIM 0.781 / LPIPS 0.215 (multi-frame, 352x640); single-frame 21.67 dB | 0.63 s per 6-image scene (multi-frame), 0.29 s (single-frame) | MIT code; pretrained `weights_SF`/`weights_MF` on Google Drive; installs `diff-gaussian-rasterization` (CUDA, cu113 index) | **Plausible for the networks only** [inference]: depth + Gaussian heads are ordinary PyTorch; the CUDA rasteriser is only needed to render, and we have our own renderer | Mac experiment (see ranking). Zero-shot on Tesla likely poor (nuScenes-only, pinhole) [inference] |
| **Omni-Scene** (CVPR 2025) | 6 nuScenes views, config suggests 224x400 | Not described | nuScenes (pre-processed variant) | not on README | README asks >= 1 A100 for demo/eval, >= 2 A100 to train | MIT; weights on Google Drive; needs `diff-gaussian-rasterization` + mmcv built with `FORCE_CUDA=1` | No | Skip |
| **DrivingRecon** (NeurIPS 2025) | Surround video | n/s | Waymo (inferred from flags) | not in README | n/s | Repo `EnVision-Research/DriveRecon`; **no licence or checkpoint link seen**; compiled `depth-diff-gaussian-rasterization`, `simple-knn` | No | Skip |
| **ReconDrive** (Mar 2026) | n/s (data prep doc) | n/s | nuScenes (config folder) | not in README | n/s | Apache-2.0; one stage-2 checkpoint linked on HF; builds on VGGT | Unverified | Watch |
| **VGD**, **XYZCylinder**, **Visual-Geometry-Foundation-Aware Gaussians**, DrivingScene | surround-view nuScenes | various | nuScenes | VGD +1.69 dB (high res) / +2.11 dB (low res) over DrivingForward [community summary] | n/s | not checked | n/s | Papers only |
| **FreeForward4D** (Nov 2026) | 3-view clips | No | Waymo; nuScenes and AV2 fine-tune (700 train scenes each) at 160x240 | Waymo 27.66 dB / SSIM 0.836 (2 s) | 100 K iterations at global batch 64 on H200s (count not stated) | "Code will be released" (not yet) | n/a | **Best published training recipe for us** (RGB-only labels), see C |
| **EVolSplat** (CVPR 2025) | posed images + metric depth | Yes | KITTI-360 | n/s | n/s | repo page I could read is a project site only (CC-BY-SA on the site); code licence not verified | n/s | Skip |

Sources: Instant NuRec https://arxiv.org/abs/2607.14203 , https://arxiv.org/html/2607.14203 , https://github.com/NVIDIA/instant-nurec , https://huggingface.co/nvidia/instant-nurec , https://research.nvidia.com/labs/sil/projects/instant-nurec/ ; UniSplat https://github.com/chenshi3/UniSplat ; DGGT https://github.com/xiaomi-research/dggt ; DrivingForward https://github.com/fangzhou2000/DrivingForward and https://arxiv.org/html/2409.12753v2 ; Omni-Scene https://github.com/WU-CVGL/Omni-Scene ; DrivingRecon https://github.com/EnVision-Research/DriveRecon and https://arxiv.org/abs/2412.09043 ; ReconDrive https://github.com/TuojingAI/ReconDrive ; VGD / XYZCylinder via search listing https://arxiv.org/pdf/2510.19578 , https://arxiv.org/pdf/2510.07856 ; FreeForward4D https://arxiv.org/html/2611.24007v1 ; EVolSplat https://github.com/xdimlab/EVolSplat . SplatAD and GaussianLSS were not re-checked (SplatAD is per-scene and LiDAR-based; GaussianLSS is BEV, not a splat renderer) so I leave them out.

Notes that matter:

- **Rig mismatch is the common failure.** DrivingForward/Omni-Scene/ReconDrive are nuScenes-only; UniSplat/DGGT/DrivingRecon are Waymo-centred. None has a fisheye result [paper, 02 section 2]. Instant NuRec renders only NCore **F-theta** cameras and says rectifying cameras to the training intrinsics "yields noticeably better reconstruction quality" [official] https://github.com/NVIDIA/instant-nurec . So: feed it undistorted virtual-pinhole views (what our `pipeline/` already makes from the fisheyes), and expect worse quality on the side/rear cams.
- **Resolution is tiny everywhere.** 504x280 for the 5-cam profile, 784x448 for front only; our front camera is 2896x1876. Output quality will be capped far below our per-drive fit [inference].
- **Data licences.** Waymo terms allow publishing trained weights "for non-commercial distribution only" and require carrying the licence [official] https://waymo.com/open/licensing . nuScenes licence not re-verified here (commonly stated as CC BY-NC-SA 4.0 [inference from memory, check]). Fine for this hobby project if labelled.

### A.2 General feed-forward models usable on driving video

| Model | Input | Poses | Train data | Speed / size | Licence | CUDA-only? | MPS | Fit |
|---|---|---|---|---|---|---|---|---|
| **AnySplat** | uncalibrated images, tensor `[1,K,3,448,448]`; predicts Gaussians + intrinsics + extrinsics | **None** | 9 datasets (Hypersim, ARKitScenes, BlendedMVS, ScanNet++, CO3Dv2, Objaverse, Unreal4K, WildRGBD, DL3DV); 16 A800, ~2 days [paper] | 3 views 0.171 s, 16 views 0.767 s, 64 views 4.1 s (GPU not stated); ~886 M params; voxelisation removes 30-70 % of Gaussians | code MIT; **weights licence not stated** (HF `lhjiang/anysplat`) | Repo tested on PyTorch 2.2 / CUDA 12.1; paper cites gsplat/diff-gaussian-rasterization for rendering | No port found [community search]; 886 M fp16 is ~1.8 GB so memory fits 6 GB for few views [inference]; custom renderer only needed for training/demo, not for dumping Gaussians [inference, unverified] | Mac experiment #2 on front camera only. Indoor/object-centric training, no driving results, so expect poor dynamics and scale [inference] |
| **NoPoSplat** | 2 views (3 for one ckpt), 256 or 512 px | none | RE10K, ACID, DL3DV | training ~6 h on 8x80 GB | code MIT; weights licence not stated | PyTorch 2.1.2/CUDA 11.8; optional CUDA RoPE | unverified | Two-view only; not suited to a moving rig |
| **Long-LRM** | 32 input views at 960x540 | yes (normalised cameras) | DL3DV | ~1 s after warm-up | code Apache-2.0; **weights Adobe Research License** | n/s | unverified | Dense-capture style; weak fit |
| **WorldMirror 2.0 / VGGT-Ω / MapAnything / DA3 / Pi3X** | see 02 | see 02 | see 02 | see 02 | see 02 | see 02 | MLX ports for MapAnything, VGGT-Ω, DA3 (02) | Geometry layer for the Mac |
| **Fisheye3R** (Google/Yale, Mar 2026) | adapter that adds fisheye support to VGGT, Pi3 and MapAnything | n/a | perspective sets + ASE and KITTI-360 fisheye; fisheye images synthesised from perspective with the Kannala-Brandt model | only **344,064 trainable parameters** (calibration tokens) vs ~1.23 B frozen MapAnything; **~20 h on 4x A6000** per model; ScanNet++ fisheye depth rel error 0.274 to 0.171 on MapAnything | Apache-2.0 repo but implementation "coming soon", no checkpoints | n/a | n/a | **Recipe** for fisheye adaptation, see C |

Sources: AnySplat https://github.com/InternRobotics/AnySplat , https://arxiv.org/html/2505.23716v2 ; MPS search https://github.com/jmanhype/vggt-mps , https://github.com/ghif/splat-apple (per-scene MLX/MPS 3DGS, not feed-forward), https://github.com/iffyloop/gsplat-mps (gsplat 0.1.3 Metal port, AGPL, avoid); NoPoSplat https://github.com/cvg/NoPoSplat ; Long-LRM https://github.com/arthurhero/Long-LRM ; Fisheye3R https://arxiv.org/html/2603.28896 , https://github.com/android-xr/fisheye3r ; Wid3R https://arxiv.org/pdf/2602.05321 and CAM3R https://arxiv.org/pdf/2603.22631 are camera-model-conditioned alternatives (abstract-level only, not checked).

### A.3 How outputs could seed our per-drive fit or viewer

- **PLY.** Instant NuRec writes standard 3DGS PLY (open in SuperSplat, not Preview) plus `.sky.npz` cubemap and optional `.dynamic.npz` [official] https://github.com/NVIDIA/instant-nurec . Our viewer/`export_std` already speaks PLY, so it drops in. Convert coordinate frame from NCore to our ENU rig frame [inference].
- **As initialisation.** Replace our depth-derived point init with the feed-forward Gaussians (positions + scales + colours), then run the normal per-drive optimiser for far fewer steps. Same idea NVIDIA states for NuRec refinement. Measure by held-out PSNR at equal optimiser steps vs our current init [inference].
- **As a prior / fallback** for regions the per-drive fit never saw (rear, above). Flag as `predicted`.
- **As a free baseline** to quantify the feed-forward-vs-per-drive gap on our own rig: the single most useful number for the owner.

---

## B. Generative per-frame redraw

| Model | What | Latency (published) | Our resolutions [inference] | Licence | Notes |
|---|---|---|---|---|---|
| **NVIDIA Fixer** (Nov 2025) | 0.6 B linear-DiT (Cosmos-Predict-0.6B) + DC-AE, one step, fixes 3DGUT renders, **576x1024 fixed**, RGB in/out | **H100 26.5 ms, A100 50.6 ms, H20 61.7 ms, L40 87.8 ms** per image (L40S not listed) | 1280x720 is 1.56x the pixels: ~0.08 s A100, ~0.14 s L40 (linear scaling). 2896x1876 is 9.2x: ~0.47 s A100, ~0.8 s L40 if run whole; better tile or downscale to 1024 wide and use as an appearance prior | NVIDIA Open Model License, "commercial/non-commercial"; code in `nvidia/Fixer` | Trained on internal AV data incl. 3DGUT renders (in-domain). Needs NVIDIA container deps (`transformer_engine`, per genfill REPORT), not Mac. https://huggingface.co/nvidia/Fixer |
| **Difix / Difix-ref** (Difix3D+) | SD-Turbo one-step, render (+ reference) | 76 ms/frame A100 [paper via doc 02]; HF card says 0.355 s on A100 FP32 | already measured by us: 1.6 s at 1024x576 on the Mac | NVIDIA research/non-commercial | Already integrated (genfill). https://huggingface.co/nvidia/difix |
| **Harmonizer** (NVIDIA) | colour/shadow harmonisation after Fixer | ~28 ms per 576x1024 on H100 non-temporal, 212 ms default | similar scaling | NVIDIA model card | Optional second pass. https://huggingface.co/NVIDIA/Harmonizer |
| **GEN3C** (NVIDIA, CVPR 2025) | Cosmos-7B video diffusion conditioned on a 3D cache (point-cloud renders along a camera path) | **No latency published**; ~43 GB VRAM with full offloading; tested on H100/A100 only; 121 frames per default clip; example 704x1280 | offline only, minutes per clip [inference] | code Apache-2.0, weights NVIDIA Open Model License; driving-finetuned model "planned", **not released** | Dynamic-video mode needs depth+intrinsics+extrinsics (ViPE). https://github.com/nv-tlabs/GEN3C |
| **Cosmos-Transfer2.5** | control-conditioned (edges, depth, seg) world-to-world video | no H100 latency found; default settings use >= 64 GB VRAM [community, Japanese blog] | offline | code Apache-2.0, weights NVIDIA Open Model License [community/official page] | Could re-skin renders photoreal but heavy. https://github.com/nvidia-cosmos/cosmos-transfer2.5 , https://dev.classmethod.jp/articles/nvidia-cosmos-transfer-2-5-driving-video-weather/ |
| **Lyra / Lyra 2.0** (NVIDIA) | video-diffusion self-distilled into a feed-forward 3DGS | not stated | not driving | code Apache-2.0; weights licence per folder | Generative-world, not reconstruction. https://github.com/nv-tlabs/lyra |

Per-frame cost estimate on a rented GPU [inference]: Fixer at 1280x720 on an L40S-class card is roughly 0.1-0.15 s/frame, so a 60 s drive at 36 fps (2,160 frames) is about 4-6 minutes, under $0.15 at $1.09/h; the 2896x1876 front frame, run whole, about 0.8 s and ~30 min per 60 s. These are linear-scaling guesses from the 576x1024 table, not measurements; a diffusion-transformer's attention cost is superlinear, so test before trusting. Real-time is plausible only at 576x1024 on an H100 (26.5 ms, ~38 fps) [inference from the published number].

Do not forget the lesson in our REPORT.md: the redraw invents plausible content (kerbs, lettering, palms), so output must stay labelled `predicted`, and the splat render is the better fixer input than a torn IBR render (pipeline/genfill/REPORT.md).

---

## C. Training our own feed-forward model on our reconstructions (Tesla auto-labeller style)

### C.1 Reference points for scale

| Recipe | Data | Compute | Source |
|---|---|---|---|
| Instant NuRec | ~40 K filtered clips (300-600 frames/cam, <= 5 cams) | ~6 days on 8 nodes, per-GPU batch 1-2 clips; backbone from DA3 ViT-B; supervision includes per-scene optimised reconstructions? **not stated** | https://arxiv.org/html/2607.14203 |
| DrivingForward | nuScenes (~850 scenes) | 1x A6000, 10 epochs, ~3 days, 40 GB | https://arxiv.org/html/2409.12753v2 |
| FreeForward4D | Waymo (count n/s) + 700 scenes each to adapt to nuScenes, AV2; labels from VGGT-Ω + MoGe-2 + Grounding DINO + SAM 2, no annotations; 160x240 | 100 K its at batch 64 (+50 K at 32), H200s | https://arxiv.org/html/2611.24007v1 |
| AnySplat | 9 datasets, pseudo-geometry from VGGT | 16 A800, ~2 days, 15 K iterations | https://arxiv.org/html/2505.23716v2 |
| Fisheye3R adapter | perspective data + 36 fisheye scenes (ASE 30, KITTI-360 6); fisheye synthesised from pinhole with Kannala-Brandt | 4x A6000, ~20 h, 40 K iterations, 344 K params | https://arxiv.org/html/2603.28896 |
| Tesla itself | fleet-scale offline auto-labelling feeding the fleet model | n/a | doc 11 section E1 (patent / community only) |

### C.2 What it would take for us [inference]

- **Data is the blocker, not GPU-hours.** Published models use hundreds to tens of thousands of clips; we have a handful of drives. Single-rig specialisation helps (Tesla's own advantage), but memorisation risk is high. Minimum sensible: **100-300 clips of 10-20 s** from varied routes, lighting and speeds, each with a full-tier per-drive fit as teacher. HF HW4 dataset rules per owner memory note should be checked before using external clips.
- **Teacher = our per-drive full-tier splat fit** (rendered RGB + depth + sky mask for held-in AND held-out cameras), as in doc 11 E2: only keep teacher pixels where multi-view agreement passes, train against ignore-masked losses, keep a gold held-out drive.
- **Student recipe (cheapest first):**
  1. **Fine-tune Instant NuRec** (`pa-multiview`) on our rig with undistorted virtual-pinhole inputs. The repo ships "two-phase dense front-camera training"; varying-camera training is *not* included, so we would adapt the front-camera recipe or write the multi-cam loop ourselves [official] https://github.com/NVIDIA/instant-nurec . 80 GB GPU for training (model card). Rough: 20-60 A100/H100-hours for a LoRA/head-only fine-tune [inference], about $30-90 at $1.39-1.89/h.
  2. **DA3-Base + new GS head from scratch on our data** (Apache DA3-Base, 02): more control and Apache, but needs far more clips. 200-500 GPU-hours [inference].
  3. **Fisheye path:** either keep virtual-pinhole crops (simple, lossy at the edges) or adapt a ray-based model with Fisheye3R-style calibration tokens (tiny; ~20 h on 4x A6000 in the paper, but their code is not released yet so we would reimplement the tokens + masked attention) [paper] https://arxiv.org/html/2603.28896 .
- **Pitfalls** (from papers above): rigs unlike the training corpus need fine-tuning (Instant NuRec limitation); low-resolution training caps the output at ~504x280 unless we also train a high-res stage; a feed-forward model is not streaming (Instant NuRec limitation: "no streaming formulation yet"); dynamics need tracks or learned motion (it has `--motion-source tracks|learned`).
- **Why Tesla looks better** [inference]: (a) same rig every time, so no calibration generalisation to learn; (b) fleet data diversity; (c) 220 ms budget with a generative decoder; (d) virtual-camera "above the car" views need only moderate fidelity. Feed-forward papers report 26-28 dB at 160x240 to 352x640, which is not comparable to our ~25 dB at much higher resolution, so do not assume feed-forward wins on our fidelity metric: the expected gain is **speed and gap-filling**, not peak quality.

---

## D. Ranked recommendation

### D.1 On the Mac now (<= 6 GB MPS, no CUDA-only kernels)

1. **DA3-Small/Base pose-conditioned depth (Apache, MLX/MPS ports) or MapAnything-apache (MLX) to seed the lite fit**, as in 02. Zero new risk; quantify init-quality gain at equal steps (held-out PSNR). Licence note: DA3 Small/Base and MapAnything-apache are Apache-2.0 (02).
2. **DrivingForward networks on MPS, front + virtual-pinhole sides, nuScenes weights** (MIT, Google Drive). Run depth + Gaussian nets only, dump a PLY, render in our own viewer, score on held-out frames. Expected: poor zero-shot (nuScenes only, 352x640) [inference], but it answers whether the Mac can host the *inference* half of a feed-forward model at all. Time-box to half a day.
3. **AnySplat on the front-camera frames** (886 M params, ~1.8 GB fp16 [inference]; weights licence unstated, label it unknown/research). Dump Gaussians + poses to PLY; judge as a geometry prior only. Skip if its forward pass calls the CUDA rasteriser unconditionally.
4. Keep Difix-ref for genfill (already works on MPS, 1.6 s at 1024x576).

### D.2 On a ~$5 RunPod test (about 3-4 h of an L40S/48 GB at ~$1.09/h; an A100 80 GB is safer for 30 GB+ inference)

1. **Instant NuRec `pa-multiview` on one Tesla drive (10-20 s clip)**: convert our undistorted 5-6 views + ego-motion + rig extrinsics to NCore V4 (the main work item), run `run_inference.py --model pa-multiview --merge --include-dynamic`, export PLY. Report: held-out PSNR vs our lite fit at the same resolution, seconds, VRAM, artefacts on side/rear views, and PSNR after 500-1000 steps of our optimiser from its PLY (init test).
2. **Fixer at 1280x720 and 2896x1876** on existing genfill chase renders: time per frame on L40S, quality vs Difix-ref. About 30 minutes, cents.
3. If time remains: **AnySplat** on the same front frames for a quality/pose comparison, and GEN3C only to read its README example timings (skip the run; 43 GB offloaded).
Stop every pod when done.

### D.3 Long-term path

1. Build the **teacher set**: full-tier per-drive splats on rented GPU for 100-300 varied clips, with held-out cameras and agreement masks (doc 11 E2).
2. **Fine-tune Instant NuRec** (or DA3-Base + GS head) on our single rig, undistorted virtual-pinhole inputs first; add fisheye calibration tokens later if edge quality matters (Fisheye3R recipe).
3. **Use the student as init + prior for every new drive**, then per-drive refine on the Mac in a few hundred steps; optional Fixer pass for the viewer, flagged `predicted`.
4. Re-evaluate when FreeForward4D, Fisheye3R and the UniSplat completion demo release code.

## E. Caveats

- Fetch summaries are from a small model reading rendered pages; fields marked "not stated" mean the page text I got did not contain them, not that they do not exist. Instant NuRec's arXiv page and HTML gave different detail (e.g. the HTML paper says model size not stated; the HF card says 202 M).
- The Fixer L40S figure is an L40 number; the L40S is similar class but not identical.
- Instant NuRec's NCore V4 conversion effort and fisheye behaviour on a Tesla rig are untested; the 30 GB VRAM requirement is from the model card minimums, and actual peak may be lower or higher.
- PSNR figures across papers are at different resolutions and view protocols and cannot be ranked against each other or against our 25 dB.
- One sentence of the Tesla analysis (C.2 "why Tesla looks better") is inference; Tesla has published no architecture, latency or data details for Reality View (doc 01).
