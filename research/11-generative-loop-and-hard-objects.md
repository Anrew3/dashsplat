# 11: The generative feedback loop, completing hard objects, sharper perception (late 2026)

Researched 2026-11-25 by web reading only. No weights were downloaded and nothing was run locally (machine rule: host was `OK`, load 12.8, swap 73 %). Extends 05 (diffusion route), 07 (perception), 08 (geometry, splats, generative fill), 09 (vehicles, data) and 10 (bake-off). I do not repeat their tables; where a model is already there I only add what changed.

**Labels.** [official] = vendor repo, model card or project page I fetched. [paper] = arXiv/venue abstract I fetched or saw in search. [community] = third-party port, blog or forum. [inference] = my reasoning, to be tested. "Not found" = searched, nothing citable. Many pages showed only an abstract, so a quality claim marked [paper] is the authors' claim, not our measurement. Search summaries were used for some items; those say "search summary".

**What the repo already did that this report builds on** (read before this research):
- `pipeline/genfill` ran **Difix-ref** (SD-Turbo, 1 step, `nvidia/difix_ref`) on the Studio's MPS: 1.4-2.4 s per 1408x896 view, peak Metal memory about 14 GB. At timestep 199 it cut LPIPS 28-40 % against the real photo but lost 0.5-1.5 dB PSNR (plausible detail, not the right detail); t99 keeps PSNR within 0.3 dB; 60-degree poses are "mostly invention" (`pipeline/genfill/REPORT.md` section 10). So a fixer is a look-improver, not a measurement, and must be weighted as such.
- `pipeline/genvideo` ran **StreetNVS** (Wan2.2-5B driving video model) and prepared a Cosmos-Transfer2.5 test (`pipeline/genvideo/round2/REPORT.md`).
- `pipeline/semantics/instances.py` reconstructs poles and trees by visual hull with per-point `observed`/`predicted` flags (`INSTANCES.md`): 45 % of real-drive points are predicted; trees are crown blobs cut where they meet neighbours; of 69 pole seeds 7 reconstructed, 23 fell back.
- Bake-off (research/10): SegFormer-B2 stays; Mask2Former-Vistas is better on poles (hit 0.91 vs 0.74) but its licence is unreadable, so eval only; RF-DETR-Seg beats mask components for vehicles (recall 0.88 vs 0.73).
- The lite fitter works on 724x469 virtual pinholes while the sensors give 2896x1876 (front) and 1448x938 (fisheyes); SPLAT.md notes "full-res needs masks at native size".

---

## 0. Summary

1. **Loop design (section 7).** Keep the repo's existing contract (observed / predicted) and add a third, stricter state `generated` (appearance invented by a diffusion model) with a round number and a confidence. Generative output is allowed to fill only where no photo supports the pixel or voxel, enters the optimiser as a down-weighted pseudo-view, and must pass a **real-view gate** (score on held-out real photographs, silhouette agreement with real masks) before it is kept. Stop after 2-3 rounds or when held-out real-photo PSNR/LPIPS stops improving.
2. **Scene-level fixers.** On the GPU tier the best-documented, commercially usable fixer is **NVIDIA Fixer** (`nvidia/Fixer`, Cosmos-0.6B, 26-88 ms per 576x1024 image, NVIDIA Open Model License, commercial allowed) plus **Harmonizer** for colour/shadow. The Mac already has Difix-ref (non-commercial). **FreeFix** (no fine-tuning, per-pixel confidence) is the closest published match to the loop we want, but code licence is unknown.
3. **Per-object completion.** TRELLIS.2 (MIT, 24 GB+) and SAM 3D Objects (SAM License, gated) generate objects from one image; **none takes measured geometry as a hard constraint**. The relevant 2026 papers (MM-TRELLIS: multi-view cycle + LiDAR guidance on vehicles; ReconViaGen; Axolotl3D partial point cloud; Stream3D) do, but only MM-TRELLIS has code, with no licence stated and a CUDA-only stack. For trees, no off-the-shelf model fits our case; the practical route is our own hull plus a space-colonisation growth step (Tree-D Fusion idea, repo not found) and treating foliage as a flagged volume.
4. **Thin things and signs.** Nothing off the shelf. Poles already work (hull). Wires: fit a catenary between pole tops to ridge detections, triangulated across views [inference; a patent and an AAAI paper point the same way]. Signs: rectify to the fitted plane, fuse frames, then optionally super-resolve the fused plate; keep every generated glyph flagged and OCR-check it.
5. **Do not super-resolve training frames.** Per-frame SR breaks multi-view consistency (SplatSuRe, SuperGS). Our frames are already native resolution; the win is to stop downscaling to 724 px.
6. **Depth.** New and decisive: **Depth Pro 2** (Apple, arXiv 2611.26603, 19 Nov 2026) with 24 M and 97 M variants, native-resolution video mode, MPS and Core ML builds, 1.5 GB at 854x480 for the small one. Research-only weights (fine, label it). MoGe-2 is MIT but has no macOS path in its newest repo.
7. **Self-training.** Use 3D fusion as the teacher, not the model's own confidence. LoRA on SegFormer is documented by the HF PEFT guide and is cheap. Hold out a fixed hand-labelled gold set and whole camera/time segments.

---

## A. Iterative generative refinement of 3D / splat scenes

### A1. Candidates

| Candidate | What it does for us | Quality evidence | Licence (code / weights) | Compute | MPS | HF / link | Maturity |
|---|---|---|---|---|---|---|---|
| **Difix3D+ / Difix / Difix-ref** | One-step fixer for rendered novel views; offline mode cleans pseudo-views and distils back, online mode cleans at render time | Authors: about 2x FID gain [paper] https://arxiv.org/html/2503.01774v1 . Ours: LPIPS -28 to -40 %, PSNR -0.5 to -1.5 dB (genfill REPORT) | NVIDIA License, "research and development / non-commercial use only", plus sd-turbo licence [official] https://huggingface.co/nvidia/difix , https://github.com/nv-tlabs/Difix3D | 0.9 B UNet, 576x1024, 1 step (`timesteps=[199]`) | **Runs**: 1.4-2.4 s per view, peak about 14 GB at 1408x896 (ours) | https://huggingface.co/nvidia/difix , `nvidia/difix_ref` | Flagged by NVIDIA as "previous generation"; code Nov 2025 |
| **NVIDIA Fixer (V2)** | Same job, Cosmos-Predict-0.6B linear DiT; trained on an internal AV dataset; "Fixer" is the commercial line | Blog: small PSNR gain on a sample scene (16.58 to 16.61) with fewer holes [community/vendor, search summary] https://developer.nvidia.com/blog/how-to-enhance-3d-gaussian-reconstruction-quality-for-simulation/ | Code Apache-2.0 [official] https://github.com/nv-tlabs/Fixer ; weights NVIDIA Open Model License, commercial and non-commercial [official] https://huggingface.co/nvidia/Fixer | 0.6 B; H100 26.5 ms, A100 50.6, L40 87.8 ms per 576x1024 image | Runs in the cosmos-predict2 CUDA container; no Mac path found | https://huggingface.co/nvidia/Fixer | Newest permissive option; "do not deploy in a vehicle" |
| **Harmonizer (DiffusionHarmonizer)** | Single-step colour, lighting and shadow harmonisation of renders, incl. shadows for inserted dynamic objects; temporal mode | Model card, no numbers [official] https://huggingface.co/NVIDIA/Harmonizer | NVIDIA Open Model License | H100 about 212 ms/img temporal, 28 ms non-temporal; Ampere+ | No | https://huggingface.co/NVIDIA/Harmonizer | Fits our "rig exposure differs per lens" problem (SPLAT.md: side lenses x0.53-0.64) and vehicles pasted into the scene |
| **FreeFix** (arXiv 2601.20857, 3DV 2026) | Interleaves "render extrapolated view, refine with a pretrained image diffusion model, update 3DGS, next view"; a per-pixel confidence map from the splats steers the refinement; no fine-tuning | Claims parity with or above fine-tuned fixers, Waymo and Mip-NeRF 360 [paper] https://arxiv.org/abs/2601.20857 , https://xdimlab.github.io/freefix | Not found | Image diffusion (no video) | Unknown | none found | Closest to the loop we want; read the paper for the confidence formula |
| **GSFixer** (ICML 2026) | Video diffusion (CogVideoX-5b-I2V) guided by VGGT geometry and DINOv2 features of reference views | Claims better artifact repair on DL3DV-Res [paper/official] https://github.com/gvclab/GSFixer | Not stated in repo | Tested on H20/H100 | No | HF checkpoints per README | Heavier; generic scenes, not driving |
| **StreetCrafter** | LiDAR-conditioned video diffusion, then distilled into dynamic 3DGS | Search summary: up to 45 min per 100 frames on an A100 [paper] https://arxiv.org/html/2412.13188v3 | Not stated; weights on Google Drive, **needs LiDAR renderings** [official] https://github.com/zju3dv/street_crafter | A100/A800 80 GB | No | none | We have no LiDAR; our splat depth is a substitute [inference] |
| **ReconDreamer / ReconDreamer++** | "DriveRestorer" removes ghosting in off-trajectory renders, progressive data update, then re-trains the 3DGS | Beats DriveDreamer4D on large lane shifts [paper] https://arxiv.org/html/2411.19548v1 ; ++ adds component decoupling and a deformation [paper] https://arxiv.org/pdf/2512.23983v1 | Code public, licence not stated; weights only for some Street-Gaussians scenes [official] https://github.com/GigaAI-research/ReconDreamer | Needs boxes + Waymo-style data | No | none | The cleanest description of the "restore online, re-fit progressively" loop |
| **DriveDreamer4D** | World-model novel-trajectory videos as extra 4D-GS training data | [paper] https://arxiv.org/pdf/2410.13571v1 | No licence; only a PVG example checkpoint released [official] https://github.com/GigaAI-research/DriveDreamer4D | CUDA 12.1, gsplat 1.3 | No | none | Reference, not adoptable |
| **FreeVS** | Generative view synthesis on a free trajectory | Listed on relatedrepos, about 163 stars, last update Feb 2025 [community] https://relatedrepos.com/gh/esdolo/FreeVS | Not found | | | | Skip |
| **GEN3C** | Camera-controlled video from a 3D cache; multiview and dynamic-video modes using poses/depth from ViPE or VGGT | [official] https://github.com/nv-tlabs/GEN3C | Code Apache-2.0, weights NVIDIA Open Model License | A100/H100 only; about 43 GB with full offload; 121 frames per run | No | https://huggingface.co/nvidia/GEN3C-Cosmos-7B | Driving-finetuned model "planned", not released |
| **ViewCrafter** | Point-cloud-conditioned video diffusion (needs DUSt3R) | [official] https://github.com/Drexubery/ViewCrafter | Apache-2.0; "research exploration" | 13.8-23.5 GB on a 40 GB A100, 50-120 s | No | https://huggingface.co/Drexubery/ViewCrafter_25 | Object-scale, not street-scale |
| **ReconX, 3DGS-Enhancer** | Sparse-view video-diffusion repair | [paper] https://arxiv.org/html/2408.16767v4 , https://arxiv.org/html/2410.16266v1 | 3DGS-Enhancer repo exists (xiliu8006), licence not read | | | | Generic sparse-view; lower fit than driving-specific |
| **Cosmos-Predict2.5 (2B/14B, `auto/multiview` 7-camera) and Transfer2.5** | Driving world models; Transfer is spatially conditioned (depth, edge, blur) | [official] https://huggingface.co/nvidia/Cosmos-Predict2.5-2B , https://github.com/nvidia-cosmos/cosmos-transfer2.5 | Code Apache-2.0, models NVIDIA Open Model License | A100+ | No | same | Already queued in genvideo round 2; the newer "Cosmos 3" licence not checked |
| **Hybrid Gaussian Splatting for novel urban view synthesis** (Qualcomm) | Two-stage 3DGS then single-step diffusion enhancer fine-tuned on street-scene 3DGS artifacts | Enhancer fine-tune raises the score 0.423 to 0.455 over the pretrained fixer [paper, search summary] https://arxiv.org/html/2510.12308 | Not read | | | | Evidence that fine-tuning a fixer on our own artifacts pays |
| **StreetUnveiler, T-3DGS, RobustSplat** | Remove movers from in-car video | StreetUnveiler: naive-mask inpainting blurs large regions, so it uses time-reversal inpainting [paper] https://www.arxiv.org/pdf/2405.18416 ; T-3DGS/RobustSplat mask transients in the loss [paper] https://arxiv.org/html/2412.00155v2 , https://arxiv.org/pdf/2506.02751 | not read | | | | Supports masked loss over inpainting |

### A2. How the loop works in each (what to copy)

- **Difix3D+ progressive update** [paper search summary] https://arxiv.org/html/2503.01774v1 : every N iterations (1.5k to 2k, sources differ) move the training poses toward novel views, render, fix with the one-step model, add as pseudo-training images, keep training. Online mode additionally fixes at render time. The repo ships `ns-train difix3d` and a gsplat trainer [official] https://github.com/nv-tlabs/Difix3D .
- **ReconDreamer**: restorer trained on pairs of (artifacted render, clean render of nearby real view); progressive: extend the lateral offset gradually (so the fixer always sees small gaps) [paper] https://arxiv.org/html/2411.19548v1 .
- **FreeFix**: per-view alternation (one view at a time: render, refine, update splats) with a confidence map steering the diffusion [paper] https://arxiv.org/abs/2601.20857 .
- **Common failure**: the fixer is trained on a different camera model and image statistics. Ours (HW4, wide fisheye, rolling shutter) differs, which is why Hybrid-GS style fine-tuning on our own renders is worth testing on the GPU tier [inference].

### A3. Fit to dashcam driving (verdict)

- Our case differs from Waymo-trained work: no LiDAR, forward-moving car, objects seen mostly at grazing angles. Lane-shift novel views (what Difix, ReconDreamer, StreetCrafter all target) are exactly what the viewer needs, because the viewer's camera leaves the driven path.
- **Use as a render-time and pseudo-view generator, never as a measurement** (consistent with genfill's measured -0.5 to -1.5 dB). Keep the reference-image variant: conditioning on a real photograph is what limited invention.
- Compute (inference from vendor numbers): Fixer at about 50-90 ms per 576x1024 image means a 300-keyframe, 6-camera pass of 1800 pseudo-views costs about 2-3 GPU-minutes. Cheap enough to run every round. Video models (StreetCrafter, GSFixer, StreetNVS) are 100-1000x more expensive per frame.
- Licence order for a product: Fixer / Harmonizer / Cosmos (NVIDIA Open Model, commercial ok) > Difix, GEN3C weights (check) > anything with no stated licence (GSFixer, ReconDreamer, FreeFix, DriveDreamer4D). For this hobby project all are usable if labelled.

---

## B. Per-object 3D completion, then constrained re-fit

### B1. Generators

| Candidate | Input | Quality evidence | Licence | VRAM / time | MPS | Link | Notes |
|---|---|---|---|---|---|---|---|
| **TRELLIS.2 (4 B)** | Single image (shape-conditioned texturing also) | PBR GLB; H100 about 3 s at 512^3, 17 s at 1024^3 [official] https://huggingface.co/microsoft/TRELLIS.2-4B | **MIT** (nvdiffrast/nvdiffrec own licences) | >= 24 GB, verified A100/H100 | Community ports: PyTorch-MPS (needs >= 24 GB per one report) and an **MLX** port: textured shoe peaks 6.75 GB on a 16 GB M2 Pro but takes 21 min; complex objects up to 63.8 GiB; Metal command-buffer failures seen [community] https://github.com/lyonsno/trellis2mlx , https://korben.info/en/trellis-mac-microsoft-image-to-3d-apple-silicon.html | HF Space https://huggingface.co/spaces/microsoft/TRELLIS.2 ; multi-image Space (unlicensed, currently erroring) https://huggingface.co/spaces/opsiclear-admin/Trellis.2.multiview | Best permissive generator; not for the 6 GB Mac budget |
| **TRELLIS (v1, 1.2 B)** | Single or **multi-image** (tuning-free, Dec 2024), Gaussians/mesh/radiance out | Official | **MIT** (two submodules differ) | >= 16 GB | no official | https://github.com/microsoft/TRELLIS | Base for MM-TRELLIS and ReconViaGen |
| **SAM 3D Objects** | Image + mask; outputs pose, shape, texture, layout; Gaussian PLY in examples; no multi-view | Meta; 2026-06 added a 3D-artist object set + leaderboard [official] https://github.com/facebookresearch/sam-3d-objects | **SAM License** (read: royalty-free, derivative works allowed, no military/ITAR use, trade-control compliance, acknowledge in publications, includes indemnity; commercial use not explicitly addressed) https://raw.githubusercontent.com/facebookresearch/sam-3d-objects/main/LICENSE ; gated HF https://huggingface.co/facebook/sam-3d-objects | VRAM not stated | Community MLX bundle, 13.7 GB download, no timings [community] https://huggingface.co/appautomaton/sam-3d-objects-mlx | Scene layout output is useful: it yields pose relative to the camera, which we can check against our 3D box |
| **Hunyuan3D 2.1** | Image to PBR mesh | | Tencent community licence, **excludes EU, UK, South Korea**; extra licence above 1 M MAU [official] https://www.huggingface.co/tencent/Hunyuan3D-2.1/blob/main/README.md | about 10 GB shape, 21 GB texture (08) | no | | Skip if the viewer may be shown in Europe |
| **SPAR3D / Stable Fast 3D** | Single image; SPAR3D adds an **editable point cloud** to fix back sides | | Stability licence (see 08: free under about USD 1 M revenue) | SF3D about 6 GB; SPAR3D 7-10.5 GB | **Official, experimental MPS**, needs macOS 15.2+ and recommends CPU under 32 GB [official] https://github.com/Stability-AI/stable-point-aware-3d , https://github.com/Stability-AI/stable-fast-3d | | Only candidate with a point-cloud hook, quality lower; the hook could take our measured visual-hull points [inference] |
| **MM-TRELLIS** (arXiv 2606.24301) | Multi-view real images + LiDAR cloud, Waymo vehicles; multi-view cycle conditioning, point-cloud guidance in denoising, 3DGS-opacity floater filter | Says it beats prior methods on Waymo vehicles [paper] https://arxiv.org/abs/2606.24301 | Repo exists, inference code only, **no licence stated** [official] https://github.com/HongliXiao/MM-TRELLIS | Needs xformers, spconv, kaolin, nvdiffrast, pytorch3d; tested on H20 | no | | **Our vehicle case almost exactly**; replace LiDAR by our visual hull / tracked-box surface points [inference] |
| **ReconViaGen** (2510.23306) | Multi-view with VGGT reconstruction features inside TRELLIS | Says complete and consistent with inputs [paper] https://arxiv.org/abs/2510.23306 | not found | | | | Read for the conditioning trick |
| **Axolotl3D** (ECCV 2026, 2607.20660) | Images + visibility masks + camera params + **partial point cloud** | Toys4K, OmniObject3D [paper] https://arxiv.org/abs/2607.20660 | no code link | | | | Closest to "complete from measured partial points"; no release yet |
| **Stream3D** (2605.21472) | Training-free evidential memory around a frozen generator (SAM 3D, TRELLIS, Hunyuan3D) for long monocular streams | [paper] https://arxiv.org/abs/2605.21472 | project page only | | | | The chosen-frames idea is what our view selection already does |
| **WorldRecon** (2610.18846) | TRELLIS.2 fine-tuned to scene blocks from point-cloud crops + images; PBR | Indoor only [paper] https://arxiv.org/abs/2610.18846 | none stated | | | | Watch; not driving |
| **GaussianObject, Zero-P-to-3** | Sparse view to object Gaussians / partial-view zero shot | Not fetched this round | | | | https://arxiv.org/pdf/2505.23054 | Lower priority than TRELLIS-family |

**Finding.** Single-image generators give a plausible shape; our need is "measured where seen, generated elsewhere". Published ways to make that constraint hold: (1) multi-view conditioning plus point guidance inside denoising (MM-TRELLIS), (2) extra encoder features from a reconstruction model (ReconViaGen), (3) **post-hoc Procrustes/ICP of the generated object to the measured points, then keep measured geometry** (08 section 4, [inference], needs no new model). (3) is implementable now; (1) is the better one on the GPU tier.

### B2. Trees and vegetation

| Candidate | What it offers | Evidence | Licence | Fit |
|---|---|---|---|---|
| **Tree-D Fusion** (ECCV 2025) | Genus-conditioned diffusion-distilled 3D envelope from a single street-level image, then **space colonisation** grows a branching structure inside it; 600 k models; height and DBH close to measured | https://arxiv.org/pdf/2407.10330 , https://www.cs.purdue.edu/cgvlab/www/publications/Lee24ECCV | Repo not found (GitHub URL guessed returned 404; check the project page) | The envelope-then-grow recipe is what we can do ourselves: our visual hull is the envelope; space colonisation on its interior is classical [inference] |
| **GaussianPlant** (2512.14087) | 3DGS with structure primitives: branches as cylinders, leaves as disks, joint optimisation, graph structure that recovers occluded branches | [paper] https://arxiv.org/abs/2512.14087 | Paper CC BY-SA; no code link found | Right idea for the flagged volume; needs many views of one plant, we get 35-60 passing views per tree |
| **LeafFit** (Eurographics 2026, 2602.11577) | Plant assets from 3DGS by fitting a template leaf mesh with differentiable moving least squares | https://arxiv.org/html/2602.11577 | not read | Gives instanced leaves: a compact display form for the viewer |
| **L-system and grammar inference**: Latent L-systems (transformer tree generator), image-to-L-system captioning, inverse procedural modelling | 2D proofs of concept; none ingests street photos | https://dl.acm.org/doi/full/10.1145/3627101 , https://arxiv.org/pdf/2305.06483 | | Not production-ready |
| **TreeStructor** (TGRS 2025), PyTLidar, treeX | Individual trees from **LiDAR** point clouds, neural ranking | https://lewkesy.github.io/treestructor/static/pdfs/paper.pdf | not checked | We have no LiDAR; skip. "TreeSeg" not found under that name |
| TRELLIS.2 / SAM 3D on a tree crop | Plausible tree mesh from one image | no tree-specific evidence found | MIT / SAM | Likely a generic "tree-like blob"; test, but flag fully `generated` |

**Plan for trees** [inference]: crown = observed hull (kept, as now); fix the INSTANCES.md failure mode (blobs) by (a) classifying hull cells by local thickness into trunk, large branch, foliage volume; (b) growing branches by space colonisation inside the hull for **display**, leaf cards sampled with the colour of the nearest observed hull cell; (c) the hidden side is the same recipe with flag `predicted`; (d) generated pieces never touch the observed surface cells. Evaluate on the six fixture trees (hw4 hull IoU 0.78) and by held-out-camera silhouette IoU on real trees.

### B3. Thin structures (poles, sign posts, wires, fences)

- **Poles**: hull already gives centimetre-level axis and radius (INSTANCES.md: 1.6 cm radius error). Keep.
- **Wires** [inference, with leads]: model each as a catenary between two supports (pole tops, building anchors), fit to ridge-filter detections in several views by multi-view least squares. Leads: a catenary-constrained Gaussian wire method exists only as a Chinese patent application (CN121982199-A, search summary) https://www.goveda.com/patent/CN-121982199-A ; direction-sensitive Gaussian kernels for distribution lines (EAI Energy Web, Mar 2026, search summary) https://publications.eai.eu/index.php/ew/article/download/11921/3998/29398 . Slender3D (AAAI 2026) uses curve-guided SfM to initialise 2D Gaussians and a segmentation network with 3D priors for thin masks https://ojs.aaai.org/index.php/AAAI/article/view/37979 . Curve-Aware Gaussian Splatting reconstructs parametric 3D curves from multi-view edge maps https://arxiv.org/html/2506.21401v3 ; EdgeGaussians does similar with licence not stated https://github.com/kunalchelani/EdgeGaussians . None is driving-tested. Cityscapes SegFormer has no wire class.
- **Fences / railings**: no dedicated method found. Treat as a repeated thin pattern: fit a line of posts from the pole hull and a texture-card plane for the mesh [inference].
- **Depth help**: MoGe-3 (Aug 2026) attributes thin-structure blur to 2D decoders and uses sparse 3D refinement [paper] https://arxiv.org/abs/2607.17967 ; see D.

### B4. Sign faces and text

- Pipeline [inference, from existing instance code]: the plate quad is already fitted (class-7 cells, PCA plane, 3-97 % extents). (1) Warp each view's crop to a canonical plate grid via the plane homography; (2) weight by viewing angle, distance, blur (Laplacian), reject occluded pixels; (3) sub-pixel register (ECC) and fuse (weighted median or Huber mean); (4) optional single-step SR on the fused image; (5) OCR the fused and the SR images, and keep the SR result only if the text agrees (else keep the fused image, flag `generated` off).
- Evidence for fusing frames with homographies: Wang et al. CBDAR 2013 https://people.csail.mit.edu/teller/pubs/WangEtAl_CBDAR_2013.pdf ; multi-frame plate restoration MF-LPR2 (2025, id not confirmed) is the recent analogue; text-prior single-image SR TPGSR https://arxiv.org/pdf/2106.15368 improves recognition on TextZoom but is a text-reading aid, and it can invent legible-looking wrong glyphs [inference].
- SR models: **Real-ESRGAN** BSD-3-Clause, `realesr-general-x4v3` small model [official] https://github.com/xinntao/Real-ESRGAN (no Apple-silicon path; ncnn-vulkan builds exist); **SeedVR2-3B** Apache-2.0, one-step diffusion, ComfyUI nodes with documented Apple-Silicon fixes but **no measured 16 GB figure**, GGUF Q4_K_M weights 1.9 GB [official] https://huggingface.co/ByteDance-Seed/SeedVR2-3B , [community] https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler . Model card warns it "can oversharpen".

### B5. Curbs and facades

- **Curbs**: no model fixes curb height. The measurable route is a road height field with step-preserving smoothing (08 test 5). A generative route is not needed; but the curb is the best candidate for **auto-labelling** (section E): project the height-field step into every image to create the class that SegFormer-Cityscapes lacks and Vistas (licence-blocked) has.
- **Facades**: GS4Buildings (planar priors from LoD2 models, ISPRS 2025) https://arxiv.org/abs/2508.07355 ; GS4City (window/door masks from LoD3, Apr 2026) https://arxiv.org/html/2604.11401v1 ; a Feb 2026 ISPRS paper on 3DGS for metric facade orthophotos https://isprs-archives.copernicus.org/articles/XLVIII-2-W12-2026/383/2026/ . All lean on city models. For us: fit planes to depth, rectify photo strips (the road-atlas machinery already de-bands exposure), flag unseen strips `predicted` by plane continuation. No facade-completion generative model found.

### B6. Vehicles

- Use SAM 3D Objects (layout) or TRELLIS.2 with the best-crop and the **measured box**; MM-TRELLIS is the template for adding multi-view and surface-point guidance. Texture: `Hunyuan3D-Paint` is territory-restricted; TEXGen supports texture completion from sparse views (arXiv 2411.14740, search summary) https://arxiv.org/html/2411.14740 ; Meta 3D TextureGen: paper only, no released weights found https://ai.meta.com/research/publications/meta-3d-texturegen-fast-and-consistent-texture-generation-for-3d-objects/ ; Paint3D not examined. Cheaper and safer: re-project the real photos onto a catalogue mesh from the viewed sides (existing `texmesh.py`), and use generation only for the unseen side, with side-symmetry as a baseline [inference].

---

## C. Texturing, inpainting and super-resolution

### C1. Removing vehicles from photos

| Model | Licence | VRAM / speed | Verdict |
|---|---|---|---|
| **ProPainter** | NTU S-Lab License 1.0, **non-commercial** [official] https://github.com/sczhou/ProPainter | 640x480, 50 frames: 6 GB fp16; 1280x720: 19 GB | Non-commercial acceptable here; label it. No MPS statement |
| **DiffuEraser** | Apache-2.0 but must comply with ProPainter's licence (it uses it as prior) [official] https://github.com/lixiaowen-xw/DiffuEraser | 250 frames at 640x360: 12 GB, 92 s; 960x540: 20 GB | GPU tier only. Better completeness/temporal consistency by authors' claim |
| **MiniMax-Remover** | Not stated in README | "6 steps, no CFG", simplified DiT on Wan VAE; no VRAM given [official] https://github.com/zibojia/MiniMax-Remover , https://huggingface.co/zibojia/minimax-remover | Check licence before use |

**Recommendation**: for splat/atlas fitting, **mask movers out of the loss** (T-3DGS / RobustSplat idea; StreetUnveiler reports naive-mask inpainting blurs large regions). This is what the lite fitter does now. Use inpainting only for (a) the road atlas under a stationary car in front of the camera, where no other frame sees the road, and (b) producing a reference photo for the fixer. Inpainted pixels are `generated`, never training truth.

### C2. Super-resolution

- **Does SR before reconstruction help?** Evidence says: applied per frame, no. SplatSuRe: SR on each low-res input independently "causes multi-view inconsistencies and blurry renders"; its fix applies SR only in regions that lack high-frequency supervision [paper] https://arxiv.org/abs/2512.02172 . SuperGS adds multi-view voting over inconsistent SR pseudo-labels; a 3DSR paper argues diffusion SR adds detail that is generated and view-dependent (search summary) https://arxiv.org/html/2508.04090v1 . 
- **For us** [inference]: front is 2896 px and fisheyes 1448 px, ours is not the low-resolution regime; the loss is from our downscale to 724 px. Remove the downscale first (Section D tiling), compare held-out PSNR/LPIPS; only then consider SplatSuRe-style selective SR for **distant, undersampled regions** with the result flagged `generated` and its weight low. Never SR the training photos wholesale.
- Video SR for dashcam: SeedVR2 (above) is the 2025-26 reference; STAR/FlashVSR not examined (not researched).

### C3. Mesh/splat texture completion

TEXGen, Hunyuan3D-Paint, Paint3D, TextureGen: see B6. For splats, appearance completion happens through the fixer loop (A), not a UV model.

---

## D. Sharp, high-resolution, consistent depth and normals

### D1. Table

| Model | Edge sharpness / thin things | Multi-frame | Speed and memory | MPS | Licence (code / weights) | Link |
|---|---|---|---|---|---|---|
| **Depth Pro 2** (Apple, 2611.26603, Nov 2026) | Native resolution, "sharper and more temporally stable" as size grows; no numbers on the page I read | **Yes**: `infer_video` 16-frame clips overlapping 4, or live causal mode | S 24 M, B 97 M, L 334 M, H+ 872 M; Core ML builds: S **1.5 GB at 854x480, 5 GB at 1280x720**; L 4 / 18 GB; shrinking input "loses detail and can shift scale" | **Yes**: auto-selects MPS; Core ML needs macOS 15+; ONNX and LiteRT ports exist | Code and weights **research-only** ("non-commercial scientific research and academic development", `apple-amlr`) [official] https://github.com/apple-aiml-research/ml-depth-pro-2 | https://huggingface.co/apple/DepthPro2 , https://huggingface.co/apple/DepthPro2-coreml , https://arxiv.org/abs/2611.26603 |
| **Depth Pro (v1)** | Boundary F1 benchmark origin | none | 2.25 MP map in 0.3 s on a GPU [official]; on M4 Pro MPS fp16 3.76 s, 7.0 GB at 3024x2268 [community] https://huggingface.co/ntoan199/DepthPro-mlx | Yes (community MLX ports) | Apple Sample Code License, no research-only wording in the text (weights conversions say not explicit about commercial use) https://raw.githubusercontent.com/apple/ml-depth-pro/main/LICENSE | https://huggingface.co/apple/DepthPro |
| **MoGe-2** | Claims comparable boundaries with better metric scale (search summary) https://arxiv.org/pdf/2507.02546 | no | 60 ms ViT-L on A100 fp16 | Repo says macOS unsupported (because of MoGe-3's Triton dependency); MoGe-2 itself unverified | Code MIT (DINOv2 part Apache); weights MIT on the HF card https://huggingface.co/Ruicheng/moge-2-vitl-normal | https://github.com/microsoft/MoGe |
| **MoGe-3** (Aug 2026, 2607.17967; `moge-3-vitl` 370 M, `moge-3-vitg` 1.25 B) | Sparse-voxel refinement aimed at thin structures and small objects; no numbers on the page | no | not stated | **No** (Triton / FlexGEMM) | MIT HF tag https://huggingface.co/Ruicheng/moge-3-vitl | https://arxiv.org/abs/2607.17967 |
| **PointDiT** (2607.02515) | Per-dataset boundary F1 avg 10.50 vs Depth Pro 9.41 and MoGe-2 7.40, thin-structure claim (search summary, scales differ) | no | n/a | | No code statement | https://arxiv.org/abs/2607.02515 |
| **Depth Anything 3** | Multi-view, pose-conditioned, sky, 3DGS head, metric variants | yes (DA3-Streaming under 12 GB) | already in use | MLX (08) | Small, Base, METRIC-Large, MONO-Large Apache-2.0; Large, Giant, Nested-Giant **CC BY-NC 4.0** [official] https://github.com/ByteDance-Seed/Depth-Anything-3 | |
| **Video Depth Anything** | temporal consistency | yes; streaming mode loses accuracy (ScanNet d1 0.926 to 0.836) | Small 6.8 GB fp16 on 1x32x518x518 | no | Small Apache-2.0; Base/Large CC BY-NC [official] https://github.com/DepthAnything/Video-Depth-Anything | |
| **UniDepth V2** | `EdgeGuidedLocalSSI`, confidence, flexible shapes | no | n/a | | CC BY-NC 4.0 [official] https://github.com/lpiccinelli-eth/UniDepth | |
| **Metric3D v2** | Normals from ViT models | no | resizes to 512x1088 | | Code BSD-2; weights not checked https://github.com/YvanYin/Metric3D | |
| **Marigold** (depth/normals/IID v1.1) | Diffusion; ensemble helps | no | 4 steps, ensemble 1-10 | `--apple_silicon` flag | Code Apache-2.0, weights RAIL++-M [official] https://github.com/prs-eth/Marigold | |
| **StableNormal (turbo)** | Normals; turbo 10x faster | no | | not stated | Apache-2.0 [official] https://github.com/Stable-X/StableNormal | |
| **Lotus / Lotus-2** | Depth+normal single-step regression variants | no | | not stated | Lotus Apache-2.0 [official] https://github.com/EnVision-Research/Lotus | Lotus-2 not read |

Honest comparisons: no source here measures edge sharpness on our thin objects. The bake-off's pole boxes (`pipeline/lite/bakeoff/boxlabels.py`, 23 poles) can be reused: score depth discontinuity agreement at pole silhouettes [inference].

### D2. Tiled and full-resolution inference

- **Depth Pro 2** is designed for full-resolution frames and gives the sharpest edges at native size [official] https://github.com/apple-aiml-research/ml-depth-pro-2 . Per-image memory grows with size; on 16 GB use S/B and the 854x480 to 1280x720 range, or tile with overlap and fit scale between tiles (scale shifts if the input is shrunk) [inference].
- **Segmentation tiles**: sliding windows with Gaussian-weighted logits are standard for Mask2Former (a 2026 paper uses 896x896 at stride 384) [paper] https://arxiv.org/pdf/2606.15937 ; SAHI recommends 20 % overlap, 30-40 % when boundary misses appear [official] https://obss.github.io/sahi/guides/sliced-inference/ . Thin-object effect of tiling is not documented; a pole narrower than the overlap is cut in two but both halves are seen whole in a neighbour, which is why overlap >= object width matters [inference]. Receptive-field halo argument: https://ceur-ws.org/Vol-4300/paper12.pdf (search summary).
- **Recipe to test now**: front 2896x1876 with 1024 tiles at 25-33 % overlap (about 6 tiles) plus one downscaled full-frame pass for context; merge logits by Gaussian weights, take max over class "pole/sign/light" to protect thin classes [inference]. Fisheyes: undistort to virtual pinholes at native 1448 px, same recipe.
- **Detection**: RF-DETR-Seg at native width (10 shows 0.88 recall at 1448 px wide); tile only the far-field band above the horizon; the SAHI merge (IoS) is a possibility but this adds cost.

---

## E. Self-training and auto-labelling

### E1. What exists

- **Tesla's offline auto-labelling** [community/patent analysis]: heavy offline networks and multi-trip 3D reconstruction produce labels that train the fleet model, then the new model is deployed [community] https://teslamotorsclub.com/tmc/threads/tesla-tsla-the-investment-world-the-perpetual-investors-roundtable.139047/post-6305370 ; patent application https://patents.justia.com/patent/20220335258 . Treat as background; no primary Tesla source found for the details.
- **3D-to-2D label transfer**: Panoptic NeRF (urban) https://arxiv.org/pdf/2203.15224 and PanopticNeRF-360 https://arxiv.org/pdf/2309.10815 show fusing noisy 2D labels in 3D then rendering them back gives cleaner per-view labels; Panoptic Lifting (CVPR 2023) is robust to noisy, view-inconsistent labels https://arxiv.org/pdf/2212.09802 . Retraining a 2D network on the denoised labels is not shown in those results (search summary): it is the extension we would be doing.
- **Teacher-student, bias control**: MIC (CVPR 2023) uses an EMA teacher (momentum 0.999 best) on the unmasked image, a student on a masked one, and confidence-share weighting of the loss [paper] https://arxiv.org/abs/2212.01322 . Multi-view 3D pseudo-label refinement with class-aware and geometry-aware modules [paper] https://arxiv.org/pdf/2510.17875 ; teacher + 2D/3D cue refinement for driving panoptic UDA (PanDA) https://arxiv.org/pdf/2604.19379 ; View-to-Label alternates pseudo-label generation and fine-tuning with multi-view constraints https://arxiv.org/pdf/2305.17972 . Noisy Student (1911.04252) is the generic recipe; not fetched this round.
- **Small-data fine-tuning**: HF PEFT semantic-segmentation guide applies LoRA (rank 32 on query/value, decode head in `modules_to_save`) to SegFormer with 150 training images, about 14 % trainable parameters, results "match full fine-tuning" per the page [official] https://huggingface.co/docs/peft/main/en/task_guides/semantic_segmentation_lora . No Mask2Former-specific LoRA benchmark found. A 2026 study finds PEFT effect depends on data and architecture https://arxiv.org/html/2606.01947 .
- **Open-vocabulary labeller**: **SAM 3** (0.9 B, "other"/SAM licence, gated; text-prompted instances, video tracking) https://huggingface.co/facebook/sam3 . Official code assumes CUDA (Triton); Mac routes are community MLX/CoreML ports (e.g. `mlx-community/sam3-image`) and a mid-2026 guide says the MPS path fails on `pin_memory()` [community] https://huggingface.co/mlx-community/sam3-image . Useful offline on the GPU tier to label "utility pole", "wire", "curb", "fence", "traffic cone", with our own 3D agreement as the check.

### E2. Our loop (how to avoid confirmation bias) [inference]

1. **Teacher = 3D agreement, not model confidence.** A label survives only if >= k views of the same voxel/instance agree (hull consistency, `instances.py` already scores precision/recall per view) and an independent cue agrees (depth step for a curb, geometry for a pole axis).
2. **Different sources for train and test.** Train on drives A-C; validate on a hand-labelled gold set (the 20-frame `boxlabels` set grown to about 100 boxes, never pseudo-labelled) and on a whole held-out drive; also hold out the pillar cameras, as 08 recommends for geometry.
3. **EMA teacher, ignore-label for disagreement, class-balanced.** Pixels where teacher and 3D labels disagree get `ignore` (255), not the teacher's vote. Cap the share of any class that came from the model alone.
4. **Track drift**: per round, per-class IoU on gold, share of ignored pixels, label churn vs previous round. Stop when gold IoU for target classes stalls twice, or when it drops on any non-target class (forgetting).
5. **Targets, in order of payoff**: pole (Cityscapes pole IoU is the weak spot: hit 0.74, covered 0.37), curb, lane paint (from atlas), traffic-light face, sign face; depth edges at those same silhouettes.
6. **Licence note**: pseudo-labels produced by Mask2Former-Vistas would carry its unreadable terms; do not use it as a teacher. Use SegFormer-B2 + 3D agreement, SAM 3 (SAM License) and RF-DETR-Seg (Apache) as teachers.

---

## 6. Licence warnings (collected)

| Item | Warning |
|---|---|
| **Depth Pro 2** (code and weights) | Research only: "non-commercial scientific research and academic development" [official] https://huggingface.co/apple/DepthPro2 |
| **Depth Pro v1** | Apple Sample Code License; text read does not limit to research, but the community MLX card says it does not explicitly address commercial use |
| **Difix / Difix-ref** | NVIDIA License, non-commercial; inherits SD-Turbo licence |
| **Fixer, Harmonizer, GEN3C weights, Cosmos** | NVIDIA Open Model License (commercial ok per card); not for in-vehicle use |
| **SAM 3D Objects, SAM 3** | SAM License, gated; no military/ITAR use, trade-control compliance, indemnity clause, acknowledge in publications |
| **TRELLIS, TRELLIS.2** | MIT (submodules and nvdiffrast carry own licences) |
| **Hunyuan3D 2.1** | Excludes EU, UK, South Korea |
| **ProPainter, DiffuEraser** | NTU S-Lab, non-commercial; DiffuEraser inherits it |
| **Depth Anything 3 Large/Giant, Video Depth Anything Base/Large, UniDepth V2** | CC BY-NC 4.0. Small/Base DA3, VDA-Small are Apache-2.0 |
| **Stable Fast 3D / SPAR3D** | Stability community licence (see 08) |
| **Marigold weights** | RAIL++-M (use restrictions), code Apache |
| **Repos with no licence stated** | MM-TRELLIS, GSFixer, StreetCrafter, ReconDreamer, DriveDreamer4D, EdgeGaussians, MiniMax-Remover, FreeFix (no repo found): treat as all-rights-reserved until read |
| **Mask2Former Vistas** | Still blocked (research/10) |
| **AGPL/GPL** | None recommended here. Ultralytics-based labelers, YOLO-World etc. stay excluded |

---

## 7. Ranked plan

### 7.1 Try on the Mac now (each <= 6 GB MPS, nothing heavy, `nice -n 10`, one model resident)

1. **Native-resolution tiled segmentation with the existing SegFormer-B2** (0 new weights). Front 2896 px in 1024 tiles, 25-33 % overlap, Gaussian-blended logits, plus one downscaled pass; fisheyes at native 1448. Score pole/sign/light on the 23/15/15 boxes of research/10. Decision: adopt if pole hit >= 0.85 (default 0.74) without a licence change. Memory about 2.5 GB (SegFormer measured 2.5 GB).
2. **Depth Pro 2-S and -B** (Core ML or MPS) on native crops 854x480 to 1280x720 (S about 1.5-5 GB). Compare against current DA-V2/DA3-S at the pole and sign silhouettes (boundary F1 on the pole boxes) and for 8-frame temporal flicker. Decision: if boundary gain >= 20 % relative and flicker lower, add as the keyframe depth source for instance carving (INSTANCES.md uses depth to flag occluders). Label outputs "research-only".
3. **Tree/pole completion inside our own code, no model**: classify hull thickness, grow branches by space colonisation in the hull (display only), leaf cards, `predicted` flag; wire catenary fit between pole tops. Pure CPU, tests on fixtures (truth exists).
4. **Sign rectify-and-fuse** (`instances.py` plate quad, ECC, robust fuse), then Real-ESRGAN-general only as an optional step via ncnn/CPU, with the OCR agreement gate. Measures legibility gain without any diffusion model.
5. **LoRA SegFormer-B2 pilot** with PEFT on 3D-agreed pole labels from drive A (a few hundred 512 crops, batch 2). Estimated 3-5 GB [inference]. Validate on the gold boxes and a held-out drive segment.
6. **Read-only prep**: write the `generated` flag spec and the real-view gate metrics (section 7.3), so the GPU rounds drop in. Not a model.

Not on the Mac: TRELLIS.2 (MLX 6.75 GB on a simple object, 21 min on 16 GB, unstable on complex ones), SAM 3D Objects (13.7 GB bundle), Difix-ref (about 14 GB at 1408x896 on the Studio), SeedVR2 (no 16 GB evidence), SF3D/SPAR3D (vendor recommends CPU below 32 GB).

### 7.2 GPU tier (L40S/A100; extends 08 section 6)

| Order | Step | Candidates | Licence class | Notes |
|---|---|---|---|---|
| 1 | Full-res splat fit (native 1448/2896 inputs, masked movers) | gsplat 3DGUT | Apache | Prerequisite; measure held-out real-photo PSNR/LPIPS as baseline for the gate |
| 2 | Scene fixer pass on novel (lane-shift, chase) renders | **Fixer** primary (commercially clean), Difix-ref comparison, Harmonizer for exposure/shadow, FreeFix idea for confidence | NVIDIA Open Model / NVIDIA | 50-90 ms per image: 1800 pseudo-views about 2-3 min |
| 3 | Object completion for instances with < 120 deg azimuth coverage | TRELLIS.2 (MIT) first; SAM 3D for layout and vehicles; **MM-TRELLIS** if its licence resolves | MIT / SAM | Align to measured points, keep measured, flag `predicted` (geometry) and `generated` (texture) |
| 4 | Auto-label for the learn step | SAM 3 text prompts + our 3D agreement; RF-DETR-Seg | SAM License / Apache | Offline, once per drive |
| 5 | Optional fidelity experiments | StreetNVS / Cosmos-Transfer2.5 (genvideo round 2), GSFixer, SeedVR2 for sign plates | mixed | Expensive; only after 2-4 show gains on held-out real views |
| 6 | Depth for geometry loss | DA3-Base/Small (Apache), Depth Pro 2-H+ (research-only), MoGe-3 (MIT, CUDA, no macOS) | mixed | Feed splat training and instance carving |

### 7.3 The loop: reconstruct, generate, re-fit, learn

```
R0  reconstruct   fit splats + instances from real photos only           flags: observed / predicted
R1  assess        coverage and uncertainty per Gaussian / voxel / instance
R2  generate      (a) scene fixer on novel renders  (b) object completion  (c) procedural fill
R3  gate          accept only if consistent with real photos
R4  re-fit        constrained optimisation with down-weighted pseudo-views
R5  learn         3D-agreed labels, LoRA-update the 2D models, re-run perception
R6  stop?         else go to R1 with the better perception
```

**Provenance on every Gaussian / point / mesh part** (extends `instances.bin` flags 1 observed, 2 predicted, `viewer ?pred=1` magenta):
`state` in {observed, predicted, generated}, `round` (0-3), `source` (hull, fixer id, TRELLIS.2, procedural, inpaint), `confidence` 0-1, `support` (n real views seeing it). A generated Gaussian that later gains >= 3 real views of support and agrees with them is promoted to `observed`; one that contradicts them is deleted. Rule: the 3D map never trains on its own generated pixels at full weight.

**R1 assess (cheap, no model)**: per-Gaussian view count and azimuth span (we already compute per-instance `n_views`, `views_by_cam`); per-pixel render confidence (accumulated opacity and view-support), the FreeFix-style map [paper]; per-instance coverage (degrees of azimuth around axis; INSTANCES.md step 7 already knows "never-observed sectors"). Priority list for R2 = low coverage x high visibility in the viewer's chase path.

**R2 generate** (all outputs stored with state=generated):
- (a) Fixer on **novel poses within a bounded gap** from a real photo (genfill finding: invention grows beyond 30 degrees, at 60 degrees "mostly invention"). Reference = nearest real photo. Use the timestep that keeps PSNR within about 0.3 dB (t99-equivalent) in round 1.
- (b) Completion for instances below coverage: generator with best crop + mask; align (Procrustes then ICP) to measured points; keep measured surface cells; the generated remainder `predicted` (geometry) and appearance `generated`.
- (c) Procedural fill (branches, catenary wires, plane continuation of facades): deterministic, flagged `predicted`.

**R3 real-view gate** (any failure rejects that item, not the whole round):
1. *Observed-pixel invariance*: in pixels where a real photo exists for that pose, the fixed image must stay within a tolerance of the real (e.g. LPIPS <= 0.15, PSNR drop <= 0.5 dB; genfill measured -0.5 to -1.5 dB, so start at t99).
2. *Silhouette agreement*: generated or completed object rendered into real views must overlap the real segmentation (IoU >= 0.8 on views that saw it; fixtures give an oracle).
3. *Cross-seed agreement*: two seeds / two references; pixel disagreement above a threshold marks the region low-confidence, `generated` weight 0 there (genfill already records cross-view agreement 96-99 % for t99).
4. *Text/sign check*: OCR of the fused real plate and of any SR plate must match, else keep the fused plate.
5. *Scale/layout check*: generated object's extent within 15 % of the measured 3D box (as the vehicle catalogue pick already does).

**R4 re-fit**: photometric loss with weight 1.0 on real pixels (mover-masked), weight w_g <= 0.3 on generated pseudo-views, further scaled by agreement and by `1 - support`; generated pseudo-views excluded from pose/exposure fitting; opacity cap on Gaussians whose only support is generated; geometry priors (depth, plane, hull) stay. Then re-evaluate on held-out real views.

**R5 learn**: build labels by rendering 3D semantic/instance layers (hull, poles, curb from height field, signs) back into every real frame; mask by view support; train LoRA SegFormer and a depth-edge head per section E2; re-run perception (masks, depth, instances), which changes R0 for the next round. Only the learned model that improves **gold-set** IoU is promoted.

**R6 stopping criteria** (stop at the first that triggers):
- Held-out **real** photo score (PSNR/LPIPS/SSIM on the every-8th held-out views, masked) fails to improve by >= 0.1 dB or 1 % LPIPS in a round, or drops by > 0.3 dB (reject the round, restore previous state).
- Fewer than 2 % of Gaussians changed state or position in the round.
- Gate rejection rate > 40 % (fixer/generator is out of its domain for this drive).
- Gold-set IoU for target classes stalls for two rounds, or any other class loses > 2 IoU points.
- Hard cap 3 rounds and a GPU budget (about USD 2-5 per round on L40S at the cost figures in 08 [inference]).
- Never run more rounds than the "generated share" allows: stop if `generated` > 25 % of visible pixels in the chase path (the scene would be mostly invention).

**Metrics to log per round** (one JSON): held-out real PSNR/LPIPS per lens, share of pixels by state, gate pass rates by gate, gold IoU per class, depth-edge F1 at pole boxes, GPU minutes.

### 7.4 Open questions and gaps

- No measured thin-structure depth comparison exists in the sources; our pole boxes are the test.
- Fixer behaviour on HW4 fisheye-rectified renders is unmeasured; Difix-ref data (genfill) is the only local evidence. NVIDIA's own Fixer numbers are tiny (16.58 to 16.61 dB).
- Depth Pro 2 page I read gives no latency, no boundary numbers, no per-size quality; run before trusting.
- MM-TRELLIS licence unresolved; FreeFix code not found; Tree-D Fusion code location unconfirmed.
- Wires and curbs have no off-the-shelf solution; both are planned custom work.
- SAM 3 Mac status conflicts across sources (MLX/CoreML ports vs a failing MPS path).
- Facade completion has no generative model found; planar priors from city models only.
- Items I did not research: STAR/FlashVSR video SR, Paint3D licence, GaussianObject specifics, Noisy Student paper (cited by name only), Cosmos 3 licence.

---

## Sources (all accessed 2026-11-25)

Fixers and loops: https://github.com/nv-tlabs/Difix3D , https://huggingface.co/nvidia/difix , https://arxiv.org/html/2503.01774v1 , https://github.com/nv-tlabs/Fixer , https://huggingface.co/nvidia/Fixer , https://huggingface.co/NVIDIA/Harmonizer , https://developer.nvidia.com/blog/how-to-enhance-3d-gaussian-reconstruction-quality-for-simulation/ , https://arxiv.org/abs/2601.20857 , https://github.com/gvclab/GSFixer , https://github.com/zju3dv/street_crafter , https://github.com/GigaAI-research/ReconDreamer , https://arxiv.org/html/2411.19548v1 , https://arxiv.org/pdf/2512.23983v1 , https://github.com/GigaAI-research/DriveDreamer4D , https://github.com/nv-tlabs/GEN3C , https://github.com/Drexubery/ViewCrafter , https://huggingface.co/nvidia/Cosmos-Predict2.5-2B , https://github.com/nvidia-cosmos/cosmos-transfer2.5 , https://arxiv.org/html/2510.12308 , https://www.arxiv.org/pdf/2405.18416 , https://arxiv.org/html/2412.00155v2 , https://arxiv.org/pdf/2506.02751 .

Objects: https://huggingface.co/microsoft/TRELLIS.2-4B , https://github.com/microsoft/TRELLIS , https://github.com/facebookresearch/sam-3d-objects , https://raw.githubusercontent.com/facebookresearch/sam-3d-objects/main/LICENSE , https://huggingface.co/appautomaton/sam-3d-objects-mlx , https://github.com/lyonsno/trellis2mlx , https://github.com/Stability-AI/stable-fast-3d , https://github.com/Stability-AI/stable-point-aware-3d , https://www.huggingface.co/tencent/Hunyuan3D-2.1/blob/main/README.md , https://arxiv.org/abs/2606.24301 , https://github.com/HongliXiao/MM-TRELLIS , https://arxiv.org/abs/2510.23306 , https://arxiv.org/abs/2607.20660 , https://arxiv.org/abs/2605.21472 , https://arxiv.org/abs/2610.18846 , https://arxiv.org/pdf/2407.10330 , https://arxiv.org/abs/2512.14087 , https://arxiv.org/html/2602.11577 , https://ojs.aaai.org/index.php/AAAI/article/view/37979 , https://arxiv.org/html/2506.21401v3 , https://arxiv.org/abs/2508.07355 , https://arxiv.org/html/2604.11401v1 .

Texture, inpainting, SR: https://github.com/sczhou/ProPainter , https://github.com/lixiaowen-xw/DiffuEraser , https://github.com/zibojia/MiniMax-Remover , https://huggingface.co/ByteDance-Seed/SeedVR2-3B , https://github.com/xinntao/Real-ESRGAN , https://arxiv.org/abs/2512.02172 , https://arxiv.org/html/2508.04090v1 , https://arxiv.org/html/2411.14740 , https://people.csail.mit.edu/teller/pubs/WangEtAl_CBDAR_2013.pdf , https://arxiv.org/pdf/2106.15368 .

Depth: https://arxiv.org/abs/2611.26603 , https://huggingface.co/apple/DepthPro2 , https://huggingface.co/apple/DepthPro2-coreml , https://github.com/apple-aiml-research/ml-depth-pro-2 , https://github.com/apple/ml-depth-pro , https://huggingface.co/ntoan199/DepthPro-mlx , https://github.com/microsoft/MoGe , https://arxiv.org/abs/2607.17967 , https://arxiv.org/abs/2607.02515 , https://github.com/ByteDance-Seed/Depth-Anything-3 , https://github.com/DepthAnything/Video-Depth-Anything , https://github.com/lpiccinelli-eth/UniDepth , https://github.com/YvanYin/Metric3D , https://github.com/prs-eth/Marigold , https://github.com/Stable-X/StableNormal , https://github.com/EnVision-Research/Lotus , https://obss.github.io/sahi/guides/sliced-inference/ , https://arxiv.org/pdf/2606.15937 .

Self-training: https://huggingface.co/facebook/sam3 , https://huggingface.co/mlx-community/sam3-image , https://arxiv.org/pdf/2203.15224 , https://arxiv.org/pdf/2309.10815 , https://arxiv.org/pdf/2212.09802 , https://arxiv.org/abs/2212.01322 , https://arxiv.org/pdf/2510.17875 , https://arxiv.org/pdf/2604.19379 , https://arxiv.org/pdf/2305.17972 , https://huggingface.co/docs/peft/main/en/task_guides/semantic_segmentation_lora , https://arxiv.org/html/2606.01947 , https://patents.justia.com/patent/20220335258 .
