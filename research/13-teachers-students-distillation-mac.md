# 13 · Big teachers, small students, and our own trained models on one M5 MacBook Air (2026-11-25)

Extends 02, 07, 08, 10, 11, 12 (not repeated: DA3/VGGT/MapAnything/Pi3X geometry in 02; segmentation and tracking bake-off in 10; fixers and loop design in 11 and LOOP.md; feed-forward driving models and Instant NuRec in 12). Web reading only: nothing downloaded or run. Page text came through a summarising fetcher; "not stated" means the page did not say it.

Labels: [official] vendor repo, model card or HF metadata I fetched; [paper] arXiv page or HTML; [community] third-party port, blog or search summary; [inference] my reasoning or arithmetic, a hypothesis not a measurement; [local] measured in this repo (research/10, LOOP.md).

New owner constraint applied throughout: everything must run on a 16 GB fanless M5 Air; about 1 hour per clip-minute is acceptable; non-commercial weights are fine if labelled; avoid AGPL/GPL.

---

## 0. Headline

1. **Yes, distil. But the right framing is "label once with big models, train small ones on our rig", not "shrink the big model".** Depth Anything V2's own recipe is exactly this: a 1.3 B DINOv2-G teacher trained on 595 K synthetic images labels about 62 M real images, and small students (down to 25 M parameters) train only on those pseudo-labels [paper] https://arxiv.org/html/2406.09414 . On the paper's DA-2K test the ViT-S student trained on pseudo-labels alone scored 95.3 % against 89.8 % for synthetic-only [paper] (same URL). So a pseudo-label student can beat its own training data's origin.
2. **The 1 h per clip-minute budget decides what needs a student.** One clip-minute is 6 cams x 36 fps x 60 s = 12 960 frames. At 2 fps keyframes it is 720 frames, so about 5 s per frame fits in the hour [inference]. A measured data point: Mask2Former Swin-L Vistas runs at 0.28 s per frame on this Mac (research/10) [local], so 720 frames cost about 3.4 min: segmentation teachers are cheap enough to run on everything. Big depth teachers (1 B+ parameters) are not: at an assumed 3-10 s per frame on MPS [inference, unmeasured] they take 0.6-2 h per clip-minute. That is fine for a curated 30-60 min of footage overnight, but not for the whole larger HW4 dataset; there the student (or one rented GPU day) is the answer.
3. **Training on the Mac is feasible for small students, marginal for diffusion LoRA, and not for feed-forward splat models.** Transformers' own docs list MPS training with bf16/fp16 as supported [official] https://huggingface.co/docs/transformers/main/perf_train_special ; the gaps are speed numbers (no published SegFormer/DINOv2/SD-Turbo fine-tune timings on M-series were found) and one real memory trap (MPS graph cache never evicts per-shape kernels, so use fixed shapes) [official] same URL.
4. **Biggest visible gain per Mac-hour (ranked, section D):** (1) a rig-specific segmentation student distilled from a Mask2Former/OneFormer/EoMT ensemble with 3D-fusion cleaning; (2) a rig-specific depth student (DA-V2-Small or DA3-Small class) from DA3-Giant/Depth Pro 2 H+/MoGe-2 labels with multi-view agreement filtering; (3) a one-step fixer adapted to our renders, trained directly on real photos (no big teacher needed); (4) a feed-forward splat init, deferred to a one-off GPU run.
5. **Licence relief from the new rule.** Research/10 held Mask2Former-Vistas to "eval only" because its data terms were unreadable. If non-commercial labelled weights are now acceptable, it becomes a legitimate *teacher* (Vistas classes: curb, lane marking, poles, hydrants) whose output trains our own student; label the student "derived from non-commercial teacher; terms of Vistas unverified". Same for DA3-Giant (CC BY-NC), VGGT-1B (CC BY-NC), Depth Pro 2 (research only).

---

## A. Teacher candidates

Weight memory = parameters x 2 bytes in fp16 [inference arithmetic]; activations at our resolutions are extra and unmeasured. "MPS?" is what the sources say; "unverified" means I found no report either way.

### A.1 Depth and geometry teachers

| Model (HF) | Params | fp16 weights | MPS / MLX / Core ML | Licence | Notes for us |
|---|---|---|---|---|---|
| **DA3NESTED-GIANT-LARGE-1.1** https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE ; **DA3-GIANT-1.1** https://huggingface.co/depth-anything/DA3-GIANT | 1.40 B nested / 1.15 B giant (README table) [official] https://raw.githubusercontent.com/ByteDance-Seed/Depth-Anything-3/main/README.md . The paper's own table says Giant 1.10 B, Large 0.36 B [paper] https://arxiv.org/html/2511.10647 (small mismatch with README, ignore) | 2.3-2.8 GB | README has no MPS note [official]. Community Core ML of DA3-GIANT https://huggingface.co/sdkv2/DA3-GIANT-CoreML ; ONNX https://huggingface.co/SpatialHub/depth-anything-3-onnx ; MLX only for the mono Large https://huggingface.co/Jup33QE/DA3Mono-LARGE-MLX [community] | CC BY-NC 4.0 [official]; the `-1.1` retrain is recommended over originals [official] | Best general depth+pose+sky teacher. Nested variant adds metric depth and sky segmentation. Pose-conditioned mode can use our rig extrinsics [inference]. |
| **DA3-LARGE-1.1** https://huggingface.co/depth-anything/DA3-LARGE-1.1 | 0.35 B | 0.7 GB | as above | README table CC BY-NC 4.0, one HF page showed Apache-2.0 for the -1.1 card (conflict, check the card before relying) [official/community] | Mid teacher that fits the Mac comfortably. |
| **DA3METRIC-LARGE / DA3MONO-LARGE** https://huggingface.co/APaul1/DA3METRIC-LARGE (mirror) | 0.35 B | 0.7 GB | MLX port of MONO-LARGE (Pearson r about 0.9999998 vs torch) [community] | Apache-2.0 [official] | Licence-clean teacher for metric/relative mono depth and sky mask. |
| **VGGT-1B** https://huggingface.co/facebook/VGGT-1B | 1.257 B | 2.5 GB | No MLX port found [community search]; MPS demo https://github.com/jmanhype/vggt-mps (from 12) | CC BY-NC 4.0 [official HF metadata] | Multi-view pose+depth+tracks; needs several frames at once, so memory is activation-bound. |
| **MapAnything** https://huggingface.co/facebook/map-anything | 1.228 B | 2.5 GB | `mlx-spatial` package lists MapAnything as an MLX port https://pypi.org/project/mlx-spatial/ [community, project state unclear] | facebook/map-anything is CC BY-NC 4.0 [official]; an Apache variant exists (02) | Takes calibration/poses as input, which suits a known rig. |
| **Pi3** https://huggingface.co/yyfz233/Pi3 | 0.959 B | 1.9 GB | unverified | BSD-2-Clause tag [official] | Permutation-equivariant, no reference frame; 02 covers Pi3X. |
| **MoGe-2** ViT-L/B/S https://github.com/microsoft/MoGe ; https://huggingface.co/Ruicheng/moge-2-vitl-normal | 331 M / 104 M / 35 M | 0.66 GB (L) | CLI accepts `cpu`; MPS not stated; macOS explicitly unsupported for MoGe-3, not stated for MoGe-2 [official]. Training docs in repo (`docs/train.md`) [official] | Code MIT (DINOv2 module Apache); weights licence not stated on the README, HF tag MIT on the normal-L card [official] | Metric point maps with sharp edges; good ground-plane teacher. 60 ms on A100/3090 fp16 ViT-L [official]. |
| **UniDepth V2** https://github.com/lpiccinelli-eth/UniDepth ; https://huggingface.co/lpiccinelli/unidepth-v2-vitl14 | ViT-L 354 M | 0.7 GB | Linux/CUDA documented; example falls back to CPU; MPS not stated [official] | CC BY-NC 4.0 [official] | **Has a `Fisheye624` camera class**, so it can take our fisheye model directly instead of virtual pinholes [official] https://github.com/lpiccinelli-eth/UniDepth . Worth one test on side/rear cams. |
| **Depth Pro 2** H+ https://huggingface.co/apple/DepthPro2 ; Core ML https://huggingface.co/apple/DepthPro2-coreml | S 24 M, B 97 M, L 334 M, H+ 872 M (download 97 MB-3.5 GB) [official] https://github.com/apple-aiml-research/ml-depth-pro-2 | H+ about 1.7 GB | **Yes**: MPS runs from the CLI, Core ML builds need macOS 15+. Core ML memory: S 1.5 GB at 854x480 and 5 GB at 1280x720; L 4 GB and 18 GB; page recommends S or B on a 16 GB Mac [official] https://huggingface.co/apple/DepthPro2-coreml | Research-use-only weights (non-commercial scientific research) [official] | Metric, sharp, temporally consistent; video model with a 4-frame window (`w4`). Training code **not** released [official]. Paper https://arxiv.org/abs/2611.26603 does not state whether S/B/L are distilled. Likely the best single Mac-native teacher for video depth. |

### A.2 Segmentation, detection, segment-anything teachers

| Model | Params | MPS / MLX / Core ML | Licence | Notes |
|---|---|---|---|---|
| **Mask2Former Swin-L Mapillary Vistas** `facebook/mask2former-swin-large-mapillary-vistas-semantic` | about 216 M [inference, from memory] | MPS works: 0.28 s per frame, 2.8 GB [local, research/10] | card "other"; Vistas terms unread (10) | Teacher #1 for poles/curbs/paint/hydrants (hit 0.91 on poles vs 0.74 for SegFormer-B2) [local]. |
| **OneFormer Swin-L / DiNAT-L Cityscapes** https://huggingface.co/shi-labs/oneformer_cityscapes_swin_large | not stated | not tested here; DiNAT needs natten (CUDA-only in my experience) [inference, unverified] | MIT tag [official HF API]; Cityscapes data is non-commercial | Task-conditioned (semantic/instance/panoptic in one net). Use Swin variant on Mac. |
| **EoMT (DINOv2/DINOv3 ViT-S/B/L/G)** https://huggingface.co/tue-mps ; Cityscapes-L 1024 `tue-mps/cityscapes_semantic_eomt_large_1024` | L about 300 M | runs on MPS but slow: 8.6 s per frame, 6.6 GB [local, 10] | MIT [official HF API]; DINOv3 backbones follow the DINOv3 licence | Only the Cityscapes-L checkpoint exists for Cityscapes; COCO panoptic and instance come in S/B/L/G at 640 and 1280, plus DINOv3 variants [official]. Use only as a second-opinion teacher on keyframes. |
| **SAM 3** https://huggingface.co/facebook/sam3 | 860 M (F32) | gated, `license: other` (SAM License) [official]. MLX ports: https://huggingface.co/mlx-community/sam3-image (3.5 GB), https://huggingface.co/mlx-community/sam3-8bit (1.04 GB, 8-bit) [community]; Core ML https://huggingface.co/sdkv2/sam3.1-coreml [community]; a Hugging Face discussion reports MPS needed transformers from GitHub because of a Triton dependency [community] | SAM License | Text-prompted instance masks ("pole", "traffic cone"); use as an instance/boundary refiner for the semantic teacher, not as the semantic teacher. |
| **DINOv3** https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m (S/B/L/H+/7B, ConvNeXt T-L) | 7B is about 14 GB in bf16 [inference] | no MPS statement; only S/B/L/H+ fit | DINOv3 License ("other"): grants use/modify/distribute, does not forbid commercial use, bans military uses, derivatives must carry the licence, silent on distillation [official, summarised from https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md ; not legal advice] | Use as a frozen feature backbone for a student head (see C.2), not as a labeller by itself. Meta already ships distilled S/B/L/ConvNeXt students from the 7B, so we need not distil DINOv3 ourselves [official]. |
| **RF-DETR Large / Seg-L** https://github.com/roboflow/rf-detr | Det-L 33.9 M (AP 56.5); Seg-L 36.2 M (AP 47.1); XL/2XL are PML-licensed | MPS not mentioned in README [official]; Seg-Small ran on MPS at 0.09-0.26 s [local, 10] | Apache-2.0 for N-L det and all Seg sizes [official] | Already smaller than a "teacher". Use Seg-L/XL as the vehicle-instance teacher; fine-tuning docs exist (rfdetr.roboflow.com). |
| **Grounding DINO** `IDEA-Research/grounding-dino-base` | not re-checked this session | not checked | not re-checked | Open-vocabulary boxes for rare classes (cones, hydrants). Licence and MPS were not verified here; treat as unknown. |

### A.3 Generative teachers and feed-forward splats

| Model | Params | Mac? | Licence | Notes |
|---|---|---|---|---|
| **NVIDIA Fixer** https://huggingface.co/nvidia/Fixer | 0.6 B linear-attention DiT with DC-AE (Cosmos-Predict-0.6B base) | **No**: model card lists NVIDIA Ampere+, Linux, tested on H100/A100/H20/L40; 26.5 ms (H100) to 87.8 ms (L40) per 576x1024; no training code stated [official] | NVIDIA Open Model License, commercial and non-commercial [official] | GPU-tier teacher/fixer only. Its output on our renders can serve as pseudo-targets for a small student (C.3). |
| **Difix / Difix3D+** https://huggingface.co/nvidia/difix ; https://github.com/nv-tlabs/Difix3D | SD-Turbo based (README links the sd-turbo licence) [official] | Already runs on this Mac (Difix-ref, 1.4-2.4 s at 1408x896, about 14 GB peak) [local, 11] | NVIDIA licence plus SD-Turbo licence, non-commercial | **Training recipe is public**: JSON of (image, target_image, ref_image, prompt), resolution 512, batch 1, lr 2e-5, 10 000 steps, bf16, timestep 199, LPIPS+L2+gram loss [official] https://github.com/nv-tlabs/Difix3D . Memory not stated. |
| **Cosmos-Predict2.5 / Transfer2.5** https://huggingface.co/nvidia/Cosmos-Predict2.5-2B | 2B/14B | not on 16 GB (11) | NVIDIA Open Model | Skip for Mac. |
| **Instant NuRec** https://huggingface.co/nvidia/instant-nurec | 202 M | needs CUDA, 30 GB+ (12) | NVIDIA Open Model; code Apache-2.0 | One-off GPU only; the natural base for a rig-specific feed-forward fine-tune (12 section C). |
| **AnySplat** https://huggingface.co/lhjiang/anysplat | 1.19 B (F32 0.28 B + BF16 0.91 B) | CUDA rasteriser; MPS unverified (12) | **MIT tag** on the HF repo [official HF API] (12 said "not stated"; now confirmed) | Geometry-prior test only. |
| **DrivingForward** https://github.com/fangzhou2000/DrivingForward | small | possible, unverified (12) | MIT code | nuScenes-trained; see 12 D.1 item 2. |

### A.4 Core ML / MLX / apple-org inventory on HF (what exists to run fast)

- **apple/** Core ML repos (creation dates from the HF listing) [official] https://huggingface.co/api/models?author=apple&search=coreml : `DepthPro2-coreml` (Nov 2026), `coreml-depth-anything-v2-small`, `coreml-depth-anything-small`, `coreml-detr-semantic-segmentation`, `coreml-FastViT-MA36`/`T8`, `coreml-YOLOv3`, `coreml-resnet-50`, `coreml-sam2` / `sam2.1` tiny-small-baseplus-large, `coreml-mobileclip`, and a set of `coreml-stable-diffusion-*` (SD 1.4/1.5/2-base/2.1-base/XL base, some palettized). No Turbo/one-step SD in that list.
- **mlx-community/** depth: only Video-Depth-Anything (and Metric) Small/Base/Large MLX, all CC BY-NC 4.0 [official HF API] https://huggingface.co/api/models?search=depth-anything&author=mlx-community . SAM 3 MLX ports as above. Depth Pro (v1) MLX https://huggingface.co/ntoan199/DepthPro-mlx [community].
- Third-party Core ML: Depth Pro v1 6-bit https://huggingface.co/mickeyvanolst/depthpro-coreml , DA3-GIANT https://huggingface.co/sdkv2/DA3-GIANT-CoreML [community].

---

## B. Student candidates (fast on Apple Silicon)

| Student | Params | Published Apple speed | Licence | Fit |
|---|---|---|---|---|
| **Depth Anything V2 Small** https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf | about 25 M (paper: student range 25 M-1.3 B) [paper] | Core ML F16, Neural Engine: 24.58 ms M3 Max, 32.8 ms M1 Max, 33.9 ms iPhone 15 Pro Max [official model card via search summary] https://huggingface.co/apple/coreml-depth-anything-v2-small | **Apache-2.0** (Base/Large are CC BY-NC) [official HF API] | Primary depth student. Fine-tune on our labels. 1.2 M monthly downloads, trivial to load in `transformers`. |
| **DA3-Small / Base** (HF `depth-anything/DA3-SMALL`, `DA3-BASE`) | 0.08 B / 0.12 B README; paper says 0.03 B / 0.11 B | 160.5 / 126.5 FPS at 504x336 on an A100 [paper] https://arxiv.org/html/2511.10647 ; Mac numbers not published | Apache-2.0 [official] | Student that also gives pose-conditioned depth and feeds the splat init (02, 12). Mixed readme/paper parameter counts: unresolved. |
| **Depth Pro 2 S / B** | 24 M / 97 M | Core ML 1.5 GB at 854x480 for S; no latency published [official] | research-only | Metric, video-consistent student for free, but no training code, so we can *use* it, not fine-tune it. |
| **MoGe-2 ViT-S / B** | 35 M / 104 M | not published for Apple | code MIT, weights unstated | Training docs in repo, so it can be fine-tuned [official] if MPS works (unverified). |
| **SegFormer-B0 / B2** `nvidia/segformer-b0-finetuned-cityscapes-1024-1024` | B0 about 3.7 M and B2 about 27 M [inference, from memory] | B2 0.32 s per 1024x664 frame on MPS, 2.5 GB under load [local, 10] | NVIDIA SegFormer licence ("other") [official HF API] | Default today; distillation target #1. Native `transformers` `Trainer` support. |
| **DETR ResNet-50 semantic (Core ML)** https://huggingface.co/apple/coreml-detr-semantic-segmentation | 43 M | Float16, CPU+ANE: 29 ms M3 Max, 43 ms M1 Max [official] | Apache-2.0 | COCO classes only; shows what Core ML can do, not a street model. |
| **EfficientViT-SAM / MobileSAM** | n/s | EfficientViT-SAM MLX port about 55 ms per image on an M5 [community] https://huggingface.co/moonbox-dev/efficientvit-MLX ; MobileSAM encoder 482 ms on a MacBook via Core ML [paper] https://arxiv.org/pdf/2312.05760 | not verified | Only for instance-mask refinement; low priority. |
| **RF-DETR Seg Nano / Small** | 33.6 M / 33.7 M | 0.09-0.26 s on MPS (Small) [local] | Apache-2.0 | Vehicle instances; already integrated. |
| **One-step diffusion fixer (SD-Turbo-class)** | SD-Turbo base (UNet size not verified) | pix2pix-turbo: 0.29 s on A6000, 0.11 s on A100 at 512x512 [official] https://github.com/GaParmar/img2img-turbo ; ours 1.4-2.4 s at 1408x896 on a Studio [local, 11] | repo MIT; SD-Turbo weights licence file present, text not read (11 records non-commercial) | Student is the model we already have; the job is adaptation, not shrinking. |
| **Tiny feed-forward GS head** | to be designed | none published | n/a | See C.4. |

Core ML / Neural Engine caution: Apple's published numbers are for small, fixed-size models at 518 px; our native 2896x1876 front frames need tiling or a fixed-shape export [inference].

M5 hardware context: MLX uses the GPU Neural Accelerators on M5 (macOS 26.2+), 3.3-4.1x faster time-to-first-token (compute-bound) but only 1.19-1.27x on memory-bound generation; bandwidth 153 GB/s on the M5 vs 120 GB/s on the M4; FLUX-dev-4bit 1024x1024 image generation is more than 3.8x faster on M5 [official, tested on a 24 GB MacBook Pro] https://machinelearning.apple.com/research/exploring-llms-mlx-m5 . Implication [inference]: matmul-heavy transformer work (ViT teachers, diffusion DiT/UNet) gains most from MLX on M5; convolutional/memory-bound steps gain little. A fanless Air has only secondary-source throttling data (about 6 % drop first-to-last iteration under sustained all-core load, from an AI-written blog) [community, weak] https://www.mindstudio.ai/blog/m5-macbook-air-local-ai-performance ; plan long jobs as checkpointed chunks, not as one continuous run.

---

## C. Distillation recipes that fit

### C.1 Depth (first priority)

- **Recipe (paper):** Depth Anything V2: big teacher on synthetic data labels real images; students train only on pseudo-labels at 518 px, batch 192, 480 K iterations, Adam lr 5e-6 (encoder) / 5e-5 (decoder); the top 10 % highest-loss pixels of each pseudo-labelled sample are ignored [paper] https://arxiv.org/html/2406.09414 . Real-image *manual* labels were worse than pseudo-labels (DA-2K 80.2 % vs 89.7 %) [paper] (same URL).
- **DA3 variant:** a teacher trained only on synthetic data labels real datasets; labels are aligned to sparse/noisy ground truth with a RANSAC scale-shift fit; supervision switches from ground truth to teacher labels at 120 K steps [paper] https://arxiv.org/html/2511.10647 . For us the "sparse ground truth" is the per-drive splat/triangulated depth.
- **Our adaptation [inference]:** we are *adapting* an already-trained student (DA-V2-Small, 25 M) to one rig, not training from scratch, so volume needed is far smaller than 62 M images. Start with 20-40 K frames (6 cams x 2 fps x 30 min = 21 600 frames per 30 min of driving), fine-tune with low lr (about 1e-5), loss = scale-shift-invariant on teacher depth + a gradient/edge term, and ignore pixels where (a) teacher ensemble disagrees (DA3-Giant vs Depth Pro 2 H+ vs MoGe-2) or (b) multi-view reprojection fails. Use the splat fit's depth where it exists as an anchor for scale.
- **Mac feasibility [inference, unmeasured]:** a 25 M ViT-S at 518 px with batch 4-8 in bf16 should sit well inside 16 GB (few GB). No M-series fine-tune benchmark for DA-V2/SegFormer was found, so time per step is unknown. Gate: run 100 steps first, then extrapolate; expect hours, not days, for 5-10 K steps.
- **Fisheye:** options in cost order: (1) keep virtual pinhole crops (current); (2) UniDepth V2 `Fisheye624` as teacher on raw fisheye (CC BY-NC) [official]; (3) Fisheye3R-style calibration tokens: 344 K trainable params added to VGGT/Pi3/MapAnything, about 20 h on 4x A6000, repo code "coming soon", fisheye synthesised from pinhole via Kannala-Brandt [paper] https://arxiv.org/html/2603.28896 (from 12). For a *student*, synthesising fisheye training views from pinhole teacher output with the Kannala-Brandt model is the cheap trick to copy [inference].

### C.2 Segmentation

- **Recipe:** pseudo-label with an ensemble (Mask2Former-Vistas + OneFormer Cityscapes + EoMT on keyframes), keep only pixels where models agree or where 3D fusion over neighbouring frames agrees (project labels through our depth/poses and vote), train SegFormer-B2 with plain cross-entropy on the cleaned hard labels, optionally add soft-label KL on the teachers' probabilities. Research/11 section 0 item 7 already recommends "3D fusion as the teacher, not model confidence"; this operationalises it [inference].
- **Why it should help:** the measured gap is thin objects (pole hit 0.91 vs 0.74) and classes Cityscapes lacks [local, 10]; a student trained on Vistas-teacher labels inherits those classes at SegFormer speed (0.3 s vs 8.6 s for EoMT) [local].
- **Frozen-DINOv3 route [inference]:** a lightweight head (linear/DPT) on frozen DINOv3 ViT-B/L features is the cheapest "train" (only the head trains, features can be cached); EoMT shows that plain ViT plus a few query blocks reaches encoder-decoder quality (EoMT-L Cityscapes exists in our bake-off but was 27x slower than SegFormer) [local, 10]. Not recommended before SegFormer-B2 has been adapted.
- **Mac feasibility:** SegFormer is a standard `transformers` `Trainer` model; MPS training is documented as supported [official]. Use fixed crop sizes (e.g. 1024x512) to avoid the MPS graph-cache growth [official]. Memory and speed unmeasured.
- **Volume [inference]:** 5-10 K cleaned frames across varied lighting/weather is enough to see mIoU movement on thin classes; more varied scenes beat more frames of the same drive.

### C.3 One-step fixer (diffusion distillation / adaptation)

- **What published recipes say:** ADD (SDXL-Turbo, SD-Turbo) = student with adversarial loss (frozen DINOv2 ViT-L discriminator) plus score distillation from a large teacher; compute and data not found in my searches [paper] https://arxiv.org/pdf/2311.17042 . Difix trains in 10 000 steps at batch 1, 512 px [official, above]. pix2pix-turbo is the same family: SD-Turbo base, paired data, MIT repo [official] https://github.com/GaParmar/img2img-turbo (training details not stated on the main README; separate `docs/training_pix2pix_turbo.md`).
- **Key observation [inference]:** we do **not** need a bigger teacher for the fixer. The supervision is free: render a *held-out* camera from a per-drive fit (degraded) and pair it with the real photo (target), plus the nearest real frame as `ref_image`. That is Difix's exact data format. A large generative teacher (Fixer) would only add paired examples for views with no photo, which is exactly where research/11 says generated content must be flagged `generated`.
- **What an actual distillation could add:** run NVIDIA Fixer on a GPU over a few thousand of our renders, then use its outputs as extra pseudo-targets for the small student for *novel poses* (no real photo exists). Cost estimate from research/11: about 50-90 ms per image, so 5 000 images take minutes on an L40S [inference from official latency]. Do this only if the real-photo-trained student fails on lane-shift views.
- **Mac feasibility [inference, high uncertainty]:** a community note says SD pipelines should train in float32 on MPS (fp16 NaNs) and that MPS roughly doubles memory versus CUDA fp16 [community, search summary] https://clawhub.ai/nissan/lora-finetune and https://svah-x.github.io/mac-playbooks/playbooks/pytorch-mps (two weak sources). Difix-ref inference already peaked at about 14 GB at 1408x896 [local]; training at 512 crops with LoRA (not full fine-tune), 8-bit/frozen VAE and gradient checkpointing might fit in 16 GB but I found no report. Treat as "try it for one hour, give up for GPU if OOM". A single A6000/L40S fine-tune of 10 K steps is likely a few GPU-hours (about $2-6) [inference].
- **MLX:** mflux does FLUX LoRA training natively on Metal but needs about 32 GB for FLUX.1 dev [community, search summary] https://github.com/filipstrand/mflux : not for us. No MLX SD-Turbo LoRA trainer was found.

### C.4 Feed-forward splat init

- **No published recipe distils per-scene optimised splats into a feed-forward model.** A search for that exact setup found only reverse or neighbouring work (Distilled-3DGS compresses per-scene teachers into per-scene students, https://arxiv.org/html/2508.14037v1 ; Splat and Distill distils 2D foundation models, https://arxiv.org/html/2602.06032) [paper]. So our "per-drive fit as teacher" idea (12 section C) is **unpublished** [inference]; the published route is photometric supervision from held-out real frames plus pseudo geometry (AnySplat: VGGT pseudo-geometry, 16 A800 about 2 days [paper] https://arxiv.org/html/2505.23716v2 ; FreeForward4D: 100 K iterations at batch 64 [paper], both from 12).
- **Data/compute from 12:** 100-300 clips of 10-20 s, 20-60 A100/H100-hours for an Instant NuRec fine-tune (about $30-90). Not feasible on the Mac; schedule as one rented run after the depth and segmentation students exist.
- **A Mac-sized alternative [inference]:** do not train a full splat generator; train only a *depth + colour per-pixel head* on top of the DA-V2/DA3-Small student so that each frame lifts to a point cloud with scale, then let the per-drive optimiser densify. That is the "better init" of 12 D.1 without a feed-forward rasteriser.

### C.5 Fine-tuning feasibility summary

| Task | Student | Trainable on Mac? | Evidence | Fallback |
|---|---|---|---|---|
| Depth | DA-V2-Small 25 M | Likely yes (bf16, batch 4-8, fixed shape) | Trainer supports MPS [official]; no depth fine-tune timings published | rent 1 GPU-day only if >12 h/epoch |
| Segmentation | SegFormer-B2 27 M | Likely yes | same; measured inference 0.32 s, 2.5 GB [local] | same |
| Fixer | SD-Turbo LoRA at 512 | Marginal (memory) | inference peak 14 GB at 1408x896 [local]; fp32 advice [community] | L40S/A6000, few hours |
| Feed-forward splat | Instant NuRec or DA3-B + head | No | 30-80 GB class [official, 12] | rented A100, 20-60 h |

Unified-memory tips from the Transformers MPS page: bf16/fp16 both supported (bf16 needs macOS 14), `PYTORCH_ENABLE_MPS_FALLBACK=1` for missing ops (silent CPU fallback can crush speed), do not use metal-flash-sdpa for training (no q/k/v-projection gradients), 4-bit bitsandbytes + PEFT LoRA for models that do not fit [official] https://huggingface.co/docs/transformers/main/perf_train_special .

---

## D. Concrete plan: our own models, in order of gain per Mac-hour

### D.0 Shared infrastructure (do first, about 1-2 days)

1. **Frame store**: per clip, keyframes at 2 fps for all 6 cams at native resolution (front 2896x1876, fisheyes 1448x938), with per-frame pose/intrinsics from the existing rig.
2. **Gold set**: 100-150 hand-labelled frames drawn from drives that are never used for training (extend the 20-frame box labels of bake-off, research/10, with pole/sign/light/vehicle boxes and per-pixel masks for paint/curb on a subset); 200 depth-order pairs in the DA-2K style (point pairs with "which is closer") on mixed cameras [paper style: https://arxiv.org/html/2406.09414].
3. **Split by drive**, not by frame: train drives, validation drive(s), test drives; hold out at least one night/rain/fisheye-heavy drive and the whole `rear` camera for a "unseen camera" test.
4. **Provenance**: every pseudo-label carries `teacher`, `teacher_licence`, and an agreement score; student cards state "trained on labels from non-commercial teachers (names)".
5. **Resource discipline** (CLAUDE.md): `nice -n 10`, one heavy job, watchdog check, checkpoint every chunk so a thermal stop costs minutes.

### D.1 Step 1: rig-specific segmentation student (biggest visible gain, cheapest)

- Teachers: Mask2Former Vistas (already measured at 0.28 s/frame [local]) + OneFormer Cityscapes Swin-L + RF-DETR-Seg-L for vehicle instances; 3D-fusion vote across 5-10 neighbouring frames to clean thin classes.
- Label cost: 720 frames/clip-minute x about 0.3-1 s = 4-12 min per clip-minute [inference from local timing]; 60 clip-minutes labelled in 4-12 Mac-hours.
- Student: SegFormer-B2 (or B0 for speed), 1024x512 crops, 65-class Vistas-style head mapped to our existing Cityscapes ids so downstream is unchanged (as `segmodels.py` does).
- Expected: poles/signs/curb/paint approaching the teacher at 1/10th of the cost [inference]; target "student within 3 mIoU of the Vistas teacher on the gold set, at <= 0.4 s per frame".
- Time: day 1-2 labels, day 3-5 training, day 6 eval. Roughly 20-40 Mac-hours total including training [inference, wide range].

### D.2 Step 2: rig-specific depth student

- Teachers: DA3NESTED-GIANT-LARGE-1.1 (relative+sky+pose) cross-checked with Depth Pro 2 H+ (metric, Mac-native) and MoGe-2-L; keep pixels with agreement, anchor scale with the per-drive splat/triangulated depth where available. For fisheyes, test UniDepth V2 `Fisheye624` once.
- Label cost: **unmeasured**; budget 720 frames x 3-10 s = 0.6-2 h per clip-minute [inference], so label 30-60 min of footage overnight (the bake-off for time per frame is the first deliverable).
- Student: DA-V2-Small (Apache) first; DA3-Small second since it also gives pose-conditioned depth and Gaussian-head compatibility [official]. Metric: DA-2K-style order accuracy on the gold pairs, abs-rel against splat-fit depth on held-out drives, and **end-to-end**: splat held-out PSNR at equal optimiser steps when the student's depth initialises the fit (the real test, per 12 section A.3).
- Time: 1 week including labelling; 10-30 Mac-hours of training [inference].

### D.3 Step 3: one-step redraw fixer adapted to our renders

- Data: pairs from our own fits: (held-out-camera render, real photo, nearest real reference). Hundreds to a few thousand pairs from 20-50 fits; Difix recipe (10 K steps, batch 1, 512 px, lr 2e-5) [official].
- Mac attempt first (LoRA, fp32, 512 crops); if OOM or more than 24 h per run, one rented L40S/A6000 for a few hours [inference].
- Gate: the LOOP.md real-view gate (LOOP.md found even a no-op re-fit trades per-lens PSNR by up to 0.27 dB and softens probes by 4 %, so the gate must use `--gate-ref control`) [local]. Success = fixed-render LPIPS better than Difix-ref baseline *without* losing more than 0.3 dB PSNR (the threshold research/11 uses).
- Time: 2-3 weeks (data build is the long part).

### D.4 Step 4 (later): feed-forward splat init

- After steps 1-3 exist and the larger HW4 dataset has produced 100-300 clips with full-tier fits: rent one A100 for the Instant NuRec fine-tune (12 section D.3), or train the small per-pixel depth+colour head on the Mac (C.4). Expect weeks and a GPU budget of $30-90 [inference from 12].

### D.5 Dataset building from the upcoming larger HW4 dataset

- Rules: honour the HF HW4 dataset licence/terms from the owner's memory note (not re-read here); keep a manifest listing source clip, licence, split and which teachers labelled it.
- Selection beats volume [inference]: pick clips by diversity (time of day, weather, speed, road type, tunnel, dense traffic) using cheap embeddings (SigLIP 2 is already in the repo) and k-centre selection; label about 5 % of the dataset, not all of it.
- Budget at 1 h per clip-minute: about 24 clip-minutes per day; 60 clip-minutes of depth labels takes about 2.5 days of overnight runs. Segmentation labels for the same 60 minutes take under 12 h.
- Keep a **never-trained-on** test pool (about 10 % of drives) fixed from day one.

### D.6 Evaluation protocol

- Depth: order accuracy on gold pairs; abs-rel/delta1 against splat-fit depth on held-out drives; temporal jitter (inter-frame depth change after ego-motion warping); splat PSNR/SSIM/LPIPS at equal steps with student init vs current init (v2 protocol, 77 views, six lenses [local, LOOP.md]).
- Segmentation: mIoU and per-class IoU on the gold set; box-hit-rate table from research/10 re-run unchanged so numbers are comparable (vehicle 0.97, pole 0.74, sign 0.93, light 0.60 for SegFormer-B2 today [local]); flicker (label flips per pixel between adjacent frames).
- Fixer: held-out real-photo PSNR/LPIPS, probe sharpness (Tenengrad), gate rejection rate (stop if above 40 %, per research/11).
- Always report on held-out drives and on the unseen-camera slice, never on training drives.

### D.7 Expected timeline (single owner, one Mac)

| Week | Output |
|---|---|
| 1 | Frame store, gold set, teacher time-per-frame table on this Mac (DA3-Large/Giant, Depth Pro 2 L/H+, MoGe-2-L, UniDepth V2, Mask2Former) |
| 2 | Segmentation labels + SegFormer-B2 adaptation + gold-set eval |
| 3-4 | Depth labels on 30-60 clip-minutes, DA-V2-Small fine-tune, splat-init A/B |
| 5-7 | Fixer pair builder, LoRA attempt on Mac, GPU fallback, gated loop test |
| 8+ | Decide on rented-GPU feed-forward fine-tune from the evidence |

---

## E. What I could not confirm (so do not rely on it)

- Mac time per frame for every teacher above except Mask2Former/EoMT/SegFormer/RF-DETR (measured in 10): the first week's job.
- Any M-series fine-tuning speed for SegFormer, DINOv2-class ViT-S or SD-Turbo LoRA: no published number found.
- Whether Depth Pro 2 S/B/L are distilled from H+ (paper page and README silent); no training code.
- MoGe-2 weight licence (README silent; HF tag MIT on the normal-L card), Grounding DINO licence and MPS, SD-Turbo licence text (11 notes non-commercial), SegFormer/EfficientViT-SAM parameter and licence details I gave from memory or did not check.
- DA3-Large-1.1 licence conflict (Apache vs CC BY-NC) between pages.
- Any published method for distilling per-scene splat fits into a feed-forward model (none found).
- Fanless-Air sustained throughput for MLX/MPS (only a weak blog figure).

## Sources

HF/GitHub (all fetched 2026-11-25): https://huggingface.co/api/models?author=depth-anything&limit=40 ; https://huggingface.co/api/models?author=apple&search=coreml&limit=60 ; https://huggingface.co/api/models?search=depth-anything&author=mlx-community ; https://huggingface.co/api/models?author=facebook&search=dinov3 ; https://huggingface.co/api/models?author=tue-mps&limit=60 ; https://huggingface.co/api/models?author=shi-labs&search=oneformer ; https://huggingface.co/api/models/facebook/VGGT-1B ; https://huggingface.co/api/models/facebook/map-anything ; https://huggingface.co/api/models/yyfz233/Pi3 ; https://huggingface.co/api/models/facebook/sam3 ; https://huggingface.co/api/models/lhjiang/anysplat ; https://huggingface.co/api/models/lpiccinelli/unidepth-v2-vitl14 ; https://huggingface.co/api/models/nvidia/segformer-b0-finetuned-cityscapes-1024-1024 ; https://huggingface.co/apple/DepthPro2-coreml ; https://github.com/apple-aiml-research/ml-depth-pro-2 ; https://apple-aiml-research.github.io/ml-depth-pro-2/ ; https://arxiv.org/abs/2611.26603 ; https://huggingface.co/apple/coreml-depth-anything-v2-small ; https://huggingface.co/apple/coreml-detr-semantic-segmentation ; https://raw.githubusercontent.com/ByteDance-Seed/Depth-Anything-3/main/README.md ; https://arxiv.org/html/2511.10647 ; https://arxiv.org/html/2406.09414 ; https://github.com/microsoft/MoGe ; https://github.com/lpiccinelli-eth/UniDepth ; https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md ; https://github.com/roboflow/rf-detr ; https://huggingface.co/nvidia/Fixer ; https://github.com/nv-tlabs/Difix3D ; https://github.com/GaParmar/img2img-turbo ; https://huggingface.co/docs/transformers/main/perf_train_special ; https://machinelearning.apple.com/research/exploring-llms-mlx-m5 ; https://arxiv.org/pdf/2311.17042 ; https://arxiv.org/html/2603.28896 ; https://arxiv.org/html/2505.23716v2 ; https://arxiv.org/html/2508.14037v1 ; https://arxiv.org/html/2602.06032 . Community (search summaries): https://pypi.org/project/mlx-spatial/ ; https://huggingface.co/Jup33QE/DA3Mono-LARGE-MLX ; https://huggingface.co/mlx-community/sam3-image ; https://huggingface.co/mlx-community/sam3-8bit ; https://huggingface.co/sdkv2/sam3.1-coreml ; https://huggingface.co/sdkv2/DA3-GIANT-CoreML ; https://huggingface.co/moonbox-dev/efficientvit-MLX ; https://arxiv.org/pdf/2312.05760 ; https://www.mindstudio.ai/blog/m5-macbook-air-local-ai-performance ; https://clawhub.ai/nissan/lora-finetune ; https://svah-x.github.io/mac-playbooks/playbooks/pytorch-mps ; https://github.com/filipstrand/mflux .
