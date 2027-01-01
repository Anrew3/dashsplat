# 07: Perception models for street scenes (segmentation, lanes, vehicles, vehicle identity)

Researched 2026-11-25. Extends research/01-06 and does not repeat them. Read first: `THIRD_PARTY.md`, `pipeline/lite/README.md`, `pipeline/semantics/README.md`, `research/06-hugging-face.md` section 3.2. Web research and reading only: no weights were downloaded and nothing was run (the host's resource watchdog said `WARN`, swap 85 %, at the start of the session).

Labels as in research/01:

- **[official]**: the model's own repo, model card or licence text.
- **[paper]**: the paper or its arXiv page.
- **[community]**: third-party write-up, leaderboard mirror, issue thread, blog.
- **[inference]**: our reasoning from cited facts. A hypothesis to test.
- **Not found / not verified**: searched and could not confirm. Do not rely on it.

Limits of this pass: fetches went through a summarising fetch tool, so numbers are as the tool read them from the page. Where a page's table headers were jumbled (SAM 3 image table) I do not quote the numbers. Speed on Apple Silicon is almost never published; every MPS speed statement below is therefore "unmeasured" unless it says otherwise.

What we use today (from the READMEs): SegFormer-B2 Cityscapes at 1024x664 (19 classes), Depth-Anything-V2-Small, classical lane CV on a top-down IPM atlas, our own mask-component vehicle tracker (IoU between keyframes, no motion flag), Apple Vision / SigLIP 2 for the vehicle-type check, Mask2Former Swin-L Cityscapes panoptic on the CUDA tier.

---

## 0. Summary and the three things that matter most

1. **Licence of the training data is the dominant risk, not the code licence.** Cityscapes is non-commercial ([official terms](https://www.cityscapes-dataset.com/license/)), nuScenes and Argoverse 2 are CC BY-NC-SA 4.0 ([Argoverse terms via search](https://www.argoverse.org/about.html), nuScenes status disputed, see 6.1), Waymo is personal non-commercial ([official](https://waymo.com/open/licensing)), CompCars is non-commercial research only ([official](https://mmlab.ie.cuhk.edu.hk/datasets/comp_cars/)). Almost every strong street-scene model is trained on one of these. COCO-trained models (RF-DETR, EoMT-COCO, SAM 3, OWLv2) are the clean exception but have no road/curb/lane classes.
2. **Nothing that is trained on pinhole surround rigs (MapTRv2, StreamPETR, Sparse4Dv3, BEVFormer) will transfer to our rig without retraining** [inference]. They need calibrated 6-camera pinhole input at nuScenes geometry, are trained on non-commercial data, and Tesla's side and rear lenses are fisheye. Do not bake them off first.
3. **For lite (16 GB Mac, MPS), the realistic upgrades are:** (a) a stronger semantic head (EoMT-L or a Mapillary-trained Mask2Former) on the front and pillar cameras, (b) RF-DETR (Apache) boxes or masks plus ByteTrack/BoT-SORT in place of the mask-component tracker, (c) SigLIP 2 for colour and type. SAM 3 and WildDet3D are CUDA-only in practice [community] and belong to the full tier.

---

## 1. Semantic and panoptic segmentation

### 1.1 Candidates

| Model | What it does | Accuracy (benchmark) | Licence: code / weights / data | Size | Device | Maturity and fit |
|---|---|---|---|---|---|---|
| **SegFormer-B2 Cityscapes** (current) | 19-class semantic | Not re-measured here | NVIDIA SegFormer licence, card "other" ([THIRD_PARTY.md](../THIRD_PARTY.md)); Cityscapes data NC | 27 M [inference, from B2 name; not fetched] | MPS works (we run it, 0.55-0.72 s/frame incl. depth, [pipeline/lite/README.md](../pipeline/lite/README.md)) | In use. 19 classes only: no curb, lane marking, hydrant, crosswalk |
| **EoMT** (Encoder-only Mask Transformer, ViT + queries, no decoder) | Semantic, instance, panoptic in one net | DINOv3 EoMT-L: ADE20K 59.5 mIoU @512, COCO panoptic 58.9 PQ @1280, COCO instance 49.9 AP [official](https://github.com/tue-mps/eomt). Paper: "up to 4x faster with ViT-L" than adapter+decoder designs [paper](https://huggingface.co/papers/2503.19108). Cityscapes number: not found on the pages read | Code MIT [official](https://github.com/tue-mps/eomt); card `tue-mps/cityscapes_semantic_eomt_large_1024` MIT, 0.3 B params [official](https://huggingface.co/tue-mps/cityscapes_semantic_eomt_large_1024); DINOv3 backbone weights carry the DINOv3 licence (section 1.3); Cityscapes data NC | 0.3 B (L) | Pure PyTorch ViT: no custom CUDA op, so MPS/CPU should work [inference] | In `transformers` (`EomtForUniversalSegmentation`, DINOv2 backbone with registers) [official](https://huggingface.co/docs/transformers/model_doc/eomt). The DINOv3 variants are in the authors' zoo; HF support for them is not stated. Semantic inference is sliding-window on the shorter side, so a 1448x938 crop is tiled. No Mapillary checkpoint found |
| **Mask2Former Swin-L Mapillary Vistas** (semantic, and a panoptic variant in Azure's catalogue) | Vistas label set (more classes than Cityscapes) | Swin-L multi-scale 64.7 mIoU on Vistas val [community leaderboard mirror of the paper](https://par.nsf.gov//servlets/purl/10345853); paper section says "very competitive" on Vistas [paper](https://arxiv.org/pdf/2112.01527) | Code MIT (as in THIRD_PARTY.md); card `facebook/mask2former-swin-large-mapillary-vistas-semantic`: "license: other", 0.2 B params, no model card written by the team [official](https://huggingface.co/facebook/mask2former-swin-large-mapillary-vistas-semantic). **Vistas data terms unclear** (below) | 0.2 B | HF `transformers`; uses multi-scale deformable attention, which has a pure-PyTorch fallback [inference, from HF Mask2Former docs, not re-checked] | Best drop-in way to get more street classes today. Number of Vistas classes: **not verified** on the card; read `config.id2label` before planning (v1.2 is commonly 66, v2.0 124, [inference]) |
| **OneFormer Swin-L / ConvNeXt-XL Mapillary** | One model for all three tasks | Swin-L Vistas: PQ 46.7, mIoU 62.9 single scale, 64.1 multi-scale+flip [community mirror of the model table](https://replicate.com/buntingj-vt/one-former/readme). OneFormer's repo says SOTA on Vistas val [official](https://fr.github.com/SHI-Labs/OneFormer) | Code MIT (as in research/06); weights: no HF Vistas checkpoint found [community search]; the repo links its own | 0.2-0.4 B | In `transformers` (since Jan 2023) [official](https://huggingface.co/docs/transformers/main/en/model_doc/oneformer) | Similar accuracy to Mask2Former, task-token overhead. Not preferred |
| **DINOv3 backbone + own head** | Frozen or fine-tuned features | Repo ships a ViT-7B Mask2Former-style ADE20K head, a COCO detector head, and a depth head; no Cityscapes numbers on the page [official](https://github.com/facebookresearch/dinov3) | **DINOv3 Licence**: royalty-free, no explicit commercial ban, must ship the licence, show "Built with DINOv3", no military/ITAR use, termination if you sue Meta [official](https://ai.meta.com/resources/models-and-libraries/dinov3-license). Weights are behind a request form [official](https://github.com/facebookresearch/dinov3) | S 21 M, B 86 M, L 300 M, 7 B 6.7 B; ConvNeXt T-L 29-198 M | Plain ViT: MPS fine [inference] | Strong features, but we would have to train a head on a street label set whose data we are allowed to use. Use via EoMT or DEIMv2 rather than directly |
| **SAM 3** | Promptable concept segmentation: noun-phrase or exemplar prompt returns every matching instance mask with IDs; image detector plus memory video tracker sharing one backbone | SA-Co/Gold human 74.0 cgF1; video SA-V test 30.3 cgF1 / 58.0 pHOTA [official](https://github.com/facebookresearch/sam3). Paper: text limited to simple noun phrases, no referring expressions [paper](https://arxiv.org/pdf/2511.16719). Image-table columns unreadable in my fetch, not quoted | **SAM Licence** (custom): royalty-free, derivatives allowed, must carry the licence, acknowledge in publications, no ITAR/military end use, no reverse engineering, indemnity, California law [official](https://github.com/facebookresearch/sam3/blob/main/LICENSE). HF card "license: other", gated [official](https://huggingface.co/facebook/sam3) | 848 M [official](https://github.com/facebookresearch/sam3) (HF: 0.9 B) | Repo needs Python 3.12, PyTorch 2.7, CUDA 12.6 and does not mention MPS [official](https://github.com/facebookresearch/sam3). Community: hard Triton dependency, video stack errors on non-CUDA [community](https://github.com/facebookresearch/sam3/issues/164), [community](https://huggingface.co/facebook/sam3/discussions/11) | In `transformers`: `Sam3Model`, `Sam3VideoModel`, `Sam3TrackerModel` [official](https://huggingface.co/docs/transformers/model_doc/sam3). SAM 3.1 (2026-03-27) adds "Object Multiplex", tracking up to 16 objects per pass [official](https://github.com/facebookresearch/sam3). Cost scales linearly with tracked objects [paper](https://arxiv.org/pdf/2511.16719). Training data licence not stated on the pages read |
| **SAM 2.1** | Class-agnostic prompt masks plus video propagation | Tiny/Small/B+/Large: 38.9/46/80.8/224.4 M params, 91/85/64/40 FPS on A100, SA-V 76.5-79.5 J&F [official](https://github.com/facebookresearch/sam2) | **Apache-2.0** code and checkpoints [official](https://github.com/facebookresearch/sam2) | 39-224 M | Repo examples assume CUDA; custom CUDA kernel is optional [official](https://github.com/facebookresearch/sam2). Torch-MPS has reported errors ([issue 687](https://github.com/facebookresearch/sam2/issues/687) [community]); MLX port `mlx-sam` reports 1.36x over Torch/MPS for Tiny fp32 at 1024 [community](https://pypi.org/project/mlx-sam/0.2.0/); CoreML conversion is image-only [community](https://github.com/huggingface/segment-anything-2) | Best permissive tracker-by-propagation. Needs a prompt (box or point) per object, so pair with a detector |

### 1.2 Open-vocabulary (curb, fire hydrant, bollard, cone ...)

| Model | Accuracy | Licence | Size / device | Notes |
|---|---|---|---|---|
| **Grounding DINO tiny** (`IDEA-Research/grounding-dino-tiny`) | 52.5 AP COCO zero-shot (card) [official](https://huggingface.co/IDEA-Research/grounding-dino-tiny) | **Apache-2.0** card | ~0.2 B; HF `transformers` with CPU fallback shown in the card's example | Boxes from text. Needs per-frame text prompts; slow-ish, best used on keyframes only [inference] |
| **MM-Grounding-DINO tiny** | Zero-shot COCO 50.6, LVIS minival 41.4 [paper](https://arxiv.org/html/2401.02361v2); in `transformers` since 2025-08-01 [official](https://huggingface.co/docs/transformers/en/model_doc/mm-grounding-dino) | Weights licence not verified (code in MMDetection) | Tiny | Better LVIS than the original; checkpoint `openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det` |
| **Grounding DINO 1.5** | Not open: Pro is paid API [community](https://www.deeplearning.ai/the-batch/grounding-dino-1-5-an-edge-device-model-built-for-faster-smarter-object-detection); the 1.5 repo is an API client under Apache-2.0 requiring a token [official](https://github.com/idea-research/grounding-dino-1.5-api) | API terms | n/a | **Do not plan on it** for an offline, reproducible pipeline |
| **OWLv2 base** (`google/owlv2-base-patch16-ensemble`) | LVIS AP not stated on the card | **Apache-2.0** [official](https://huggingface.co/google/owlv2-base-patch16-ensemble) | 0.2 B, F32 | CLIP-based; trained on public caption data plus COCO and OpenImages boxes (card). Image-conditioned (exemplar) queries available in `transformers` [inference] |
| **YOLO-World** | LVIS zero-shot AP 18.5/24.1/26.8/28.6 (S/M/L/X at 640) [official](https://github.com/AILab-CVC/YOLO-World) | **GPL-3.0** ("supported for commercial usage", commercial licence by email) [official](https://github.com/AILab-CVC/YOLO-World) | Small, fast | Copyleft; our code is Apache-2.0, so linking is a problem. Skip |
| **Florence-2-large** | Phrase grounding, OD, OCR (no LVIS number on the card) | **MIT** [official](https://huggingface.co/microsoft/Florence-2-large) | 0.77 B F16; needs `trust_remote_code=True` | Captioning plus OCR is useful for **road text and sign text**; the card says this continued-pretraining checkpoint "might not be trained well" [official](https://huggingface.co/microsoft/Florence-2-large) |
| **SAM 3 text prompts** | See 1.1 | SAM Licence | CUDA | The strongest open-vocabulary instance masker; full tier only |

### 1.3 Licence flags for this category

- **Mapillary Vistas.** Sources disagree. 2017 press: free for academic and commercial *researchers*, commercial licence required to build results into commercial products [community](https://techcrunch.com/2017/05/03/mapillary-open-sources-25k-street-level-images-to-train-automotive-ai-systems); a research edition and a commercial edition exist with different class sets [official blog](https://blog.mapillary.com/update/2018/07/30/mapillary-vistas-dataset-extension.html); one catalogue lists CC BY-NC-SA 4.0 while its own intro says CC-BY-SA [community](https://datasetninja.com/mapillary-vistas-dataset). **Treat Vistas-trained weights as non-commercial until Mapillary's download page is read** (the official page returned no usable text to my fetch). [inference]
- **Cityscapes**: official terms limit use to scientific purposes [official](https://www.cityscapes-dataset.com/license/). Same caveat research/06 already records for Mask2Former Cityscapes and SegFormer.
- **EoMT/DEIMv2 with DINOv3**: model code is MIT or similar, but the backbone is under the DINOv3 Licence (attribution line "Built with DINOv3" and passing the licence on when redistributing) [official](https://ai.meta.com/resources/models-and-libraries/dinov3-license). Meta's licence text does not itself address commercial use [official](https://ai.meta.com/resources/models-and-libraries/dinov3-license); a derivative HF repo labelling it "non-commercial" is wrong or stricter than Meta's text [community](https://github.com/facebookresearch/dinov3/issues/31). Ask counsel if this matters.
- **SAM 3 / WildDet3D**: custom licence with a publication-acknowledgement clause and an end-use list; fine for research, review before shipping weights [official](https://github.com/facebookresearch/sam3/blob/main/LICENSE).

### 1.4 Fit to our pipeline

- Input sizes: front 2896x1876 (our lite path uses 724x469 grids and SegFormer at 1024x664). EoMT's semantic mode tiles the shorter side [official](https://huggingface.co/docs/transformers/model_doc/eomt); Mask2Former wants about 1024 on the short side. For thin things (poles, signs, lights) **segment the front at its full 2896 width in tiles**, not at 724 [inference]: a 20 cm pole at 30 m is under 3 px at 724 wide.
- Fisheye: none of these were trained on fisheye images. For the 1448x938 side lenses with f about 1040 px, 40-60 degree pinhole crops warped from the rig model (we have `rig.json` equidistant parameters) fed to the net, then labels warped back, is the safest route [inference]. The existing pipeline already keeps only rays with `r_z >= 0.25` for fusion, so a crop approach matches that limit.
- Class mapping: Vistas to our N1 Cityscapes train ids is a lookup table; keep N1 unchanged and add an extra "N1b" mask for the new classes (curb, lane marking, crosswalk, hydrant, bollard) [inference].

---

## 2. Lane and road-marking detection

### 2.1 Image-space lane detectors

| Model | Accuracy | Licence | Device | Notes |
|---|---|---|---|---|
| **CLRerNet** (DLA34) | CULane F1 81.11 (released weights; paper table 81.12 +-0.04), EMA 81.55 [official](https://github.com/hirotomusiker/CLRerNet) | **Apache-2.0**; built on MMDetection 3.3 [official](https://github.com/hirotomusiker/CLRerNet) | MPS/CPU not stated; MMDetection stack is heavy | Best accuracy among the open ones. CULane data terms not verified |
| **CLRNet** | CULane F1@50 80.47 (DLA34), 79.58 (R18), mF1 55.64 [official](https://github.com/Turoad/CLRNet) | Apache-2.0 [official](https://github.com/Turoad/CLRNet) | Not stated | CLRerNet is the improved loss on the same net |
| **Ultra-Fast-Lane-Detection v2** | CULane F1 75.0 (R18) / 76.0 (R34); TuSimple 96.11/96.24; CurveLanes 80.42/81.34 [official](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2) | **MIT**; ONNX export and a TensorRT path [official](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2) | ONNX means CoreML/ORT is possible [inference] | Lite candidate: tiny and fast |
| LaneATT, CondLaneNet | Not checked | Not checked | | Not pursued; CLRerNet supersedes them on CULane [inference] |

Fit: these detect a fixed number of lane curves in the **forward pinhole view**. They would only run on the front camera (our 2896x1876 front is pinhole) and give lines in image space, to be lifted with our depth/ground plane. They are trained on CULane (Chinese roads, mostly with pinhole front dashcams) and will miss Tesla-side views [inference]. The existing atlas approach (top-down IPM, classical CV) already measures 3.5 m median lane width against 3.66 m nominal ([pipeline/lite/README.md](../pipeline/lite/README.md)), so the question for a learned detector is whether it beats that on **dashed/faded paint, merging lanes and intersections**, not whether it works at all.

### 2.2 BEV vector map networks

| Model | Accuracy | Licence | Notes |
|---|---|---|---|
| **MapTRv2** | nuScenes R50 24 ep 61.4 mAP at 14.1 FPS on an RTX 3090 bs1 (paper table 61.5; 110 ep 68.7; V2-99 73.4 at 9.9 FPS); Argoverse2 R50 6 ep 64.3 [official](https://github.com/hustvl/MapTR) | Code MIT [official](https://github.com/hustvl/MapTR); weights on Google Drive, trained on nuScenes/Av2 (NC data) | Built on mmdetection3d; fisheye/cross-rig transfer not covered anywhere on the page [official](https://github.com/hustvl/MapTR) |
| **MapTracker** | "over 8 % and 19 %" over prior methods on conventional and consistency-aware metrics [official](https://github.com/woodfrog/maptracker) | **GPL-3.0** [official](https://github.com/woodfrog/maptracker) | Copyleft; incompatible with Apache-2.0 distribution |
| StreamMapNet, HDMapNet | Not fetched | Not verified | Not pursued |
| PredMapNet (WACV 2026), Uni-PrevPredMap, SatMap, PriorDrive | New 2026 papers claiming state of the art on nuScenes/Av2 [paper](https://arxiv.org/html/2602.16669), [paper](https://huggingface.co/papers/2601.10512.md); no weights or licences checked | | Research-grade; no cross-rig evidence |

[inference] These networks output map elements in the ego BEV frame, assuming nuScenes camera geometry. Our rig is different (HW4 front 3638 px focal, fisheye sides). Without fine-tuning on our own labels, expect poor transfer; the dataset licence also keeps weights non-commercial. **Our own atlas + segmentation is a better direction than a BEV vector network:** use a street-marking segmenter on the atlas.

### 2.3 Road-marking segmentation (arrows, text, crosswalks)

- **Vistas** has lane-marking, crosswalk and other road-marking classes in its label set (exact names not fetched, [inference]), so a Vistas-trained Mask2Former gives per-pixel paint classes on the original image; run it on IPM-warped patches or warp its masks into the atlas.
- **CeyMo**: 2,887 images, 4,706 instances, 11 marking classes with instance segmentation baselines [paper](https://www.arxiv.org/pdf/2110.11867); **TRoM**: 712 images, 19 classes [paper](https://www.arxiv.org/pdf/2110.11867). No ready, maintained model found.
- Roboflow Universe has small community datasets with arrow/lane/road-text classes, licences vary per dataset [community](https://universe.roboflow.com/mapwa-3/road_markings-2-copy).
- **Not found:** a maintained open model for arrow type or road text in 2025-2026. Florence-2 OCR on the IPM patch is the cheapest experiment for painted text [inference].

---

## 3. Vehicle detection, 3D boxes and tracking

### 3.1 2D detectors (and instance segmentation)

| Model | COCO accuracy and speed | Licence (code / weights) | Device / notes |
|---|---|---|---|
| **RF-DETR** (DINOv2 backbone) | N 48.4 AP 2.3 ms, S 53.0 / 3.5, M 54.7 / 4.4, L 56.5 / 6.8 (T4 TensorRT fp16, batch 1); XL 58.6, 2XL 60.1 [official](https://github.com/roboflow/rf-detr). **Seg** N 40.3 AP / 3.4 ms ... L 47.1 / 8.8 ... 2XL 49.9 [official](https://github.com/roboflow/rf-detr). Paper: RF-DETR nano 48.0 AP, +5.3 AP over D-FINE nano [paper](https://arxiv.org/abs/2511.09554v1) | **Apache-2.0** for code, N/S/M/L detection and all Seg sizes. Atto/Femto/Pico/XL/2XL are **Roboflow Platform Model Licence 1.0** (`rfdetr[plus]`), commercial self-hosting needs an enterprise add-on [official](https://github.com/roboflow/rf-detr). (An older Roboflow blog says AGPL; the repo is the later source [community](https://blog.roboflow.com/rf-detr-vs-alternatives/)) | `pip install rfdetr`; MPS/CPU not stated by the repo. Unmeasured on our footage |
| **D-FINE** | N 42.8 AP 2.12 ms ... L 54.0 / 8.07 ms, X 55.8 / 12.89 (T4 TRT fp16); Objects365 variants to 59.3 [official](https://github.com/Peterande/D-FINE) | **Apache-2.0**; Objects365-pretrained checkpoints "may be subject to the Objects365 dataset terms" [official](https://github.com/Peterande/D-FINE) | ONNX export documented; CPU not shown |
| **RT-DETRv2** | S 48.1 AP 217 FPS, M 51.9 / 145, L 53.4 / 108, X 54.3 / 74 (T4 TRT fp16, 640) [official](https://github.com/lyuwenyu/RT-DETR) | **Apache-2.0**; weights in PaddlePaddle and PyTorch; RT-DETRv4 released 2025-11-18, tables not on the page [official](https://github.com/lyuwenyu/RT-DETR) | Broad framework support |
| **DEIMv2** (DINOv3 backbones) | S 50.9 AP 9.7 M params, M 53.0, L 56.0, X 57.8 / 13.75 ms (hardware not stated) [official](https://github.com/Intellindust-AI-Lab/DEIMv2) | "DEIMv2 Licence" (LICENSE.md not read), commercial inquiries by email; DINOv3 licence applies to the backbone [official](https://github.com/Intellindust-AI-Lab/DEIMv2) | Flag: not a standard open-source licence |
| **Ultralytics YOLO11 / YOLO26** | YOLO26: 40.9-57.5 mAP, 1.7-11.8 ms T4 TRT, NMS-free [paper](https://arxiv.org/html/2509.25164v2) (Ultralytics' own page claims up to 43 % faster CPU than YOLO11 [official](https://www.ultralytics.com/yolo/yolo26)) | **AGPL-3.0**, or paid Enterprise licence [official](https://github.com/ultralytics/ultralytics) | Excellent tooling (detect, seg, pose, OBB, track). **AGPL conflicts with our Apache-2.0 repo** unless the whole pipeline goes AGPL or we buy a licence. Do not adopt |
| **COCO Mask2Former / EoMT-COCO** | EoMT-L COCO panoptic 58.9 PQ @1280 [official](https://github.com/tue-mps/eomt) | MIT | Gives car/truck/bus/person/bicycle instances without Cityscapes data |

COCO-trained detectors have no Cityscapes/Vistas training-data restriction; COCO images and annotations are the established permissive base (as research/06 already relies on) [inference].

### 3.2 3D boxes

| Model | What it does | Licence | Verdict |
|---|---|---|---|
| **Cube R-CNN / Omni3D** | Monocular 3D boxes over 6 datasets | Code **CC-BY-NC 4.0**; repo archived and read-only since 2025-08-06; sources include KITTI, nuScenes, SUN RGB-D, ARKitScenes, Hypersim, Objectron [official](https://github.com/facebookresearch/omni3d) | Non-commercial and unmaintained. Reference baseline only |
| **WildDet3D** (Ai2, April 2026) | Promptable monocular 3D detection (text, box or point prompts; optional depth); SAM 3 detector plus frozen DINOv2 and a depth decoder | Omni3D 34.2 AP with text prompts, 36.4 with oracle boxes; 41.6/45.8 with sparse depth; Argoverse 2 40.3 ODS [official](https://allenai.org/blog/wilddet3d). Code and weights under the **SAM Licence "for research and educational use"**; data: third-party images "only for personal/academic use" [official](https://github.com/allenai/WildDet3D) | 1.2 B parameters, three 4.7 GB checkpoints; CUDA setup (cu121, vis4d CUDA ops), 73 ms optimised vs 219 ms fp32 eager on H100; intrinsics optional (default f = max(H, W)); CPU/Apple not covered; no `transformers` integration [official](https://github.com/allenai/WildDet3D). **Full-tier experiment only; research use only** |
| **StreamPETR** | Surround-view temporal 3D detection | nuScenes val R50: 53.7 NDS 43.2 mAP at 26.7 FPS (RTX 3090 fp32, 6 cams); V2-99 57.1 / 48.2 at 12.5 FPS [official](https://github.com/exiawsh/StreamPETR). Licence not shown on page | Trained on nuScenes geometry [inference]: not transferable to our rig |
| **Sparse4Dv3** | Detection plus tracking | Code **MIT**; val R50 NDS 0.5637 / mAP 0.4646 at 19.8 FPS; tracking AMOTA 0.477 val R50; CUDA op for deformable aggregation [official](https://github.com/HorizonRobotics/Sparse4D) | Same transfer problem; needs a CUDA build |
| Far3D, BEVFormer v2 | Not fetched | | Not pursued |

[inference] We already have metric depth, camera poses and per-instance masks, so a **3D box can be fitted from the mask and depth directly** (oriented box in the ground plane from lifted mask points, heading from the track). A learned 3D detector is worth testing only as a cross-check of box size and heading.

### 3.3 Tracking

| Tracker | Result | Licence | Notes |
|---|---|---|---|
| **Roboflow `trackers`** | HOTA with YOLOX detections: ByteTrack 60.1 / OC-SORT 61.9 / BoT-SORT 63.7 / McByte 64.1 on MOT17; DanceTrack 53.3 / 54.1 / 57.8 / 67.2 [official](https://github.com/roboflow/trackers) | **Apache-2.0**; `pip install trackers`; BoT-SORT accepts an optional ReID encoder; McByte needs torch, SAM and Cutie [official](https://github.com/roboflow/trackers) | Clean re-implementations; detector-agnostic; CPU/MPS not stated, but it is detector-agnostic and small, so Python+NumPy cost [inference] |
| **ByteTrack** (reference) | MOT17 test 80.3 MOTA, 77.3 IDF1, 63.1 HOTA at 29.6 FPS [official](https://github.com/ifzhang/ByteTrack) | MIT | Last news item July 2022, 303 open issues: effectively unmaintained [official](https://github.com/ifzhang/ByteTrack) |
| **BoxMOT** | Many trackers (BoT-SORT, DeepOC-SORT, ...), MOT17-ablation HOTA up to 71.1 [official](https://github.com/mikel-brostrom/boxmot) | **AGPL-3.0** [official](https://github.com/mikel-brostrom/boxmot) | Avoid |
| **SAM 2.1 / SAM 3 tracking** | See 1.1 | Apache-2.0 / SAM Licence | Mask propagation; handles occlusion better than box IoU, but prompt per object |

[inference] All MOT benchmarks above are people/sports with a static or slow camera; ours is a **moving ego camera with ego-motion known**, which is better handled by running the tracker in a stabilised frame (predict boxes by our poses and depth) and by our existing 3D association. The upgrade over today's IoU-between-keyframes is the Kalman motion model plus two-stage association (ByteTrack), plus optional appearance (BoT-SORT).

---

## 4. Vehicle identification

### 4.1 Type, colour, make and model

| Model | What | Accuracy | Licence | Notes |
|---|---|---|---|---|
| **SigLIP 2** (B/16, So400m) | Zero-shot classification on crops with text prompts | ImageNet zero-shot 78.2 % (B/16 @224), 83.2 % (So400m/14 @224) [paper](https://arxiv.org/html/2502.14786v1); **no car-specific number in the paper text I read** | **Apache-2.0** cards [official](https://huggingface.co/google/siglip2-base-patch16-224-jax); trained on WebLI (10 B images, 12 B alt-texts) [paper](https://arxiv.org/html/2502.14786v1) | In `transformers`. Good for type ("pickup", "SUV", "bus", "motorcycle"), colour, and a small curated make list. Make/model ability untested [inference] |
| **Apple Vision `VNClassifyImageRequest`** (current) | Taxonomy classifier | not measured | Proprietary OS feature | Mac only |
| **Stanford Cars ViT/ConvNeXt fine-tunes** on HF | 196 classes (make-model-year) | ViT ~86 % [community](https://huggingface.co/therealcyberlord/stanford-car-vit-patch16); ConvNeXt-Tiny 87.08 % top-1, 93.03 % make (self-reported) [community](https://huggingface.co/cherky15/twincars_convnext) | Cards Apache-2.0 for the first; **dataset licence not verified** | Closed label set; the first card notes newer models fall outside it [community](https://huggingface.co/therealcyberlord/stanford-car-vit-patch16). Useful as a prior only |
| **CompCars** | 163 makes data | not fetched | **Non-commercial research only, no redistribution** [official](https://mmlab.ie.cuhk.edu.hk/datasets/comp_cars/) | Do not train on it |
| **VMMRdb** | make/model/year dataset | licence **not found** | | Not verified |

Fit: `pipeline/movers/classify.swift` today. A crop from a 1448x938 side camera is often 40-150 px; SigLIP 2 at 224-256 px will get a heavily upsampled image. The front 2896x1876 crops at 10-30 m are much better. Our unit of work should be **one best crop per track** (largest, sharpest, least occluded), not per-frame votes [inference].

### 4.2 Re-identification

| Model | Accuracy | Licence | Notes |
|---|---|---|---|
| **TransReID** (ViT/DeiT) | VeRi-776 mAP 79.0 baseline, 82.1 (ViT), 82.4 (DeiT); Rank-1 97.4 at 256 input [official](https://github.com/damo-cv/TransReID) | **MIT** code; checkpoints on Google Drive, weights licence not stated; training sets (VeRi-776, VehicleID...) have no stated terms on the page [official](https://github.com/damo-cv/TransReID) | VeRi-776 usage terms **not found**; CompCars-style research-only is likely for the VeRi/VehicleID family [inference] |
| SigLIP 2 / DINOv3 embeddings | Not benchmarked for ReID here | Apache-2.0 / DINOv3 Licence | Cosine on crops is a cheap baseline [inference] |

[inference] Cross-camera association in our rig is mostly **geometric** (known extrinsics, overlapping fields of view, metric depth, ego pose), which is usually a stronger signal than appearance for the same car seen 0.3 s apart. Appearance is the tie-breaker for re-acquiring a car after minutes. Test geometric-only first, then add a ReID embedding term and measure whether ID switches fall.

---

## 5. Ranked recommendation

### 5.1 Full tier (RunPod 48-80 GB CUDA)

| Rank | Segmentation | Lane / markings | Vehicles: 2D + 3D + track | Vehicle ID |
|---|---|---|---|---|
| 1 | **Mask2Former Swin-L Vistas** (more classes) for scene classes; keep Cityscapes panoptic as the control. NC-data flag | **Vistas-class paint masks + our atlas CV**; CLRerNet on the front as a cross-check | **RF-DETR-Seg L (Apache) + BoT-SORT (`trackers`, Apache) + our 3D association + 3D box from mask/depth** | **SigLIP 2 So400m** zero-shot on best crop per track |
| 2 | **SAM 3** (text prompts: "fire hydrant", "traffic cone", "bollard", "curb"?) for rare classes and track IDs. SAM Licence, gated | MapTRv2 only as a **zero-shot sanity check**: expect weak transfer | **SAM 3 / SAM 2.1** mask tracking with RF-DETR boxes as prompts | Fine-tuned Stanford-Cars head as prior (closed set) |
| 3 | **EoMT-L (DINOv2 or DINOv3)**: simpler and faster, MIT, but needs a Vistas-style head we do not have | CLRerNet front lanes | **WildDet3D** (research only) as a 3D cross-check | TransReID embeddings for re-acquisition after long gaps |

### 5.2 Lite tier (16 GB Mac, MPS, single user)

| Rank | Segmentation | Lane / markings | Vehicles | Vehicle ID |
|---|---|---|---|---|
| 1 | **SegFormer-B2 (keep)**, plus **Mask2Former Swin-L Vistas** on the front (full-res tiles) and pillar cameras only, a few frames per second. If MPS speed is too low, EoMT-L Cityscapes (MIT, plain ViT) | Keep the atlas CV; add the Vistas road-marking classes on the atlas patches | **RF-DETR Small/Medium (Apache) boxes + ByteTrack/BoT-SORT**, replacing mask-component tracking | **SigLIP 2 base** zero-shot (Apache) with Apple Vision as second opinion |
| 2 | OWLv2 or Grounding DINO tiny (Apache) on keyframes for rare classes; Florence-2 for sign/road text | UFLDv2 R18 (MIT, ONNX) as a front-only check | RF-DETR-Seg Nano/Small masks for dyn masks | none |
| 3 | SAM 2.1 Tiny through MLX for temporal mask propagation | n/a | SAM 2.1 Tiny (MLX) propagation | none |

[inference] throughout this table: nothing in it has been run on our footage. The ranks follow licence, installability and benchmark claims, not our measurements.

---

## 6. Licence warnings (collected)

1. **Training-data caveats on otherwise permissive code.** Cityscapes ([official](https://www.cityscapes-dataset.com/license/)), Mapillary Vistas (conflicting; treat as NC until read), nuScenes and Argoverse 2 (CC BY-NC-SA 4.0 per Argoverse's terms [official](https://www.argoverse.org/about.html); nuScenes is described as CC BY-NC-SA with a separate commercial licence, and a 2025 survey describes academic/startup access, so **check nuscenes.org/terms** [community](https://arxiv.org/html/2512.02448)), Waymo (non-commercial personal licence [official](https://waymo.com/open/licensing)), CompCars (non-commercial [official](https://mmlab.ie.cuhk.edu.hk/datasets/comp_cars/)), Objects365 (flagged by D-FINE [official](https://github.com/Peterande/D-FINE)).
2. **Copyleft or dual-licensed code:** Ultralytics YOLO11/YOLO26 AGPL-3.0 or paid; BoxMOT AGPL-3.0; YOLO-World GPL-3.0; MapTracker GPL-3.0. Our repo is Apache-2.0.
3. **Custom licences with obligations:** DINOv3 (attribution line, pass licence on, no military use); SAM / SAM 3 (publication acknowledgement, end-use limits, indemnity, gated HF access); WildDet3D "research and educational" only; DEIMv2 "DEIMv2 Licence" with commercial contact; RF-DETR XL/2XL/small sizes under PML 1.0; Cube R-CNN CC-BY-NC and archived.
4. **API-only:** Grounding DINO 1.5 Pro.
5. **Not verified, so do not assume:** weights licences of MM-Grounding-DINO, Mask2Former Vistas (card says "other"), CLRerNet (CULane data), TransReID checkpoints, VeRi-776, VMMRdb, Stanford Cars.

Add these to `THIRD_PARTY.md` only as each model is adopted.

---

## 7. Test plan

**Principle:** the pipeline only needs these outputs good enough that fusion (`pipeline/semantics/fuse.py`, `objects.py`) and the atlas get better. So every bake-off has a perception metric and one downstream metric on the same hf5min drive ([`cfahlgren1/tesla-fsd-drive-5min`](https://huggingface.co/datasets/cfahlgren1/tesla-fsd-drive-5min), CC BY 4.0 per THIRD_PARTY.md), t = 0-60 s, which already has baselines (526 front keyframes, 99 static objects, 186 k voxels, lane width 3.5 m).

**Compute rules** (user CLAUDE.md): check `~/.cache/resource-watchdog/status` first; `nice -n 10`, `OMP_NUM_THREADS=2`, one model resident at a time, no background servers left behind. Full-tier runs go to RunPod.

### Bake-off A: semantic segmentation (do first)

- **Contestants:** SegFormer-B2 (control) vs **Mask2Former Swin-L Vistas** vs **EoMT-L Cityscapes** (then EoMT with DINOv3 if the zoo gives a street checkpoint).
- **Data:** hand-label 40 front frames (every 1.5 s of t = 0-60 s) and 20 pillar/repeater frames for **pole, traffic light, traffic sign, curb, lane marking, vegetation, building**, as polygons in a labelling tool (30-60 minutes). Add a "thin object" crop set at full resolution.
- **Metrics:** per-class IoU on those classes (not mean over 19), plus recall of poles at 10-30 m measured as the share of ground-truth poles with at least 0.3 IoU; downstream: **static object count and positions from `objects.py` against hand-marked poles on the 0-60 s trajectory** and voxel stray rate. Report seconds/frame on MPS at the exact input sizes.
- **Decision rule:** adopt the new model on the front/pillars if it adds at least +10 IoU points on pole or sign, or removes at least 20 % of floaters, at under 3 s/frame on MPS.

### Bake-off B: vehicles, tracking, ID switches

- **Contestants:** (1) current mask-component tracker; (2) **RF-DETR-Seg Small + ByteTrack**; (3) **RF-DETR-Seg Small + BoT-SORT** (both from `trackers`); full tier adds (4) RF-DETR boxes prompting **SAM 2.1** and (5) **SAM 3** with the prompt "car".
- **Data:** three 20 s clips from hf5min chosen for traffic density (dense intersection, highway, parked-cars street), with ground-truth tracks hand-annotated at 2 Hz for vehicles within 40 m on the front and both pillars (about 200 boxes per clip).
- **Metrics:** HOTA, IDF1 and ID switches with [TrackEval](https://github.com/JonathonLuiten/TrackEval) (tool not verified, [inference]); detection recall at 5-15 m, 15-30 m, 30-50 m; **moving vs parked classification rate** (our current `moving` is null); seconds/frame.
- **Fisheye variant:** run (2) on raw fisheye frames and on 60-degree rectified crops of the side lenses; compare recall.

### Bake-off C: vehicle class, colour, make

- **Contestants:** Apple Vision vs **SigLIP 2 base** vs **SigLIP 2 So400m**, with a curated prompt set (type, colour, a 40-make list).
- **Data:** the existing 570 Apple-labelled crops (t = 224-254 s, research/06 3.2) for agreement on type, plus 150 crops hand-labelled for colour and make.
- **Metrics:** agreement with Apple on type; accuracy of colour and make against the hand labels; best-crop selection (largest/sharpest per track) against averaging votes.

### Bake-off D (after A-C): lanes

- **Contestants:** current atlas lane CV vs atlas CV plus Vistas paint masks vs **CLRerNet DLA34** on the front.
- **Data:** annotate lane-line polylines on `atlas-lanes-0-60s.png` for 200 m of road.
- **Metrics:** F1 of line points within 15 cm, mean lateral error in cm, number of spurious lines at intersections.

### Deliberately not in the first round

MapTRv2, StreamPETR, Sparse4Dv3, WildDet3D, Cube R-CNN, TransReID: either wrong rig, research-only data or licence, or too heavy for the signal expected. Revisit after A-D.

### Unknowns to settle first (30 minutes each)

1. Read the Vistas download page and licence text; count classes in `facebook/mask2former-swin-large-mapillary-vistas-semantic` `id2label`.
2. Check whether `transformers` supports the DINOv3 EoMT checkpoints and whether any street (Cityscapes or Vistas) EoMT checkpoint is published.
3. Check whether `rfdetr` runs on MPS (repo is silent). If it does not, fall back to RT-DETRv2 or D-FINE via ONNX Runtime/CoreML.
4. Check whether SAM 3 on MPS has a working path after the community reports above, or stay full-tier only.

---

## Sources (all accessed 2026-11-25)

Segmentation: [EoMT repo](https://github.com/tue-mps/eomt), [EoMT in transformers](https://huggingface.co/docs/transformers/model_doc/eomt), [EoMT Cityscapes card](https://huggingface.co/tue-mps/cityscapes_semantic_eomt_large_1024), [Mask2Former Vistas card](https://huggingface.co/facebook/mask2former-swin-large-mapillary-vistas-semantic), [Mask2Former paper](https://arxiv.org/pdf/2112.01527), [OneFormer](https://fr.github.com/SHI-Labs/OneFormer), [DINOv3 repo](https://github.com/facebookresearch/dinov3), [DINOv3 licence](https://ai.meta.com/resources/models-and-libraries/dinov3-license), [SAM 3 repo](https://github.com/facebookresearch/sam3), [SAM licence](https://github.com/facebookresearch/sam3/blob/main/LICENSE), [SAM 3 HF](https://huggingface.co/facebook/sam3), [SAM 3 transformers docs](https://huggingface.co/docs/transformers/model_doc/sam3), [SAM 3 paper](https://arxiv.org/pdf/2511.16719), [SAM 2 repo](https://github.com/facebookresearch/sam2), [mlx-sam](https://pypi.org/project/mlx-sam/0.2.0/), [Grounding DINO tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny), [MM-Grounding-DINO docs](https://huggingface.co/docs/transformers/en/model_doc/mm-grounding-dino), [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble), [YOLO-World](https://github.com/AILab-CVC/YOLO-World), [Florence-2](https://huggingface.co/microsoft/Florence-2-large), [Cityscapes licence](https://www.cityscapes-dataset.com/license/), [Mapillary 2018 post](https://blog.mapillary.com/update/2018/07/30/mapillary-vistas-dataset-extension.html), [TechCrunch 2017](https://techcrunch.com/2017/05/03/mapillary-open-sources-25k-street-level-images-to-train-automotive-ai-systems).
Lanes and maps: [CLRerNet](https://github.com/hirotomusiker/CLRerNet), [CLRNet](https://github.com/Turoad/CLRNet), [UFLDv2](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2), [MapTR](https://github.com/hustvl/MapTR), [MapTracker](https://github.com/woodfrog/maptracker), [PredMapNet](https://arxiv.org/html/2602.16669), [CeyMo and TRoM](https://www.arxiv.org/pdf/2110.11867).
Detection, 3D, tracking: [RF-DETR](https://github.com/roboflow/rf-detr), [D-FINE](https://github.com/Peterande/D-FINE), [RT-DETR](https://github.com/lyuwenyu/RT-DETR), [DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2), [Ultralytics](https://github.com/ultralytics/ultralytics), [YOLO26 paper](https://arxiv.org/html/2509.25164v2), [Omni3D / Cube R-CNN](https://github.com/facebookresearch/omni3d), [WildDet3D blog](https://allenai.org/blog/wilddet3d), [WildDet3D repo](https://github.com/allenai/WildDet3D), [StreamPETR](https://github.com/exiawsh/StreamPETR), [Sparse4D](https://github.com/HorizonRobotics/Sparse4D), [trackers](https://github.com/roboflow/trackers), [ByteTrack](https://github.com/ifzhang/ByteTrack), [BoxMOT](https://github.com/mikel-brostrom/boxmot).
Vehicle ID and datasets: [SigLIP 2 paper](https://arxiv.org/html/2502.14786v1), [Stanford Cars ViT](https://huggingface.co/therealcyberlord/stanford-car-vit-patch16), [TwinCar ConvNeXt](https://huggingface.co/cherky15/twincars_convnext), [CompCars](https://mmlab.ie.cuhk.edu.hk/datasets/comp_cars/), [TransReID](https://github.com/damo-cv/TransReID), [Argoverse](https://www.argoverse.org/about.html), [Waymo licence](https://waymo.com/open/licensing), [nuScenes Revisited](https://arxiv.org/html/2512.02448).
