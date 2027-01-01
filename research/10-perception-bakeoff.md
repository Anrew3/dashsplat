# 10: Perception bake-off on hf5min (segmentation, vehicles and tracking, vehicle identity, lane paint) and the vehicle catalogue

Run 2026-11-25 on the Apple-silicon Mac (MPS, torch 2.15, transformers 5.24), following the test plan in research/07 section 7 and the vehicle-model notes in research/09. Everything here was measured on one drive: [cfahlgren1/tesla-fsd-drive-5min](https://huggingface.co/datasets/cfahlgren1/tesla-fsd-drive-5min) (CC BY 4.0), t = 20-40 s. The user's private HW3 footage was not used.

**How weak the evaluation is.** There is no pixel ground truth. I read 20 frames (10 front at t = 20, 22 ... 38 s, plus 2 each from the left pillar, right pillar, left repeater, right repeater and rear camera) on a 724x469 grid with a 100 px overlay and drew boxes by eye: 33 vehicle, 23 pole, 15 sign and 15 traffic-light boxes (`pipeline/lite/bakeoff/boxlabels.py`). Boxes are good to about 6 px, small and far objects are only partly labelled, traffic lights far away are drawn as one strip, and the labeller (one reader, no second opinion) saw the model overlays only after labelling. Segmentation is scored as the share of a box's pixels given the right class, which is kind to fat objects and harsh to thin poles. Counts are small (15 to 33 boxes per class), so differences of one or two boxes mean nothing. Tracking has no ground-truth tracks at all; the numbers below are proxies and are labelled as such. Treat every result as "worth a real test", not as an accuracy figure.

Resources: the host was at `WARN` (swap 86-94 %) the whole time, so every job ran alone, `nice -n 10`, `OMP_NUM_THREADS=2`, one model resident. Speeds are therefore pessimistic and noisy (one run of RF-DETR gave 0.09 s per frame, another 0.26 s). New weights downloaded: about 2.2-2.7 GB (EoMT-L 1.2 GB, Mask2Former Swin-L 0.83 GB, RF-DETR-Seg Small 129 MB, SigLIP 2 base); disk stayed above 36 GB free. Extra Python packages went into a separate venv (`~/orca/dashsplat-work/venvs/b2`: rfdetr 1.12.1, trackers 2.7.0, supervision 0.32.2), not the shared one, because `rfdetr` pulls `opencv-python`, which would replace the headless build. Processes were all one-shot; none left running.

## 0. Licence gate (read on the official page, 2026-11-25)

| Model | Code / weights / training data | Verdict |
|---|---|---|
| SegFormer-B2 Cityscapes (current) | NVIDIA SegFormer licence, card "other"; Cityscapes data non-commercial | Unchanged default |
| EoMT-L Cityscapes (`tue-mps/cityscapes_semantic_eomt_large_1024`) | Card MIT, code MIT, DINOv2 backbone Apache-2.0; Cityscapes data non-commercial | Benchmarked; same data caveat as the default |
| Mask2Former Swin-L Vistas (`facebook/mask2former-swin-large-mapillary-vistas-semantic`) | Card "license: other", no authors' card; code MIT; **Vistas terms not readable** (mapillary.com returned no licence text to the fetch; research/07 1.3 lists conflicting secondary sources) | **Eval only.** Never a default, never shipped |
| RF-DETR-Seg Small | Repo README: Apache-2.0 for N/S/M/L detection and all Seg sizes; Atto/Femto/Pico/XL/2XL detection are the Roboflow Platform Model Licence (not used). Trained on COCO (annotations CC BY 4.0). Whether pretraining touched Objects365 (research-only terms) not verified | Usable; flag the Objects365 question before shipping weights |
| roboflow/trackers, supervision | Apache-2.0, MIT (package metadata) | Usable |
| SigLIP 2 base | Apache-2.0, WebLI | Usable (already listed) |

Skipped as AGPL/GPL or non-commercial: Ultralytics YOLO, BoxMOT, YOLO-World, DEIMv2 (non-standard licence, DINOv3). All rows are in `THIRD_PARTY.md`.

## 1. Segmentation (bake-off A)

Preview: `pipeline/lite/report/bakeoff-seg.jpg` (frame with labels, SegFormer, EoMT, Vistas, six frames; Vistas colours: cyan = curb, white = lane paint, orange = sign, yellow = pole, red = light). Input 1024x664 for SegFormer and Mask2Former; EoMT uses its own processor (shortest edge 1024, wide images split into two square tiles).

Box hit rate (box counts as hit when the right class covers at least 50 % of a vehicle box or 25 % of a pole, sign or light box), and in brackets the mean covered fraction:

| | vehicle (33) | pole (23) | sign (15) | light (15) | pixels of these classes outside every box, per frame | s per frame (MPS, loaded host) | MPS memory |
|---|---|---|---|---|---|---|---|
| SegFormer-B2 (default) | 0.97 (0.86) | 0.74 (0.37) | 0.93 (0.71) | 0.60 (0.48) | 6634 | 0.32 | 2.5 GB |
| EoMT-L Cityscapes | 1.00 (0.85) | 0.83 (0.38) | 0.80 (0.52) | 0.60 (0.43) | 4420 | 8.6 | 6.6 GB |
| Mask2Former Swin-L Vistas | 0.94 (0.82) | 0.91 (0.62) | 0.87 (0.68) | 0.53 (0.44) | 2090 | 0.28 | 2.8 GB |

The "outside every box" column mixes real unlabelled objects with false alarms; only compare models to each other.

- **EoMT-L is not worth it.** It is 27 times slower than SegFormer on MPS (it runs a ViT-L on two 1024x1024 tiles), uses 2.7 times the memory, and is no better on poles, worse on signs. Decision rule from research/07 (at least +10 IoU points on pole or sign at under 3 s) fails on both counts. Wired as `--seg-model eomt` for completeness; not recommended.
- **Mask2Former Vistas is better on thin things**: poles 0.91 against 0.74 hit rate and mean covered fraction 0.62 against 0.37, about a third of the stray pixels, same speed (0.28 s). It also gives classes Cityscapes lacks: 65 in all, with curb, lane marking (general and crosswalk), street light, utility pole, sign frame, fire hydrant, manhole and sign back (class list in `pipeline/lite/bakeoff/seg.py`). That would pass the decision rule, but **the licence blocks it**, so it is wired as eval only (`--seg-model m2f_vistas`, which also writes `masks/paint/<cam>/<n>.png`). It looks worse on traffic lights (0.53) and in the preview it paints some of the road as paint on the left-pillar frame (#10, the arrow region).
- Downstream check: perceive's flat-ground depth fit residual on the front camera (median over 8 frames, 3 for EoMT): SegFormer 0.0155, Vistas 0.0154, EoMT 0.0147. The depth stage does not care which head is used, so the gain would show up in objects and voxels, which I did not rerun.

**Result: default unchanged (SegFormer-B2).** `--seg-model` exists in `pipeline/lite/perceive.py` (heads in `pipeline/lite/segmodels.py`, mapped to Cityscapes ids so nothing downstream changes). The default path is untouched (existing lite and semantics tests pass: 35 passed, 2 skipped). To get Vistas' benefit legitimately you need Vistas-class labels from a source whose terms allow it, or your own fine-tune on self-labelled frames (research/09 section on training data).

Full tier: Mask2Former Swin-L Cityscapes panoptic stays as recorded in `pipeline/cuda`; nothing here argues for a change, and the Vistas model is as blocked on the GPU as on the Mac.

## 2. Vehicles and tracking (bake-off B)

Preview: `pipeline/lite/report/bakeoff-vehicles.jpg` (top: mask components in blue, RF-DETR-Seg in green, labels in yellow).

**Detection**, 33 labelled vehicle boxes, match at IoU >= 0.3 on the 724x469 grid:

| | recall | detections on the 20 frames | boxes 12-25 px high | boxes >= 25 px high |
|---|---|---|---|---|
| mask components of SegFormer classes 13-18 (what our tracker detects from) | 0.73 (24/33) | 149 | 8/12 | 16/21 |
| RF-DETR-Seg Small, score >= 0.4, 1448 px wide | **0.88 (29/33)** | 86 | 10/12 | 19/21 |

Mask components fuse neighbouring cars and spray into one blob (see the preview) and include people and bikes; RF-DETR-Seg splits them. RF-DETR-Seg runs on MPS (it picks the device itself) at 0.09 s per frame on a quiet moment and 0.26 s under load, 0.4 GB resident.

**Tracking, proxy only**: front camera, t = 20-32.5 s at 4 fps (51 frames). No ground-truth tracks exist, so the numbers are how many ids each tracker handed out to vehicles, and how often the id of the largest vehicle changed (the Budget truck is the largest throughout, so this should be 0).

| | distinct vehicle ids | id changes of the largest vehicle | tracker time per frame |
|---|---|---|---|
| current: IoU between consecutive frames on SegFormer components (`perceive.instances`) | 110 | 0 | (inside the 0.74 s perceive step) |
| RF-DETR-Seg + ByteTrack | 9 | 0 | 8 ms |
| RF-DETR-Seg + BoT-SORT (motion only, no ReID encoder) | 8 | 0 | 27 ms |

The current tracker gives a new id whenever a blob splits, merges or flickers: 110 ids for what is some 10 to 15 cars. The big-truck proxy cannot tell the trackers apart, so there is **no measured ID-switch comparison**; ByteTrack and BoT-SORT also differ by one id, which is noise. HOTA/IDF1 against hand tracks (research/07's plan) was not done.

**In our 3D tracker** (`python -m pipeline.semantics.vehicles --detector rfdetr`, the box fit, depth lift and BEV Kalman tracking are unchanged; only the 2D instances differ), front camera t = 20-40 s, 306 views: detections 1049 -> 822, raw tracks 71 -> 43, kept tracks 38 -> 20 (30 cars, 5 trucks, 3 people -> 16 cars, 4 trucks; RF-DETR mode keeps vehicles only), detect time 15 s -> 55 s for the 306 views. There is no truth objects file for this drive, so I cannot say the 20 are right, only that they come from cleaner detections (recall above) and are fewer. Not made the default: that wants a truth-scored run and the Objects365 question in section 0. It stays the 3D tracker rather than image-space ByteTrack on purpose: depth and poses already give a better association space than pixels.

Not done: SAM 2.1 / SAM 3 prompting (full tier), the fisheye variant, moving-versus-parked classification rate, McByte/OC-SORT.

## 3. Vehicle type, colour, make (bake-off C)

Preview: bottom of `bakeoff-vehicles.jpg`. RF-DETR-Seg + ByteTrack on the front camera, t = 20-40 s at 3 fps gave 12 tracks; the best crop per track is the largest unclipped box times capped Laplacian variance. I judged each crop by eye (12 vehicles, one drive).

- **Body type** with SigLIP 2 base zero-shot (10 classes: sedan, hatchback, SUV, pickup truck, van, minivan, box truck, bus, motorcycle, station wagon): top-1 looked right on 8 or 9 of 12 (box truck 0.98 and pickup 0.99 are clear; three small, blurry rear views of dark cars are doubtful, e.g. "minivan" 0.63 for what looks like a dark crossover). Cost 0.12 s per crop for three prompt sets on MPS.
- **Make** with an 18-make list: top probability 0.07-0.10 on every crop, where chance is 0.056. **Unusable**; do not ship make.
- **Colour**: Lab of the lower 70 % of the mask, 15 % highlights and 15 % shadows dropped, corrected by the colour cast of the road ahead (this footage has a green-teal cast: raw Lab named most cars "black"), then named: right on 9 of 12 (misses: a black car named blue, an olive-grey pickup named black; the white-and-blue truck is ambiguous). SigLIP 2 colour prompt: 8 of 12 (green for two grey cars, black for a dark grey one). The Lab rule was tuned by looking at these same 12 crops, so its 9/12 is optimistic. Use Lab with the cast correction for the repaint colour and keep SigLIP's colour as a second opinion only.
- Not run: SigLIP 2 So400m (4.5 GB would eat the weights budget), Apple Vision on the same crops, best-crop versus vote averaging, the 570-crop set from research/06.

Wiring: no code changed for this one; the numbers say the existing SigLIP 2 type check is reasonable and that make should stay out. The cast-corrected Lab colour is in `pipeline/lite/bakeoff/vid.py` (`road_cast`, `lab_name`) for whoever replaces `vehicles.colour_name`.

## 4. Lane paint (bake-off D, image level only)

Preview: `pipeline/lite/report/bakeoff-lanes.jpg` (frame, classical paint in yellow, Vistas lane-marking in cyan). The research/07 metric (F1 of lane lines against a hand-annotated atlas, 15 cm) was not possible: no lane truth exists for this drive and the lane extractor works on the top-down atlas, not on photos. Instead, on 10 front frames inside the road region: 63 % of Vistas paint pixels lie within 3 px of the classical white top-hat / yellow HSV paint, and 68 % of the classical paint is found by Vistas.

By eye: Vistas gives continuous solid lines and finds faint far dashes the top-hat misses, and does not fire on car bodies or kerb edges. It also draws dashed lines as continuous strokes and fills arrows and stop-bar areas as blobs, which would break the dashed-versus-solid classification in `pipeline/semantics/lanes.py`. The classical test gives crisp dashes but also fires on road edges, car undersides and wet patches. They are complementary: Vistas as a gate on the classical mask is the sensible combination. Since Vistas is eval-only (section 0), nothing is wired into the lane extractor; `--seg-model m2f_vistas` writes `masks/paint/` so the combination can be tried on the Mac.

## 5. Vehicle catalogue (research/09)

`viewer/public/models/vehicles/manifest.json` records every source with licence and status. `viewer/src/render/vehicleCatalog.ts` loads the entries with status `downloaded`, orients each (declared up and forward axes), and picks, per tracked vehicle, the model of its body type whose length : width : height fits the measured box within 15 % after one uniform scale (research/09: no non-uniform wheel scaling). `Vehicle` in `viewer/src/render/vehicles.ts` uses the pick, repaints its paint materials with the observed colour (named or from the scan, as before) and glass with the dark glass material; with no pick it falls back to the existing Model 3 or procedural body, so an empty catalogue changes nothing. Type-checked with `tsc --noEmit`; the orientation and the pick rule were run in bun on the real file (forward +x, glass over the cab end, sits on z = 0, picks only a squat box); it was not looked at in a browser.

What could be downloaded and verified:

| Entry | Licence | Status |
|---|---|---|
| Cesium Milk Truck (Khronos glTF-Sample-Assets), 370 KB | CC BY 4.0, "(c) 2017, Cesium", README legal text read | **downloaded**; a stylised 4.9 m box truck, so it is rarely picked |
| Khronos CarConcept | CC BY 4.0 | rejected: 11.8 MB, concept sports car |
| Khronos ToyCar | not read | rejected: 5.4 MB, a toy |
| Kenney Car Kit | CC0 (official page) | candidate, **not downloaded**: kenney.nl answers automated requests with 403 and its terms page was unreadable. Needs a manual browser download; it is low-poly |
| CARLA vehicles | CC BY (version not stated), Unreal-native | candidate: needs an export step, has the pickup, bus and vans |
| Sketchfab CC0/CC BY | per model | candidate: Download API needs a login |

**The short curated list (up to 12) is therefore one model, not twelve.** I could not find sources that are both licence-verified and legitimately automatable for sedans, SUVs, pickups, vans and buses. The next step is manual: pick 2-3 CC0/CC BY models per body type in a browser (Kenney, Sketchfab), run them through a `prepare-car.ts`-style cleanup (rear-axle origin, wheel nodes, material names), add them to the manifest with author, URL and licence, and add the credit to `THIRD_PARTY.md`.

## 6. What changed in the repo

- `pipeline/lite/perceive.py --seg-model {segformer,eomt,m2f_vistas}` (default `segformer`, byte-identical path), `pipeline/lite/segmodels.py`.
- `pipeline/semantics/vehicles.py --detector {mask,rfdetr} [--rfdetr-size] [--det-conf]` (default `mask`).
- `pipeline/lite/bakeoff/` (labels, `seg.py`, `score_seg.py`, `veh.py`, `vid.py`, `paint.py`, `vsheet.py`): rerun with `venvs/b2/bin/python -m pipeline.lite.bakeoff.<name>`; frames and outputs live under `$RS/b2/` (not in git).
- Viewer: `vehicleCatalog.ts`, hook in `vehicles.ts` and `main.ts`, manifest and one GLB.
- Previews: `pipeline/lite/report/bakeoff-seg.jpg`, `-vehicles.jpg`, `-lanes.jpg` (each under 400 KB).

## 7. Recommendations

1. Keep SegFormer-B2 as the default. Do not adopt EoMT-L.
2. If Vistas-class labels matter (poles, curbs, paint), resolve the Mapillary terms or fine-tune on self-labelled frames; until then the Vistas model is for looking at, not for shipping.
3. Move vehicle detection to RF-DETR-Seg Small after one truth-scored run of `vehicles.py` (needs a truth objects file for a drive) and an answer on its pretraining data.
4. Use the cast-corrected Lab colour for repaint; drop make recognition.
5. Source real body-type models by hand (section 5).
