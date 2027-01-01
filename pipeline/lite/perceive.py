#!/usr/bin/env python3
"""Lite perception: semantic masks + metric z-depth for keyframes, with two small models on MPS.

    OMP_NUM_THREADS=2 nice -n 10 python -m pipeline.lite.perceive --root $RS --t0 0 --t1 60 [--side-every 2]
    python -m pipeline.lite.perceive --root $RS --preview out.png --preview-t 30     # contact sheet only

Models (pinned revisions, downloaded once into the Hugging Face cache):
  semantic  nvidia/segformer-b2-finetuned-cityscapes-1024-1024 @ d633b207  (Cityscapes train ids 0-18 directly)
  depth     depth-anything/Depth-Anything-V2-Small-hf @ 5426e4f0         (relative, affine-invariant disparity)

Writes, on the 724x469 grid every other stage uses (pixel centre uv = ((j+0.5)*W/724, (i+0.5)*H/469)):
  masks/semantic/<cam>/<n:06d>.png   uint8 train id, 255 outside the calibration mask (N1)
  masks/sky|road/<cam>/<n:06d>.png   uint8 255 = sky / road
  masks/dyn/<cam>/<n:06d>.png        uint16 instance id (connected components of classes 11-18, ids tracked
                                     between consecutive keyframes of a camera by IoU), + <n>.json
                                     [{id, label, class, score, area, bbox [x0,y0,x1,y1], moving, speed_mps}]
  depth/<cam>/<n:06d>.npy            float16 z-depth (m), 0 = invalid (sky, outside mask, depth edges, > 150 m)
  depth/<cam>/index.json             per frame: fit a, b, road pixels used, flat-ground residual

Metric depth: Depth Anything V2 predicts disparity up to an unknown scale and shift, d = a / D + b. For each frame
we know where the road should be: the rig (calib/rig.json, approximate, pipeline/lite/rig_prior.py) puts every
camera at a known height over the ego ground plane (poses/ego.npz). Rays through pixels labelled road (class 0;
sidewalk and terrain added when fewer than 1500 road pixels) are intersected with that plane at 2-45 m to get the
flat-ground distance D_g; a and b are fitted robustly (Huber IRLS) to d = a / D_g + b. D is the range along the ray
or the z-depth, chosen per lens by the lower flat-ground residual on t = 20-35 s keyframes (DISP_MODE), then
converted to z-depth. The rear fisheye is fitted within 45 deg of its axis and kept within 60 deg. Frames with too little visible ground reuse the camera's last fit.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common import rig as crig  # noqa: E402
from pipeline.lite.common import GRID, atomic_imwrite, atomic_save_npy, atomic_write_json, save_small_png  # noqa: E402

SEG_REPO, SEG_REV = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024", "d633b2072669ca68d8f8e309de9b52bfdbf6bf72"
DEP_REPO, DEP_REV = "depth-anything/Depth-Anything-V2-Small-hf", "5426e4f0f36572d16453bbda7a8389317b1bef99"
LICENCES = {
    SEG_REPO: "NVIDIA Source Code License for SegFormer (non-commercial / research use only); trained on "
              "Cityscapes (non-commercial dataset terms)",
    DEP_REPO: "Apache-2.0 (Depth-Anything-V2-Small only; Base/Large/Giant are CC BY-NC 4.0)",
}
CAMS = ["front", "back", "left_pillar", "right_pillar", "left_repeater", "right_repeater"]
SEG_SIZE = (1024, 664)   # (W, H) SegFormer input
DEP_SIZE = (798, 518)    # (W, H) Depth Anything input, multiples of 14
MOVABLE = {11: "person", 12: "rider", 13: "car", 14: "truck", 15: "bus", 17: "motorcycle", 18: "bicycle"}
GROUND = (0,)            # road
GROUND_EXTRA = (1, 9)    # sidewalk, terrain (fallback)
# disparity is fitted against inverse range ("range") or inverse z-depth ("z") per lens (see module doc)
# (measured on 4 keyframes per lens at t = 20-35 s: median flat-ground residual, see README.md)
DISP_MODE = {"front": "range", "back": "z", "left_pillar": "range", "right_pillar": "range",
             "left_repeater": "z", "right_repeater": "range"}
# the 180-degree rear lens: fit only within ~45 deg of the axis, keep depth only within 60 deg (DA V2 on the raw
# fisheye periphery is off by > 50 %)
FIT_RZ = {"back": 0.7}
KEEP_RZ = {"back": 0.5}
MAX_DEPTH = 150.0
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
PALETTE = np.array([(128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156), (190, 153, 153), (153, 153, 153),
                    (250, 170, 30), (220, 220, 0), (107, 142, 35), (152, 251, 152), (70, 130, 180), (220, 20, 60),
                    (255, 0, 0), (0, 0, 142), (0, 0, 70), (0, 60, 100), (0, 80, 100), (0, 0, 230), (119, 11, 32)],
                   np.uint8)


class Models:
    """depth_model: da2-s (default) | depthpro2-s | depthpro2-b (Apple Depth Pro 2, RESEARCH-ONLY licence, pinhole lenses;
    the wide rear lens keeps da2-s). native / tile: Mask2Former Vistas on the native frame (pipeline/lite/native.py)."""

    def __init__(self, device=None, seg_model="m2f_vistas", native=False, tile=0, depth_model="da2-s", depth_width=0,
                 depth_only=False, half=False):
        import torch
        from transformers import AutoModelForDepthEstimation, SegformerForSemanticSegmentation
        self.torch = torch
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else  # GPU tier (pipeline/build --tier full)
                                           "mps" if torch.backends.mps.is_available() else "cpu"))
        self.alt, self.paint, self.native, self.tile = None, None, native, tile
        self.depth_model, self.dp2 = depth_model, None
        self.depth_width = depth_width or (1288 if depth_model.startswith("depthpro2") else DEP_SIZE[0])
        if depth_only:
            self.seg = None
        elif native:
            if seg_model != "m2f_vistas":
                raise SystemExit("--native / --tile need --seg-model m2f_vistas")
            from pipeline.lite import native as nat, segmodels
            self.m2f = nat.M2F(self.dev, half=half and self.dev.type in ("mps", "cuda"))
            self.lut = np.full(256, 3, np.uint8)
            self.paint_lut = np.zeros(256, bool)
            for k, v in self.m2f.id2label.items():
                c = segmodels.VISTAS_TO_CITY.get(v, 3)
                self.lut[k] = 3 if c == 255 else c
                self.paint_lut[k] = v in segmodels.VISTAS_PAINT
            LICENCES[nat.M2F_REPO] = "EVAL ONLY: card 'license: other'; Mapillary Vistas terms unresolved"
        elif seg_model == "segformer":
            self.seg = SegformerForSemanticSegmentation.from_pretrained(SEG_REPO, revision=SEG_REV).to(self.dev).eval()
        else:   # see pipeline/lite/segmodels.py and research/10-perception-bakeoff.md (not the default on purpose)
            from pipeline.lite import segmodels
            self.alt, repo, note = segmodels.load(seg_model, self.dev)
            LICENCES[repo] = note
        # DA2-S is always loaded: the default depth, and the fallback for the rear fisheye under Depth Pro 2
        self.dep = AutoModelForDepthEstimation.from_pretrained(DEP_REPO, revision=DEP_REV).to(self.dev).eval()
        if depth_model.startswith("depthpro2"):
            from pipeline.lite import native as nat
            self.dp2 = nat.DepthPro2Wrap(depth_model, self.dev)
            LICENCES[nat.DP2_REPOS[depth_model]] = nat.DP2_LICENCE

    def _tensor(self, rgb, size):
        import cv2
        x = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        x = (x - MEAN) / STD
        return self.torch.from_numpy(x.transpose(2, 0, 1)[None]).to(self.dev)

    def segment(self, rgb):
        """-> (labels uint8 on GRID, prob float32 on GRID)"""
        torch = self.torch
        F = torch.nn.functional
        W, H = GRID
        with torch.inference_mode():
            if self.native:   # Vistas at native resolution: tiled (self.tile > 0) or one pass at 1448 px wide
                from pipeline.lite import native as nat
                raw = self.m2f.tiled(rgb, tile=self.tile)[1] if self.tile else self.m2f.single(rgb, (1448, 938))
                lab, self.paint = nat.raw_to_grid(raw, self.lut, self.paint_lut, GRID)
                if self.dev.type == "mps":
                    torch.mps.empty_cache()
                return lab, np.ones((H, W), np.float32)
            if self.alt is not None:   # other heads give labels only: confidence is a constant 1
                import cv2
                small = cv2.resize(rgb, SEG_SIZE, interpolation=cv2.INTER_AREA)
                lab, paint = self.alt(small)
                lab = cv2.resize(lab, (W, H), interpolation=cv2.INTER_NEAREST)
                self.paint = None if paint is None else cv2.resize(paint.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                return lab, np.ones((H, W), np.float32)
            lg = self.seg(pixel_values=self._tensor(rgb, SEG_SIZE)).logits
            lg = F.interpolate(lg, size=(H, W), mode="bilinear", align_corners=False)
            prob, lab = lg.softmax(1)[0].max(0)
            return lab.byte().cpu().numpy(), prob.float().cpu().numpy()

    def depth(self, rgb, cam=None):
        """-> disparity on GRID (arbitrary affine for DA2; 1 / z-depth in 1/m for Depth Pro 2), and the mode override
        ('z' for Depth Pro 2: it predicts z along the optical axis) or None"""
        torch = self.torch
        F = torch.nn.functional
        W, H = GRID
        with torch.inference_mode():
            if self.dp2 is not None and cam is not None and 2 * np.arctan(cam.width / 2 / cam.params[0]) < np.radians(110):
                import cv2
                z = self.dp2.z(rgb, cam.params[0] * rgb.shape[1] / cam.width, self.depth_width)
                disp = np.where(np.isfinite(z) & (z > 0.5), 1.0 / np.maximum(z, 0.5), 0.0).astype(np.float32)
                return cv2.resize(disp, GRID, interpolation=cv2.INTER_AREA), "z"
            size = DEP_SIZE if (self.dp2 is not None or self.depth_width == DEP_SIZE[0]) else (self.depth_width // 14 * 14,
                                                                     int(round(self.depth_width * 518 / 798 / 14)) * 14)
            d = self.dep(pixel_values=self._tensor(rgb, size)).predicted_depth
            d = F.interpolate(d[:, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
            return d.float().cpu().numpy(), None

    def __call__(self, rgb, cam=None):
        """rgb uint8 (H,W,3) native image -> (labels uint8 on GRID, class prob float32 on GRID, disparity on GRID)."""
        lab, prob = self.segment(rgb)
        return lab, prob, self.depth(rgb, cam)[0]


class CamGeom:
    """Rays on the output grid and their flat-ground range for one camera."""

    def __init__(self, cam):
        import cv2
        W, H = GRID
        self.cam = cam
        j, i = np.meshgrid((np.arange(W) + 0.5) * cam.width / W, (np.arange(H) + 0.5) * cam.height / H)
        r = cam.unproject(np.stack([j, i], -1))
        self.valid = np.all(np.isfinite(r), -1) & (np.nan_to_num(r[..., 2]) > np.cos(np.radians(88)))
        self.ray = np.nan_to_num(r)
        self.rz = np.where(self.valid, self.ray[..., 2], 1.0)
        self.wm = (cv2.resize(cam.mask.astype(np.float32), GRID, interpolation=cv2.INTER_AREA) >= 0.5) & self.valid

    def ground_range(self, n_ego, h):
        """Range along each ray to the plane n_ego . X + h = 0 (NaN if not hit in front)."""
        R, p = self.cam.T_ego_cam[:3, :3], self.cam.T_ego_cam[:3, 3]
        den = self.ray @ (R.T @ n_ego)
        lam = -(n_ego @ p + h) / np.where(abs(den) > 1e-6, den, np.nan)
        return np.where(self.valid & (lam > 0), lam, np.nan)


def fit_affine(w, d, iters=6):
    """Robust d = a w + b (Huber IRLS). Returns a, b, robust residual scale."""
    A = np.stack([w, np.ones_like(w)], 1)
    wt = np.ones_like(w)
    a = b = s = None
    for _ in range(iters):
        sw = np.sqrt(wt)
        a, b = np.linalg.lstsq(A * sw[:, None], d * sw, rcond=None)[0]
        r = d - (a * w + b)
        s = 1.4826 * np.median(abs(r)) + 1e-9
        k = 1.345 * s
        wt = np.where(abs(r) <= k, 1.0, k / abs(r))
    return float(a), float(b), float(s)


def edges(z, rel=0.08):
    import cv2
    k = np.ones((3, 3), np.uint8)
    mx, mn = cv2.dilate(z, k), cv2.erode(z, k)
    return (mx - mn) > rel * np.maximum(z, 1e-3) * 2


def metric_depth(geom, disp, labels, n_ego, h, mode, last=None, fit_rz=0.0, keep_rz=0.0):
    """Fit disparity to flat-ground distance on ground pixels; return z-depth (0 invalid) and fit info."""
    rng_g = geom.ground_range(n_ego, h)
    D_g = rng_g if mode == "range" else rng_g * geom.rz
    ok_g = geom.wm & np.isfinite(rng_g) & (rng_g > 2) & (rng_g < 45) & (geom.rz > fit_rz)
    sel = ok_g & np.isin(labels, GROUND)
    used = "road"
    if sel.sum() < 1500:
        sel = ok_g & np.isin(labels, GROUND + GROUND_EXTRA)
        used = "ground"
    info = dict(px=int(sel.sum()), used=used, mode=mode)
    if sel.sum() >= 400:
        a, b, s = fit_affine(1.0 / D_g[sel], disp[sel])
        if a <= 0:
            a = None
    else:
        a = None
    if a is None:
        if last is None:
            return None, dict(info, fit="none")
        a, b, s = last
        info["fit"] = "reused"
    else:
        info["fit"] = "frame"
    q = (disp - b) / a
    D = np.where(q > 1.0 / MAX_DEPTH, 1.0 / np.maximum(q, 1e-9), 0.0)
    z = D * geom.rz if mode == "range" else D
    z = np.where(geom.wm & (labels != 10) & (z <= MAX_DEPTH) & (geom.rz > keep_rz), z, 0.0).astype(np.float32)
    z[edges(z)] = 0
    # flat-ground residual on the ground pixels within 3-30 m (|z - z_ground| / z_ground)
    zg = rng_g * geom.rz
    chk = sel & (zg > 3) & (zg < 30) & (z > 0)
    if chk.sum():
        rel = np.abs(z[chk] - zg[chk]) / zg[chk]
        info.update(resid_med=round(float(np.median(rel)), 4), resid_p90=round(float(np.percentile(rel, 90)), 4))
    info.update(a=round(a, 5), b=round(b, 5), s=round(s, 5))
    return z, dict(info, _ab=(a, b, s))


def instances(labels, prob, wm, prev, state):
    import cv2
    ids = np.zeros(labels.shape, np.uint16)
    cur = []
    for lab, name in MOVABLE.items():
        m = ((labels == lab) & wm).astype(np.uint8)
        if not m.any():
            continue
        n, cc, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for k in range(1, n):
            if st[k, cv2.CC_STAT_AREA] < 20:
                continue
            mask = cc == k
            cur.append(dict(mask=mask, label=lab, score=float(prob[mask].mean())))
    pairs = []
    for i, c in enumerate(cur):
        for j, p in enumerate(prev):
            if (c["label"] in (11, 12)) != (p["label"] in (11, 12)):
                continue
            inter = np.logical_and(c["mask"], p["mask"]).sum()
            if inter:
                iou = inter / np.logical_or(c["mask"], p["mask"]).sum()
                if iou > 0.15:
                    pairs.append((iou, i, j))
    pairs.sort(reverse=True)
    match, ui, uj = {}, set(), set()
    for _, i, j in pairs:
        if i not in ui and j not in uj:
            match[i] = j
            ui.add(i)
            uj.add(j)
    info = []
    for i, c in enumerate(cur):
        c["id"] = prev[match[i]]["id"] if i in match else state["next_id"]
        if i not in match:
            state["next_id"] += 1
        ids[c["mask"]] = c["id"]
        ys, xs = np.nonzero(c["mask"])
        info.append(dict(id=int(c["id"]), label=int(c["label"]), **{"class": MOVABLE[c["label"]]},
                         score=round(c["score"], 3), area=int(c["mask"].sum()),
                         bbox=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                         moving=None, speed_mps=None))
    return ids, info, cur


def select(root, cams, t0, t1, side_every, front_every=1):
    kf = json.loads((root / "depth/keyframes.json").read_text())["frames"]
    out = {}
    for c in cams:
        rows = [e for e in kf[c] if (t0 is None or e.get("t_key", e["t"]) >= t0)
                and (t1 is None or e.get("t_key", e["t"]) <= t1)]
        if c != "front" and side_every > 1:
            rows = rows[::side_every]
        if c == "front" and front_every > 1:
            rows = rows[::front_every]
        out[c] = rows
    return out


def load_rgb(root, cam, n):
    import cv2
    return cv2.imread(str(root / "data/drive/frames" / cam / f"{n:06d}.jpg"))[..., ::-1].copy()


def run(root, cams, t0, t1, side_every=1, overwrite=False, limit=None, log=print, seg_model="m2f_vistas", front_every=1,
        native=False, tile=0, depth_model="da2-s", depth_width=0, depth_only=False, half=False, pipeline=True, batch=1):
    """pipeline (default): the next keyframe's JPEG is decoded and the previous keyframe's CPU work (raw -> grid,
    metric depth fit, instance tracking, PNG / npy writes) runs on two helper threads while the GPU runs the
    networks; the order of every per-camera step is unchanged, so the outputs are identical to pipeline=False
    (docs/PERFORMANCE.md M10, bitwise parity)."""
    from concurrent.futures import ThreadPoolExecutor
    root = Path(root)
    rig = crig.load_rig(root / "calib/rig.json")
    traj = crig.Trajectory(root / "poses/ego.npz")
    frames = select(root, cams, t0, t1, side_every, front_every)
    M = Models(seg_model=seg_model, native=native, tile=tile, depth_model=depth_model, depth_width=depth_width,
               depth_only=depth_only, half=half)
    stats = {}
    import cv2
    io_pool = ThreadPoolExecutor(1) if pipeline else None     # JPEG decode of the next keyframe
    post_pool = ThreadPoolExecutor(1) if pipeline else None   # CPU post-processing + writes, strictly in order
    try:
        for cam in cams:
            geom = CamGeom(rig[cam])
            ddir = root / "depth" / cam
            ddir.mkdir(parents=True, exist_ok=True)
            idx_p = ddir / "index.json"
            index = json.loads(idx_p.read_text()) if idx_p.exists() else {}
            state_p = root / "masks/dyn" / cam / "state.json"
            state = json.loads(state_p.read_text()) if state_p.exists() and not overwrite else {"next_id": 1}
            S = dict(prev=[], last=None, done=0, resid=[])
            t_cam = time.time()
            rows = frames[cam][:limit] if limit else frames[cam]
            todo = []
            for e in rows:
                n = e["n"]
                marker = (ddir / f"{n:06d}.npy") if depth_only else (root / "masks/dyn" / cam / f"{n:06d}.json")
                todo.append((e, not overwrite and marker.exists() and str(n) in index))

            def post(e, labels, prob, disp, dmode, raw=None, paint=None, rows=rows, geom=geom, cam=cam, ddir=ddir,
                     idx_p=idx_p, index=index, state=state, state_p=state_p, S=S, t_cam=t_cam):
                n = e["n"]
                if raw is not None:   # native Mask2Former: Vistas raw map -> Cityscapes ids + paint on the grid
                    from pipeline.lite import native as nat
                    labels, paint = nat.raw_to_grid(raw, M.lut, M.paint_lut, GRID)
                if not depth_only:
                    labels = np.where(geom.wm, labels, 255).astype(np.uint8)
                n_ego, h = traj.ground_plane(np.array(e["t"]))
                z, info = metric_depth(geom, disp, labels, np.asarray(n_ego, float), float(h), dmode or DISP_MODE[cam],
                                       S["last"], FIT_RZ.get(cam, 0.0), KEEP_RZ.get(cam, 0.0))
                if z is None:
                    z = np.zeros(labels.shape, np.float32)
                else:
                    S["last"] = info.pop("_ab")
                if "resid_med" in info:
                    S["resid"].append(info["resid_med"])
                if depth_only:
                    atomic_save_npy(ddir / f"{n:06d}.npy", z.astype(np.float16))
                    index[str(n)] = dict(t=e["t"], **info)
                    S["done"] += 1
                    if S["done"] % 25 == 0:
                        atomic_write_json(idx_p, index)
                        log(f"{cam}: {S['done']}/{len(rows)} {(time.time() - t_cam) / S['done']:.3f} s/frame")
                    return
                ids, inst, S["prev"] = instances(labels, prob, geom.wm, S["prev"], state)
                atomic_imwrite(root / "masks/semantic" / cam / f"{n:06d}.png", labels)
                atomic_imwrite(root / "masks/sky" / cam / f"{n:06d}.png", ((labels == 10) * 255).astype(np.uint8))
                atomic_imwrite(root / "masks/road" / cam / f"{n:06d}.png", ((labels == 0) * 255).astype(np.uint8))
                atomic_imwrite(root / "masks/dyn" / cam / f"{n:06d}.png", ids)
                if paint is not None:   # m2f_vistas (default) only: lane paint mask
                    atomic_imwrite(root / "masks/paint" / cam / f"{n:06d}.png", ((paint & geom.wm) * 255).astype(np.uint8))
                atomic_save_npy(ddir / f"{n:06d}.npy", z.astype(np.float16))
                index[str(n)] = dict(t=e["t"], **info)
                atomic_write_json(root / "masks/dyn" / cam / f"{n:06d}.json", inst)  # last: marks the frame done
                S["done"] += 1
                if S["done"] % 25 == 0:
                    atomic_write_json(idx_p, index)
                    atomic_write_json(state_p, state)
                    log(f"{cam}: {S['done']}/{len(rows)} {(time.time() - t_cam) / S['done']:.3f} s/frame")

            def skip(S=S):
                S["prev"] = []

            pending = []          # post-processing futures (a few in flight: bounded memory)
            # consecutive uncached keyframes of this camera go through Mask2Former `batch` at a time (same size)
            nb = batch if (pipeline and M.native and not M.tile and not depth_only) else 1
            groups = []
            for k, (e, cached) in enumerate(todo):
                if cached:
                    groups.append((True, [k]))
                elif groups and not groups[-1][0] and len(groups[-1][1]) < nb and groups[-1][1][-1] == k - 1:
                    groups[-1][1].append(k)
                else:
                    groups.append((False, [k]))
            work = [g for c, g in groups if not c]
            load = (lambda g: [io_pool.submit(load_rgb, root, cam, todo[k][0]["n"]) for k in g]) if pipeline else None
            nxt, wi = None, 0
            for cached, g in groups:
                if cached:
                    if pipeline:
                        pending.append(post_pool.submit(skip))
                    else:
                        skip()
                    continue
                if pipeline:
                    if nxt is None:
                        nxt = load(g)
                    rgbs = [f.result() for f in nxt]
                    wi += 1
                    nxt = load(work[wi]) if wi < len(work) else None
                else:
                    rgbs = [load_rgb(root, cam, todo[k][0]["n"]) for k in g]
                raws = None
                if nb > 1 or (M.native and not M.tile and pipeline and not depth_only):
                    # native single pass; the grid reduction runs in post()
                    raws = (M.m2f.single_batch(rgbs, (1448, 938)) if len(rgbs) > 1
                            else [M.m2f.single(rgbs[0], (1448, 938))])
                    if M.dev.type == "mps":
                        M.torch.mps.empty_cache()
                for j, k in enumerate(g):
                    e, rgb = todo[k][0], rgbs[j]
                    raw = paint = None
                    if depth_only:   # keep the masks already in <root>/masks (e.g. a symlink to another run), refit depth only
                        labels = cv2.imread(str(root / "masks/semantic" / cam / f"{e['n']:06d}.png"), cv2.IMREAD_GRAYSCALE)
                        prob = None
                    elif raws is not None:
                        raw, labels, prob = raws[j], None, np.ones((GRID[1], GRID[0]), np.float32)
                    else:
                        labels, prob = M.segment(rgb)
                        paint = M.paint
                    disp, dmode = M.depth(rgb, rig[cam])
                    if pipeline:
                        pending.append(post_pool.submit(post, e, labels, prob, disp, dmode, raw, paint))
                        while len(pending) > 2 + nb:
                            pending.pop(0).result()
                    else:
                        post(e, labels, prob, disp, dmode, raw, paint)
            for f in pending:
                f.result()
            atomic_write_json(idx_p, index)
            if not depth_only:
                atomic_write_json(state_p, state)
            dt = time.time() - t_cam
            done, resid = S["done"], S["resid"]
            stats[cam] = dict(frames=done, s_per_frame=round(dt / max(done, 1), 3),
                              resid_med=round(float(np.median(resid)), 4) if resid else None)
            log(f"{cam}: {done} frames, {stats[cam]['s_per_frame']} s/frame, road residual median "
                f"{stats[cam]['resid_med']}")
    finally:
        for p in (io_pool, post_pool):
            if p is not None:
                p.shutdown(wait=True, cancel_futures=True)
    meta_p = root / "depth/lite.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    meta.update(quantity="z-depth (m) along the camera z axis, 0 invalid", grid=list(GRID), seg_fp16=bool(half and native),
                models={SEG_REPO: SEG_REV, DEP_REPO: DEP_REV}, licences=LICENCES, depth_model=depth_model, native=native, tile=tile, disp_mode=DISP_MODE, fit_rz=FIT_RZ, keep_rz=KEEP_RZ,
                last_run=dict(t0=t0, t1=t1, side_every=side_every, stats=stats))
    atomic_write_json(meta_p, meta, indent=1)
    return stats


# ----------------------------------------------------------------------------- validation + preview
def lane_width(root, cam="front", t0=15, t1=40, step=4):
    """Lift bright road-paint pixels with the predicted depth to the ego frame, histogram their lateral offset
    at 6-20 m ahead, return the separation of the nearest strong peaks either side of the car per frame."""
    import cv2
    rig = crig.load_rig(root / "calib/rig.json")
    c = rig[cam]
    geom = CamGeom(c)
    kf = select(root, [cam], t0, t1, 1)[cam][::step]
    out = []
    for e in kf:
        n = e["n"]
        pz, ps = root / "depth" / cam / f"{n:06d}.npy", root / "masks/semantic" / cam / f"{n:06d}.png"
        if not pz.exists() or not ps.exists():
            continue
        z = np.load(pz).astype(np.float32)
        lab = cv2.imread(str(ps), cv2.IMREAD_GRAYSCALE)
        g = cv2.resize(cv2.imread(str(root / "data/drive/frames" / cam / f"{n:06d}.jpg"), cv2.IMREAD_GRAYSCALE),
                       GRID, interpolation=cv2.INTER_AREA).astype(np.float32)
        th = g - cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((1, 15), np.uint8))
        paint = (th > 25) & (lab == 0) & (z > 0)
        X = geom.ray * (z / geom.rz)[..., None]
        Xe = X @ c.T_ego_cam[:3, :3].T + c.T_ego_cam[:3, 3]
        m = paint & (Xe[..., 0] > 6) & (Xe[..., 0] < 20)
        y = Xe[..., 1][m]
        if len(y) < 50:
            continue
        hist, edges_ = np.histogram(y, bins=np.arange(-4, 4.01, 0.1))
        ctr = 0.5 * (edges_[1:] + edges_[:-1])
        L, R = ctr > 0.8, ctr < -0.8
        if hist[L].max() < 10 or hist[R].max() < 10:
            continue
        # nearest strong peak either side (>= 40 % of that side's maximum): the ego lane's own lines
        hl, hr = hist * L, hist * R
        left = ctr[np.nonzero(hl >= 0.4 * hl.max())[0].min()]
        right = ctr[np.nonzero(hr >= 0.4 * hr.max())[0].max()]
        out.append(dict(t=e["t"], left=float(left), right=float(right)))
    w = [o["left"] - o["right"] for o in out]
    return dict(frames=len(out), width_med=round(float(np.median(w)), 3) if w else None,
                width_p25_p75=[round(float(np.percentile(w, q)), 3) for q in (25, 75)] if w else None, per=out)


def preview(root, t, out_png, tile=(362, 234)):
    """6-camera contact sheet: RGB | semantic | depth for the keyframes nearest t."""
    import cv2
    kf = json.loads((root / "depth/keyframes.json").read_text())["frames"]
    rows = []
    for cam in CAMS:
        cands = [e for e in kf.get(cam, []) if (root / "depth" / cam / f"{e['n']:06d}.npy").exists()]
        if not cands:
            continue
        e = min(cands, key=lambda e: abs(e["t"] - t))
        n = e["n"]
        rgb = cv2.resize(cv2.imread(str(root / "data/drive/frames" / cam / f"{n:06d}.jpg")), tile,
                         interpolation=cv2.INTER_AREA)
        lab = cv2.imread(str(root / "masks/semantic" / cam / f"{n:06d}.png"), cv2.IMREAD_GRAYSCALE)
        sem = np.zeros(lab.shape + (3,), np.uint8)
        ok = lab < 19
        sem[ok] = PALETTE[lab[ok]][:, ::-1]
        dyn = cv2.imread(str(root / "masks/dyn" / cam / f"{n:06d}.png"), cv2.IMREAD_UNCHANGED)
        cnt, _ = cv2.findContours((dyn > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(sem, cnt, -1, (255, 255, 255), 1)
        sem = cv2.resize(sem, tile, interpolation=cv2.INTER_NEAREST)
        z = np.load(root / "depth" / cam / f"{n:06d}.npy").astype(np.float32)
        v = np.clip(np.log(np.maximum(z, 1)) / np.log(80), 0, 1)
        dep = cv2.applyColorMap((255 * (1 - v)).astype(np.uint8), cv2.COLORMAP_TURBO)
        dep[z <= 0] = 0
        dep = cv2.resize(dep, tile, interpolation=cv2.INTER_NEAREST)
        cv2.putText(rgb, f"{cam} t={e['t']:.1f}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
        cv2.putText(dep, "z: 1 m (red) .. 80 m (blue)", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        rows.append(np.concatenate([rgb, sem, dep], 1))
    sheet = np.concatenate([np.concatenate(rows[i:i + 2], 1) for i in range(0, len(rows), 2)], 0)
    return save_small_png(sheet, out_png)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--cams", default=",".join(CAMS))
    ap.add_argument("--t0", type=float, default=None)
    ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--side-every", type=int, default=1, help="use every k-th keyframe for non-front cameras")
    ap.add_argument("--limit", type=int, default=None, help="at most this many keyframes per camera")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--seg-model", choices=["segformer", "eomt", "m2f_vistas"], default="m2f_vistas",
                    help="semantic head (default m2f_vistas: Mapillary Vistas classes incl. curb and lane paint, "
                         "NON-COMMERCIAL training data; segformer for the older Cityscapes head; see research/10)")
    ap.add_argument("--front-every", type=int, default=1, help="use every k-th keyframe for the front camera")
    ap.add_argument("--native", action=argparse.BooleanOptionalAction, default=True,
                    help="V11 (default on): Mask2Former Vistas on the native frame in one pass at 1448x938 instead of "
                         "the processor's 384x384 squash, which blurred poles and signs into blobs (pole boundary on "
                         "image edges 0.67 -> 0.91); --no-native restores the old squash (~1 s/frame instead of ~4)")
    ap.add_argument("--tile", type=int, default=0, metavar="PX",
                    help="with --native: 1024 px native tiles, 33 %% overlap, Gaussian blend + thin-class protection "
                         "(~40 s per front frame on MPS; 0 = off)")
    ap.add_argument("--depth-model", choices=["da2-s", "depthpro2-s", "depthpro2-b"], default="da2-s",
                    help="da2-s: Depth Anything V2 Small (default, Apache-2.0); depthpro2-*: Apple Depth Pro 2, metric "
                         "z-depth at --depth-width (RESEARCH-ONLY weights, non-commercial; fisheye keeps da2-s)")
    ap.add_argument("--depth-width", type=int, default=0,
                    help="depth working width in px (default 798 for da2-s, 1288 for Depth Pro 2)")
    ap.add_argument("--depth-only", action="store_true",
                    help="only (re)compute depth; masks/semantic must already exist under --root")
    ap.add_argument("--half", action=argparse.BooleanOptionalAction, default=True,
                    help="PERF (default on): Mask2Former in fp16 on the GPU (MPS / CUDA; CPU stays fp32): 1.8x on MPS, "
                         "labels 99.9 %% identical to fp32, research/10 box hit rates and V11 boundary alignment "
                         "unchanged (docs/PERFORMANCE.md M3)")
    ap.add_argument("--pipeline", action=argparse.BooleanOptionalAction, default=True,
                    help="PERF (default on): decode the next keyframe and post-process / write the previous one on "
                         "helper threads while the GPU runs (byte-identical outputs)")
    ap.add_argument("--batch", type=int, default=2,
                    help="PERF: with --pipeline and the native single pass, Mask2Former frames per forward pass "
                         "(default 2: -13 %% GPU time per frame on MPS, labels identical to 1; 3 is slower and needs ~5.6 GB)")
    ap.add_argument("--preview", type=Path, default=None)
    ap.add_argument("--preview-t", type=float, default=30.0)
    ap.add_argument("--lane-check", action="store_true", help="front lane-width check from predicted depth")
    a = ap.parse_args(argv)
    if a.seg_model != "m2f_vistas" and a.tile == 0:
        a.native = False   # the native path is Mask2Former Vistas only; other heads keep their own resize
    root = a.root.resolve()
    if not a.preview and not a.lane_check:
        run(root, a.cams.split(","), a.t0, a.t1, a.side_every, a.overwrite, a.limit, seg_model=a.seg_model,
            front_every=a.front_every, native=a.native, tile=a.tile, depth_model=a.depth_model,
            depth_width=a.depth_width, depth_only=a.depth_only, half=a.half and a.native, pipeline=a.pipeline, batch=a.batch)
    if a.lane_check:
        r = lane_width(root)
        print(json.dumps({k: v for k, v in r.items() if k != "per"}))
    if a.preview:
        p, kb = preview(root, a.preview_t, a.preview)
        print(f"wrote {p} ({kb:.0f} kB)")


if __name__ == "__main__":
    main()
