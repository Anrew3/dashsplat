"""Native-resolution perception helpers for pipeline/lite/perceive.py (V11, research/11 section D2).

    Mask2Former Vistas   tiled inference on the native frame (1024 px tiles, ~33 % overlap, Gaussian-weighted class
                         probabilities, one downscaled full-frame pass for context, optional max-over-views
                         protection for the thin classes), output at half native resolution
    RF-DETR-Seg          full frame at 1448 px plus native tiles, boxes/masks merged by class-wise NMS
    Depth Pro 2          Apple, metric z-depth at a working width; RESEARCH-ONLY weights (apple-amlr)

Everything is a plain function over numpy images so that the bake-off and the pipeline share it. Torch and the
model libraries are imported lazily.
"""
import sys
from pathlib import Path

import numpy as np

V11_PYLIB = (Path.home() / "orca/dashsplat-work/v11/pylib")   # pip --target dir with depth_pro_2 + timm

M2F_REPO = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
THIN_NAMES = ("Pole", "Utility Pole", "Street Light", "Traffic Light", "Traffic Sign (Front)", "Traffic Sign (Back)",
              "Traffic Sign Frame", "Lane Marking - General", "Lane Marking - Crosswalk", "Curb")
DP2_REPOS = {"depthpro2-s": "apple/DepthPro2-S", "depthpro2-b": "apple/DepthPro2-B"}
DP2_LICENCE = ("Apple AMLR: non-commercial scientific research and academic development only (code and weights, "
               "apple/DepthPro2); fine for this non-commercial project, do not ship")


def tile_starts(length, tile, overlap):
    """Start offsets of tiles of size `tile` covering [0, length) with at least `overlap` fraction of overlap."""
    if length <= tile:
        return [0]
    n = int(np.ceil((length - tile) / (tile * (1 - overlap)))) + 1
    return [int(round(v)) for v in np.linspace(0, length - tile, n)]


def gauss_window(h, w, sigma=0.3):
    """Separable Gaussian weight, 1 at the centre, ~0.04 at the border for sigma 0.3 (never 0)."""
    yy = np.exp(-0.5 * ((np.arange(h) + 0.5 - h / 2) / (sigma * h)) ** 2)
    xx = np.exp(-0.5 * ((np.arange(w) + 0.5 - w / 2) / (sigma * w)) ** 2)
    return (yy[:, None] * xx[None]).astype(np.float32) + 1e-3


class M2F:
    """Mask2Former Swin-L Vistas (65 classes). `segment` returns a raw Vistas class map."""

    def __init__(self, dev, half=False):
        """half: fp16 weights and activations (GPU only); the class / mask heads are combined in fp32. Adopted only
        behind the mask parity check (docs/PERFORMANCE.md M3)."""
        import torch
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        self.torch, self.dev = torch, dev
        self.proc = AutoImageProcessor.from_pretrained(M2F_REPO)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(M2F_REPO).to(dev).eval()
        self.dtype = torch.float16 if half else torch.float32
        if half:
            self.model = self.model.half()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        self.C = len(self.id2label)
        self.thin_ids = [k for k, v in self.id2label.items() if v in THIN_NAMES]

    def probs(self, rgb, out_hw):
        """Semantic class probabilities (C, h, w) for an RGB uint8 image at its own resolution (no resizing; sides are
        padded to a multiple of 32), bilinearly resized to out_hw."""
        torch = self.torch
        F = torch.nn.functional
        h, w = rgb.shape[:2]
        x = torch.from_numpy(((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None].copy()).to(self.dev)
        ph, pw = -h % 32, -w % 32
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        with torch.inference_mode():
            o = self.model(pixel_values=x.to(self.dtype))
            cls = o.class_queries_logits.float().softmax(-1)[..., :-1]
            msk = o.masks_queries_logits.float().sigmoid()
            p = torch.einsum("bqc,bqhw->bchw", cls, msk)
            tgt = (-(-x.shape[2] * out_hw[0] // h), -(-x.shape[3] * out_hw[1] // w))   # ceil: crop below
            p = F.interpolate(p, size=tgt, mode="bilinear", align_corners=False)[0]
            return p[:, :out_hw[0], :out_hw[1]]

    def single(self, rgb, size, out_hw=None):
        """One pass on the frame resized to size=(W, H) (the 'lite' 384 squash is `squash` below)."""
        import cv2
        torch = self.torch
        small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        out_hw = out_hw or (rgb.shape[0] // 2, rgb.shape[1] // 2)
        p = self.probs(small, (size[1], size[0]))
        p = torch.nn.functional.interpolate(p[None], size=out_hw, mode="bilinear", align_corners=False)[0]
        return p.argmax(0).byte().cpu().numpy()

    def single_batch(self, rgbs, size):
        """`single` for several frames of one size in one forward pass (PERF: 13 % less GPU time per frame at batch
        2 in fp16 on MPS; labels identical to batch 1 on the test frames, docs/PERFORMANCE.md M3). Returns a list."""
        import cv2
        torch = self.torch
        F = torch.nn.functional
        h0, w0 = rgbs[0].shape[:2]
        assert all(r.shape == rgbs[0].shape for r in rgbs), "single_batch needs frames of one size"
        out_hw = (h0 // 2, w0 // 2)
        xs = []
        for rgb in rgbs:
            small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
            xs.append(torch.from_numpy(((small.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None].copy()))
        x = torch.cat(xs).to(self.dev)
        h, w = size[1], size[0]
        ph, pw = -h % 32, -w % 32
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        with torch.inference_mode():
            o = self.model(pixel_values=x.to(self.dtype))
            cls = o.class_queries_logits.float().softmax(-1)[..., :-1]
            msk = o.masks_queries_logits.float().sigmoid()
            p = torch.einsum("bqc,bqhw->bchw", cls, msk)
            tgt = (-(-x.shape[2] * h // h), -(-x.shape[3] * w // w))
            p = F.interpolate(p, size=tgt, mode="bilinear", align_corners=False)[:, :, :h, :w]
            p = F.interpolate(p, size=out_hw, mode="bilinear", align_corners=False)
            return list(p.argmax(1).byte().cpu().numpy())

    def squash(self, rgb, out_hw=None):
        """The current lite path (perceive.Models with seg_model m2f_vistas): frame to 1024x664, then the HF processor
        resizes it again to 384x384 (its default `size`) before the network."""
        import cv2
        torch = self.torch
        small = cv2.resize(rgb, (1024, 664), interpolation=cv2.INTER_AREA)
        inp = self.proc(images=small, return_tensors="pt")
        inp = {k: (v.to(self.dev) if hasattr(v, "to") else v) for k, v in inp.items()}
        with torch.inference_mode():
            o = self.model(**inp)
            cls = o.class_queries_logits.softmax(-1)[..., :-1]
            p = torch.einsum("bqc,bqhw->bchw", cls, o.masks_queries_logits.sigmoid())
            out_hw = out_hw or (rgb.shape[0] // 2, rgb.shape[1] // 2)
            p = torch.nn.functional.interpolate(p, size=out_hw, mode="bilinear", align_corners=False)[0]
        return p.argmax(0).byte().cpu().numpy()

    def tiled(self, rgb, tile=1024, overlap=0.33, scale=0.5, glob_w=0.5, thin_thr=0.6):
        """Tiled native inference. Returns (blend, thin): raw class maps at scale*native size, argmax of the
        Gaussian-weighted blend of tile probabilities (plus a downscaled whole-frame pass with weight glob_w), and the
        same with thin classes (pole, light, sign, lane paint, curb) taken wherever ANY view gives them >= thin_thr."""
        torch = self.torch
        H, W = rgb.shape[:2]
        oh, ow = int(H * scale), int(W * scale)
        acc = torch.zeros((self.C, oh, ow), device=self.dev)
        wsum = torch.zeros((1, oh, ow), device=self.dev)
        thin = torch.zeros((len(self.thin_ids), oh, ow), device=self.dev)
        th, tw = min(tile, H), min(tile, W)

        def add(p, y0, x0, wgt):
            h, w = p.shape[1:]
            y1, x1 = min(oh, y0 + h), min(ow, x0 + w)
            p, wgt = p[:, :y1 - y0, :x1 - x0], wgt[:y1 - y0, :x1 - x0]
            acc[:, y0:y1, x0:x1] += p * wgt
            wsum[:, y0:y1, x0:x1] += wgt
            sl = thin[:, y0:y1, x0:x1]
            torch.maximum(sl, p[self.thin_ids], out=sl)

        import cv2
        gw = 1024 if W > 1100 else W
        gh = int(round(gw * H / W / 32)) * 32 if W > 1100 else H
        g = self.probs(cv2.resize(rgb, (gw, gh), interpolation=cv2.INTER_AREA), (gh, gw))
        g = torch.nn.functional.interpolate(g[None], size=(oh, ow), mode="bilinear", align_corners=False)[0]
        acc += g * glob_w
        wsum += glob_w
        # global pass has no thin-protection role (it sees the thin things too small), tiles do
        for y in tile_starts(H, th, overlap):
            for x in tile_starts(W, tw, overlap):
                crop = rgb[y:y + th, x:x + tw]
                oh_t, ow_t = int(crop.shape[0] * scale), int(crop.shape[1] * scale)
                p = self.probs(crop, (oh_t, ow_t))
                wgt = torch.from_numpy(gauss_window(oh_t, ow_t)).to(self.dev)
                add(p, int(y * scale), int(x * scale), wgt)
        blend = (acc / wsum).argmax(0)
        lab = blend.clone()
        tmax, targ = thin.max(0)
        tid = torch.tensor(self.thin_ids, device=self.dev)[targ]
        # protect thin classes only against classes they are confused with in the blend (any non-thin label)
        is_thin = torch.isin(blend, torch.tensor(self.thin_ids, device=self.dev))
        lab = torch.where((tmax >= thin_thr) & ~is_thin, tid, lab)
        return blend.byte().cpu().numpy(), lab.byte().cpu().numpy()


# ----------------------------------------------------------------------------------------------- RF-DETR
COCO_VEH = {3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}


def _nms(boxes, scores, thr):
    order = np.argsort(-scores)
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        r = order[1:]
        xx0, yy0 = np.maximum(boxes[i, 0], boxes[r, 0]), np.maximum(boxes[i, 1], boxes[r, 1])
        xx1, yy1 = np.minimum(boxes[i, 2], boxes[r, 2]), np.minimum(boxes[i, 3], boxes[r, 3])
        inter = np.clip(xx1 - xx0, 0, None) * np.clip(yy1 - yy0, 0, None)
        a_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        a_r = (boxes[r, 2] - boxes[r, 0]) * (boxes[r, 3] - boxes[r, 1])
        ios = inter / np.minimum(a_i, a_r)    # intersection over the smaller box: a tile-cut box inside a whole one dies
        iou = inter / (a_i + a_r - inter)
        order = r[(iou < thr) & (ios < 0.8)]
    return keep


def rfdetr_detect(model, bgr, conf=0.4, width=1448, tile=0, overlap=0.25, masks=False):
    """Vehicle detections on the native BGR frame, boxes in native pixels: list of dict(box, cls, conf, mask).
    tile = 0: whole frame resized to `width`; tile > 0: also native tiles of that size (boxes touching a tile border
    that is not the frame border are dropped: the neighbour tile sees them whole), merged by NMS. mask (when masks=True)
    is a bool array at box size cropped to the box (resized to native box)."""
    import cv2
    from PIL import Image
    H, W = bgr.shape[:2]
    dets = []

    def run(img_bgr, ox, oy, sx, sy, cut):
        d = model.predict(Image.fromarray(img_bgr[..., ::-1]), threshold=conf)
        h, w = img_bgr.shape[:2]
        for k in range(len(d)):
            c = int(d.class_id[k])
            if c not in COCO_VEH:
                continue
            x0, y0, x1, y1 = [float(v) for v in d.xyxy[k]]
            if cut and ((x0 < 3 and cut[0]) or (y0 < 3 and cut[1]) or (x1 > w - 3 and cut[2]) or (y1 > h - 3 and cut[3])):
                continue
            box = [ox + x0 * sx, oy + y0 * sy, ox + x1 * sx, oy + y1 * sy]
            m = None
            if masks and d.mask is not None:
                m = d.mask[k]
            dets.append(dict(box=box, cls=COCO_VEH[c], conf=float(d.confidence[k]), mask=m, mshape=(h, w), off=(ox, oy, sx, sy)))

    s = W / width
    run(cv2.resize(bgr, (width, int(round(H / s))), interpolation=cv2.INTER_AREA), 0, 0, s, s, None)
    if tile:
        for y in tile_starts(H, min(tile, H), overlap):
            for x in tile_starts(W, min(tile, W), overlap):
                crop = bgr[y:y + tile, x:x + tile]
                cut = (x > 0, y > 0, x + tile < W, y + tile < H)
                run(crop, x, y, 1.0, 1.0, cut)
    if not dets:
        return dets
    b = np.array([d["box"] for d in dets])
    sc = np.array([d["conf"] for d in dets])
    keep = _nms(b, sc, 0.5)
    return [dets[i] for i in keep]


def det_mask_full(d, shape_hw, out_hw):
    """Place a detection's mask on a (out_h, out_w) canvas (bool)."""
    import cv2
    m = d["mask"]
    if m is None:
        return None
    ox, oy, sx, sy = d["off"]
    h, w = d["mshape"]
    mh, mw = m.shape
    # mask lives on the model-input crop of size (h, w); bring it to native, then to the canvas
    big = cv2.resize(m.astype(np.uint8), (int(round(w * sx)), int(round(h * sy))), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros(shape_hw, np.uint8)
    y1, x1 = min(shape_hw[0], oy + big.shape[0]), min(shape_hw[1], ox + big.shape[1])
    canvas[oy:y1, ox:x1] = big[:y1 - oy, :x1 - ox]
    import cv2 as _cv2
    return _cv2.resize(canvas, (out_hw[1], out_hw[0]), interpolation=_cv2.INTER_NEAREST) > 0


# ------------------------------------------------------------------------------------------- Depth Pro 2
class DepthPro2Wrap:
    """Depth Pro 2 S/B. `z(rgb, f_px, width)`: metric z-depth (H', W') float32 at working width (height from the aspect),
    inf where infinitely far; the focal length is the rig's (scaled), so no focal estimator is needed."""

    def __init__(self, name, dev):
        import torch
        if str(V11_PYLIB) not in sys.path:
            sys.path.insert(0, str(V11_PYLIB))
        from depth_pro_2 import DepthPro2
        from depth_pro_2.model import to_normalized_tensor
        self.torch, self.dev = torch, dev
        self.name = name
        self.model = DepthPro2.from_pretrained(DP2_REPOS[name], precision=torch.float16 if dev.type == "mps" else torch.float32)
        self.model.fov = None   # we always pass the rig focal length
        self.model = self.model.to(dev).eval()
        self.tf = to_normalized_tensor

    def z(self, rgb, f_px_native, width):
        import cv2
        torch = self.torch
        H, W = rgb.shape[:2]
        h = int(round(H * width / W))
        small = cv2.resize(rgb, (width, h), interpolation=cv2.INTER_AREA)
        with torch.inference_mode():
            out = self.model.infer(self.tf(small, self.dev), f_px=float(f_px_native) * width / W)
            z = out["depth"].float().cpu().numpy()
        return z


def raw_to_grid(raw, lut, paint_lut, grid, thin_city=(5, 6, 7)):
    """Raw Vistas class map at canvas size -> (Cityscapes train ids on the grid, paint bool on the grid). An integer
    block reduction that keeps pole / light / sign (and paint) if ANY canvas pixel of the block has it, so the finer
    inference is not thrown away by the 724 px grid."""
    W, H = grid
    city, paint = lut[raw], paint_lut[raw]
    h, w = city.shape
    f = max(1, int(round(w / W)))
    if f == 1:
        return city[:H, :W].copy(), paint[:H, :W].copy()
    h2, w2 = (h // f) * f, (w // f) * f
    blk = city[:h2, :w2].reshape(h2 // f, f, w2 // f, f)
    out = blk[:, 0, :, 0].copy()
    for c in thin_city:
        out[(blk == c).any((1, 3))] = c
    pb = paint[:h2, :w2].reshape(h2 // f, f, w2 // f, f).any((1, 3))
    return out[:H, :W], pb[:H, :W]
