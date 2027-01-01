"""Teachers -> students for the Mac (research/13 D.1 / D.2), run on the pod; every function also runs on CPU with tiny
random models (`tiny=True`) so preflight exercises the same code paths before a paid minute.

DSEG   teacher Mask2Former Swin-L Vistas, the same native single pass at 1448x938 as perceive.py (pipeline/lite/
       native.M2F.probs); soft labels = top-4 class probabilities at 1/4 resolution (= the logit grid of both
       Mask2Former and SegFormer, so no resampling of the target). Student SegFormer-B2 initialised from the
       Cityscapes checkpoint perceive.py already uses, new 65-class Vistas head. Loss: soft cross-entropy to the
       renormalised top-4 distribution + 0.5 x hard CE on confident teacher pixels (p1 >= 0.5).
DDEPTH teachers MoGe-2 ViT-L, DA3-Nested-Giant-Large 1.1 (pipeline/depth/models.py wrappers) and Depth Pro 2 H, on
       the raw frames (the student sees raw frames in perceive.py); each -> disparity, aligned to the first teacher by
       a least-squares scale + shift, fused by per-pixel median, kept where >= 2 teachers agree within 10 %. Student
       Depth-Anything-V2-Small (perceive.py's), SSI loss (median / mean-abs normalisation, top 10 % residuals
       trimmed, as in DA-V2) + multi-scale gradient matching.
Splits are by time on the dataset clock (t = (frame_seq_no - first front seq) / 36, as pipeline/ingest/hf_dataset):
test = 20-30 s (the Mac's fixed eval window) and 240-300 s (clip_04), val = 150-160 s, the rest trains.
"""
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from pipeline.cuda.session.pod.common import Every, beat, load_ckpt, read_json, save_ckpt, write_json

SPLITS = dict(test=((20.0, 30.0), (240.0, 300.0)), val=((150.0, 160.0),))
SEG_IN = (1448, 938)        # perceive's native pass (front 2896x1876 is halved)
SEG_LAB = (362, 235)        # 1/4 of SEG_IN (ceil), the Mask2Former / SegFormer logit grid
DEP_IN = (798, 518)         # multiples of 14 at the 1448x938 aspect
TOPK = 4


def split_of(t):
    for name, ranges in SPLITS.items():
        if any(a <= t < b for a, b in ranges):
            return name
    return "train"


def load_rgb(path, size):
    import cv2
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    if (im.shape[1], im.shape[0]) != tuple(size):
        im = cv2.resize(im, size, interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(im[..., ::-1])


def frames(index, split=None, every=1):
    rows = [r for r in index["frames"] if split is None or r["split"] == split]
    return rows[::every]


# ------------------------------------------------------------------------------------------------ DSEG teacher
def topk_soft(prob, k=TOPK):
    """prob (C, h, w) float -> idx uint8 (k, h, w), p float16 (k, h, w) (descending)."""
    import torch
    p, i = torch.topk(prob, k, dim=0)
    return i.byte().cpu().numpy(), p.half().cpu().numpy()


def soft_target(idx, p, C):
    """Renormalised top-k distribution as a dense (C, h, w) array (tests, eval)."""
    q = np.zeros((C,) + idx.shape[1:], np.float32)
    s = p.astype(np.float32).sum(0, keepdims=True).clip(1e-6)
    for j in range(idx.shape[0]):
        np.put_along_axis(q, idx[j:j + 1].astype(np.int64), (p[j:j + 1].astype(np.float32) / s), 0)
    return q


def teach_seg(index, out_dir, dev, tiny=False, log=print, limit=None):
    import torch
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if tiny:
        C = 65
        gen = torch.Generator().manual_seed(0)
        probs = lambda rgb, hw: torch.softmax(torch.randn((C,) + hw, generator=gen), 0)  # noqa: E731
        id2label = {i: f"class{i}" for i in range(C)}
    else:
        from pipeline.lite.native import M2F
        m = M2F(torch.device(dev))
        probs, id2label = m.probs, m.id2label
    rows = frames(index)[:limit]
    n_new, t0, hb = 0, time.time(), Every(30)
    conf = []
    for r in rows:
        dst = out_dir / f"{r['cam']}_{r['seq']}.npz"
        if dst.exists():
            continue
        rgb = load_rgb(r["path"], index.get("seg_in", SEG_IN))
        lab_hw = tuple(index.get("seg_lab", SEG_LAB))[::-1]
        p = probs(rgb, lab_hw)
        idx, pk = topk_soft(p)
        np.savez(dst.with_suffix(".tmp.npz"), idx=idx, p=pk)
        Path(str(dst.with_suffix(".tmp.npz"))).replace(dst)
        conf.append(float(pk[0].astype(np.float32).mean()))
        n_new += 1
        if hb():
            beat_log(log, f"teach_seg {n_new}/{len(rows)} {(time.time() - t0) / n_new:.3f} s/frame")
    stats = dict(frames=len(rows), new=n_new, s_per_frame=round((time.time() - t0) / max(1, n_new), 4),
                 mean_top1=round(float(np.mean(conf)), 4) if conf else None, id2label=id2label, topk=TOPK)
    write_json(out_dir / "stats.json", stats)
    return stats


def beat_log(log, msg):
    log(msg)
    try:
        from pipeline.cuda.session.pod.common import Paths
        beat(Paths())
    except OSError:
        pass


# ------------------------------------------------------------------------------------------------ DSEG student
class SegData:
    def __init__(self, index, lab_dir, split, crop=(1024, 512), tiny=False):
        self.rows = [r for r in frames(index, split) if (Path(lab_dir) / f"{r['cam']}_{r['seq']}.npz").exists()]
        self.lab_dir, self.crop, self.index = Path(lab_dir), crop, index

    def sample(self, rng):
        r = self.rows[rng.randrange(len(self.rows))]
        rgb = load_rgb(r["path"], self.index.get("seg_in", SEG_IN))
        z = np.load(self.lab_dir / f"{r['cam']}_{r['seq']}.npz")
        idx, p = z["idx"], z["p"]
        cw, ch = self.crop
        lw, lh = cw // 4, ch // 4
        LH, LW = idx.shape[1:]
        y = rng.randrange(0, max(1, LH - lh + 1))
        x = rng.randrange(0, max(1, LW - lw + 1))
        img = rgb[y * 4:y * 4 + ch, x * 4:x * 4 + cw]
        idx, p = idx[:, y:y + lh, x:x + lw], p[:, y:y + lh, x:x + lw]
        if img.shape[:2] != (ch, cw) or idx.shape[1:] != (lh, lw):  # frame edge: pad (ignored: p = 0)
            pad_img = np.zeros((ch, cw, 3), np.uint8)
            pad_img[:img.shape[0], :img.shape[1]] = img
            pi = np.zeros((idx.shape[0], lh, lw), np.uint8)
            pp = np.zeros((idx.shape[0], lh, lw), np.float16)
            pi[:, :idx.shape[1], :idx.shape[2]], pp[:, :idx.shape[1], :idx.shape[2]] = idx, p
            img, idx, p = pad_img, pi, pp
        if rng.random() < 0.5:
            img, idx, p = img[:, ::-1], idx[:, :, ::-1], p[:, :, ::-1]
        return np.ascontiguousarray(img), np.ascontiguousarray(idx), np.ascontiguousarray(p)


MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_tensor(imgs, torch, dev):
    x = (np.stack(imgs).astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(0, 3, 1, 2).copy()).to(dev)


def seg_loss(logits, idx, p, torch, hard_w=0.5, hard_thr=0.5):
    """logits (B,C,h,w); idx long (B,k,h,w); p float (B,k,h,w). Pixels with sum(p) == 0 (padding) are ignored."""
    F = torch.nn.functional
    if logits.shape[-2:] != idx.shape[-2:]:
        logits = F.interpolate(logits, size=idx.shape[-2:], mode="bilinear", align_corners=False)
    logp = F.log_softmax(logits.float(), 1)
    s = p.sum(1, keepdim=True)
    valid = (s[:, 0] > 1e-3).float()
    q = p / s.clamp_min(1e-6)
    soft = -(q * logp.gather(1, idx)).sum(1)
    hard_m = (p[:, 0] >= hard_thr).float() * valid
    hard = -logp.gather(1, idx[:, :1])[:, 0]
    n = valid.sum().clamp_min(1)
    return (soft * valid).sum() / n + hard_w * (hard * hard_m).sum() / hard_m.sum().clamp_min(1)


def build_seg_student(id2label, tiny, init=None):
    from transformers import SegformerConfig, SegformerForSemanticSegmentation
    lab = {int(k): v for k, v in id2label.items()}
    if tiny:
        cfg = SegformerConfig(depths=[1, 1, 1, 1], hidden_sizes=[8, 16, 32, 64], decoder_hidden_size=32,
                              num_attention_heads=[1, 1, 2, 2], num_labels=len(lab), id2label=lab,
                              label2id={v: k for k, v in lab.items()})
        return SegformerForSemanticSegmentation(cfg)
    repo, rev = init
    return SegformerForSemanticSegmentation.from_pretrained(repo, revision=rev, num_labels=len(lab), id2label=lab,
                                                            label2id={v: k for k, v in lab.items()},
                                                            ignore_mismatched_sizes=True)


def train_seg(index, lab_dir, ckpt_dir, out_dir, dev, steps=8000, batch=8, tiny=False, init=None, log=print,
              lr=6e-5, ckpt_every=500, crop=(1024, 512), stop_at=None):
    import torch
    stats = read_json(Path(lab_dir) / "stats.json")
    model = build_seg_student(stats["id2label"], tiny, init).to(dev)
    enc = [p for n, p in model.named_parameters() if n.startswith("segformer.")]
    head = [p for n, p in model.named_parameters() if not n.startswith("segformer.")]
    opt = torch.optim.AdamW([dict(params=enc, lr=lr), dict(params=head, lr=lr * 10)], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (1 - s / steps) ** 0.9 if s < steps else 0.0)
    ck = Path(ckpt_dir) / "last.pt"
    st = load_ckpt(ck, torch)
    step = 0
    if st:
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step = st["step"]
        log(f"dseg: resumed at step {step}")
    data = SegData(index, lab_dir, "train", crop=crop)
    if not data.rows:
        raise SystemExit("dseg: no training labels (teach_seg did not run?)")
    rng = random.Random(step)
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if str(dev).startswith("cuda") else None
    model.train()
    t0, hb, losses = time.time(), Every(30), []
    while step < steps:
        if stop_at and time.time() > stop_at:
            log("dseg: stopping for the session deadline (checkpointed)")
            break
        b = [data.sample(rng) for _ in range(batch)]
        x = to_tensor([s[0] for s in b], torch, dev)
        idx = torch.from_numpy(np.stack([s[1] for s in b]).astype(np.int64)).to(dev)
        p = torch.from_numpy(np.stack([s[2] for s in b]).astype(np.float32)).to(dev)
        with torch.autocast(**amp) if amp else _null():
            logits = model(pixel_values=x).logits
        loss = seg_loss(logits, idx, p, torch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        losses.append(float(loss))
        if step % ckpt_every == 0 or step == steps:
            save_ckpt(ck, torch, model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step)
        if hb():
            beat_log(log, f"dseg step {step}/{steps} loss {np.mean(losses[-50:]):.4f} "
                          f"{(time.time() - t0) / max(1, len(losses)):.3f} s/step")
    save_ckpt(ck, torch, model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step)
    out_dir = Path(out_dir)
    model.eval()
    model.save_pretrained(out_dir, safe_serialization=True)
    return dict(step=step, steps=steps, loss_last50=round(float(np.mean(losses[-50:])), 4) if losses else None)


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def iou_table(pred, gt, C, ignore=None):
    inter = np.bincount(gt[pred == gt].ravel(), minlength=C)[:C].astype(np.float64)
    area_p = np.bincount(pred.ravel(), minlength=C)[:C].astype(np.float64)
    area_g = np.bincount(gt.ravel(), minlength=C)[:C].astype(np.float64)
    union = area_p + area_g - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(union > 0, inter / union, np.nan)
    return iou, area_g


def eval_seg(index, lab_dir, model_dir, dev, tiny=False, base=None, limit=200, log=print):
    """Agreement with the teacher on held-out (test) frames: mIoU over the 65 Vistas classes, over the Cityscapes
    ids perceive.py writes (pipeline/lite/segmodels.VISTAS_TO_CITY), thin classes, and speed. `base` = the
    Cityscapes SegFormer-B2 that perceive uses today, scored on the Cityscapes ids (the 'before')."""
    import torch
    from transformers import SegformerForSemanticSegmentation
    from pipeline.lite.segmodels import VISTAS_TO_CITY
    stats = read_json(Path(lab_dir) / "stats.json")
    id2label = {int(k): v for k, v in stats["id2label"].items()}
    C = len(id2label)
    lut = np.array([min(VISTAS_TO_CITY.get(id2label[i], 255), 255) for i in range(C)] + [255] * (256 - C), np.uint8)
    thin_names = ("Pole", "Utility Pole", "Street Light", "Traffic Light", "Traffic Sign (Front)", "Curb",
                  "Lane Marking - General", "Lane Marking - Crosswalk")
    thin = [i for i, v in id2label.items() if v in thin_names]
    m = SegformerForSemanticSegmentation.from_pretrained(model_dir).to(dev).eval()
    b = None
    if base is not None and not tiny:
        b = SegformerForSemanticSegmentation.from_pretrained(base[0], revision=base[1]).to(dev).eval()
    rows = [r for r in frames(index, "test") if (Path(lab_dir) / f"{r['cam']}_{r['seq']}.npz").exists()][:limit]
    P, G, PC, GC, BC, ms = [], [], [], [], [], []
    for r in rows:
        rgb = load_rgb(r["path"], index.get("seg_in", SEG_IN))
        z = np.load(Path(lab_dir) / f"{r['cam']}_{r['seq']}.npz")
        gt = z["idx"][0]
        x = to_tensor([rgb], torch, dev)
        with torch.inference_mode():
            t = time.perf_counter()
            lg = m(pixel_values=x).logits
            lg = torch.nn.functional.interpolate(lg, size=gt.shape, mode="bilinear", align_corners=False)
            pred = lg.argmax(1)[0].byte().cpu().numpy()
            ms.append((time.perf_counter() - t) * 1000)
            if b is not None:
                lb = torch.nn.functional.interpolate(b(pixel_values=x).logits, size=gt.shape, mode="bilinear",
                                                     align_corners=False)
                BC.append(lb.argmax(1)[0].byte().cpu().numpy())
        P.append(pred)
        G.append(gt)
        PC.append(lut[pred])
        GC.append(lut[gt])
    if not rows:
        return dict(frames=0)
    P, G, PC, GC = (np.stack(a) for a in (P, G, PC, GC))
    iou, area = iou_table(P, G, C)
    keep = GC != 255
    iou_c, _ = iou_table(np.where(keep, PC, 0), np.where(keep, GC, 0), 19)
    out = dict(frames=len(rows), miou_vistas=round(float(np.nanmean(iou[area > 0])), 4),
               miou_city=round(float(np.nanmean(iou_c)), 4),
               thin={id2label[i]: (None if np.isnan(iou[i]) else round(float(iou[i]), 4)) for i in thin},
               ms_per_frame_fp32=round(float(np.median(ms[1:] or ms)), 1), input=list(index.get("seg_in", SEG_IN)),
               protocol="agreement with the Mask2Former Vistas teacher's top-1 on held-out time ranges "
                        f"{SPLITS['test']} (not human labels; research/10 boxes are scored on the Mac)")
    if BC:
        BC = np.stack(BC)
        iou_b, _ = iou_table(np.where(keep, BC, 0), np.where(keep, GC, 0), 19)
        out["base_miou_city"] = round(float(np.nanmean(iou_b)), 4)
    log(f"dseg eval: {json.dumps({k: out[k] for k in ('frames', 'miou_vistas', 'miou_city')})}")
    return out


# ------------------------------------------------------------------------------------------------ DDEPTH teachers
def depth_to_disp(z):
    z = np.asarray(z, np.float32)
    d = np.zeros_like(z)
    ok = np.isfinite(z) & (z > 0.05) & (z < 1000)
    d[ok] = 1.0 / z[ok]
    return d, ok


def align_ls(src, ref, mask):
    """Least-squares scale + shift mapping src onto ref over mask (disparity space). -> (s, t)."""
    a, b = src[mask].astype(np.float64), ref[mask].astype(np.float64)
    if a.size < 50:
        return 1.0, 0.0
    A = np.stack([a, np.ones_like(a)], 1)
    (s, t), *_ = np.linalg.lstsq(A, b, rcond=None)
    if not np.isfinite(s) or s <= 0:
        return 1.0, 0.0
    return float(s), float(t)


def fuse_disp(disps, valids, rel_tol=0.10):
    """disps/valids: lists of (h, w). First = reference. -> fused disparity, mask uint8 (1 = train on it),
    conf float (share of teachers within rel_tol of the fused value), per-teacher (scale, shift)."""
    ref, rv = disps[0], valids[0]
    aligned, params = [ref], [(1.0, 0.0)]
    for d, v in zip(disps[1:], valids[1:]):
        s, t = align_ls(d, ref, v & rv)
        aligned.append(d * s + t)
        params.append((s, t))
    A = np.stack(aligned)
    V = np.stack(valids)
    Am = np.where(V, A, np.nan)
    with np.errstate(all="ignore"):
        fused = np.nanmedian(Am, 0)
        close = np.abs(Am - fused[None]) <= rel_tol * np.abs(fused[None]).clip(1e-4)
    n_valid = V.sum(0)
    n_close = (close & V).sum(0)
    conf = np.where(n_valid > 0, n_close / np.maximum(n_valid, 1), 0.0).astype(np.float32)
    need = 2 if len(disps) >= 2 else 1
    mask = (n_close >= need) & np.isfinite(fused) & (fused > 0)
    fused = np.nan_to_num(fused, nan=0.0).astype(np.float32)
    return fused, mask.astype(np.uint8), conf, params


class DepthTeacher:
    """name in moge2 | da3 | depthpro2 | fake. predict(rgb uint8 (H,W,3)) -> z-depth (h,w) float32 (0 = invalid)."""

    def __init__(self, name, dev, lock=None):
        self.name = name
        if name == "fake":
            self.f = lambda rgb: (2.0 + np.linspace(0, 1, rgb.shape[1], dtype=np.float32)[None].repeat(rgb.shape[0], 0)
                                  * (1 + 0.01 * np.random.default_rng(0).standard_normal(rgb.shape[:2])))
            return
        import sys
        from pipeline.cuda.session.pod.common import Paths
        sys.path.insert(0, str(Paths().rs / "pipeline/depth"))
        if name in ("moge2", "da3"):
            import models as dm  # pipeline/depth/models.py (needs rscommon from the same folder)
            m = dm.load_model("moge2-vitl" if name == "moge2" else "da3nested-1.1")
            self.f = lambda rgb: m.predict([rgb], [_k_guess(rgb)])[0]["depth"]
        elif name == "depthpro2":
            import torch
            from depth_pro_2 import DepthPro2
            from depth_pro_2.model import to_normalized_tensor
            repo, rev = lock["repo"], lock["revision"]
            mdl = DepthPro2.from_pretrained(repo, revision=rev, precision=torch.float16).to(dev).eval() \
                if _accepts_revision(DepthPro2.from_pretrained) else \
                DepthPro2.from_pretrained(repo, precision=torch.float16).to(dev).eval()
            mdl.fov = None

            def f(rgb):
                with torch.inference_mode():
                    return mdl.infer(to_normalized_tensor(rgb, torch.device(dev)),
                                     f_px=float(_k_guess(rgb)[0, 0]))["depth"].float().cpu().numpy()
            self.f = f
        else:
            raise ValueError(name)

    def predict(self, rgb):
        return np.asarray(self.f(rgb), np.float32)


def _accepts_revision(fn):
    import inspect
    try:
        return "revision" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _k_guess(rgb):
    """A generic pinhole for raw frames (relative targets only: scale is aligned away)."""
    h, w = rgb.shape[:2]
    return np.array([[0.7 * w, 0, w / 2], [0, 0.7 * w, h / 2], [0, 0, 1]], np.float32)


def teach_depth(index, out_dir, teacher, dev, every=2, tiny=False, lock=None, log=print, limit=None):
    """One teacher over the depth subset -> <out>/<teacher>/<cam>_<seq>.npz (z float16 at DEP_IN)."""
    import cv2
    T = DepthTeacher("fake" if tiny else teacher, dev, lock)
    od = Path(out_dir) / teacher
    od.mkdir(parents=True, exist_ok=True)
    rows = frames(index, every=every)[:limit]
    t0, n, hb = time.time(), 0, Every(30)
    for r in rows:
        dst = od / f"{r['cam']}_{r['seq']}.npz"
        if dst.exists():
            continue
        rgb = load_rgb(r["path"], index.get("seg_in", SEG_IN))
        z = T.predict(rgb)
        z = cv2.resize(z, tuple(index.get("dep_in", DEP_IN)), interpolation=cv2.INTER_NEAREST)
        np.savez(od / f"{dst.stem}.tmp.npz", z=z.astype(np.float16))
        (od / f"{dst.stem}.tmp.npz").replace(dst)
        n += 1
        if hb():
            beat_log(log, f"teach_depth {teacher} {n}/{len(rows)} {(time.time() - t0) / n:.3f} s/frame")
    st = dict(teacher=teacher, frames=len(rows), new=n, s_per_frame=round((time.time() - t0) / max(1, n), 4))
    write_json(od / "stats.json", st)
    return st


def fuse_all(index, out_dir, teachers, every=2, limit=None):
    out_dir = Path(out_dir)
    fd = out_dir / "fused"
    fd.mkdir(parents=True, exist_ok=True)
    kept, frac = 0, []
    for r in frames(index, every=every)[:limit]:
        key = f"{r['cam']}_{r['seq']}"
        have = [t for t in teachers if (out_dir / t / f"{key}.npz").exists()]
        if not have:
            continue
        D, V = [], []
        for t in have:
            d, v = depth_to_disp(np.load(out_dir / t / f"{key}.npz")["z"].astype(np.float32))
            D.append(d)
            V.append(v)
        fused, mask, conf, params = fuse_disp(D, V)
        np.savez(fd / f"{key}.npz", disp=fused.astype(np.float16), mask=mask, teachers=np.array(have))
        kept += 1
        frac.append(float(mask.mean()))
    st = dict(frames=kept, teachers=teachers, mean_kept_fraction=round(float(np.mean(frac)), 4) if frac else None)
    write_json(fd / "stats.json", st)
    return st


# ------------------------------------------------------------------------------------------------ DDEPTH student
def ssi_norm(d, m, torch):
    """Median / mean-abs-deviation normalisation per image over mask (DA-V2 / MiDaS)."""
    out = torch.zeros_like(d)
    for i in range(d.shape[0]):
        mi = m[i] > 0
        if mi.sum() < 16:
            continue
        v = d[i][mi]
        med = v.median()
        s = (v - med).abs().mean().clamp_min(1e-6)
        out[i] = (d[i] - med) / s
    return out


def depth_loss(pred, tgt, mask, torch, trim=0.1, grad_w=0.5, scales=4):
    F = torch.nn.functional
    if pred.shape[-2:] != tgt.shape[-2:]:
        pred = F.interpolate(pred[:, None], size=tgt.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    pn, tn = ssi_norm(pred.float(), mask, torch), ssi_norm(tgt, mask, torch)
    res = (pn - tn).abs()
    loss, n = 0.0, 0
    for i in range(res.shape[0]):
        r = res[i][mask[i] > 0]
        if r.numel() < 16:
            continue
        k = max(1, int(r.numel() * (1 - trim)))
        loss = loss + r.sort().values[:k].mean()
        n += 1
    loss = loss / max(1, n)
    g = 0.0
    diff, m = pn - tn, mask.float()
    for s in range(scales):
        if s:
            diff = F.avg_pool2d(diff[:, None], 2)[:, 0]
            m = (F.avg_pool2d(m[:, None], 2)[:, 0] > 0.99).float()
        gx = (diff[:, :, 1:] - diff[:, :, :-1]).abs() * m[:, :, 1:] * m[:, :, :-1]
        gy = (diff[:, 1:] - diff[:, :-1]).abs() * m[:, 1:] * m[:, :-1]
        g = g + (gx.sum() + gy.sum()) / m.sum().clamp_min(1)
    return loss + grad_w * g / scales


def build_depth_student(tiny, init=None):
    from transformers import DepthAnythingForDepthEstimation
    if tiny:
        from transformers import DepthAnythingConfig, Dinov2Config
        bc = Dinov2Config(hidden_size=32, num_hidden_layers=4, num_attention_heads=2, intermediate_size=64,
                          patch_size=14, image_size=56, out_features=["stage1", "stage2", "stage3", "stage4"],
                          reshape_hidden_states=False)
        return DepthAnythingForDepthEstimation(DepthAnythingConfig(
            backbone_config=bc, reassemble_hidden_size=32, neck_hidden_sizes=[8, 16, 32, 32], fusion_hidden_size=16,
            head_hidden_size=8))
    return DepthAnythingForDepthEstimation.from_pretrained(init[0], revision=init[1])


def depth_batch(fd, rows, rng, torch, dev, size, n):
    import cv2
    imgs, tg, ms = [], [], []
    for _ in range(n):
        r = rows[rng.randrange(len(rows))]
        z = np.load(fd / f"{r['cam']}_{r['seq']}.npz")
        rgb = load_rgb(r["path"], size)
        d, m = z["disp"].astype(np.float32), z["mask"]
        if d.shape[::-1] != tuple(size):
            d = cv2.resize(d, size, interpolation=cv2.INTER_NEAREST)
            m = cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)
        if rng.random() < 0.5:
            rgb, d, m = rgb[:, ::-1], d[:, ::-1], m[:, ::-1]
        imgs.append(np.ascontiguousarray(rgb))
        tg.append(np.ascontiguousarray(d))
        ms.append(np.ascontiguousarray(m))
    return (to_tensor(imgs, torch, dev), torch.from_numpy(np.stack(tg)).to(dev),
            torch.from_numpy(np.stack(ms).astype(np.uint8)).to(dev))


def train_depth(index, lab_dir, ckpt_dir, out_dir, dev, steps=6000, batch=8, tiny=False, init=None, log=print,
                ckpt_every=500, stop_at=None):
    import torch
    fd = Path(lab_dir) / "fused"
    rows = [r for r in frames(index, "train") if (fd / f"{r['cam']}_{r['seq']}.npz").exists()]
    if not rows:
        raise SystemExit("ddepth: no fused teacher depth (teach_depth did not run?)")
    size = tuple(index.get("dep_in", DEP_IN))
    model = build_depth_student(tiny, init).to(dev)
    enc = [p for n, p in model.named_parameters() if n.startswith("backbone.")]
    dec = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([dict(params=enc, lr=5e-6), dict(params=dec, lr=5e-5)], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    ck = Path(ckpt_dir) / "last.pt"
    st = load_ckpt(ck, torch)
    step = 0
    if st:
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step = st["step"]
        log(f"ddepth: resumed at step {step}")
    rng = random.Random(step + 1)
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if str(dev).startswith("cuda") else None
    model.train()
    t0, hb, losses = time.time(), Every(30), []
    while step < steps:
        if stop_at and time.time() > stop_at:
            log("ddepth: stopping for the session deadline (checkpointed)")
            break
        x, tgt, m = depth_batch(fd, rows, rng, torch, dev, size, batch)
        with torch.autocast(**amp) if amp else _null():
            pred = model(pixel_values=x).predicted_depth
        loss = depth_loss(pred, tgt, m, torch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        losses.append(float(loss))
        if step % ckpt_every == 0 or step == steps:
            save_ckpt(ck, torch, model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step)
        if hb():
            beat_log(log, f"ddepth step {step}/{steps} loss {np.mean(losses[-50:]):.4f}")
    save_ckpt(ck, torch, model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step)
    model.eval()
    model.save_pretrained(Path(out_dir), safe_serialization=True)
    return dict(step=step, steps=steps, loss_last50=round(float(np.mean(losses[-50:])), 4) if losses else None)


def depth_metrics(pred_disp, tgt_disp, mask):
    """Scale+shift-aligned (disparity) AbsRel and delta1 in depth, over mask."""
    m = mask.astype(bool) & (tgt_disp > 0)
    s, t = align_ls(pred_disp, tgt_disp, m)
    p = pred_disp * s + t
    m &= p > 1e-6
    if m.sum() < 50:
        return None
    zp, zt = 1.0 / p[m], 1.0 / tgt_disp[m]
    return dict(absrel=float(np.mean(np.abs(zp - zt) / zt)), delta1=float(np.mean(np.maximum(zp / zt, zt / zp) < 1.25)))


def eval_depth(index, lab_dir, model_dir, dev, tiny=False, base=None, limit=200, log=print):
    import torch
    from transformers import DepthAnythingForDepthEstimation
    fd = Path(lab_dir) / "fused"
    rows = [r for r in frames(index, "test") if (fd / f"{r['cam']}_{r['seq']}.npz").exists()][:limit]
    size = tuple(index.get("dep_in", DEP_IN))
    models = {"student": DepthAnythingForDepthEstimation.from_pretrained(model_dir).to(dev).eval()}
    if base is not None and not tiny:
        models["base"] = DepthAnythingForDepthEstimation.from_pretrained(base[0], revision=base[1]).to(dev).eval()
    res = {k: [] for k in models}
    for r in rows:
        z = np.load(fd / f"{r['cam']}_{r['seq']}.npz")
        x = to_tensor([load_rgb(r["path"], size)], torch, dev)
        for k, m in models.items():
            with torch.inference_mode():
                p = m(pixel_values=x).predicted_depth
                p = torch.nn.functional.interpolate(p[:, None], size=z["disp"].shape, mode="bilinear",
                                                    align_corners=False)[0, 0].float().cpu().numpy()
            q = depth_metrics(p, z["disp"].astype(np.float32), z["mask"])
            if q:
                res[k].append(q)
    out = dict(frames=len(rows), protocol=f"vs fused teacher disparity on test ranges {SPLITS['test']}, "
                                          "scale+shift aligned (relative depth)")
    for k, v in res.items():
        if v:
            out[k] = dict(absrel=round(float(np.mean([q["absrel"] for q in v])), 4),
                          delta1=round(float(np.mean([q["delta1"] for q in v])), 4))
    log(f"ddepth eval: {json.dumps(out)}")
    return out


def student_card(kind, teachers, metrics, lock_models):
    lines = [f"# dashsplat {kind} student", "",
             "Trained on a rented GPU (pipeline/cuda/session) from teacher pseudo-labels on the public HW4 dataset "
             "cfahlgren1/tesla-fsd-drive-5min (CC BY 4.0). Runs on the Mac in place of the perceive.py model.", "",
             "Derived from non-commercial teachers; use within this non-commercial project only:", ""]
    for t in teachers:
        m = lock_models[t]
        lines.append(f"- {m['repo']}@{m['revision'][:10]}: {m['licence']}")
    lines += ["", "Metrics (held-out time ranges, see metrics.json):", "", "```", json.dumps(metrics, indent=1), "```"]
    return "\n".join(lines) + "\n"
