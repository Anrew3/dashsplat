"""After Difix training (job difix_lora): base Difix-ref vs the adapted one on the test pairs, and the export.

    python -m pipeline.cuda.session.pod.difix_eval --ckpt-dir <train output> --pairs pairs.json --out <out dir>

Metrics per pair (704x448, render -> fixed vs the real photo): PSNR, SSIM, LPIPS (VGG, the `lpips` package) for
(a) the raw render, (b) stock Difix-ref (pipeline/genfill/difix.py, timestep 199), (c) the adapted model. Gate for
adoption on the Mac (research/13 D.3): LPIPS better than stock AND PSNR no more than 0.3 dB below stock.

Export: the newest checkpoint written by Difix3D's train_difix.py is loaded, every tensor that differs from the stock
weights is kept (the trained LoRA / skip layers; the frozen backbone is dropped) and written as safetensors with a
JSON sidecar naming the base revision. POD-VERIFY: the checkpoint layout and the Difix class API of the pinned
Difix3D commit are read at run time (inspect), and a mismatch is reported in metrics.json instead of crashing the
session.
"""
import argparse
import inspect
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

RS = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(RS))
os.environ.setdefault("RS", str(RS))


def ssim(a, b, C1=0.01 ** 2, C2=0.03 ** 2):
    """Mean SSIM (7x7 Gaussian window, sigma 1.5, per channel), as splat_eval's skimage call; no skimage needed."""
    import cv2
    g = lambda x: cv2.GaussianBlur(x, (7, 7), 1.5)  # noqa: E731
    ma, mb = g(a), g(b)
    va, vb, cov = g(a * a) - ma * ma, g(b * b) - mb * mb, g(a * b) - ma * mb
    s = ((2 * ma * mb + C1) * (2 * cov + C2)) / ((ma * ma + mb * mb + C1) * (va + vb + C2))
    return float(s.mean())


def psnr(a, b):
    return float(10 * np.log10(1.0 / max(1e-10, float(np.mean((a - b) ** 2)))))


def newest_ckpt(d):
    c = sorted(Path(d).rglob("*.pkl"), key=lambda p: p.stat().st_mtime) + \
        sorted(Path(d).rglob("*.safetensors"), key=lambda p: p.stat().st_mtime)
    return c[-1] if c else None


def flatten(sd, prefix=""):
    import torch
    out = {}
    for k, v in (sd.items() if isinstance(sd, dict) else []):
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        elif isinstance(v, torch.Tensor):
            out[f"{prefix}{k}"] = v
    return out


def load_tuned(ckpt):
    """The adapted model through Difix3D's own class (src/model.py), whichever constructor the pinned commit has."""
    sys.path.insert(0, str(RS / "third_party/Difix3D/src"))
    from model import Difix  # noqa: E402  (Difix3D)
    params = inspect.signature(Difix).parameters
    kw = {}
    if "pretrained_path" in params:
        kw["pretrained_path"] = str(ckpt)
    if "timestep" in params:
        kw["timestep"] = 199
    if "mv_unet" in params:
        kw["mv_unet"] = True
    m = Difix(**kw)
    if "pretrained_path" not in params:
        import torch
        m.load_state_dict(flatten(torch.load(ckpt, map_location="cpu")), strict=False)
    m.set_eval() if hasattr(m, "set_eval") else m.eval()
    return m.cuda()


def run_tuned(m, image, ref):
    from PIL import Image
    h, w = image.shape[:2]
    out = m.sample(Image.fromarray(image), width=w, height=h, ref_image=Image.fromarray(ref),
                   prompt="remove degradation")
    return np.asarray(out.convert("RGB").resize((w, h)), np.uint8)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=120)
    a = ap.parse_args(argv)
    import cv2
    import lpips
    import torch
    a.out.mkdir(parents=True, exist_ok=True)
    pairs = list(json.loads(a.pairs.read_text())["test"].values())[:a.limit]
    rd = lambda p: cv2.imread(p)[..., ::-1].copy()  # noqa: E731
    L = lpips.LPIPS(net="vgg").cuda().eval()

    def lp(x, y):
        t = lambda z: torch.from_numpy(z.transpose(2, 0, 1)[None].copy()).float().cuda() * 2 - 1  # noqa: E731
        with torch.no_grad():
            return float(L(t(x), t(y)))
    res = dict(pairs=len(pairs), ckpt=None, errors=[])
    rows = {"render": [], "stock": [], "tuned": []}
    from pipeline.genfill.difix import Difix as Stock
    stock = Stock(ref=True, device="cuda")
    ck = newest_ckpt(a.ckpt_dir)
    tuned = None
    if ck:
        res["ckpt"] = str(ck)
        try:
            tuned = load_tuned(ck)
        except Exception as e:  # noqa: BLE001
            res["errors"].append(f"load tuned: {type(e).__name__}: {e}"[:400])
    t_stock, t_tuned = [], []
    for k, p in enumerate(pairs):
        img, tgt, ref = rd(p["image"]), rd(p["target_image"]), rd(p["ref_image"])
        f = lambda z: z.astype(np.float32) / 255  # noqa: E731
        outs = {"render": img}
        t = time.perf_counter()
        outs["stock"] = stock(img, ref)
        t_stock.append(time.perf_counter() - t)
        if tuned is not None:
            try:
                t = time.perf_counter()
                outs["tuned"] = run_tuned(tuned, img, ref)
                t_tuned.append(time.perf_counter() - t)
            except Exception as e:  # noqa: BLE001
                res["errors"].append(f"run tuned: {type(e).__name__}: {e}"[:400])
                tuned = None
        for name, o in outs.items():
            rows[name].append(dict(psnr=psnr(f(o), f(tgt)), ssim=ssim(f(o), f(tgt)), lpips=lp(f(o), f(tgt))))
        if k < 3:
            sheet = np.concatenate([cv2.resize(x, (352, 224)) for x in [img, outs["stock"], outs.get("tuned", img), tgt]], 1)
            (a.out / "previews").mkdir(exist_ok=True)
            cv2.imwrite(str(a.out / "previews" / f"difix-{k}.jpg"), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])
    for name, r in rows.items():
        if r:
            res[name] = {m: round(float(np.mean([q[m] for q in r])), 4) for m in ("psnr", "ssim", "lpips")}
    res["s_per_frame"] = dict(stock=round(float(np.median(t_stock)), 3) if t_stock else None,
                              tuned=round(float(np.median(t_tuned)), 3) if t_tuned else None)
    if "tuned" in res:
        res["gate"] = dict(lpips_better=res["tuned"]["lpips"] < res["stock"]["lpips"],
                           psnr_within_0p3=res["tuned"]["psnr"] >= res["stock"]["psnr"] - 0.3)
        res["gate"]["adopt"] = all(res["gate"].values())
    if ck:  # export only the trained tensors
        try:
            from safetensors.torch import save_file
            sd = flatten(torch.load(ck, map_location="cpu")) if ck.suffix == ".pkl" else None
            if sd:
                keep = {k: v.contiguous() for k, v in sd.items() if "lora" in k.lower() or "skip" in k.lower()} or sd
                size = sum(v.numel() * v.element_size() for v in keep.values())
                if size > 1.9e9:
                    res["errors"].append(f"export: {size / 1e9:.1f} GB of tensors; kept LoRA keys only")
                    keep = {k: v.contiguous() for k, v in sd.items() if "lora" in k.lower()}
                save_file(keep, str(a.out / "adapter.safetensors"))
                (a.out / "adapter.json").write_text(json.dumps(dict(
                    base="nvidia/difix_ref@d4830559772a5795c9d136302c5b197d6418d3fb", source=ck.name,
                    tensors=len(keep), note="load with Difix3D model.Difix(pretrained_path=...) after re-saving as "
                                            "its .pkl layout; see pipeline/cuda/session/RUNBOOK.md"), indent=1))
        except Exception as e:  # noqa: BLE001
            res["errors"].append(f"export: {type(e).__name__}: {e}"[:400])
    (a.out / "metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
