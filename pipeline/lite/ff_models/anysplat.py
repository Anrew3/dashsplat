"""AnySplat (MIT code + weights, lhjiang/anysplat) on MPS: feed-forward gaussians + cameras from unposed views.

Runs in its own venv (dashsplat-work/venvs/anysplat; see pipeline/lite/FF.md for the setup), reads the views npz of
`pipeline.lite.ff_init prep` and writes pred.npz for `ff_init convert`:
    chunk, view_idx, pred_T (predicted cam-to-world per used view, the chunk's own frame), native gaussians g_* (after
    AnySplat's voxel fusion: xyz, rgb (SH DC), scale, quat wxyz, opac, chunk) and per-pixel points pix_xyz / pix_conf.

CUDA-only pieces are bypassed with shims on PYTHONPATH (dashsplat-work/ff/shims): torch_scatter -> torch.scatter_reduce,
xformers attention -> SDPA, gsplat (only its decoder imports it; we never render with it) -> stub.
torch.amp.autocast("cuda") in the model is mapped to MPS.

    PYTHONPATH=$W/ff/shims:$W/third_party/AnySplat-5f5e208 $W/venvs/anysplat/bin/python pipeline/lite/ff_models/anysplat.py \
        --views $W/ff/views-20-25.npz --out $W/ff/anysplat --group rig --chunk 24
"""
import argparse, json, time
from pathlib import Path

import cv2
import numpy as np
import torch

_autocast = torch.amp.autocast


def _mps_autocast(device_type="cuda", *a, **k):
    if device_type == "cuda":
        device_type = "mps"
        if k.get("dtype") == torch.bfloat16:
            k["dtype"] = torch.float16
    return _autocast(device_type, *a, **k)


torch.amp.autocast = _mps_autocast


def chunks_of(V, group, size, stride_t):
    """lists of view indices (training views only). rig: consecutive training views in time (all lenses);
    lens: per lens, consecutive views; stride_t keeps every k-th view"""
    tr = np.where(~V["held"])[0]
    tr = tr[np.argsort(V["t"][tr], kind="stable")]
    out = []
    if group == "rig":
        tr = tr[::stride_t]
        for i in range(0, len(tr), size):
            c = tr[i:i + size]
            if len(c) >= 4:
                out.append(c)
    else:
        for cam in dict.fromkeys(V["cam"][tr]):
            ci = tr[V["cam"][tr] == cam][::stride_t]
            for i in range(0, len(ci), size):
                c = ci[i:i + size]
                if len(c) >= 4:
                    out.append(c)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--group", default="rig", choices=["rig", "lens"])
    ap.add_argument("--chunk", type=int, default=24)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--size", default="448x294", help="model input WxH (multiples of 14)")
    ap.add_argument("--max-chunks", type=int, default=0)
    ap.add_argument("--no-voxelize", action="store_true")
    ap.add_argument("--half", type=int, default=1)
    ap.add_argument("--weights", default="lhjiang/anysplat", help="HF id or local snapshot dir")
    a = ap.parse_args()
    from src.model.model.anysplat import AnySplat
    import src.model.encoder.vggt.heads.utils as hu

    def sincos32(embed_dim, pos, omega_0=100):   # MPS has no float64
        omega = torch.arange(embed_dim // 2, dtype=torch.float32, device=pos.device) / (embed_dim / 2.0)
        out = torch.einsum("m,d->md", pos.reshape(-1).float(), 1.0 / omega_0 ** omega)
        return torch.cat([torch.sin(out), torch.cos(out)], dim=1).float()

    hu.make_sincos_pos_embed = sincos32

    W, H = (int(x) for x in a.size.split("x"))
    dev = torch.device("mps")
    t_load = time.time()
    model = AnySplat.from_pretrained(a.weights).eval()   # on the CPU first: cast, then move (no fp32 copy on MPS)
    for p in model.parameters():
        p.requires_grad = False
    if a.half:   # the VGGT aggregator (most of the 886 M parameters) in fp16: halves the weights' memory
        model.encoder.aggregator.half()
    model = model.to(dev)
    if a.no_voxelize:
        model.encoder.cfg.voxelize = False
    t_load = time.time() - t_load
    cap = {}
    orig_vox = model.encoder.voxelizaton_with_fusion

    def vox_hook(img_feat, pts3d, voxel_size, conf=None):
        cap["pts"] = pts3d.detach().permute(0, 2, 3, 1).float().cpu().numpy()   # (V, H, W, 3)
        cap["conf"] = conf.detach().float().cpu().numpy() if conf is not None else None
        return orig_vox(img_feat, pts3d, voxel_size, conf=conf)

    model.encoder.voxelizaton_with_fusion = vox_hook

    V = np.load(a.views)
    chs = chunks_of(V, a.group, a.chunk, a.stride)
    if a.max_chunks:
        chs = chs[:a.max_chunks]
    rec = dict(chunk=[], view_idx=[], pred_T=[], pix_xyz=[], pix_conf=[], g_xyz=[], g_rgb=[], g_scale=[], g_quat=[], g_opac=[], g_chunk=[])
    times, peaks, cur = [], [], []
    for ci, idx in enumerate(chs):
        imgs = np.stack([cv2.resize(V["rgb"][i], (W, H), interpolation=cv2.INTER_AREA) for i in idx]).astype(np.float32) / 255
        x = torch.from_numpy(imgs).permute(0, 3, 1, 2)[None].to(dev)
        torch.mps.synchronize()
        t0 = time.time()
        g, pose = model.inference(x)
        torch.mps.synchronize()
        dt = time.time() - t0
        times.append(dt)
        peaks.append(torch.mps.driver_allocated_memory() / 2**30)
        cur.append(torch.mps.current_allocated_memory() / 2**30)
        Tp = pose["extrinsic"][0].float().cpu().numpy()
        dc = g.harmonics[0, :, :, 0].float().cpu().numpy()
        rec["chunk"] += [ci] * len(idx)
        rec["view_idx"] += list(idx)
        rec["pred_T"].append(Tp)
        if "pts" in cap:
            rec["pix_xyz"].append(cap["pts"].astype(np.float16))
            if cap["conf"] is not None:
                rec["pix_conf"].append(cap["conf"].reshape(len(idx), H, W).astype(np.float16))
        q = g.rotations[0].float().cpu().numpy()      # xyzw (AnySplat's quaternion_to_matrix order)
        n = len(dc)
        rec["g_xyz"].append(g.means[0].float().cpu().numpy())
        rec["g_rgb"].append(np.clip(0.5 + 0.28209479 * dc, 0, 1))
        rec["g_scale"].append(g.scales[0].float().cpu().numpy())
        rec["g_quat"].append(np.concatenate([q[:, 3:], q[:, :3]], 1))
        rec["g_opac"].append(g.opacities[0].float().cpu().numpy())
        rec["g_chunk"].append(np.full(n, ci))
        print(f"chunk {ci + 1}/{len(chs)}: {len(idx)} views {sorted(set(V['cam'][idx]))} {dt:.2f} s, {n} gaussians, "
              f"mps {peaks[-1]:.2f} GB (tensors {cur[-1]:.2f})", flush=True)
        cap.clear()
        del g, pose, x
        torch.mps.empty_cache()
    a.out.mkdir(parents=True, exist_ok=True)
    meta = dict(model="anysplat", weights="lhjiang/anysplat (MIT)", size=[W, H], group=a.group, chunk=a.chunk,
                stride=a.stride, load_s=round(t_load, 1), chunk_s=[round(t, 3) for t in times],
                views_per_s=round(len(rec["chunk"]) / max(sum(times), 1e-9), 2), mps_peak_gb=round(max(peaks), 2), mps_tensors_gb=round(max(cur), 2),
                voxelize=not a.no_voxelize, half=a.half)
    out = dict(chunk=np.array(rec["chunk"]), view_idx=np.array(rec["view_idx"]), pred_T=np.concatenate(rec["pred_T"]),
               meta=json.dumps(meta))
    for k in ("pix_xyz", "pix_conf"):
        if rec[k]:
            out[k] = np.concatenate(rec[k])
    for k in ("g_xyz", "g_rgb", "g_scale", "g_quat", "g_opac", "g_chunk"):
        out[k] = np.concatenate(rec[k])
    np.savez(a.out / "pred.npz", **out)
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
