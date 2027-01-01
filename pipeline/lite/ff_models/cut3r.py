"""CUT3R (CVPR 2025; code + weights CC BY-NC-SA 4.0, non-commercial) on MPS: a recurrent state that takes one frame at
a time and returns that frame's metric point map and camera in the stream's frame, i.e. a scene that grows as frames
arrive (pipeline/lite/FF.md, "streaming").

Runs in its own venv (dashsplat-work/venvs/cut3r). One stream per lens (views in time order; the lenses of a Tesla rig
barely overlap, so a mixed stream is not what CUT3R was trained on), or one mixed stream (--group rig). Writes pred.npz
in ff_init's format (chunk = stream, view_idx, pred_T, pix_xyz, pix_conf) plus step_s (per-frame latency) and
step_t (drive time of each frame).

    PYTHONPATH=$W/third_party/CUT3R-8bc15dc $W/venvs/cut3r/bin/python pipeline/lite/ff_models/cut3r.py \
        --ckpt $W/ff/weights/cut3r/cut3r_512_dpt_4_64.pth --views $W/ff/views-20-25.npz --out $W/ff/cut3r
"""
import argparse, json, sys, time
from pathlib import Path

import cv2
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--views", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--group", default="lens", choices=["lens", "rig"])
    ap.add_argument("--size", default="512x336")
    ap.add_argument("--cams", default="")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--fp16", type=int, default=1)
    a = ap.parse_args()
    _load = torch.load
    torch.load = lambda *x, **k: _load(*x, **{**k, "weights_only": False})   # the ckpt pickles its config string
    sys.path.insert(0, str(a.ckpt.parent))
    from src.dust3r.model import ARCroco3DStereo
    import models.pos_embed as pe   # croco's module name inside CUT3R (src/croco on sys.path)

    def rope_forward(self, tokens, positions):
        """the pure-PyTorch RoPE2D fallback indexes a cos/sin table with the positions; CUT3R's pose token sits at
        position -1 (fine in the cuRoPE kernel, an out-of-bounds index here): compute cos/sin from the positions"""
        D = tokens.size(3) // 2
        inv = 1.0 / (self.base ** (torch.arange(0, D, 2, device=tokens.device).float() / D))

        def r1(x, p):
            f = p.float()[..., None] * inv
            f = torch.cat((f, f), -1)[:, None].to(x.dtype)
            return x * f.cos() + self.rotate_half(x) * f.sin()

        y, x = tokens.chunk(2, dim=-1)
        return torch.cat((r1(y, positions[:, :, 0]), r1(x, positions[:, :, 1])), dim=-1)

    pe.RoPE2D.forward = rope_forward
    from src.dust3r.utils.camera import pose_encoding_to_camera

    W, H = (int(x) for x in a.size.split("x"))
    dev = torch.device("mps")
    t_load = time.time()
    model = ARCroco3DStereo.from_pretrained(str(a.ckpt)).to(dev).eval()
    t_load = time.time() - t_load
    stamps = []
    orig_head = model._downstream_head

    def head(*x, **k):
        r = orig_head(*x, **k)
        torch.mps.synchronize()
        stamps.append(time.time())
        return r

    model._downstream_head = head

    V = np.load(a.views)
    tr = np.where(~V["held"])[0]
    tr = tr[np.argsort(V["t"][tr], kind="stable")]
    if a.cams:
        tr = tr[np.isin(V["cam"][tr], a.cams.split(","))]
    streams = [tr[::a.stride]] if a.group == "rig" else [tr[V["cam"][tr] == c][::a.stride] for c in dict.fromkeys(V["cam"][tr])]
    rec = dict(chunk=[], view_idx=[], pred_T=[], pix_xyz=[], pix_conf=[], step_s=[], step_t=[])
    peaks = []
    for si, idx in enumerate(streams):
        views = []
        for i in idx:
            im = cv2.resize(V["rgb"][i], (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 * 2 - 1
            img = torch.from_numpy(im).permute(2, 0, 1)[None].to(dev)
            views.append(dict(img=img, ray_map=torch.full((1, H, W, 6), torch.nan, device=dev),
                              true_shape=torch.tensor([[H, W]], device=dev), idx=int(i), instance=str(i),
                              camera_pose=torch.eye(4, device=dev)[None], img_mask=torch.tensor([True], device=dev),
                              ray_mask=torch.tensor([False], device=dev), update=torch.tensor([True], device=dev),
                              reset=torch.tensor([False], device=dev)))
        stamps.clear()
        torch.mps.synchronize()
        t0 = time.time()
        with torch.no_grad(), torch.autocast("mps", dtype=torch.float16, enabled=bool(a.fp16)):
            ress, _ = model.forward_recurrent(views, dev)
        st = np.diff(np.array([t0] + stamps))
        peaks.append(torch.mps.driver_allocated_memory() / 2**30)
        for j, (i, r) in enumerate(zip(idx, ress)):
            c2w = pose_encoding_to_camera(r["camera_pose"].float()).cpu().numpy()[0]
            pts = r["pts3d_in_self_view"].float().cpu().numpy()[0]           # (H, W, 3) camera frame
            P = pts @ c2w[:3, :3].T + c2w[:3, 3]                              # the stream's frame
            rec["chunk"].append(si)
            rec["view_idx"].append(int(i))
            rec["pred_T"].append(c2w)
            rec["pix_xyz"].append(P.astype(np.float16))
            rec["pix_conf"].append(r["conf_self"].float().cpu().numpy()[0].astype(np.float16))
            rec["step_s"].append(float(st[j]) if j < len(st) else np.nan)
            rec["step_t"].append(float(V["t"][i]))
        print(f"stream {si} ({sorted(set(V['cam'][idx]))}): {len(idx)} frames, {np.nanmean(st):.3f} s/frame, "
              f"mps {peaks[-1]:.2f} GB", flush=True)
        del ress, views
        torch.mps.empty_cache()
    a.out.mkdir(parents=True, exist_ok=True)
    meta = dict(model="cut3r", weights="cut3r_512_dpt_4_64.pth (CC BY-NC-SA 4.0)", size=[W, H], group=a.group,
                stride=a.stride, fp16=a.fp16, load_s=round(t_load, 1), s_per_frame=round(float(np.nanmean(rec["step_s"])), 3),
                fps=round(1 / float(np.nanmean(rec["step_s"])), 2), mps_peak_gb=round(max(peaks), 2), frames=len(rec["chunk"]))
    np.savez(a.out / "pred.npz", chunk=np.array(rec["chunk"]), view_idx=np.array(rec["view_idx"]),
             pred_T=np.stack(rec["pred_T"]), pix_xyz=np.stack(rec["pix_xyz"]), pix_conf=np.stack(rec["pix_conf"]),
             step_s=np.array(rec["step_s"]), step_t=np.array(rec["step_t"]), meta=json.dumps(meta))
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
