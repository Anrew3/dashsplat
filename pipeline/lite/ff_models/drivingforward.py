"""DrivingForward (AAAI 2025; MIT code, nuScenes-trained weights on Google Drive) on MPS, single-frame (SF) mode:
the depth net (ResNet-18 + volumetric surround fusion over the rig extrinsics) and the Gaussian net, per six-camera
timestep, without its CUDA rasteriser (we render with MetalSplat). Zero-shot on the Tesla rig.

Cameras map nuScenes -> Tesla: FRONT -> front, FRONT_LEFT -> left_pillar, FRONT_RIGHT -> right_pillar,
BACK_LEFT -> left_repeater, BACK_RIGHT -> right_repeater, BACK -> back. Input: our 724x469 pinholes resized to 640 wide
and centre-cropped to 640x352 (K adjusted). Extrinsics = cam-to-ego at the front view's time (from our poses, so the
lenses' clock offsets are included); ego axes are turned to nuScenes' (x forward, y left, z up).
Output pred.npz in ff_init's format with per-pixel gaussians in OUR world frame already (pred_T = our T, so the
Sim(3) of ff_init convert is the identity): g_* (native) and pix_xyz (points).

    PYTHONPATH=$W/ff/shims:$W/third_party/DrivingForward-5d0a2c7 $W/venvs/anysplat/bin/python \
        pipeline/lite/ff_models/drivingforward.py --weights $W/ff/weights/drivingforward/weights/weights_SF \
        --src $W/third_party/DrivingForward-5d0a2c7 --views $W/ff/views-20-25.npz --out $W/ff/drivingforward
"""
import argparse, json, sys, time, types
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

NUSC = ["front", "left_pillar", "right_pillar", "left_repeater", "right_repeater", "back"]
H_IN, W_IN = 352, 640


def stub_packages(src):
    """import network / models.gaussian.gaussian_network without models/__init__ (dataset, nuscenes devkit) and
    without the CUDA rasteriser"""
    for name, path in (("models", src / "models"), ("models.gaussian", src / "models/gaussian")):
        m = types.ModuleType(name)
        m.__path__ = [str(path)]
        sys.modules[name] = m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--views", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--step-stride", type=int, default=3, help="use every k-th front training view as a timestep")
    ap.add_argument("--pix-stride", type=int, default=2, help="keep every k-th pixel's gaussian (memory)")
    a = ap.parse_args()
    sys.path.insert(0, str(a.src))
    stub_packages(a.src)
    from network import DepthNetwork
    from models.gaussian.gaussian_network import GaussianNetwork

    cfg = yaml.safe_load((a.src / "configs/nuscenes/main.yaml").read_text())
    cfg["model"]["novel_view_mode"] = "SF"
    cfg["model"]["weights_init"] = False
    cfg["training"]["frame_ids"] = [0]
    cfg["data"]["num_cams"] = 6
    cfg["training"]["batch_size"] = 1
    dev = torch.device("mps")
    t_load = time.time()
    dnet = DepthNetwork(cfg)
    gnet = GaussianNetwork(rgb_dim=3, depth_dim=1)
    for net, f in ((dnet, "depth_net.pth"), (gnet, "gs_net.pth")):
        sd = torch.load(a.weights / f, map_location="cpu")
        sd = {k: v for k, v in sd.items() if k in net.state_dict()}
        missing = net.load_state_dict(sd, strict=False)
        print(f, "missing", len(missing.missing_keys), "unexpected", len(missing.unexpected_keys))
    dnet, gnet = dnet.to(dev).eval(), gnet.to(dev).eval()
    t_load = time.time() - t_load
    tr = cfg["training"]
    min_disp, max_disp = 1 / tr["max_depth"], 1 / tr["min_depth"]

    V = np.load(a.views)
    T, K, t_v, cams, held = V["T"], V["K"], V["t"], V["cam"], V["held"]
    # ego axes: ours -> nuScenes. We use the front camera's frame: nuScenes ego x = cam z (forward), y = -cam x, z = -cam y
    A = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)
    fronts = list(np.where((cams == "front") & ~held)[0][::a.step_stride])
    if a.max_steps:
        fronts = fronts[:a.max_steps]
    rec = dict(chunk=[], view_idx=[], pred_T=[], pix_xyz=[], pix_valid=[], pix_rgb=[], g_xyz=[], g_rgb=[], g_scale=[], g_quat=[], g_opac=[], g_chunk=[])
    times, peaks = [], []
    for si, fi in enumerate(fronts):
        group = []
        for c in NUSC:
            cand = np.where((cams == c) & ~held)[0]
            j = cand[np.argmin(np.abs(t_v[cand] - t_v[fi]))]
            if abs(t_v[j] - t_v[fi]) > 0.3:
                break
            group.append(j)
        if len(group) < 6:
            continue
        ego = T[fi] @ np.linalg.inv(A)                      # world-from-ego (nuScenes axes), at the front camera
        imgs, Ks, ext, vals = [], [], [], []
        for j in group:
            s = W_IN / V["rgb"].shape[2]
            im = cv2.resize(V["rgb"][j], (W_IN, round(V["rgb"].shape[1] * s)), interpolation=cv2.INTER_AREA)
            y0 = (im.shape[0] - H_IN) // 2
            imgs.append(im[y0:y0 + H_IN])
            vm = cv2.resize(V["valid"][j].astype(np.uint8), (W_IN, im.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            vals.append(vm[y0:y0 + H_IN])
            Kj = K[j].copy()
            Kj[:2] *= s
            Kj[1, 2] -= y0
            Ks.append(Kj)
            ext.append(np.linalg.inv(ego) @ T[j])           # cam-to-ego
        x = torch.from_numpy(np.stack(imgs)).float().permute(0, 3, 1, 2)[None].to(dev) / 255
        inputs = {("color_aug", 0, 0): x, ("color", 0, 0): x, "mask": torch.ones(1, 6, 1, H_IN, W_IN, device=dev)}
        ext_t = torch.tensor(np.stack(ext), dtype=torch.float32)[None].to(dev)
        inputs["extrinsics"], inputs["extrinsics_inv"] = ext_t, torch.inverse(ext_t)
        for sc in range(5):
            Ksc = np.stack(Ks).copy()
            Ksc[:, :2] /= 2 ** sc
            K4 = np.tile(np.eye(4), (6, 1, 1))
            K4[:, :3, :3] = Ksc
            inputs[("K", sc)] = torch.tensor(K4, dtype=torch.float32)[None].to(dev)
            inputs[("inv_K", sc)] = torch.inverse(inputs[("K", sc)])
        torch.mps.synchronize()
        t0 = time.time()
        with torch.no_grad():
            out = dnet(inputs)
            res = []
            for c in range(6):
                disp = torch.nn.functional.interpolate(out[("cam", c)][("disp", 0)], [H_IN, W_IN], mode="bilinear", align_corners=False)
                depth = 1 / (min_disp + (max_disp - min_disp) * disp) * inputs[("K", 0)][:, c, 0:1, 0:1].unsqueeze(2) / cfg["training"]["focal_length_scale"]
                rot, scl, opa, sh = gnet(x[:, c], depth, out[("cam", c)][("img_feat", 0, 0)])
                res.append((depth, rot, scl, opa, sh))
        torch.mps.synchronize()
        dt = time.time() - t0
        times.append(dt)
        peaks.append(torch.mps.driver_allocated_memory() / 2**30)
        for c, (j, (depth, rot, scl, opa, sh)) in enumerate(zip(group, res)):
            d = depth[0, 0].cpu().numpy()
            Kj = Ks[c]
            yy, xx = np.mgrid[:H_IN, :W_IN]
            Xc = np.stack([(xx + 0.5 - Kj[0, 2]) / Kj[0, 0] * d, (yy + 0.5 - Kj[1, 2]) / Kj[1, 1] * d, d], -1)
            P = Xc @ T[j][:3, :3].T + T[j][:3, 3]          # our world frame
            rec["chunk"].append(si)
            rec["view_idx"].append(int(j))
            rec["pred_T"].append(T[j])
            rec["pix_xyz"].append(P.astype(np.float16))
            rec["pix_valid"].append(vals[c])
            rec["pix_rgb"].append(imgs[c])
            ps = a.pix_stride
            sel = (slice(None, None, ps), slice(None, None, ps))
            vs = vals[c][sel].reshape(-1)
            q = rot[0].permute(1, 2, 0).cpu().numpy()[sel].reshape(-1, 4)       # wxyz, camera frame
            from scipy.spatial.transform import Rotation
            Rw = Rotation.from_matrix(T[j][:3, :3]) * Rotation.from_quat(np.concatenate([q[:, 1:], q[:, :1]], 1))
            qw = Rw.as_quat()
            dc = sh[0][:, 0, 0, :, 0].cpu().numpy().reshape(H_IN, W_IN, 3)[sel].reshape(-1, 3)
            rec["g_xyz"].append(P[sel].reshape(-1, 3)[vs])
            rec["g_rgb"].append(np.clip(0.5 + 0.28209479 * dc, 0, 1)[vs])
            rec["g_scale"].append(scl[0].permute(1, 2, 0).cpu().numpy()[sel].reshape(-1, 3)[vs] * ps)
            rec["g_quat"].append(np.concatenate([qw[:, 3:], qw[:, :3]], 1)[vs])
            rec["g_opac"].append(opa[0, 0].cpu().numpy()[sel].reshape(-1)[vs])
            rec["g_chunk"].append(np.full(int(vs.sum()), si))
        print(f"step {si + 1}/{len(fronts)} t={t_v[fi]:.2f}: {dt:.3f} s, mps {peaks[-1]:.2f} GB, depth median "
              f"{np.median(res[0][0].cpu().numpy()):.1f} m (front)", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    meta = dict(model="drivingforward", weights="weights_SF (nuScenes; MIT code, weights licence not stated)", size=[W_IN, H_IN],
                load_s=round(t_load, 1), s_per_step=round(float(np.mean(times)), 3), steps=len(times),
                mps_peak_gb=round(max(peaks), 2))
    out = dict(chunk=np.array(rec["chunk"]), view_idx=np.array(rec["view_idx"]), pred_T=np.stack(rec["pred_T"]),
               pix_xyz=np.stack(rec["pix_xyz"]), pix_valid=np.stack(rec["pix_valid"]), pix_rgb=np.stack(rec["pix_rgb"]),
               meta=json.dumps(meta))
    for k in ("g_xyz", "g_rgb", "g_scale", "g_quat", "g_opac", "g_chunk"):
        out[k] = np.concatenate(rec[k])
    np.savez(a.out / "pred.npz", **out)
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
