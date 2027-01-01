"""Per-pixel source quality q for the lite tier (V9): "which camera saw this bit of the world best".

The cameras are not equal (HW4: front 2896 px wide, the five fisheyes 1448; fisheye periphery stretched and soft;
wet-road reflections change with the viewing angle), but a fixed "front first" rule fails where the front cannot see
well (hood-occluded first metres, grazing far road, adjacent lanes / shoulders / curbs, turns). So every candidate
pixel gets a measured effective resolution, the 1-sigma footprint (metres on the ground, or pinhole pixels for the
splat fit) of everything that blurs or misplaces it:

  sampling     the pixel footprint (1/sqrt(12) px) mapped through the local Jacobian of the ground-to-image map
               (ground sampling distance: falls with range and with grazing angle, and per lens with its focal length)
  optics       lens blur growing towards the image corner, b0 (1 + k r^2) px (r = 1 at the corner): fisheye periphery
  motion blur  the image displacement of the point over the exposure time (camera translation and rotation),
               a box of that length (sigma = len / sqrt(12))
  calibration  per-lens rotation sigma x focal (px), time-offset sigma x the image speed of the point, mount
               position sigma (m): from calib/sync.json (a refined rig) or the calibration library entry of the rig's
               profile (pipeline/common/caliblib.py), floors otherwise

Ground (atlas): the image-space blur (sampling, optics, rotation sigma) is an isotropic covariance s2 I in pixels,
mapped to the ground with J^-1; motion and time-offset are ground displacements m (J^-1 du) added as m m^T; position
sigma as sigma^2 I. q = -log(sqrt(largest eigenvalue)) (metres, worst direction), minus a specular penalty
beta * max(0, log(sin 25 deg / sin elevation)) for grazing rays (wet-road reflections are view dependent).

Splats (pinhole pixels): blur = hypot(resampling, optics, motion, calibration) in pinhole px; weight
w = clamp(b_ref / blur, w_min, 1) with b_ref the 25th percentile over the training pixels (never 0: side views pin
depth).
"""
import json
import math
from pathlib import Path

import numpy as np

EXPOSURE_S = 0.003        # assumed exposure time (daylight; not in the footage metadata)
OPT_B0, OPT_K = 0.5, 2.0  # lens blur sigma at the centre (px) and its growth to the corner
SPEC_BETA = 0.5
SPEC_ELEV = math.sin(math.radians(25.0))
FLOOR = dict(rot=math.radians(0.1), time=0.001, pos=0.01)


def lens_sigmas(root, rig, log=print, rig_check="time"):
    """cam -> dict(rot rad, time s, pos m, src): calib/sync.json of a refined rig (last round, per-lens offset
    sigma), else the calibration library entry whose profile matches calib/rig.json's, else the floors."""
    root = Path(root)
    out = {c: dict(FLOOR, src="floor") for c in rig}
    try:
        prof = json.loads((root / "calib/rig.json").read_text()).get("profile")
    except Exception:  # noqa: BLE001
        prof = None
    lib = Path(__file__).resolve().parents[2] / "calib/library"
    for p in sorted(lib.glob("*.json")) if prof else []:
        try:
            e = json.loads(p.read_text())
        except Exception:  # noqa: BLE001
            continue
        if e.get("profile") != prof:
            continue
        from pipeline.common.caliblib import rot_from_vec
        for c, s in e.get("cameras", {}).items():
            if c not in out:
                continue
            rot = max(FLOOR["rot"], float(np.mean([r["sigma"] for r in s["t_ego_cam"]["rotvec"]])))
            tim = max(FLOOR["time"], float(s["time_offset_s"]["sigma"]))
            pos = max(FLOOR["pos"], float(np.mean([r["sigma"] for r in s["t_ego_cam"]["translation"]])))
            # the rig in use may not be the library's (e.g. an unrefined prior): its clock offset's distance from the
            # library mean is an error of the rig and widens the sigma (hf-v3's prior rig: back clock 478 ms off =
            # 9.5 m at 20 m/s). rig_check "all" does the same for rotation / position (off by default: the lite
            # front pitch is re-estimated from the lanes, and rigs refined against other poses differ by design)
            cam = rig[c]
            dt = abs(float(cam.time_offset_s or 0.0) - float(s["time_offset_s"]["mean"]))
            R_lib = rot_from_vec([r["mean"] for r in s["t_ego_cam"]["rotvec"]])
            cosang = (np.trace(cam.T_ego_cam[:3, :3] @ R_lib.T) - 1) / 2
            dang = float(np.arccos(np.clip(cosang, -1, 1)))
            dpos = float(np.linalg.norm(cam.T_ego_cam[:3, 3] - np.array([r["mean"] for r in s["t_ego_cam"]["translation"]])))
            if rig_check != "all":
                dang = dpos = 0.0      # rotation / position: rigs refined against other poses differ by design
            if not rig_check:
                dt = 0.0
            out[c] = dict(rot=float(np.hypot(rot, dang)), time=float(np.hypot(tim, dt)), pos=float(np.hypot(pos, dpos)),
                          src=f"library:{p.stem}", rig_vs_library=dict(dt_ms=round(dt * 1e3, 1), drot_deg=round(math.degrees(dang), 2),
                                                                     dpos_m=round(dpos, 3)))
        break
    sp = root / "calib/sync.json"
    if sp.exists():
        try:
            rounds = json.loads(sp.read_text()).get("rounds", [])
            offs = rounds[-1].get("offsets", {}) if rounds else {}
            for c, o in offs.items():
                if c in out and o.get("sigma") is not None:
                    out[c]["time"] = max(FLOOR["time"], float(o["sigma"]) / 1000.0)
                    out[c]["src"] += "+sync"
        except Exception:  # noqa: BLE001
            pass
    log("lens sigmas: " + ", ".join(f"{c} rot {math.degrees(s['rot']):.2f} deg, t {s['time'] * 1e3:.1f} ms ({s['src']})"
                                    for c, s in out.items()))
    return out


def radius2(uv, cam):
    cx, cy = cam.width / 2, cam.height / 2
    return (((uv[..., 0] - cx) / cx) ** 2 + ((uv[..., 1] - cy) / cy) ** 2) / 2


def _jac(uv, h):
    a = np.gradient(uv[..., 0], h, axis=1)   # du/dx
    b = np.gradient(uv[..., 0], h, axis=0)   # du/dy
    c = np.gradient(uv[..., 1], h, axis=1)   # dv/dx
    d = np.gradient(uv[..., 1], h, axis=0)   # dv/dy
    return a, b, c, d


def ground_quality(cam, uv, uv_a, uv_b, Xw, C, h, sig, exposure_s=EXPOSURE_S, b0=OPT_B0, k=OPT_K, beta=SPEC_BETA,
                   parts=False):
    """q (K, K) on a coarse ground node grid (spacing h m). uv: projection at the frame time, uv_a / uv_b at
    -/+ exposure / 2. Returns q, or (q, dict of the per-term metres) with parts=True."""
    a, b, c, d = _jac(uv, h)
    det = a * d - b * c
    det = np.where(np.abs(det) > 1e-9, det, 1e-9)
    # J^-1 = [[d, -b], [-c, a]] / det
    i00, i01, i10, i11 = d / det, -b / det, -c / det, a / det
    s_px2 = 1.0 / 12 + (b0 * (1 + k * radius2(uv, cam))) ** 2 + (sig["rot"] * cam.params[0]) ** 2
    # isotropic image covariance through J^-1: s2 J^-1 J^-T
    p = s_px2 * (i00 * i00 + i01 * i01)
    q_ = s_px2 * (i00 * i10 + i01 * i11)
    r = s_px2 * (i10 * i10 + i11 * i11)
    lam0 = (p + r) / 2 + np.sqrt(((p - r) / 2) ** 2 + q_ * q_)
    du = uv_b - uv_a
    mx = i00 * du[..., 0] + i01 * du[..., 1]
    my = i10 * du[..., 0] + i11 * du[..., 1]
    ft = (sig["time"] / max(exposure_s, 1e-6)) ** 2 + 1.0 / 12   # time-offset displacement + motion box
    p = p + ft * mx * mx + sig["pos"] ** 2
    q_ = q_ + ft * mx * my
    r = r + ft * my * my + sig["pos"] ** 2
    lam = (p + r) / 2 + np.sqrt(((p - r) / 2) ** 2 + q_ * q_)
    res = np.sqrt(np.maximum(lam, 1e-12))
    rng = np.linalg.norm(Xw - C[None, None, :], axis=-1)
    sin_e = np.clip((C[2] - Xw[..., 2]) / np.maximum(rng, 1e-6), 1e-3, 1)
    spec = beta * np.maximum(0.0, np.log(SPEC_ELEV / sin_e))
    q = -np.log(res) - spec
    if not parts:
        return q
    return q, dict(res_m=res, motion_m=np.hypot(mx, my), spec=spec, image_m=np.sqrt(np.maximum(lam0, 0)))


# ----------------------------------------------------------------------------- splat pinholes
def pinhole_blur(cam, K, native_size, grid_size, depth, vel_c, omg_c, sig, exposure_s=EXPOSURE_S, b0=OPT_B0, k=OPT_K):
    """Blur sigma (pinhole px) per pixel of a virtual pinhole view (H, W) whose target is the native image reduced
    to grid_size and resampled. depth: z (m) per pinhole pixel (0 = unknown -> 20 m); vel_c / omg_c: camera velocity
    (m/s) and angular velocity (rad/s) in camera coordinates."""
    from pipeline.common.rig import undistort_maps
    W, H = grid_size
    mx, my, _ = undistort_maps(cam, K, (W, H))
    ok = mx >= 0
    red = W / native_size[0]
    gx, gy = np.where(ok, mx * red, np.nan), np.where(ok, my * red, np.nan)
    a, b = np.gradient(gx, axis=1), np.gradient(gx, axis=0)
    c, d = np.gradient(gy, axis=1), np.gradient(gy, axis=0)
    s1 = a * a + b * b + c * c + d * d
    det = a * d - b * c
    smin = np.sqrt(np.maximum((s1 - np.sqrt(np.maximum(s1 * s1 - 4 * det * det, 0))) / 2, 1e-9))   # grid px / pinhole px
    samp = np.maximum(1.0, 1.0 / smin)            # < 1 grid px per pinhole px: the target is upsampled (soft)
    r2 = radius2(np.stack([np.nan_to_num(mx), np.nan_to_num(my)], -1), cam)
    opt = b0 * (1 + k * r2) * red / smin          # native px -> pinhole px
    f = K[0, 0]
    yy, xx = np.mgrid[:H, :W]
    x = (xx + 0.5 - K[0, 2]) / f
    y = (yy + 0.5 - K[1, 2]) / f
    Z = np.where(depth > 0.5, depth, 20.0)
    vx, vy, vz = vel_c
    wx, wy, wz = omg_c
    u_dot = f * ((x * vz - vx) / Z + x * y * wx - (1 + x * x) * wy + y * wz)
    v_dot = f * ((y * vz - vy) / Z + (1 + y * y) * wx - x * y * wy - x * wz)
    speed = np.hypot(u_dot, v_dot)                # pinhole px / s
    mot = speed * exposure_s / math.sqrt(12)
    cal = np.hypot(sig["rot"] * f, speed * sig["time"])
    blur = np.sqrt(samp ** 2 + opt ** 2 + mot ** 2 + cal ** 2)
    return np.where(ok & np.isfinite(blur), blur, np.inf).astype(np.float32)   # lens edge (no neighbours): worst
