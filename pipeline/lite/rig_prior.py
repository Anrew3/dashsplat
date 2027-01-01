#!/usr/bin/env python3
"""Approximate Tesla Model Y HW4 camera rig (calib/rig.json) for footage without a calibration.

    python -m pipeline.lite.rig_prior --root $RS                 # prior + masks + ground refinement
    python -m pipeline.lite.rig_prior --root $RS --no-refine     # prior + masks only
    python -m pipeline.lite.rig_prior --root $RS --overlay out.png --overlay-t 20,30,95

THIS RIG IS APPROXIMATE. It is not a calibration: no features are matched and nothing is bundle adjusted.

1. Lenses. All six are equidistant fisheyes (OPENCV_FISHEYE, one distortion term k1). Focal length and k1 per
   lens are solved so the model's horizontal and vertical sensor-edge angles equal the ones a full bundle
   adjustment found for the same HW4 lenses on a Model 3 (pipeline/calib/REPORT.md, "Sensor H x V"): front
   46.2 x 29.6 deg, back 180.3 x 113.6, pillars 83.3 x 52.5, repeaters 83.25 x 52.5. Principal point = image
   centre. The front f comes out at 3659 px; the published value is 3638.7 px (research/01).
2. Mounts. Rear axle centre on the ground is the ego origin (x forward, y left, z up). Positions start from the
   same Model 3 fit, raised for the taller Model Y body (+0.18 m roof, about +0.07 m ride height): front
   windshield +0.15 m, B-pillars +0.14 m, fender repeaters +0.07 m, rear (plate light on the tailgate) +0.20 m.
   Yaw / pitch / roll start from the Model 3 fit.
3. Masks. Dark borders, the dataset's own blacked-out plate region in the rear camera and visible bodywork are
   found from the temporal median and standard deviation of moving keyframes (pixels that are near black, or do
   not change while the car moves, connected to the image border), then eroded by 1.5 % of the width.
4. Refinement (photometric, on the flat ground of the dead-reckoned trajectory, z = 0). The front lens's yaw,
   pitch and height are fitted by making the bird's-eye view (BEV) of the road ahead agree with the BEV of the
   same road seen again by the front camera 6 m later (metric scale comes from the speed telemetry, so camera
   height is observable). Each other lens's yaw, pitch and roll are then fitted by making its ground BEV agree
   with the front camera's BEV of the same patch of road from an earlier keyframe. Images are high-passed and
   compared with normalised cross-correlation (NCC); Nelder-Mead from the prior. Ground that is not flat,
   vehicles on the road and speedometer scale error all bias the result.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common import rig as crig  # noqa: E402

CAMS = ["front", "back", "left_pillar", "right_pillar", "left_repeater", "right_repeater"]
SIZES = {"front": (2896, 1876), **{c: (1448, 938) for c in CAMS[1:]}}
# full sensor angles (deg, edge to edge through the principal point), HW4 lenses, pipeline/calib/REPORT.md
SENSOR_DEG = {"front": (46.2, 29.6), "back": (180.3, 113.6), "left_pillar": (83.0, 52.3),
              "right_pillar": (83.6, 52.7), "left_repeater": (83.3, 52.5), "right_repeater": (83.2, 52.5)}
# Model Y mounts (m, ego frame) and Model-3-fitted orientation (deg: yaw left+, pitch up+, roll)
MOUNT = {
    "front": ((1.75, 0.04, 1.45), (-0.4, 0.0, -0.4)),
    "back": ((-0.98, 0.05, 1.04), (179.2, -33.3, -1.0)),
    "left_pillar": ((0.95, 0.72, 1.40), (70.3, -4.1, 0.1)),
    "right_pillar": ((0.95, -0.72, 1.40), (-68.8, -4.4, -0.2)),
    "left_repeater": ((2.39, 0.93, 0.80), (142.8, -4.8, 0.3)),
    "right_repeater": ((2.40, -0.92, 0.80), (-141.8, -3.1, 0.4)),
}
# effective rolling-shutter readout (s), same HW4 sensors (pipeline/calib/REPORT.md)
READOUT = {"front": 0.0140, "back": 0.0178, "left_pillar": 0.0163, "right_pillar": 0.0150,
           "left_repeater": 0.0171, "right_repeater": 0.0157}
PROFILE = "hw4-modely"
FRONT_REFINE_HEIGHT = True  # hw4-modely: speed telemetry makes the front height observable

# ----------------------------------------------------------------------------- profile hw3-app
# Tesla mobile-app exports of an HW3 Model 3: four cameras, every file 724x470 (the app's output size, not the
# 1280x960 sensor; how the app maps sensor to file is unknown, so square pixels and a centred principal point are
# assumed). Lens priors from published nominal FOVs and the images themselves (horizon rows, see docs/HW3.md):
#   front  HW3 main camera, nominal 50 deg HFOV -> pinhole f = 362 / tan(25 deg) = 776 px, no distortion term;
#          pitch from the horizon row (~250 of 470, below the centre: looks up ~1 deg), height 1.40 m.
#   repeaters  equidistant fisheye, ~80 deg HFOV (f 520 px, k1 -0.08 like the HW4 repeaters), horizon row ~245.
#   back   equidistant fisheye, ~135 deg HFOV (f 310 px), horizon row ~100 -> pitch about -25 deg.
# Mounts (x, y, z, ego frame, rear axle on the ground) are the Model 3 positions from pipeline/calib/REPORT.md, the
# front raised to 1.40 m. fisheye params = [f, f, cx, cy, k1, k2, k3, k4]; pinhole OPENCV = [f, f, cx, cy, k1, k2,
# p1, p2]. pipeline/lite/vo.py refines lenses and the front orientation from the footage (see its docstring).
HW3APP_CAMS = ["front", "back", "left_repeater", "right_repeater"]
HW3APP_SIZES = {c: (724, 470) for c in HW3APP_CAMS}
HW3APP_LENS = {"front": ("OPENCV", 776.0, 0.0), "back": ("OPENCV_FISHEYE", 310.0, -0.02),
               "left_repeater": ("OPENCV_FISHEYE", 520.0, -0.08),
               "right_repeater": ("OPENCV_FISHEYE", 520.0, -0.08)}
HW3APP_MOUNT = {
    "front": ((1.72, 0.04, 1.40), (0.0, 1.1, 0.0)),
    "back": ((-0.98, 0.05, 0.84), (180.0, -25.0, 0.0)),
    "left_repeater": ((2.39, 0.91, 0.73), (142.8, -2.0, 0.0)),
    "right_repeater": ((2.40, -0.90, 0.73), (-141.8, -2.0, 0.0)),
}
HW3APP_READOUT = {c: 0.0 for c in HW3APP_CAMS}
# Bodywork / rim polygons (pixels of the 724x470 file, invalid inside), drawn on frames at 12.5 and 16.7 s: the
# temporal-statistics masks of build_mask() miss the grey body, mirrors and the white rear plate frame here.
HW3APP_MASK_POLYS = {
    "front": [[(0, 390), (724, 390), (724, 470), (0, 470)]],
    "back": [[(0, 345), (150, 352), (360, 360), (560, 365), (724, 360), (724, 470), (0, 470)],
             [(0, 0), (724, 0), (724, 130), (690, 80), (620, 30), (520, 8), (360, 4), (220, 8), (110, 30),
              (40, 70), (0, 110)]],
    "left_repeater": [[(0, 0), (205, 0), (200, 35), (180, 58), (60, 62), (20, 75), (15, 150), (35, 300),
                       (60, 470), (0, 470)]],
    "right_repeater": [[(510, 0), (724, 0), (724, 470), (680, 470), (690, 300), (700, 150), (705, 80),
                        (650, 75), (530, 62), (512, 40)]],
}  # unknown for the app output; treated as global shutter


def set_profile(name):
    """Switch the module tables to another rig profile ("hw4-modely" default, "hw3-app")."""
    global CAMS, SIZES, MOUNT, READOUT, PROFILE, REGION, FRONT_REFINE_HEIGHT
    if name == "hw4-modely":
        return
    if name != "hw3-app":
        raise ValueError(name)
    CAMS, SIZES, MOUNT, READOUT, PROFILE = HW3APP_CAMS, HW3APP_SIZES, HW3APP_MOUNT, HW3APP_READOUT, name
    FRONT_REFINE_HEIGHT = False  # no speed telemetry: the VO scale itself comes from the front height prior
    REGION = dict(REGION, back=(-12.0, -3.0, -3.0, 3.0), left_repeater=(-8.0, 0.0, 1.5, 5.0),
                  right_repeater=(-8.0, 0.0, -5.0, -1.5))


# ----------------------------------------------------------------------------- geometry
def equidistant_fit(size, sensor_deg):
    """f, k1 with r = f * th * (1 + k1 th^2) hitting both half-angles at the half-width / half-height."""
    (w, h), (H, V) = size, sensor_deg
    a, b = np.radians(H) / 2, np.radians(V) / 2
    # (w/2) / (h/2) = a (1 + k a^2) / (b (1 + k b^2))  ->  linear in k
    R = w / h
    k = (R * b - a) / (a ** 3 - R * b ** 3)
    f = (h / 2) / (b * (1 + k * b * b))
    return float(f), float(k)


def intrinsics(cam):
    w, h = SIZES[cam]
    if PROFILE == "hw3-app":
        _, f, k = HW3APP_LENS[cam]
        return [f, f, w / 2, h / 2, k, 0.0, 0.0, 0.0]
    f, k = equidistant_fit((w, h), SENSOR_DEG[cam])
    return [f, f, w / 2, h / 2, k, 0.0, 0.0, 0.0]


def T_ego_cam(xyz, yaw, pitch, roll):
    """Camera (x right, y down, z forward) to ego (x fwd, y left, z up). yaw left+, pitch up+, roll about the
    optical axis (clockwise in the image positive), degrees."""
    y, p, r = np.radians([yaw, pitch, roll])
    zc = np.array([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), np.sin(p)])
    xc = np.array([np.sin(y), -np.cos(y), 0.0])
    yc = np.cross(zc, xc)
    cr, sr = np.cos(r), np.sin(r)
    xr, yr = cr * xc + sr * yc, -sr * xc + cr * yc
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = xr, yr, zc, xyz
    return T


def spec(cam, mount, mask_name):
    xyz, (yaw, pitch, roll) = mount
    w, h = SIZES[cam]
    model = HW3APP_LENS[cam][0] if PROFILE == "hw3-app" else "OPENCV_FISHEYE"
    return dict(model=model, width=w, height=h, params=intrinsics(cam),
                T_ego_cam=T_ego_cam(np.array(xyz, float), yaw, pitch, roll).tolist(),
                time_offset_s=0.0, rs_readout_s=READOUT[cam], mask=mask_name,
                prior=dict(xyz=list(map(float, xyz)), ypr_deg=[float(yaw), float(pitch), float(roll)]))


# ----------------------------------------------------------------------------- masks
def keyframes(root):
    return json.loads((root / "depth/keyframes.json").read_text())["frames"]


def frame_path(root, cam, n):
    return root / "data/drive/frames" / cam / f"{n:06d}.jpg"


def build_mask(root, cam, nframes=40):
    import cv2
    if PROFILE == "hw3-app":
        w, h = SIZES[cam]
        good = np.full((h, w), 255, np.uint8)
        for poly in HW3APP_MASK_POLYS[cam]:
            cv2.fillPoly(good, [np.array(poly, np.int32)], 0)
        return cv2.erode(good, np.ones((5, 5), np.uint8))
    rows = [e for e in keyframes(root)[cam] if e["speed"] > 3]
    rows = rows[:: max(1, len(rows) // nframes)][:nframes]
    w, h = SIZES[cam]
    sw, sh = w // 8, h // 8
    a = np.stack([cv2.resize(cv2.imread(str(frame_path(root, cam, e["n"])), cv2.IMREAD_GRAYSCALE), (sw, sh),
                             interpolation=cv2.INTER_AREA).astype(np.float32) for e in rows])
    med, sd = np.median(a, 0), a.std(0)
    bad = ((med < 14) | ((sd < 7) & (med < 100))).astype(np.uint8)
    n, lab = cv2.connectedComponents(bad, connectivity=4)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    bad = np.isin(lab, list(border)) & (lab > 0)
    # only big border blobs: small static patches (e.g. overcast sky corners) stay valid
    out = np.zeros_like(bad)
    n2, lab2, st, _ = cv2.connectedComponentsWithStats(bad.astype(np.uint8), connectivity=4)
    for i in range(1, n2):
        if st[i, cv2.CC_STAT_AREA] > 0.004 * sw * sh:
            out |= lab2 == i
    good = cv2.resize((~out).astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST)
    e = int(0.015 * w) | 1
    good = cv2.erode(good, np.ones((e, e), np.uint8))
    return good


# ----------------------------------------------------------------------------- refinement
class Views:
    """High-passed grayscale keyframes (front at half resolution) + trajectory, for BEV sampling."""

    def __init__(self, root):
        self.root = Path(root)
        self.kf = keyframes(self.root)
        self.traj = crig.Trajectory(self.root / "poses/ego.npz")
        self.cache = {}
        self.t = {c: np.array([e["t"] for e in self.kf[c]]) for c in self.kf}
        tl = np.load(self.root / "data/drive/timeline.npz")
        self.tl_t = tl["t"]
        self.odo = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(tl["x"]), np.diff(tl["y"])))])

    def odo_at(self, t):
        return np.interp(t, self.tl_t, self.odo)

    def t_at_odo(self, o):
        return float(np.interp(o, self.odo, self.tl_t))

    def nearest(self, cam, t):
        i = int(np.argmin(abs(self.t[cam] - t)))
        return self.kf[cam][i]

    def image(self, cam, n):
        key = (cam, n)
        if key not in self.cache:
            import cv2
            im = cv2.imread(str(frame_path(self.root, cam, n)), cv2.IMREAD_GRAYSCALE).astype(np.float32)
            s = 2 if cam == "front" else 1
            if s > 1:
                im = cv2.resize(im, (im.shape[1] // s, im.shape[0] // s), interpolation=cv2.INTER_AREA)
            hp = im - cv2.GaussianBlur(im, (0, 0), 6)
            if len(self.cache) > 200:
                self.cache.clear()
            self.cache[key] = (hp, s)
        return self.cache[key]

    def bev(self, cam_obj, cam, entry, Xw):
        """Sample the high-passed image at world points Xw (N,3); returns values (NaN where not seen)."""
        import cv2
        hp, s = self.image(cam, entry["n"])
        t = entry["t"]
        T = self.traj.T_world_ego(np.array(t)) @ cam_obj.T_ego_cam
        v = None
        for _ in range(2):  # rolling shutter: pose at the row time, one fixed-point step
            if v is not None:
                Tw = self.traj.T_world_ego(cam_obj.row_time(t, v)) @ cam_obj.T_ego_cam
                Ti = np.linalg.inv(Tw)
                Xc = np.einsum("nij,nj->ni", Ti[:, :3, :3], Xw) + Ti[:, :3, 3]
            else:
                Ti = np.linalg.inv(T)
                Xc = Xw @ Ti[:3, :3].T + Ti[:3, 3]
            uv, ok = cam_obj.project(Xc)
            v = np.clip(uv[:, 1], 0, cam_obj.height)
        ok &= Xc[:, 2] > 0.1 * np.linalg.norm(Xc, axis=1)  # stay inside ~84 deg of the axis
        m = uv / s - 0.5
        val = bilinear(hp, m)
        val[~ok] = np.nan
        return val


def bilinear(img, xy):
    """Sample img at zero-centred array coordinates xy (N,2); NaN outside."""
    h, w = img.shape
    x, y = xy[:, 0], xy[:, 1]
    ok = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (y >= 0) & (x < w - 1) & (y < h - 1)
    x, y = np.where(ok, x, 0), np.where(ok, y, 0)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = x - x0, y - y0
    v = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
         + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)
    return np.where(ok, v, np.nan)


def ncc(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 500:
        return 0.0, int(ok.sum())
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9)), int(ok.sum())


def ground_grid(T_world_ego, x0, x1, y0, y1, step):
    xs, ys = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    P = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size), np.ones(xs.size)], 1)
    return (P @ T_world_ego.T)[:, :3]


# region (ego frame at the target time, metres) of flat ground each lens sees well, and look-ahead used to pick
# the front reference keyframe
REGION = {
    "front": (7.0, 22.0, -4.0, 4.0),
    "back": (-16.0, -4.0, -4.0, 4.0),
    "left_pillar": (-1.0, 6.0, 2.0, 7.0),
    "right_pillar": (-1.0, 6.0, -7.0, -2.0),
    "left_repeater": (-9.0, 0.0, 1.5, 6.0),
    "right_repeater": (-9.0, 0.0, -6.0, -1.5),
}


def make_cam(name, base_spec, ypr, xyz=None, folder=None):
    s = dict(base_spec)
    pr = s["prior"]
    s["T_ego_cam"] = T_ego_cam(np.array(xyz if xyz is not None else pr["xyz"], float), *ypr).tolist()
    c = crig.Camera.__new__(crig.Camera)
    c.name, c.width, c.height, c.model = name, s["width"], s["height"], s["model"]
    c.params = np.array(s["params"], float)
    c.T_ego_cam = np.array(s["T_ego_cam"], float)
    c.time_offset_s, c.rs_readout_s = s["time_offset_s"], s["rs_readout_s"]
    c.mask = base_spec["_mask"]
    k = c.params[4:]
    roots = np.polynomial.polynomial.polyroots([1, 3 * k[0], 5 * k[1], 7 * k[2], 9 * k[3]])
    real = [np.sqrt(z.real) for z in roots if abs(z.imag) < 1e-9 and z.real > 0]
    c.limit = min([np.pi] + real)
    c.rmax = c._radial(c.limit)
    return c


def pair_score(V, cam_ref, cam, Xws):
    """Mean NCC over pairs [(entry_ref, entry_tgt, Xw)]."""
    tot, n = 0.0, 0
    for ref_e, ref_cam_name, tgt_e, tgt_cam_name, Xw in Xws:
        a = V.bev(cam_ref, ref_cam_name, ref_e, Xw)
        b = V.bev(cam, tgt_cam_name, tgt_e, Xw)
        s, k = ncc(a, b)
        tot += s
        n += 1
    return tot / max(n, 1)


def select_times(V, cam, windows, count):
    """Target keyframe times inside windows where the car moves > 8 m/s."""
    ts = []
    for t0, t1 in windows:
        for e in V.kf[cam]:
            if t0 <= e["t"] <= t1 and e["speed"] > 8:
                ts.append(e["t"])
    if not ts:
        return []
    idx = np.linspace(0, len(ts) - 1, count).round().astype(int)
    return sorted(set(ts[i] for i in idx))


def build_pairs(V, cam, ts, step=0.05):
    pairs = []
    x0, x1, y0, y1 = REGION[cam]
    for t in ts:
        tgt = V.nearest(cam, t)
        Te = V.traj.T_world_ego(np.array(tgt["t"]))
        Xw = ground_grid(Te, x0, x1, y0, y1, step)
        # the front saw this patch when it was ~14 m ahead of the front camera's ground footprint start
        xc = 0.5 * (x0 + x1)
        lead = 6.0 if cam == "front" else 14.0 - xc
        tr = V.t_at_odo(V.odo_at(tgt["t"]) - lead)
        ref = V.nearest("front", tr)
        if cam == "front" and ref["n"] == tgt["n"]:
            continue
        pairs.append((ref, "front", tgt, cam, Xw))
    return pairs


def refine(root, specs, windows=((15, 38), (82, 104)), npairs=10, log=print, cams=None, refine_front=True):
    from scipy.optimize import minimize
    V = Views(root)
    out = {}
    # front: yaw, pitch, height (x, y fixed)
    sf = specs["front"]
    pr = sf["prior"]
    pairs = build_pairs(V, "front", select_times(V, "front", windows, npairs))

    def f_front(p):
        h = p[2] if FRONT_REFINE_HEIGHT else pr["xyz"][2]
        c = make_cam("front", sf, (p[0], p[1], pr["ypr_deg"][2]), (pr["xyz"][0], pr["xyz"][1], h))
        return -pair_score(V, c, c, [(a, b, cc, d, X) for a, b, cc, d, X in pairs])

    x0 = np.array([pr["ypr_deg"][0], pr["ypr_deg"][1], pr["xyz"][2]])
    s0 = -f_front(x0)
    if not refine_front:
        r = type("R", (), dict(x=x0, fun=-s0))()
    elif FRONT_REFINE_HEIGHT:
        r = minimize(f_front, x0, method="Nelder-Mead",
                     options=dict(initial_simplex=[x0, x0 + [0.6, 0, 0], x0 + [0, 0.6, 0], x0 + [0, 0, 0.12]],
                                  xatol=0.02, fatol=1e-4, maxiter=120))
    else:
        r = minimize(lambda q: f_front(np.r_[q, x0[2]]), x0[:2], method="Nelder-Mead",
                     options=dict(initial_simplex=[x0[:2], x0[:2] + [0.6, 0], x0[:2] + [0, 0.6]],
                                  xatol=0.02, fatol=1e-4, maxiter=80))
        r.x = np.r_[r.x, x0[2]]
    yaw, pitch, hgt = r.x
    out["front"] = dict(ypr=(float(yaw), float(pitch), pr["ypr_deg"][2]), xyz=(pr["xyz"][0], pr["xyz"][1], float(hgt)),
                        ncc0=s0, ncc=-r.fun, pairs=len(pairs))
    log(f"front: yaw {yaw:.2f} pitch {pitch:.2f} height {hgt:.3f}  NCC {s0:.3f} -> {-r.fun:.3f} ({len(pairs)} pairs)")
    cf = make_cam("front", sf, out["front"]["ypr"], out["front"]["xyz"])
    for cam in (CAMS[1:] if cams is None else cams):
        sc = specs[cam]
        pr = sc["prior"]
        pairs = build_pairs(V, cam, select_times(V, cam, windows, npairs))

        def f(p, cam=cam, sc=sc, pairs=pairs):
            return -pair_score(V, cf, make_cam(cam, sc, tuple(p)), pairs)

        x0 = np.array(pr["ypr_deg"], float)
        s0 = -f(x0)
        r = minimize(f, x0, method="Nelder-Mead",
                     options=dict(initial_simplex=[x0, x0 + [1.0, 0, 0], x0 + [0, 1.0, 0], x0 + [0, 0, 1.0]],
                                  xatol=0.02, fatol=1e-4, maxiter=150))
        out[cam] = dict(ypr=tuple(map(float, r.x)), xyz=tuple(pr["xyz"]), ncc0=s0, ncc=-r.fun, pairs=len(pairs))
        log(f"{cam}: ypr {np.round(r.x, 2).tolist()} (prior {pr['ypr_deg']})  NCC {s0:.3f} -> {-r.fun:.3f}"
            f" ({len(pairs)} pairs)")
    return out


# ----------------------------------------------------------------------------- overlay (validation)
def overlay(root, out_png, times, lane=3.66, ahead=40.0, behind=30.0, width=1800, tile=(600, 389)):
    """Project the ego path's lane (magenta lines at +-lane/2, yellow path centre, orange adjacent-lane lines at
    +-1.5 lane, green ticks every 5 m) into every camera at the keyframes nearest `times`; 3 x 2 tiles per time."""
    import cv2
    rig = crig.load_rig(root / "calib/rig.json")
    V = Views(root)
    tiles = []
    for t in times:
        row = []
        o0 = V.odo_at(t)
        ss = np.arange(-behind, ahead + 0.01, 0.25)
        tt = np.array([V.t_at_odo(o0 + s) for s in ss])
        Te = V.traj.T_world_ego(tt)
        lines = {}
        for off in (-1.5 * lane, -lane / 2, 0.0, lane / 2, 1.5 * lane):
            P = np.stack([np.zeros_like(ss), np.full_like(ss, off), np.zeros_like(ss), np.ones_like(ss)], 1)
            lines[off] = np.einsum("nij,nj->ni", Te, P)[:, :3]
        for cam in CAMS:
            c = rig[cam]
            e = V.nearest(cam, t)
            im = cv2.imread(str(frame_path(root, cam, e["n"])))
            s = 0.5 if c.width > 2000 else 1.0
            im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1 else im
            Ti = np.linalg.inv(crig.T_world_cam(c, e["t"], trajectory=V.traj))
            for off, X in lines.items():
                Xc = X @ Ti[:3, :3].T + Ti[:3, 3]
                uv, ok = c.project(Xc)
                ok &= Xc[:, 2] > 0.05 * np.linalg.norm(Xc, axis=1)
                col = (0, 255, 255) if off == 0 else (255, 0, 255) if abs(off) < lane else (0, 140, 255)
                pts = (uv * s).astype(np.int32)
                for i in range(len(pts) - 1):
                    if ok[i] and ok[i + 1]:
                        cv2.line(im, tuple(pts[i]), tuple(pts[i + 1]), col, 2, cv2.LINE_AA)
            # ticks every 5 m across the lane
            for k in range(0, len(ss), 20):
                Xc = np.stack([lines[-lane / 2][k], lines[lane / 2][k]]) @ Ti[:3, :3].T + Ti[:3, 3]
                uv, ok = c.project(Xc)
                if ok.all():
                    cv2.line(im, tuple((uv[0] * s).astype(int)), tuple((uv[1] * s).astype(int)), (0, 200, 0), 1)
            fs = 1.1 if im.shape[1] > 1000 else 0.6
            cv2.putText(im, f"{cam} t={e['t']:.1f}", (12, int(30 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 0), 2)
            row.append(cv2.resize(im, tile, interpolation=cv2.INTER_AREA))
        k = (len(row) + 1) // 2
        tiles.append(np.concatenate(row[:k], 1))
        tiles.append(np.concatenate(row[k:], 1))
    sheet = np.concatenate(tiles, 0)
    sc = width / sheet.shape[1]
    sheet = cv2.resize(sheet, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    from pipeline.lite.common import save_small_png
    return save_small_png(sheet, out_png)


# ----------------------------------------------------------------------------- main
def write_rig(root, specs, refined=None):
    import cv2
    calib = root / "calib"
    calib.mkdir(parents=True, exist_ok=True)
    cams = {}
    for cam in CAMS:
        s = {k: v for k, v in specs[cam].items() if not k.startswith("_")}
        if refined and cam in refined:
            r = refined[cam]
            s["T_ego_cam"] = T_ego_cam(np.array(r["xyz"], float), *r["ypr"]).tolist()
            s["refined"] = dict(xyz=[round(float(v), 4) for v in r["xyz"]],
                                ypr_deg=[round(float(v), 3) for v in r["ypr"]],
                                ground_ncc_prior=round(r["ncc0"], 4), ground_ncc=round(r["ncc"], 4),
                                pairs=r["pairs"])
        cams[cam] = s
    note = ("APPROXIMATE Model Y HW4 prior: HW4 lens angles from a Model 3 calibration, Model Y mount "
            "heights, yaw/pitch/height refined photometrically on flat ground. Not a calibration.")
    if PROFILE == "hw3-app":
        note = ("APPROXIMATE HW3 Model 3 prior for 724x470 mobile-app exports: nominal FOVs, horizon rows, Model 3 "
                "mounts, front height 1.40 m; lenses / front orientation refined by pipeline/lite/vo.py, side "
                "lenses' orientation photometrically on flat ground. Not a calibration.")
    doc = dict(format="dashsplat-rig", source="pipeline/lite/rig_prior.py", profile=PROFILE, note=note, cameras=cams)
    (calib / "rig.json").write_text(json.dumps(doc, indent=1))
    return calib / "rig.json"


def prior_specs(root, log=print, from_rig=False):
    """Prior specs per camera. from_rig: start from the current calib/rig.json (its lens params and its
    "prior" xyz / ypr, which pipeline/lite/vo.py updates when it refines a lens) instead of the tables."""
    import cv2
    specs = {}
    cur = json.loads((root / "calib/rig.json").read_text())["cameras"] if from_rig else {}
    for cam in CAMS:
        name = f"mask_{cam}.png"
        p = root / "calib" / name
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            m = build_mask(root, cam)
            cv2.imwrite(str(p), m)
            log(f"{cam}: mask {100 * (m > 0).mean():.1f} % valid")
        s = spec(cam, MOUNT[cam], name)
        if cam in cur:
            s = {k: v for k, v in cur[cam].items() if k != "refined"}
        s["_mask"] = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 0
        specs[cam] = s
        f, k = s["params"][0], s["params"][4]
        log(f"{cam}: f {f:.1f} px k1 {k:+.4f}")
    return specs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--pairs", type=int, default=10, help="keyframe pairs per lens for refinement")
    ap.add_argument("--overlay", type=Path, default=None, help="write a validation contact sheet (PNG)")
    ap.add_argument("--overlay-t", default="22,32,95")
    ap.add_argument("--overlay-only", action="store_true")
    ap.add_argument("--profile", default="hw4-modely", choices=["hw4-modely", "hw3-app"])
    ap.add_argument("--from-rig", action="store_true", help="start from the current calib/rig.json, not the tables")
    ap.add_argument("--cams", default=None, help="non-front lenses to refine (default: all)")
    ap.add_argument("--keep-front", action="store_true", help="do not refine the front (e.g. VO already did)")
    ap.add_argument("--windows", default=None, help="refinement time windows t0-t1,... (s)")
    a = ap.parse_args(argv)
    root = a.root.resolve()
    set_profile(a.profile)
    if not a.overlay_only:
        t0 = time.time()
        specs = prior_specs(root, from_rig=a.from_rig)
        kw = dict(cams=a.cams.split(",") if a.cams else None, refine_front=not a.keep_front)
        if a.windows:
            kw["windows"] = [tuple(map(float, w.split("-"))) for w in a.windows.split(",")]
        refined = None if a.no_refine else refine(root, specs, npairs=a.pairs, **kw)
        p = write_rig(root, specs, refined)
        print(f"wrote {p} in {time.time() - t0:.1f} s")
    if a.overlay:
        p, kb = overlay(root, a.overlay, [float(x) for x in a.overlay_t.split(",")])
        print(f"wrote {p} ({kb:.0f} kB)")


if __name__ == "__main__":
    main()
