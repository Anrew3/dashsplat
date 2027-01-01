#!/usr/bin/env python3
"""Visual odometry for footage without telemetry (first use: HW3 Model 3 mobile-app exports, 724x470 @ 24 fps).

    OMP_NUM_THREADS=2 nice -n 10 python -m pipeline.lite.vo --root $RS            # all steps (~15 min here)
    python -m pipeline.lite.vo --root $RS --steps write,check

Steps (intermediate results are cached under $RS/vo/):
  seg    SegFormer-B2 Cityscapes labels (pipeline/lite/perceive.py model) on every 2nd front and every 3rd
         side/rear frame, at 724x469: tracks avoid sky (10) and road users (11-18, dilated).
  track  KLT (pyramidal Lucas-Kanade, forward-backward check < 0.7 px) on every frame of all four cameras,
         inside the rig mask (hood / body / mirrors / plate frame), new Shi-Tomasi corners where tracks are
         sparse, plus a quota of 400 low-threshold road corners in the front (they carry the metric scale).
  sync   per camera, the rotation between frames i and i+2 from a 5-point RANSAC essential matrix, rotated into
         the ego frame with the rig prior -> yaw rate; each camera's clock offset is the lag that minimises the
         robust difference to the front's yaw rate. Rewrites the frame tables' t (pulldown-aware) and meta.json.
  init   front, between consecutive VO keyframes (every 2nd frame = 3/36 s): a rotation-only (Kabsch) test for
         standstill, else 5-point RANSAC; a rotation more than 3 deg from the rotation-only fit is flagged
         (bit 16) and replaced by it. Speed from the road: near road corners (row > 290, ~8-15 m) triangulated
         over a 6-frame baseline; camera height H = 1.40 m (rig prior) / their median height in baseline units;
         median-filtered over 9 keyframes. The path is started planar: each step's yaw only, translation along
         the heading chord. The front's yaw/pitch come from the median straight-driving direction, its roll from
         a robust plane through all normalised near-road points (written to calib/rig.json "vo_refined").
  ba     windowed sparse bundle adjustment (48 keyframes, half overlapping; scipy least_squares, soft-L1, lsmr)
         over the ego poses (6-DoF) + 3D points of --ba-cams (default front; rig extrinsics fixed, side
         observations use the ego pose interpolated at their synced time). Extra terms: front road points at
         7.5-16 m ahead lie on the ego ground plane (sigma 0.15 m, carries the scale), no sideways / vertical
         motion in the ego frame (sigma 3 cm per step), a weak constant-velocity prior, a level prior (ego up
         within ~2 deg of world up; no IMU), standstill pairs fixed.
  calib  per non-front lens: orientation (prior sigma 3 deg), focal length and fisheye k1 against the BA poses,
         its own tracks' points free (2 rounds). Written to calib/rig.json "vo_refined".
  ba2    optional BA over front + repeaters with the calibrated rig (--ba2-cams; off by default because the
         repeaters still reproject at ~8 px median, which would only pull the front-only poses).
  write  poses/ego.npz (6-DoF T_world_ego per front frame, slerp-interpolated), data/drive/timeline.npz (t, x, y,
         z, yaw, pitch, roll, speed, odo), depth/keyframes.json (every 1 m of VO travel, 1 Hz while stopped).
  check  evidence in vo/report.json + PNGs: trajectory / speed / yaw / road-point heights, the future path
         projected into the front camera, and a bird's-eye road strip in path coordinates from which lane-line
         offsets and the dash period are measured (pipeline/lite/README.md "HW3 app footage").

World: x forward at the first frame, y left, z up, origin on the ground under the rear axle (ego origin).
If a segment cannot be tracked (too few inliers) it is flagged in poses/ego.npz quality_flag (bit 4) and in
vo/report.json, not filled with invented motion.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common import rig as crig  # noqa: E402
from pipeline.lite.common import GRID, atomic_write_json, save_small_png  # noqa: E402

CAMS = ["front", "back", "left_repeater", "right_repeater"]
SEG_EVERY = {"front": 2, "back": 3, "left_repeater": 3, "right_repeater": 3}
MOVABLE = list(range(11, 19))
Q_STATIONARY, Q_GAP, Q_VO_FAIL = 1, 4, 16
SIG_GROUND = 0.15          # m, road points vs the ego ground plane in BA (far road points triangulate to ~0.1 m)
GROUND_X = (7.5, 16.0)     # m ahead of the ego origin (rear axle) where that constraint is applied; the hood
                           # hides the road nearer than ~8 m
SIG_NH = 0.03              # m per keyframe step: sideways / vertical motion in the ego frame (no side slip)


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------- io
class Drive:
    def __init__(self, root):
        self.root = Path(root)
        self.meta = json.loads((self.root / "data/drive/meta.json").read_text())
        self.fps = float(self.meta["fps"])
        self.rig = crig.load_rig(self.root / "calib/rig.json")
        self.tables = {c: json.loads((self.root / "data/drive/cams" / f"{c}.json").read_text()) for c in CAMS}
        self.t = {c: np.array([r["t"] for r in self.tables[c]]) for c in CAMS}
        self.vo = self.root / "vo"
        self.vo.mkdir(exist_ok=True)

    def gray(self, cam, n):
        import cv2
        return cv2.imread(str(self.root / "data/drive/frames" / cam / f"{n:06d}.jpg"), cv2.IMREAD_GRAYSCALE)

    def rgb(self, cam, n):
        import cv2
        return cv2.imread(str(self.root / "data/drive/frames" / cam / f"{n:06d}.jpg"))[..., ::-1].copy()

    def seg_path(self, cam, n):
        return self.vo / "seg" / cam / f"{n:06d}.png"

    def labels(self, cam, n):
        """Nearest cached label image (724x469 grid) for frame n."""
        import cv2
        k = SEG_EVERY[cam]
        m = int(round(n / k)) * k
        m = min(m, (len(self.tables[cam]) - 1) // k * k)
        return cv2.imread(str(self.seg_path(cam, m)), cv2.IMREAD_GRAYSCALE)


# ----------------------------------------------------------------------------- seg
def step_seg(D):
    import cv2
    todo = [(c, n) for c in CAMS for n in range(0, len(D.tables[c]), SEG_EVERY[c])
            if not D.seg_path(c, n).exists()]
    if not todo:
        return
    from pipeline.lite.perceive import Models
    M = Models(seg_model="segformer")  # step_seg uses the SegFormer logits directly (perceive now defaults to m2f_vistas)
    torch, F = M.torch, M.torch.nn.functional
    from pipeline.lite.perceive import SEG_SIZE
    t0 = time.time()
    for i, (c, n) in enumerate(todo):
        with torch.inference_mode():
            lg = M.seg(pixel_values=M._tensor(D.rgb(c, n), SEG_SIZE)).logits
            lab = F.interpolate(lg, size=(GRID[1], GRID[0]), mode="bilinear", align_corners=False).argmax(1)[0]
        p = D.seg_path(c, n)
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), lab.byte().cpu().numpy())
        if (i + 1) % 100 == 0:
            log(f"seg {i + 1}/{len(todo)} {(time.time() - t0) / (i + 1):.3f} s/frame")
    log(f"seg: {len(todo)} frames in {time.time() - t0:.0f} s")


# ----------------------------------------------------------------------------- track
def track_mask(D, cam, n, road=False):
    """uint8 mask (image size) where new corners may be detected and tracks are kept (road=True: also the
    road-only mask, label 0, for the road-corner quota)."""
    import cv2
    c = D.rig[cam]
    lab = D.labels(cam, n)
    lab = cv2.resize(lab, (c.width, c.height), interpolation=cv2.INTER_NEAREST)
    bad = (lab == 10) | np.isin(lab, MOVABLE)
    bad = cv2.dilate(bad.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    m = (c.mask & ~bad).astype(np.uint8) * 255
    if not road:
        return m
    rd = cv2.erode((lab == 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    return m, (m > 0) & rd


def step_track(D, cams=CAMS, max_pts=1200, min_dist=8, fb=0.7, road_quota=400):
    """KLT over every frame. Saves vo/tracks_<cam>.npz: frame, id, x, y, label (int arrays). Asphalt has weak
    corners, so the front keeps a quota of road corners (lower quality threshold, label 0 only): they carry the
    metric scale (road plane at the camera height)."""
    import cv2
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    for cam in cams:
        out = D.vo / f"tracks_{cam}.npz"
        if out.exists():
            continue
        t0 = time.time()
        N = len(D.tables[cam])
        F_, I_, X_, Y_, L_ = [], [], [], [], []
        prev, pts, ids, nid = None, np.zeros((0, 2), np.float32), np.zeros(0, np.int64), 0
        for n in range(N):
            g = D.gray(cam, n)
            m, rd = track_mask(D, cam, n, road=True)
            if prev is not None and len(pts):
                p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, pts.reshape(-1, 1, 2), None, **lk)
                p0, st2, _ = cv2.calcOpticalFlowPyrLK(g, prev, p1, None, **lk)
                p1, p0 = p1.reshape(-1, 2), p0.reshape(-1, 2)
                ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(p0 - pts, axis=1) < fb)
                xi = np.clip(p1[:, 0], 0, g.shape[1] - 1).astype(int)
                yi = np.clip(p1[:, 1], 0, g.shape[0] - 1).astype(int)
                ok &= m[yi, xi] > 0
                pts, ids = p1[ok], ids[ok]
            if len(pts) < max_pts:
                mm = m.copy()
                for x, y in pts.astype(int):
                    cv2.circle(mm, (int(x), int(y)), min_dist, 0, -1)
                new = cv2.goodFeaturesToTrack(g, max_pts - len(pts), 0.005, min_dist, mask=mm, blockSize=7)
                if new is not None:
                    new = new.reshape(-1, 2).astype(np.float32)
                    pts = np.concatenate([pts, new])
                    ids = np.concatenate([ids, np.arange(nid, nid + len(new))])
                    nid += len(new)
            if cam == "front" and road_quota:
                xi = np.clip(pts[:, 0], 0, g.shape[1] - 1).astype(int)
                yi = np.clip(pts[:, 1], 0, g.shape[0] - 1).astype(int)
                have = int(rd[yi, xi].sum())
                if have < road_quota:
                    mm = rd.astype(np.uint8) * 255
                    for x, y in pts.astype(int):
                        cv2.circle(mm, (int(x), int(y)), 6, 0, -1)
                    new = cv2.goodFeaturesToTrack(g, road_quota - have, 0.0005, 6, mask=mm, blockSize=5)
                    if new is not None:
                        new = new.reshape(-1, 2).astype(np.float32)
                        pts = np.concatenate([pts, new])
                        ids = np.concatenate([ids, np.arange(nid, nid + len(new))])
                        nid += len(new)
            lab = D.labels(cam, n)
            li = lab[np.clip((pts[:, 1] * GRID[1] / g.shape[0]).astype(int), 0, GRID[1] - 1),
                     np.clip((pts[:, 0] * GRID[0] / g.shape[1]).astype(int), 0, GRID[0] - 1)]
            F_.append(np.full(len(pts), n, np.int32)); I_.append(ids.copy()); X_.append(pts[:, 0].copy())
            Y_.append(pts[:, 1].copy()); L_.append(li.astype(np.uint8))
            prev = g
        np.savez_compressed(out, frame=np.concatenate(F_), id=np.concatenate(I_), x=np.concatenate(X_),
                            y=np.concatenate(Y_), label=np.concatenate(L_))
        log(f"track {cam}: {N} frames, {nid} tracks, {sum(map(len, F_)) / N:.0f} pts/frame, "
            f"{time.time() - t0:.0f} s")


class Tracks:
    def __init__(self, D, cam):
        d = np.load(D.vo / f"tracks_{cam}.npz")
        self.frame, self.id, self.label = d["frame"], d["id"], d["label"]
        self.uv = np.stack([d["x"], d["y"]], 1).astype(np.float64)
        o = np.argsort(self.frame, kind="stable")
        self.start = np.searchsorted(self.frame, np.arange(self.frame.max() + 2))
        cam_ = D.rig[cam]
        self.ray = cam_.unproject(self.uv + 0.5)  # file pixel (0-based centre) -> COLMAP convention (+0.5)
        assert (o == np.arange(len(o))).all()

    def at(self, n):
        s, e = self.start[n], self.start[n + 1]
        return slice(s, e)

    def pair(self, a, b, min_rz=0.35):
        """Common tracks of frames a and b: (ray_a, ray_b, uv_a, uv_b, label_a, ids)."""
        sa, sb = self.at(a), self.at(b)
        ia, ib = self.id[sa], self.id[sb]
        com, xa, xb = np.intersect1d(ia, ib, assume_unique=True, return_indices=True)
        ra, rb = self.ray[sa][xa], self.ray[sb][xb]
        ok = np.isfinite(ra).all(1) & np.isfinite(rb).all(1) & (ra[:, 2] > min_rz) & (rb[:, 2] > min_rz)
        return ra[ok], rb[ok], self.uv[sa][xa][ok], self.uv[sb][xb][ok], self.label[sa][xa][ok], com[ok]


# ----------------------------------------------------------------------------- two-view geometry
def essential(ra, rb, f, thresh_px=1.0):
    """5-point RANSAC on unit rays (normalised plane). Returns R, t (X_b = R X_a + t, |t| = 1), inlier mask."""
    import cv2
    if len(ra) < 12:
        return None
    pa = (ra[:, :2] / ra[:, 2:]).astype(np.float64)
    pb = (rb[:, :2] / rb[:, 2:]).astype(np.float64)
    E, inl = cv2.findEssentialMat(pa, pb, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=thresh_px / f)
    if E is None or E.shape != (3, 3):
        return None
    n, R, t, inl2 = cv2.recoverPose(E, pa, pb, np.eye(3), mask=inl.copy())
    return R, t[:, 0], inl2[:, 0] > 0


def rotvec(R):
    import cv2
    return cv2.Rodrigues(np.asarray(R, float))[0][:, 0]


def Rmat(v):
    import cv2
    return cv2.Rodrigues(np.asarray(v, float).reshape(3, 1))[0]


def parallax_px(ra, rb, R, f):
    """Median image motion after removing the rotation (px)."""
    q = ra @ R.T
    pa = q[:, :2] / q[:, 2:]
    pb = rb[:, :2] / rb[:, 2:]
    return float(np.median(np.linalg.norm(pa - pb, axis=1)) * f)


# ----------------------------------------------------------------------------- sync
def raw_times(D, cam):
    """Frame capture times of one file on its own clock (no sync offset), pulldown-aware."""
    from pipeline.ingest.video_only import frame_times
    return frame_times(len(D.tables[cam]), D.fps, D.meta.get("pulldown_fps", 0.0),
                       D.meta.get("pulldown_phase", {}).get(cam, 0))


def yaw_rates(D, cam, step=2):
    """Ego yaw rate (rad/s) at the centre of frames (i, i+step) from the camera's own two-view rotations.
    Returns (centre times on the file's own clock, rates)."""
    T = Tracks(D, cam)
    c = D.rig[cam]
    Rec = c.T_ego_cam[:3, :3]
    f = c.params[0]
    N = len(D.tables[cam])
    tau = raw_times(D, cam)
    out = np.full(N, np.nan)
    tc = np.full(N, np.nan)
    for a in range(0, N - step):
        tc[a] = 0.5 * (tau[a] + tau[a + step])
        ra, rb, *_ = T.pair(a, a + step)
        r = essential(ra, rb, f)
        if r is None or r[2].sum() < 30:
            continue
        R = r[0]  # X_b = R X_a  (camera); ego rotation from a to b: R_ab_ego = Rec R^T Rec^T
        w = Rec @ rotvec(R.T)
        out[a] = w[2] / (tau[a + step] - tau[a])
    return np.stack([tc, out])


def lag_fit(tf, yf, tc, yc, max_s=1.5, step=1 / 240, cap=np.radians(5)):
    """Offset o such that the camera's samples at tc + o best match the front's yaw rate. Both series are
    median-filtered (7 samples); the cost is the mean absolute difference capped at 5 deg/s (robust)."""
    from scipy.ndimage import median_filter

    def mf(y):
        ok = np.isfinite(y)
        z = y.copy()
        z[ok] = median_filter(y[ok], 7, mode="nearest")
        return z
    yf, yc = mf(yf), mf(yc)
    okf = np.isfinite(yf) & np.isfinite(tf)
    best = (np.inf, 0.0)
    curve = []
    for o in np.arange(-max_s, max_s + 1e-9, step):
        t = tc + o
        ok = np.isfinite(yc) & np.isfinite(t) & (t > tf[okf][0]) & (t < tf[okf][-1])
        if ok.sum() < 100:
            curve.append((o, np.nan)); continue
        ref = np.interp(t[ok], tf[okf], yf[okf])
        e = float(np.mean(np.minimum(abs(yc[ok] - ref), cap)))
        curve.append((o, e))
        if e < best[0]:
            best = (e, o)
    return best[1], best[0], np.array(curve)


def step_sync(D, png=None):
    res, yr, n = {}, {}, {}
    for cam in CAMS:
        p = D.vo / f"yaw_{cam}.npy"
        if not p.exists():
            np.save(p, yaw_rates(D, cam))
        n_, yr[cam] = np.load(p)
        n[cam] = n_
    curves = {}
    for cam in CAMS[1:]:
        o, e, curves[cam] = lag_fit(n["front"], yr["front"], n[cam], yr[cam])
        sd = float(np.nanstd(yr["front"]))
        res[cam] = dict(offset_s=round(float(o), 4), mad_deg_s=round(float(np.degrees(e)), 3),
                        front_yaw_rate_sd_deg_s=round(float(np.degrees(sd)), 3))
        log(f"sync {cam}: offset {o * 1000:+.0f} ms, yaw-rate mean |diff| {np.degrees(e):.2f} deg/s "
            f"(front sd {np.degrees(sd):.1f} deg/s)")
    off = {"front": 0.0, **{c: res[c]["offset_s"] for c in CAMS[1:]}}
    for cam in CAMS:
        rows = D.tables[cam]
        tau = raw_times(D, cam)
        for r in rows:
            r["t"] = round(float(tau[r["idx"]]) + off[cam], 6)
        (D.root / "data/drive/cams" / f"{cam}.json").write_text(json.dumps(rows))
        D.t[cam] = np.array([r["t"] for r in rows])
    D.meta["time_offset_s_energy"] = D.meta.get("time_offset_s_energy", D.meta.get("time_offset_s"))
    D.meta["time_offset_s"] = off
    D.meta["sync"] = "yaw-rate match (pipeline/lite/vo.py step sync); motion-energy estimate kept as time_offset_s_energy"
    D.meta["sync_fit"] = res
    (D.root / "data/drive/meta.json").write_text(json.dumps(D.meta, indent=1))
    if png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 4), dpi=80)
        for cam in CAMS:
            ax[0].plot(n[cam] + off[cam], np.degrees(yr[cam]), lw=1, label=f"{cam} {off[cam] * 1000:+.0f} ms")
        ax[0].set_ylim(-40, 40); ax[0].set_xlabel("front clock t (s), after sync")
        ax[0].set_ylabel("ego yaw rate (deg/s), per camera"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
        for cam in CAMS[1:]:
            cv = curves[cam]
            ax[1].plot(cv[:, 0], np.degrees(cv[:, 1]), label=cam)
        e = D.meta.get("time_offset_s_energy") or {}
        for cam in CAMS[1:]:
            if cam in e:
                ax[1].axvline(e[cam], ls=":", c="grey")
        ax[1].set_xlabel("offset (s)  (dotted: motion-energy estimates)")
        ax[1].set_ylabel("mean |yaw-rate diff| (deg/s, capped 5)")
        ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
        fig.suptitle("camera sync: yaw rate from each camera's own 5-point rotations")
        fig.tight_layout(); fig.savefig(png); plt.close(fig)
    return res


# ----------------------------------------------------------------------------- init
def kabsch(ra, rb):
    """Rotation R with rb ~ R ra (unit rays), for a stationary camera."""
    H = ra.T @ rb
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


def triangulate(ra, rb, R, t):
    """Midpoint triangulation in frame a for X_b = R X_a + t. Returns points (N,3) and parallax angle (rad)."""
    da = ra
    db = rb @ R  # ray b in frame a coordinates
    cb = -R.T @ t  # centre of b in frame a
    # solve s da - u db = cb in least squares per point
    a11 = (da * da).sum(1); a12 = -(da * db).sum(1); a22 = (db * db).sum(1)
    b1 = (da * cb).sum(1); b2 = -(db * cb).sum(1)
    det = a11 * a22 - a12 * a12
    s = (b1 * a22 - a12 * b2) / np.where(abs(det) > 1e-12, det, np.nan)
    u = (a11 * b2 - a12 * b1) / np.where(abs(det) > 1e-12, det, np.nan)
    X = 0.5 * (s[:, None] * da + (cb + u[:, None] * db))
    ang = np.arccos(np.clip((da * db).sum(1) / np.linalg.norm(db, axis=1), -1, 1))
    return X, ang, s, u


def plane_ransac(X, n0, max_angle=12.0, iters=300, tol=0.03, rng=None):
    """Plane n.X + d = 0 (unit n near n0) through scale-free points X (tol relative to median distance)."""
    rng = rng or np.random.default_rng(0)
    if len(X) < 20:
        return None
    scale = np.median(np.linalg.norm(X, axis=1))
    best = (0, None)
    cmax = np.cos(np.radians(max_angle))
    for _ in range(iters):
        p = X[rng.choice(len(X), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        if n @ n0 < 0:
            n = -n
        if n @ n0 < cmax:
            continue
        d = -n @ p[0]
        inl = abs(X @ n + d) < tol * scale
        if inl.sum() > best[0]:
            best = (inl.sum(), inl)
    if best[1] is None or best[0] < 15:
        return None
    P = X[best[1]]
    c = P.mean(0)
    n = np.linalg.svd(P - c)[2][2]
    if n @ n0 < 0:
        n = -n
    return n, -n @ c, best[1]


def ypr_of(R_ec):
    """(yaw, pitch, roll) in degrees, the convention of pipeline/lite/rig_prior.T_ego_cam."""
    zc = R_ec[:, 2]
    yaw, pitch = np.degrees(np.arctan2(zc[1], zc[0])), np.degrees(np.arcsin(np.clip(zc[2], -1, 1)))
    y, p = np.radians([yaw, pitch])
    xc = np.array([np.sin(y), -np.cos(y), 0.0])
    yc = np.cross(zc, xc)
    roll = np.degrees(np.arctan2(R_ec[:, 0] @ yc, R_ec[:, 0] @ xc))
    return float(yaw), float(pitch), float(roll)


def update_rig_camera(D, cam, R_ec=None, f=None, note=None):
    """Write a refined orientation / focal length for one camera into calib/rig.json and reload the rig."""
    p = D.root / "calib/rig.json"
    doc = json.loads(p.read_text())
    c = doc["cameras"][cam]
    rec = c.setdefault("vo_refined", {})
    if R_ec is not None:
        T = np.array(c["T_ego_cam"], float)
        T[:3, :3] = R_ec
        c["T_ego_cam"] = T.tolist()
        ypr = ypr_of(R_ec)
        rec.update(ypr_deg=[round(v, 3) for v in ypr], ypr_prior_deg=c.get("prior", {}).get("ypr_deg"))
        c.setdefault("prior", {})["ypr_deg"] = [round(v, 3) for v in ypr]
    if f is not None:
        rec.update(f_px=round(float(f), 2), f_prior_px=c["params"][0])
        c["params"][0] = c["params"][1] = float(f)
    if note:
        rec["note"] = note
    p.write_text(json.dumps(doc, indent=1))
    D.rig = crig.load_rig(p)


def two_view_scan(D, T, frames, step, f, n0, H, v_min=290, min_ang=1.0):
    """For each frame a in `frames`: pair (a, a+step) -> rotation, direction and, from near road corners
    (label 0, image row > v_min, i.e. within ~15 m, triangulation angle > min_ang deg), the camera height above
    the road in baseline units: the median of -n0 . X with the known up normal n0 (a free plane fit through the
    15-50 corners per pair is too noisy). Metric baseline = H / that height."""
    out = []
    for a in frames:
        b = a + step
        if b >= len(D.tables["front"]):
            break
        ra, rb, ua, ub, la, _ = T.pair(a, b)
        rec = dict(a=a, b=b, n=len(ra))
        if len(ra) < 30:
            out.append(rec); continue
        # rotation-only test first: when the car stands still the essential matrix is undefined and its
        # rotation can be anything
        Rk, keep = kabsch(ra, rb), np.ones(len(ra), bool)
        for _ in range(3):
            e = np.linalg.norm(ra @ Rk.T - rb, axis=1) * f
            keep = e < max(2.0, 2 * np.median(e))
            Rk = kabsch(ra[keep], rb[keep])
        par_rot = float(np.median(np.linalg.norm(ra @ Rk.T - rb, axis=1)) * f)
        if par_rot < 0.25 * step:
            rec.update(R=Rk, par=par_rot, inl=int(keep.sum()), stationary=True)
            out.append(rec); continue
        r = essential(ra, rb, f)
        if r is None:
            out.append(rec); continue
        R, t, inl = r
        if np.degrees(np.linalg.norm(rotvec(R @ Rk.T))) > 3.0:
            # recoverPose picked a rotation far from the rotation-only fit (seen once at pull-away: a flipped
            # solution); keep the rotation-only fit and flag the pair
            rec.update(R=Rk, par=par_rot, inl=int(keep.sum()), suspect=True)
            out.append(rec); continue
        par = parallax_px(ra[inl], rb[inl], R, f)
        rec.update(R=R, t=t, inl=int(inl.sum()), par=par)
        if par < 1.5:
            rec.update(R=Rk, stationary=True)
            out.append(rec); continue
        road = inl & (la == 0) & (ua[:, 1] > v_min)
        X, ang, s, u = triangulate(ra[road], rb[road], R, t)
        ok = np.isfinite(X).all(1) & (s > 0) & (u > 0) & (ang > np.radians(min_ang))
        if ok.sum() >= 12:
            h = -(X[ok] @ n0)
            hm = float(np.median(h))
            inl_h = abs(h - hm) < 0.15 * hm
            if hm > 0 and inl_h.sum() >= 10:
                hm = float(np.median(h[inl_h]))
                rec.update(h_unit=hm, road_pts=int(inl_h.sum()), scale=H / hm, Xn=X[ok][inl_h] / hm)
        out.append(rec)
    return out


def step_init(D, a):
    T = Tracks(D, "front")
    c = D.rig["front"]
    f = c.params[0]
    H = float(c.T_ego_cam[2, 3])
    N = len(D.tables["front"])
    kfs = np.arange(0, N, 2)
    for it in range(2):  # second pass after the front orientation is refined
        c = D.rig["front"]
        R_ec = c.T_ego_cam[:3, :3]
        n0 = R_ec.T @ np.array([0, 0, 1.0])  # road normal (up) in camera coordinates
        cons = two_view_scan(D, T, kfs[:-1], 2, f, n0, H)  # consecutive keyframes
        wide = two_view_scan(D, T, kfs, 6, f, n0, H)  # ~0.25 s baseline for the road plane
        # orientation refinement: one robust plane through all pairs' near road points, each pair normalised to
        # unit camera height (so speed does not matter), and the median straight-driving direction
        Xn = [w["Xn"] for w in wide if "Xn" in w]
        dirs = np.array([-w["R"].T @ w["t"] for w in wide if "t" in w and w.get("par", 0) > 3
                         and np.degrees(np.linalg.norm(rotvec(w["R"]))) < 0.4])
        nr = np.zeros((0, 3))
        if it == 0 and len(Xn) > 20 and len(dirs) > 10:
            P = np.concatenate(Xn)
            nz = n0.copy()
            for _ in range(5):  # IRLS: n . X = -1 (unit height), Huber weights
                r_ = P @ nz + 1
                w_ = 1 / np.maximum(1, abs(r_) / 0.05)
                A = P * w_[:, None]
                q = np.linalg.lstsq(A, -w_, rcond=None)[0]
                nz = q / np.linalg.norm(q)
            nr = P
            # ego x = the median straight-driving direction (cars move parallel to the road); ego z = the road
            # normal made perpendicular to it. The near-road plane alone is tilted ~2.7 deg against the motion
            # (constant over the drive, independent of speed, focal length, k1 and pixel aspect; cause not found),
            # so the plane only sets the roll.
            dx = np.median(dirs, 0); dx /= np.linalg.norm(dx)
            nz = nz - (nz @ dx) * dx; nz /= np.linalg.norm(nz)
            ey = np.cross(nz, dx)
            R_new = np.stack([dx, ey, nz])  # rows: ego axes in camera coords -> maps cam vectors to ego
            ypr0, ypr1 = ypr_of(R_ec), ypr_of(R_new)
            log(f"front orientation: prior ypr {np.round(ypr0, 2)} -> road/motion {np.round(ypr1, 2)} "
                f"({len(P)} road points from {len(Xn)} pairs, {len(dirs)} straight pairs)")
            update_rig_camera(D, "front", R_ec=R_new,
                              note=f"yaw from the median straight-driving direction ({len(dirs)} pairs), pitch/roll "
                                   f"from a robust plane through {len(P)} near road points of {len(Xn)} pairs; "
                                   f"height kept at {H} m")
    # speed per keyframe from the plane scale of the wide pairs
    tf = D.t["front"]
    sp_t, sp_v = [], []
    for w in wide:
        if "scale" in w:
            sp_t.append(0.5 * (tf[w["a"]] + tf[w["b"]])); sp_v.append(w["scale"] / (tf[w["b"]] - tf[w["a"]]))
        elif w.get("stationary"):
            sp_t.append(0.5 * (tf[w["a"]] + tf[w["b"]])); sp_v.append(0.0)
    sp_t, sp_v = np.array(sp_t), np.array(sp_v)
    from scipy.ndimage import median_filter
    sp_s = median_filter(sp_v, 9, mode="nearest")
    # chain consecutive keyframes
    R_ec, p_ec = D.rig["front"].T_ego_cam[:3, :3], D.rig["front"].T_ego_cam[:3, 3]
    Tec = D.rig["front"].T_ego_cam
    Twe = [np.eye(4)]
    flags = []
    for w in cons:
        dt = tf[w["b"]] - tf[w["a"]]
        v = float(np.interp(0.5 * (tf[w["a"]] + tf[w["b"]]), sp_t, sp_s))
        M = np.eye(4)
        if "R" not in w or w.get("suspect"):
            flags.append(Q_VO_FAIL)
            M[:3, :3] = np.eye(3)
            # no geometry: constant velocity from the previous step
            Tprev = np.linalg.inv(Twe[-2]) @ Twe[-1] if len(Twe) > 1 else np.eye(4)
            Twe.append(Twe[-1] @ Tprev)
            continue
        # ego rotation from the camera's; translation along the ego's heading (chord of the arc), length from
        # the road-plane speed. The 2-frame essential-matrix direction is biased (forward motion, short
        # baseline: it climbed ~7 deg), so it is not used for the path.
        Re = Tec[:3, :3] @ w["R"].T @ Tec[:3, :3].T
        rel = np.eye(4)
        # planar start: keep only the yaw of each step. Chaining the full 2-frame rotations accumulated a pitch
        # bias (the path climbed ~7 deg); the BA then adds pitch / roll back from the road and the level prior.
        cz, sz = Re[0, 0], Re[1, 0]
        nrm = np.hypot(cz, sz)
        rel[:2, :2] = [[cz / nrm, -sz / nrm], [sz / nrm, cz / nrm]]
        if not w.get("stationary"):
            psi = np.arctan2(Re[1, 0], Re[0, 0])
            rel[:3, 3] = v * dt * np.array([np.cos(psi / 2), np.sin(psi / 2), 0.0])
            flags.append(0)
        else:
            flags.append(Q_STATIONARY)
        Twe.append(Twe[-1] @ rel)
    Twe = np.array(Twe)
    np.savez(D.vo / "init.npz", kf=kfs[:len(Twe)], t=tf[kfs[:len(Twe)]], T_world_ego=Twe,
             flags=np.array([0] + flags), sp_t=sp_t, sp_v=sp_v, sp_s=sp_s,
             inl=np.array([w.get("inl", 0) for w in cons]),
             par=np.array([w.get("par", np.nan) for w in cons]))
    rep = dict(keyframes=len(Twe), failed_pairs=int(sum(1 for x in flags if x == Q_VO_FAIL)),
               stationary_pairs=int(sum(1 for x in flags if x == Q_STATIONARY)),
               road_plane_pairs=int(len(sp_t)), median_inliers=int(np.median([w.get("inl", 0) for w in cons])),
               path_length_m=float(np.linalg.norm(np.diff(Twe[:, :3, 3], axis=0), axis=1).sum()))
    log(f"init: {rep}")
    (D.vo / "init.json").write_text(json.dumps(rep, indent=1))


# ----------------------------------------------------------------------------- bundle adjustment
def rodrigues(v):
    """Batch rotation vectors (N,3) -> matrices (N,3,3)."""
    th = np.linalg.norm(v, axis=-1, keepdims=True)
    k = v / np.maximum(th, 1e-12)
    K = np.zeros(v.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K[..., 1, 0], K[..., 2, 0], K[..., 2, 1] = k[..., 2], -k[..., 1], k[..., 0]
    s, c = np.sin(th)[..., None], np.cos(th)[..., None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def project_cam(cam, Xc, f):
    """Pixel (COLMAP centres) of camera-frame points with focal length f."""
    cx, cy = cam.params[2], cam.params[3]
    x, y, z = Xc[:, 0], Xc[:, 1], Xc[:, 2]
    if cam.model == "OPENCV_FISHEYE":
        rho = np.hypot(x, y)
        th = np.arctan2(rho, z)
        k1 = cam.params[4]
        q = th * (1 + k1 * th * th) / np.maximum(rho, 1e-9)
        return np.stack([cx + f * x * q, cy + f * y * q], 1)
    zz = np.where(z > 1e-3, z, 1e-3)
    return np.stack([cx + f * x / zz, cy + f * y / zz], 1)


class Obs:
    """BA observations: camera index, keyframe a (pose interpolated between a and a+1 by al), point, uv, label."""

    def __init__(self):
        self.cols = {k: [] for k in ("cam", "a", "al", "pt", "u", "v", "lab", "frame")}

    def add(self, **kw):
        for k, v in kw.items():
            self.cols[k].append(np.asarray(v))

    def done(self):
        for k, v in self.cols.items():
            setattr(self, k, np.concatenate(v) if v else np.zeros(0))
        self.cam, self.a, self.pt = self.cam.astype(int), self.a.astype(int), self.pt.astype(int)
        return self


def gather(D, kf_t, ba_cams, frame_step=2, min_obs=3, max_new=250):
    """Tracks of the BA cameras seen at least min_obs times at every frame_step-th frame inside the keyframe
    span (no sky / road users); at most max_new new tracks per frame, longest first."""
    obs = Obs()
    npt = 0
    for ci, cam in enumerate(ba_cams):
        T = Tracks(D, cam)
        tc = D.t[cam]
        use = (T.frame % frame_step == 0) & (tc[T.frame] >= kf_t[0]) & (tc[T.frame] <= kf_t[-1])
        use &= np.isfinite(T.ray).all(1) & (np.nan_to_num(T.ray[:, 2]) > 0.3)
        use &= (T.label != 10) & ~np.isin(T.label, MOVABLE)
        ids, inv, cnt = np.unique(T.id[use], return_inverse=True, return_counts=True)
        first = np.full(len(ids), 10 ** 9)
        np.minimum.at(first, inv, T.frame[use])
        order = np.lexsort((-cnt, first))
        per, sel = {}, np.zeros(len(ids), bool)
        for j in order:
            if cnt[j] >= min_obs and per.get(first[j], 0) < max_new:
                sel[j] = True
                per[first[j]] = per.get(first[j], 0) + 1
        pid = np.full(len(ids), -1)
        pid[sel] = np.arange(npt, npt + sel.sum())
        rows = np.nonzero(use)[0]
        p = pid[inv]
        rows, p = rows[p >= 0], p[p >= 0]
        t = tc[T.frame[rows]]
        a = np.clip(np.searchsorted(kf_t, t, "right") - 1, 0, len(kf_t) - 2)
        al = np.clip((t - kf_t[a]) / (kf_t[a + 1] - kf_t[a]), 0, 1)
        uv = T.uv[rows] + 0.5
        obs.add(cam=np.full(len(rows), ci), a=a, al=al, pt=p, u=uv[:, 0], v=uv[:, 1], lab=T.label[rows],
                frame=T.frame[rows])
        npt += int(sel.sum())
        log(f"  BA obs {cam}: {len(rows)} observations of {int(sel.sum())} tracks")
    return obs.done(), npt


def poses_at(rv, tr, a, al):
    r = (1 - al)[:, None] * rv[a] + al[:, None] * rv[a + 1]
    p = (1 - al)[:, None] * tr[a] + al[:, None] * tr[a + 1]
    return rodrigues(r), p


def triangulate_all(D, ba_cams, obs, npt, rv, tr):
    """Least-squares intersection of all observation rays of each point (NaN if ill-conditioned)."""
    R, p = poses_at(rv, tr, obs.a, obs.al)
    C = np.zeros((len(obs.a), 3))
    dirs = np.zeros((len(obs.a), 3))
    for ci, cam in enumerate(ba_cams):
        m = obs.cam == ci
        c = D.rig[cam]
        ray = c.unproject(np.stack([obs.u[m], obs.v[m]], 1))
        Rc, pc = c.T_ego_cam[:3, :3], c.T_ego_cam[:3, 3]
        C[m] = np.einsum("nij,j->ni", R[m], pc) + p[m]
        dirs[m] = np.einsum("nij,nj->ni", R[m], ray @ Rc.T)
    ok_o = np.isfinite(dirs).all(1)
    dirs[~ok_o] = 0
    A = np.eye(3)[None] - dirs[:, :, None] * dirs[:, None, :]
    A[~ok_o] = 0
    AA = np.zeros((npt, 3, 3))
    bb = np.zeros((npt, 3))
    np.add.at(AA, obs.pt, A)
    np.add.at(bb, obs.pt, np.einsum("nij,nj->ni", A, C))
    ev = np.linalg.eigvalsh(AA)
    ok = ev[:, 0] > 1e-4 * np.maximum(ev[:, 2], 1e-12)  # needs some parallax
    X = np.full((npt, 3), np.nan)
    X[ok] = np.linalg.solve(AA[ok], bb[ok][..., None])[..., 0]
    return X


class Problem:
    """Window BA over keyframes [s, e) (indices into the full keyframe arrays)."""

    def __init__(self, D, ba_cams, obs, X, rv, tr, s, e, fixed, ground, stationary, fit_f, w_cv=1.0,
                 prune_px=8.0):
        self.D, self.cams = D, ba_cams
        m = (obs.a >= s) & (obs.a + 1 < e) & np.isfinite(X[obs.pt]).all(1)
        idx = np.nonzero(m)[0]
        if prune_px:  # drop points that start behind a camera or far off any of their observations
            R, p = poses_at(rv, tr, obs.a[idx], obs.al[idx])
            Xe = np.einsum("nji,nj->ni", R, X[obs.pt[idx]] - p)
            bad = np.zeros(len(idx), bool)
            for ci, cam in enumerate(ba_cams):
                mc = obs.cam[idx] == ci
                c = D.rig[cam]
                Xc = (Xe[mc] - c.T_ego_cam[:3, 3]) @ c.T_ego_cam[:3, :3]
                uv = project_cam(c, Xc, c.params[0])
                err = np.linalg.norm(uv - np.stack([obs.u[idx][mc], obs.v[idx][mc]], 1), axis=1)
                bad[mc] = (Xc[:, 2] < 0.5) | ~(err < prune_px)
            badpt = np.zeros(len(X), bool)
            badpt[obs.pt[idx][bad]] = True
            idx = idx[~badpt[obs.pt[idx]]]
            self.pruned = int(badpt.sum())
        cnt = np.bincount(obs.pt[idx], minlength=len(X))
        idx = idx[cnt[obs.pt[idx]] >= 3]
        pts, inv = np.unique(obs.pt[idx], return_inverse=True)
        self.o = dict(cam=obs.cam[idx], a=obs.a[idx] - s, al=obs.al[idx], pt=inv,
                      uv=np.stack([obs.u[idx], obs.v[idx]], 1))
        self.pts, self.K, self.s = pts, e - s, s
        self.free = np.array([k not in fixed for k in range(s, e)])
        self.rv0, self.tr0 = rv[s:e].copy(), tr[s:e].copy()
        self.X0 = X[pts].copy()
        self.f0 = np.array([D.rig[c].params[0] for c in ba_cams])
        self.fit_f = fit_f
        self.Rc = np.array([D.rig[c].T_ego_cam[:3, :3] for c in ba_cams])
        self.pc = np.array([D.rig[c].T_ego_cam[:3, 3] for c in ba_cams])
        gpos = {g: i for i, g in enumerate(pts)}
        self.g = np.array([(gpos[pp], k - s) for pp, k in ground if pp in gpos and s <= k < e], int).reshape(-1, 2)
        self.stat = np.array([k - s for k in stationary if s <= k < e - 1], int)
        self.w_cv = w_cv
        self.nf = int(self.free.sum())
        self.fidx = np.full(self.K, -1)
        self.fidx[self.free] = np.arange(self.nf)

    def unpack(self, x):
        rv, tr = self.rv0.copy(), self.tr0.copy()
        P = x[:6 * self.nf].reshape(-1, 6)
        rv[self.free], tr[self.free] = P[:, :3], P[:, 3:]
        nX = 3 * len(self.pts)
        X = x[6 * self.nf:6 * self.nf + nX].reshape(-1, 3)
        f = self.f0 * (1 + x[6 * self.nf + nX:]) if self.fit_f else self.f0
        return rv, tr, X, f

    def x0(self):
        parts = [np.concatenate([self.rv0[self.free], self.tr0[self.free]], 1).ravel(), self.X0.ravel()]
        if self.fit_f:
            parts.append(np.zeros(len(self.cams)))
        return np.concatenate(parts)

    def residuals(self, x):
        rv, tr, X, f = self.unpack(x)
        o = self.o
        R, p = poses_at(rv, tr, o["a"], o["al"])
        Xe = np.einsum("nji,nj->ni", R, X[o["pt"]] - p)
        Xc = np.einsum("nji,nj->ni", self.Rc[o["cam"]], Xe - self.pc[o["cam"]])
        res = np.zeros((len(Xc), 2))
        for ci, cam in enumerate(self.cams):
            m = o["cam"] == ci
            res[m] = project_cam(self.D.rig[cam], Xc[m], f[ci]) - o["uv"][m]
        res[Xc[:, 2] <= 0.05] = 30.0
        out = [res.ravel()]
        if len(self.g):
            k = self.g[:, 1]
            ze = np.einsum("nji,nj->ni", rodrigues(rv[k]), X[self.g[:, 0]] - tr[k])[:, 2]
            out.append(ze / SIG_GROUND)
        if self.K >= 3:
            acc = tr[2:] - 2 * tr[1:-1] + tr[:-2]
            racc = rv[2:] - 2 * rv[1:-1] + rv[:-2]
            out += [(acc / 0.05).ravel() * self.w_cv, (racc / 0.004).ravel() * self.w_cv]
        if len(self.stat):
            out.append(((tr[self.stat + 1] - tr[self.stat]) / 0.01).ravel())
        # the car moves along its own heading: displacement between keyframes in the mid-step ego frame has no
        # sideways / vertical component
        Rm = rodrigues(0.5 * (rv[1:] + rv[:-1]))
        dm = np.einsum("nji,nj->ni", Rm, tr[1:] - tr[:-1])
        out.append((dm[:, 1:] / SIG_NH).ravel())
        if self.fit_f:
            out.append((f / self.f0 - 1) / 0.05)  # weak prior: focal within ~5 % of the rig value
        # weak level prior: ego up axis within ~2 deg of world up (roads are nearly level; no IMU here)
        up = rodrigues(rv[self.free])[:, :2, 2]
        out.append((up / np.sin(np.radians(2.0))).ravel())
        return np.concatenate(out)

    def sparsity(self):
        from scipy.sparse import coo_matrix
        o = self.o
        nobs = len(o["a"])
        nX = 3 * len(self.pts)
        ncol = 6 * self.nf + nX + (len(self.cams) if self.fit_f else 0)
        R_, C_ = [], []

        def add(rows, cols):
            R_.append(np.asarray(rows).ravel()); C_.append(np.asarray(cols).ravel())
        fa, fb = self.fidx[o["a"]], self.fidx[o["a"] + 1]
        r = np.arange(nobs)
        j6, j3 = np.arange(6), np.arange(3)
        for d in range(2):
            rr = 2 * r + d
            for fk in (fa, fb):
                m = fk >= 0
                add(np.repeat(rr[m], 6), (6 * fk[m][:, None] + j6).ravel())
            add(np.repeat(rr, 3), (6 * self.nf + 3 * o["pt"][:, None] + j3).ravel())
            if self.fit_f:
                add(rr, 6 * self.nf + nX + o["cam"])
        r0 = 2 * nobs
        if len(self.g):
            gi = np.arange(len(self.g))
            fk = self.fidx[self.g[:, 1]]
            m = fk >= 0
            add(np.repeat(r0 + gi[m], 6), (6 * fk[m][:, None] + j6).ravel())
            add(np.repeat(r0 + gi, 3), (6 * self.nf + 3 * self.g[:, 0][:, None] + j3).ravel())
            r0 += len(self.g)
        if self.K >= 3:
            n2 = self.K - 2
            for kk in range(3):
                fk = self.fidx[np.arange(n2) + kk]
                for j in range(3):
                    m = fk >= 0
                    add(r0 + 3 * np.arange(n2)[m] + j, 6 * fk[m] + 3 + j)
                    add(r0 + 3 * n2 + 3 * np.arange(n2)[m] + j, 6 * fk[m] + j)
            r0 += 6 * n2
        if len(self.stat):
            for kk in (0, 1):
                fk = self.fidx[self.stat + kk]
                for j in range(3):
                    m = fk >= 0
                    add(r0 + 3 * np.arange(len(self.stat))[m] + j, 6 * fk[m] + 3 + j)
            r0 += 3 * len(self.stat)
        for k in range(self.K - 1):
            for d in range(2):
                for kk in (k, k + 1):
                    i = self.fidx[kk]
                    if i >= 0:
                        add(np.full(6, r0 + 2 * k + d), 6 * i + j6)
        r0 += 2 * (self.K - 1)
        if self.fit_f:
            add(r0 + np.arange(len(self.cams)), 6 * self.nf + nX + np.arange(len(self.cams)))
            r0 += len(self.cams)
        for i in range(self.nf):
            for d in range(2):
                add(np.full(3, r0 + 2 * i + d), 6 * i + j3)
        r0 += 2 * self.nf
        rows, cols = np.concatenate(R_), np.concatenate(C_)
        A = coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(r0, ncol)).tocsr()
        A.data[:] = 1
        return A

    def solve(self, max_nfev=20):
        from scipy.optimize import least_squares
        # x_scale="jac" stalls here (no step accepted); soft_l1 converges much faster than huber
        return least_squares(self.residuals, self.x0(), jac_sparsity=self.sparsity(), method="trf",
                             loss="soft_l1", f_scale=1.5, x_scale=1.0, tr_solver="lsmr", max_nfev=max_nfev)


def ground_pairs(D, ba_cams, obs, X, rv, tr):
    """(point, keyframe) for front road points (label 0 in > 70 % of observations): the observing keyframe at
    which the point is GROUND_X ahead of the ego origin (closest to the band centre) and within 6 m sideways."""
    ci = ba_cams.index("front")
    m = (obs.cam == ci) & np.isfinite(X[obs.pt]).all(1)
    pt, lab, a = obs.pt[m], obs.lab[m], obs.a[m]
    n = np.maximum(np.bincount(pt, minlength=len(X)), 1)
    road = np.bincount(pt, weights=(lab == 0), minlength=len(X)) / n
    k = road[pt] > 0.7
    pt, a = pt[k], a[k]
    Xe = np.einsum("nji,nj->ni", rodrigues(rv[a]), X[pt] - tr[a])
    ok = (Xe[:, 0] > GROUND_X[0]) & (Xe[:, 0] < GROUND_X[1]) & (abs(Xe[:, 1]) < 6)
    pt, a, d = pt[ok], a[ok], abs(Xe[ok, 0] - 0.5 * sum(GROUND_X))
    o = np.lexsort((d, pt))
    pt, a = pt[o], a[o]
    first = np.r_[True, pt[1:] != pt[:-1]]
    return [(int(p_), int(k_)) for p_, k_ in zip(pt[first], a[first])]


def step_ba(D, a, init_from="init.npz", out_name="ba"):
    if out_name == "ba":
        (D.vo / "ba2.npz").unlink(missing_ok=True)
    ini = np.load(D.vo / init_from)
    kf, kf_t, Twe, flags = ini["kf"], ini["t"], ini["T_world_ego"], ini["flags"]
    rv = np.array([rotvec(T[:3, :3]) for T in Twe])
    tr = Twe[:, :3, 3].copy()
    ba_cams = a.ba_cams.split(",")
    t0 = time.time()
    obs, npt = gather(D, kf_t, ba_cams)
    stationary = [k for k in range(len(kf) - 1) if flags[k + 1] & Q_STATIONARY]
    W, S = a.window, a.window // 2
    starts = list(range(0, max(1, len(kf) - W) + 1, S))
    if starts[-1] + W < len(kf):
        starts.append(len(kf) - W)
    stats, f_hist = [], []
    for wi, s in enumerate(starts):
        e = min(len(kf), s + W)
        X = triangulate_all(D, ba_cams, obs, npt, rv, tr)
        ground = ground_pairs(D, ba_cams, obs, X, rv, tr)
        fixed = {0} if s == 0 else set(range(s, min(s + 3, e)))
        P = Problem(D, ba_cams, obs, X, rv, tr, s, e, fixed, ground, stationary, a.fit_f)
        r0 = P.residuals(P.x0())
        r = P.solve(a.max_nfev)
        rvn, trn, Xn, f = P.unpack(r.x)
        rv[s:e], tr[s:e] = rvn, trn
        no = 2 * len(P.o["a"])
        e_px = np.linalg.norm(r.fun[:no].reshape(-1, 2), axis=1)
        per = {cam: round(float(np.median(e_px[P.o["cam"] == ci])), 3) for ci, cam in enumerate(ba_cams)}
        gz = r.fun[no:no + len(P.g)] * SIG_GROUND
        stats.append(dict(window=[int(s), int(e)], t=[round(float(kf_t[s]), 2), round(float(kf_t[e - 1]), 2)],
                          points=len(P.pts), obs=int(no // 2), ground=len(P.g),
                          med_px_before=round(float(np.median(np.linalg.norm(r0[:no].reshape(-1, 2), axis=1))), 3),
                          med_px=per, ground_abs_med_m=round(float(np.median(abs(gz))), 3) if len(gz) else None,
                          f=[round(float(v), 1) for v in f], nfev=int(r.nfev)))
        f_hist.append(f)
        log(f"  window {wi + 1}/{len(starts)} t {kf_t[s]:.1f}-{kf_t[e - 1]:.1f}: {len(P.pts)} pts, {no // 2} obs, "
            f"{len(P.g)} ground; median px {stats[-1]['med_px_before']} -> {per}; |z_ground| med "
            f"{stats[-1]['ground_abs_med_m']} m; f {np.round(f, 1).tolist()} ({time.time() - t0:.0f} s)")
    Tn = np.tile(np.eye(4), (len(kf), 1, 1))
    Tn[:, :3, :3] = rodrigues(rv)
    Tn[:, :3, 3] = tr
    np.savez(D.vo / f"{out_name}.npz", kf=kf, t=kf_t, T_world_ego=Tn, flags=flags)
    rep = dict(windows=stats, cams=ba_cams, seconds=round(time.time() - t0, 1),
               f_final={c: round(float(np.median([fh[i] for fh in f_hist])), 1) for i, c in enumerate(ba_cams)})
    (D.vo / f"{out_name}.json").write_text(json.dumps(rep, indent=1))
    if a.fit_f:
        for c, fv in rep["f_final"].items():
            update_rig_camera(D, c, f=fv, note="focal length: median over BA windows (pipeline/lite/vo.py ba)")


# ----------------------------------------------------------------------------- write
def interp_poses(kf_t, T, t):
    """Pose at times t: rotation slerp, translation linear (clamped at the ends)."""
    from scipy.spatial.transform import Rotation, Slerp
    t = np.clip(t, kf_t[0], kf_t[-1])
    R = Slerp(kf_t, Rotation.from_matrix(T[:, :3, :3]))(t).as_matrix()
    out = np.tile(np.eye(4), (len(t), 1, 1))
    out[:, :3, :3] = R
    for j in range(3):
        out[:, j, 3] = np.interp(t, kf_t, T[:, j, 3])
    return out


def load_vo(D):
    src = next(p for p in (D.vo / "ba2.npz", D.vo / "ba.npz", D.vo / "init.npz") if p.exists())
    d = np.load(src)
    return d["t"], d["T_world_ego"], d["flags"], src.name


def step_write(D, a):
    from scipy.ndimage import uniform_filter1d
    from pipeline.ingest.video_only import keyframes_from_motion
    kf_t, T, flags, src = load_vo(D)
    t = D.t["front"]
    P = interp_poses(kf_t, T, t)
    x, y, z = P[:, 0, 3], P[:, 1, 3], P[:, 2, 3]
    yaw = np.unwrap(np.arctan2(P[:, 1, 0], P[:, 0, 0]))
    pitch = np.arcsin(np.clip(-P[:, 2, 0], -1, 1))
    roll = np.arctan2(P[:, 2, 1], P[:, 2, 2])
    step = np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1)
    odo = np.concatenate([[0.0], np.cumsum(step)])
    speed = np.gradient(uniform_filter1d(odo, 5, mode="nearest"), t)
    fl = np.interp(t, kf_t, flags.astype(float))
    q = np.zeros(len(t), np.uint8)
    q[speed < 0.05] |= Q_STATIONARY
    q[fl >= Q_VO_FAIL] |= Q_VO_FAIL
    (D.root / "poses").mkdir(exist_ok=True)
    np.savez(D.root / "poses/ego.npz", t=t, T_world_ego=P, sigma_pos=0.05 + 0.01 * odo,
             sigma_rot=np.radians(0.2) * (1 + t / 30.0), n_tracks=np.zeros(len(t), np.int32), quality_flag=q)
    np.savez(D.root / "data/drive/timeline.npz", t=t, seq=np.arange(len(t)), x=x, y=y, z=z, yaw=yaw,
             heading=-yaw, pitch=pitch, roll=roll, speed=speed, odo=odo)
    kf = keyframes_from_motion(D.root, D.t, t, odo, speed, step=a.kf_step)
    D.meta["poses"] = f"visual odometry (pipeline/lite/vo.py, {src})"
    D.meta["distance_m"] = float(odo[-1])
    (D.root / "data/drive/meta.json").write_text(json.dumps(D.meta, indent=1))
    log(f"write: {len(t)} poses from {src}, path {odo[-1]:.1f} m, max speed {speed.max():.1f} m/s, "
        f"{len(kf['frames']['front'])} front keyframes every {a.kf_step} m")


# ----------------------------------------------------------------------------- check
def road_heights(D, ba_cams=("front",)):
    """Per VO keyframe: median ego-frame height of road tracks in the GROUND_X band, triangulated with the final poses
    from their own observations (the BA's ground term pulls these to 0, so this is a consistency check)."""
    kf_t, T, flags, _ = load_vo(D)
    rv = np.array([rotvec(M[:3, :3]) for M in T])
    tr = T[:, :3, 3].copy()
    obs, npt = gather(D, kf_t, list(ba_cams))
    X = triangulate_all(D, list(ba_cams), obs, npt, rv, tr)
    g = ground_pairs(D, list(ba_cams), obs, X, rv, tr)
    by = {}
    for p_, k in g:
        Xe = rodrigues(rv[k][None])[0].T @ (X[p_] - tr[k])
        by.setdefault(k, []).append(Xe[2])
    ks = np.array(sorted(by))
    return kf_t[ks], np.array([np.median(by[k]) for k in ks]), np.array([len(by[k]) for k in ks])


def path_overlay(D, times, out_png, horizon_s=6.0, half=(0.8, 1.75)):
    """Front images at `times` with the ego's own future ground path projected: wheel tracks (+-0.8 m, yellow),
    a 3.5 m lane centred on the path (+-1.75 m, magenta), ticks every 5 m of travel (green)."""
    import cv2
    c = D.rig["front"]
    tl = np.load(D.root / "data/drive/timeline.npz")
    traj = crig.Trajectory(D.root / "poses/ego.npz")
    tiles = []
    for t in times:
        n = int(np.argmin(abs(D.t["front"] - t)))
        im = cv2.imread(str(D.root / "data/drive/frames/front" / f"{n:06d}.jpg"))
        t0 = D.t["front"][n]
        o0 = np.interp(t0, tl["t"], tl["odo"])
        # sample the future path by distance (0.25 m), up to horizon_s or 40 m
        o1 = min(np.interp(t0 + horizon_s, tl["t"], tl["odo"]), o0 + 40)
        ss = np.arange(o0 + 0.5, o1, 0.25)
        tt = np.interp(ss, tl["odo"], tl["t"])
        Te = traj.T_world_ego(tt)
        Ti = np.linalg.inv(crig.T_world_cam(c, t0, trajectory=traj))
        for off, col in [(-half[0], (0, 230, 255)), (half[0], (0, 230, 255)), (-half[1], (255, 0, 255)),
                         (half[1], (255, 0, 255))]:
            Pg = np.stack([np.zeros_like(ss), np.full_like(ss, off), np.zeros_like(ss), np.ones_like(ss)], 1)
            X = np.einsum("nij,nj->ni", Te, Pg)[:, :3]
            Xc = X @ Ti[:3, :3].T + Ti[:3, 3]
            uv, ok = c.project(Xc)
            ok = (Xc[:, 2] > 1.0)
            pts = (uv - 0.5).astype(np.int32)
            for i in range(len(pts) - 1):
                if ok[i] and ok[i + 1]:
                    cv2.line(im, tuple(pts[i]), tuple(pts[i + 1]), col, 1, cv2.LINE_AA)
        for k in range(0, len(ss), 20):
            Pg = np.array([[0, -half[1], 0, 1], [0, half[1], 0, 1]], float)
            X = (Te[k] @ Pg.T).T[:, :3]
            Xc = X @ Ti[:3, :3].T + Ti[:3, 3]
            uv, _ = c.project(Xc)
            if (Xc[:, 2] > 1).all():
                cv2.line(im, tuple((uv[0] - 0.5).astype(int)), tuple((uv[1] - 0.5).astype(int)), (0, 200, 0), 1)
        v = np.interp(t0, tl["t"], tl["speed"])
        cv2.putText(im, f"t={t0:.1f}s v={v:.1f}m/s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        tiles.append(im[:400])
    rows = [np.concatenate(tiles[i:i + 2], 1) for i in range(0, len(tiles) - 1, 2)]
    return save_small_png(np.concatenate(rows, 0), out_png)


def step_check(D, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tl = np.load(D.root / "data/drive/timeline.npz")
    t, x, y, z, yaw, v = tl["t"], tl["x"], tl["y"], tl["z"], tl["yaw"], tl["speed"]
    th, zh, nh = road_heights(D)
    rep = dict(path_m=round(float(tl["odo"][-1]), 1), duration_s=round(float(t[-1] - t[0]), 2),
               max_speed=round(float(v.max()), 2), z_range_m=[round(float(z.min()), 2), round(float(z.max()), 2)],
               road_height_med_m=round(float(np.median(zh)), 3),
               road_height_p10_p90=[round(float(np.percentile(zh, q)), 3) for q in (10, 90)],
               road_height_keyframes=int(len(zh)))
    # straight segments: windows of 3 s with |yaw rate| < 1.5 deg/s throughout -> yaw drift
    yr = np.degrees(np.gradient(yaw, t))
    seg, segs = None, []
    for i in range(len(t)):
        if abs(yr[i]) < 1.5 and v[i] > 3:
            seg = i if seg is None else seg
        else:
            if seg is not None and t[i - 1] - t[seg] > 3:
                segs.append((seg, i - 1))
            seg = None
    if seg is not None and t[-1] - t[seg] > 3:
        segs.append((seg, len(t) - 1))
    rep["straight_segments"] = [dict(t=[round(float(t[s]), 1), round(float(t[e]), 1)],
                                     yaw_change_deg=round(float(np.degrees(yaw[e] - yaw[s])), 2),
                                     length_m=round(float(tl["odo"][e] - tl["odo"][s]), 1)) for s, e in segs]
    for name in ("ba", "ba2"):
        if (D.vo / f"{name}.json").exists():
            b = json.loads((D.vo / f"{name}.json").read_text())
            rep[f"{name}_median_px"] = {c: round(float(np.median([w["med_px"][c] for w in b["windows"]])), 3)
                                        for c in b["cams"]}
            rep[f"{name}_ground_abs_med_m"] = round(float(np.median([w["ground_abs_med_m"] or 0 for w in b["windows"]])), 3)
            rep[f"{name}_seconds"] = b["seconds"]
    if (D.vo / "calib.json").exists():
        rep["calib"] = {c: h[-1] for c, h in json.loads((D.vo / "calib.json").read_text()).items()}
    if (D.vo / "init.json").exists():
        rep["init"] = json.loads((D.vo / "init.json").read_text())
    log(json.dumps(rep, indent=1))
    (D.vo / "report.json").write_text(json.dumps(rep, indent=1))
    fig = plt.figure(figsize=(13, 6), dpi=80)
    ax = fig.add_subplot(1, 2, 1)
    sc = ax.scatter(x, y, c=v, s=4, cmap="viridis")
    ax.plot(x[0], y[0], "ko")
    for tm in range(0, int(t[-1]) + 1, 5):
        i = int(np.argmin(abs(t - tm)))
        ax.annotate(f"{tm}s", (x[i], y[i]), fontsize=8)
    ax.set_aspect("equal"); ax.grid(alpha=.3); ax.set_xlabel("x (m, forward at t=0)"); ax.set_ylabel("y (m, left)")
    fig.colorbar(sc, ax=ax, shrink=.7, label="speed (m/s)")
    ax.set_title(f"VO path {rep['path_m']} m")
    ax2 = fig.add_subplot(3, 2, 2); ax2.plot(t, v); ax2.set_ylabel("speed m/s"); ax2.grid(alpha=.3)
    ax3 = fig.add_subplot(3, 2, 4); ax3.plot(t, np.degrees(yaw)); ax3.set_ylabel("yaw deg"); ax3.grid(alpha=.3)
    ax4 = fig.add_subplot(3, 2, 6)
    ax4.plot(t, z, label="ego z (m)")
    ax4.plot(th, zh, ".", ms=3, label="road pts 7.5-16 m ahead: median ego-frame height")
    ax4.set_ylabel("m"); ax4.set_xlabel("t (s)"); ax4.grid(alpha=.3); ax4.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(a.report / "hw3-vo-trajectory.png"); plt.close(fig)
    ts = [float(s) for s in a.overlay_t.split(",")]
    p, kb = path_overlay(D, ts, a.report / "hw3-vo-path-overlay.png")
    log(f"wrote {p} ({kb:.0f} kB)")
    # BEV strip: lane lines / dashes in metres (independent of the BA's own residuals)
    import cv2
    S, L, img, cnt = bev_strip(D)
    segs = []
    for s0 in np.arange(0, S[-1], 80.0):
        m = (S >= s0) & (S < s0 + 80)
        if m.sum() > 400:
            segs.append(dict(s=[round(float(s0), 1), round(float(min(s0 + 80, S[-1])), 1)],
                             lines=dash_period(S[m], L, img[m], cnt[m])))
    rep["bev_lines"] = segs
    log(json.dumps(segs))
    (D.vo / "report.json").write_text(json.dumps(rep, indent=1))
    im = np.clip(img, 0, 255).astype(np.uint8).T[::-1].copy()  # rows: l from +6 m (top) to -6 m
    im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    ds = S[1] - S[0]
    for x in range(0, im.shape[1], int(round(10 / ds))):
        cv2.line(im, (x, 0), (x, 8), (0, 220, 255), 1)
        cv2.putText(im, f"{S[x]:.0f}", (x + 2, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 220, 255), 1)
    yc = int(np.argmin(abs(L[::-1])))
    im[yc, ::4] = (255, 0, 255)  # ego path
    w = 1500
    parts = [im[:, i:i + w] for i in range(0, im.shape[1], w)]
    parts = [np.pad(q, ((0, 8), (0, w - q.shape[1]), (0, 0))) for q in parts]
    p, kb = save_small_png(np.concatenate(parts, 0), a.report / "hw3-vo-bev.png")
    log(f"wrote {p} ({kb:.0f} kB)")


# ----------------------------------------------------------------------------- lens / mount refinement
class CamCalib:
    """One camera's orientation (small rotation delta, prior sigma 3 deg), focal length (prior 10 %) and, for
    fisheyes, k1 (prior 0.05), with the ego poses held fixed and its own tracks' points free."""

    def __init__(self, D, cam, obs, X, rv, tr):
        self.D, self.cam = D, cam
        self.c = D.rig[cam]
        ok = np.isfinite(X[obs.pt]).all(1)
        idx = np.nonzero(ok)[0]
        cnt = np.bincount(obs.pt[idx], minlength=len(X))
        idx = idx[cnt[obs.pt[idx]] >= 3]
        pts, inv = np.unique(obs.pt[idx], return_inverse=True)
        R, p = poses_at(rv, tr, obs.a[idx], obs.al[idx])
        self.R, self.p, self.pt = R, p, inv
        self.uv = np.stack([obs.u[idx], obs.v[idx]], 1)
        self.X0 = X[pts]
        self.Rc0 = self.c.T_ego_cam[:3, :3].copy()
        self.pc = self.c.T_ego_cam[:3, 3]
        self.f0 = self.c.params[0]
        self.k0 = self.c.params[4]
        self.fish = self.c.model == "OPENCV_FISHEYE"
        self.np = len(pts)

    def model(self, x):
        d, lf, k1 = x[:3], x[3], x[4]
        Rc = self.Rc0 @ Rmat(d)
        X = x[5:].reshape(-1, 3)
        Xe = np.einsum("nji,nj->ni", self.R, X[self.pt] - self.p)
        Xc = (Xe - self.pc) @ Rc
        return Xc, self.f0 * np.exp(lf), k1, Rc

    def residuals(self, x):
        Xc, f, k1, _ = self.model(x)
        c = self.c
        old = c.params[4]
        c.params[4] = k1
        uv = project_cam(c, Xc, f)
        c.params[4] = old
        r = uv - self.uv
        r[Xc[:, 2] <= 0.05] = 30.0
        pri = [x[:3] / np.radians(3.0), [x[3] / 0.10], [(x[4] - self.k0) / 0.05 if self.fish else x[4] / 1e-3]]
        return np.concatenate([r.ravel(), np.concatenate(pri)])

    def sparsity(self):
        from scipy.sparse import coo_matrix
        n = len(self.pt)
        rows, cols = [], []
        for d in range(2):
            rr = 2 * np.arange(n) + d
            for j in range(5):
                rows.append(rr); cols.append(np.full(n, j))
            for j in range(3):
                rows.append(rr); cols.append(5 + 3 * self.pt + j)
        for j in range(5):
            rows.append([2 * n + j]); cols.append([j])
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        return coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(2 * n + 5, 5 + 3 * self.np)).tocsr()

    def solve(self, max_nfev=30):
        from scipy.optimize import least_squares
        x0 = np.concatenate([np.zeros(3), [0.0], [self.k0], self.X0.ravel()])
        r0 = self.residuals(x0)
        r = least_squares(self.residuals, x0, jac_sparsity=self.sparsity(), method="trf", loss="soft_l1",
                          f_scale=1.5, x_scale=1.0, tr_solver="lsmr", max_nfev=max_nfev)
        n = 2 * len(self.pt)
        e0 = np.median(np.linalg.norm(r0[:n].reshape(-1, 2), axis=1))
        e1 = np.median(np.linalg.norm(r.fun[:n].reshape(-1, 2), axis=1))
        _, f, k1, Rc = self.model(r.x)
        return dict(R_ec=Rc, f=float(f), k1=float(k1), med_px0=float(e0), med_px=float(e1),
                    rot_deg=float(np.degrees(np.linalg.norm(r.x[:3]))), obs=len(self.pt), pts=self.np)


def step_calib(D, a):
    """Refine the non-front lenses (orientation, focal length, fisheye k1) against the front-only VO poses."""
    kf_t, T, flags, src = load_vo(D)
    rv = np.array([rotvec(M[:3, :3]) for M in T])
    tr = T[:, :3, 3].copy()
    out = {}
    for cam in a.calib_cams.split(","):
        hist = []
        for it in range(a.calib_iters):
            obs, npt = gather(D, kf_t, [cam], max_new=60)
            X = triangulate_all(D, [cam], obs, npt, rv, tr)
            C = CamCalib(D, cam, obs, X, rv, tr)
            r = C.solve()
            hist.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "R_ec"})
            log(f"calib {cam} round {it + 1}: {C.np} pts, median px {r['med_px0']:.2f} -> {r['med_px']:.2f}, "
                f"rotation {r['rot_deg']:.2f} deg, f {C.f0:.1f} -> {r['f']:.1f}, k1 {C.k0:+.3f} -> {r['k1']:+.3f}")
            update_rig_camera(D, cam, R_ec=r["R_ec"], f=r["f"],
                              note=f"orientation / f / k1 refined against the front VO poses ({src}), "
                                   f"{len(hist)} round(s); median reprojection {r['med_px']:.2f} px")
            p = D.root / "calib/rig.json"
            doc = json.loads(p.read_text())
            if D.rig[cam].model == "OPENCV_FISHEYE":
                doc["cameras"][cam]["params"][4] = r["k1"]
                doc["cameras"][cam]["vo_refined"]["k1"] = round(r["k1"], 4)
            p.write_text(json.dumps(doc, indent=1))
            D.rig = crig.load_rig(p)
        out[cam] = hist
    (D.vo / "calib.json").write_text(json.dumps(out, indent=1))


# ----------------------------------------------------------------------------- BEV strip (scale / consistency evidence)
def bev_strip(D, step=0.05, half=6.0, near=7.0, far=16.0, every=2):
    """Road texture in path coordinates (s along the VO path, l to the left), averaged over the front frames
    that saw each cell 7-16 m ahead. If the poses are consistent, lane lines come out straight and sharp and
    dashes are not doubled; lane width and dash period can be read off in metres."""
    from pipeline.lite.rig_prior import bilinear
    tl = np.load(D.root / "data/drive/timeline.npz")
    traj = crig.Trajectory(D.root / "poses/ego.npz")
    c = D.rig["front"]
    odo, tt = tl["odo"], tl["t"]
    S = np.arange(odo[0], odo[-1], step)
    L = np.arange(-half, half + 1e-9, step)
    ts = np.interp(S, odo, tt)
    Te = traj.T_world_ego(ts)
    P = np.stack(np.broadcast_arrays(0.0 * L[None, :], L[None, :], 0.0 * L[None, :], 1.0 + 0 * L[None, :]), -1)
    W = np.einsum("sij,slj->sli", Te, np.broadcast_to(P, (len(S),) + P.shape[1:]))[..., :3]
    acc = np.zeros((len(S), len(L)))
    cnt = np.zeros((len(S), len(L)))
    for n in range(0, len(D.t["front"]), every):
        t0 = D.t["front"][n]
        o0 = np.interp(t0, tt, odo)
        i0, i1 = np.searchsorted(S, o0 + near - 2), np.searchsorted(S, o0 + far + 2)
        if i1 <= i0:
            continue
        Ti = np.linalg.inv(crig.T_world_cam(c, t0, trajectory=traj))
        Xw = W[i0:i1].reshape(-1, 3)
        Xc = Xw @ Ti[:3, :3].T + Ti[:3, 3]
        uv, ok = c.project(Xc)
        ok &= (Xc[:, 2] > near - 1.7) & (Xc[:, 2] < far - 1.7)
        g = D.gray(c.name, n).astype(np.float32)
        val = bilinear(g, uv - 0.5)
        ok &= np.isfinite(val)
        a = acc[i0:i1].reshape(-1)
        k = cnt[i0:i1].reshape(-1)
        a[ok] += val[ok]
        k[ok] += 1
        acc[i0:i1] = a.reshape(i1 - i0, -1)
        cnt[i0:i1] = k.reshape(i1 - i0, -1)
    img = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0)
    return S, L, img, cnt


def dash_period(S, L, img, cnt, lo=12.0, hi=40.0):
    """Lane-paint columns (bright, sustained) and the dominant longitudinal period of the dashed one (m)."""
    from scipy.signal import find_peaks
    ok = cnt > 0
    prof = np.array([np.median(img[ok[:, j], j]) if ok[:, j].sum() > 100 else np.nan for j in range(len(L))])
    hp = img - np.nanmedian(img[ok])
    top = np.array([np.nanpercentile(np.where(ok[:, j], hp[:, j], np.nan), 90) if ok[:, j].sum() > 100 else np.nan
                    for j in range(len(L))])
    pk, _ = find_peaks(np.nan_to_num(top), prominence=8, distance=int(1.0 / (L[1] - L[0])))
    out = []
    for j in pk:
        col = hp[:, max(j - 1, 0):j + 2].mean(1)
        m = ok[:, j]
        x = np.where(m, col, 0.0)
        x = x - x[m].mean()
        x[~m] = 0
        ac = np.correlate(x, x, "full")[len(x) - 1:]
        ac /= ac[0] + 1e-9
        step = S[1] - S[0]
        a, b = int(lo / step), int(hi / step)
        k = a + int(np.argmax(ac[a:b]))
        out.append(dict(l=round(float(L[j]), 2), period_m=round(float(k * step), 2), ac=round(float(ac[k]), 3),
                        bright=round(float(top[j]), 1)))
    return out


# ----------------------------------------------------------------------------- main
STEPS = ["seg", "track", "sync", "init", "ba", "calib", "ba2", "write", "check"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--report", type=Path, default=Path(__file__).resolve().parent / "report")
    ap.add_argument("--ba-cams", default="front,left_repeater,right_repeater")
    ap.add_argument("--window", type=int, default=48, help="BA window (keyframes; half-overlapping)")
    ap.add_argument("--max-nfev", type=int, default=20)
    ap.add_argument("--fit-f", action="store_true", help="also fit one focal length per BA camera")
    ap.add_argument("--calib-cams", default="left_repeater,right_repeater,back")
    ap.add_argument("--calib-iters", type=int, default=2)
    ap.add_argument("--ba2-cams", default="",
                    help="cameras of the second BA (after calib); empty to skip")
    ap.add_argument("--kf-step", type=float, default=1.0, help="metres of VO travel between keyframes")
    ap.add_argument("--overlay-t", default="4,7,10,13,16,19", help="times for the front path overlay")
    a = ap.parse_args(argv)
    D = Drive(a.root.resolve())
    steps = a.steps.split(",")
    T0 = time.time()
    timing = {}
    for s in STEPS:
        if s not in steps:
            continue
        t0 = time.time()
        if s == "seg":
            step_seg(D)
        elif s == "track":
            step_track(D)
        elif s == "sync":
            step_sync(D, a.report / "hw3-sync.png")
        elif s == "ba2":
            if not a.ba2_cams:
                continue
            a.ba_cams = a.ba2_cams
            step_ba(D, a, init_from="ba.npz", out_name="ba2")
        else:
            globals()["step_" + s](D, a)
        timing[s] = round(time.time() - t0, 1)
        log(f"[{s}] {timing[s]} s")
    log(f"total {time.time() - T0:.0f} s {timing}")


if __name__ == "__main__":
    main()
