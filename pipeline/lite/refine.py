#!/usr/bin/env python3
"""Visual pose refinement + per-camera time sync for any drive (Task Q, lite tier).

    OMP_NUM_THREADS=2 nice -n 10 python -m pipeline.lite.refine --root $RS --t0 0 --t1 60          # all steps
    python -m pipeline.lite.refine --root $RS --steps ba,write --rounds 3

Input: calib/rig.json (lite prior), poses/ego.npz (dead reckoning or VO), data/drive/cams/<cam>.json (frame
times on the shared front clock), N1 semantic masks (masks/semantic) or the VO label cache (vo/seg), and either
every frame on disk (video-only ingest) or the source MP4s (hf_dataset ingest: keyframe JPEGs only).

Steps (intermediates under $RS/refine/; see pipeline/lite/POSES.md for results and limits):
  tracks  per camera KLT over every --track-step-th frame (fb check), inside the rig mask, away from sky / road
          users (nearest keyframe label, dilated). hw3/video-only drives reuse vo/tracks_<cam>.npz.
  lag     each camera's own yaw rate (5-point rotations, pipeline/lite/vo.py) against the front's, and the lag
          of the initial trajectory (telemetry heading) behind the front video (applied to telemetry only).
  xcam    SIFT tracks across cameras on the keyframes (adjacent cameras at the same time and a few lags,
          consecutive keyframes of one camera, union-find); the only observations that tie clocks together.
  coarse  whole-frame clock errors: rig solve on the initial trajectory with a +-1 s offset prior; a camera is
          shifted only if |offset| > 5 frames and two interleaved halves agree within 3 frames.
  ba      R rounds of SLAM-style alternation (the "map-anchored" loop of PLAN Task Q addendum 2):
            poses: windowed BA over ego knots (uniform --knot-dt, 6-DoF each, pose at any instant = geodesic
              interpolation between its two knots) + 3D points, every camera observed at its own row time
              t_frame + time_offset_s + (v/H - 0.5) rs_readout_s (pipeline/common/rig.py row_time, the
              convention of pipeline/calib); soft (never robustified) priors: relative motion of the initial
              trajectory (telemetry speed + yaw, or VO), no side slip / vertical motion, ego attitude and height
              near the initial (planar) trajectory, and without telemetry road points on the ego ground plane
              (scale). Each window's correction is carried rigidly to the knots after it.
            rig: all observations at once with the poses fixed and points free (Levenberg-Marquardt, Schur
              complement on the points): per camera time_offset_s (prior: coarse value +- 20 ms), rs_readout_s
              (rig value or 25 ms, +- 10 ms), rotation, optionally mount position / focal / k1 k2 / principal
              point (--rig-free); the front camera is the reference (only its readout and orientation are
              free). Formal sigmas from the Schur complement of J^T J; split-half check on even / odd 5 s
              blocks; reported sigma = hypot(formal, half the split-half difference).
            landmarks: static poles (maps/semantics/static.json) re-identified in every keyframe's N1 mask by
              projection (single pole run inside a search window) -> long-baseline column observations (front
              ahead, pillars / repeaters abeam, back behind), pole positions free, from round 2.
  write   poses/ego.npz (original kept as poses/ego_dr.npz or ego_vo.npz; outside the window the original is
          rigidly attached at both ends; a near-planar input stays planar: z = 0, slow roll / pitch removed),
          calib/rig.json (original kept as calib/rig_prior.json) and calib/sync.json (offsets ms +- sigma,
          readout, reprojection per camera and round, landmark counts, cross-checks).
  handoff vehicle tracks (pipeline/semantics/vehicles.py) handed off between adjacent cameras: residual clock
          error per camera pair from the jump across the viewing ray (coarse, +-50-100 ms; monocular depth).
  inject  validation on real data: shift the frame times of chosen cameras (e.g. left_repeater:12,back:-7 ms)
          and solve again (rig only, and two full rounds); tests/test_refine.py does the same on a synthetic rig.

World: as the input poses (x forward at t0, y left, z up). Pixels: COLMAP centres (top-left pixel centre 0.5).
"""
import os
import argparse, json, shutil, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common import rig as crig  # noqa: E402
from pipeline.lite.common import GRID, atomic_write_json  # noqa: E402

MOVABLE = list(range(11, 19))
SKY, ROAD, POLE, SIGN, LIGHT = 10, 0, 5, 7, 6


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------- drive access
class Drive:
    def __init__(self, root, t0=None, t1=None):
        self.root = Path(root)
        self.meta = json.loads((self.root / "data/drive/meta.json").read_text())
        self.fps = float(self.meta["fps"])
        self.out = self.root / "refine"
        self.out.mkdir(exist_ok=True)
        self.rig_path = self.root / "calib/rig_prior.json"
        if not self.rig_path.exists():
            self.rig_path = self.root / "calib/rig.json"
        self.rig_json = json.loads(self.rig_path.read_text())
        self.rig = crig.load_rig(self.rig_path)
        self.cams = list(self.rig_json["cameras"])
        self.tables = {c: json.loads((self.root / "data/drive/cams" / f"{c}.json").read_text()) for c in self.cams}
        self.t = {c: np.array([r["t"] for r in self.tables[c]]) for c in self.cams}
        self.hf = "clip" in self.tables["front"][0] and isinstance(self.tables["front"][0]["clip"], str)
        self.video_only = (self.root / "vo").is_dir()
        # the trajectory we start from: the original, never the refined one
        for name in ("ego_dr.npz", "ego_vo.npz"):
            if (self.root / "poses" / name).exists():
                self.init_poses = self.root / "poses" / name
                break
        else:
            self.init_poses = self.root / "poses/ego.npz"
        self.t0 = float(t0) if t0 is not None else float(self.t["front"][0])
        self.t1 = float(t1) if t1 is not None else float(self.t["front"][-1])
        self._kf = None

    def keyframes(self, cam):
        """(n, t) of the depth / mask keyframes of one camera."""
        if self._kf is None:
            p = self.root / "depth/keyframes.json"
            self._kf = json.loads(p.read_text())["frames"] if p.exists() else {}
        e = self._kf.get(cam, [])
        return np.array([r["n"] for r in e], int), np.array([r["t"] for r in e], float)

    def label_source(self, cam):
        """Callable n -> label image on GRID (or None): N1 masks at keyframes, else the VO label cache."""
        import cv2
        kn, kt = self.keyframes(cam)
        sem = self.root / "masks/semantic" / cam
        have = np.array([(sem / f"{n:06d}.png").exists() for n in kn], bool) if len(kn) else np.zeros(0, bool)
        kn, kt = kn[have], kt[have]
        vo_seg = self.root / "vo/seg" / cam
        vo_n = np.array(sorted(int(p.stem) for p in vo_seg.glob("*.png"))) if vo_seg.is_dir() else np.zeros(0, int)
        cache = {}

        def get(n):
            if len(vo_n):
                m = int(vo_n[np.argmin(abs(vo_n - n))])
                path = vo_seg / f"{m:06d}.png"
            elif len(kn):
                m = int(kn[np.argmin(abs(kt - self.t[cam][n]))])
                path = sem / f"{m:06d}.png"
            else:
                return None
            if path not in cache:
                if len(cache) > 8:
                    cache.clear()
                cache[path] = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            return cache[path]
        return get


def iter_frames_hf(D, cam, rows):
    """Gray frames of the given table rows (sorted by n) decoded from the hf source MP4s."""
    import av
    src = Path(D.meta.get("src", os.path.expanduser("~/orca/datasets/tesla-fsd-drive-5min")))
    by_clip = {}
    for r in rows:
        by_clip.setdefault(r["clip"], {})[r["idx"]] = r["n"]
    for clip in sorted(by_clip):
        want = by_clip[clip]
        last = max(want)
        with av.open(str(src / "videos" / clip / f"{cam}.mp4")) as con:
            st = con.streams.video[0]
            st.thread_type, st.thread_count = "AUTO", 2
            for i, fr in enumerate(con.decode(st)):
                if i in want:
                    yield want[i], fr.to_ndarray(format="gray")
                if i >= last:
                    break


def iter_frames_disk(D, cam, rows):
    import cv2
    for r in rows:
        p = D.root / "data/drive/frames" / cam / f"{r['n']:06d}.jpg"
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if g is not None:
            yield r["n"], g


def prefetch(gen, depth=4):
    """PERF: run a frame generator (video decode / JPEG reads release the GIL) on a helper thread, `depth` frames
    ahead, so decoding overlaps the KLT tracking; same frames in the same order."""
    import queue
    import threading
    q, END = queue.Queue(depth), object()
    stop = threading.Event()

    def work():
        try:
            for item in gen:
                while not stop.is_set():
                    try:
                        q.put(item, timeout=0.5)
                        break
                    except queue.Full:
                        continue
                if stop.is_set():
                    return
            q.put(END)
        except BaseException as e:   # re-raised in the consumer
            q.put(e)

    th = threading.Thread(target=work, daemon=True)
    th.start()
    try:
        while True:
            item = q.get()
            if item is END:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()


# ----------------------------------------------------------------------------- tracks
def track_camera(D, cam, step, max_pts, fb=0.6, min_dist=None, road_quota=0, scale=None):
    """KLT over every step-th frame of cam inside [t0 - 0.5, t1 + 0.5]. Returns dict of arrays
    (n, id, u, v [native-resolution COLMAP pixels], label)."""
    import cv2
    c = D.rig[cam]
    if scale is None:
        scale = max(1, int(round(c.width / 1448))) if cam == "front" else max(1, int(round(c.width / 724)))
    W, H = c.width // scale, c.height // scale
    mask0 = cv2.resize(c.mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    mask0 = cv2.erode(mask0, np.ones((7, 7), np.uint8))
    min_dist = min_dist or max(6, W // 120)
    lab_of = D.label_source(cam)
    rows = [r for r in D.tables[cam] if D.t0 - 0.5 <= r["t"] <= D.t1 + 0.5]
    rows = [r for r in rows if r["n"] % step == 0]
    frames = prefetch(iter_frames_hf(D, cam, rows) if D.hf else iter_frames_disk(D, cam, rows))
    lk = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    out = {k: [] for k in ("n", "id", "u", "v", "label")}
    prev, pts, ids, nid, last_n = None, np.zeros((0, 2), np.float32), np.zeros(0, np.int64), 0, None
    t_start = time.time()
    for k, (n, g) in enumerate(frames):
        if scale != 1:
            g = cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA)
        lab = lab_of(n)
        if lab is not None:
            lab = cv2.resize(lab, (W, H), interpolation=cv2.INTER_NEAREST)
            bad = (lab == SKY) | np.isin(lab, MOVABLE)
            bad = cv2.dilate(bad.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
            m = (mask0 > 0) & ~bad
            road = cv2.erode((lab == ROAD).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        else:
            lab = np.full((H, W), 255, np.uint8)
            m, road = mask0 > 0, np.zeros((H, W), bool)
        m8 = m.astype(np.uint8) * 255
        if prev is not None and len(pts) and n - last_n <= 2 * step:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, pts.reshape(-1, 1, 2), None, **lk)
            p0, st2, _ = cv2.calcOpticalFlowPyrLK(g, prev, p1, None, **lk)
            p1, p0 = p1.reshape(-1, 2), p0.reshape(-1, 2)
            ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(p0 - pts, axis=1) < fb)
            xi = np.clip(p1[:, 0], 0, W - 1).astype(int)
            yi = np.clip(p1[:, 1], 0, H - 1).astype(int)
            ok &= m8[yi, xi] > 0
            pts, ids = p1[ok], ids[ok]
        else:
            pts, ids = np.zeros((0, 2), np.float32), np.zeros(0, np.int64)
        if len(pts) < max_pts:
            mm = m8.copy()
            for x, y in pts.astype(int):
                cv2.circle(mm, (int(x), int(y)), min_dist, 0, -1)
            new = cv2.goodFeaturesToTrack(g, max_pts - len(pts), 0.005, min_dist, mask=mm, blockSize=7)
            if new is not None:
                new = new.reshape(-1, 2).astype(np.float32)
                pts = np.concatenate([pts, new])
                ids = np.concatenate([ids, np.arange(nid, nid + len(new))])
                nid += len(new)
        if road_quota:
            xi = np.clip(pts[:, 0], 0, W - 1).astype(int)
            yi = np.clip(pts[:, 1], 0, H - 1).astype(int)
            have = int(road[yi, xi].sum())
            if have < road_quota:
                mm = (road & m).astype(np.uint8) * 255
                for x, y in pts.astype(int):
                    cv2.circle(mm, (int(x), int(y)), 6, 0, -1)
                new = cv2.goodFeaturesToTrack(g, road_quota - have, 0.0005, 6, mask=mm, blockSize=5)
                if new is not None:
                    new = new.reshape(-1, 2).astype(np.float32)
                    pts = np.concatenate([pts, new])
                    ids = np.concatenate([ids, np.arange(nid, nid + len(new))])
                    nid += len(new)
        li = lab[np.clip(pts[:, 1].astype(int), 0, H - 1), np.clip(pts[:, 0].astype(int), 0, W - 1)]
        out["n"].append(np.full(len(pts), n, np.int32))
        out["id"].append(ids.copy())
        out["u"].append((pts[:, 0] + 0.5) * scale)
        out["v"].append((pts[:, 1] + 0.5) * scale)
        out["label"].append(li.astype(np.uint8))
        prev, last_n = g, n
        if (k + 1) % 300 == 0:
            log(f"  track {cam}: {k + 1}/{len(rows)} frames, {len(pts)} pts, {time.time() - t_start:.0f} s")
    res = {k: np.concatenate(v) for k, v in out.items()}
    log(f"track {cam}: {len(rows)} frames (every {step}), {nid} tracks, {len(res['n']) / max(1, len(rows)):.0f} "
        f"pts/frame at 1/{scale} res, {time.time() - t_start:.0f} s")
    return res


def step_tracks(D, a):
    for cam in D.cams:
        p = D.out / f"tracks_{cam}.npz"
        if p.exists():
            continue
        vo_p = D.root / "vo" / f"tracks_{cam}.npz"
        if vo_p.exists() and not a.retrack:
            d = np.load(vo_p)
            m = (D.t[cam][d["frame"]] >= D.t0 - 0.5) & (D.t[cam][d["frame"]] <= D.t1 + 0.5)
            res = dict(n=d["frame"][m], id=d["id"][m], u=d["x"][m] + 0.5, v=d["y"][m] + 0.5, label=d["label"][m])
            log(f"tracks {cam}: reused {vo_p.relative_to(D.root)} ({m.sum()} observations)")
        else:
            res = track_camera(D, cam, a.track_step, a.max_pts if cam != "front" else a.max_pts_front,
                               road_quota=300 if cam == "front" else 0)
        np.savez_compressed(p, **res)


class Tracks:
    def __init__(self, D, cam):
        d = np.load(D.out / f"tracks_{cam}.npz")
        self.n, self.id, self.label = d["n"], d["id"], d["label"]
        self.uv = np.stack([d["u"], d["v"]], 1).astype(np.float64)
        self.t = D.t[cam][self.n]
        self.frames = np.unique(self.n)

    def pair(self, a, b):
        ia, ib = np.nonzero(self.n == a)[0], np.nonzero(self.n == b)[0]
        com, xa, xb = np.intersect1d(self.id[ia], self.id[ib], assume_unique=True, return_indices=True)
        return ia[xa], ib[xb]


# ----------------------------------------------------------------------------- cross-camera tracks
XPAIRS_HW4 = [("front", "left_pillar", (0.3, 0.6, 1.0)), ("front", "right_pillar", (0.3, 0.6, 1.0)),
              ("left_pillar", "left_repeater", (0.0, 0.2, 0.4)), ("right_pillar", "right_repeater", (0.0, 0.2, 0.4)),
              ("left_repeater", "back", (0.0, 0.3, 0.6)), ("right_repeater", "back", (0.0, 0.3, 0.6))]
XPAIRS_HW3 = [("front", "left_repeater", (0.6, 1.0, 1.5)), ("front", "right_repeater", (0.6, 1.0, 1.5)),
              ("left_repeater", "back", (0.0, 0.3, 0.6)), ("right_repeater", "back", (0.0, 0.3, 0.6))]


class Features:
    """SIFT on keyframe images (masked: rig mask, sky, road users), small LRU cache."""

    def __init__(self, D, n_feat=2500):
        import cv2
        self.D, self.cache, self.order = D, {}, []
        self.sift = cv2.SIFT_create(nfeatures=n_feat, contrastThreshold=0.02)
        self.labels = {c: D.label_source(c) for c in D.cams}

    def get(self, cam, n):
        import cv2
        key = (cam, n)
        if key in self.cache:
            return self.cache[key]
        c = self.D.rig[cam]
        p = self.D.root / "data/drive/frames" / cam / f"{n:06d}.jpg"
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if g is None:
            return None
        s = max(1, int(round(c.width / 1448)))
        if s > 1:
            g = cv2.resize(g, (c.width // s, c.height // s), interpolation=cv2.INTER_AREA)
        H, W = g.shape
        m = cv2.resize(c.mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        lab = self.labels[cam](n)
        if lab is not None:
            lab = cv2.resize(lab, (W, H), interpolation=cv2.INTER_NEAREST)
            bad = (lab == SKY) | np.isin(lab, MOVABLE)
            m &= ~(cv2.dilate(bad.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
        else:
            lab = np.full((H, W), 255, np.uint8)
        kp, de = self.sift.detectAndCompute(g, (m > 0).astype(np.uint8) * 255)
        if de is None or not len(kp):
            return None
        xy = np.array([k.pt for k in kp], float)
        uv = (xy + 0.5) * s
        li = lab[np.clip(xy[:, 1].astype(int), 0, H - 1), np.clip(xy[:, 0].astype(int), 0, W - 1)]
        f = dict(uv=uv, de=de.astype(np.float32), lab=li, ray=c.unproject(uv))
        self.cache[key] = f
        self.order.append(key)
        if len(self.order) > 80:
            self.cache.pop(self.order.pop(0), None)
        return f


def match_pair(fa, fb, f_px, ratio=0.8, thr_px=1.5):
    """Ratio-test + mutual SIFT matches, verified by a 5-point RANSAC essential matrix on unit rays."""
    import cv2
    from pipeline.lite.vo import essential
    bf = cv2.BFMatcher(cv2.NORM_L2)
    m1 = bf.knnMatch(fa["de"], fb["de"], k=2)
    m2 = bf.match(fb["de"], fa["de"])
    back = {m.queryIdx: m.trainIdx for m in m2}
    ia, ib = [], []
    for pr in m1:
        if len(pr) == 2 and pr[0].distance < ratio * pr[1].distance and back.get(pr[0].trainIdx) == pr[0].queryIdx:
            ia.append(pr[0].queryIdx); ib.append(pr[0].trainIdx)
    ia, ib = np.array(ia, int), np.array(ib, int)
    if len(ia) < 15:
        return ia[:0], ib[:0]
    ra, rb = fa["ray"][ia], fb["ray"][ib]
    ok = np.isfinite(ra).all(1) & np.isfinite(rb).all(1) & (ra[:, 2] > 0.25) & (rb[:, 2] > 0.25)
    ia, ib = ia[ok], ib[ok]
    if len(ia) < 15:
        return ia[:0], ib[:0]
    try:
        r = essential(fa["ray"][ia], fb["ray"][ib], f_px, thresh_px=thr_px)
    except cv2.error:           # degenerate sample (e.g. identical views while standing)
        r = None
    if r is None or r[2].sum() < 12:
        return ia[:0], ib[:0]
    return ia[r[2]], ib[r[2]]


def step_xcam(D, a):
    """Cross-camera tracks from SIFT on the keyframes: consecutive keyframes of each camera plus adjacent-camera
    pairs (same time and a few look-ahead lags), linked by union-find; tracks seen by >= 2 cameras with >= 3
    observations are kept (refine/xcam.npz: cam, n, tf, u, v, label, track)."""
    pairs = XPAIRS_HW4 if "left_pillar" in D.cams else XPAIRS_HW3
    F = Features(D)
    kf = {}
    for cam in D.cams:
        kn, kt = D.keyframes(cam)
        sem = D.root / "masks/semantic" / cam
        have = np.array([(D.root / "data/drive/frames" / cam / f"{n:06d}.jpg").exists() and
                         (D.video_only or (sem / f"{n:06d}.png").exists()) for n in kn], bool)
        m = have & (kt >= D.t0) & (kt <= D.t1)
        kf[cam] = (kn[m], kt[m])
    parent, F_obs = {}, {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx
    jobs = []
    for cam in D.cams:
        kn, kt = kf[cam]
        jobs += [(kt[i], cam, kn[i], cam, kn[i + 1]) for i in range(len(kn) - 1)]
    for A, B, dts in pairs:
        if A not in kf or B not in kf:
            continue
        ka, ta = kf[A]
        kb, tb = kf[B]
        if not len(ka) or not len(kb):
            continue
        for j in range(len(kb)):
            for dt in dts:
                i = int(np.argmin(abs(ta - (tb[j] - dt))))
                if abs(ta[i] - (tb[j] - dt)) < 0.15:
                    jobs.append((ta[i], A, ka[i], B, kb[j]))
    jobs.sort(key=lambda j: j[0])
    t_start = time.time()
    nmatch = {}
    for k, (_, A, na, B, nb) in enumerate(jobs):
        fa, fb = F.get(A, na), F.get(B, nb)
        if fa is None or fb is None:
            continue
        ia, ib = match_pair(fa, fb, min(D.rig[A].params[0], D.rig[B].params[0]))
        for x, y in zip(ia, ib):
            union((A, int(na), int(x)), (B, int(nb), int(y)))
        key = f"{A}-{B}" if A != B else A
        nmatch[key] = nmatch.get(key, 0) + len(ia)
        for x in ia:
            F_obs[(A, int(na), int(x))] = (fa["uv"][x], fa["lab"][x])
        for y in ib:
            F_obs[(B, int(nb), int(y))] = (fb["uv"][y], fb["lab"][y])
        if (k + 1) % 500 == 0:
            log(f"  xcam {k + 1}/{len(jobs)} pairs, {time.time() - t_start:.0f} s")
    groups = {}
    for node in F_obs:
        groups.setdefault(find(node), []).append(node)
    rows = {k: [] for k in ("cam", "n", "tf", "u", "v", "label", "track")}
    ntr = 0
    ci = {c: i for i, c in enumerate(D.cams)}
    for nodes in groups.values():
        cams = {nd[0] for nd in nodes}
        frames = {(nd[0], nd[1]) for nd in nodes}
        if len(cams) < 2 or len(frames) < 3 or len(frames) != len(nodes):   # one keypoint per frame
            continue
        for cam, n, kidx in nodes:
            uv, lab = F_obs[(cam, n, kidx)]
            rows["cam"].append(ci[cam]); rows["n"].append(n); rows["tf"].append(D.t[cam][n])
            rows["u"].append(uv[0]); rows["v"].append(uv[1]); rows["label"].append(lab); rows["track"].append(ntr)
        ntr += 1
    out = {k: np.array(v) for k, v in rows.items()}
    np.savez_compressed(D.out / "xcam.npz", **out)
    by_cam = {c: int((out["cam"] == i).sum()) for c, i in ci.items()}
    log(f"xcam: {len(jobs)} image pairs, verified matches {json.dumps(nmatch)}; {ntr} multi-camera tracks, "
        f"observations per camera {json.dumps(by_cam)} ({time.time() - t_start:.0f} s)")
    atomic_write_json(D.out / "xcam.json", dict(pairs=len(jobs), matches=nmatch, tracks=ntr, obs_per_cam=by_cam),
                      indent=1)


# ----------------------------------------------------------------------------- geometry
_exp, _log = crig._exp, crig._log
NP = 13  # per-camera parameter block, see CamState
PNAMES = ["time_offset_s", "rs_readout_s", "rot_x", "rot_y", "rot_z", "pos_x", "pos_y", "pos_z", "log_f", "k1", "k2",
          "cx", "cy"]


def fisheye_project(Xc, f, cx, cy, k1, k2, fe=True):
    """Equidistant fisheye (OPENCV_FISHEYE with k3 = k4 = 0) where fe, else radial pinhole (OPENCV with
    p1 = p2 = 0); COLMAP pixel centres. Vectorised per row (intrinsics may be per-row arrays)."""
    x, y, z = Xc[:, 0], Xc[:, 1], Xc[:, 2]
    rho = np.hypot(x, y)
    th = np.arctan2(rho, z)
    t2 = th * th
    q_fe = th * (1 + t2 * (k1 + t2 * k2)) / np.maximum(rho, 1e-12)
    r2 = (rho / np.maximum(z, 1e-3)) ** 2
    q_ph = (1 + r2 * (k1 + r2 * k2)) / np.maximum(z, 1e-3)
    q = np.where(fe, q_fe, q_ph)
    return np.stack([cx + f * x * q, cy + f * y * q], 1)


class CamState:
    """Per-camera parameters around the prior rig: x[c] = (time offset, readout, rotation vector (ego frame, left
    multiplied), mount position delta, log focal scale, k1 delta, k2 delta, cx delta, cy delta)."""

    def __init__(self, D):
        self.names = D.cams
        cs = [D.rig[c] for c in D.cams]
        self.H = np.array([c.height for c in cs], float)
        self.W = np.array([c.width for c in cs], float)
        self.Rec0 = np.array([c.T_ego_cam[:3, :3] for c in cs])
        self.pec0 = np.array([c.T_ego_cam[:3, 3] for c in cs])
        self.f0 = np.array([c.params[0] for c in cs])
        self.cx0 = np.array([c.params[2] for c in cs])
        self.cy0 = np.array([c.params[3] for c in cs])
        self.k10 = np.array([c.params[4] for c in cs])
        self.k20 = np.array([c.params[5] for c in cs])
        self.o0 = np.array([c.time_offset_s for c in cs], float)
        self.r0 = np.array([c.rs_readout_s or 0.025 for c in cs], float)   # no prior in the rig: ~25 ms
        self.fe = np.array([c.model == "OPENCV_FISHEYE" for c in cs])
        self.x = np.zeros((len(cs), NP))

    def unpack(self, x=None):
        x = self.x if x is None else x
        return dict(o=self.o0 + x[:, 0], r=self.r0 + x[:, 1], Rec=_exp(x[:, 2:5]) @ self.Rec0,
                    pec=self.pec0 + x[:, 5:8],
                    f=self.f0 * np.exp(x[:, 8]), k1=self.k10 + x[:, 9], k2=self.k20 + x[:, 10],
                    cx=self.cx0 + x[:, 11], cy=self.cy0 + x[:, 12], H=self.H,
                    W=self.W, fe=getattr(self, "fe", np.ones(len(self.H), bool)))


class Knots:
    def __init__(self, kt, R, p):
        self.t, self.R, self.p = np.asarray(kt, float), np.asarray(R, float), np.asarray(p, float)

    def index(self, tau):
        return np.clip(np.searchsorted(self.t, tau, "right") - 1, 0, len(self.t) - 2)

    def T(self):
        T = np.tile(np.eye(4), (len(self.t), 1, 1))
        T[:, :3, :3], T[:, :3, 3] = self.R, self.p
        return T


_POSE_MEMO = []   # PERF: last few (kt, R, p, a, tau) -> (Rt, pt); see pose_at


def _same(x, y):
    return x.shape == y.shape and x.dtype == y.dtype and np.array_equal(x, y)


def pose_at(kt, R, p, a, tau):
    """Ego pose at times tau inside knot interval a (geodesic rotation, linear position; alpha may leave [0, 1]
    by a few ms when an offset moves).

    Memoised on the exact input values (PERF): the rig solve's finite-difference Jacobian perturbs one parameter
    group at a time with the poses fixed; only the time offset / readout columns move observation times, and
    only those of the cameras in the group. With the same knots, only the observations whose (tau, a) changed
    are recomputed and spliced into the stored result. _pose_at is element-wise (each observation's pose
    depends only on its own tau and interval; checked bit-for-bit against whole-array evaluation for arbitrary
    splits), so results are bit-identical to recomputing everything. Callers only read the returned arrays."""
    kt, R, p, a, tau = (np.asarray(v) for v in (kt, R, p, a, tau))
    if tau.size < 256:
        return _pose_at(kt, R, p, a, tau)
    best, best_n = None, None
    for e in _POSE_MEMO:
        if e[4].shape == tau.shape and e[1].shape == R.shape and e[2].shape == p.shape and _same(e[0], kt):
            # knots whose rotation or position changed (the window BA perturbs a few knots per Jacobian group):
            # an observation in interval a reads knots a and a + 1 only
            kch = (e[1] != R).any(axis=(1, 2)) | (e[2] != p).any(axis=1)
            ch = (e[4] != tau) | (e[3] != a)
            if kch.any():
                ac = np.clip(a, 0, len(kch) - 2)
                ch |= kch[ac] | kch[ac + 1]
            n = int(ch.sum())
            if best is None or n < best_n:
                best, best_n, best_ch = e, n, ch
    if best is not None and best_n == 0:
        return best[5]
    if best is not None and best_n <= int(tau.size * 0.7):
        idx = np.nonzero(best_ch)[0]
        r_, p_ = _pose_at(kt, R, p, a[idx], tau[idx])
        Rt, pt = best[5][0].copy(), best[5][1].copy()
        Rt[idx], pt[idx] = r_, p_
        return Rt, pt
    out = _pose_at(kt, R, p, a, tau)
    _POSE_MEMO.insert(0, (kt.copy(), R.copy(), p.copy(), a.copy(), tau.copy(), out))
    del _POSE_MEMO[3:]
    return out


def _pose_at(kt, R, p, a, tau):
    al = (tau - kt[a]) / (kt[a + 1] - kt[a])
    W = _log(np.einsum("kji,kjl->kil", R[:-1], R[1:]))
    Rt = R[a] @ _exp(W[a] * al[:, None])
    pt = p[a] + al[:, None] * (p[a + 1] - p[a])
    return Rt, pt


def project_obs(kt, R, p, X, cs, cam, a, tf, uv):
    """Residual (pred - obs) px and camera-frame z of observations (cam index, knot interval a, frame time, uv)."""
    tau = tf + cs["o"][cam] + (uv[:, 1] / cs["H"][cam] - 0.5) * cs["r"][cam]
    if a is None:           # knot interval from the current offsets (rig solve: offsets may move by frames)
        a = np.clip(np.searchsorted(kt, tau, "right") - 1, 0, len(kt) - 2)
    Rt, pt = pose_at(kt, R, p, a, tau)
    Xe = np.einsum("nji,nj->ni", Rt, X - pt)
    Xc = np.einsum("nji,nj->ni", cs["Rec"][cam], Xe - cs["pec"][cam])
    pred = fisheye_project(Xc, *intr(cs, cam))
    return pred - uv, Xc[:, 2] / np.linalg.norm(Xc, axis=1)



def triangulate(kt, R, p, cs, cam, a, tf, uv, pt, npt, ray_of):
    """Linear least-squares intersection of the observation rays of each point (NaN if ill-conditioned)."""
    tau = tf + cs["o"][cam] + (uv[:, 1] / cs["H"][cam] - 0.5) * cs["r"][cam]
    if a is None:
        a = np.clip(np.searchsorted(kt, tau, "right") - 1, 0, len(kt) - 2)
    Rt, pos = pose_at(kt, R, p, a, tau)
    ray = ray_of(cam, uv)
    d = np.einsum("nij,nj->ni", Rt, np.einsum("nij,nj->ni", cs["Rec"][cam], ray))
    C = np.einsum("nij,nj->ni", Rt, cs["pec"][cam]) + pos
    ok = np.isfinite(d).all(1)
    d[~ok] = 0
    A = np.eye(3)[None] - d[:, :, None] * d[:, None, :]
    A[~ok] = 0
    AA = np.zeros((npt, 3, 3))
    bb = np.zeros((npt, 3))
    np.add.at(AA, pt, A)
    np.add.at(bb, pt, np.einsum("nij,nj->ni", A, C))
    ev = np.linalg.eigvalsh(AA)
    good = ev[:, 0] > 2e-4 * np.maximum(ev[:, 2], 1e-12)
    X = np.full((npt, 3), np.nan)
    X[good] = np.linalg.solve(AA[good], bb[good][..., None])[..., 0]
    return X


def intr(cs, idx):
    """Per-row intrinsics (f, cx, cy, k1, k2, fisheye?) of camera indices idx."""
    return cs["f"][idx], cs["cx"][idx], cs["cy"][idx], cs["k1"][idx], cs["k2"][idx], cs["fe"][idx]


def fisheye_unproject(uv, f, cx, cy, k1, k2, fe=True):
    """Unit rays of pixels (inverse of fisheye_project; Newton on theta, or on the undistorted radius for the
    pinhole model). Per-row intrinsics allowed."""
    xy = np.stack([(uv[:, 0] - cx) / f, (uv[:, 1] - cy) / f], 1)
    r = np.linalg.norm(xy, axis=1)
    fe = np.broadcast_to(fe, r.shape)
    th = r.copy()
    for _ in range(10):
        t2 = th * th
        e = th * (1 + t2 * (k1 + t2 * k2)) - r
        der = 1 + t2 * (3 * k1 + 5 * k2 * t2)
        th = np.clip(th - e / np.maximum(der, 0.2), 0, 1.65)
    s = np.sin(th) / np.maximum(r, 1e-12)
    ray_fe = np.concatenate([xy * s[:, None], np.cos(th)[:, None]], 1)
    ru = r.copy()                                   # pinhole: r = ru (1 + k1 ru^2 + k2 ru^4)
    for _ in range(10):
        u2 = ru * ru
        e = ru * (1 + u2 * (k1 + u2 * k2)) - r
        der = 1 + u2 * (3 * k1 + 5 * k2 * u2)
        ru = np.clip(ru - e / np.maximum(der, 0.2), 0, 20)
    q = ru / np.maximum(r, 1e-12)
    ray_ph = np.concatenate([xy * q[:, None], np.ones((len(r), 1))], 1)
    ray_ph /= np.linalg.norm(ray_ph, axis=1, keepdims=True)
    return np.where(fe[:, None], ray_fe, ray_ph)


def ray_fn(cs):
    def ray_of(cam, uv):
        return fisheye_unproject(uv, *intr(cs, cam))
    return ray_of


# ----------------------------------------------------------------------------- observations
class Obs:
    """All BA observations of one run: camera, point, frame time, pixel, label (+ knot interval after assign)."""

    def __init__(self, D, kt, obs_every, max_per_track, min_obs=3):
        cols = {k: [] for k in ("cam", "pt", "tf", "u", "v", "lab", "n")}
        npt = 0
        pt_cam, pt_road = [], []
        for ci, cam in enumerate(D.cams):
            T = Tracks(D, cam)
            fr = T.frames
            step = np.median(np.diff(fr)) if len(fr) > 1 else 1
            keep_fr = fr[(np.round((fr - fr[0]) / step).astype(int) % obs_every) == 0]
            use = np.isin(T.n, keep_fr) & (T.t >= kt[0]) & (T.t < kt[-1])
            use &= (T.label != SKY) & ~np.isin(T.label, MOVABLE)
            idx = np.nonzero(use)[0]
            ids, inv, cnt = np.unique(T.id[idx], return_inverse=True, return_counts=True)
            ok = cnt >= min_obs
            order = np.lexsort((T.n[idx], inv))
            idx, inv = idx[order], inv[order]
            rank = np.arange(len(idx)) - np.searchsorted(inv, inv)
            c_ = cnt[inv]
            stride = np.maximum(1, np.ceil(c_ / max_per_track)).astype(int)   # spread <= max_per_track obs
            keep = ok[inv] & ((rank % stride == 0) | (rank == c_ - 1))
            road = np.bincount(inv, weights=(T.label[idx] == ROAD), minlength=len(ids)) / np.maximum(cnt, 1)
            idx, inv = idx[keep], inv[keep]
            newid = np.cumsum(ok) - 1 + npt
            cols["cam"].append(np.full(len(idx), ci)); cols["pt"].append(newid[inv]); cols["tf"].append(T.t[idx])
            cols["u"].append(T.uv[idx, 0]); cols["v"].append(T.uv[idx, 1]); cols["lab"].append(T.label[idx])
            cols["n"].append(T.n[idx])
            pt_cam.append(np.full(int(ok.sum()), ci)); pt_road.append(road[ok] > 0.7)
            log(f"  obs {cam}: {len(idx)} observations of {int(ok.sum())} tracks")
            npt += int(ok.sum())
        xp = D.out / "xcam.npz"
        self.n_klt_pts = npt
        if xp.exists():
            x = np.load(xp)
            m = (x["tf"] >= kt[0]) & (x["tf"] < kt[-1]) & (x["label"] != SKY) & ~np.isin(x["label"], MOVABLE)
            ids, inv, cnt = np.unique(x["track"][m], return_inverse=True, return_counts=True)
            ncam = np.array([len(np.unique(x["cam"][m][inv == i])) for i in range(len(ids))])
            ok = (cnt >= 3) & (ncam >= 2)
            keep = ok[inv]
            newid = np.cumsum(ok) - 1 + npt
            idx = np.nonzero(m)[0][keep]
            cols["cam"].append(x["cam"][idx]); cols["pt"].append(newid[inv[keep]]); cols["tf"].append(x["tf"][idx])
            cols["u"].append(x["u"][idx]); cols["v"].append(x["v"][idx]); cols["lab"].append(x["label"][idx])
            cols["n"].append(x["n"][idx])
            road = np.bincount(inv, weights=(x["label"][m] == ROAD), minlength=len(ids)) / np.maximum(cnt, 1)
            pt_cam.append(np.full(int(ok.sum()), -1)); pt_road.append(road[ok] > 0.7)
            log(f"  obs cross-camera: {len(idx)} observations of {int(ok.sum())} SIFT tracks")
            npt += int(ok.sum())
        for k, v in cols.items():
            setattr(self, k, np.concatenate(v))
        self.cam, self.pt = self.cam.astype(int), self.pt.astype(int)
        self.uv = np.stack([self.u, self.v], 1)
        self.pt_cam, self.pt_road = np.concatenate(pt_cam), np.concatenate(pt_road)
        self.npt = npt
        self.ok = np.ones(len(self.cam), bool)      # False = rejected outlier
        self.kt = kt

    def tau(self, cs):
        return self.tf + cs["o"][self.cam] + (self.v / cs["H"][self.cam] - 0.5) * cs["r"][self.cam]

    def assign(self, cs):
        self.a = np.clip(np.searchsorted(self.kt, self.tau(cs), "right") - 1, 0, len(self.kt) - 2)


# ----------------------------------------------------------------------------- priors from the initial trajectory
class Prior:
    """Relative motion between consecutive knots from the initial trajectory (telemetry dead reckoning or VO):
    roll / pitch / yaw change and the displacement in the ego frame, plus an absolute level prior."""

    def __init__(self, K0, sig_yaw_abs=0.05, sig_yaw_rel=0.05, sig_rp=0.15, sig_fwd_abs=0.01, sig_fwd_rel=0.03,
                 sig_lat=0.02, sig_level=1.0, sig_z=1.0):
        self.Rrel = np.einsum("kji,kjl->kil", K0.R[:-1], K0.R[1:])
        self.drel = np.einsum("kji,kj->ki", K0.R[:-1], K0.p[1:] - K0.p[:-1])
        ang = np.linalg.norm(_log(self.Rrel), axis=1)
        dist = np.linalg.norm(self.drel, axis=1)
        self.sr = np.stack([np.full(len(ang), np.radians(sig_rp)), np.full(len(ang), np.radians(sig_rp)),
                            np.radians(sig_yaw_abs) + sig_yaw_rel * ang], 1)
        self.st = np.stack([sig_fwd_abs + sig_fwd_rel * dist, sig_lat + 0.01 * dist, sig_lat + 0.01 * dist], 1)
        self.level = np.sin(np.radians(sig_level))
        self.up0 = K0.R[:, :2, 2].copy()
        # absolute attitude / height: the lite atlas and fusion assume the road is the plane z = 0 of the
        # trajectory, so the refined path may not tilt away from the initial one (roads have grades; the full
        # tier models them)
        self.z0, self.sig_z = K0.p[:, 2].copy(), sig_z


def ground_pairs(obs, X, K, cams_ok, band=(4.0, 15.0), lat=6.0):
    """(point, knot) for road points (> 70 % road labels): the knot at which the point is `band` m ahead of /
    beside the ego origin (closest to the band centre)."""
    m = obs.ok & obs.pt_road[obs.pt] & np.isin(obs.cam, cams_ok) & np.isfinite(X[obs.pt]).all(1)
    pt, a = obs.pt[m], obs.a[m]
    Xe = np.einsum("nji,nj->ni", K.R[a], X[pt] - K.p[a])
    d = np.hypot(Xe[:, 0], Xe[:, 1])
    ok = (d > band[0]) & (d < band[1]) & (abs(Xe[:, 1]) < lat) & (abs(Xe[:, 2]) < 1.0)
    pt, a, dd = pt[ok], a[ok], abs(d[ok] - 0.5 * sum(band))
    o = np.lexsort((dd, pt))
    pt, a = pt[o], a[o]
    first = np.r_[True, pt[1:] != pt[:-1]] if len(pt) else np.zeros(0, bool)
    return pt[first], a[first]


# ----------------------------------------------------------------------------- landmarks (map-anchored)
class Landmarks:
    """Static poles / sign posts from maps/semantics/static.json re-identified in every keyframe's N1 mask.

    An observation is the image column of the pole at one image row (the pole's projected mid-height row): a
    1-D residual (u), because a pole's vertical position along its axis is not defined. The landmark position
    (x, y; z fixed by its base on the ground) is a BA unknown. Re-identification: project the landmark with the
    current pose / offset, look for pole pixels (label 5) in the row band inside +-win px, accept only a single
    connected run of columns (ambiguous = two runs inside the window -> rejected)."""

    def __init__(self, D, kinds=("pole",)):
        p = D.root / "maps/semantics/static.json"
        objs = json.loads(p.read_text())["objects"] if p.exists() else []
        self.objs = [o for o in objs if o["kind"] in kinds]
        self.XY = np.array([[o["x"], o["y"]] for o in self.objs], float).reshape(-1, 2)
        self.Z = np.array([[o.get("z", 0.0), o.get("z", 0.0) + o.get("height", 3.0)] for o in self.objs],
                          float).reshape(-1, 2)

    def reidentify(self, D, K, cs, win_px=40.0, t_range=None):
        """Returns observation arrays (lm, cam, tf, u, v) on the native pixel grid."""
        import cv2
        out = {k: [] for k in ("lm", "cam", "tf", "u", "v")}
        if not len(self.XY):
            return {k: np.zeros(0) for k in out}
        for ci, cam in enumerate(D.cams):
            kn, kt = D.keyframes(cam)
            sem = D.root / "masks/semantic" / cam
            sel = (kt >= K.t[0]) & (kt < K.t[-1])
            if t_range:
                sel &= (kt >= t_range[0]) & (kt < t_range[1])
            W, H = cs["W"][ci], cs["H"][ci]
            sx, sy = W / GRID[0], H / GRID[1]
            for n, tf in zip(kn[sel], kt[sel]):
                path = sem / f"{n:06d}.png"
                if not path.exists():
                    continue
                tau = tf + cs["o"][ci]
                a = K.index(np.array([tau]))
                Rt, pt = pose_at(K.t, K.R, K.p, a, np.array([tau]))
                # mid-height of each pole: 3D point, then projected
                Xw = np.concatenate([self.XY, self.Z.mean(1, keepdims=True)], 1)
                Xe = (Xw - pt[0]) @ Rt[0]
                Xc = (Xe - cs["pec"][ci]) @ cs["Rec"][ci]
                rng = np.linalg.norm(Xc, axis=1)
                vis = (Xc[:, 2] / rng > 0.05) & (rng > 2.0) & (rng < 35.0)
                if not vis.any():
                    continue
                cidx = np.full(vis.sum(), ci)
                uv = fisheye_project(Xc[vis], *intr(cs, cidx))
                inimg = (uv[:, 0] > 5) & (uv[:, 0] < W - 5) & (uv[:, 1] > 5) & (uv[:, 1] < H - 5)
                if not inimg.any():
                    continue
                lab = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                pole = lab == POLE
                for li, (u, v) in zip(np.nonzero(vis)[0][inimg], uv[inimg]):
                    gy = int(v / sy)
                    gx0, gx1 = int(max(0, (u - win_px) / sx)), int(min(GRID[0], (u + win_px) / sx + 1))
                    band = pole[max(0, gy - 3):gy + 4, gx0:gx1].any(0)
                    if band.sum() == 0:
                        continue
                    runs = np.flatnonzero(np.diff(np.r_[0, band.astype(np.int8), 0]))
                    if len(runs) != 2:      # zero or several pole runs in the window: ambiguous
                        continue
                    if runs[1] - runs[0] > 12:   # too wide for a pole at this grid
                        continue
                    uc = (gx0 + 0.5 * (runs[0] + runs[1])) * sx
                    out["lm"].append(li); out["cam"].append(ci); out["tf"].append(tf)
                    out["u"].append(uc); out["v"].append(v)
        return {k: np.array(v) for k, v in out.items()}


# ----------------------------------------------------------------------------- solves
def _sparse(rows, cols, shape):
    from scipy.sparse import coo_matrix
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    A = coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=shape).tocsr()
    A.data[:] = 1
    return A


def _block_diag(Hpp, off, bs, nb):
    r, c, v = Hpp.row - off, Hpp.col - off, Hpp.data
    m = (r >= 0) & (c >= 0) & (r < bs * nb) & (c < bs * nb) & (r // bs == c // bs)
    B = np.zeros((nb, bs, bs))
    np.add.at(B, (r[m] // bs, r[m] % bs, c[m] % bs), v[m])
    return B


def schur_lm(fun, x0, sparsity, nd, blocks, max_iter=12, f_scale=2.0, tol=1e-6, robust_rows=None):
    """Levenberg-Marquardt with IRLS soft-L1 weights for problems whose variables are [nd dense, then
    block-diagonal groups `blocks` = [(block size, count), ...]] (points 3x3, landmarks 2x2). Jacobian by
    sparse finite differences (scipy), normal equations reduced to the dense part (Schur complement).
    robust_rows: bool mask of the residuals that get the soft-L1 weight (observations); the others (priors) stay
    quadratic, so a prior is never down-weighted as an "outlier".
    Returns a namespace with x, fun, jac (weighted J at the solution, for covariances), nit."""
    import types
    from scipy.optimize._numdiff import approx_derivative, group_columns
    groups = group_columns(sparsity)

    def robust(r):
        z = (r / f_scale) ** 2
        rho, w = 2 * f_scale ** 2 * (np.sqrt(1 + z) - 1), 1 / np.sqrt(1 + z)
        if robust_rows is not None:
            rho = np.where(robust_rows, rho, r * r)
            w = np.where(robust_rows, w, 1.0)
        return rho, w

    x = x0.copy()
    r = fun(x)
    cost = robust(r)[0].sum()
    lam = 1e-3
    J = None
    for it in range(max_iter):
        J = approx_derivative(fun, x, method="2-point", f0=r, sparsity=(sparsity, groups)).tocsr()
        w = np.sqrt(robust(r)[1])
        Jw = J.multiply(w[:, None]).tocsr()
        rw = r * w
        H = (Jw.T @ Jw).tocsc()
        g = Jw.T @ rw
        Hdd = H[:nd, :nd].toarray()
        Hdp = H[:nd, nd:].toarray()
        Hpp = H[nd:, nd:].tocoo()
        Bs, off = [], 0
        for bs, nb in blocks:
            Bs.append((off, bs, nb, _block_diag(Hpp, off, bs, nb)))
            off += bs * nb
        improved = False
        for _ in range(6):
            Sd = Hdd + lam * np.diag(np.diag(Hdd) + 1e-9)
            rhs = -g[:nd].copy()
            Binv = []
            for off_, bs, nb, B in Bs:
                Bd = B + lam * (np.einsum("bii->bi", B)[:, :, None] * np.eye(bs)) + 1e-9 * np.eye(bs)
                Bi = np.linalg.inv(Bd)
                Binv.append(Bi)
                G = Hdp[:, off_:off_ + bs * nb].reshape(nd, nb, bs)
                gp = g[nd + off_:nd + off_ + bs * nb].reshape(nb, bs)
                GB = np.einsum("fbi,bij->fbj", G, Bi).reshape(nd, -1)
                Sd -= GB @ G.reshape(nd, -1).T
                rhs += GB @ gp.ravel()
            dd = np.linalg.solve(Sd + 1e-12 * np.eye(nd), rhs) if nd else np.zeros(0)
            dx = np.zeros_like(x)
            dx[:nd] = dd
            for (off_, bs, nb, B), Bi in zip(Bs, Binv):
                G = Hdp[:, off_:off_ + bs * nb].reshape(nd, nb, bs)
                gp = g[nd + off_:nd + off_ + bs * nb].reshape(nb, bs)
                dp = -np.einsum("bij,bj->bi", Bi, gp + np.einsum("fbi,f->bi", G, dd))
                dx[nd + off_:nd + off_ + bs * nb] = dp.ravel()
            rn = fun(x + dx)
            cn = robust(rn)[0].sum()
            if np.isfinite(cn) and cn < cost:
                rel = (cost - cn) / max(cost, 1e-12)
                x, r, cost = x + dx, rn, cn
                lam = max(lam / 3, 1e-7)
                improved = True
                break
            lam *= 6
        if not improved or rel < tol:
            break
    J = approx_derivative(fun, x, method="2-point", f0=r, sparsity=(sparsity, groups)).tocsr()
    Jw = J.multiply(np.sqrt(robust(r)[1])[:, None]).tocsr()
    return types.SimpleNamespace(x=x, fun=r, jac=Jw, nit=it + 1, cost=cost)


def lm_project(K, cs, XYZ, cam, tf, v, a):
    """Predicted u of landmark observations (pole at the observed row: the pole axis is vertical, so its
    image column at row v is found by projecting the axis point at the height where the ray of row v meets it;
    approximated by the mid-height point, adequate for |dz| << range)."""
    tau = tf + cs["o"][cam] + (v / cs["H"][cam] - 0.5) * cs["r"][cam]
    if a is None:
        a = K.index(tau)
    Rt, pt = pose_at(K.t, K.R, K.p, a, tau)
    Xe = np.einsum("nji,nj->ni", Rt, XYZ - pt)
    Xc = np.einsum("nji,nj->ni", cs["Rec"][cam], Xe - cs["pec"][cam])
    return fisheye_project(Xc, *intr(cs, cam))[:, 0]


class WindowBA:
    """Knots [s, e) free (except `fixed`) + their points; rig fixed."""

    def __init__(self, S, s, e, fixed):
        self.S, self.s, self.e = S, s, e
        o = S.obs
        m = o.ok & (o.a >= s) & (o.a + 1 < e) & np.isfinite(S.X[o.pt]).all(1)
        idx = np.nonzero(m)[0]
        cnt = np.bincount(o.pt[idx], minlength=o.npt)
        idx = idx[cnt[o.pt[idx]] >= 3]
        self.idx = idx
        self.pts, self.pinv = np.unique(o.pt[idx], return_inverse=True)
        self.free = np.array([k not in fixed for k in range(s, e)])
        self.nf = int(self.free.sum())
        self.fidx = np.full(e - s, -1)
        self.fidx[self.free] = np.arange(self.nf)
        self.R0, self.p0 = S.K.R[s:e].copy(), S.K.p[s:e].copy()
        gp, ga = ground_pairs(o, S.X, S.K, S.ground_cams)
        gm = (ga >= s) & (ga < e) & np.isin(gp, self.pts)
        self.g_pt = np.searchsorted(self.pts, gp[gm])
        self.g_k = ga[gm] - s
        L = S.lm_obs
        if L is not None and len(L["lm"]):
            lm_m = (L["a"] >= s) & (L["a"] + 1 < e) & L["ok"]
            self.lidx = np.nonzero(lm_m)[0]
        else:
            self.lidx = np.zeros(0, int)
        self.cs = S.cs.unpack()
        self.sig = S.sig_px[o.cam[idx]]

    def unpack(self, x):
        P = x[:6 * self.nf].reshape(-1, 6)
        R, p = self.R0.copy(), self.p0.copy()
        R[self.free] = _exp(P[:, :3]) @ self.R0[self.free]
        p[self.free] = self.p0[self.free] + P[:, 3:]
        X = x[6 * self.nf:].reshape(-1, 3)
        return R, p, X

    def x0(self):
        return np.concatenate([np.zeros(6 * self.nf), self.S.X[self.pts].ravel()])

    def residuals(self, x):
        S, o, s = self.S, self.S.obs, self.s
        R, p, X = self.unpack(x)
        kt = S.K.t[s:self.e]
        i = self.idx
        r, z = project_obs(kt, R, p, X[self.pinv], self.cs, o.cam[i], o.a[i] - s, o.tf[i], o.uv[i])
        r = r / self.sig[:, None]
        r[z < 0.02] = 30.0
        out = [r.ravel()]
        if len(self.g_pt):
            ze = np.einsum("nji,nj->ni", R[self.g_k], X[self.g_pt] - p[self.g_k])[:, 2]
            out.append(ze / S.sig_ground)
        ks = np.arange(self.e - s - 1)
        P = S.prior
        Rr = np.einsum("kji,kjl->kil", R[ks], R[ks + 1])
        e_r = _log(np.einsum("kji,kjl->kil", P.Rrel[ks + s], Rr)) / P.sr[ks + s]
        d = np.einsum("kji,kj->ki", R[ks], p[ks + 1] - p[ks])
        e_t = (d - P.drel[ks + s]) / P.st[ks + s]
        out.append(np.concatenate([e_r, e_t], 1).ravel())
        fk = np.nonzero(self.free)[0]
        out.append(((R[fk, :2, 2] - P.up0[fk + s]) / P.level).ravel())
        out.append((p[fk, 2] - P.z0[fk + s]) / P.sig_z)      # height stays near the initial (flat) trajectory
        if len(self.lidx):
            L, li = S.lm_obs, self.lidx
            u = lm_project(Knots(kt, R, p), self.cs, S.lm_X[L["lm"][li]], L["cam"][li], L["tf"][li], L["v"][li],
                           L["a"][li] - s)
            out.append((u - L["u"][li]) / L["sig"][li])
        return np.concatenate(out)

    def sparsity(self):
        o, s = self.S.obs, self.s
        i = self.idx
        n = len(i)
        nX = 3 * len(self.pts)
        ncol = 6 * self.nf + nX
        rows, cols = [], []
        a = o.a[i] - s
        j6, j3 = np.arange(6), np.arange(3)
        for d in range(2):
            rr = 2 * np.arange(n) + d
            for fk in (self.fidx[a], self.fidx[a + 1]):
                m = fk >= 0
                rows.append(np.repeat(rr[m], 6)); cols.append((6 * fk[m][:, None] + j6).ravel())
            rows.append(np.repeat(rr, 3)); cols.append((6 * self.nf + 3 * self.pinv[:, None] + j3).ravel())
        r0 = 2 * n
        if len(self.g_pt):
            gi = np.arange(len(self.g_pt))
            fk = self.fidx[self.g_k]
            m = fk >= 0
            rows.append(np.repeat(r0 + gi[m], 6)); cols.append((6 * fk[m][:, None] + j6).ravel())
            rows.append(np.repeat(r0 + gi, 3)); cols.append((6 * self.nf + 3 * self.g_pt[:, None] + j3).ravel())
            r0 += len(self.g_pt)
        nk = self.e - s - 1
        for k in range(nk):
            for kk in (k, k + 1):
                if self.fidx[kk] >= 0:
                    rows.append(np.repeat(r0 + 6 * k + j6, 6)); cols.append(np.tile(6 * self.fidx[kk] + j6, 6))
        r0 += 6 * nk
        fk = np.nonzero(self.free)[0]
        for q, k in enumerate(fk):
            rows.append(np.repeat(r0 + 2 * q + np.arange(2), 3)); cols.append(np.tile(6 * self.fidx[k] + j3, 2))
        r0 += 2 * len(fk)
        rows.append(r0 + np.arange(len(fk))); cols.append(6 * self.fidx[fk] + 5)
        r0 += len(fk)
        if len(self.lidx):
            la = self.S.lm_obs["a"][self.lidx] - s
            rr = r0 + np.arange(len(la))
            for fk_ in (self.fidx[la], self.fidx[la + 1]):
                m = fk_ >= 0
                rows.append(np.repeat(rr[m], 6)); cols.append((6 * fk_[m][:, None] + j6).ravel())
            r0 += len(la)
        return _sparse(rows, cols, (r0, ncol))

    def solve(self, nfev):
        nk, nfk = self.e - self.s - 1, int(self.free.sum())
        rob = np.r_[np.ones(2 * len(self.idx) + len(self.g_pt), bool), np.zeros(6 * nk + 3 * nfk, bool),
                    np.ones(len(self.lidx), bool)]
        return schur_lm(self.residuals, self.x0(), self.sparsity(), 6 * self.nf, [(3, len(self.pts))], max_iter=nfev,
                        robust_rows=rob)


class RigBA:
    """Per-camera parameters (time offset, readout, extrinsic and intrinsic corrections) + points, poses fixed.
    Optional landmark positions (x, y) free too."""

    def __init__(self, S, free, prior_sig, pts_per_cam=4000, t_range=None, rng=0):
        self.S = S
        o = S.obs
        m = o.ok & np.isfinite(S.X[o.pt]).all(1)
        self.in_range = lambda t: np.ones(len(t), bool)
        if isinstance(t_range, int):           # interleaved 5 s blocks (split-half check with similar driving)
            self.in_range = lambda t: (((t - S.K.t[0]) // 5.0).astype(int) % 2) == t_range
        elif t_range:
            self.in_range = lambda t: (t >= t_range[0]) & (t < t_range[1])
        m &= self.in_range(o.tf)
        # subsample points per camera (longest tracks first, evenly in time)
        cnt = np.bincount(o.pt[m], minlength=o.npt)
        r = np.random.default_rng(rng)
        keep = np.zeros(o.npt, bool)
        for ci in range(len(S.D.cams)):
            cand = np.nonzero((S.obs.pt_cam == ci) & (cnt >= 3))[0]
            if len(cand) > pts_per_cam:
                w = cnt[cand].astype(float)
                cand = r.choice(cand, pts_per_cam, replace=False, p=w / w.sum())
            keep[cand] = True
        keep[S.obs.pt_cam == -1] = True          # multi-camera (SIFT) tracks: always, they tie the cameras
        m &= keep[o.pt]
        self.idx = np.nonzero(m)[0]
        self.pts, self.pinv = np.unique(o.pt[self.idx], return_inverse=True)
        self.free = free                              # (C, NP) bool
        self.fcols = np.argwhere(free)                # (nfree, 2): cam, param
        self.prior_sig = prior_sig
        self.sig = S.sig_px[o.cam[self.idx]]
        L = S.lm_obs
        self.lidx = np.nonzero(L["ok"])[0] if (L is not None and len(L["lm"])) else np.zeros(0, int)
        if t_range is not None and len(self.lidx):
            self.lidx = self.lidx[self.in_range(L["tf"][self.lidx])]
        self.lms = np.unique(L["lm"][self.lidx]) if len(self.lidx) else np.zeros(0, int)
        self.linv = np.searchsorted(self.lms, L["lm"][self.lidx]) if len(self.lidx) else np.zeros(0, int)

    def unpack(self, x):
        nf = len(self.fcols)
        cx = self.S.cs.x.copy()
        cx[self.fcols[:, 0], self.fcols[:, 1]] = x[:nf]
        X = x[nf:nf + 3 * len(self.pts)].reshape(-1, 3)
        LXY = x[nf + 3 * len(self.pts):].reshape(-1, 2)
        return cx, X, LXY

    def x0(self):
        cx = self.S.cs.x
        return np.concatenate([cx[self.fcols[:, 0], self.fcols[:, 1]], self.S.X[self.pts].ravel(),
                               self.S.lm_X[self.lms, :2].ravel() if len(self.lms) else np.zeros(0)])

    def residuals(self, x):
        S, o = self.S, self.S.obs
        cxv, X, LXY = self.unpack(x)
        cs = S.cs.unpack(cxv)
        i = self.idx
        r, z = project_obs(S.K.t, S.K.R, S.K.p, X[self.pinv], cs, o.cam[i], None, o.tf[i], o.uv[i])
        r = r / self.sig[:, None]
        r[z < 0.02] = 30.0
        out = [r.ravel()]
        if len(self.lidx):
            L, li = S.lm_obs, self.lidx
            XYZ = np.concatenate([LXY[self.linv], S.lm_X[L["lm"][li], 2:]], 1)
            u = lm_project(S.K, cs, XYZ, L["cam"][li], L["tf"][li], L["v"][li], None)
            out.append((u - L["u"][li]) / L["sig"][li])
        fc0, fc1 = self.fcols[:, 0], self.fcols[:, 1]
        out.append((cxv[fc0, fc1] - self.S.prior_mu[fc0, fc1]) / self.prior_sig[fc0, fc1])
        return np.concatenate(out)

    def sparsity(self):
        o = self.S.obs
        i = self.idx
        n, nf, nX = len(i), len(self.fcols), 3 * len(self.pts)
        ncol = nf + nX + 2 * len(self.lms)
        rows, cols = [], []
        cam = o.cam[i]
        j3 = np.arange(3)
        for d in range(2):
            rr = 2 * np.arange(n) + d
            rows.append(np.repeat(rr, 3)); cols.append((nf + 3 * self.pinv[:, None] + j3).ravel())
            for q, (c, _) in enumerate(self.fcols):
                m = cam == c
                rows.append(rr[m]); cols.append(np.full(m.sum(), q))
        r0 = 2 * n
        if len(self.lidx):
            lc = self.S.lm_obs["cam"][self.lidx]
            rr = r0 + np.arange(len(self.lidx))
            for q, (c, _) in enumerate(self.fcols):
                m = lc == c
                rows.append(rr[m]); cols.append(np.full(m.sum(), q))
            for d in range(2):
                rows.append(rr); cols.append(nf + nX + 2 * self.linv + d)
            r0 += len(self.lidx)
        rows.append(r0 + np.arange(nf)); cols.append(np.arange(nf))
        r0 += nf
        return _sparse(rows, cols, (r0, ncol))

    def solve(self, nfev=30):
        rob = np.r_[np.ones(2 * len(self.idx) + len(self.lidx), bool), np.zeros(len(self.fcols), bool)]
        return schur_lm(self.residuals, self.x0(), self.sparsity(), len(self.fcols),
                        [(3, len(self.pts)), (2, len(self.lms))], max_iter=nfev, robust_rows=rob)

    def sigmas(self, res):
        """Marginal sigma of the free rig parameters: Schur complement of the point / landmark blocks of J^T J."""
        J = res.jac.tocsc()
        nf = len(self.fcols)
        Jg, Jp = J[:, :nf], J[:, nf:]
        Hgg = (Jg.T @ Jg).toarray()
        Hgp = (Jg.T @ Jp).toarray()
        Hpp = (Jp.T @ Jp).tocoo()
        # point blocks are 3x3 (then 2x2 for landmarks) on the diagonal
        nb3 = 3 * len(self.pts)
        Sc = Hgg.copy()
        for off, bs, nb in ((0, 3, len(self.pts)), (nb3, 2, len(self.lms))):
            if nb == 0:
                continue
            r, c, v = Hpp.row - off, Hpp.col - off, Hpp.data
            m = (r >= 0) & (c >= 0) & (r < bs * nb) & (c < bs * nb) & (r // bs == c // bs)
            B = np.zeros((nb, bs, bs))
            np.add.at(B, (r[m] // bs, r[m] % bs, c[m] % bs), v[m])
            B += np.eye(bs) * 1e-9
            Bi = np.linalg.pinv(B)
            G = Hgp[:, off:off + bs * nb].reshape(len(Hgg), nb, bs)
            Sc -= np.einsum("fbi,bij->fbj", G, Bi).reshape(len(Hgg), -1) @ G.reshape(len(Hgg), -1).T
        C = np.linalg.pinv(Sc)
        return np.sqrt(np.maximum(np.diag(C), 0))


# ----------------------------------------------------------------------------- coarse clock check (yaw rates)
def yaw_rate_series(D, cam, cs, gap=2):
    """Ego yaw rate from the camera's own 5-point rotations between tracked frames i and i+gap (own clock:
    frame-table times, no offset). Returns (centre times, rad/s)."""
    from pipeline.lite.vo import essential, rotvec
    T = Tracks(D, cam)
    ci = D.cams.index(cam)
    Rec = cs["Rec"][ci]
    fr = T.frames
    tc, w = [], []
    for i in range(len(fr) - gap):
        ia, ib = T.pair(fr[i], fr[i + gap])
        if len(ia) < 30:
            continue
        cc = np.full(len(ia), ci)
        ra = fisheye_unproject(T.uv[ia], *intr(cs, cc))
        rb = fisheye_unproject(T.uv[ib], *intr(cs, cc))
        ok = (ra[:, 2] > 0.35) & (rb[:, 2] > 0.35)
        r = essential(ra[ok], rb[ok], cs["f"][ci])
        if r is None or r[2].sum() < 25:
            continue
        ta, tb = D.t[cam][fr[i]], D.t[cam][fr[i + gap]]
        tc.append(0.5 * (ta + tb))
        w.append((Rec @ rotvec(r[0].T))[2] / (tb - ta))
    return np.array(tc), np.array(w)


def step_lag(D, a):
    """Coarse per-camera clock check against the front (yaw-rate match, pipeline/lite/vo.py lag_fit) and the
    lag of the initial trajectory (telemetry heading) behind the front video."""
    from pipeline.lite.vo import lag_fit
    cs = CamState(D).unpack()
    ser = {}
    for cam in D.cams:
        p = D.out / f"yaw_{cam}.npy"
        if not p.exists():
            np.save(p, np.stack(yaw_rate_series(D, cam, cs)))
        ser[cam] = np.load(p)
    tf, yf = ser["front"]
    res = {}
    for cam in D.cams[1:]:
        o, e, _ = lag_fit(tf, yf, ser[cam][0], ser[cam][1], max_s=0.3, step=1 / 1000)
        res[cam] = dict(offset_ms=round(1000 * o, 1), mad_deg_s=round(float(np.degrees(e)), 3))
        log(f"lag {cam}: {1000 * o:+.0f} ms against the front (yaw-rate match, mean |diff| {np.degrees(e):.2f} deg/s)")
    # initial trajectory yaw rate at the front sample times
    tr = crig.Trajectory(D.init_poses)
    tt = np.arange(D.t0, D.t1, 1 / 36)
    Rw = tr.T_world_ego(tt)[:, :3, :3]
    yaw = np.unwrap(np.arctan2(Rw[:, 1, 0], Rw[:, 0, 0]))
    yr = np.gradient(yaw, tt)
    # o: the trajectory's yaw rate at t + o matches the front's at t -> use the trajectory at t + lag
    o, e, _ = lag_fit(tf, yf, tt, yr, max_s=1.0, step=1 / 200)
    res["init_trajectory"] = dict(offset_ms=round(-1000 * o, 1), mad_deg_s=round(float(np.degrees(e)), 3),
                                  note="the initial trajectory (telemetry / VO) at t + offset matches the front video "
                                       "at t")
    log(f"lag initial trajectory: {-1000 * o:+.0f} ms (mean |diff| {np.degrees(e):.2f} deg/s)")
    atomic_write_json(D.out / "lag.json", res, indent=1)
    return res


def coarse_sync(D, a, frames=5, agree_frames=3):
    """Gross (whole-frame) clock errors before the fine solve. A recording can be off by many frames (hf5min:
    the back file's frame_seq_no runs 17 frames = 472 ms ahead of the other five), far outside the fine
    solve's +-20 ms prior, and one such camera corrupts the first pose round. Rig solve on the initial
    trajectory (offsets with a +-1 s prior, rotations free, knot intervals re-assigned from the offsets, 3
    iterations), on the whole window and on each half. A camera is shifted only if |offset| > `frames` frames
    and both halves agree within `agree_frames` frames; otherwise its coarse offset stays 0 (residual offsets of
    tens of ms on the initial poses mostly absorb pose / mount errors; the fine rounds estimate them)."""
    b = argparse.Namespace(**vars(a))
    b.rig_free, b.landmarks = "offset,rot", 0
    lagp = D.out / "lag.json"
    lj = json.loads(lagp.read_text()) if lagp.exists() else {}
    lj.pop("coarse_offsets_ms", None)
    atomic_write_json(lagp, lj, indent=1)
    S = State(D, b)
    S.prior_sig[:, 0] = 1.0
    for it in range(3):
        S.triangulate()
        S.update_sigma()
        est, _ = S.rig()
    full = {c: 1000 * d["time_offset_s"][0] for c, d in est.items() if "time_offset_s" in d}
    mid = 0.5 * (D.t0 + D.t1)
    halves = []
    for tr in ((D.t0, mid), (mid, D.t1)):
        e2, _ = S.rig(t_range=tr, apply=False)
        halves.append({c: 1000 * d["time_offset_s"][0] for c, d in e2.items() if "time_offset_s" in d})
    fr = 1000.0 / D.fps if not D.meta.get("pulldown_fps") else 1000.0 / float(D.meta["pulldown_fps"])
    res, detail = {}, {}
    for c in D.cams:
        v = full.get(c, 0.0)
        h = [hh.get(c, 0.0) for hh in halves]
        take = abs(v) > frames * fr and abs(h[0] - h[1]) < agree_frames * fr
        res[c] = round(v if take else 0.0, 1)
        detail[c] = dict(full_ms=round(v, 1), halves_ms=[round(x, 1) for x in h], applied=bool(take))
        log(f"  coarse sync {c}: {v:+.0f} ms (halves {h[0]:+.0f} / {h[1]:+.0f}) -> {'shift' if take else 'keep 0'}")
    lj["coarse_offsets_ms"] = res
    lj["coarse_detail"] = detail
    atomic_write_json(lagp, lj, indent=1)
    return res


# ----------------------------------------------------------------------------- the alternation
DEFAULT_SIG = dict(time_offset_s=0.020, rs_readout_s=0.010, rot=np.radians(2.0), rot_front=np.radians(0.5),
                   pos=0.03, log_f=0.01, k1=0.02, k2=0.01, c=3.0)
WEAK_SIG = dict(time_offset_s=0.020, rs_readout_s=0.010, rot=np.radians(3.0), rot_front=np.radians(0.5),
                pos=0.05, log_f=0.05, k1=0.2, k2=0.1, c=12.0)   # video-only drives: rig from nominal FOVs


def apply_prior_sigma(prior_sig, cams, path, prior_mu=None, cam_x=None, centre_below=0.015):
    """Calibration-library priors (pipeline/common/caliblib.py prior_sigma, --prior-sigma FILE): per camera sigmas
    of time offset / readout / rotation / position / log f / k1 / k2 / principal point. They only TIGHTEN the
    defaults (min), so a library entry can never make the solve looser than it is without one.
    prior_mu / cam_x given: a camera whose library time-offset prior is tighter than centre_below s is centred on
    the rig's own (library) offset instead of the coarse yaw-rate estimate, which on a short window is far looser
    (5 s window: +-77 ms on the back camera)."""
    doc = json.loads(Path(path).read_text())["cameras"]
    centred = []
    cols = dict(time_offset_s=[0], rs_readout_s=[1], rot=[2, 3, 4], pos=[5, 6, 7], log_f=[8], k1=[9], k2=[10], c=[11, 12])
    for ci, cam in enumerate(cams):
        for k, idx in cols.items():
            v = doc.get(cam, {}).get(k)
            if v:
                prior_sig[ci, idx] = np.minimum(prior_sig[ci, idx], v)
        v = doc.get(cam, {}).get("time_offset_s")
        if prior_mu is not None and ci > 0 and v and v < centre_below:
            prior_mu[ci, 0] = 0.0
            cam_x[ci, 0] = 0.0
            centred.append(cam)
    return centred


class State:
    def __init__(self, D, a):
        self.D, self.a = D, a
        self.cs = CamState(D)
        lagp = D.out / "lag.json"
        self.tel_lag = 0.0
        if a.tel_lag == "auto" and lagp.exists() and not D.video_only:   # VO poses share the front clock
            self.tel_lag = json.loads(lagp.read_text())["init_trajectory"]["offset_ms"] / 1000.0
        elif a.tel_lag not in ("auto", None):
            self.tel_lag = float(a.tel_lag) / 1000.0
        kt = np.arange(D.t0, D.t1 + 1e-9, a.knot_dt)
        tr = crig.Trajectory(D.init_poses)
        T0 = tr.T_world_ego(kt + self.tel_lag)
        self.K0 = Knots(kt, T0[:, :3, :3], T0[:, :3, 3])
        self.K = Knots(kt, self.K0.R.copy(), self.K0.p.copy())
        self.prior = Prior(self.K0, sig_yaw_abs=a.sig_yaw, sig_yaw_rel=a.sig_yaw_rel, sig_fwd_rel=a.sig_fwd_rel,
                           sig_level=a.sig_level, sig_z=a.sig_z)
        self.obs = Obs(D, kt, a.obs_every, a.max_per_track)
        self.X = np.full((self.obs.npt, 3), np.nan)
        self.sig_px = np.ones(len(D.cams))
        self.sig_ground = 0.10
        # road points on the ego ground plane carry the metric scale when there is no speedometer (VO input);
        # with telemetry speed the camera-height priors would only bias it
        self.ground_cams = np.arange(len(D.cams)) if D.video_only else np.zeros(0, int)
        self.lm = Landmarks(D) if a.landmarks else None
        self.lm_obs = None
        self.lm_X = np.zeros((0, 3))
        sig = WEAK_SIG if D.video_only else DEFAULT_SIG
        C = len(D.cams)
        self.prior_mu = np.zeros((C, NP))         # prior centre (offsets: the coarse sync result)
        if lagp.exists() and "coarse_offsets_ms" in json.loads(lagp.read_text()):
            co = json.loads(lagp.read_text())["coarse_offsets_ms"]
            for ci, c in enumerate(D.cams):
                self.prior_mu[ci, 0] = co.get(c, 0.0) / 1000.0 - self.cs.o0[ci]
            self.prior_mu[0, 0] = 0.0
            self.cs.x[:, 0] = self.prior_mu[:, 0]
        self.prior_sig = np.ones((C, NP))
        self.prior_sig[:, 0] = sig["time_offset_s"]
        self.prior_sig[:, 1] = sig["rs_readout_s"]
        self.prior_sig[:, 2:5] = sig["rot"]
        self.prior_sig[0, 2:5] = sig["rot_front"]
        self.prior_sig[:, 5:8] = sig["pos"]
        self.prior_sig[:, 8] = sig["log_f"]
        self.prior_sig[:, 9] = sig["k1"]
        self.prior_sig[:, 10] = sig["k2"]
        self.prior_sig[:, 11:13] = sig["c"]
        if getattr(a, "prior_sigma", None):
            c = apply_prior_sigma(self.prior_sig, D.cams, a.prior_sigma, self.prior_mu, self.cs.x)
            if c:
                log(f"  library priors: time offsets of {c} centred on the rig (library) values")
        free = np.zeros((C, NP), bool)
        for p in a.rig_free.split(","):
            free[:, PNAMES.index(p) if p in PNAMES else {"rot": [2, 3, 4], "pos": [5, 6, 7], "f": [8], "c": [11, 12],
                                                          "offset": [0], "readout": [1], "k": [9, 10]}[p]] = True
        # the front camera is the reference: its clock, mount and lens define time, the ego origin and the
        # scale. Its orientation stays free (prior +-0.5 deg); its principal point never is (it trades 1:1
        # with yaw).
        free[0, 0] = False
        free[0, 5:13] = False
        self.free = free
        self.history = []

    def triangulate(self):
        o = self.obs
        cs = self.cs.unpack()
        o.assign(cs)
        X = triangulate(self.K.t, self.K.R, self.K.p, cs, o.cam, o.a, o.tf, o.uv, o.pt, o.npt, ray_fn(cs))
        # keep the previous estimate where the new one failed
        keep = ~np.isfinite(X).all(1) & np.isfinite(self.X).all(1)
        X[keep] = self.X[keep]
        self.X = X

    def residual_px(self):
        o = self.obs
        cs = self.cs.unpack()
        r, z = project_obs(self.K.t, self.K.R, self.K.p, np.nan_to_num(self.X[o.pt]), cs, o.cam, o.a, o.tf, o.uv)
        e = np.linalg.norm(r, axis=1)
        e[(z < 0.02) | ~np.isfinite(self.X[o.pt]).all(1)] = np.inf
        return e

    def update_sigma(self):
        e = self.residual_px()
        for ci in range(len(self.D.cams)):
            m = self.obs.ok & (self.obs.cam == ci) & np.isfinite(e)
            if m.sum() > 100:
                self.sig_px[ci] = max(0.2, float(np.median(e[m])) / np.sqrt(2 * np.log(2)))

    def stats(self):
        e = self.residual_px()
        out = {}
        for ci, cam in enumerate(self.D.cams):
            m = self.obs.ok & (self.obs.cam == ci) & np.isfinite(e)
            if m.sum():
                inl = m & (e < 5.0 * self.sig_px[ci])
                out[cam] = dict(rms_px=round(float(np.sqrt(np.mean(e[inl] ** 2))), 3),
                                median_px=round(float(np.median(e[m])), 3), obs=int(m.sum()),
                                inlier_pct=round(100 * float(inl.sum() / m.sum()), 1),
                                points=int(len(np.unique(self.obs.pt[m]))))
        return out

    def windows(self, rnd):
        a, K = self.a, self.K
        nk = len(K.t)
        W, step = a.window, a.window // 2
        starts = list(range(0, max(1, nk - W) + 1, step))
        if starts[-1] + W < nk:
            starts.append(nk - W)
        t0 = time.time()
        for wi, s in enumerate(starts):
            e = min(nk, s + W)
            fixed = {0} if s == 0 else {s, s + 1}
            T_end_old = K.T()[e - 1]
            for p in range(2):
                P = WindowBA(self, s, e, fixed)
                if len(P.pts) < 20:
                    break
                r = P.solve(a.nfev)
                R, pp, X = P.unpack(r.x)
                K.R[s:e], K.p[s:e] = R, pp
                self.X[P.pts] = X
                # reject observations beyond 4 sigma (soft-L1 has already down-weighted them)
                no = 2 * len(P.idx)
                en = np.linalg.norm(r.fun[:no].reshape(-1, 2), axis=1)
                bad = en > 4.0
                self.obs.ok[P.idx[bad]] = False
                if p == 0 and bad.mean() < 0.02:
                    break
            # carry this window's correction rigidly to the knots not solved yet (keeps the next window's
            # start consistent with its fixed knots), then re-triangulate with the moved poses
            if e < nk:
                C = K.T()[e - 1] @ np.linalg.inv(T_end_old)
                K.R[e:] = C[:3, :3] @ K.R[e:]
                K.p[e:] = K.p[e:] @ C[:3, :3].T + C[:3, 3]
                self.triangulate()
            log(f"  round {rnd} window {wi + 1}/{len(starts)} t {K.t[s]:.1f}-{K.t[e - 1]:.1f}: {len(P.pts)} pts, "
                f"{len(P.idx)} obs, {len(P.g_pt)} ground, {len(P.lidx)} landmark obs; median |r| "
                f"{np.median(en):.2f} sigma, rejected {bad.mean() * 100:.1f} % ({time.time() - t0:.0f} s)")

    def rig(self, t_range=None, rng=0, apply=True):
        P = RigBA(self, self.free, self.prior_sig, pts_per_cam=self.a.rig_pts, t_range=t_range, rng=rng)
        r = P.solve(self.a.nfev_rig)
        sig = P.sigmas(r)
        cx, X, LXY = P.unpack(r.x)
        if apply:
            self.cs.x = cx
            self.X[P.pts] = X
            if len(P.lms):
                self.lm_X[P.lms, :2] = LXY
        est = {}
        for q, (c, k) in enumerate(P.fcols):
            est.setdefault(self.D.cams[c], {})[PNAMES[k]] = (float(cx[c, k]), float(sig[q]))
        return est, P

    def reidentify(self):
        if self.lm is None or not len(self.lm.XY):
            return 0
        cs = self.cs.unpack()
        if not len(self.lm_X):
            self.lm_X = np.concatenate([self.lm.XY, self.lm.Z.mean(1, keepdims=True)], 1)
        save = self.lm.XY.copy()
        self.lm.XY = self.lm_X[:, :2]
        L = self.lm.reidentify(self.D, self.K, cs, win_px=self.a.lm_win)
        self.lm.XY = save
        L["lm"], L["cam"] = L["lm"].astype(int), L["cam"].astype(int)
        L["sig"] = 2.0 * cs["W"][L["cam"]] / GRID[0]
        tau = L["tf"] + cs["o"][L["cam"]] + (L["v"] / cs["H"][L["cam"]] - 0.5) * cs["r"][L["cam"]]
        L["a"] = self.K.index(tau)
        # landmarks seen by >= 2 cameras or >= 4 keyframes only
        nv = np.bincount(L["lm"], minlength=len(self.lm_X))
        ncam = np.array([len(np.unique(L["cam"][L["lm"] == i])) for i in range(len(self.lm_X))])
        L["ok"] = (nv[L["lm"]] >= 4) | (ncam[L["lm"]] >= 2)
        self.lm_obs = L
        return int(len(np.unique(L["lm"][L["ok"]])))

    def lm_stats(self):
        L = self.lm_obs
        if L is None or not L["ok"].any():
            return {}
        cs = self.cs.unpack()
        m = L["ok"]
        u = lm_project(self.K, cs, self.lm_X[L["lm"][m]], L["cam"][m], L["tf"][m], L["v"][m], L["a"][m])
        e = u - L["u"][m]
        out = {}
        for ci, cam in enumerate(self.D.cams):
            k = L["cam"][m] == ci
            if k.sum():
                out[cam] = dict(obs=int(k.sum()), rms_px=round(float(np.sqrt(np.mean(np.minimum(e[k], 50) ** 2))), 2))
        return out


def fmt_rig(est):
    out = {}
    for cam, d in est.items():
        e = {}
        for k, (v, s) in d.items():
            if k in ("time_offset_s", "rs_readout_s"):
                e[k.replace("_s", "_ms")] = [round(1000 * v, 2), round(1000 * s, 2)]
            elif k.startswith("rot"):
                e[k + "_deg"] = [round(float(np.degrees(v)), 3), round(float(np.degrees(s)), 3)]
            elif k.startswith("pos"):
                e[k + "_cm"] = [round(100 * v, 2), round(100 * s, 2)]
            elif k == "log_f":
                e["f_scale_pct"] = [round(100 * v, 3), round(100 * s, 3)]
            else:
                e[k] = [round(v, 4), round(s, 4)]
        out[cam] = e
    return out


def step_ba(D, a):
    S = State(D, a)
    log(f"ba: {len(S.K.t)} knots every {a.knot_dt} s, {S.obs.npt} points, {len(S.obs.cam)} observations, "
        f"initial-trajectory lag {1000 * S.tel_lag:+.0f} ms; free rig params "
        f"{[PNAMES[k] for k in range(NP) if S.free[:, k].any()]}")
    S.triangulate()
    before = S.stats()
    log(f"  initial reprojection: {json.dumps({c: v['median_px'] for c, v in before.items()})}")
    t_start = time.time()
    for rnd in range(1, a.rounds + 1):
        tr0 = time.time()
        if rnd >= 2 and S.lm is not None:
            n = S.reidentify()
            log(f"  round {rnd}: {n} landmarks re-identified, {int(S.lm_obs['ok'].sum()) if S.lm_obs is not None else 0} observations")
        S.triangulate()
        S.windows(rnd)
        S.update_sigma()
        S.triangulate()
        if a.rig_free:
            est, P = S.rig()
            S.triangulate()
            S.update_sigma()
            halves = []
            for tr in (0, 1):     # even / odd 5 s blocks
                e2, _ = S.rig(t_range=tr, apply=False)
                halves.append({c: {k: round(1000 * v[0], 2) for k, v in d.items() if k == "time_offset_s"}
                               for c, d in e2.items()})
        else:
            est, halves = {}, []
        st = S.stats()
        offs = {}
        for cam, d in est.items():
            if "time_offset_s" not in d:
                continue
            v, sf = 1000 * d["time_offset_s"][0], 1000 * d["time_offset_s"][1]
            hv = [h.get(cam, {}).get("time_offset_s") for h in halves]
            hs = abs(hv[0] - hv[1]) / 2 if len(hv) == 2 and None not in hv else 0.0
            offs[cam] = dict(ms=round(v, 2), sigma_formal=round(sf, 2), half_diff_2=round(hs, 2),
                             sigma=round(float(np.hypot(sf, hs)), 2))
        rec = dict(round=rnd, offsets=offs, seconds=round(time.time() - tr0, 1), reprojection=st,
                   sigma_px={c: round(float(s), 3) for c, s in zip(D.cams, S.sig_px)}, rig=fmt_rig(est),
                   split_half_offsets_ms=halves,
                   landmarks=(int(len(np.unique(S.lm_obs["lm"][S.lm_obs["ok"]]))) if S.lm_obs is not None else 0),
                   landmark_reprojection=S.lm_stats())
        S.history.append(rec)
        offs = {c: [v["ms"], v["sigma"]] for c, v in offs.items()}
        log(f"round {rnd}: {rec['seconds']} s; RMS px {json.dumps({c: v['rms_px'] for c, v in st.items()})}; "
            f"offsets ms {json.dumps(offs)}; halves {json.dumps(halves)}")
        np.savez(D.out / "state.npz", kt=S.K.t, R=S.K.R, p=S.K.p, cam_x=S.cs.x, tel_lag=S.tel_lag, lm_X=S.lm_X)
        atomic_write_json(D.out / "ba.json", dict(before=before, rounds=S.history, cams=D.cams,
                                                   seconds=round(time.time() - t_start, 1), args=vars(a)), indent=1)
        if rnd >= 2 and len(S.history) >= 2:
            prev = S.history[-2]["rig"]
            dmax = max([abs(rec["rig"][c]["time_offset_ms"][0] - prev[c]["time_offset_ms"][0])
                        for c in rec["rig"] if "time_offset_ms" in rec["rig"][c]] or [0])
            if dmax < 1.0 and rnd >= a.min_rounds:
                log(f"  offsets changed < 1 ms (max {dmax:.2f}): converged")
                break
    return S


# ----------------------------------------------------------------------------- write
def _attach(T_init_at, t, t_lo, t_hi, T_lo, T_hi):
    """Initial trajectory outside [t_lo, t_hi], rigidly attached to the refined poses at the window ends."""
    out = T_init_at(t)
    lo, hi = t < t_lo, t > t_hi
    if lo.any():
        out[lo] = (T_lo @ np.linalg.inv(T_init_at(np.array([t_lo]))[0]))[None] @ out[lo]
    if hi.any():
        out[hi] = (T_hi @ np.linalg.inv(T_init_at(np.array([t_hi]))[0]))[None] @ out[hi]
    return out


def flatten(t, T, win_s=4.0):
    """Near-planar initial trajectory (telemetry dead reckoning z = 0, or level VO): the lite atlas treats the
    world plane z = 0 as the road, so slow drifts of height / roll / pitch (a world tilt the cameras barely see, a few
    metres over a minute here) are removed: z -> 0, roll and pitch keep only their fast part (body motion,
    minus a win_s running mean). Changes the relative pose of frames 0.1 s apart by millimetres."""
    from scipy.ndimage import uniform_filter1d
    from scipy.spatial.transform import Rotation
    e = Rotation.from_matrix(T[:, :3, :3]).as_euler("ZYX")          # yaw, pitch, roll
    e[:, 0] = np.unwrap(e[:, 0])
    n = max(3, int(round(win_s / max(np.median(np.diff(t)), 1e-3))))
    for j in (1, 2):
        e[:, j] -= uniform_filter1d(e[:, j], n, mode="nearest")
    out = T.copy()
    out[:, :3, :3] = Rotation.from_euler("ZYX", e).as_matrix()
    out[:, 2, 3] = 0.0
    return out


# ----------------------------------------------------------------------------- acceptance gate
GATE = dict(max_turn_deg=5.0, max_len_frac=0.015, seg_s=8.0, max_dash_frac=0.015)


def _heading(T):
    return np.unwrap(np.arctan2(T[:, 1, 0], T[:, 0, 0]))


def reproj_px(stats):
    """{cam: px} for the before / after comparison of the acceptance gate. The MEDIAN residual, not rms_px: rms_px
    is the RMS of the inliers (< 5 sigma_px) and sigma_px follows the median, so a bad starting rig (back camera,
    37 % inliers at a tight sigma) reports a SMALL inlier RMS that a better fit with a wider sigma cannot beat
    (demo-hf60: back 2.74 -> 6.72 px 'worse' while the median went 9.2 -> 4.6 px and the inliers 37 -> 73 %)."""
    return {c: float(v.get("median_px", v.get("rms_px"))) for c, v in stats.items()}


def assess_refinement(t, T_in, T_ref, reproj_before, reproj_after, tol=None, dash_period=None):
    """Decide whether refined poses may replace the input poses. Adopt only if the reprojection RMS improved AND
    the refined path agrees with the input where the input is independently trustworthy: the heading change over
    every `seg_s` segment (and over the whole span) within `max_turn_deg` degrees (the HW3 refinement turned 84 deg
    where the VO had 65), the path length within `max_len_frac` (the VO scale is confirmed by lane dashes), and,
    when lane dashes were measured, a dash period within the same fraction of the input's.
    t: [n] seconds; T_*: [n, 4, 4] ego poses (the rows inside the refined window); reproj_*: {cam: px}.
    Returns dict(adopt, reasons, metrics, tolerances)."""
    g = dict(GATE, **(tol or {}))
    t = np.asarray(t, float)
    reasons, m = [], {}
    hi, hr = _heading(T_in), _heading(T_ref)
    dh = np.degrees(hr - hi)
    dh -= dh[0]
    seg = np.floor((t - t[0]) / g["seg_s"]).astype(int)
    worst = 0.0
    for k in np.unique(seg):
        idx = np.where(seg == k)[0]
        if len(idx) >= 2:
            worst = max(worst, abs(float(dh[idx[-1]] - dh[idx[0]])))
    tot = abs(float(dh[-1]))
    m["turn_in_deg"] = round(float(np.degrees(hi[-1] - hi[0])), 2)
    m["turn_ref_deg"] = round(float(np.degrees(hr[-1] - hr[0])), 2)
    m["turn_diff_total_deg"] = round(tot, 2)
    m["turn_diff_segment_max_deg"] = round(worst, 2)
    if max(worst, tot) > g["max_turn_deg"]:
        reasons.append(f"heading change differs from the input by {max(worst, tot):.1f} deg "
                       f"(input {m['turn_in_deg']:.1f}, refined {m['turn_ref_deg']:.1f}; limit {g['max_turn_deg']} deg)")
    L = lambda T: float(np.linalg.norm(np.diff(T[:, :3, 3], axis=0), axis=1).sum())
    Li, Lr = L(T_in), L(T_ref)
    frac = (Lr - Li) / max(Li, 1e-6)
    m.update(length_in_m=round(Li, 2), length_ref_m=round(Lr, 2), length_change_frac=round(frac, 4))
    if abs(frac) > g["max_len_frac"]:
        reasons.append(f"path length {Lr:.1f} m vs input {Li:.1f} m ({100 * frac:+.1f} %; limit "
                       f"{100 * g['max_len_frac']:.1f} %)")
    if dash_period:
        din, dref = dash_period
        m["dash_period_m"] = dict(input=din, refined=dref)
        if din and dref and abs(dref / din - 1) > g["max_dash_frac"]:
            reasons.append(f"lane-dash period {dref:.2f} m vs input {din:.2f} m")
    cams = [c for c in reproj_before if c in reproj_after]
    b = float(np.mean([reproj_before[c] for c in cams])) if cams else None
    a_ = float(np.mean([reproj_after[c] for c in cams])) if cams else None
    m["reprojection_rms_px"] = dict(before=b, after=a_)
    if b is None or a_ is None or not a_ < b:
        reasons.append(f"reprojection RMS did not improve ({b} -> {a_} px)")
    return dict(adopt=not reasons, reasons=reasons, metrics=m, tolerances=g)


def step_write(D, a):
    st = np.load(D.out / "state.npz")
    K = Knots(st["kt"], st["R"], st["p"])
    lag = float(st["tel_lag"])
    src = np.load(D.init_poses)
    ego = D.root / "poses/ego.npz"
    backup = D.root / "poses" / ("ego_vo.npz" if D.video_only else "ego_dr.npz")
    if not backup.exists():
        shutil.copy2(ego, backup)
        D.init_poses = backup
    t = src["t"]
    tr = crig.Trajectory(backup)
    inside = (t >= K.t[0]) & (t <= K.t[-1])
    a_ = K.index(t[inside])
    Rt, pt = pose_at(K.t, K.R, K.p, a_, t[inside])
    T_in = np.tile(np.eye(4), (inside.sum(), 1, 1))
    T_in[:, :3, :3], T_in[:, :3, 3] = Rt, pt
    T_lo, T_hi = K.T()[0], K.T()[-1]
    T = _attach(lambda x: tr.T_world_ego(x + lag), t, K.t[0], K.t[-1], T_lo, T_hi)
    T[inside] = T_in
    # near-planar input (dead reckoning z = 0, or VO with its level prior): keep the refined path planar too
    flat = bool(np.abs(src["T_world_ego"][:, 2, 3]).max() < 1.0 and src["T_world_ego"][:, 2, 2].min() > np.cos(
        np.radians(3.0)))
    if flat and a.flatten:
        T = flatten(t, T, a.flatten_s)
    out = {k: src[k] for k in src.files}
    out["T_world_ego"] = T
    ba = json.loads((D.out / "ba.json").read_text())
    last = ba["rounds"][-1]["rig"]
    verdict = assess_refinement(
        t[inside], src["T_world_ego"][inside], T[inside],
        reproj_px(ba["before"]), reproj_px(ba["rounds"][-1]["reprojection"]), getattr(a, "gate", None))
    adopt = verdict["adopt"] or bool(getattr(a, "force_adopt", False))
    log(f"acceptance gate: {'ADOPT' if adopt else 'KEEP INPUT POSES'}; {json.dumps(verdict['metrics'])}"
        + ("" if verdict["adopt"] else "; " + "; ".join(verdict["reasons"])))
    if "quality_flag" in out:
        q = out["quality_flag"].copy()
        q[inside] |= 32     # bit 32: visually refined (pipeline/lite/refine.py)
        out["quality_flag"] = q
    tmp = ego.with_name("ego.tmp.npz" if adopt else "ego_refined.npz")
    np.savez(tmp, **out)
    if adopt:
        tmp.replace(ego)
    # rig
    rig_prior = D.root / "calib/rig_prior.json"
    if not rig_prior.exists():
        shutil.copy2(D.root / "calib/rig.json", rig_prior)
    D.rig_path = rig_prior
    rj = json.loads(rig_prior.read_text())
    cs = CamState(D)
    cs.x = st["cam_x"]
    u = cs.unpack()
    for ci, cam in enumerate(D.cams):
        c = rj["cameras"][cam]
        T_ec = np.eye(4)
        T_ec[:3, :3], T_ec[:3, 3] = u["Rec"][ci], u["pec"][ci]
        c["T_ego_cam"] = T_ec.tolist()
        par = list(c["params"])
        par[0] = par[1] = float(u["f"][ci])
        par[2], par[3], par[4], par[5] = float(u["cx"][ci]), float(u["cy"][ci]), float(u["k1"][ci]), float(u["k2"][ci])
        c["params"] = par
        c["time_offset_s"] = round(float(u["o"][ci]), 5)
        c["rs_readout_s"] = round(float(u["r"][ci]), 5)
        c["refine_q"] = dict(source="pipeline/lite/refine.py", window_s=[D.t0, D.t1], estimate_sigma=last.get(cam, {}),
                             x=[round(float(v), 7) for v in cs.x[ci]], params=PNAMES)
    rj["note"] = rj.get("note", "") + " | refined by pipeline/lite/refine.py (time offsets, readout, small " \
                                      "extrinsic / intrinsic corrections); prior kept in rig_prior.json"
    atomic_write_json(D.root / ("calib/rig.json" if adopt else "calib/rig_refined.json"), rj, indent=1)
    # sync report
    lagj = json.loads((D.out / "lag.json").read_text()) if (D.out / "lag.json").exists() else {}
    coarse = D.meta.get("time_offset_s") or {}
    rep = dict(format="dashsplat-sync", version=1, window_s=[D.t0, D.t1], reference="front",
               adopted=adopt, acceptance=verdict,
               adopted_note=("refined poses and rig written to poses/ego.npz, calib/rig.json" if adopt else
                             "NOT ADOPTED: poses/ego.npz and calib/rig.json are the input; refined versions in "
                             "poses/ego_refined.npz, calib/rig_refined.json. " + "; ".join(verdict["reasons"])),
               convention="row time = t_frame + time_offset_s + (v / height - 0.5) * rs_readout_s (pipeline/common/"
                          "rig.py Camera.row_time, the pipeline/calib convention); t_frame from data/drive/cams",
               coarse_offsets_in_frame_tables_ms={c: round(1000 * float(v), 1) for c, v in coarse.items()},
               yaw_rate_check=lagj, initial_trajectory_lag_ms=round(1000 * lag, 1),
               offsets_ms={cam: [round(1000 * float(u["o"][ci]), 2),
                                 ba["rounds"][-1].get("offsets", {}).get(cam, {}).get("sigma", 0.0)]
                           for ci, cam in enumerate(D.cams)},
               offsets_note="[ms, sigma]; sigma = hypot(formal Schur sigma, half the split-half difference)",
               readout_ms={cam: [round(1000 * float(u["r"][ci]), 2),
                                 last.get(cam, {}).get("rs_readout_ms", [0, 0])[1]] for ci, cam in enumerate(D.cams)},
               rounds=ba["rounds"], before=ba["before"])
    inj = D.out / "inject.json"
    if inj.exists():
        rep["injection_test"] = json.loads(inj.read_text())
    hand = D.out / "handoff.json"
    if hand.exists():
        rep["vehicle_handoff_check"] = json.loads(hand.read_text())
    atomic_write_json(D.root / "calib/sync.json", rep, indent=1)
    if adopt:
        log(f"write: poses/ego.npz ({inside.sum()} refined of {len(t)} rows; original in {backup.name}), "
            f"calib/rig.json (prior in rig_prior.json), calib/sync.json")
    else:
        log("write: refinement NOT adopted; poses/ego.npz and calib/rig.json unchanged; "
            "poses/ego_refined.npz, calib/rig_refined.json, calib/sync.json written")


# ----------------------------------------------------------------------------- validation by injection
def step_inject(D, a):
    """Shift the frame times of some cameras by known amounts, re-solve the rig (poses from the refined state,
    then one window pass + rig pass from scratch offsets), and compare."""
    inj = {k: float(v) / 1000 for k, v in (s.split(":") for s in a.inject.split(","))}
    st = np.load(D.out / "state.npz")
    res = {}
    for mode in ("rig_only", "full"):
        S = State(D, a)
        S.cs.x = st["cam_x"].copy()
        base = {c: float(S.cs.x[D.cams.index(c), 0]) for c in inj}
        for cam, dt in inj.items():
            S.obs.tf[S.obs.cam == D.cams.index(cam)] += dt
        if mode == "rig_only":
            S.K = Knots(st["kt"], st["R"].copy(), st["p"].copy())
            S.triangulate()
            S.update_sigma()
            S.triangulate()
            est, _ = S.rig()
        else:
            S.cs.x[:, 0] = S.prior_mu[:, 0]   # offsets from the coarse sync only, poses from the initial trajectory
            S.triangulate()
            for rnd in range(a.inject_rounds):
                S.triangulate()
                S.windows(rnd + 1)
                S.update_sigma()
                S.triangulate()
                est, _ = S.rig()
        out = {}
        for cam, dt in inj.items():
            v, s = est[cam]["time_offset_s"]
            expect = base[cam] - dt
            out[cam] = dict(injected_ms=round(1000 * dt, 2), baseline_ms=round(1000 * base[cam], 2),
                            expected_ms=round(1000 * expect, 2), recovered_ms=round(1000 * v, 2),
                            sigma_ms=round(1000 * s, 2), error_ms=round(1000 * (v - expect), 2))
            log(f"inject {mode} {cam}: injected {1000 * dt:+.1f} ms, expected {1000 * expect:+.2f}, "
                f"recovered {1000 * v:+.2f} +- {1000 * s:.2f} ms (error {1000 * (v - expect):+.2f})")
        res[mode] = out
    atomic_write_json(D.out / "inject.json", res, indent=1)
    return res


# ----------------------------------------------------------------------------- object-based cross-check
ADJACENT = {("front", "left_pillar"), ("front", "right_pillar"), ("left_pillar", "left_repeater"),
            ("right_pillar", "right_repeater"), ("left_repeater", "back"), ("right_repeater", "back"),
            ("front", "left_repeater"), ("front", "right_repeater")}


def step_handoff(D, a):
    """Vehicle tracks (pipeline/semantics/vehicles.py detection + tracking, current poses and rig) handed off
    between adjacent cameras must be continuous. Per handoff: straight-line fits (position vs time, detections
    re-timed with each camera's offset) over the last <= 1 s in camera A and the first <= 1 s in camera B,
    evaluated at the handoff time; jump J. A residual clock error d = o_B - o_A shifts B's positions by
    v_rel * d (v_rel = object minus ego velocity), while monocular depth errors move them along the viewing ray:
    d = (J . n) / (v_rel . n) with n perpendicular to the mean viewing ray (only handoffs where v_rel is mostly
    across the ray). Robust median per pair."""
    from pipeline.semantics import vehicles as V
    V_args = V.parser().parse_args(["--root", str(D.root)])
    V_args.t0, V_args.t1, V_args.colour = D.t0, D.t1, False
    rig = crig.load_rig(D.root / "calib/rig.json")
    traj = crig.Trajectory(D.root / "poses/ego.npz")
    off = {c: rig[c].time_offset_s for c in rig}
    views = V.list_views(D.root, list(rig), D.t0, D.t1)
    rays, batches = {}, []
    t_start = time.time()
    for grp in V.batch_views(views):
        dets = []
        for t, c, n in grp:
            d, why = V.detect_view(D.root, rig[c], n, t, traj, rays, V_args)
            dets += d
        tb = float(np.mean([g[0] for g in grp]))
        for d in dets:
            d["t_cam"] = d["t"] + off[d["cam"]]
            d["t"] = tb
        batches.append((tb, V.merge_batch(dets)))
    tracks = V.stitch(V.track(batches, V_args), V_args)
    log(f"handoff: {len(tracks)} vehicle tracks from {len(views)} views ({time.time() - t_start:.0f} s)")
    est = {}
    for tr in tracks:
        if tr.group != "vehicle":
            continue
        mem = [m for d in tr.dets for m in d.get("members", [d])]
        mem.sort(key=lambda m: m["t_cam"])
        cams = [m["cam"] for m in mem]
        for i in range(1, len(mem)):
            A, B = cams[i - 1], cams[i]
            if A == B or ((A, B) not in ADJACENT and (B, A) not in ADJACENT):
                continue
            th = 0.5 * (mem[i - 1]["t_cam"] + mem[i]["t_cam"])
            sa = [m for m in mem if m["cam"] == A and th - 1.0 <= m["t_cam"] <= th]
            sb = [m for m in mem if m["cam"] == B and th <= m["t_cam"] <= th + 1.0]
            if len(sa) < 3 or len(sb) < 3:
                continue

            def fit(ms):
                t = np.array([m["t_cam"] for m in ms])
                xy = np.array([m["xy"] for m in ms])
                A_ = np.stack([np.ones_like(t), t - th], 1)
                c, *_ = np.linalg.lstsq(A_, xy, rcond=None)
                return c[0], c[1]
            pa, va = fit(sa)
            pb, vb = fit(sb)
            ve = traj.linear_velocity(np.array([th]))[0][:2]
            vrel = 0.5 * (va + vb) - ve
            # depth errors of monocular boxes move them along the viewing ray; a clock error moves them along
            # v_rel. Use only the component perpendicular to the mean viewing ray of the two segments.
            ray = np.mean([m["xy"] - m["cam_xy"][:2] for m in sa[-2:] + sb[:2]], 0)
            nrm = np.array([-ray[1], ray[0]]) / max(np.linalg.norm(ray), 1e-6)
            vn = float(vrel @ nrm)
            if abs(vn) < 3.0 or abs(vn) < 0.5 * np.linalg.norm(vrel):
                continue
            d = float((pb - pa) @ nrm / vn)
            key = f"{A}->{B}" if (A, B) in ADJACENT else f"{B}->{A}"
            sign = 1 if (A, B) in ADJACENT else -1
            est.setdefault(key, []).append(dict(t=round(th, 2), d_ms=round(1000 * sign * d, 1),
                                                jump_m=round(float(np.linalg.norm(pb - pa)), 2),
                                                v_rel=round(float(np.linalg.norm(vrel)), 1)))
    out = {}
    for k, v in est.items():
        ds = np.array([e["d_ms"] for e in v])
        med = float(np.median(ds))
        mad = float(1.4826 * np.median(abs(ds - med))) if len(ds) > 1 else None
        out[k] = dict(n=len(ds), median_ms=round(med, 1),
                      sigma_ms=round(mad / np.sqrt(len(ds)), 1) if mad is not None else None,
                      usable=len(ds) >= 3, handoffs=v)
        log(f"handoff {k}: {len(ds)} handoffs, residual offset median {med:+.0f} ms"
            + (f" (MAD {mad:.0f} ms)" if mad is not None else ""))
    atomic_write_json(D.out / "handoff.json", dict(
        method="vehicle tracks handed off between adjacent cameras; residual offset of B relative to A after "
               "the refined offsets (0 = agreement)", pairs=out), indent=1)
    return out


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--t0", type=float)
    ap.add_argument("--t1", type=float)
    ap.add_argument("--steps", default="tracks,lag,xcam,coarse,ba,write")
    ap.add_argument("--track-step", type=int, default=2, help="track every n-th frame (hf: 36 fps -> 18 Hz)")
    ap.add_argument("--max-pts", type=int, default=600)
    ap.add_argument("--max-pts-front", type=int, default=1000)
    ap.add_argument("--retrack", action="store_true", help="do not reuse vo/tracks_<cam>.npz")
    ap.add_argument("--knot-dt", type=float, default=0.125)
    ap.add_argument("--obs-every", type=int, default=2, help="use every n-th tracked frame as an observation")
    ap.add_argument("--max-per-track", type=int, default=12)
    ap.add_argument("--window", type=int, default=40, help="knots per pose window (half overlapping)")
    ap.add_argument("--nfev", type=int, default=12)
    ap.add_argument("--nfev-rig", type=int, default=25)
    ap.add_argument("--rig-pts", type=int, default=3000, help="points per camera in the rig solve")
    ap.add_argument("--rig-free", default="offset,readout,rot",
                    help="rig parameters to estimate (offset, readout, rot, pos, f, k, c); '' = none")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--min-rounds", type=int, default=2)
    ap.add_argument("--tel-lag", default="auto", help="ms the initial trajectory lags the front video, or auto")
    ap.add_argument("--sig-yaw", type=float, default=0.05, help="deg per knot step, initial-trajectory yaw prior")
    ap.add_argument("--sig-yaw-rel", type=float, default=0.05)
    ap.add_argument("--sig-fwd-rel", type=float, default=0.03)
    ap.add_argument("--sig-level", type=float, default=1.0, help="deg, ego up vs the initial trajectory's")
    ap.add_argument("--sig-z", type=float, default=1.0,
                    help="m, height vs the initial trajectory (keep it loose: on hf5min 0.1 m shrank the path by "
                         "5.7 %%; planar output comes from --flatten at write time instead)")
    ap.add_argument("--landmarks", type=int, default=1)
    ap.add_argument("--lm-win", type=float, default=40.0)
    ap.add_argument("--flatten", type=int, default=1, help="planar input: write z = 0, slow roll/pitch removed")
    ap.add_argument("--flatten-s", type=float, default=4.0)
    ap.add_argument("--inject", default="left_repeater:12,back:-7")
    ap.add_argument("--inject-rounds", type=int, default=2)
    ap.add_argument("--force-adopt", action="store_true", help="write the refined poses even if the gate rejects them")
    ap.add_argument("--prior-sigma", default=None,
                    help="calibration-library prior sigmas (caliblib prior_sigma JSON); only tightens the defaults")
    a = ap.parse_args(argv)
    D = Drive(a.root, a.t0, a.t1)
    steps = a.steps.split(",")
    if "tracks" in steps:
        step_tracks(D, a)
    if "lag" in steps:
        step_lag(D, a)
    if "xcam" in steps:
        step_xcam(D, a)
    if "coarse" in steps:
        coarse_sync(D, a)
    if "ba" in steps:
        step_ba(D, a)
    if "inject" in steps:
        step_inject(D, a)
    if "write" in steps:
        step_write(D, a)
    if "handoff" in steps:
        step_handoff(D, a)
        if (D.root / "calib/sync.json").exists():
            rep = json.loads((D.root / "calib/sync.json").read_text())
            rep["vehicle_handoff_check"] = json.loads((D.out / "handoff.json").read_text())
            atomic_write_json(D.root / "calib/sync.json", rep, indent=1)


if __name__ == "__main__":
    main()
