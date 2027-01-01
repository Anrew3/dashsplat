"""Surrounding road users as tracked 3D boxes, from semantic masks + metric depth + ego poses (no movers stage).

    python -m pipeline.semantics.vehicles --root $RS [--scene <viewer scene dir>] [--t0 T --t1 T]
                                          [--cams front,back] [--truth truth.json] [--preview out.png]

Reads   calib/rig.json, poses/ego.npz, depth/keyframes.json, depth/<cam>/<n>.npy (z-depth),
        masks/dyn/<cam>/<n>.png + .json (instances, optional), masks/semantic/<cam>/<n>.png (N1, optional),
        data/drive/frames/<cam>/<n>.jpg (optional, body colour only)
Writes  maps/semantics/vehicles.json (every track, all classes) and, with --scene, <scene>/objects.json in the
        viewer's format (cars, trucks and buses; --all-classes adds bikes and people).

1. Detect, per keyframe view: instances from masks/dyn where it exists, plus connected components of the
   movable semantic classes 11-18 that no instance covers (cut at depth discontinuities). Each one is lifted
   to 3D with its eroded mask's depth (points beyond the lower quartile + the class length are dropped; the
   depth is rescaled towards the range where the mask's bottom meets the road, weighted by both errors),
   points near the road or above the class height are dropped, and a class-sized box is fitted in bird's-eye
   view (L-shape search for the yaw, the near faces placed on the visible points, the far side from the prior).
   Blobs much longer than the class (a row of parked cars) are split along their axis.
2. Merge the views of one time step (all cameras within 0.08 s): duplicates in overlapping views are fused.
3. Track in BEV: constant-velocity Kalman filter, Hungarian matching on Mahalanobis distance
   (scipy.optimize.linear_sum_assignment), confirm after 2 hits, end after --max-age s unseen (longer for
   standing objects). Tracks of the same class that end and restart nearby are stitched afterwards.
4. Smooth each track offline (RTS), decide parked (once the cameras moved >= 3 m: its bearings meet at one
   point, which does not depend on the depth scale; else fitted speed < 0.5 m/s over its life), join parked
   pieces of one object, yaw from the velocity when moving faster than 2 m/s, else from the box fits. Time
   steps without a detection are state 1 (coasted).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common import rig as crig  # noqa: E402
from pipeline.semantics.common import atomic_write_json  # noqa: E402

# ---------------------------------------------------------------------------------------------- classes, priors

ID_CLASS = {11: "person", 12: "bicycle", 13: "car", 14: "truck", 15: "bus", 16: "bus", 17: "motorcycle",
            18: "bicycle"}               # rider (12) rides a bike: one object; train (16): trams and buses
NAME_CLASS = {"person": "person", "pedestrian": "person", "rider": "bicycle", "car": "car", "truck": "truck",
              "bus": "bus", "train": "bus", "motorcycle": "motorcycle", "motorbike": "motorcycle",
              "bicycle": "bicycle", "bike": "bicycle", "van": "car", "suv": "car", "pickup": "car"}
GROUP = {"car": "vehicle", "truck": "vehicle", "bus": "vehicle", "motorcycle": "bike", "bicycle": "bike",
         "person": "person"}
# length, width, height (m) and the plausible range of each
PRIOR = {
    "car": ((4.7, 1.9, 1.5), ((3.6, 5.6), (1.6, 2.1), (1.3, 2.0))),
    "truck": ((7.5, 2.5, 3.2), ((5.0, 14.0), (2.1, 2.6), (2.0, 4.2))),
    "bus": ((12.0, 2.55, 3.2), ((8.0, 14.0), (2.35, 2.65), (2.7, 3.8))),
    "motorcycle": ((2.1, 0.8, 1.5), ((1.6, 2.6), (0.6, 1.1), (1.1, 1.9))),
    "bicycle": ((1.8, 0.6, 1.6), ((1.4, 2.2), (0.4, 0.9), (1.1, 2.0))),
    "person": ((0.6, 0.6, 1.75), ((0.3, 1.0), (0.3, 1.0), (1.2, 2.1))),
}
VIEWER = ("car", "truck", "bus")


def _plane(traj, t):
    """World ground plane at t: (unit normal, point)."""
    n_e, h = traj.ground_plane(t)
    T = traj.T_world_ego(t)
    n_w = T[:3, :3] @ n_e
    return n_w, T[:3, :3] @ (-h * n_e) + T[:3, 3]


def ground_z(plane, x, y):
    n, p = plane
    return p[2] - (n[0] * (x - p[0]) + n[1] * (y - p[1])) / n[2]


# ---------------------------------------------------------------------------------------------- box fitting


def fit_box(p, cam_xy, cls, sigma=0.2, ego_yaw=None, truncated=False, max_sigma=0.6, prior_w=0.3):
    """Class-sized box on BEV points p (N,2) seen from cam_xy. Returns (centre (2,), yaw mod pi, L, W, faces,
    observed (L?, W?)). faces: 2 = L-shape, 1 = one face, 0 = too noisy to fit (yaw = ego heading, box pushed
    away from the camera behind the visible surface)."""
    (L0, W0, _), (Lr, Wr, _) = PRIOR[cls]
    c0 = np.median(p, 0)
    u = c0 - cam_xy
    u = u / max(np.linalg.norm(u), 1e-6)
    if cls == "person" or (ego_yaw is not None and (sigma > max_sigma or len(p) < 25)):
        t = ego_yaw if ego_yaw is not None else 0.0
        ax = np.array([np.cos(t), np.sin(t)])
        bx = np.array([-ax[1], ax[0]])
        L, W = L0, W0
        centre = c0 + u * (abs(u @ ax) * L / 2 + abs(u @ bx) * W / 2)
        yaw = (t + np.pi / 2) % np.pi - np.pi / 2
        return centre, float(yaw), L, W, 0, (False, False)
    q = p - c0
    if len(q) > 600:
        q = q[np.random.default_rng(0).choice(len(q), 600, replace=False)]
    th = np.deg2rad(np.arange(0, 90, 1.0))
    e1 = np.stack((np.cos(th), np.sin(th)), -1)
    a = q @ e1.T                                   # (N, A)
    b = q @ np.stack((-e1[:, 1], e1[:, 0]), -1).T

    def close(v):
        lo, hi = np.quantile(v, 0.03, 0), np.quantile(v, 0.97, 0)
        return np.minimum(v - lo, hi - v)
    d = np.maximum(np.minimum(close(a), close(b)), max(sigma, 0.05))
    score = (1 / d).sum(0)
    score = score / score.max()
    if ego_yaw is not None:            # soft prior: boxes aligned with the road (ego heading, mod 90 degrees)
        dlt = (th - ego_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
        score = score + prior_w * np.exp(-0.5 * (dlt / np.deg2rad(8)) ** 2)
    k = int(np.argmax(score))
    t = th[k]
    ax = np.array([np.cos(t), np.sin(t)])
    bx = np.array([-np.sin(t), np.cos(t)])
    pa, pb = (p - c0) @ ax, (p - c0) @ bx
    ca, cb = (cam_xy - c0) @ ax, (cam_xy - c0) @ bx
    lo_a, hi_a = np.quantile(pa, [0.03, 0.97])
    lo_b, hi_b = np.quantile(pb, [0.03, 0.97])
    ea, eb = hi_a - lo_a, hi_b - lo_b
    face_min = max(0.6, 1.2 * sigma)
    two = ea > face_min and eb > face_min
    if ego_yaw is not None and (truncated or (two and max(ea, eb) < W0 + 0.5)):
        # a cut-off view, or an L whose legs are both no longer than a car is wide (an end face plus a sliver of
        # side, or noise), cannot tell side from end: lengthwise along the road
        la = abs(np.cos(t - ego_yaw)) >= abs(np.sin(t - ego_yaw))
    elif two:
        la = ea >= eb
    else:
        e = max(ea, eb)
        side = e > W0 + 0.5            # a single face longer than a car is wide: its side
        la = (ea >= eb) == side         # True: the length runs along axis a
    if not la:                          # make axis a the length axis
        ax, bx = bx, -ax
        pa, pb, ca, cb = pb, -pa, cb, -ca
        lo_a, hi_a, lo_b, hi_b = lo_b, hi_b, -hi_b, -lo_b
        ea, eb = eb, ea
    obs_l = (two or (ea > W0 + 0.5)) and not truncated
    obs_w = (two or not obs_l) and not truncated
    L = float(np.clip(ea, *Lr)) if obs_l and ea >= Lr[0] else L0
    W = float(np.clip(eb, *Wr)) if obs_w and eb >= Wr[0] else W0

    def place(lo, hi, c, S, along_face):
        if hi - lo >= S:
            return (lo + hi) / 2
        if along_face and lo <= c <= hi:
            return (lo + hi) / 2
        return lo + S / 2 if c < (lo + hi) / 2 else hi - S / 2

    if two:
        ma = place(lo_a, hi_a, ca, L, False)
        mb = place(lo_b, hi_b, cb, W, False)
    elif ea >= eb:                     # side face: along a, the face itself; across, the face is the near side
        ma = place(lo_a, hi_a, ca, L, True)
        f = np.median(pb)
        mb = f + W / 2 if cb < f else f - W / 2
    else:                              # end face: across (b) the face; along a it is the near end
        mb = place(lo_b, hi_b, cb, W, True)
        f = np.median(pa)
        ma = f + L / 2 if ca < f else f - L / 2
    centre = c0 + ma * ax + mb * bx
    yaw = (np.arctan2(ax[1], ax[0]) + np.pi / 2) % np.pi - np.pi / 2
    return centre, float(yaw), L, W, 2 if two else 1, (bool(obs_l), bool(obs_w))


# ---------------------------------------------------------------------------------------------- detection


def imread(path):
    import cv2
    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED)


class Rays:
    """Per camera and depth-grid shape: camera point per unit z-depth for every grid pixel (NaN = unusable)."""

    def __init__(self, cam, h, w, min_rz=0.25):
        jj, ii = np.meshgrid(np.arange(w), np.arange(h))
        uv = np.stack(((jj + 0.5) * cam.width / w, (ii + 0.5) * cam.height / h), -1)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = cam.unproject(uv)
            ok = np.all(np.isfinite(r), -1) & (r[..., 2] >= min_rz) & cam.mask_at(uv)
            self.f = np.where(ok[..., None], r / r[..., 2:3], np.nan).astype(np.float32)
        self.ok = ok
        # pixels next to the image edge or the calibration mask: an instance touching them is cut off
        import cv2
        b = cv2.dilate((~ok).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        b[[0, 1, -2, -1], :] = True
        b[:, [0, 1, -2, -1]] = True
        self.border = b


def colour_name(rgb):
    if rgb is None:
        return "grey"
    r, g, b = [float(v) / 255 for v in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    s = (mx - mn) / max(mx, 1e-6)
    if s < 0.25 or mx < 0.18:
        return "white" if mx > 0.72 else "silver" if mx > 0.52 else "grey" if mx > 0.28 else "black"
    import colorsys
    h = colorsys.rgb_to_hsv(r, g, b)[0] * 360
    return ("red" if h < 15 or h >= 330 else "orange" if h < 40 else "yellow" if h < 70 else "green" if h < 170
            else "blue" if h < 260 else "burgundy")


def instances(z, sem, dyn, dyn_json, edge_ratio=0.12, min_area=30):
    """(mask slice, mask bool, class, score) per instance on the depth grid."""
    import cv2
    from scipy import ndimage
    out = []
    covered = np.zeros(z.shape, bool)
    if dyn is not None and dyn_json:
        sl = ndimage.find_objects(dyn.astype(np.int32))
        for e in dyn_json:
            cls = NAME_CLASS.get(str(e.get("class", "")).lower()) or ID_CLASS.get(e.get("label"))
            i = int(e["id"])
            if cls is None or i < 1 or i > len(sl) or sl[i - 1] is None:
                continue
            s = sl[i - 1]
            m = dyn[s] == i
            covered[s] |= m
            if m.sum() >= min_area:
                out.append((s, m, cls, float(e.get("score", 1.0))))
    if sem is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            lz = np.where(z > 0, np.log(np.maximum(z, 1e-3)), np.nan)
        cut = np.zeros(z.shape, bool)
        dx = np.abs(np.diff(lz, axis=1)) > np.log1p(edge_ratio)
        dy = np.abs(np.diff(lz, axis=0)) > np.log1p(edge_ratio)
        cut[:, 1:] |= dx
        cut[:, :-1] |= dx
        cut[1:] |= dy
        cut[:-1] |= dy
        mov = (sem >= 11) & (sem <= 18) & ~covered
        groups = {"vehicle": (13, 14, 15, 16), "bike": (12, 17, 18), "person": (11,)}
        for ids in groups.values():
            m = np.isin(sem, ids) & mov & ~cut
            if m.sum() < min_area:
                continue
            n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=4)
            for k in range(1, n):
                if st[k, 4] < min_area:
                    continue
                x, y, w, h = st[k, :4]
                s = (slice(y, y + h), slice(x, x + w))
                mk = lab[s] == k
                vals, cnt = np.unique(sem[s][mk], return_counts=True)
                out.append((s, mk, ID_CLASS[int(vals[np.argmax(cnt)])], 0.5))
    return out


GROUND_IDS = (0, 1, 9)   # road, sidewalk, terrain

_RFDETR = {}
COCO_CLASS = {3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}   # RF-DETR COCO category ids


def rfdetr_instances(root, cam, n, shape, a):
    """Instances for --detector rfdetr: RF-DETR-Seg (Apache-2.0; pip install rfdetr) masks on the keyframe photo,
    resized to the depth grid. Same tuple form as instances(). Only vehicles (car, bus, truck, motorcycle)."""
    import cv2
    if "m" not in _RFDETR:
        try:
            import rfdetr, torch
        except ImportError as e:
            raise SystemExit("--detector rfdetr needs `pip install rfdetr` (Apache-2.0 code and N/S/M/L + Seg weights)") from e
        dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        _RFDETR["m"] = getattr(rfdetr, "RFDETRSeg" + a.rfdetr_size.capitalize())(device=dev)
    from PIL import Image
    im = cv2.imread(str(root / "data/drive/frames" / cam / f"{n:06d}.jpg"))
    if im is None:
        return []
    h, w = shape
    out = []
    if getattr(a, "rfdetr_tile", 0):   # V11: whole frame at 1448 px + native tiles, merged by NMS (pipeline/lite/native.py)
        from pipeline.lite import native
        for d in native.rfdetr_detect(_RFDETR["m"], im, conf=a.det_conf, width=1448, tile=a.rfdetr_tile, masks=True):
            m = native.det_mask_full(d, im.shape[:2], (h, w))
            if m is None:
                continue
            ys, xs = np.nonzero(m)
            if len(xs) < a.min_area:
                continue
            sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
            out.append((sl, m[sl], d["cls"], d["conf"]))
        return out
    im = cv2.resize(im, (1448, int(im.shape[0] * 1448 / im.shape[1])), interpolation=cv2.INTER_AREA)
    d = _RFDETR["m"].predict(Image.fromarray(im[..., ::-1]), threshold=a.det_conf)
    for k in range(len(d)):
        cls = COCO_CLASS.get(int(d.class_id[k]))
        if cls is None or d.mask is None:
            continue
        m = cv2.resize(d.mask[k].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        ys, xs = np.nonzero(m)
        if len(xs) < a.min_area:
            continue
        s = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        out.append((s, m[s], cls, float(d.confidence[k])))
    return out


def contact_scale(z, sem, R, s, m, T, plane, rel_d, min_cols=5):
    """Range from where the object meets the ground. For every mask column whose lowest pixel sits on road,
    sidewalk or terrain (not cut off, not standing behind something), the ray through that pixel meets the
    ground plane at z-depth lam; the median of lam / depth there is a scale for the instance's depth. Returns
    (fused scale, relative error) weighting the two by their errors (depth: rel_d; contact: angular size of a
    pixel at the camera height, plus 4 % for bumpers and tyre shadows), or None."""
    h, w = z.shape
    rows = np.arange(m.shape[0])[:, None]
    has = m.any(0)
    if has.sum() < min_cols:
        return None
    rb = np.where(m, rows, -1).max(0)[has] + s[0].start
    cb = np.flatnonzero(has) + s[1].start
    ok = rb + 2 < h
    rb, cb = rb[ok], cb[ok]
    ok = np.isin(sem[rb + 2, cb], GROUND_IDS) & R.ok[rb, cb] & ~R.border[rb + 2, cb] & (z[rb, cb] > 0)
    if ok.sum() < min_cols:
        return None
    rb, cb = rb[ok], cb[ok]
    f = R.f[rb, cb].astype(np.float64)                 # camera point per unit z-depth
    d = f @ T[:3, :3].T
    n, p0 = plane
    hc = float((T[:3, 3] - p0) @ n)
    den = d @ n
    good = den < -1e-3
    if good.sum() < min_cols or hc <= 0.3:
        return None
    lam = -hc / den[good]
    ratio = lam / z[rb, cb][good]
    sgl = float(np.median(ratio))
    if not 0.5 < sgl < 2.0:
        return None
    ang = float(np.median(np.linalg.norm(R.f[np.minimum(rb[good] + 1, h - 1), cb[good]] - f[good], axis=1)
                          / np.linalg.norm(f[good], axis=1)))
    rng_c = float(np.median(lam * np.linalg.norm(f[good], axis=1)))
    rel_g = 1.5 * ang * rng_c / hc + 0.04
    wd, wg = 1 / rel_d ** 2, 1 / rel_g ** 2
    return float(np.exp(wg * np.log(sgl) / (wg + wd))), float(1 / np.sqrt(wg + wd))


def detect_view(root, cam, n, t, traj, rays_cache, a):
    """Detections of one keyframe view."""
    import cv2
    pd = root / "depth" / cam.name / f"{n:06d}.npy"
    if not pd.exists():
        return [], "no_depth"
    z = np.load(pd).astype(np.float32)
    ps = root / "masks/semantic" / cam.name / f"{n:06d}.png"
    pdy = root / "masks/dyn" / cam.name / f"{n:06d}.png"
    pj = pdy.with_suffix(".json")
    sem = imread(ps) if ps.exists() else None
    dyn = imread(pdy) if pdy.exists() else None
    dj = json.loads(pj.read_text()) if pj.exists() else None
    if sem is None and dj is None and a.detector == "mask":
        return [], "no_masks"
    h, w = z.shape
    key = (cam.name, h, w)
    if key not in rays_cache:
        rays_cache[key] = Rays(cam, h, w)
    R = rays_cache[key]
    T = crig.T_world_cam(cam, t, None, traj)
    plane = _plane(traj, t)
    Te = traj.T_world_ego(t)
    cam_xy = T[:2, 3]
    ego_yaw = float(np.arctan2(Te[1, 0], Te[0, 0]))
    border = R.border
    img = None
    out = []
    insts = (rfdetr_instances(root, cam.name, n, z.shape, a) if a.detector == "rfdetr"
             else instances(z, sem, dyn, dj, a.edge_ratio, a.min_area))
    for s, m, cls, score in insts:
        (L0, W0, H0), (_, _, Hr) = PRIOR[cls]
        me = m
        if m.sum() >= 80:
            me = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            if me.sum() < a.min_area // 2:
                me = m
        zz = z[s][me]
        ff = R.f[s][me]
        ok = (zz > 0.5) & (zz < a.max_depth) & np.isfinite(ff[:, 0])
        if ok.sum() < a.min_points:
            continue
        zz, ff = zz[ok], ff[ok]
        zq = np.quantile(zz, 0.25)
        keep = (zz > zq - 1.0) & (zz < zq + L0 + 1.0)
        zz, ff = zz[keep], ff[keep]
        rel = a.depth_sigma
        if a.contact and sem is not None:
            sc = contact_scale(z, sem, R, s, m, T, plane, a.depth_sigma)
            if sc is not None:
                zz = zz * sc[0]
                rel = sc[1]
        P = (ff * zz[:, None]) @ T[:3, :3].T + T[:3, 3]
        hgt = (P - plane[1]) @ plane[0]
        keep = (hgt > 0.15) & (hgt < Hr[1] + 0.6)
        if keep.sum() < a.min_points:
            continue
        P, hgt = P[keep], hgt[keep]
        rng_m = float(np.median(np.linalg.norm(P[:, :2] - cam_xy, axis=1)))
        sig = 0.05 + rel * rng_m
        xy = P[:, :2]
        # a blob much longer than the class (a row of parked cars, a queue): split along its main axis
        parts = [np.arange(len(xy))]
        if cls != "person" and len(xy) >= 2 * a.min_points:
            c = xy - xy.mean(0)
            ev, evec = np.linalg.eigh(c.T @ c)
            u = c @ evec[:, 1]
            lo, hi = np.quantile(u, [0.02, 0.98])
            if hi - lo > 1.6 * L0 + 1.0:
                kparts = max(2, int(round((hi - lo) / (L0 + 1.0))))
                edges = np.linspace(lo, hi, kparts + 1)
                b = np.clip(np.searchsorted(edges, u) - 1, 0, kparts - 1)
                parts = [np.flatnonzero(b == i) for i in range(kparts)]
        trunc = bool((border[s] & m).any())
        for idx in parts:
            if len(idx) < a.min_points:
                continue
            ctr, yaw, L, W, faces, obs = fit_box(xy[idx], cam_xy, cls, sig, ego_yaw, trunc)
            ce = np.linalg.solve(Te, np.r_[ctr, ground_z(plane, *ctr), 1.0])[:3]
            if abs(ce[0]) < 3.2 and abs(ce[1]) < 1.4:      # the ego car itself (bonnet, reflections)
                continue
            H = float(np.clip(np.quantile(hgt[idx], 0.97) + 0.05, *Hr))
            rgb = None
            if a.colour:
                if img is None:
                    pj_ = root / "data/drive/frames" / cam.name / f"{n:06d}.jpg"
                    img = cv2.resize(imread(pj_), (w, h), interpolation=cv2.INTER_AREA) if pj_.exists() else False
                if img is not False:
                    px = img[s][me]
                    if len(px):
                        rgb = np.median(px[:, ::-1], 0).tolist()
            rr, cc = np.nonzero(m)
            out.append(dict(t=float(t), cam=cam.name, n=int(n), cls=cls, group=GROUP[cls], xy=ctr, yaw=yaw, L=L,
                            W=W, H=H, faces=faces, obs=obs, npts=int(len(idx)), range=rng_m, sigma=sig,
                            score=score, rgb=rgb, cam_xy=cam_xy.copy(), truncated=trunc,
                            bbox=[int(cc.min() + s[1].start), int(rr.min() + s[0].start),
                                  int(cc.max() + s[1].start), int(rr.max() + s[0].start)]))
    return out, "ok"


# ---------------------------------------------------------------------------------------------- per-time merge


def meas_cov(d):
    """Measurement covariance of a detection's BEV centre: larger along the line of sight; a box cut off by the
    image edge or one fitted without a shape (faces 0) is also uncertain along its own length."""
    v = d["xy"] - d["cam_xy"]
    u = v / max(np.linalg.norm(v), 1e-6)
    sr = d["sigma"] * 1.5 + 0.15          # along the ray: depth error plus box placement
    st = 0.15 + 0.01 * d["range"]
    R = sr * sr * np.outer(u, u) + st * st * (np.eye(2) - np.outer(u, u))
    if d.get("truncated") or d["faces"] == 0:
        e = np.array([np.cos(d["yaw"]), np.sin(d["yaw"])])
        R = R + (0.35 * d["L"]) ** 2 * np.outer(e, e) + 0.3 ** 2 * np.eye(2)
    return R


def same_object(o, d, frac=0.8):
    """Two boxes of one time step are one object when, in o's box frame, their centres are closer than `frac`
    of the summed half sizes (the boxes overlap well), with slack for the depth error along the rays."""
    c, s = np.cos(o["yaw"]), np.sin(o["yaw"])
    r = d["xy"] - o["xy"]
    da, db = abs(r[0] * c + r[1] * s), abs(-r[0] * s + r[1] * c)
    slack = 0.5 * (o["sigma"] + d["sigma"])
    return (da < frac * (o["L"] + d["L"]) / 2 + slack) and (db < frac * (o["W"] + d["W"]) / 2 + slack)


def merge_batch(dets):
    """Fuse duplicates of one object seen by several cameras (or split in one view) at one time step."""
    dets = sorted(dets, key=lambda d: (-d["faces"], d["range"]))
    out = []
    for d in dets:
        d["R"] = meas_cov(d)
        best, bd = None, None
        for o in out:
            if o["group"] != d["group"]:
                continue
            if not same_object(o, d):
                continue
            dist = np.linalg.norm(o["xy"] - d["xy"])
            if bd is None or dist < bd:
                best, bd = o, dist
        if best is None:
            d["cams"] = {d["cam"]}
            d["members"] = [d]
            out.append(d)
            continue
        Ia, Ib = np.linalg.inv(best["R"]), np.linalg.inv(d["R"])
        C = np.linalg.inv(Ia + Ib)
        best["xy"] = C @ (Ia @ best["xy"] + Ib @ d["xy"])
        best["R"] = C
        best["npts"] += d["npts"]
        best["cams"].add(d["cam"])
        best["members"].append(d)
    return out


# ---------------------------------------------------------------------------------------------- tracking


def F_Q(dt, acc):
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    q = acc * acc
    G = np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]]) * q
    Q = np.zeros((4, 4))
    Q[np.ix_([0, 2], [0, 2])] = G
    Q[np.ix_([1, 3], [1, 3])] = G
    return F, Q


ACC = {"vehicle": 3.0, "bike": 2.5, "person": 1.5}
V0 = {"vehicle": 5.0, "bike": 4.0, "person": 2.0}
H2 = np.eye(2, 4)


class Track:
    def __init__(self, tid, d):
        self.id = tid
        self.group = d["group"]
        self.x = np.r_[d["xy"], 0.0, 0.0]
        self.P = np.diag([*np.diag(d["R"]), V0[self.group] ** 2, V0[self.group] ** 2])
        self.P[:2, :2] = d["R"]
        self.t = d["t"]
        self.dets = [d]
        self.hits = 1
        self.confirmed = False

    def predict(self, t):
        F, Q = F_Q(t - self.t, ACC[self.group])
        return F @ self.x, F @ self.P @ F.T + Q

    def update(self, d):
        x, P = self.predict(d["t"])
        S = H2 @ P @ H2.T + d["R"]
        K = P @ H2.T @ np.linalg.inv(S)
        self.x = x + K @ (d["xy"] - H2 @ x)
        self.P = (np.eye(4) - K @ H2) @ P
        self.t = d["t"]
        self.dets.append(d)
        self.hits += 1

    def slow(self):
        return np.hypot(*self.x[2:]) < 1.0


def range_continuous(ra, rb, dt):
    """Range from the cameras may change by 5 m + 30 % (monocular depth noise) + 8 m/s x the gap: a coasting
    track whose prediction drifted must not pick up another vehicle on the same bearing 35 m nearer."""
    return abs(rb - ra) <= 5.0 + 0.3 * max(ra, rb) + 8.0 * max(dt, 0.0)


def track(batches, a):
    """Online multi-object tracking over the merged detections of each time step. Returns confirmed tracks."""
    from scipy.optimize import linear_sum_assignment
    live, done, nid = [], [], 0
    for t, dets in batches:
        cost = np.full((len(live), len(dets)), 1e6)
        for i, tr in enumerate(live):
            x, P = tr.predict(t)
            S_pos = P[:2, :2]
            for j, d in enumerate(dets):
                if d["group"] != tr.group:
                    continue
                r = d["xy"] - x[:2]
                if np.linalg.norm(r) > a.gate_m + 0.05 * d["range"]:
                    continue
                if not range_continuous(tr.dets[-1]["range"], d["range"], t - tr.t):
                    continue
                m2 = float(r @ np.linalg.solve(S_pos + d["R"], r))
                if m2 < a.gate_chi2:
                    cost[i, j] = m2
        used = set()
        if len(live) and len(dets):
            ri, ci = linear_sum_assignment(cost)
            for i, j in zip(ri, ci):
                if cost[i, j] < 1e6:
                    live[i].update(dets[j])
                    used.add(j)
        for j, d in enumerate(dets):
            if j not in used:
                nid += 1
                live.append(Track(nid, d))
        keep = []
        for tr in live:
            if tr.hits >= a.min_hits:
                tr.confirmed = True
            age = t - tr.t
            limit = (a.max_age_static if tr.slow() else a.max_age) if tr.confirmed else a.tentative_age
            # a young track (a few hits) has no velocity yet: its prediction spreads fast and, coasting for
            # seconds, it caught a different vehicle on the same bearing (a far car ahead, then the lorry 40 m
            # nearer); it ends sooner
            if tr.hits < 5:
                limit = min(limit, a.young_age)
            if age > limit:
                if tr.confirmed:
                    done.append(tr)
            else:
                keep.append(tr)
        live = keep
    done += [tr for tr in live if tr.confirmed]
    return done


# ---------------------------------------------------------------------------------------------- smoothing, export


def smooth(times, obs, group):
    """Kalman filter + RTS smoother over the time steps `times`; obs: {time index: (z, R)}."""
    n = len(times)
    i0 = min(obs)
    z0, R0 = obs[i0]
    x = np.r_[z0, 0, 0]
    P = np.zeros((4, 4))
    P[:2, :2] = R0
    P[2, 2] = P[3, 3] = V0[group] ** 2
    xs, Ps, xp, Pp, Fs = [None] * n, [None] * n, [None] * n, [None] * n, [None] * n
    for k in range(n):
        if k:
            F, Q = F_Q(times[k] - times[k - 1], ACC[group])
            x, P = F @ x, F @ P @ F.T + Q
            Fs[k] = F
        xp[k], Pp[k] = x, P
        if k and k in obs:
            z, R = obs[k]
            S = H2 @ P @ H2.T + R
            K = P @ H2.T @ np.linalg.inv(S)
            x = x + K @ (z - H2 @ x)
            P = (np.eye(4) - K @ H2) @ P
        xs[k], Ps[k] = x, P
    for k in range(n - 2, -1, -1):
        C = Ps[k] @ Fs[k + 1].T @ np.linalg.inv(Pp[k + 1])
        xs[k] = xs[k] + C @ (xs[k + 1] - xp[k + 1])
        Ps[k] = Ps[k] + C @ (Ps[k + 1] - Pp[k + 1]) @ C.T
    return np.array(xs)


def _overlap_dist(A, B, dt=0.3):
    """Median BEV distance and median squared Mahalanobis distance (both detections' covariances) between the
    detections of two tracks at (nearly) the same times; (None, None, 0) without any."""
    ta = np.array([d["t"] for d in A.dets])
    e, m2 = [], []
    for d in B.dets:
        k = int(np.argmin(np.abs(ta - d["t"])))
        if abs(ta[k] - d["t"]) <= dt:
            r = A.dets[k]["xy"] - d["xy"]
            e.append(np.linalg.norm(r))
            m2.append(float(r @ np.linalg.solve(A.dets[k]["R"] + d["R"], r)))
    return (float(np.median(e)), float(np.median(m2)), len(e)) if e else (None, None, 0)


def _motion(ds, t):
    """Where the object of detections `ds` would be at t: a weighted straight-line fit (their median position
    when that fit is slower than 0.5 m/s), robust to one bad measurement."""
    tt = np.array([d["t"] for d in ds])
    zz = np.array([d["xy"] for d in ds])
    ww = np.array([1 / np.trace(d["R"]) for d in ds])
    c = np.median(zz, 0)
    if len(ds) < 3 or np.ptp(tt) < 0.3:
        return c
    sw = np.sqrt(ww)[:, None]
    M = np.stack((tt - t, np.ones_like(tt)), 1) * sw
    v, p = np.linalg.lstsq(M, zz * sw, rcond=None)[0]
    return c if np.hypot(*v) < 0.5 else p


def _velocity(ds):
    """Weighted straight-line velocity of detections `ds` (None when too few or too short)."""
    tt = np.array([d["t"] for d in ds])
    if len(ds) < 3 or np.ptp(tt) < 0.3:
        return None
    zz = np.array([d["xy"] for d in ds])
    sw = np.sqrt(np.array([1 / np.trace(d["R"]) for d in ds]))[:, None]
    M = np.stack((tt - tt.mean(), np.ones_like(tt)), 1) * sw
    return np.linalg.lstsq(M, zz * sw, rcond=None)[0][0]


def opposed(A, B, window=2.0, vmin=3.0):
    """Both pieces clearly moving, in opposite directions (an oncoming car ahead and a follower behind)."""
    va = _velocity([d for d in A.dets if d["t"] >= A.dets[-1]["t"] - window])
    vb = _velocity([d for d in B.dets if d["t"] <= B.dets[0]["t"] + window])
    if va is None or vb is None or min(np.hypot(*va), np.hypot(*vb)) < vmin:
        return False
    return float(va @ vb) < 0


def stitch(tracks, a, window=2.0):
    """Join tracks of one group (a) where one ends and the other starts within --stitch-gap s, where the end of
    the first and the start of the second (straight-line fits over 2 s) meet, and (b) that run at the same time
    on top of each other (one object followed twice: median distance at common times below 1.5 m + 4 % of the
    range, or median Mahalanobis distance below 3)."""
    tracks = sorted(tracks, key=lambda tr: tr.dets[0]["t"])
    alive = [True] * len(tracks)
    for i, A in enumerate(tracks):
        if not alive[i]:
            continue
        again = True
        while again:
            again = False
            tA = A.dets[-1]["t"]
            endA = A.dets[-1]["xy"]
            for j in range(len(tracks)):
                B = tracks[j]
                if j == i or not alive[j] or B.group != A.group:
                    continue
                tB = B.dets[0]["t"]
                if tB > tA + a.stitch_gap or tB < A.dets[0]["t"]:
                    continue
                if np.linalg.norm(B.dets[0]["xy"] - endA) > 40 + 30 * max(tB - tA, 0):
                    continue
                join = False
                if opposed(A, B):
                    continue
                if tB > tA:
                    # range continuity: a far car 56 m ahead and the lorry 16 m ahead on the same bearing a
                    # second later are two vehicles (their straight-line fits are too noisy to tell)
                    ra, rb = A.dets[-1]["range"], B.dets[0]["range"]
                    if not range_continuous(ra, rb, tB - tA):
                        continue
                    pa = _motion([d for d in A.dets if d["t"] >= tA - window], tB)
                    pb = _motion([d for d in B.dets if d["t"] <= tB + window], tB)
                    rng_m = B.dets[0]["range"]
                    join = np.linalg.norm(pa - pb) < 1.5 + 0.06 * rng_m + 0.5 * (tB - tA)
                elif len(A.dets) >= len(B.dets):
                    md, m2, nc = _overlap_dist(A, B)
                    rng_m = np.median([d["range"] for d in B.dets])
                    join = md is not None and (md < 1.5 + 0.04 * rng_m or m2 < 9.0)
                if join:
                    A.dets = sorted(A.dets + B.dets, key=lambda d: d["t"])
                    alive[j] = False
                    again = True
                    break
    return [tr for tr, ok in zip(tracks, alive) if ok]


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def static_fit(dets):
    """Bearing-only fit of a standing object: the BEV point X closest to every detection's line of sight
    (camera -> box centre), weighted by the bearing noise (0.25 m + 1.5 % of the range, plus half the length
    for a cut-off box), with each detection's own position as a weak prior (its covariance x 9). Returns
    (X, chi2 per bearing, camera baseline in m) or None."""
    mem = [m for d in dets for m in d.get("members", [d])]
    if len(mem) < 4:
        return None
    A = np.zeros((2, 2))
    b = np.zeros(2)
    rows = []
    for m in mem:
        v = m["xy"] - m["cam_xy"]
        r = np.linalg.norm(v)
        if r < 1e-3:
            continue
        u = v / r
        nrm = np.array([-u[1], u[0]])
        sp = 0.25 + 0.015 * r + (0.5 * m["L"] if m.get("truncated") else 0.0)
        w = 1 / sp ** 2
        A += w * np.outer(nrm, nrm)
        b += w * nrm * (nrm @ m["cam_xy"])
        Ip = np.linalg.inv(m["R"] * 9)
        A += Ip
        b += Ip @ m["xy"]
        rows.append((m["cam_xy"], u, nrm, sp))
    if len(rows) < 4:
        return None
    X = np.linalg.solve(A, b)
    res = [((nrm @ (X - c)) / sp) ** 2 for c, u, nrm, sp in rows]
    behind = sum((X - c) @ u < 0 for c, u, nrm, sp in rows)
    cams = np.array([r[0] for r in rows])
    base = float(np.linalg.norm(cams.max(0) - cams.min(0)))
    chi2 = float(np.mean(res)) + (1e3 if behind > len(rows) // 10 else 0.0)
    # parallax: spread of the bearing directions (10-90 % range), the angle at which the lines of sight cross
    ang = np.array([np.arctan2(u[1], u[0]) for c, u, nrm, sp in rows])
    ang = np.unwrap(ang - ang[0])
    lo, hi = np.quantile(ang, [0.1, 0.9])
    # range consistency: the fitted point against the measured ranges (a vehicle overtaken slowly in the next
    # lane gives bearings that also cross, far beyond it: the bearing-only ambiguity of parallel motion)
    ratio = float(np.median([np.linalg.norm(X - m["cam_xy"]) / max(np.linalg.norm(m["xy"] - m["cam_xy"]), 1e-3)
                             for m in mem]))
    return X, chi2, base, float(hi - lo), ratio


class LaneDir:
    """Road direction at a BEV point: the axis of the lane lines within 8 m (maps/semantics/lanes.json, segments
    >= 0.8 m, doubled-angle mean weighted by length / distance), signed like the ego path's heading at its
    nearest point; else that heading. Vehicles drive and park along the road, so a heading that the box fits or
    a noisy velocity put across it is almost always wrong."""

    def __init__(self, traj, lanes_path=None, radius=8.0):
        from scipy.spatial import cKDTree
        P = traj.p[:, :2]
        keep = np.r_[True, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1)) > 0]
        # path samples every ~0.5 m (standing still adds nothing), with their headings
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        idx = np.unique(np.searchsorted(s, np.arange(0, s[-1] + 0.5, 0.5)).clip(0, len(P) - 1))
        idx = idx[keep[idx]] if len(idx) > 1 else idx
        self.path = P[idx]
        R = traj.R[idx]
        self.path_yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
        self.ptree = cKDTree(self.path)
        self.radius = radius
        self.seg = None
        if lanes_path is not None and Path(lanes_path).exists():
            mids, ang, ln = [], [], []
            for line in json.loads(Path(lanes_path).read_text()).get("lines", []):
                if line.get("kind") in ("stop_line", "crosswalk"):
                    continue
                p = np.asarray(line["points"], float)[:, :2]
                if len(p) < 2:
                    continue
                d = np.diff(p, axis=0)
                L = np.linalg.norm(d, axis=1)
                ok = L >= 0.8
                mids.append(((p[:-1] + p[1:]) / 2)[ok])
                ang.append(np.arctan2(d[ok, 1], d[ok, 0]))
                ln.append(L[ok])
            if mids and sum(len(m) for m in mids):
                self.seg = (np.concatenate(mids), np.concatenate(ang), np.concatenate(ln))
                self.stree = cKDTree(self.seg[0])

    def at(self, xy):
        """(signed road heading, source) at BEV point(s) xy (2,) -> float."""
        xy = np.asarray(xy, float)
        _, k = self.ptree.query(xy)
        yp = float(self.path_yaw[k])
        if self.seg is not None:
            ids = self.stree.query_ball_point(xy, self.radius)
            if len(ids) >= 2:
                mid, ang, ln = (v[ids] for v in self.seg)
                w = ln / (1.0 + np.linalg.norm(mid - xy, axis=1))
                ax = 0.5 * np.arctan2((w * np.sin(2 * ang)).sum(), (w * np.cos(2 * ang)).sum())
                # a lane axis is trusted when it is not across the ego path's direction by > 35 deg (a cross
                # street's lines are only used where the path itself turns into it)
                ax = ax + np.pi * np.round((yp - ax) / np.pi)
                if abs(wrap(ax - yp)) < np.radians(35):
                    return float(wrap(ax)), "lanes"
        return yp, "path"


def _yaw_from_road(X, speed, mem, lane, a, rng):
    """Heading per time step. Road direction (LaneDir) by default; moving: its sign from the travel direction,
    and the travel direction itself only where the vehicle is clearly turning (deviates from the road by more
    than --turn-deg for >= 1 s at > 3 m/s within 25 m, where the velocity is not depth noise); standing: the box fits when close views gave a confident shape
    (>= 3 boxes with visible faces within 15 m) and it is angled to the road (angled parking), else the road."""
    n = len(X)
    road = np.array([lane.at(X[k, :2])[0] for k in range(n)])
    yv = np.arctan2(X[:, 3], X[:, 2])
    mv = speed > a.yaw_speed
    yaw = road.copy()
    if mv.any():
        idx = np.flatnonzero(mv)
        for k in range(n):
            j = k if mv[k] else idx[np.argmin(np.abs(idx - k))]
            if abs(wrap(yv[j] - road[k])) > np.pi / 2:
                yaw[k] = wrap(road[k] + np.pi)       # oncoming / reversing along the road
        dev = np.abs(wrap(yv - yaw))
        turn = mv & (speed > 3.0) & (dev > np.radians(a.turn_deg)) & (rng < 25.0)
        # sustained (>= ~1 s of time steps) runs only
        if turn.any():
            k = 0
            while k < n:
                if turn[k]:
                    e = k
                    while e + 1 < n and turn[e + 1]:
                        e += 1
                    if e - k + 1 >= 8:
                        yaw[k:e + 1] = yv[k:e + 1]
                    k = e + 1
                else:
                    k += 1
        return wrap(yaw), "road+turn" if turn.any() else "road"
    conf = [m for m in mem if m["faces"] > 0 and m["range"] < 15.0]
    if len(conf) >= 3:
        yb = np.array([m["yaw"] for m in conf])
        wb = np.array([m["npts"] * m["faces"] for m in conf], float)
        ybox = 0.5 * np.arctan2((wb * np.sin(2 * yb)).sum(), (wb * np.cos(2 * yb)).sum())
        r0 = float(np.median(road))
        d = (wrap(ybox - r0) + np.pi / 2) % np.pi - np.pi / 2
        if np.radians(25) < abs(d) < np.radians(70):          # angled parking bay
            return wrap(road + d), "box"
    return wrap(road), "road"


def finish(tr, ticks, traj, a, lane=None):
    """Smoothed, exportable record of one track."""
    obs = {}
    for d in tr.dets:
        k = int(np.searchsorted(ticks, d["t"]))
        k = min(k, len(ticks) - 1)
        if k in obs:                       # two on one step (joined duplicate tracks): fuse them
            Ia, Ib = np.linalg.inv(obs[k][1]), np.linalg.inv(d["R"])
            C = np.linalg.inv(Ia + Ib)
            obs[k] = (C @ (Ia @ obs[k][0] + Ib @ d["xy"]), C)
        else:
            obs[k] = (d["xy"], d["R"])
    k0, k1 = min(obs), max(obs)
    times = ticks[k0:k1 + 1]
    o = {k - k0: v for k, v in obs.items()}
    X = smooth(times, o, tr.group)
    state = np.array([0 if k in o else 1 for k in range(len(times))], np.uint8)
    # class: votes weighted by points; size: median of the observed dimensions
    votes = {}
    for d in tr.dets:
        for m in d["members"]:
            votes[m["cls"]] = votes.get(m["cls"], 0) + m["npts"]
    cls = max(votes, key=votes.get)
    (L0, W0, H0), (Lr, Wr, Hr) = PRIOR[cls]
    mem = [m for d in tr.dets for m in d["members"] if m["cls"] == cls] or [m for d in tr.dets for m in d["members"]]
    Ls = [m["L"] for m in mem if m["obs"][0]]
    Ws = [m["W"] for m in mem if m["obs"][1]]
    L = float(np.clip(np.median(Ls), *Lr)) if len(Ls) >= 2 else L0
    W = float(np.clip(np.median(Ws), *Wr)) if len(Ws) >= 2 else W0
    H = float(np.clip(np.quantile([m["H"] for m in mem], 0.75), *Hr))
    # parked: the weighted straight-line fit of the observations moves < 0.5 m/s
    tt = np.array([d["t"] for d in tr.dets])
    zz = np.array([d["xy"] for d in tr.dets])
    ww = np.array([1 / np.trace(d["R"]) for d in tr.dets])
    speed = np.hypot(X[:, 2], X[:, 3])
    if np.ptp(tt) > 0.3:
        A = np.stack((tt - tt.mean(), np.ones_like(tt)), 1) * np.sqrt(ww)[:, None]
        v_fit = np.linalg.lstsq(A, zz * np.sqrt(ww)[:, None], rcond=None)[0][0]
        vfit = float(np.hypot(*v_fit))
    else:
        vfit = 0.0
    # ... and its observations stay within their own noise of one spot (a car that waits, then leaves, is not)
    c = (zz * ww[:, None]).sum(0) / ww.sum()
    spread = float(np.quantile(np.linalg.norm(zz - c, axis=1), 0.8))
    parked = vfit < a.parked_speed and spread < 1.0 + 2 * float(np.median([d["sigma"] for d in tr.dets]))
    # with a baseline (the ego drove past), a standing object is better found from its bearings, which do not
    # depend on the depth scale: a depth that is 20 % short makes a parked car seem to drive at 20 % of the
    # ego's speed, its bearings still cross at one point
    st = static_fit(tr.dets)
    tri = None
    # ... but only when the bearings cross at an angle: a vehicle that stays straight ahead (or behind) is seen
    # along one line whether it stands or drives with the ego, so collinear bearings prove nothing
    if (st is not None and st[2] >= a.min_baseline and st[3] >= np.radians(a.min_parallax)
            and 1 / a.max_range_ratio < st[4] < a.max_range_ratio):
        parked = st[1] < a.static_chi2
        if parked:
            c, tri = st[0], dict(chi2=round(st[1], 2), baseline=round(st[2], 1),
                                 parallax_deg=round(float(np.degrees(st[3])), 1))
    if parked:
        X[:, 0], X[:, 1], X[:, 2:] = c[0], c[1], 0
        speed[:] = 0
    yaw_src = None
    if lane is not None:
        ego = traj.T_world_ego(times)[:, :2, 3]
        yaw, yaw_src = _yaw_from_road(X, speed, mem, lane, a, np.hypot(X[:, 0] - ego[:, 0], X[:, 1] - ego[:, 1]))
    else:
        yaw = _yaw_legacy(X, speed, mem, times, traj, a)
    return _record(tr, cls, L, W, H, X, speed, yaw, times, o, state, parked, vfit, tri, traj, yaw_src)


def _yaw_legacy(X, speed, mem, times, traj, a):
    """yaw: travel direction when moving > 2 m/s; else the box fits (mod pi, made continuous with the motion or,
    with no motion, with the ego heading). Boxes without visible faces (the prior laid along the ego heading)
    count a little, so a far-only track is not turned to yaw 0 (it was: arctan2(0, 0))."""
    yb = np.array([m["yaw"] for m in mem])
    wb = np.array([m["npts"] * (m["faces"] + 0.05) for m in mem], float)
    ybox = 0.5 * np.arctan2((wb * np.sin(2 * yb)).sum(), (wb * np.cos(2 * yb)).sum())
    yv = np.arctan2(X[:, 3], X[:, 2])
    mv = speed > a.yaw_speed
    yaw = np.empty(len(times))
    if mv.any():
        idx = np.flatnonzero(mv)
        for k in range(len(times)):
            if mv[k]:
                yaw[k] = yv[k]
            else:
                ref = yv[idx[np.argmin(np.abs(idx - k))]]
                yaw[k] = ybox + np.pi * np.round((ref - ybox) / np.pi)
    else:
        Te = traj.T_world_ego(times)
        eh = np.arctan2(Te[:, 1, 0], Te[:, 0, 0])
        ref = np.arctan2(np.sin(eh).mean(), np.cos(eh).mean())
        yaw[:] = ybox + np.pi * np.round((ref - ybox) / np.pi)
    return wrap(yaw)


def _record(tr, cls, L, W, H, X, speed, yaw, times, o, state, parked, vfit, tri, traj, yaw_src=None):
    z = np.array([ground_z(_plane(traj, t), x, y) for t, x, y in zip(times, X[:, 0], X[:, 1])])
    rgbs = [m["rgb"] for d in tr.dets for m in d["members"] if m["rgb"] is not None]
    colour = colour_name(np.median(rgbs, 0)) if rgbs else "grey"
    kind = cls
    if cls == "car":
        kind = "SUV" if H >= 1.62 else "sedan"
    name = f"{colour} {kind}" + (" parked" if parked else "")
    cams = sorted({c for d in tr.dets for c in d["cams"]})
    return dict(id=int(tr.id), cls=cls, name=name, colour=colour, size=[round(L, 2), round(W, 2), round(H, 2)],
                parked=bool(parked), n_obs=len(o), cams=cams, t_first=round(float(times[0]), 4),
                t_last=round(float(times[-1]), 4),
                fit_speed=round(vfit, 2), static_fit=tri, yaw_source=yaw_src,
                track=dict(t=[round(float(v), 4) for v in times], x=[round(float(v), 3) for v in X[:, 0]],
                           y=[round(float(v), 3) for v in X[:, 1]], z=[round(float(v), 3) for v in z],
                           yaw=[round(float(v), 4) for v in yaw], speed=[round(float(v), 2) for v in speed],
                           state=state.tolist()))


def merge_parked(objs, tracks, ticks, traj, a, lane=None):
    """One standing object followed in pieces (camera hand-overs, occlusions) becomes one track: parked tracks
    of one group whose positions lie within --merge-parked m of each other and that do not overlap in time by
    more than 1 s are joined and smoothed again."""
    by_id = {tr.id: tr for tr in tracks}
    parent = {o["id"]: o["id"] for o in objs}

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i
    ps = sorted([o for o in objs if o["parked"]], key=lambda o: -o["n_obs"])
    span = {o["id"]: (o["t_first"], o["t_last"]) for o in ps}
    for i, A in enumerate(ps):
        for B in ps[i + 1:]:
            if GROUP[A["cls"]] != GROUP[B["cls"]]:
                continue
            ra, rb = find(A["id"]), find(B["id"])
            if ra == rb:
                continue
            d = np.hypot(A["track"]["x"][0] - B["track"]["x"][0], A["track"]["y"][0] - B["track"]["y"][0])
            if d > a.merge_parked:
                continue
            (a0, a1), (b0, b1) = span[ra], span[rb]
            if min(a1, b1) - max(a0, b0) > 1.0:
                continue
            parent[rb] = ra
            span[ra] = (min(a0, b0), max(a1, b1))
    groups = {}
    for o in objs:
        groups.setdefault(find(o["id"]), []).append(o)
    out = []
    for r, os_ in groups.items():
        if len(os_) == 1:
            out.append(os_[0])
            continue
        tr = by_id[r]
        for o in os_:
            if o["id"] != r:
                tr.dets += by_id[o["id"]].dets
        tr.dets.sort(key=lambda d: d["t"])
        out.append(finish(tr, ticks, traj, a, lane))
    return out


def _sample(o, tt):
    tr = o["track"]
    return (np.interp(tt, tr["t"], tr["x"]), np.interp(tt, tr["t"], tr["y"]),
            np.interp(tt, tr["t"], np.unwrap(tr["yaw"])))


def merge_overlapping(objs, tracks, ticks, traj, a, lane=None):
    """One vehicle followed twice (cross-camera hand-overs with a biased depth, a mask and a semantic blob of
    one lorry, a far piece that restarted): tracks of one group whose boxes overlap in bird's-eye view (centres
    within 80 % of the summed half sizes, plus 0.5 m + 3 % of the range along the box and half that across) at
    >= --merge-overlap of their common time steps (>= 3) are joined and smoothed again; repeated until stable."""
    by_id = {tr.id: tr for tr in tracks}
    merged = 0
    while True:
        ps = sorted(objs, key=lambda o: -o["n_obs"])
        pair = None
        for i, A in enumerate(ps):
            for B in ps[i + 1:]:
                if GROUP[A["cls"]] != GROUP[B["cls"]]:
                    continue
                t0, t1 = max(A["t_first"], B["t_first"]), min(A["t_last"], B["t_last"])
                tt = ticks[(ticks >= t0) & (ticks <= t1)]
                if len(tt) < 3:
                    continue
                xa, ya, ywa = _sample(A, tt)
                xb, yb, _ = _sample(B, tt)
                c, s_ = np.cos(ywa), np.sin(ywa)
                rx, ry = xb - xa, yb - ya
                along, across = np.abs(rx * c + ry * s_), np.abs(-rx * s_ + ry * c)
                ego = traj.T_world_ego(tt)[:, :2, 3]
                rng_m = np.hypot(xa - ego[:, 0], ya - ego[:, 1])
                slack = 0.5 + 0.03 * rng_m
                ov = ((along < 0.4 * (A["size"][0] + B["size"][0]) + slack) &
                      (across < 0.4 * (A["size"][1] + B["size"][1]) + 0.5 * slack))
                if ov.mean() >= a.merge_overlap:
                    pair = (A, B)
                    break
            if pair:
                break
        if pair is None:
            return objs, merged
        A, B = pair
        tr = by_id[A["id"]]
        tr.dets = sorted(tr.dets + by_id[B["id"]].dets, key=lambda d: d["t"])
        new = finish(tr, ticks, traj, a, lane)
        objs = [o for o in objs if o["id"] not in (A["id"], B["id"])] + [new]
        merged += 1


def evidence(o, tr):
    """Distinct keyframe views (camera, time) and time steps with a detection."""
    views = {(m["cam"], round(m["t"], 3), m.get("n")) for d in tr.dets for m in d["members"]}
    return len(views), len({round(d["t"], 3) for d in tr.dets})


def mask_support(root, objs, rig, traj, views, a):
    """Phantom check by reprojection. For every vehicle track: at each keyframe view where its box is claimed
    visible (all 8 corners in front of the camera, centre within --support-range m, >= 60 % of the projected
    rectangle inside the image, >= 12 depth-grid pixels), the share of that rectangle covered by vehicle pixels
    (N1 classes 13-16 or any masks/dyn instance). A view supports the box when the share is >= 15 %.
    Returns {id: (claimed views, supporting views)}."""
    import cv2
    out = {o["id"]: [0, 0] for o in objs}
    if not objs:
        return out
    boxes = []
    for o in objs:
        L, W, H = o["size"]
        boxes.append((o, np.array([[sx * L / 2, sy * W / 2, sz * H] for sx in (-1, 1) for sy in (-1, 1)
                                   for sz in (0, 1)])))
    for t, c, n in views:
        live = [(o, cs) for o, cs in boxes if o["t_first"] - 0.05 <= t <= o["t_last"] + 0.05]
        if not live:
            continue
        ps = root / "masks/semantic" / c / f"{n:06d}.png"
        pdy = root / "masks/dyn" / c / f"{n:06d}.png"
        vm = None
        if ps.exists():
            sem = imread(ps)
            vm = (sem >= 13) & (sem <= 16)
        if pdy.exists():
            dy = imread(pdy) > 0
            vm = dy if vm is None else (vm | dy)
        if vm is None:
            continue
        cam = rig[c]
        h, w = vm.shape[:2]
        ii = cv2.integral(vm.astype(np.uint8))
        Tc = np.linalg.inv(crig.T_world_cam(cam, t, None, traj))
        for o, cs in live:
            tr = o["track"]
            x, y, z = (float(np.interp(t, tr["t"], tr[k])) for k in ("x", "y", "z"))
            yw = float(np.interp(t, tr["t"], np.unwrap(tr["yaw"])))
            cc, ss = np.cos(yw), np.sin(yw)
            Pw = np.c_[cs[:, 0] * cc - cs[:, 1] * ss + x, cs[:, 0] * ss + cs[:, 1] * cc + y, cs[:, 2] + z]
            Pc = Pw @ Tc[:3, :3].T + Tc[:3, 3]
            if (Pc[:, 2] < 1.0).any() or np.linalg.norm(Pc.mean(0)) > a.support_range:
                continue
            uv, ok = cam.project(Pc)
            if not np.all(ok):
                continue
            uv = uv * [w / cam.width, h / cam.height]
            x0, y0 = uv.min(0)
            x1, y1 = uv.max(0)
            full = max((x1 - x0) * (y1 - y0), 1e-6)
            cx0, cy0, cx1, cy1 = (int(np.clip(v, 0, m)) for v, m in ((x0, w), (y0, h), (x1, w), (y1, h)))
            area = (cx1 - cx0) * (cy1 - cy0)
            if area < 12 or area / full < 0.6:
                continue
            cov = (ii[cy1, cx1] - ii[cy0, cx1] - ii[cy1, cx0] + ii[cy0, cx0]) / area
            out[o["id"]][0] += 1
            out[o["id"]][1] += int(cov >= 0.15)
    return out


def viewer_objects(objs, all_classes=False):
    """objects.json for the viewer (viewer/src/scene/objects.ts): no splat `file`; the colour in `name` stops the
    viewer from fetching a scan for the paint, the class and height pick the clean model (render/vehicles.ts)."""
    out = []
    for o in objs:
        if not all_classes and o["cls"] not in VIEWER:
            continue
        tr = o["track"]
        out.append(dict(id=o["id"], name=o["name"], **{"class": o["cls"]}, size=o["size"], t_first=o["t_first"],
                        t_last=o["t_last"], track=dict(t=tr["t"], x=tr["x"], y=tr["y"], z=tr["z"], yaw=tr["yaw"],
                                                       state=tr["state"])))
    return dict(objects=out)


# ---------------------------------------------------------------------------------------------- evaluation


def evaluate(objs, truth, max_dist=3.0):
    """Score tracks against truth objects ({id, size, track:{t,x,y,yaw}}, the track sampled densely enough to be
    interpolated). Per truth: the track ids nearest it at every track sample of the truth's life (ID switches =
    changes of that id), median / max centre error, yaw error (mod pi when parked), size error."""
    res = []
    for g in truth:
        gt = g["track"]
        hits = []
        for o in objs:
            tr = o["track"]
            t = np.array(tr["t"])
            ok = (t >= gt["t"][0]) & (t <= gt["t"][-1])
            if not ok.any():
                continue
            gx = np.interp(t[ok], gt["t"], gt["x"])
            gy = np.interp(t[ok], gt["t"], gt["y"])
            gyaw = np.interp(t[ok], gt["t"], np.unwrap(gt["yaw"]))
            e = np.hypot(np.array(tr["x"])[ok] - gx, np.array(tr["y"])[ok] - gy)
            for k in np.flatnonzero(e < max_dist):
                dy = wrap(np.array(tr["yaw"])[ok][k] - gyaw[k])
                if g.get("parked"):
                    dy = (dy + np.pi / 2) % np.pi - np.pi / 2
                hits.append((t[ok][k], e[k], abs(dy), o["id"], np.array(o["size"]) - np.array(g["size"])))
        if not hits:
            res.append(dict(truth=g["id"], found=False))
            continue
        hits.sort(key=lambda h: (h[0], h[1]))
        best = {}
        for h in hits:
            if h[0] not in best:
                best[h[0]] = h
        seq = [best[k] for k in sorted(best)]
        ids = [h[3] for h in seq]
        sw = sum(1 for p, q in zip(ids, ids[1:]) if p != q)
        e = np.array([h[1] for h in seq])
        y = np.array([h[2] for h in seq])
        sz = np.array([h[4] for h in seq])
        res.append(dict(truth=g["id"], found=True, tracks=sorted(set(ids)), id_switches=sw,
                        covered_s=round(float(seq[-1][0] - seq[0][0]), 2),
                        pos_err_median=round(float(np.median(e)), 3), pos_err_p90=round(float(np.quantile(e, 0.9)), 3),
                        yaw_err_median_deg=round(float(np.degrees(np.median(y))), 1),
                        size_err=[round(float(v), 2) for v in np.median(sz, 0)]))
    matched = {i for r in res if r.get("found") for i in r["tracks"]}
    return dict(per_truth=res, tracks=len(objs), false_tracks=len([o for o in objs if o["id"] not in matched]))


# ---------------------------------------------------------------------------------------------- main


def list_views(root, cams, t0, t1):
    kf = json.loads((root / "depth/keyframes.json").read_text())
    out = []
    for c in cams:
        for e in kf["frames"].get(c, []):
            t = float(e["t"])
            if (t0 is None or t >= t0) and (t1 is None or t <= t1):
                out.append((t, c, int(e["n"])))
    out.sort()
    return out


def batch_views(views, window=0.08):
    groups, cur = [], []
    for v in views:
        if cur and v[0] - cur[0][0] > window:
            groups.append(cur)
            cur = []
        cur.append(v)
    if cur:
        groups.append(cur)
    return groups


def run(a):
    root = Path(a.root).resolve()
    rig = crig.load_rig(root / "calib/rig.json")
    traj = crig.Trajectory(root / "poses/ego.npz")
    cams = [c for c in (a.cams.split(",") if a.cams else rig) if c in rig]
    views = list_views(root, cams, a.t0, a.t1)
    t_start = time.perf_counter()
    rays, batches, counts = {}, [], dict(views=len(views), views_used=0, no_depth=0, no_masks=0, detections=0)
    for grp in batch_views(views):
        dets = []
        for t, c, n in grp:
            d, why = detect_view(root, rig[c], n, t, traj, rays, a)
            if why == "ok":
                counts["views_used"] += 1
            else:
                counts[why] += 1
            dets += d
        counts["detections"] += len(dets)
        tb = float(np.mean([g[0] for g in grp]))
        for d in dets:
            d["t"] = tb
        batches.append((tb, merge_batch(dets)))
    t_det = time.perf_counter() - t_start
    raw = track(batches, a)
    t_trk = time.perf_counter()
    tracks = stitch(raw, a)
    t_sti = time.perf_counter()
    ticks = np.array([b[0] for b in batches])
    lane = None
    if a.road_yaw:
        lp = Path(a.lanes) if a.lanes else root / "maps/semantics/lanes.json"
        lane = LaneDir(traj, lp if lp.exists() else None)
    objs = [finish(tr, ticks, traj, a, lane) for tr in tracks]
    objs = merge_parked(objs, tracks, ticks, traj, a, lane)
    counts["before_cleanup"] = len(objs)
    n_merged = 0
    if a.merge_overlap < 1.0:
        objs, n_merged = merge_overlapping(objs, tracks, ticks, traj, a, lane)
    by_id = {tr.id: tr for tr in tracks}
    keep, dropped = [], dict(evidence=0, phantom=0)
    for o in objs:
        nv, ns = evidence(o, by_id[o["id"]])
        o["n_views"] = nv
        if o["n_obs"] < max(a.min_hits, a.min_obs) or nv < a.min_dets or ns < 2:
            dropped["evidence"] += 1
            continue
        keep.append(o)
    objs = keep
    if a.phantom_check:
        sup = mask_support(root, [o for o in objs if o["cls"] in VIEWER], rig, traj, views, a)
        keep = []
        for o in objs:
            if o["id"] in sup:
                cl, ok = sup[o["id"]]
                o["support"] = [cl, ok]
                if cl >= 3 and ok < a.min_support * cl:
                    dropped["phantom"] += 1
                    continue
            keep.append(o)
        objs = keep
    counts.update(merged_overlap=n_merged, dropped=dropped)
    for i, o in enumerate(sorted(objs, key=lambda o: o["t_first"])):
        o["id"] = i + 1
    objs.sort(key=lambda o: o["id"])
    counts.update(tracks=len(objs), parked=sum(o["parked"] for o in objs),
                  by_class={c: sum(o["cls"] == c for o in objs) for c in PRIOR},
                  raw_tracks=len(raw), detect_s=round(t_det, 2),
                  track_s=round(t_trk - t_start - t_det, 2), stitch_s=round(t_sti - t_trk, 2),
                  total_s=round(time.perf_counter() - t_start, 2))
    params = {k: getattr(a, k) for k in ("max_depth", "min_points", "min_area", "edge_ratio", "depth_sigma",
                                         "gate_m", "gate_chi2", "min_hits", "max_age", "max_age_static",
                                         "stitch_gap", "parked_speed", "yaw_speed", "t0", "t1")}
    doc = dict(format="dashsplat-vehicles", version=1, params=params, counts=counts,
               objects=[{**{k: v for k, v in o.items() if k != "cls"}, "class": o["cls"]} for o in objs])
    if a.truth:
        doc["scores"] = evaluate(objs, json.loads(Path(a.truth).read_text())["objects"])
    out = Path(a.out) if a.out else root / "maps/semantics/vehicles.json"
    atomic_write_json(out, doc)
    if a.scene:
        scene = Path(a.scene)
        atomic_write_json(scene / "objects.json", viewer_objects(objs, a.all_classes))
        idx = scene / "rsb/index.json"      # the viewer only fetches objects.json when this flag is set
        if idx.exists():
            j = json.loads(idx.read_text())
            if not j.get("objects"):
                j["objects"] = True
                atomic_write_json(idx, j, indent=1)
    if a.preview:
        preview_bev(objs, traj, ticks, a.preview, a.preview_zoom)
    if a.overlay and a.overlay_frames:
        preview_overlay(root, doc["objects"], "front", [int(v) for v in a.overlay_frames.split(",")], a.overlay)
    return doc, batches


def preview_bev(objs, traj, ticks, path, zoom=None, radius=45.0):
    """Bird's-eye view of the tracks over the ego path: the whole window (left) and, right, the tracks alive in
    `zoom` = (t0, t1) (default: 3 s in the middle of the window) within `radius` m of the ego, with boxes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    Te = traj.T_world_ego(ticks)
    if zoom is None:
        tm = 0.5 * (ticks[0] + ticks[-1])
        zoom = (tm - 1.5, tm + 1.5)
    fig, axs = plt.subplots(1, 2, figsize=(14, 7), dpi=72)
    cmap = plt.get_cmap("tab20")

    def box(ax, x, y, yw, L, W, c, fill):
        cc, ss = np.cos(yw), np.sin(yw)
        corners = np.array([[L / 2, W / 2], [L / 2, -W / 2], [-L / 2, -W / 2], [-L / 2, W / 2]])
        pts = corners @ np.array([[cc, ss], [-ss, cc]]) + [x, y]
        ax.add_patch(Polygon(pts, closed=True, fill=fill, fc=(*c[:3], 0.35), ec=c, lw=1))
        ax.plot([x, x + 0.6 * L * cc], [y, y + 0.6 * L * ss], "-", color=c, lw=0.8)

    ax = axs[0]
    ax.plot(Te[:, 0, 3], Te[:, 1, 3], "k-", lw=2, label="ego path")
    for o in objs:
        tr = o["track"]
        c = cmap(o["id"] % 20)
        x, y = np.array(tr["x"]), np.array(tr["y"])
        if o["parked"]:
            ax.plot(x[:1], y[:1], "s", color=c, ms=3)
        else:
            ax.plot(x, y, "-", color=c, lw=1)
    ax.set_aspect("equal")
    ax.set_title(f"{len(objs)} tracks, {sum(o['parked'] for o in objs)} parked (squares); "
                 f"t {ticks[0]:.0f}-{ticks[-1]:.0f} s", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    ax = axs[1]
    k = (ticks >= zoom[0]) & (ticks <= zoom[1])
    E = Te[k][:, :3, 3]
    ctr = E.mean(0) if len(E) else Te[len(Te) // 2, :3, 3]
    ax.plot(E[:, 0], E[:, 1], "k-", lw=4)
    if len(E):
        box(ax, E[-1, 0], E[-1, 1], float(np.arctan2(Te[k][-1, 1, 0], Te[k][-1, 0, 0])), 4.7, 1.9, (0, 0, 0, 1), True)
    n = 0
    for o in objs:
        tr = o["track"]
        t = np.array(tr["t"])
        m = (t >= zoom[0]) & (t <= zoom[1])
        if not m.any():
            continue
        x, y, yw, st = (np.array(tr[q])[m] for q in ("x", "y", "yaw", "state"))
        if np.hypot(x[-1] - ctr[0], y[-1] - ctr[1]) > radius * 1.2:
            continue
        n += 1
        c = cmap(o["id"] % 20)
        ax.plot(x, y, "-", color=c, lw=1.2)
        ax.plot(x[st == 0], y[st == 0], ".", color=c, ms=3)
        box(ax, x[-1], y[-1], yw[-1], o["size"][0], o["size"][1], c, o["parked"])
        sp = np.array(tr["speed"])[m][-1]
        ax.annotate(f'{o["id"]} {o["class"] if "class" in o else o["cls"]} {sp:.0f}', (x[-1], y[-1]), fontsize=6,
                    color=c)
    ax.set_xlim(ctr[0] - radius, ctr[0] + radius)
    ax.set_ylim(ctr[1] - radius, ctr[1] + radius)
    ax.set_aspect("equal")
    ax.set_title(f"{n} tracks in {zoom[0]:.1f}-{zoom[1]:.1f} s (boxes at the end, filled = parked, "
                 f"label = id class m/s; black = ego)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def preview_overlay(root, objs, cam_name, ns, path, scale=0.5):
    """Front keyframes with the tracks' 3D boxes projected (green observed, orange coasted)."""
    import cv2
    root = Path(root)
    rig = crig.load_rig(root / "calib/rig.json")
    traj = crig.Trajectory(root / "poses/ego.npz")
    cam = rig[cam_name]
    frames = json.loads((root / "depth/keyframes.json").read_text())["frames"][cam_name]
    kf = {int(e["n"]): float(e["t"]) for e in frames}
    tiles = []
    for n in ns:
        t = kf[n]
        img = imread(root / "data/drive/frames" / cam_name / f"{n:06d}.jpg")
        sx, sy = img.shape[1] / cam.width, img.shape[0] / cam.height
        T = np.linalg.inv(crig.T_world_cam(cam, t, None, traj))
        for o in objs:
            tr = o["track"]
            if not tr["t"][0] - 0.05 <= t <= tr["t"][-1] + 0.05:
                continue
            x, y, z, yw = (np.interp(t, tr["t"], tr[k]) for k in ("x", "y", "z", "yaw"))
            yw = float(np.interp(t, tr["t"], np.unwrap(tr["yaw"])))
            stt = np.interp(t, tr["t"], tr["state"])
            L, W, H = o["size"]
            cc, ss = np.cos(yw), np.sin(yw)
            cs = np.array([[sx_ * L / 2, sy_ * W / 2, h] for h in (0, H) for sx_, sy_ in
                           ((1, 1), (1, -1), (-1, -1), (-1, 1))])
            Pw = cs[:, :2] @ np.array([[cc, ss], [-ss, cc]]) + [x, y]
            Pw = np.c_[Pw, z + cs[:, 2]]
            Pc = Pw @ T[:3, :3].T + T[:3, 3]
            if (Pc[:, 2] < 0.5).any():
                continue
            uv, ok = cam.project(Pc)
            uv = uv * [sx, sy]
            col = (60, 220, 60) if stt < 0.5 else (0, 160, 255)
            for i, j in EDGES:
                cv2.line(img, tuple(int(v) for v in uv[i]), tuple(int(v) for v in uv[j]), col,
                         max(2, int(3 * sx)), cv2.LINE_AA)
            # front face marked
            cv2.line(img, tuple(int(v) for v in uv[0]), tuple(int(v) for v in uv[5]), col, max(1, int(2 * sx)))
            top = uv[4:].min(0)
            cv2.putText(img, f'{o["id"]} {o["name"]} {np.interp(t, tr["t"], tr["speed"]):.1f}m/s',
                        (int(top[0]), int(top[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * sx, col,
                        max(2, int(2 * sx)), cv2.LINE_AA)
        cv2.putText(img, f"{cam_name} n={n} t={t:.2f}s", (20, int(60 * sy)), cv2.FONT_HERSHEY_SIMPLEX, 1.5 * sx,
                    (255, 255, 255), max(2, int(3 * sx)), cv2.LINE_AA)
        tiles.append(cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
    w = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, 4, 0, w - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
    cv2.imwrite(str(path), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 80] if str(path).endswith(".jpg") else [])


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--scene", type=Path, default=None, help="viewer scene dir: writes <scene>/objects.json")
    ap.add_argument("--out", type=Path, default=None, help="default <root>/maps/semantics/vehicles.json")
    ap.add_argument("--cams", default=None, help="comma list (default: every camera in the rig)")
    ap.add_argument("--t0", type=float, default=None)
    ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--detector", choices=["mask", "rfdetr"], default="mask",
                    help="mask: instances from masks/dyn + semantic components (default); rfdetr: RF-DETR-Seg on the "
                         "photo (pip install rfdetr, Apache-2.0), see research/10")
    ap.add_argument("--rfdetr-size", choices=["nano", "small", "medium"], default="small")
    ap.add_argument("--rfdetr-tile", type=int, default=0, metavar="PX",
                    help="--detector rfdetr: also run native PX-sized tiles (V11: 1024 finds far vehicles the 1448 px "
                         "whole-frame pass misses; ~7x the detector time)")
    ap.add_argument("--det-conf", type=float, default=0.4, help="--detector rfdetr: score threshold")
    ap.add_argument("--max-depth", type=float, default=60.0, help="ignore points beyond this z-depth (m)")
    ap.add_argument("--min-points", type=int, default=12, help="lifted points an instance needs")
    ap.add_argument("--min-area", type=int, default=30, help="mask pixels (depth grid) an instance needs")
    ap.add_argument("--edge-ratio", type=float, default=0.12, help="depth jump that cuts semantic blobs")
    ap.add_argument("--depth-sigma", type=float, default=0.08, help="relative depth error, for the measurement noise")
    ap.add_argument("--gate-m", type=float, default=3.0, help="association gate: metres + 5 %% of the range")
    ap.add_argument("--gate-chi2", type=float, default=13.8)
    ap.add_argument("--min-hits", type=int, default=2, help="detections that confirm a track")
    ap.add_argument("--min-obs", type=int, default=5, help="time steps with a detection a kept track needs")
    ap.add_argument("--max-age", type=float, default=1.5, help="end a moving track after this long unseen (s)")
    ap.add_argument("--max-age-static", type=float, default=3.0, help="same for a standing one")
    ap.add_argument("--tentative-age", type=float, default=0.5)
    ap.add_argument("--young-age", type=float, default=0.7, help="end a track with < 5 hits after this long unseen (s)")
    ap.add_argument("--stitch-gap", type=float, default=4.0)
    ap.add_argument("--parked-speed", type=float, default=0.5)
    ap.add_argument("--yaw-speed", type=float, default=2.0)
    ap.add_argument("--min-baseline", type=float, default=3.0,
                    help="camera travel (m) needed to judge standing still from bearings")
    ap.add_argument("--static-chi2", type=float, default=2.0, help="bearing residual (per bearing) for standing")
    ap.add_argument("--merge-parked", type=float, default=2.5, help="join parked tracks closer than this (m)")
    ap.add_argument("--min-dets", type=int, default=4, help="distinct keyframe views a kept track needs")
    ap.add_argument("--min-parallax", type=float, default=6.0,
                    help="bearing spread (deg) before the bearing fit may call a track parked")
    ap.add_argument("--max-range-ratio", type=float, default=1.5,
                    help="parked by bearings only when the fitted point's range is within this factor of the measured")
    ap.add_argument("--merge-overlap", type=float, default=0.6,
                    help="join tracks whose boxes overlap at this share of common time steps (1 = off)")
    ap.add_argument("--no-road-yaw", dest="road_yaw", action="store_false",
                    help="old heading rule (velocity / box fits) instead of the road direction")
    ap.add_argument("--lanes", type=Path, default=None, help="default <root>/maps/semantics/lanes.json")
    ap.add_argument("--turn-deg", type=float, default=25.0, help="travel direction this far off the road = turning")
    ap.add_argument("--no-phantom-check", dest="phantom_check", action="store_false")
    ap.add_argument("--support-range", type=float, default=50.0, help="phantom check: views within this range (m)")
    ap.add_argument("--min-support", type=float, default=0.3,
                    help="phantom check: share of claimed views whose box covers vehicle pixels")
    ap.add_argument("--no-colour", dest="colour", action="store_false")
    ap.add_argument("--no-contact", dest="contact", action="store_false",
                    help="do not rescale an instance's depth by its ground contact")
    ap.add_argument("--all-classes", action="store_true", help="also export bikes and people to objects.json")
    ap.add_argument("--truth", type=Path, default=None, help="truth objects (objects.json form) to score against")
    ap.add_argument("--preview", type=Path, default=None, help="BEV plot of the tracks")
    ap.add_argument("--preview-zoom", type=float, nargs=2, default=None, metavar=("T0", "T1"),
                    help="time window of the zoomed BEV panel")
    ap.add_argument("--overlay", type=Path, default=None, help="front keyframes with the boxes projected")
    ap.add_argument("--overlay-frames", default=None, help="comma list of front keyframe numbers for --overlay")
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    doc, _ = run(a)
    print(json.dumps(doc["counts"]))
    if "scores" in doc:
        print(json.dumps(doc["scores"], indent=1))
    return doc


if __name__ == "__main__":
    main()
