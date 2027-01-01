"""MACGEN2 helpers shared by the Mac generative paths (mac.py chase clips, mac_eval.py held-out views, loop.py
DifixImprover): keep movers out of the reference photo, pick the reference by viewpoint, and propagate a fixer's
correction from key frames to the frames between them. numpy + OpenCV only (imported by both venvs).

Why: Difix-ref copies whatever the reference shows into the render's layout (MACGEN: a lorry in the chase clip, a
van and parked cars in loop probes; a solid lane line where the held-out photo has a dashed one, because the
reference was chosen by time and >= N m, not by how well it sees the same road).
"""
import cv2
import numpy as np

MOVERS = tuple(range(11, 19))   # Cityscapes train ids person..bicycle (masks/semantic is Vistas mapped onto these)
VEHICLES = (13, 14, 15, 16, 17, 18)


def vehicle_mask(sem=None, dyn=None, dilate=15, classes=MOVERS):
    """movers in a photo (masks/semantic classes 11-18 and masks/dyn), dilated by `dilate` px (shadows, wheels,
    the segmenter's soft edges)"""
    m = None
    if sem is not None:
        m = np.isin(sem, classes)
    if dyn is not None:
        m = dyn > 0 if m is None else (m | (dyn > 0))
    if m is None:
        raise ValueError("vehicle_mask needs sem or dyn")
    if dilate:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1))
        m = cv2.dilate(m.astype(np.uint8), k) > 0
    return m


def affine_match(src, dst, m):
    """per-channel gain/bias taking src's colours onto dst's over the pixels m (both uint8 or float 0-255)"""
    out = src.astype(np.float32).copy()
    if m.sum() < 200:
        return out
    for c in range(3):
        a, b = src[..., c][m].astype(np.float32), dst[..., c][m].astype(np.float32)
        sa = a.std() + 1e-3
        g = np.clip(b.std() / sa, 0.5, 2.0)
        out[..., c] = (out[..., c] - a.mean()) * g + b.mean()
    return out


def clean_ref(ref, veh, plate=None, feather=4.0):
    """the reference photo with its movers replaced: from `plate` (a vehicle-free render of the same camera,
    colour-matched to the photo around the movers) where it has content, else an OpenCV inpaint (Telea, at half
    size: a smooth fill gives the fixer nothing to copy). -> (uint8 image, fraction replaced)"""
    if not veh.any():
        return ref, 0.0
    ref = np.asarray(ref)
    H, W = veh.shape
    small = cv2.resize(ref, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    ms = cv2.resize(veh.astype(np.uint8), (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
    fill = cv2.resize(cv2.inpaint(small, ms, 6, cv2.INPAINT_TELEA), (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    if plate is not None:
        has = plate.max(-1) > 3 if plate.dtype == np.uint8 else plate.max(-1) > 0.01
        ring = cv2.dilate(veh.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
        ring &= ~veh & has
        p = affine_match(plate, ref, ring)
        fill = np.where(has[..., None], p, fill)
    a = cv2.GaussianBlur(veh.astype(np.float32), (0, 0), feather)
    a = np.maximum(a, veh.astype(np.float32))[..., None]
    out = ref.astype(np.float32) * (1 - a) + fill * a
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), float(veh.mean())


def surface_points(T, K, z, ok, n=1500, seed=0):
    """up to n world points of a rendered view (z-depth, 0/inf = none) on the pixels ok"""
    ys, xs = np.nonzero(ok & np.isfinite(z) & (z > 0.3))
    if len(ys) == 0:
        return np.zeros((0, 3))
    rng = np.random.default_rng(seed)
    k = rng.choice(len(ys), min(n, len(ys)), replace=False)
    ys, xs = ys[k], xs[k]
    zz = z[ys, xs].astype(np.float64)
    Xc = np.stack([(xs + 0.5 - K[0, 2]) / K[0, 0] * zz, (ys + 0.5 - K[1, 2]) / K[1, 1] * zz, zz], 1)
    return Xc @ np.asarray(T)[:3, :3].T + np.asarray(T)[:3, 3]


def pose_score(X, T_view, T_cand, K_cand, size, valid=None, veh=None, z_cand=None):
    """how well a candidate photo sees the view's surface points X (genfill views.py's rule): per point, seen inside
    the candidate (valid lens area, not on a mover, not occluded in the candidate's own render), from a similar
    direction (cos^4 of the angle between the two viewing rays) and distance (min/max ratio); mean over points"""
    if len(X) == 0:
        return 0.0
    W, H = size
    T_cand = np.asarray(T_cand)
    P = (X - T_cand[:3, 3]) @ T_cand[:3, :3]
    zc = P[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.floor(P[:, 0] / zc * K_cand[0, 0] + K_cand[0, 2]).astype(np.int64)
        v = np.floor(P[:, 1] / zc * K_cand[1, 1] + K_cand[1, 2]).astype(np.int64)
    ok = (zc > 0.3) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    uu, vv = np.clip(u, 0, W - 1), np.clip(v, 0, H - 1)
    if valid is not None:
        ok &= valid[vv, uu]
    if veh is not None:
        ok &= ~veh[vv, uu]
    if z_cand is not None:
        zr = z_cand[vv, uu].astype(np.float64)
        ok &= ~(np.isfinite(zr) & (zr > 0.3) & (zr < zc - np.maximum(0.5, 0.08 * zc)))
    a = X - np.asarray(T_view)[:3, 3]
    b = X - T_cand[:3, 3]
    da, db = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    cos = np.clip((a * b).sum(1) / np.maximum(da * db, 1e-6), 0, 1)
    ratio = np.minimum(da, db) / np.maximum(np.maximum(da, db), 1e-6)
    return float(np.mean(ok * cos ** 4 * ratio))


def blend_between(render, warps, wts):
    """an in-between frame from its key frames' corrections: warps = [(correction = key output - key render, moved
    onto this frame (H,W,3) float, validity (H,W) float 0-1)], wts = temporal weights (the nearer key frame counts
    more). Where no key frame sees the pixel (disocclusion, out of view) the raw render is kept. -> float image"""
    num = np.zeros(render.shape, np.float32)
    den = np.zeros(render.shape[:2], np.float32)
    seen = np.zeros(render.shape[:2], np.float32)
    for (D, m), w in zip(warps, wts):
        num += (w * m)[..., None] * D
        den += w * m
        seen = np.maximum(seen, m)
    corr = num / np.maximum(den, 1e-6)[..., None]
    return render.astype(np.float32) + corr * seen[..., None]
