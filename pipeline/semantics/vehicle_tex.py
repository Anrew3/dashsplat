#!/usr/bin/env python3
"""Photo textures for the tracked vehicles: each side of the box from the camera view that saw it best.

    python -m pipeline.semantics.vehicle_tex --root $RS --scene <scene dir> [--face-px 512] [--max-range 90] [--why]

Reads <scene>/objects.json (vehicles.py, vehicle_id.py), calib/rig.json, poses/ego.npz, depth/keyframes.json,
data/drive/frames/<cam>/<n>.jpg, depth/<cam>/<n>.npy (occlusion), masks/semantic + masks/dyn (vehicle pixels).
Writes <scene>/vehicles/<id>.webp (one atlas per vehicle: a 2 x 2 grid of square cells, rear | front over
left | right, each face stretched to its cell, RGBA, alpha = observed vehicle pixels) and adds to each textured
object in objects.json (older viewers ignore it):

    "texture": {"file": "vehicles/7.webp", "grid": [2, 2], "layout": ["rear", "front", "left", "right"],
                "faces": {"rear": {"observed": true, "predicted": false, "cam": "front", "t": 21.9, "cos": 0.98,
                                   "px": 212, "cover": 0.81}, "front": null, ...},
                "paint": "#d9dcdc", "size": [L, W, H]}

Faces are in the vehicle frame (x forward, y left, z up, origin on the ground under the box centre); each face
texture is seen from outside, left to right, top row = roof edge:
    rear  (-x): left edge at +y          front (+x): left edge at -y
    left  (+y): left edge at +x (front)  right (-y): left edge at -x (rear)

1. Candidates: every keyframe view (all cameras) within the track's life where the track was observed (state 0),
   the box is in front of the camera within --max-range m (V14: 90, was 40; the face-size gate decides), and a face is turned to the camera (cosine between its
   outward normal and the direction to the camera >= --min-cos; 0.3 for the long sides, which the cameras
   mostly see at a grazing angle). Score = projected face area x cosine.
2. The best --top candidates per face are rectified (homography of the face's four corners) and scored again with
   their sharpness (Laplacian variance, capped) and coverage: the share of the face whose pixel is a vehicle pixel
   (N1 classes 13-16 or a masks/dyn instance) and is not hidden by something nearer (depth < face depth -
   max(1.5 m, 15 %)). Coverage is the face's alpha (feathered), so road and sky around a car body are left out.
3. The window rectified is the face plus 20 % at both ends and above (boxes are often a little off); it is cropped
   to the covered rectangle (the photo of the real body then fills the model's face), else to the face itself.
4. A side never seen takes the other side mirrored (flagged predicted); front and rear are never invented. The
   rest is the paint colour: the median of the observed side faces (rear when no side), highlights and shadows
   dropped, in "paint".
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common import rig as crig  # noqa: E402
from pipeline.semantics.common import atomic_write_json  # noqa: E402

FACES = ("rear", "front", "left", "right")


def face_frames(L, W, H):
    """Per face: (origin = bottom-left seen from outside, U axis (to the right), V axis (up), outward normal),
    all in the vehicle frame."""
    z = np.array([0, 0, H], float)
    return {
        "rear": (np.array([-L / 2, W / 2, 0]), np.array([0, -W, 0.]), z, np.array([-1., 0, 0])),
        "front": (np.array([L / 2, -W / 2, 0]), np.array([0, W, 0.]), z, np.array([1., 0, 0])),
        "left": (np.array([L / 2, W / 2, 0]), np.array([-L, 0, 0.]), z, np.array([0, 1., 0])),
        "right": (np.array([-L / 2, -W / 2, 0]), np.array([L, 0, 0.]), z, np.array([0, -1., 0])),
    }


def pose_at(o, t):
    tr = o["track"]
    x, y, z = (float(np.interp(t, tr["t"], tr[k])) for k in ("x", "y", "z"))
    yaw = float(np.interp(t, tr["t"], np.unwrap(tr["yaw"])))
    st = float(np.interp(t, tr["t"], tr.get("state", [0] * len(tr["t"]))))
    return x, y, z, yaw, st


def to_world(P, x, y, z, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    P = np.atleast_2d(P)
    return np.c_[P[:, 0] * c - P[:, 1] * s + x, P[:, 0] * s + P[:, 1] * c + y, P[:, 2] + z]


def imread(p, flags=cv2.IMREAD_UNCHANGED):
    return cv2.imread(str(p), flags)


class Views:
    """Keyframe photos, vehicle masks and depth, cached a few at a time."""

    def __init__(self, root):
        self.root = root
        self.cache = {}

    def get(self, cam, n):
        k = (cam, n)
        if k not in self.cache:
            if len(self.cache) > 12:
                self.cache.pop(next(iter(self.cache)))
            r = self.root
            img = imread(r / "data/drive/frames" / cam / f"{n:06d}.jpg", cv2.IMREAD_COLOR)
            vm = None
            ps, pd = r / "masks/semantic" / cam / f"{n:06d}.png", r / "masks/dyn" / cam / f"{n:06d}.png"
            if ps.exists():
                s = imread(ps)
                vm = (s >= 13) & (s <= 16)
            if pd.exists():
                d = imread(pd) > 0
                vm = d if vm is None else (vm | d)
            lp = r / "masks/lens" / cam / f"{n:06d}.png"   # V14: raindrops / dirt are not the vehicle's paint
            if vm is not None and lp.exists():
                lb = imread(lp) > 0
                if lb.shape == vm.shape:
                    vm = vm & ~lb
            pz = r / "depth" / cam / f"{n:06d}.npy"
            z = np.load(pz).astype(np.float32) if pz.exists() else None
            self.cache[k] = (img, vm, z)
        return self.cache[k]


def rectify(view, cam, Tcw, Pw_face, out_w, out_h, img_scale, others=()):
    """Warp the face (world corners: o, o+U, o+U+V, o+V) to an out_w x out_h texture (row 0 = top), plus its
    coverage alpha (vehicle pixel and not occluded) sampled on the face's own 3D grid."""
    img, vm, z = view
    Pc = Pw_face @ Tcw[:3, :3].T + Tcw[:3, 3]
    uv, _ = cam.project(Pc)          # (the window may run past the calibration mask: only the geometry counts)
    if (Pc[:, 2] < 0.5).any() or not np.isfinite(uv).all():
        return None
    src = (uv * img_scale).astype(np.float32)
    dst = np.float32([[0, out_h], [out_w, out_h], [out_w, 0], [0, 0]])
    Hm = cv2.getPerspectiveTransform(src, dst)
    tex = cv2.warpPerspective(img, Hm, (out_w, out_h), flags=cv2.INTER_AREA if out_w < 200 else cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT)
    # coverage on a 48 x 48 grid of face points (bilinear over the face)
    g = 48
    a_, b_ = np.meshgrid((np.arange(g) + 0.5) / g, 1 - (np.arange(g) + 0.5) / g)
    o, U, V = Pw_face[0], Pw_face[1] - Pw_face[0], Pw_face[3] - Pw_face[0]
    P = o + a_.reshape(-1, 1) * U + b_.reshape(-1, 1) * V
    pc = P @ Tcw[:3, :3].T + Tcw[:3, 3]
    q, okq = cam.project(pc)
    alpha = np.zeros(g * g, np.float32)
    if len(others) and okq.any():
        # pixels that belong to another, camera-facing face of the same box (a lorry's blue back inside the
        # projection of its long side, when the box is a little off) are not this face's
        for Pq in others:
            poly = cam.project(Pq @ Tcw[:3, :3].T + Tcw[:3, 3])[0].astype(np.float32)
            if not np.isfinite(poly).all():
                continue
            hit = np.array([cv2.pointPolygonTest(poly.reshape(-1, 1, 2), (float(a), float(b)), False) > 0 for a, b in q])
            okq = okq & ~hit
    if vm is not None:
        h, w = vm.shape
        qi = np.floor(q * [w / cam.width, h / cam.height]).astype(int)
        inside = okq & (qi[:, 0] >= 0) & (qi[:, 1] >= 0) & (qi[:, 0] < w) & (qi[:, 1] < h)
        ii, jj = qi[inside, 1], qi[inside, 0]
        good = vm[ii, jj].astype(np.float32)
        if z is not None and z.shape == vm.shape:
            zz = z[ii, jj]
            zf = pc[inside, 2]
            occl = (zz > 0) & (zz < zf - np.maximum(1.5, 0.15 * zf))
            good *= ~occl
        alpha[inside] = good
    alpha = alpha.reshape(g, g)
    return tex, alpha, float(np.ptp(src[:, 0]) * np.ptp(src[:, 1]))


def sharpness(tex):
    g = cv2.cvtColor(tex, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_32F).var())


MU, MV = 0.2, 0.2      # the rectified window: the face plus 20 % at both ends and 20 % above


def expand(Pw):
    """Face corners (o, o+U, o+U+V, o+V) -> the window's corners."""
    o, U, V = Pw[0], Pw[1] - Pw[0], Pw[3] - Pw[0]
    o2, U2, V2 = o - MU * U, U * (1 + 2 * MU), V * (1 + MV)
    return np.array([o2, o2 + U2, o2 + U2 + V2, o2 + V2])


def inner_rect(w, h):
    """The face's own rectangle inside the window texture: x0, y0, x1, y1 (pixels, row 0 = top)."""
    return (int(round(w * MU / (1 + 2 * MU))), int(round(h * MV / (1 + MV))),
            int(round(w * (1 + MU) / (1 + 2 * MU))), h)


def crop_covered(tex, alpha_full, thr=0.5, min_keep=0.35):
    """Crop the window to the rows / columns where the vehicle covers >= 15 % of the line (the box is often
    a little off or the prior size: the real body then fills the model's face); the bottom stays at the ground.
    Falls back to the face's own rectangle when the covered part is under 35 % of it either way."""
    h, w = alpha_full.shape
    ix0, iy0, ix1, iy1 = inner_rect(w, h)
    cols = np.flatnonzero((alpha_full > thr).mean(0) >= 0.15)
    rows = np.flatnonzero((alpha_full > thr).mean(1) >= 0.15)
    if len(cols) >= 2 and len(rows) >= 2:
        x0, x1, y0 = cols[0], cols[-1] + 1, rows[0]
        if (x1 - x0) < min_keep * (ix1 - ix0) or (h - y0) < min_keep * (iy1 - iy0):
            x0, x1, y0 = ix0, ix1, iy0
    else:
        x0, x1, y0 = ix0, ix1, iy0
    y1 = h
    out_w, out_h = ix1 - ix0, iy1 - iy0
    tex = cv2.resize(tex[y0:y1, x0:x1], (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    al = cv2.resize(alpha_full[y0:y1, x0:x1], (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    return tex, al, [round((x0 - ix0) / out_w, 3), round((y0 - iy0) / out_h, 3), round((x1 - ix0) / out_w, 3),
                     round((y1 - iy0) / out_h, 3)]


def _median_hex(p):
    p = p.astype(np.float32)
    lum = p @ [0.114, 0.587, 0.299]
    lo, hi = np.quantile(lum, [0.2, 0.85])
    p = p[(lum >= lo) & (lum <= hi)]
    b, g, r = np.median(p, 0)
    return "#%02x%02x%02x" % (int(r), int(g), int(b))


def side_strip(o, face, rig, traj, views):
    """BGR pixels of the vehicle's visible side in the view that gave its rear / front face: vehicle pixels
    inside the whole box's projection but outside that face's (a lorry's white side beside its blue back)."""
    cam = rig[face["cam"]]
    img, vm, _ = views.get(face["cam"], face["n"])
    if img is None or vm is None:
        return None
    h, w = vm.shape
    L, W, H = o["size"]
    x, y, z, yaw, _ = pose_at(o, face["t"])
    Tcw = np.linalg.inv(crig.T_world_cam(cam, face["t"], None, traj))
    box = to_world(np.array([[sx * L / 2, sy * W / 2, sz * H] for sx in (-1, 1) for sy in (-1, 1) for sz in (0, 1)]),
                   x, y, z, yaw)
    o_, U, V, _ = face_frames(L, W, H)[face["name"]]
    fq = to_world(np.array([o_, o_ + U, o_ + U + V, o_ + V]), x, y, z, yaw)
    sc = np.array([w / cam.width, h / cam.height])
    ub, _ = cam.project(box @ Tcw[:3, :3].T + Tcw[:3, 3])
    uf, _ = cam.project(fq @ Tcw[:3, :3].T + Tcw[:3, 3])
    hull = cv2.convexHull((ub * sc).astype(np.int32))
    m_box = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(m_box, hull, 1)
    m_face = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(m_face, (uf * sc).astype(np.int32), 1)
    m_face = cv2.dilate(m_face, np.ones((5, 5), np.uint8))
    # beside the face in the image, past a quarter of its width (the box is often a little off sideways: just
    # beside the face is still the back)
    fx0, fx1 = (uf[:, 0] * sc[0]).min(), (uf[:, 0] * sc[0]).max()
    xx = np.arange(w)[None, :]
    beside = (xx > fx1 + 0.25 * (fx1 - fx0)) | (xx < fx0 - 0.25 * (fx1 - fx0))
    sel = (m_box > 0) & (m_face == 0) & beside & \
        cv2.erode(vm.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if sel.sum() < 40:
        return None
    small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    return small[sel]


def paint_colour(faces, strip=None):
    """Median body colour (sRGB hex) of the observed side faces, within the lower two-thirds, alpha > 0.7,
    lightness 20-85 % quantile; else the visible side strip beside the rear / front face; else the rear / front."""
    for keys in (("left", "right"), ("strip",), ("rear", "front")):
        if keys == ("strip",):
            if strip is not None and len(strip) > 50:
                # the brighter half: the strip also holds chassis, wheels and shadow under the body
                lum = strip.astype(np.float32) @ [0.114, 0.587, 0.299]
                return _median_hex(strip[lum >= np.median(lum)])
            continue
        px = []
        for k in keys:
            f = faces.get(k)
            if f is None or f["predicted"]:
                continue
            tex, al = f["tex"], f["alpha"]
            h = tex.shape[0]
            m = al[h // 3:] > 0.7
            px.append(tex[h // 3:][m])
        if px and sum(len(p) for p in px) > 50:
            return _median_hex(np.concatenate(px))
    return None


def texture_object(o, rig, traj, kf, views, a, why=None):
    """why: an optional dict that counts, per face, why candidate views were dropped (diagnostics, --why)"""
    L, W, H = o["size"]
    ff = face_frames(L, W, H)
    cands = {f: [] for f in FACES}
    why = why if why is not None else {}

    def note(f, k):
        why.setdefault(f, {})
        why[f][k] = why[f].get(k, 0) + 1
    for cam_name, rows in kf.items():
        if cam_name not in rig:
            continue
        cam = rig[cam_name]
        for e in rows:
            t = float(e["t"])
            if not (o["t_first"] <= t <= o["t_last"]):
                continue
            x, y, z, yaw, st = pose_at(o, t)
            if st > 0.5:
                note("all", "state")
                continue
            Tcw = np.linalg.inv(crig.T_world_cam(cam, t, None, traj))
            cpos = crig.T_world_cam(cam, t, None, traj)[:3, 3]
            ctr = np.array([x, y, z + H / 2])
            rng_m = float(np.linalg.norm(ctr - cpos))
            if rng_m > a.max_range:
                note("all", "range")
                continue
            corners = to_world(np.array([[sx * L / 2, sy * W / 2, sz * H] for sx in (-1, 1) for sy in (-1, 1)
                                         for sz in (0, 1)]), x, y, z, yaw)
            if ((corners @ Tcw[:3, :3].T + Tcw[:3, 3])[:, 2] < 1.0).any():
                note("all", "behind")
                continue
            facing = {}
            for f, (o_, U, V, nrm) in ff.items():
                fc0 = to_world(o_ + U / 2 + V / 2, x, y, z, yaw)[0]
                v0 = cpos - fc0
                facing[f] = float(to_world(nrm, 0, 0, 0, yaw)[0] @ v0 / np.linalg.norm(v0))
            for f, (o_, U, V, nrm) in ff.items():
                fc = to_world(o_ + U / 2 + V / 2, x, y, z, yaw)[0]
                nw = to_world(nrm, 0, 0, 0, yaw)[0]
                v = cpos - fc
                cs = float(nw @ v / np.linalg.norm(v))
                if cs < (a.min_cos_side if f in ("left", "right") else a.min_cos):
                    note(f, "cos")
                    continue
                Pw = to_world(np.array([o_, o_ + U, o_ + U + V, o_ + V]), x, y, z, yaw)
                Pc = Pw @ Tcw[:3, :3].T + Tcw[:3, 3]
                uv, ok = cam.project(Pc)
                if not np.all(ok):
                    note(f, "outside")
                    continue
                m = 2
                if (uv[:, 0] < m).any() or (uv[:, 1] < m).any() or (uv[:, 0] > cam.width - m).any() or \
                        (uv[:, 1] > cam.height - m).any():
                    note(f, "edge")
                    continue
                area = 0.5 * abs(np.dot(uv[:, 0], np.roll(uv[:, 1], 1)) - np.dot(uv[:, 1], np.roll(uv[:, 0], 1)))
                oth = [to_world(np.array([a_ + 0 * a_, a_ + b_, a_ + b_ + c_, a_ + c_]), x, y, z, yaw)
                       for g, (a_, b_, c_, _n) in ff.items() if g != f and facing[g] > 0.1 and (g in ("rear", "front")) == (f in ("left", "right"))] \
                    if f in ("left", "right") else []
                cands[f].append((area * cs, cam_name, int(e["n"]), t, cs, Pw, Tcw, area, oth))
    faces = {}
    for f in FACES:
        best = None
        for sc, cam_name, n, t, cs, Pw, Tcw, area, oth in sorted(cands[f], key=lambda c: -c[0])[:a.top]:
            view = views.get(cam_name, n)
            if view[0] is None:
                continue
            cam = rig[cam_name]
            k = view[0].shape[1] / cam.width
            dimU = np.linalg.norm(Pw[1] - Pw[0])
            dimV = np.linalg.norm(Pw[3] - Pw[0])
            # pixels per metre: what the camera resolved (x 1.25), at most the cell
            ppm = min(a.face_px / max(dimU, dimV), 1.25 * np.sqrt(area * k * k / (dimU * dimV)))
            ow, oh = max(16, int(round(dimU * ppm))), max(16, int(round(dimV * ppm)))
            r = rectify(view, cam, Tcw, expand(Pw), int(ow * (1 + 2 * MU)), int(oh * (1 + MV)), k, oth)
            if r is None:
                continue
            tex, alpha, _ = r
            g = alpha.shape[0]
            gx0, gy0, gx1, gy1 = inner_rect(g, g)
            cover = float(alpha[gy0:gy1, gx0:gx1].mean())
            if np.sqrt(area) * k < (a.min_px_end if f in ("rear", "front") else a.min_px):
                note(f, "small")
                continue
            if cover < a.min_cover:
                note(f, "cover")
                continue
            q = sc * min(sharpness(tex), 300.0) / 300.0 * cover
            if best is None or q > best["q"]:
                best = dict(q=q, tex=tex, alpha=alpha, cam=cam_name, n=n, t=t, cos=cs, px=int(np.sqrt(area * k * k)),
                            cover=cover, predicted=False)
        if best:
            h, w = best["tex"].shape[:2]
            al = cv2.resize(best["alpha"], (w, h), interpolation=cv2.INTER_LINEAR)
            al = cv2.GaussianBlur(al, (0, 0), max(1.0, 0.01 * max(w, h)))
            best["tex"], best["alpha"], best["crop"] = crop_covered(best["tex"], al)
            faces[f] = best
    if not faces:
        return None
    strip = None
    if not any(f in faces for f in ("left", "right")):
        for f in ("rear", "front"):
            if f in faces:
                strip = side_strip(o, dict(faces[f], name=f), rig, traj, views)
                if strip is not None:
                    break
    faces["_strip"] = strip
    # the unseen long side: the other one, mirrored
    for f, g in (("left", "right"), ("right", "left")):
        if f not in faces and g in faces:
            src = faces[g]
            faces[f] = dict(src, tex=src["tex"][:, ::-1].copy(), alpha=src["alpha"][:, ::-1].copy(), predicted=True)
    return faces


def hex_to_bgr(h):
    """'#rrggbb' -> (b, g, r) floats, or None."""
    if not h or len(h) != 7 or not h.startswith("#"):
        return None
    return (int(h[5:7], 16), int(h[3:5], 16), int(h[1:3], 16))


def fill_unseen(tex, alpha, fill_bgr, soft=0.3):
    """Colour under the unobserved part of a face: the measured body colour (never black), so that filtering
    and mip-mapping at the alpha edge, and an older viewer that ignores alpha, read paint rather than black.
    Fully observed pixels (alpha >= soft) are kept; alpha itself is not touched."""
    if fill_bgr is None:
        return tex
    m = np.clip(alpha / soft, 0.0, 1.0)[..., None]
    out = tex.astype(np.float32) * m + np.float32(fill_bgr) * (1.0 - m)
    return np.clip(out, 0, 255).astype(np.uint8)


def write_atlas(faces, path, cell, quality, fill_bgr=None):
    """2 x 2 atlas (rear | front over left | right), each face stretched to its cell, straight alpha; the colour
    under alpha 0 (unobserved, or a face never seen) is the body colour `fill_bgr`."""
    atlas = np.zeros((2 * cell, 2 * cell, 4), np.uint8)
    for i, f in enumerate(FACES):
        r, c = divmod(i, 2)
        if f not in faces:
            if fill_bgr is not None:
                atlas[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell, :3] = np.uint8(fill_bgr)
            continue
        tex = cv2.resize(faces[f]["tex"], (cell, cell), interpolation=cv2.INTER_AREA)
        al = cv2.resize(faces[f]["alpha"], (cell, cell), interpolation=cv2.INTER_LINEAR)
        tex = fill_unseen(tex, al, fill_bgr)
        a8 = np.clip(al * 255, 0, 255).astype(np.uint8)
        atlas[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = np.dstack([tex, a8])
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".webp", atlas, [cv2.IMWRITE_WEBP_QUALITY, quality])
    if not ok:
        raise RuntimeError("webp encode failed")
    path.write_bytes(buf.tobytes())
    return len(buf)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--scene", required=True, type=Path)
    ap.add_argument("--face-px", type=int, default=512, help="largest face cell (px)")
    ap.add_argument("--max-range", type=float, default=90.0, help="V14: was 40 m; the face size gate (--min-px) decides")
    ap.add_argument("--min-cos", type=float, default=0.5, help="front / rear: cosine to the camera")
    ap.add_argument("--min-cos-side", type=float, default=0.3, help="left / right: cosine to the camera")
    ap.add_argument("--min-cover", type=float, default=0.2, help="share of the face that must be vehicle pixels")
    ap.add_argument("--min-px", type=float, default=40, help="side face size in the photo (sqrt of its area, px); V14: was 64")
    ap.add_argument("--min-px-end", type=float, default=28, help="front / rear face (V14: an oncoming car is seen head-on and small; "
                    "a coarse photo beats the paint colour)")
    ap.add_argument("--top", type=int, default=4, help="candidates per face that are rectified and scored")
    ap.add_argument("--quality", type=int, default=82)
    ap.add_argument("--ids", default=None, help="comma list of object ids (default all vehicles)")
    ap.add_argument("--why", action="store_true", help="print, per vehicle and face, why candidate views were dropped")
    a = ap.parse_args(argv)
    root = a.root.resolve()
    scene = a.scene
    doc = json.loads((scene / "objects.json").read_text())
    rig = crig.load_rig(root / "calib/rig.json")
    traj = crig.Trajectory(root / "poses/ego.npz")
    kf = json.loads((root / "depth/keyframes.json").read_text())["frames"]
    views = Views(root)
    want = {int(v) for v in a.ids.split(",")} if a.ids else None
    stats = dict(vehicles=0, textured=0, faces={f: 0 for f in FACES}, mirrored=0, bytes=0)
    out_dir = scene / "vehicles"
    for o in doc["objects"]:
        if o.get("class") not in ("car", "truck", "bus") or (want and int(o["id"]) not in want):
            continue
        stats["vehicles"] += 1
        o.pop("texture", None)
        why = {}
        faces = texture_object(o, rig, traj, kf, views, a, why)
        if a.why:
            print(f"  why {o['id']} {o.get('name')}: {json.dumps(why)}")
        if not faces:
            continue
        strip = faces.pop("_strip", None)
        best_px = max(f["px"] for f in faces.values() if not f["predicted"])
        cell = a.face_px if best_px >= 160 else a.face_px // 2 if best_px >= 60 else a.face_px // 4
        rel = f"vehicles/{o['id']}.webp"
        paint = paint_colour(faces, strip)
        stats["bytes"] += write_atlas(faces, scene / rel, cell, a.quality, hex_to_bgr(paint))
        meta = {}
        for f in FACES:
            if f not in faces:
                meta[f] = None
                continue
            x = faces[f]
            meta[f] = dict(observed=not x["predicted"], predicted=x["predicted"], cam=x["cam"], frame=x["n"],
                           t=round(x["t"], 3), cos=round(x["cos"], 2), px=x["px"], cover=round(x["cover"], 2),
                           crop=x.get("crop"))
            stats["faces"][f] += int(not x["predicted"])
            stats["mirrored"] += int(x["predicted"])
        o["texture"] = dict(file=rel, grid=[2, 2], layout=list(FACES), cell=cell, faces=meta,
                            paint=paint, size=o["size"])
        stats["textured"] += 1
        print(f"  {o['id']} {o.get('name')}: " + ", ".join(
            f"{f} {meta[f]['cam']}@{meta[f]['t']:.1f} cos {meta[f]['cos']} {meta[f]['px']}px"
            + (" (mirrored)" if meta[f]["predicted"] else "") for f in FACES if meta[f]))
    atomic_write_json(scene / "objects.json", doc)
    print(json.dumps(stats))
    return stats


if __name__ == "__main__":
    main()
