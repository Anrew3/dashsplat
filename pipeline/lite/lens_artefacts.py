"""Per-lens static image artefacts (V14): raindrops, dirt, glare and vignette edges that stay put in the image while
the scene moves, so the splat fit, the atlas, the backdrop and the vehicle textures do not treat them as the world.

    .venv/bin/python -m pipeline.lite.lens_artefacts --root $RS [--cams ...] [--t0 a --t1 b] [--segment 4] [--sheet out.png]

Writes masks/lens/<cam>/<n:06d>.png (uint8, 255 = artefact) on the 724x469 grid for every keyframe in the window,
masks/lens/summary.json (share of each lens flagged) and, with --sheet, a preview (frame | artefact overlay).

Test (brightness constancy along the predicted motion, aperture-safe): for each keyframe k and a later keyframe j of
the same lens (the first one at which the scene is predicted to have moved >= 15 px), every pixel's 3D point
(perceive's z-depth; sky and pixels without depth at infinity, so only the rotation moves them) is carried from
pose k to pose j: f = predicted image motion. A pixel is TESTED when it has an edge (|grad| > --min-grad) and the
scene should move across that edge by more than --min-move px and at 30 deg or more to it (|f . g/|g|| >= |f|/2
-- a lane line seen along the direction of travel moves along itself and is not tested, nor is the far horizon
while driving straight). A tested
pixel is STATIC when the image gradient at the same pixel in frame j is still the same edge (cosine > 0.9,
magnitude within x1.6). Static/tested is accumulated over the lens's frames within +-segment s (drops come, go
and slide) and over the whole window (vignette edges, dirt, a smear on the glass that never leaves); a pixel is
an artefact where the ratio is >= --ratio with >= --min-tests tests, then closed and dilated (the inside of a
drop has no edge but is no more the scene than its rim). Movers (dyn, classes 11-18) are never flagged: a car
holding its distance ahead is static in the image for good reasons.

Test B (above the horizon, see detect()): a temporal median image per 2 x segment block while moving; pixels >= 10
deg up that never change but stand out in the median (drops and streaks against the sky, the dark vignette arc of
the rear fisheye). V14 found these were what drew the dark shards at the top of the rear and repeater views: the
photo backdrop lifted them onto its far curtains as "scenery" (pipeline/lite/SPLAT.md "V14").
"""
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common.rig import Trajectory, load_rig  # noqa: E402
from pipeline.lite.common import GRID, atomic_imwrite, atomic_write_json, save_small_png  # noqa: E402

CAMS = ("front", "back", "left_repeater", "right_repeater", "left_pillar", "right_pillar")
MOVERS = tuple(range(11, 19))
H2 = (GRID[0] // 2, GRID[1] // 2)    # statistics on a half grid (362 x 234)


def pose(traj, cam, t):
    return traj.T_world_ego(t + (cam.time_offset_s or 0.0)) @ cam.T_ego_cam


def grad(img):
    b = cv2.GaussianBlur(img, (0, 0), 1.2)
    return cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)


class LensFrames:
    def __init__(self, root, cam, ents):
        self.root, self.cam, self.ents = root, cam, ents
        W, H = H2
        u, v = np.meshgrid((np.arange(W) + 0.5) * cam.width / W, (np.arange(H) + 0.5) * cam.height / H)
        self.uv = np.stack([u, v], -1)
        self.ray = cam.unproject(self.uv)                     # unit rays (nan outside the image circle)
        self.inside = np.isfinite(self.ray).all(-1) & cam.mask_at(self.uv)

    def load(self, e):
        n = e["n"]
        g = cv2.imread(str(self.root / f"data/drive/frames/{self.cam.name}/{n:06d}.jpg"), cv2.IMREAD_GRAYSCALE)
        g = cv2.resize(g, H2, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        sem = cv2.resize(cv2.imread(str(self.root / f"masks/semantic/{self.cam.name}/{n:06d}.png"), cv2.IMREAD_UNCHANGED),
                         H2, interpolation=cv2.INTER_NEAREST)
        dp = self.root / f"depth/{self.cam.name}/{n:06d}.npy"
        d = cv2.resize(np.load(dp).astype(np.float32), H2, interpolation=cv2.INTER_NEAREST) if dp.exists() else np.zeros(H2[::-1], np.float32)
        mv = np.isin(sem, MOVERS)
        yp = self.root / f"masks/dyn/{self.cam.name}/{n:06d}.png"
        if yp.exists():
            mv |= cv2.resize(cv2.imread(str(yp), cv2.IMREAD_UNCHANGED).astype(np.float32), H2, interpolation=cv2.INTER_NEAREST) > 0
        mv = cv2.dilate(mv.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        far = (sem == 10) | ~(d > 0.5)
        return dict(img=g, gx_gy=grad(g), depth=d, far=far, mover=mv)

    def flow(self, Tk, Tj, F):
        """predicted image motion (half-grid px) of every pixel of frame k into frame j"""
        r = np.nan_to_num(self.ray)
        z = np.maximum(r[..., 2], 0.05)
        X = r / z[..., None] * np.where(F["far"], 1.0, F["depth"])[..., None]   # camera k, z-depth scaled
        R = np.linalg.inv(Tj) @ Tk
        Xj = np.where(F["far"][..., None], r @ R[:3, :3].T * 1e4, X @ R[:3, :3].T + R[:3, 3])
        uv, ok = self.cam.project(Xj)
        s = np.array([H2[0] / self.cam.width, H2[1] / self.cam.height])
        f = (uv - self.uv) * s
        return np.where(ok[..., None], f, np.nan)


def detect(root, rig, traj, cname, ents, segment, min_grad, min_move, ratio, min_tests, log=print,
           elev_min=10.0, mad=0.02, contrast=0.04):
    cam = rig[cname]
    L = LensFrames(root, cam, ents)
    n = len(ents)
    frames = [L.load(e) for e in ents]
    Ts = [pose(traj, cam, e["t"]) for e in ents]
    tested = np.zeros((n,) + H2[::-1], np.uint8)
    static = np.zeros((n,) + H2[::-1], np.uint8)
    for k in range(n):
        Fk = frames[k]
        gx, gy = Fk["gx_gy"]
        mag = np.hypot(gx, gy)
        edge = (mag > min_grad) & L.inside & ~Fk["mover"]
        if not edge.any():
            continue
        best = None
        for j in list(range(k + 1, min(n, k + 7))) + list(range(k - 1, max(-1, k - 7), -1)):
            f = L.flow(Ts[k], Ts[j], Fk)
            m = np.nanmedian(np.linalg.norm(f[edge], axis=-1)) if np.isfinite(f[edge]).any() else 0
            if m >= 15 / 2:
                best = (j, f)
                break
        if best is None:
            continue
        j, f = best
        across = np.abs(f[..., 0] * gx + f[..., 1] * gy) / np.maximum(mag, 1e-6)
        fm = np.linalg.norm(np.nan_to_num(f), axis=-1)
        # across the edge by min_move AND at >= 30 deg to it: a lane line seen almost along the motion (and a
        # depth error of a few percent) must not count as a test
        t_ = edge & (np.nan_to_num(across) > min_move / 2) & (np.nan_to_num(across) >= 0.5 * fm) & ~frames[j]["mover"]
        hx, hy = frames[j]["gx_gy"]
        hm = np.hypot(hx, hy)
        cos = (gx * hx + gy * hy) / np.maximum(mag * hm, 1e-6)
        s_ = t_ & (cos > 0.9) & (hm > mag / 1.6) & (hm < mag * 1.6)
        tested[k], static[k] = t_, s_
    times = np.array([e["t"] for e in ents])
    # test B, above the horizon (where the motion test has nothing to test while driving straight: the scene there
    # is sky, and a drop or streak on the glass against the sky moves no more than the sky does): per time block of
    # 2 x segment, while moving, the temporal median image M and median absolute deviation D. A pixel >= --elev deg
    # above the horizon that hardly changes (D < --mad) but stands out from its surroundings in M (|M - blur(M)|
    # >= --contrast: an edge or blob that is there in every frame) is an artefact; the sky itself is static but
    # smooth, a treeline is structured but changes as the car moves
    up = L.ray @ cam.T_ego_cam[:3, :3].T
    elev = np.degrees(np.arcsin(np.clip(np.nan_to_num(up[..., 2]), -1, 1)))
    blockB = np.zeros((n,) + H2[::-1], bool)
    moving = np.array([abs(e.get("speed", 10.0)) > 2.0 for e in ents])
    edges = np.arange(times[0], times[-1] + 2 * segment, 2 * segment)
    for b0 in edges:
        sel = np.nonzero((times >= b0) & (times < b0 + 2 * segment))[0]
        mv = sel[moving[sel]]
        if len(mv) < 8:
            continue
        stack = np.stack([frames[i]["img"] for i in mv])
        M = np.median(stack, 0)
        D = np.median(np.abs(stack - M), 0)
        hp = np.abs(M - cv2.GaussianBlur(M, (0, 0), 6))
        movers = np.mean([frames[i]["mover"] for i in mv], 0) > 0.2
        b = L.inside & (elev >= elev_min) & (D < mad) & (hp >= contrast) & ~movers
        b = cv2.dilate(b.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        blockB[sel] |= b[None]
    ct, cs = np.cumsum(tested, 0, dtype=np.int32), np.cumsum(static, 0, dtype=np.int32)
    allt, alls = ct[-1], cs[-1]
    whole = (allt >= 3 * min_tests) & (alls >= ratio * allt)
    k5 = np.ones((5, 5), np.uint8)
    masks = []
    for k in range(n):
        a = np.searchsorted(times, times[k] - segment)
        b = np.searchsorted(times, times[k] + segment, side="right") - 1
        st = ct[b] - (ct[a - 1] if a > 0 else 0)
        ss = cs[b] - (cs[a - 1] if a > 0 else 0)
        m = ((st >= min_tests) & (ss >= ratio * st)) | whole | blockB[k]
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, k5)
        m = cv2.dilate(m, np.ones((3, 3), np.uint8))
        m &= L.inside.astype(np.uint8)
        masks.append(cv2.resize(m * 255, GRID, interpolation=cv2.INTER_NEAREST))
    share = float(np.mean([(m > 0).mean() for m in masks]) / max(L.inside.mean(), 1e-6))
    log(f"  {cname}: {n} frames, artefacts {100 * share:.2f} % of the lens on average, whole-window {100 * whole.sum() / max(L.inside.sum(), 1):.2f} %")
    return masks, share, frames


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--cams", default=",".join(CAMS))
    ap.add_argument("--t0", type=float, default=-1e9)
    ap.add_argument("--t1", type=float, default=1e9)
    ap.add_argument("--segment", type=float, default=4.0, help="half-width (s) of the time segment a drop is assumed to stay")
    ap.add_argument("--min-grad", type=float, default=0.12, help="edge strength (Sobel of the 0..1 image, half grid)")
    ap.add_argument("--min-move", type=float, default=8.0, help="predicted motion across the edge (grid px)")
    ap.add_argument("--ratio", type=float, default=0.6, help="static / tested at or above which a pixel is an artefact")
    ap.add_argument("--min-tests", type=int, default=4)
    ap.add_argument("--elev", type=float, default=10.0, help="test B: degrees above the horizon")
    ap.add_argument("--mad", type=float, default=0.02, help="test B: temporal median absolute deviation below which a pixel is static")
    ap.add_argument("--contrast", type=float, default=0.04, help="test B: structure in the median image (|M - blur(M)|)")
    ap.add_argument("--sheet", type=Path)
    a = ap.parse_args(argv)
    rig = load_rig(a.root / "calib/rig.json")
    traj = Trajectory(a.root / "poses/ego.npz")
    kf = json.loads((a.root / "depth/keyframes.json").read_text())["frames"]
    summary, rows = {}, []
    for cname in a.cams.split(","):
        ents = sorted([e for e in kf.get(cname, []) if a.t0 <= e["t"] < a.t1
                       and (a.root / f"masks/semantic/{cname}/{e['n']:06d}.png").exists()], key=lambda e: e["t"])
        if len(ents) < 4:
            continue
        masks, share, frames = detect(a.root, rig, traj, cname, ents, a.segment, a.min_grad, a.min_move, a.ratio, a.min_tests,
                                      elev_min=a.elev, mad=a.mad, contrast=a.contrast)
        out = a.root / "masks/lens" / cname
        out.mkdir(parents=True, exist_ok=True)
        for e, m in zip(ents, masks):
            atomic_imwrite(out / f"{e['n']:06d}.png", m)
        summary[cname] = dict(frames=len(ents), share=round(share, 5))
        if a.sheet:
            for i in np.linspace(0, len(ents) - 1, 3).round().astype(int):
                im = cv2.resize(cv2.imread(str(a.root / f"data/drive/frames/{cname}/{ents[i]['n']:06d}.jpg")), GRID)
                ov = im.copy()
                ov[masks[i] > 0] = (0.4 * ov[masks[i] > 0] + 0.6 * np.array([255, 0, 255])).astype(np.uint8)
                cv2.putText(ov, f"{cname} t={ents[i]['t']:.1f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                rows.append(np.hstack([im, ov]))
    atomic_write_json(a.root / "masks/lens/summary.json", dict(format="dashsplat-lens-artefacts", version=1, segment_s=a.segment,
                                                               ratio=a.ratio, min_tests=a.min_tests, cams=summary), indent=1)
    if a.sheet and rows:
        img = np.vstack([np.hstack(rows[i:i + 3]) if len(rows[i:i + 3]) == 3 else np.hstack(rows[i:i + 3] + [rows[0] * 0] * (3 - len(rows[i:i + 3])))
                         for i in range(0, len(rows), 3)])
        save_small_png(cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), a.sheet)
    return summary


if __name__ == "__main__":
    main()
