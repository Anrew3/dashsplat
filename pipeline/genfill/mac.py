"""Generated chase clips on the Mac (MACGEN): the viewer's default chase view, redrawn by Difix-ref on MPS, with the
observed road restored, per-pixel provenance and frame-to-frame carry, written as a Generative-mode clip
(viewer/README.md "Generative mode"). The Mac counterpart of pipeline/genfill/clip.py (Studio, own rasteriser);
pipeline/lite/MACGEN.md has the numbers.

  frames  OUT --scene-dir S --t0 --t1 [--size 1024x576] [--fps 30]
          bun viewer/tools/demo.ts --genframes: OUT/render/NNNN.png (?bare=1: no ego car, ribbon or vehicles; the
          viewer draws those over the clip), OUT/mask/NNNN.png (?groundMask=1: textured ground as key colours,
          green observed, red predicted), OUT/frames.json (time, camera)
  MACGEN2 changes (MACGEN.md "MACGEN2"): `frames` is one pass (both pictures per settled frame, ?mode=live so an
  existing clip is not captured instead) and appends frames.jsonl, so `fix --follow` runs alongside the capture;
  the reference is chosen by viewpoint and its movers are replaced (--ref-mode time --no-clean = MACGEN); with
  --stride k the frames between key frames blend BOTH key frames' corrections (raw render where neither sees).
  lanecheck OUT [tags] --lanes lanes.json: paint fraction along N4's dashed lines (render vs tags)
  fix     OUT --root R [--tag final] [--timestep 199] [--stride 1] [--ff-in 0.5] [--ff-out 0.5] [--follow]
          per frame, in order: reference = the front camera's photo nearest in time, held >= --hold s (colour-matched
          to the render); the previous output is carried onto this frame by optical flow between the two RENDERS
          (deterministic, so the flow is reliable) and, where the renders agree, blended into the fixer's input
          (ff-in) and output (ff-out); Difix-ref redraws; then the observed textured road is put back exactly (the
          fixer may not invent or move paint there) and predicted ground keeps the render's colour with a quarter of
          the fixer's texture. --stride k: the fixer runs on every k-th frame; frames between carry the previous
          frame's correction (output - render) by the same flow (k = 2 halves the time).
          OUT/<tag>/NNNN.png, OUT/<tag>-prov/NNNN.png (0 observed: the observed road restored, or a render pixel the
          fixer left alone; 1 repaired; 2 filled: changed beyond recognition, or predicted ground), stats.jsonl
  flicker OUT [tags]  mean |previous frame moved by the sequence's own DIS flow - this frame| (RGB levels)
  encode  OUT --scene-dir S --name N [--tag final]: S/generated/N.mp4 with the provenance codes below the picture
          (255 observed, 170 repaired, 85 filled) and the S/generated.json entry ("provenance": "below")
  sheets  OUT --name N [--tag final]: pipeline/lite/report/macgen-N-*.png (contact sheet, worst frame)

Licence: Difix-ref (nvidia/difix_ref) is NVIDIA License, non-commercial (THIRD_PARTY.md); a generated clip is labelled
predicted/generated content, never observed. Environment: `frames` needs bun + Chrome; the rest runs in the genfill
venv (OMP_NUM_THREADS=2 nice -n 10 $W/venvs/genfill/bin/python -m pipeline.genfill.mac ...).
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def J(p):
    return json.loads(Path(p).read_text())


def rgb(p):
    im = cv2.imread(str(p))
    return None if im is None else np.ascontiguousarray(im[:, :, ::-1])


def write_png(p, im, gray=False):
    p = Path(p)
    tmp = p.with_name(p.stem + ".tmp.png")
    cv2.imwrite(str(tmp), im if gray else im[:, :, ::-1])
    tmp.replace(p)


def watchdog_wait(max_s=1800):
    st = Path.home() / ".cache/resource-watchdog/status"
    t = time.time()
    while st.exists() and ("level=WARN" in st.read_text() or "level=CRIT" in st.read_text()) and time.time() - t < max_s:
        time.sleep(20)


# ------------------------------------------------------------------ frames (viewer capture)
def frames(a):
    out = Path(a.out).resolve()
    scene_dir = Path(a.scene_dir).resolve()
    cmd = ["nice", "-n", "10", "bun", str(REPO / "viewer/tools/demo.ts"), scene_dir.name, "--scenes", str(scene_dir.parent),
           "--genframes", str(out), "--t0", str(a.t0), "--t1", str(a.t1), "--size", a.size, "--fps", str(a.fps)]
    if a.query:
        cmd += ["--query", a.query]
    if a.twopass:
        cmd += ["--twopass"]
    watchdog_wait()
    subprocess.run(cmd, check=True, cwd=str(REPO / "viewer"))


# ------------------------------------------------------------------ helpers
def lab(x):
    return cv2.cvtColor(x, cv2.COLOR_RGB2LAB).astype(np.float32) * np.float32([100 / 255, 1, 1]) - np.float32([0, 128, 128])


def changed(render, fixed, lo=4.0, hi=20.0, sigma=1.5):
    """fix_views.changed: CIELAB distance after a 1.5 px blur, smoothstep 4 -> 0, 20 -> 1"""
    de = np.linalg.norm(cv2.GaussianBlur(lab(render), (0, 0), sigma) - cv2.GaussianBlur(lab(fixed), (0, 0), sigma), axis=-1)
    x = np.clip((de - lo) / (hi - lo), 0, 1)
    return x * x * (3 - 2 * x)


def masks(mask_img, render):
    """observed / predicted textured ground from the ?groundMask=1 frame: pure key colours (blended edges count by
    their share), and only where the frame differs from the render (nothing else in a scene is pure green)"""
    m = mask_img.astype(np.int16)
    diff = np.abs(m - render.astype(np.int16)).max(-1) > 24
    r, g, b = m[..., 0], m[..., 1], m[..., 2]
    obs = diff & (g > 150) & (r < 90) & (b < 90)
    pred = diff & (r > 150) & (g < 90) & (b < 90)
    return obs, pred


class Flow:
    def __init__(self):
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def back(self, cur, prev):
        """flow from cur to prev (sample prev at x + f(x) to see it on cur's grid) and a forward-backward check"""
        gc, gp = cv2.cvtColor(cur, cv2.COLOR_RGB2GRAY), cv2.cvtColor(prev, cv2.COLOR_RGB2GRAY)
        f = self.dis.calc(gc, gp, None)
        fb = self.dis.calc(gp, gc, None)
        h, w = gc.shape
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        mx, my = xx + f[..., 0], yy + f[..., 1]
        fbw = cv2.remap(fb, mx, my, cv2.INTER_LINEAR)
        ok = (np.linalg.norm(f + fbw, axis=-1) < 1.0) & (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
        return mx, my, ok


def soft(m, e=5, s=2.0):
    return cv2.GaussianBlur(cv2.erode(m.astype(np.float32), np.ones((e, e), np.uint8)), (0, 0), s)[..., None]


def colour_match(ref, render):
    """the reference photo's per-channel mean / std moved to the render's (the viewer's grade): Difix imports the
    reference's appearance, which would otherwise disagree with the restored road"""
    r, t = ref.astype(np.float32), render.astype(np.float32)
    out = (r - r.mean((0, 1))) / (r.std((0, 1)) + 1e-3) * t.std((0, 1)) + t.mean((0, 1))
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


class Refs:
    """front-camera photos (the drive's exported keyframes), resized and centre-cropped to the clip's aspect.
    MACGEN2: mode "pose" picks the photo taken where the chase camera is (the ego's position at the photo's time
    nearest the camera's ground position, heading within 35 degrees), so the photo sees the road from the clip's
    viewpoint and its paint geometry agrees (MACGEN's "time" mode used the photo nearest in time: taken 16 m ahead of
    the chase camera); among photos within 4 m of the best, fewer mover pixels win. clean=True replaces the photo's
    movers (masks/semantic 11-18 + masks/dyn, dilated 15 px at 724) by an inpaint, so the fixer has no vehicle to
    copy into a clip whose vehicles are overlaid by the viewer."""

    def __init__(self, root, size, hold=2.0, mode="pose", clean=True):
        self.root = Path(root)
        self.dir = self.root / "data/drive/frames/front"
        tab = {r["n"]: r["t"] for r in J(self.root / "data/drive/cams/front.json")}
        self.ns = np.array(sorted(int(p.stem) for p in self.dir.glob("*.jpg")))
        self.ts = np.array([tab[n] for n in self.ns])
        self.size, self.hold, self.mode, self.clean = size, hold, mode, clean
        self.cur, self.since, self.cache, self.vfrac = None, -1e9, {}, {}
        if mode == "pose":
            ego = np.load(self.root / "poses/ego.npz")
            idx = np.clip(np.searchsorted(ego["t"], self.ts), 0, len(ego["t"]) - 1)
            T = ego["T_world_ego"][idx]
            self.xy = T[:, :2, 3]
            self.fwd = T[:, :2, 0] / np.maximum(np.linalg.norm(T[:, :2, 0], axis=1, keepdims=True), 1e-6)

    def veh(self, n):
        """mover mask of photo n on the clip's crop (None when the build has no masks)"""
        sp = self.root / f"masks/semantic/front/{n:06d}.png"
        if not sp.exists():
            return None
        from pipeline.genfill.refclean import vehicle_mask
        sem = cv2.imread(str(sp), cv2.IMREAD_UNCHANGED)
        dp = self.root / f"masks/dyn/front/{n:06d}.png"
        dyn = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED) if dp.exists() else None
        if dyn is not None and dyn.shape != sem.shape:
            dyn = cv2.resize(dyn, (sem.shape[1], sem.shape[0]), interpolation=cv2.INTER_NEAREST)
        m = vehicle_mask(sem, dyn, dilate=15 * sem.shape[1] // 724).astype(np.uint8)
        return self._crop(m, cv2.INTER_NEAREST) > 0

    def vehicle_frac(self, n):
        if n not in self.vfrac:
            m = self.veh(n)
            self.vfrac[n] = 0.0 if m is None else float(m.mean())
        return self.vfrac[n]

    def pick(self, t, pos=None, quat=None):
        if self.cur is not None and t - self.since < self.hold:
            return self.cur
        if self.mode == "pose" and pos is not None:
            x, y, z, w = quat
            # three.js camera looks down its local -Z: forward = R(q) (0, 0, -1)
            f = -np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
            fh = f[:2] / max(np.linalg.norm(f[:2]), 1e-6)
            d = np.linalg.norm(self.xy - np.asarray(pos[:2]), axis=1)
            ok = ((self.fwd @ fh) > np.cos(np.radians(35))) & (np.abs(self.ts - t) < 8)
            if ok.any():
                best = d[ok].min()
                cand = np.nonzero(ok & (d <= best + 4.0))[0]
                cost = [d[k] + 40.0 * (self.vehicle_frac(int(self.ns[k])) if self.clean else 0.0) for k in cand]
                k = int(cand[int(np.argmin(cost))])
            else:
                k = int(np.argmin(np.abs(self.ts - t)))
        else:
            k = int(np.argmin(np.abs(self.ts - t)))
        if self.cur is None or self.ns[k] != self.cur:
            self.cur, self.since = int(self.ns[k]), t
        return self.cur

    def _crop(self, im, interp=cv2.INTER_AREA):
        W, H = self.size
        h = int(round(im.shape[0] * W / im.shape[1]))
        im = cv2.resize(im, (W, h), interpolation=interp)
        y0 = max((h - H) // 2, 0)
        im = im[y0:y0 + H]
        if im.shape[0] < H:
            im = cv2.resize(im, (W, H), interpolation=interp)
        return im

    def image(self, n):
        if n not in self.cache:
            self.cache.clear()
            im = self._crop(rgb(self.dir / f"{n:06d}.jpg"))
            replaced = 0.0
            if self.clean:
                m = self.veh(n)
                if m is not None:
                    from pipeline.genfill.refclean import clean_ref
                    im, replaced = clean_ref(im, m)
            self.cache[n] = im
            self.replaced = replaced
        return self.cache[n]


def frame_list(out, follow, timeout=1800):
    """frames.json, or (--follow, while `frames` is still capturing) the frames.jsonl it appends to"""
    fj, fl = out / "frames.json", out / "frames.jsonl"
    if fj.exists():
        m = J(fj)
        return m, m["frames"]
    if not follow:
        raise SystemExit(f"no {fj} (capture not finished; --follow to run alongside it)")
    t = time.time()
    while not fl.exists():
        if time.time() - t > timeout:
            raise SystemExit("no frames.jsonl")
        time.sleep(2)
    head = json.loads(fl.read_text().splitlines()[0])
    fps, t0 = head["fps"], head["t0"]
    frames = [dict(n=i, t=round(t0 + i / fps, 4)) for i in range(head["n"])]
    return head, frames


def wait_frame(out, name, n, follow, timeout=600):
    """(--follow) block until the capture has written frame n (render, mask, and its camera line)"""
    if not follow:
        return
    t = time.time()
    while not ((out / "mask" / name).exists() and (out / "render" / name).exists()):
        if time.time() - t > timeout:
            raise SystemExit(f"capture stalled at frame {n}")
        time.sleep(0.2)


def cam_of(out, n, cams):
    """the chase camera (pos, quat) of frame n: frames.json, else frames.jsonl"""
    if n not in cams:
        p = out / "frames.jsonl"
        if p.exists():
            for line in p.read_text().splitlines()[1:]:
                f = json.loads(line)
                cams[f["n"]] = (f["pos"], f["quat"])
    return cams.get(n, (None, None))


# ------------------------------------------------------------------ fix
def fix(a):
    """key frames (every --stride-th, and the last) are redrawn in order, each carrying the previous key frame's
    output by render-to-render flow (MACGEN's carry); the frames between two key frames get BOTH key frames'
    corrections (output - render), moved onto them by flow between the renders (forward-backward checked, and only
    where the moved render agrees with this render), blended by temporal distance (refclean.blend_between); pixels
    neither key frame sees keep the raw render. Then, on every frame, predicted ground is toned down and the
    observed textured road (paint, kerbs, arrows: the atlas's own photo pixels) is restored exactly."""
    from pipeline.genfill.refclean import blend_between
    out = Path(a.out)
    meta, fr = frame_list(out, a.follow)
    fr = fr[a.n0:a.n1]
    W, H = meta["size"]
    dst, prov = out / a.tag, out / (a.tag + "-prov")
    dst.mkdir(exist_ok=True)
    prov.mkdir(exist_ok=True)
    refs = Refs(a.root, (W, H), a.hold, mode=a.ref_mode, clean=not a.no_clean)
    flow = Flow()
    model = None
    log = dst / "stats.jsonl"
    done = {}
    if log.exists():
        for line in log.read_text().splitlines():
            s = json.loads(line)
            done[s["n"]] = s
    cams = {f["n"]: (f["pos"], f["quat"]) for f in fr if "pos" in f}
    k = max(1, a.stride)
    ns = [f["n"] for f in fr]
    keys = [n for i, n in enumerate(ns) if i % k == 0] + ([ns[-1]] if (len(ns) - 1) % k else [])
    byn = {f["n"]: f for f in fr}
    tic = time.time()
    waited = 0.0
    load = lambda n: (rgb(out / "render" / f"{n:04d}.png"), rgb(out / "mask" / f"{n:04d}.png"))  # noqa: E731

    def finish(n, R, mk, F, key, dt, refn, carried):
        obs, pred = masks(mk, R)
        Rf = R.astype(np.float32)
        # predicted ground (the atlas had no photo there): the render's colour, a quarter of the fixer's texture
        if pred.any():
            lf = lambda x: cv2.GaussianBlur(x, (0, 0), 12.0)  # noqa: E731
            Fp = Rf + a.pred_gain * (F + 0.5 * (lf(Rf) - lf(F)) - Rf)
            F = np.where(cv2.GaussianBlur(pred.astype(np.float32), (0, 0), 1.5)[..., None] > 0.5, Fp, F)
        # observed road restored exactly (paint, kerbs, arrows: the photographs' own pixels in the atlas)
        A = soft(obs, 3, 1.0)
        F = F + A * (Rf - F)
        Fb = np.clip(F + 0.5, 0, 255).astype(np.uint8)
        chg = changed(R, Fb)
        cl = np.where(pred, 2, np.where(chg >= 0.75, 2, np.where(chg >= 0.25, 1, 0))).astype(np.uint8)
        cl[obs & (A[..., 0] > 0.98)] = 0
        name = f"{n:04d}.png"
        write_png(prov / name, cl, gray=True)
        write_png(dst / name, Fb)
        st = dict(n=n, t=byn[n]["t"], key=bool(key), seconds=round(dt, 3), ref=refn, observed=float((cl == 0).mean()),
                  repaired=float((cl == 1).mean()), filled=float((cl == 2).mean()), obs_ground=float(obs.mean()),
                  pred_ground=float(pred.mean()), carried=carried, wall=round(time.time() - tic, 2))
        with open(log, "a") as fh:
            fh.write(json.dumps(st) + "\n")
        if n % 30 == 0:
            print(json.dumps(st), f"{time.time() - tic:.0f} s", flush=True)
        return Fb

    def moved(Rcur, Rsrc, X):
        """X (an image or a correction on the src frame) moved onto the cur frame, and where that is trusted"""
        mx, my, ok = flow.back(Rcur, Rsrc)
        Rw = cv2.remap(Rsrc, mx, my, cv2.INTER_LINEAR).astype(np.float32)
        Xw = cv2.remap(X, mx, my, cv2.INTER_LINEAR)
        blur = lambda x: cv2.GaussianBlur(x, (0, 0), 2.0)  # noqa: E731
        agree = ok & (np.abs(blur(Rw) - blur(Rcur.astype(np.float32))).mean(-1) < a.agree_tol)
        return Xw, soft(agree)[..., 0]

    prev = None   # (n, render, output) of the previous key frame
    for ki, n in enumerate(keys):
        name = f"{n:04d}.png"
        t0w = time.time()
        wait_frame(out, name, n, a.follow)
        waited += time.time() - t0w
        R, mk = load(n)
        pos, quat = cam_of(out, n, cams)
        refn = refs.pick(byn[n]["t"], pos, quat)
        if n in done and (dst / name).exists() and (prov / name).exists():
            Fb = rgb(dst / name)
        else:
            if ki % max(1, 30 // k) == 0:
                watchdog_wait()
            Rf = R.astype(np.float32)
            M = None
            if prev is not None:
                Ww, m = moved(R, prev[1], prev[2].astype(np.float32))
                M = m[..., None]
            if model is None:
                from pipeline.genfill.difix_mac import MacDifix
                model = MacDifix()
            I = Rf if M is None else Rf + a.ff_in * M * (Ww - Rf)
            ref = colour_match(refs.image(refn), R)
            t0 = time.perf_counter()
            F = model(np.clip(I + 0.5, 0, 255).astype(np.uint8), ref, timestep=a.timestep).astype(np.float32)
            dt = time.perf_counter() - t0
            if M is not None:
                F = F + a.ff_out * M * (Ww - F)
            Fb = finish(n, R, mk, F, True, dt, refn, None if M is None else float(M.mean()))
        # the frames between the previous key frame and this one
        if prev is not None and n - prev[0] > 1:
            Dp = prev[2].astype(np.float32) - prev[1].astype(np.float32)
            Dn = Fb.astype(np.float32) - R.astype(np.float32)
            for j in range(prev[0] + 1, n):
                nm = f"{j:04d}.png"
                if j in done and (dst / nm).exists() and (prov / nm).exists():
                    continue
                Rj, mj = load(j)
                warps = [moved(Rj, prev[1], Dp), moved(Rj, R, Dn)]
                F = blend_between(Rj, warps, [1.0 / (j - prev[0]), 1.0 / (n - j)])
                finish(j, Rj, mj, F, False, 0.0, refn, float(np.maximum(warps[0][1], warps[1][1]).mean()))
        prev = (n, R, Fb)
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    keyt = [r["seconds"] for r in rows if r["key"] and r["seconds"] > 0]
    summ = dict(tag=a.tag, frames=len(rows), timestep=a.timestep, stride=a.stride, ff_in=a.ff_in, ff_out=a.ff_out,
                hold=a.hold, ref_mode=a.ref_mode, clean=not a.no_clean, wall_s=round(time.time() - tic, 1),
                waited_for_capture_s=round(waited, 1), fixer_s_median=round(float(np.median(keyt)), 3) if keyt else None,
                observed=round(float(np.mean([r["observed"] for r in rows])), 4), repaired=round(float(np.mean([r["repaired"] for r in rows])), 4),
                filled=round(float(np.mean([r["filled"] for r in rows])), 4), refs=sorted({r["ref"] for r in rows}),
                peak=None if model is None else model.peak)
    (dst / "fix.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ), flush=True)


# ------------------------------------------------------------------ lanecheck
def chase_cam(f, size):
    """OpenCV-convention T_world_cam and K of a captured chase frame (three.js camera: looks down -Z, y up)"""
    W, H = size
    x, y, z, w = f["quat"]
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    T = np.eye(4)
    T[:3, :3] = R @ np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = f["pos"]
    fy = (H / 2) / np.tan(np.radians(f["fov"]) / 2)
    return T, np.array([[fy, 0, W / 2], [0, fy, H / 2], [0, 0, 1.0]])


def lanecheck(a):
    """dashed lanes stay dashed: N4 lanes.json's DASHED lines projected into every --every-th chase frame (8-60 m
    ahead); fraction of their pixels that show paint (white top-hat), on the render and on each tag, over all
    visible lane pixels and over those OUTSIDE the restored observed road (where the fixer may draw). A dashed line
    copied as solid pushes the fraction towards 1; the render's own value is the reference."""
    from pipeline.genfill.mac_eval import Lanes, paint_mask, paint_on
    out = Path(a.out)
    meta = J(out / "frames.json")
    lanes = Lanes(a.lanes)
    W, H = meta["size"]
    res = {t: dict(all=[0, 0], outside=[0, 0]) for t in ["render"] + a.tags}
    for f in meta["frames"][a.n0:a.n1][::a.every]:
        T, K = chase_cam(f, (W, H))
        name = f"{f['n']:04d}.png"
        R = rgb(out / "render" / name)
        obs, _ = masks(rgb(out / "mask" / name), R)
        z = np.full((H, W), np.inf, np.float32)
        u, v, vis = lanes.points(T, K, z, np.ones((H, W), bool), near=8.0, far=60.0)
        if not len(u):
            continue
        outside = ~cv2.dilate(obs.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)[v, u]
        region = np.zeros((H, W), bool)
        region[int(H * 0.45):] = True                      # below the horizon band of the chase view
        region &= ~(cv2.dilate(obs.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
        pr = paint_mask(R.astype(np.float32) / 255, region)
        near_pr = cv2.dilate(pr.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        for t in res:
            im = rgb(out / t / name)
            if im is None:
                continue
            po = paint_mask(im.astype(np.float32) / 255, region)
            res[t].setdefault("new_paint", [0, 0])
            res[t]["new_paint"][0] += int((po & ~near_pr).sum())
            res[t]["new_paint"][1] += int(region.sum())
            on = paint_on(im.astype(np.float32) / 255, (u, v, vis))
            res[t]["all"][0] += int(on.sum())
            res[t]["all"][1] += len(on)
            res[t]["outside"][0] += int((on & outside).sum())
            res[t]["outside"][1] += int(outside.sum())
    summ = {t: {k: dict(painted=round(x[0] / max(x[1], 1), 4), pts=x[1]) for k, x in r.items()} for t, r in res.items()}
    (out / "lanecheck.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


# ------------------------------------------------------------------ flicker
def flicker(a):
    out = Path(a.out)
    meta = J(out / "frames.json")
    fr = meta["frames"][a.n0:a.n1]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    res = {}
    for tag in ["render"] + a.tags:
        e = []
        prev = None
        for f in fr:
            im = rgb(out / tag / f"{f['n']:04d}.png")
            if prev is not None:
                ga, gb = cv2.cvtColor(prev, cv2.COLOR_RGB2GRAY), cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
                fl = dis.calc(gb, ga, None)
                yy, xx = np.mgrid[:gb.shape[0], :gb.shape[1]].astype(np.float32)
                wa = cv2.remap(prev, xx + fl[..., 0], yy + fl[..., 1], cv2.INTER_LINEAR)
                e.append(float(np.abs(wa.astype(np.float32) - im.astype(np.float32)).mean()))
            prev = im
        res[tag] = dict(self_flow_levels=round(float(np.mean(e)), 3), p95=round(float(np.percentile(e, 95)), 3), pairs=len(e))
        print(tag, res[tag], flush=True)
    (out / f"flicker-{a.n0}-{a.n1}.json").write_text(json.dumps(res, indent=1))


# ------------------------------------------------------------------ encode
def encode(a):
    out = Path(a.out)
    meta = J(out / "frames.json")
    fr = meta["frames"]
    scene = Path(a.scene_dir)
    codes = out / (a.tag + "-codes")
    codes.mkdir(exist_ok=True)
    lut = np.array([255, 170, 85] + [0] * 253, np.uint8)
    for f in fr:
        p = codes / f"{f['n']:04d}.png"
        if not p.exists():
            write_png(p, lut[cv2.imread(str(out / (a.tag + "-prov") / f"{f['n']:04d}.png"), 0)], gray=True)
    (scene / "generated").mkdir(exist_ok=True)
    mp4 = scene / "generated" / f"{a.name}.mp4"
    tmp = out / f"{a.name}.mp4"
    fps = meta["fps"]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(fps), "-i", str(out / a.tag / "%04d.png"),
                    "-framerate", str(fps), "-i", str(codes / "%04d.png"), "-filter_complex",
                    "[0:v]format=yuv420p[p];[1:v]format=yuv420p[m];[p][m]vstack=inputs=2[v]", "-map", "[v]",
                    "-frames:v", str(len(fr)), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", str(int(fps // 2)),
                    "-crf", "18", "-preset", "slow", "-movflags", "+faststart", "-an", str(tmp)], check=True)
    os.replace(tmp, mp4)
    vfov = float(np.median([f["fov"] for f in fr]))
    clip = dict(file=f"generated/{a.name}.mp4", t0=fr[0]["t"], t1=fr[-1]["t"], fps=fps, pose="chase", vfov=round(vfov, 3),
                ego="free", vehicles="overlay", provenance="below", generator="difix_ref (MPS, pipeline/genfill/mac.py)")
    gj = scene / "generated.json"
    doc = J(gj) if gj.exists() else {"clips": []}
    doc["clips"] = sorted([c for c in doc["clips"] if c["file"] != clip["file"]] + [clip], key=lambda c: c["t0"])
    gj.write_text(json.dumps(doc, indent=1))
    print("encoded", mp4, round(mp4.stat().st_size / 1e6, 2), "MB", clip, flush=True)


# ------------------------------------------------------------------ sheets
def label(img, text):
    im = np.ascontiguousarray(img.copy())
    cv2.putText(im, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(im, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def sheets(a):
    from pipeline.lite.common import save_small_png
    out = Path(a.out)
    meta = J(out / "frames.json")
    fr = meta["frames"]
    rep = Path(a.report)
    small = lambda x: cv2.resize(x, (512, 288), interpolation=cv2.INTER_AREA)  # noqa: E731
    step = max(1, int(round(a.every * meta["fps"])))
    rows = []
    for f in fr[::step][:4]:
        nm = f"{f['n']:04d}.png"
        F = rgb(out / a.tag / nm)
        p = cv2.imread(str(out / (a.tag + "-prov") / nm), 0)
        vis = np.zeros_like(F)
        vis[p == 0] = (60, 200, 90)
        vis[p == 1] = (230, 170, 60)
        vis[p == 2] = (220, 60, 70)
        rows.append(np.hstack([label(small(rgb(out / "render" / nm)), f"viewer render {f['t']:.1f} s"),
                               label(small(F), "Difix-ref on the Mac"),
                               label(small((0.45 * F + 0.55 * vis).astype(np.uint8)), "green observed, amber repaired, red filled")]))
    p, kb = save_small_png(np.vstack(rows)[:, :, ::-1], rep / f"{a.prefix}-{a.name}-contact.png", max_kb=390)
    print("sheet", p, round(kb), "kB")
    # one frame at full size, render | fixed (the detail sheet)
    f = fr[len(fr) // 2]
    nm = f"{f['n']:04d}.png"
    crop = lambda x: x[meta["size"][1] // 4: meta["size"][1] // 4 + 288, meta["size"][0] // 4: meta["size"][0] // 4 + 512]  # noqa: E731
    img = np.hstack([label(crop(rgb(out / "render" / nm)), f"render {f['t']:.1f} s (1:1 crop)"), label(crop(rgb(out / a.tag / nm)), "fixed")])
    p, kb = save_small_png(img[:, :, ::-1], rep / f"{a.prefix}-{a.name}-detail.png", max_kb=390)
    print("sheet", p, round(kb), "kB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("frames")
    p.add_argument("out")
    p.add_argument("--scene-dir", required=True)
    p.add_argument("--t0", type=float, required=True)
    p.add_argument("--t1", type=float, required=True)
    p.add_argument("--size", default="1024x576")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--query", default="")
    p.add_argument("--twopass", action="store_true", help="MACGEN's capture (render pass, then mask pass)")
    p = sub.add_parser("fix")
    p.add_argument("out")
    p.add_argument("--root", required=True, help="the build root (data/drive/frames/front/*.jpg + cams/front.json)")
    p.add_argument("--tag", default="final")
    p.add_argument("--timestep", type=int, default=199)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--ff-in", type=float, default=0.5)
    p.add_argument("--ff-out", type=float, default=0.5)
    p.add_argument("--agree-tol", type=float, default=12.0)
    p.add_argument("--pred-gain", type=float, default=0.25)
    p.add_argument("--hold", type=float, default=2.0)
    p.add_argument("--ref-mode", default="pose", choices=["pose", "time"], help="reference by viewpoint (MACGEN2) or nearest time (MACGEN)")
    p.add_argument("--no-clean", action="store_true", help="keep the reference's movers (MACGEN)")
    p.add_argument("--follow", action="store_true", help="run alongside `frames` (waits for each frame)")
    p.add_argument("--n0", type=int, default=0)
    p.add_argument("--n1", type=int, default=None)
    p = sub.add_parser("flicker")
    p.add_argument("out")
    p.add_argument("tags", nargs="*")
    p.add_argument("--n0", type=int, default=0)
    p.add_argument("--n1", type=int, default=None)
    p = sub.add_parser("lanecheck")
    p.add_argument("out")
    p.add_argument("tags", nargs="*")
    p.add_argument("--lanes", required=True)
    p.add_argument("--every", type=int, default=5)
    p.add_argument("--n0", type=int, default=0)
    p.add_argument("--n1", type=int, default=None)
    p = sub.add_parser("encode")
    p.add_argument("out")
    p.add_argument("--scene-dir", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--tag", default="final")
    p = sub.add_parser("sheets")
    p.add_argument("out")
    p.add_argument("--name", required=True)
    p.add_argument("--tag", default="final")
    p.add_argument("--every", type=float, default=3.0)
    p.add_argument("--prefix", default="macgen")
    p.add_argument("--report", default=str(REPO / "pipeline/lite/report"))
    a = ap.parse_args()
    dict(frames=frames, fix=fix, flicker=flicker, encode=encode, sheets=sheets, lanecheck=lanecheck)[a.cmd](a)


if __name__ == "__main__":
    main()
