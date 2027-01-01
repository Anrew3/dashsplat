"""Identify which camera recorded each unlabelled MP4 (Tesla mobile-app exports name files by start time only).

Image cues only. No file metadata is read: container tags, including the QuickTime location tag, are never
touched (PyAV opens the file and only the video stream is decoded). A dozen frames spread over the clip are
decoded at 1/4 size:

  body_left / body_right / body_bottom   fraction of a border band (left / right 14 % of the width over the
        middle rows, bottom 12 % of the height) whose pixels hardly change over the clip while the image centre
        does: bodywork and mirrors (repeaters), the hood (front), bumper / plate frame (back).
  flow_radial   median radial component of the optical flow between frames ~1/12 s apart, relative to the image
        centre, in units of the median flow magnitude: > 0 the scene expands (looking forward while driving
        forward), < 0 it contracts (looking backward).

Per-camera scores are linear in these cues and the assignment that maximises their sum is chosen (all
permutations, four files). The table and the margin to the second-best assignment are printed; the user can
override with `--cams cam=FILE,...`. Needs the car to move during the clip.
"""
import itertools
from pathlib import Path

import numpy as np

HW3_APP = ["front", "back", "left_repeater", "right_repeater"]


def _frames(path, n=14, scale=4):
    import av
    import cv2
    out = {}
    with av.open(str(path)) as con:  # video stream only; container metadata is never read
        st = con.streams.video[0]
        st.thread_count = 2
        fps = float(st.average_rate or 24)
        total = st.frames or (int(float(st.duration * st.time_base) * fps) if st.duration else 720)
        gap = max(1, int(round(fps / 12)))
        want = sorted(set(np.linspace(int(total * 0.15), int(total * 0.9), n).astype(int).tolist()))
        need = set(want) | {w + gap for w in want}
        last = max(need)
        for i, fr in enumerate(con.decode(st)):
            if i in need:
                g = cv2.cvtColor(fr.to_ndarray(format="bgr24"), cv2.COLOR_BGR2GRAY)
                out[i] = cv2.resize(g, (g.shape[1] // scale, g.shape[0] // scale), interpolation=cv2.INTER_AREA)
            if i >= last:
                break
        size = (st.width, st.height)
    return out, want, gap, size


def cues(path):
    import cv2
    d, want, gap, size = _frames(path)
    stack = np.stack([d[i] for i in want if i in d]).astype(np.float32)
    sd = stack.std(0)
    h, w = sd.shape
    moving = float(np.median(sd[h // 4:3 * h // 4, w // 4:3 * w // 4]))
    static = sd < max(4.0, 0.25 * moving)
    bw, bh = int(0.14 * w), int(0.12 * h)
    rows = slice(h // 4, h - bh)
    c = dict(body_left=float(static[rows, :bw].mean()), body_right=float(static[rows, w - bw:].mean()),
             body_bottom=float(static[h - bh:, bw:w - bw].mean()), scene_sd=moving)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rx, ry = xx - w / 2, yy - h / 2
    rn = np.hypot(rx, ry) + 1e-6
    rad = []
    for i in want:
        if i not in d or i + gap not in d:
            continue
        f = cv2.calcOpticalFlowFarneback(d[i], d[i + gap], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag = np.hypot(f[..., 0], f[..., 1])
        ok = (~static) & (mag > 0.3)
        if ok.sum() < 100:
            continue
        rad.append(np.median(((f[..., 0] * rx + f[..., 1] * ry) / rn)[ok]) / np.median(mag[ok]))
    c["flow_radial"] = float(np.median(rad)) if rad else 0.0
    c["flow_pairs"] = len(rad)
    c["size"] = list(size)
    return c


def score(c, cam):
    side = c["body_left"] - c["body_right"]
    if cam == "front":
        return 2.0 * c["flow_radial"] + 0.5 * c["body_bottom"] - abs(side)
    if cam == "back":
        return -2.0 * c["flow_radial"] + 0.5 * c["body_bottom"] - abs(side)
    if cam == "left_repeater":
        return 2.0 * side
    if cam == "right_repeater":
        return -2.0 * side
    raise ValueError(cam)


def assign(C, cams):
    """Best and second-best assignment of cue sets C (one per file) to cams. Returns (perm, margin)."""
    S = np.array([[score(c, cam) for cam in cams] for c in C])
    tots = sorted(((sum(S[i, p[i]] for i in range(len(C))), p) for p in itertools.permutations(range(len(cams)))),
                  reverse=True)
    margin = float(tots[0][0] - tots[1][0]) if len(tots) > 1 else float("inf")
    return tots[0][1], margin


def identify(files, cams=HW3_APP):
    """files: list of Paths. Returns (mapping cam -> file name, table rows, margin)."""
    if len(files) != len(cams):
        raise SystemExit(f"camera identification: {len(files)} videos for {len(cams)} cameras {cams}; "
                         "pass --cams cam=FILE,... to name them")
    C = [cues(f) for f in files]
    perm, margin = assign(C, cams)
    mapping = {cams[perm[i]]: Path(f).name for i, f in enumerate(files)}
    rows = [dict(file=Path(f).name, camera=cams[perm[i]],
                 **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in C[i].items()})
            for i, f in enumerate(files)]
    return mapping, rows, margin


def print_table(rows, margin, log=print, override=False):
    log("camera map" + (" (from --cams)" if override else
                        " from image cues (confirm, or override with --cams cam=FILE,...)") + ":")
    log(f"  {'file':30s} {'camera':15s} {'body L / R / bottom':20s} {'flow radial':>11s}")
    for r in rows:
        cue = (f"{r['body_left']:.2f} / {r['body_right']:.2f} / {r['body_bottom']:.2f}"
               if "body_left" in r else "-")
        fr = f"{r['flow_radial']:+11.2f}" if "flow_radial" in r else f"{'-':>11s}"
        log(f"  {r['file'][:30]:30s} {r['camera']:15s} {cue:20s} {fr}")
    if margin is not None:
        log(f"  margin to the next-best assignment: {margin:.2f}" + ("  (LOW: please confirm)" if margin < 0.5 else ""))
