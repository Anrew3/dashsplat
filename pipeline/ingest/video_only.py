#!/usr/bin/env python3
"""Ingest for camera videos without any telemetry or SEI (first use: Tesla mobile-app exports of an HW3 Model 3,
four 724x470 24 fps H.264 MP4s, about 30 s, recorded together but started up to ~1 s apart).

    python -m pipeline.ingest.video_only --src <dir with the MP4s> --out $RS [--map front=a.MP4,back=b.MP4,...]
        [--sync-png sync.png]

Writes the $RS layout the rest of the pipeline reads (same files and field names as pipeline/ingest/hf_dataset.py):
  data/drive/meta.json                 fps, cams, sizes, sync offsets (no file metadata is read or copied)
  data/drive/timeline.npz              front clock only: t, seq (pipeline/lite/vo.py adds x, y, yaw, speed later)
  data/drive/cams/<cam>.json           rows {n, clip, idx, pts, seq, t}; n = idx = frame index in that MP4
  data/drive/frames/<cam>/<n:06d>.jpg  EVERY frame (the images are small; VO tracks at the full frame rate)
  depth/keyframes.json                 provisional, time based (4 Hz); vo.py rewrites it by distance

Clock: t = 0 at the first front frame; camera c frame i is at t = tau(i) + offset[c].
Frame times are NOT uniform: the cameras run at 36 fps and the app keeps 2 of every 3 frames, so consecutive
24 fps output frames are alternately 1/36 s and 2/36 s apart (image motion between frames alternates about 1:2,
measured on all four files; --pulldown detects the phase from the motion energy). With phase 0,
tau(i) = (3 * (i // 2) + i % 2) / 36. --pulldown 0 gives uniform i / fps.
The initial offset is found by cross-correlating per-frame motion energy (mean absolute difference of consecutive
downsampled frames, masked to the image centre, log, smoothed over 7 frames, differenced over 3 frames and
standardised) against the front's, over +-2 s, with a parabolic sub-frame peak. This is weak (the side views move
differently); pipeline/lite/vo.py (step sync) replaces it with a match of each camera's own yaw rate.

Privacy: the clips are private footage. Only the video stream is decoded; container metadata (QuickTime tags,
including the location tag) is never read, printed or written.
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.ingest.hf_dataset import nearest_frame, select_keyframes  # noqa: E402

# Main agent's identification, verified on frames at 1, 10 and 20 s (see docs/HW3.md "Video-only footage")
DEFAULT_MAP = {"front": "2024-08-23-09-41-45 2.MP4", "left_repeater": "2024-08-23-09-41-45 3.MP4",
               "right_repeater": "2024-08-23-09-41-45.MP4", "back": "2024-08-23-09-41-46.MP4"}
CAMS = ["front", "back", "left_repeater", "right_repeater"]  # pipeline/common/cameras.py HW3_CAMS order


def parse_map(s):
    if not s:
        return dict(DEFAULT_MAP)
    m = dict(kv.split("=", 1) for kv in s.split(","))
    if set(m) != set(CAMS):
        raise SystemExit(f"--map must name exactly {CAMS}")
    return m


def decode(path, dst, quality, log):
    """Decode every frame, write JPEGs, return (n frames, size, motion energy per frame)."""
    import av, cv2
    os.makedirs(dst, exist_ok=True)
    energy, prev, n, size = [], None, 0, None
    with av.open(str(path)) as con:  # only the video stream is touched; container metadata is not read
        st = con.streams.video[0]
        st.thread_type, st.thread_count = "AUTO", 2
        for i, fr in enumerate(con.decode(st)):
            im = fr.to_ndarray(format="bgr24")
            size = (im.shape[1], im.shape[0])
            p = os.path.join(dst, f"{i:06d}.jpg")
            if not os.path.exists(p):
                cv2.imwrite(p, im, [cv2.IMWRITE_JPEG_QUALITY, quality])
            g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (181, 118), interpolation=cv2.INTER_AREA)
            g = g[12:-20, 12:-12].astype(np.float32)  # skip hood / body / rims at the borders
            energy.append(np.nan if prev is None else float(np.abs(g - prev).mean()))
            prev, n = g, i + 1
    e = np.array(energy)
    e[0] = e[1]
    log(f"  {path.name}: {n} frames {size[0]}x{size[1]}")
    return n, size, e


def _sig(e, win=7):
    """Smoothed derivative of log energy. The smoothing removes the encoder's period-2 frame-to-frame
    alternation, which is common to all files and would otherwise lock every offset to whole frame pairs."""
    k = np.ones(win) / win
    le = np.convolve(np.log(e + 0.5), k, mode="same")
    s = le[3:] - le[:-3]
    s = np.convolve(s, k, mode="same")
    s = np.clip((s - s.mean()) / (s.std() + 1e-9), -4, 4)
    return s


def xcorr_offset(ref, sig, fps, max_s=2.0):
    """Offset o (s) such that sig frame i happens at ref time i/fps + o. Returns (o, peak corr, curve)."""
    a, b = _sig(ref), _sig(sig)
    L = int(round(max_s * fps))
    lags = np.arange(-L, L + 1)
    c = np.zeros(len(lags))
    for k, lag in enumerate(lags):  # b[i] vs a[i + lag]
        i0, i1 = max(0, -lag), min(len(b), len(a) - lag)
        if i1 - i0 > 100:
            x, y = a[i0 + lag:i1 + lag], b[i0:i1]
            c[k] = np.corrcoef(x, y)[0, 1]
    k = int(np.argmax(c))
    d = 0.0
    if 0 < k < len(c) - 1:
        den = c[k - 1] - 2 * c[k] + c[k + 1]
        d = 0.5 * (c[k - 1] - c[k + 1]) / den if den < 0 else 0.0
    return (lags[k] + d) / fps, float(c[k]), (lags / fps, c)


def frame_times(n, fps, pulldown=0.0, phase=0):
    """Capture time of output frames 0..n-1 relative to frame 0 (see module doc)."""
    i = np.arange(n)
    if not pulldown:
        return i / fps
    if abs(pulldown / fps - 1.5) > 1e-6:
        raise ValueError("only 36 -> 24 fps (keep 2 of 3) pulldown is supported")
    j = i + phase
    tau = (3 * (j // 2) + j % 2) / pulldown
    return tau - tau[0]


def pulldown_phase(e):
    """0 if frame-to-frame motion energy is small into odd frames (i-1 -> i, i odd), 1 if into even frames;
    returns (phase, ratio small/large)."""
    odd, even = np.nanmedian(e[1::2]), np.nanmedian(e[2::2])
    return (0, odd / even) if odd < even else (1, even / odd)


def write_tables(out, cams_n, offsets, fps, src_map, pulldown=0.0, phases=None):
    d = Path(out) / "data/drive"
    (d / "cams").mkdir(parents=True, exist_ok=True)
    tables = {}
    for cam in CAMS:
        n = cams_n[cam]
        t = frame_times(n, fps, pulldown, (phases or {}).get(cam, 0)) + offsets[cam]
        rows = [dict(n=i, clip=0, idx=i, pts=i, seq=i, t=round(float(t[i]), 6)) for i in range(n)]
        (d / "cams" / f"{cam}.json").write_text(json.dumps(rows))
        tables[cam] = t
    tf = tables["front"]
    np.savez(d / "timeline.npz", t=tf, seq=np.arange(len(tf)))
    return tables


def write_keyframes(out, tables, t_key, kinds, odo=None, speed=None, rule="time"):
    """depth/keyframes.json: front keyframes at the front rows nearest t_key, other cameras nearest in time."""
    frames = {}
    for cam in CAMS:
        tc = tables[cam]
        have = {}
        for j, (tk, kind) in enumerate(zip(t_key, kinds)):
            i = nearest_frame(tc, tk)
            if abs(tc[i] - tk) > 1.0 / 24 + 1e-6 and cam != "front":  # pulldown gaps are up to 2/36 s
                continue  # camera not recording at that time
            e = dict(n=int(i), t=float(tc[i]), odo=round(float(odo[j]), 3) if odo is not None else 0.0,
                     speed=round(float(speed[j]), 2) if speed is not None else 0.0, kind=kind)
            if cam != "front":
                e["t_key"] = float(tk)
            have.setdefault(int(i), e)
        frames[cam] = [have[k] for k in sorted(have)]
    kf = dict(version=1, frames=frames, selections=[dict(rule=rule, cams=CAMS)],
              kinds={"distance": "every --step m of travel; use for static maps",
                     "time": "time-based while slow or stopped (or provisional before VO)"})
    (Path(out) / "depth").mkdir(parents=True, exist_ok=True)
    (Path(out) / "depth/keyframes.json").write_text(json.dumps(kf, indent=1))
    return kf


def keyframes_from_motion(out, tables, t, odo, speed, step=1.0, stopped_hz=1.0, slow_mps=1.0):
    sel = select_keyframes(t, odo, speed, t[0], t[-1], step, stopped_hz, slow_mps)
    idx = [i for i, _ in sel]
    return write_keyframes(out, tables, t[idx], [k for _, k in sel], odo[idx], speed[idx],
                           rule=f"distance every {step} m of VO travel, 1 Hz while < {slow_mps} m/s")


def sync_png(path, curves, offsets, peaks, energies, fps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), dpi=80)
    for cam in CAMS:
        e = energies[cam]
        ax[0].plot(np.arange(len(e)) / fps + offsets[cam], np.log(e + 0.5), lw=1, label=cam)
        if cam != "front":
            lag, c = curves[cam]
            ax[1].plot(lag, c, label=f"{cam}: {offsets[cam] * 1000:+.0f} ms (r={peaks[cam]:.2f})")
    ax[0].set_xlabel("front clock t (s), after sync"); ax[0].set_ylabel("log motion energy"); ax[0].legend(fontsize=8)
    ax[1].set_xlabel("offset (s)"); ax[1].set_ylabel("corr of d/dt log energy vs front"); ax[1].legend(fontsize=8)
    ax[1].grid(alpha=.3)
    fig.suptitle("camera sync by motion-energy cross-correlation")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--map", default="", help="cam=file,... (default: the HW3 Video_1 identification)")
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--jpeg-quality", type=int, default=92)
    ap.add_argument("--no-sync", action="store_true", help="all offsets 0")
    ap.add_argument("--sync-png", type=Path)
    ap.add_argument("--pulldown", type=float, default=36.0, help="sensor fps the app dropped frames from (0: none)")
    a = ap.parse_args(argv)
    t0 = time.time()
    m = parse_map(a.map)
    ns, sizes, en = {}, {}, {}
    for cam in CAMS:
        ns[cam], sizes[cam], en[cam] = decode(a.src / m[cam], a.out / "data/drive/frames" / cam, a.jpeg_quality, print)
    offsets, peaks, curves = {"front": 0.0}, {"front": 1.0}, {}
    for cam in CAMS[1:]:
        if a.no_sync:
            offsets[cam], peaks[cam] = 0.0, float("nan")
            continue
        o, p, curves[cam] = xcorr_offset(en["front"], en[cam], a.fps)
        offsets[cam], peaks[cam] = round(o, 4), round(p, 3)
        print(f"  sync {cam}: offset {o * 1000:+.0f} ms, peak correlation {p:.2f}")
    phases, ratios = {}, {}
    for cam in CAMS:
        phases[cam], ratios[cam] = pulldown_phase(en[cam])
        print(f"  {cam}: pulldown phase {phases[cam]}, short/long interval motion ratio {ratios[cam]:.2f}")
    tables = write_tables(a.out, ns, offsets, a.fps, m, a.pulldown, phases)
    tf = tables["front"]
    tk = np.arange(tf[0], tf[-1], 0.25)
    write_keyframes(a.out, tables, tk, ["time"] * len(tk), rule="provisional 4 Hz (before VO)")
    meta = dict(fps=a.fps, cams=CAMS, sizes={c: list(sizes[c]) for c in CAMS}, frames=ns,
                time_offset_s=offsets, sync_peak_corr=peaks, pulldown_fps=a.pulldown, pulldown_phase=phases,
                pulldown_motion_ratio={c: round(float(r), 3) for c, r in ratios.items()}, duration_s=float(tf[-1]),
                source="video only (no telemetry, no SEI)", files={c: m[c] for c in CAMS},
                sync="motion-energy cross-correlation against the front, see pipeline/ingest/video_only.py",
                note="private footage: container metadata is not read")
    (a.out / "data/drive/meta.json").write_text(json.dumps(meta, indent=1))
    if a.sync_png and curves:
        sync_png(a.sync_png, curves, offsets, peaks, en, a.fps)
    print(f"wrote {a.out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
