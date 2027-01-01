#!/usr/bin/env python3
"""Ingest adapter for the Hugging Face "tesla-fsd-drive-5min" dataset (CC BY 4.0, credit
"cfahlgren1/tesla-fsd-drive-5min"): 6 cameras, 36 fps, 1-minute MP4 clips, parquet telemetry, no SEI, no GPS.

Builds the same $RS layout pipeline/ingest/ingest.py writes, but lightweight:
  data/drive/timeline.npz         front clock (one row per front frame): t, seq, x, y, yaw, speed, ...
  data/drive/cams/<cam>.json      full per-frame tables (n = running index per camera over the whole dataset,
                                  rows {n, clip, idx, pts, seq, t, ego_x, ego_y, ego_yaw, ego_speed}; pts = idx)
  data/drive/meta.json
  poses/ego.npz                   planar dead-reckoned T_world_ego per front frame (z = 0, roll = pitch = 0)
  depth/keyframes.json            same schema as pipeline/depth/keyframes.py
  data/drive/frames/<cam>/<n:06d>.jpg   KEYFRAMES ONLY inside --t0..--t1

Conventions: t = (frame_seq_no - first front seq) / 36 (shared clock across cameras and clips; frame_index in an
MP4 is local to that file). World = x forward at t = 0, y left, z up; yaw = counter-clockwise (left turn
positive). Dataset heading_change_deg is clockwise-positive and relative to the first front frame, so
yaw = -radians(heading_change_deg). Position is dead reckoned from vehicle_speed_mps along that yaw, so it
drifts (no GPS) and has no height.

The dataset is an untrusted download: it is only read as data (pyarrow/pandas, PyAV decoding).
"""
import argparse, json, math, os, sys, time
import numpy as np

CAMS = ['front', 'back', 'left_repeater', 'right_repeater', 'left_pillar', 'right_pillar']
FPS = 36.0
Q_STATIONARY, Q_GAP = 1, 4  # quality_flag bits, same meaning as pipeline/poses


# ----------------------------------------------------------------------------- pure functions (unit tested)
def dead_reckon(t, speed, heading_change_deg):
    """Planar dead reckoning. Returns x, y, yaw (rad, CCW, unwrapped) starting at 0,0,0.
    Trapezoidal in speed and yaw, so a constant-curvature arc is integrated exactly enough."""
    t = np.asarray(t, float)
    yaw = -np.unwrap(np.radians(np.asarray(heading_change_deg, float)))
    yaw = yaw - yaw[0]
    v = np.asarray(speed, float)
    dt = np.diff(t)
    vm = 0.5 * (v[1:] + v[:-1])
    ym = 0.5 * (yaw[1:] + yaw[:-1])
    x = np.concatenate([[0.0], np.cumsum(vm * dt * np.cos(ym))])
    y = np.concatenate([[0.0], np.cumsum(vm * dt * np.sin(ym))])
    return x, y, yaw


def quality_flags(t, speed):
    q = np.zeros(len(t), np.uint8)
    q[np.abs(speed) < 0.05] |= Q_STATIONARY
    gap = np.diff(t) > 1.5 / FPS
    q[1:][gap] |= Q_GAP
    return q


def select_keyframes(t, odo, speed, t0, t1, step=1.0, stopped_hz=1.0, slow_mps=1.0):
    """Same rule as pipeline/depth/keyframes.py select(): a 'distance' keyframe every `step` metres of travel,
    plus a 'time' keyframe every 1/stopped_hz s while speed < slow_mps. Returns [(row index, kind)]."""
    out, last_o, last_t = [], None, None
    for i in np.nonzero((t >= t0) & (t <= t1))[0]:
        kind = None
        if last_o is None or odo[i] - last_o >= step:
            kind, last_o = 'distance', odo[i]
        elif speed[i] < slow_mps and stopped_hz > 0 and (last_t is None or t[i] - last_t >= 1.0 / stopped_hz - 1e-3):
            kind = 'time'
        if kind:
            out.append((int(i), kind))
            last_t = t[i]
    return out


def nearest_frame(table_t, t):
    """Index of the frame whose time is closest to t."""
    i = int(np.searchsorted(table_t, t))
    i = min(max(i, 1), len(table_t) - 1)
    return i - 1 if abs(table_t[i - 1] - t) <= abs(table_t[i] - t) else i


# ----------------------------------------------------------------------------- builders
def check_monotonic(t, what):
    t = np.asarray(t, float)
    if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError(f'{what} is not strictly monotonic')


def _finite(t, v, what, max_frac=0.01):
    """v with isolated non-finite samples filled by interpolation over t (warns); error above max_frac."""
    v = np.asarray(v, float)
    bad = ~np.isfinite(v)
    if not bad.any():
        return v
    if bad.mean() > max_frac or bad.all():
        raise ValueError(f'{what}: {bad.sum()} of {len(v)} samples are not finite (> {max_frac:.0%})')
    import warnings
    warnings.warn(f'{what}: interpolating {bad.sum()} non-finite sample(s)')
    v = v.copy()
    v[bad] = np.interp(t[bad], t[~bad], v[~bad])
    return v


def write_planar_poses(out, t, x, y, yaw, speed):
    """poses/ego.npz from a planar dead-reckoned track (also used by pipeline/build for SEI telemetry).
    Returns the planar odometer."""
    os.makedirs(os.path.join(out, 'poses'), exist_ok=True)
    # poses/ego.npz: planar, z = 0. sigmas are crude dead-reckoning growth proxies (1 % of distance, 0.2 deg/min),
    # n_tracks = 0 because no image tracks were used.
    odo = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.tile(np.eye(4), (len(t), 1, 1))
    T[:, 0, 0], T[:, 0, 1], T[:, 1, 0], T[:, 1, 1] = c, -s, s, c
    T[:, 0, 3], T[:, 1, 3] = x, y
    np.savez(os.path.join(out, 'poses/ego.npz'), t=t, T_world_ego=T, sigma_pos=0.05 + 0.01 * odo,
             sigma_rot=np.radians(0.2) * (1 + t / 60.0), n_tracks=np.zeros(len(t), np.int32),
             quality_flag=quality_flags(t, speed))
    return odo


def build_tables(src, out):
    import pandas as pd
    tel = pd.read_parquet(os.path.join(src, 'data/telemetry.parquet')).sort_values('frame_seq_no')
    cf = pd.read_parquet(os.path.join(src, 'data/camera_frames.parquet'))
    seq = tel['frame_seq_no'].to_numpy(np.int64)
    seq0 = int(seq[0])
    t = (seq - seq0) / FPS
    check_monotonic(t, 'telemetry time')
    speed = _finite(t, tel['vehicle_speed_mps'].to_numpy(float), 'vehicle_speed_mps')
    hc = _finite(t, tel['heading_change_deg'].to_numpy(float), 'heading_change_deg')
    x, y, yaw = dead_reckon(t, speed, hc)
    g = lambda k: tel[k].to_numpy(float)
    gear = tel['gear'].map({'park': 0, 'drive': 1, 'reverse': 2, 'neutral': 3}).fillna(-1).to_numpy(float)
    ap = tel['autopilot_state'].map({'none': 0, 'self_driving': 1, 'autosteer': 2, 'tacc': 3}).fillna(-1).to_numpy(float)
    d = os.path.join(out, 'data/drive')
    os.makedirs(os.path.join(d, 'cams'), exist_ok=True)
    os.makedirs(os.path.join(out, 'poses'), exist_ok=True)
    np.savez(os.path.join(d, 'timeline.npz'), t=t, seq=seq, x=x, y=y, yaw=yaw, speed=speed,
             heading=-yaw,  # clockwise relative heading, = heading_change_deg in radians (unwrapped)
             steer=g('steering_wheel_angle_deg'), ax=g('linear_acceleration_mps2_x'),
             ay=g('linear_acceleration_mps2_y'), az=g('linear_acceleration_mps2_z'), ap=ap, gear=gear,
             brake=tel['brake_applied'].to_numpy(float), accel_pedal=g('accelerator_pedal_position'),
             blink_l=tel['blinker_on_left'].to_numpy(float), blink_r=tel['blinker_on_right'].to_numpy(float))
    odo = write_planar_poses(out, t, x, y, yaw, speed)
    sizes, tables = {}, {}
    for cam in CAMS:
        c_ = cf[cf.camera == cam].sort_values('frame_seq_no', kind='stable')
        cs = c_['frame_seq_no'].to_numpy(np.int64)
        tc = (cs - seq0) / FPS
        check_monotonic(tc, f'{cam} frame time')
        rows = [dict(n=n, clip=cl, idx=int(ix), pts=int(ix), seq=int(sq), t=float(tt),
                     ego_x=float(ex), ego_y=float(ey), ego_yaw=float(ey_), ego_speed=float(es))
                for n, (cl, ix, sq, tt, ex, ey, ey_, es) in enumerate(zip(
                    c_['clip_id'], c_['frame_index'], cs, tc,
                    np.interp(tc, t, x), np.interp(tc, t, y), np.interp(tc, t, yaw), np.interp(tc, t, speed)))]
        json.dump(rows, open(os.path.join(d, 'cams', cam + '.json'), 'w'))
        tables[cam] = (rows, tc)
    for line in open(os.path.join(src, 'videos/metadata.jsonl')):
        m = json.loads(line)
        sizes[m['camera']] = [m['width'], m['height']]
    clips = sorted(cf.clip_id.unique())
    json.dump({'fps': FPS, 'seq0': seq0, 'sizes': sizes, 'cams': CAMS, 'clips': clips,
               'duration_s': float(t[-1]), 'distance_m': float(odo[-1]), 'source': 'cfahlgren1/tesla-fsd-drive-5min',
               'license': 'CC BY 4.0', 'note': 'planar dead reckoning from speed + heading_change_deg, no GPS'},
              open(os.path.join(d, 'meta.json'), 'w'), indent=1)
    return dict(t=t, seq=seq, x=x, y=y, yaw=yaw, speed=speed, odo=odo, tables=tables)


def write_keyframes(out, B, t0, t1, step, stopped_hz, slow_mps, cams=None):
    """cams defaults to the dataset's six; B['tables'][cam] = (rows, times). Frame numbers are the rows' n."""
    cams = cams or CAMS
    sel = select_keyframes(B['t'], B['odo'], B['speed'], t0, t1, step, stopped_hz, slow_mps)
    frames = {}
    for cam in cams:
        rows, tc = B['tables'][cam]
        have, max_dt = {}, 0.0
        for i, kind in sel:
            j = nearest_frame(tc, B['t'][i])
            n = int(rows[j]['n'])
            max_dt = max(max_dt, abs(tc[j] - B['t'][i]))
            e = dict(n=n, t=float(tc[j]), odo=round(float(B['odo'][i]), 3), speed=round(float(B['speed'][i]), 2), kind=kind)
            if cam != 'front':
                e['t_key'] = float(B['t'][i])
            have.setdefault(n, e)
        frames[cam] = [have[k] for k in sorted(have)]
        print(f'  {cam}: {len(frames[cam])} keyframes, max |dt| to front keyframe {max_dt * 1000:.1f} ms')
    os.makedirs(os.path.join(out, 'depth'), exist_ok=True)
    kf = dict(version=1, frames=frames, selections=[dict(
        t0=t0, t1=t1, step_m=step, stopped_hz=stopped_hz, slow_mps=slow_mps, time_only=False, cams=cams,
        rule='distance: front-clock travel >= step since previous distance keyframe; time: while speed < slow_mps, '
             '>= 1/stopped_hz since previous keyframe; other cameras take the frame nearest in time')],
        kinds={'distance': 'every --step m of travel; use for static maps',
               'time': 'time-based while slow or stopped; static-map builders can skip, moving-object work uses'})
    json.dump(kf, open(os.path.join(out, 'depth/keyframes.json'), 'w'), indent=1)
    return kf


def extract_frames(src, out, kf, quality=90):
    """Decode each (camera, clip) MP4 once, sequentially, keep only keyframe indices. Returns bytes written."""
    import av, cv2
    total = 0
    for cam in CAMS:
        rows = json.load(open(os.path.join(out, 'data/drive/cams', cam + '.json')))
        want = {}
        for e in kf['frames'][cam]:
            r = rows[e['n']]
            want.setdefault(r['clip'], {})[r['idx']] = e['n']
        dst = os.path.join(out, 'data/drive/frames', cam)
        os.makedirs(dst, exist_ok=True)
        for clip, idxs in sorted(want.items()):
            todo = {i: n for i, n in idxs.items() if not os.path.exists(os.path.join(dst, f'{n:06d}.jpg'))}
            if not todo:
                continue
            last = max(todo)
            with av.open(os.path.join(src, 'videos', clip, cam + '.mp4')) as con:
                st = con.streams.video[0]
                st.thread_type, st.thread_count = 'AUTO', 2
                for i, fr in enumerate(con.decode(st)):
                    if i in todo:
                        p = os.path.join(dst, f'{todo[i]:06d}.jpg')
                        cv2.imwrite(p, fr.to_ndarray(format='bgr24'), [cv2.IMWRITE_JPEG_QUALITY, quality])
                        total += os.path.getsize(p)
                    if i >= last:
                        break
        print(f'  {cam}: frames done, {total / 1e6:.0f} MB so far', flush=True)
    return total


def trajectory_png(out, B, kf, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    m = B['t'] <= kf['frames']['front'][-1]['t'] + 1.0  # only the ingested window
    x, y, v = B['x'][m], B['y'][m], B['speed'][m]
    pts = np.stack([x, y], 1)[:, None]
    lc = LineCollection(np.concatenate([pts[:-1], pts[1:]], 1), array=v[:-1], cmap='viridis', linewidths=3)
    fig, ax = plt.subplots(figsize=(7, 7), dpi=90)
    ax.add_collection(lc)
    k = np.array([[B['x'][np.searchsorted(B['t'], e['t'])], B['y'][np.searchsorted(B['t'], e['t'])]]
                  for e in kf['frames']['front']])
    ax.plot(k[:, 0], k[:, 1], 'r.', ms=3, label=f'{len(k)} front keyframes')
    ax.plot(x[0], y[0], 'ko', label='start')
    ax.autoscale(); ax.set_aspect('equal'); ax.grid(alpha=.3)
    ax.set_xlabel('x forward at t=0 (m)'); ax.set_ylabel('y left (m)')
    ax.set_title('hf5min dead-reckoned path, colour = speed (m/s)')
    fig.colorbar(lc, ax=ax, shrink=.7, label='m/s'); ax.legend(loc='best')
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def contact_sheet(out, kf, path, which=None, width=520):
    import cv2
    from PIL import Image, ImageDraw
    fr = kf['frames']
    mid = which if which is not None else len(fr['front']) // 2
    tiles = []
    for cam in CAMS:
        e = fr[cam][mid]
        im = cv2.imread(os.path.join(out, 'data/drive/frames', cam, f"{e['n']:06d}.jpg"))
        im = cv2.resize(im, (width, int(im.shape[0] * width / im.shape[1])), interpolation=cv2.INTER_AREA)
        pi = Image.fromarray(im[:, :, ::-1])
        rows = json.load(open(os.path.join(out, 'data/drive/cams', cam + '.json')))
        ImageDraw.Draw(pi).text((6, 6), f"{cam} n={e['n']} seq={rows[e['n']]['seq']} t={e['t']:.3f}", fill=(255, 255, 0))
        tiles.append(pi)
    h = max(t.height for t in tiles)
    sheet = Image.new('RGB', (width * 3, h * 2))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % 3) * width, (i // 3) * h))
    sheet = sheet.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    sheet.save(path, optimize=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--src', default=os.path.expanduser("~/orca/datasets/tesla-fsd-drive-5min"))
    ap.add_argument('--out', required=True, help='install root $RS')
    ap.add_argument('--t0', type=float, default=0.0)
    ap.add_argument('--t1', type=float, default=110.0)
    ap.add_argument('--step', type=float, default=1.0, help='metres between distance keyframes')
    ap.add_argument('--stopped-hz', type=float, default=1.0)
    ap.add_argument('--slow-mps', type=float, default=1.0)
    ap.add_argument('--jpeg-quality', type=int, default=90)
    ap.add_argument('--trajectory-png', help='write the speed-coloured trajectory preview here')
    ap.add_argument('--contact-png', help='write a 6-camera contact sheet of the middle keyframe here')
    a = ap.parse_args(argv)
    t_start = time.time()
    B = build_tables(a.src, a.out)
    kf = write_keyframes(a.out, B, a.t0, a.t1, a.step, a.stopped_hz, a.slow_mps)
    nbytes = extract_frames(a.src, a.out, kf, a.jpeg_quality)
    print(f'JPEG bytes written: {nbytes} ({nbytes / 1e6:.0f} MB); wall {time.time() - t_start:.0f} s')
    if a.trajectory_png:
        trajectory_png(a.out, B, kf, a.trajectory_png)
    if a.contact_png:
        contact_sheet(a.out, kf, a.contact_png)


if __name__ == '__main__':
    main()
