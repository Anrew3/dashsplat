#!/usr/bin/env python3
"""Write scene/<name>/drive.json for the viewer from the master timeline (and refined poses when present)."""
import argparse, json, os
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('root'); parser.add_argument('name'); parser.add_argument('--poses', default=None, help='Trajectory NPZ, relative to root or absolute')
parser.add_argument('--out', default=None, help='scene folder (default <root>/scene/<name>)')
parser.add_argument('--place', default=None, help='place label shown in the viewer HUD (default: none, hidden)')
args = parser.parse_args(); root, name = args.root, args.name
tl = np.load(os.path.join(root, 'data/drive/timeline.npz'))
meta = json.load(open(os.path.join(root, 'data/drive/meta.json')))
t = tl['t']; n = len(t)
x, y, yaw = tl['x'], tl['y'], tl['yaw']
z = np.zeros(n); pitch = np.zeros(n); roll = np.zeros(n)
ego = os.path.join(root, args.poses or 'poses/ego.npz')
if args.poses is not None and not os.path.isfile(ego): raise FileNotFoundError(ego)
if os.path.exists(ego):
    p = np.load(ego); T = p['T_world_ego']; tp = p['t']
    R = T[:, :3, :3]
    yaw_p = np.unwrap(np.arctan2(R[:, 1, 0], R[:, 0, 0]))
    pitch_p = -np.arcsin(np.clip(R[:, 2, 0], -1, 1))
    roll_p = np.arctan2(R[:, 2, 1], R[:, 2, 2])
    x, y, z = (np.interp(t, tp, T[:, i, 3]) for i in range(3))
    yaw, pitch, roll = (np.interp(t, tp, a) for a in (yaw_p, pitch_p, roll_p))
r = lambda a, d: [round(float(v), d) for v in a]
# Sources without GPS (hf_dataset, video_only) have no origin / lat / lon and video-only has no CAN signals:
# origin is then 0, 0 (the viewer needs the key; it is only compared between scenes) and missing arrays are left out.
gps = 'origin_lat' in meta and 'lat' in tl.files
if 'speed' in tl.files:
    speed = tl['speed']
else:  # video-only before VO wrote a speed: from the path
    speed = np.gradient(np.cumsum(np.r_[0, np.hypot(np.diff(x), np.diff(y))]), t)
out = {'fps': meta['fps'], 'duration': float(t[-1]),
       'origin': {'lat': meta['origin_lat'], 'lon': meta['origin_lon']} if gps else {'lat': 0.0, 'lon': 0.0},
       't': r(t, 4), 'x': r(x, 3), 'y': r(y, 3), 'z': r(z, 3), 'yaw': r(yaw, 5), 'pitch': r(pitch, 5), 'roll': r(roll, 5),
       'speed': r(speed, 3)}
if args.place is not None: out['place'] = args.place   # builds write none unless known: the HUD hides the label
if 'steer' in tl.files: out['steer'] = r(tl['steer'], 1)
for k in ('ap', 'brake', 'blink_l', 'blink_r', 'gear'):
    if k in tl.files: out[k] = [int(v) for v in np.nan_to_num(tl[k], nan=-1)]
if gps: out['lat'], out['lon'] = r(tl['lat'], 7), r(tl['lon'], 7)
d = args.out or os.path.join(root, 'scene', name); os.makedirs(d, exist_ok=True)
json.dump(out, open(os.path.join(d, 'drive.json'), 'w'), separators=(',', ':'))
print('wrote', os.path.join(d, 'drive.json'), n, 'samples')
