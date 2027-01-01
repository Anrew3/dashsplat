"""Synthetic dev drive for the map layer: a GPS track built from a chain of OSM ways and a minimal `$RS`
(data/drive/timeline.npz + meta.json + poses/ego.npz). There is no camera data; the point is a public, well-mapped
location with a known origin so the map pipeline and viewer can be developed and the alignment unit-tested.

Dev location (public data only): El Camino Real (OSM highway=primary, 3-5 lanes each way, eastbound carriageway)
in Sunnyvale, California, USA, from about 37.3522 N 122.0004 W eastwards for ~1 km.
"""
import json
import math
import os

import numpy as np

from .geo import ENU


def chain_ways(roads, start_id, length_m, enu):
    """Follow one-way OSM ways end-to-start from `start_id` until `length_m` metres are collected. Returns the
    joined polyline in ENU and the way ids used."""
    by_start = {}
    for r in roads:
        by_start.setdefault((round(r['pts'][0][0], 6), round(r['pts'][0][1], 6)), []).append(r)
    cur = next(r for r in roads if r['id'] == start_id)
    used, pts, total = [], [], 0.0
    while cur is not None and total < length_m:
        used.append(cur['id'])
        xy = np.stack(enu.to_enu(np.array([p[0] for p in cur['pts']]), np.array([p[1] for p in cur['pts']])), 1)
        if pts:
            xy = xy[1:]
        for p in xy:
            if pts:
                total += float(np.hypot(*(p - pts[-1])))
            pts.append(p)
        end = (round(cur['pts'][-1][0], 6), round(cur['pts'][-1][1], 6))
        nxt = [r for r in by_start.get(end, []) if r['highway'] == cur['highway'] and r['id'] not in used]
        cur = nxt[0] if nxt else None
    return np.array(pts), used


def resample(poly, step):
    seg = np.hypot(*np.diff(poly, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    q = np.arange(0, s[-1], step)
    return np.stack([np.interp(q, s, poly[:, 0]), np.interp(q, s, poly[:, 1])], 1), q


def write_rs(rs, poly_enu, enu, speed=10.0, hz=10.0, lane_offset=0.0, gps_noise=0.0, seed=0):
    """Write a synthetic `$RS`: timeline.npz (t, x, y, yaw, speed, gps_x, gps_y, lat, lon, heading), meta.json
    with origin_lat/origin_lon, poses/ego.npz (T_world_ego, ENU origin = first point). lane_offset shifts the
    track to the right of the way (m)."""
    p, s = resample(poly_enu, speed / hz)
    tang = np.gradient(p, axis=0)
    yaw = np.unwrap(np.arctan2(tang[:, 1], tang[:, 0]))
    right = np.stack([np.sin(yaw), -np.cos(yaw)], 1)
    p = p + right * lane_offset
    p = p - p[0]  # ENU origin = first front frame (as the real pipeline)
    n = len(p)
    t = np.arange(n) / hz
    rng = np.random.default_rng(seed)
    gps = p + (rng.normal(0, gps_noise, p.shape) if gps_noise else 0)
    lat, lon = enu.to_ll(gps[:, 0], gps[:, 1])
    heading = np.unwrap((math.pi / 2 - yaw))
    d = os.path.join(rs, 'data', 'drive')
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, 'timeline.npz'), t=t, x=p[:, 0], y=p[:, 1], yaw=yaw, speed=np.full(n, speed),
             heading=heading, gps_x=gps[:, 0], gps_y=gps[:, 1], lat=lat, lon=lon)
    json.dump({'fps': hz, 'origin_lat': float(lat[0]), 'origin_lon': float(lon[0]), 'duration_s': float(t[-1]),
               'distance_m': float(s[-1]), 'synthetic': True}, open(os.path.join(d, 'meta.json'), 'w'), indent=1)
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, 0, 0] = np.cos(yaw); T[:, 0, 1] = -np.sin(yaw); T[:, 1, 0] = np.sin(yaw); T[:, 1, 1] = np.cos(yaw)
    T[:, 0, 3] = p[:, 0]; T[:, 1, 3] = p[:, 1]
    os.makedirs(os.path.join(rs, 'poses'), exist_ok=True)
    np.savez(os.path.join(rs, 'poses', 'ego.npz'), t=t, T_world_ego=T)
    return dict(n=n, length=float(s[-1]), origin=(float(lat[0]), float(lon[0])))


def drape_on_terrain(rs, scene):
    """The synthetic poses are flat; put the car on the DEM terrain of an already built `<scene>/mapdata` so the
    dev drive follows the real road profile (ego z = terrain z, relative to the drive origin). Rewrites
    poses/ego.npz z. Real drives never need this: their poses carry z."""
    md = json.load(open(os.path.join(scene, 'mapdata', 'mapdata.json')))
    t = md['terrain']
    q = np.fromfile(os.path.join(scene, 'mapdata', t['file']), '<i2').reshape(t['rows'], t['cols'])
    z = t['zmin'] + q * t['scale'] - md['shift']['z']
    ego = np.load(os.path.join(rs, 'poses', 'ego.npz'))
    T = ego['T_world_ego'].copy()
    from scipy.ndimage import map_coordinates
    fx = (T[:, 0, 3] - t['x0']) / t['cell']
    fy = (T[:, 1, 3] - t['y0']) / t['cell']
    T[:, 2, 3] = map_coordinates(z, [fy, fx], order=1, mode='nearest')
    np.savez(os.path.join(rs, 'poses', 'ego.npz'), t=ego['t'], T_world_ego=T)
    return T[:, 2, 3]


def write_drive_json(rs, scene, z=None):
    """Minimal viewer scene (drive.json) from the synthetic $RS, so the map layer can be shown without footage."""
    zz = np.load(os.path.join(rs, 'data', 'drive', 'timeline.npz'))
    meta = json.load(open(os.path.join(rs, 'data', 'drive', 'meta.json')))
    os.makedirs(scene, exist_ok=True)
    n = len(zz['t'])
    z = np.zeros(n) if z is None else z
    d = dict(fps=meta['fps'], duration=float(zz['t'][-1]), origin=dict(lat=meta['origin_lat'], lon=meta['origin_lon']),
             t=np.round(zz['t'], 3).tolist(), x=np.round(zz['x'], 3).tolist(), y=np.round(zz['y'], 3).tolist(),
             z=np.round(z, 3).tolist(), yaw=np.round(zz['yaw'], 4).tolist(), speed=np.round(zz['speed'], 3).tolist())
    json.dump(d, open(os.path.join(scene, 'drive.json'), 'w'))
