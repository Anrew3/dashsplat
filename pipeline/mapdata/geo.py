"""Local ENU projection shared by every mapdata module.

Same equirectangular formula as pipeline/ingest/ingest.py:189 (gx, gy): x east, y north, z up, metres, about the
drive origin (origin_lat, origin_lon of data/drive/meta.json). Over a few kilometres the error against a true
transverse-Mercator projection is far below the 1-5 m GPS error we correct for anyway.
"""
import json
import math
import os

import numpy as np

R_EARTH = 6378137.0


class ENU:
    def __init__(self, lat0, lon0):
        self.lat0 = float(lat0)
        self.lon0 = float(lon0)
        self.kx = math.radians(1.0) * R_EARTH * math.cos(math.radians(self.lat0))
        self.ky = math.radians(1.0) * R_EARTH

    def to_enu(self, lat, lon):
        lat = np.asarray(lat, np.float64)
        lon = np.asarray(lon, np.float64)
        return (lon - self.lon0) * self.kx, (lat - self.lat0) * self.ky

    def to_ll(self, x, y):
        x = np.asarray(x, np.float64)
        y = np.asarray(y, np.float64)
        return self.lat0 + y / self.ky, self.lon0 + x / self.kx

    def bbox_ll(self, xmin, ymin, xmax, ymax):
        """(west, south, east, north) of an ENU box."""
        s, w = self.to_ll(xmin, ymin)
        n, e = self.to_ll(xmax, ymax)
        return float(w), float(s), float(e), float(n)


def route_bbox_enu(xy, buffer_m):
    xy = np.asarray(xy)
    return (float(xy[:, 0].min() - buffer_m), float(xy[:, 1].min() - buffer_m),
            float(xy[:, 0].max() + buffer_m), float(xy[:, 1].max() + buffer_m))


def load_drive_gps(rs):
    """lat/lon per front frame + origin from $RS/data/drive/timeline.npz and meta.json. Returns None (and the
    caller must skip cleanly) when the drive has no GPS: the HF dataset hf5min has none on purpose, and we never
    infer a location from road shape."""
    tl = os.path.join(rs, 'data', 'drive', 'timeline.npz')
    if not os.path.exists(tl):
        return None
    z = np.load(tl)
    if 'lat' not in z.files or 'lon' not in z.files:
        return None
    lat, lon = np.asarray(z['lat'], np.float64), np.asarray(z['lon'], np.float64)
    if not len(lat) or not np.isfinite(lat).all() or (np.abs(lat) < 1e-6).all():
        return None
    meta = {}
    mp = os.path.join(rs, 'data', 'drive', 'meta.json')
    if os.path.exists(mp):
        meta = json.load(open(mp))
    lat0 = float(meta.get('origin_lat', lat[0]))
    lon0 = float(meta.get('origin_lon', lon[0]))
    return dict(t=np.asarray(z['t'], np.float64), lat=lat, lon=lon, lat0=lat0, lon0=lon0)
