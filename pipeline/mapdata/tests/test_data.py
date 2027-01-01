"""Offline tests: projection, OSM parsing, conflation rules, terrain grid, no-GPS skip."""
import json
import os

import numpy as np

from pipeline.mapdata import build, conflate, osmdata, terrain
from pipeline.mapdata.geo import ENU, load_drive_gps


def test_enu_roundtrip_and_ingest_formula():
    e = ENU(37.35, -122.0)
    x, y = e.to_enu(37.351, -121.999)
    lat, lon = e.to_ll(x, y)
    assert abs(lat - 37.351) < 1e-9 and abs(lon + 121.999) < 1e-9
    # ingest.py:189
    R = 6378137.0
    assert abs(float(x) - np.radians(0.001) * R * np.cos(np.radians(37.35))) < 1e-6
    assert abs(float(y) - np.radians(0.001) * R) < 1e-6


def _sq(e, x0, y0, s=10.0):
    ring = [(x0, y0), (x0 + s, y0), (x0 + s, y0 + s), (x0, y0 + s)]
    return [e.to_ll(x, y) for x, y in ring]


def _blds(e, items):
    feats = []
    for k, (x0, y0, kw) in enumerate(items):
        ring = [(float(a), float(b)) for a, b in _sq(e, x0, y0)]
        src = kw.pop('src', 'osm')
        f = dict(src=src, id=('o%d' if src != 'osm' else 'b%d') % k, ring=ring, height=None, levels=None, min_height=None,
                 roof_shape=None, roof_height=None, roof_levels=None, part=False)
        f.update(kw)
        feats.append(f)
    return conflate.to_enu_buildings(feats, e)


def test_conflate_heights_and_duplicates():
    e = ENU(37.35, -122.0)
    osm = _blds(e, [(0, 0, dict(height=12.0, roof_shape='gabled')), (50, 0, dict(levels=3)), (100, 0, {}),
                    (150, 0, dict())])
    ovt = _blds(e, [(1, 1, dict(src='overture', height=99.0)), (150.5, 0.5, dict(src='overture', height=9.0)),
                    (300, 0, dict(src='overture', height=7.0, roof_shape='hipped'))])
    m = conflate.conflate(osm, ovt)
    assert len(m) == 5  # two duplicates merged, one overture-only added
    by = {b['ids'][0]: b for b in m}
    assert by['b0']['height'] == 12.0 and by['b0']['roof_shape'] == 'gabled' and not by['b0']['predicted']  # OSM wins
    assert by['b1']['height'] == 9.0 and by['b1']['hsrc'] == 'levels'
    assert by['b2']['height'] == 6.0 and by['b2']['predicted'] and by['b2']['hsrc'] == 'default'
    assert by['b3']['height'] == 9.0 and by['b3']['hsrc'] == 'overture' and by['b3']['src'] == 'osm+overture'
    ov = [b for b in m if b['src'] == 'overture'][0]
    assert ov['height'] == 7.0 and ov['roof_shape'] == 'hipped'


def test_parse_osm_tags():
    js = {'elements': [
        dict(type='way', id=1, tags={'building': 'yes', 'height': '40 ft', 'roof:shape': 'hipped', 'building:levels': '2'},
             geometry=[dict(lat=37.0, lon=-122.0), dict(lat=37.0, lon=-121.999), dict(lat=37.001, lon=-121.999),
                       dict(lat=37.0, lon=-122.0)]),
        dict(type='way', id=2, tags={'highway': 'primary', 'lanes': '3', 'oneway': 'yes'},
             geometry=[dict(lat=37.0, lon=-122.0), dict(lat=37.0, lon=-121.99)]),
        dict(type='node', id=3, lat=37.0, lon=-122.0, tags={'natural': 'tree', 'diameter_crown': '6', 'height': '9'}),
        dict(type='node', id=4, lat=37.0, lon=-122.0, tags={'highway': 'street_lamp'}),
    ]}
    b, r, p, _ = osmdata.parse_osm(js)
    assert abs(b[0]['height'] - 12.192) < 1e-6 and b[0]['roof_shape'] == 'hipped' and b[0]['levels'] == 2
    assert r[0]['lanes'] == 3 and r[0]['oneway']
    assert {q['kind'] for q in p} == {'tree', 'street_lamp'} and p[0]['crown'] == 6


def test_terrain_grid_relative_to_origin():
    e = ENU(37.0, -122.0)
    w, s, ee, n = e.bbox_ll(-100, -100, 100, 100)
    ny = nx = 201
    lon = np.linspace(w, ee, nx)
    dem = np.tile(30.0 + (lon - lon[0]) / (lon[-1] - lon[0]) * 10.0, (ny, 1))  # 30 m at west to 40 m at east
    D = terrain.Dem(dem, (w, s, ee, n), e)
    g = terrain.terrain_grid(D, e, (-90, -90, 90, 90), cell=2.0)
    assert abs(g['z0'] - 35.0) < 0.1
    assert abs(g['z'][0, 0] + 4.5) < 0.2 and abs(g['z'][0, -1] - 4.5) < 0.2
    q, zmin = terrain.quantize(g['z'])
    assert q.dtype == np.int16 and abs(zmin + 5) < 1e-6 or zmin <= -4


def test_no_gps_is_skipped(tmp_path):
    d = tmp_path / 'data' / 'drive'
    d.mkdir(parents=True)
    np.savez(d / 'timeline.npz', t=np.arange(5.0), x=np.arange(5.0), y=np.zeros(5))
    assert load_drive_gps(str(tmp_path)) is None
    assert build.build(str(tmp_path), str(tmp_path / 'scene')) is None
    assert not os.path.exists(tmp_path / 'scene' / 'mapdata')
    np.savez(d / 'timeline.npz', t=np.arange(5.0), lat=np.zeros(5), lon=np.zeros(5))  # GPS dropped / zeroed
    assert load_drive_gps(str(tmp_path)) is None
    json.dumps({})
