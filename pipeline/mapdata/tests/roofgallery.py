"""A synthetic N8 scene with one building per roof shape on flat terrain, to check the viewer's roof geometry
(real OSM data near the dev location has no `roof:shape` tags). The buildings are invented test geometry, not map data.

  python -m pipeline.mapdata.tests.roofgallery <scene dir>
"""
import json
import math
import os
import sys

import numpy as np


def rect(cx, cy, w, d, yaw=0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    pts = [(-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2)]
    return [(cx + x * c - y * s, cy + x * s + y * c) for x, y in pts]


def make(scene):
    os.makedirs(os.path.join(scene, 'mapdata'), exist_ok=True)
    shapes = [('flat', 0, 6.0), ('gabled', 0, 7.5), ('hipped', 0, 7.5), ('pyramidal', 0, 8.0), ('skillion', 0, 7.0),
              ('gabled', 0.5, 7.5), ('hipped', 0.5, 7.5)]
    items = []
    for k, (shape, yaw, h) in enumerate(shapes):
        sq = shape == 'pyramidal'
        ring = rect(14 * k - 40, 22, 9 if sq else 12, 9 if sq else 8, yaw)
        items.append(dict(id='synthetic-%s-%d' % (shape, k), src='osm', ring=[round(v, 2) for p in ring for v in p], zb=0.0, h=h,
                          minH=0.0, roof=shape, roofH=0.0 if shape == 'flat' else 3.0, hsrc='height', predicted=False, color=None))
    # an L-shaped hipped house and a predicted-height box
    L = [(0, 0), (14, 0), (14, 6), (6, 6), (6, 12), (0, 12)]
    items.append(dict(id='synthetic-L', src='osm', ring=[round(v, 2) for p in L for v in (p[0] - 12, p[1] - 40)], zb=0.0, h=7.0,
                      minH=0.0, roof='hipped', roofH=2.5, hsrc='levels', predicted=False, color=None))
    items.append(dict(id='synthetic-default', src='overture', ring=[round(v, 2) for p in rect(20, -30, 12, 10) for v in p], zb=0.0,
                      h=6.0, minH=0.0, roof='flat', roofH=0.0, hsrc='default', predicted=True, color=None))
    n = 61
    cols = rows = n
    json.dump(dict(format='dashsplat-mapdata-buildings', version=1, items=items), open(os.path.join(scene, 'mapdata', 'buildings.json'), 'w'))
    json.dump(dict(format='dashsplat-mapdata-roads', version=1, items=[
        dict(id='r', hw='residential', name=None, lanes=2, oneway=False, width=7.0, pts=[-60, 0, 0, 60, 0, 0])]),
        open(os.path.join(scene, 'mapdata', 'roads.json'), 'w'))
    json.dump(dict(format='dashsplat-mapdata-pois', version=1, items=[]), open(os.path.join(scene, 'mapdata', 'pois.json'), 'w'))
    np.zeros((rows, cols), '<i2').tofile(os.path.join(scene, 'mapdata', 'terrain.bin'))
    md = dict(format='dashsplat-mapdata', version=1, attribution=['© OpenStreetMap contributors (ODbL)', 'Overture Maps Foundation',
                                                                   'U.S. Geological Survey'],
              origin=dict(lat=0, lon=0, z0=0), extent=[-60, -60, 60, 60], shift=dict(x=0, y=0, theta_deg=0, z=0, applied=False),
              buildings=dict(file='buildings.json', count=len(items), predicted=1), roads=dict(file='roads.json', count=1),
              pois=dict(file='pois.json', count=0),
              terrain=dict(file='terrain.bin', cols=cols, rows=rows, x0=-60.0, y0=-60.0, cell=2.0, zmin=0.0, scale=0.01), lidar=False)
    json.dump(md, open(os.path.join(scene, 'mapdata', 'mapdata.json'), 'w'), indent=1)
    t = np.arange(0, 20, 0.1)
    d = dict(fps=10, duration=19.9, origin=dict(lat=0, lon=0), t=t.round(3).tolist(), x=(-50 + 5 * t).round(3).tolist(), y=[-1.8] * len(t),
             z=[0.0] * len(t), yaw=[0.0] * len(t), speed=[5.0] * len(t))
    json.dump(d, open(os.path.join(scene, 'drive.json'), 'w'))


if __name__ == '__main__':
    make(sys.argv[1])
