"""CLI.

  python -m pipeline.mapdata build <RS> --scene <scene dir> [--buffer 500] [--lidar] [--aerial] [--no-align]
  python -m pipeline.mapdata devtrack <RS>      # synthetic ~1 km drive on a public OSM road (see track.py)
"""
import argparse
import json
import sys

from . import build as buildmod
from . import fetch, track
from .geo import ENU


def devtrack(rs, length=1000.0):
    # El Camino Real, Sunnyvale CA: eastbound carriageway (primary, one-way, 3-5 lanes), first way 50108417
    box = (-122.003, 37.349, -121.986, 37.355)
    q = ('[out:json][timeout:30];way["highway"="primary"]["name"="El Camino Real"]["oneway"="yes"](%.4f,%.4f,%.4f,%.4f);'
         'out geom tags;') % (box[1], box[0], box[3], box[2])
    js = fetch.fetch_osm_raw(q, None)
    from .osmdata import parse_osm
    _, roads, _, _ = parse_osm(js)
    lat0, lon0 = roads[0]['pts'][0]
    start = next(r for r in roads if r['id'] == 'w50108417')
    enu = ENU(*start['pts'][0])
    poly, ids = track.chain_ways(roads, 'w50108417', length, enu)
    info = track.write_rs(rs, poly, enu, speed=10.0, hz=10.0, lane_offset=0.0)
    print('devtrack: ways', ids, info)


def main(argv=None):
    ap = argparse.ArgumentParser(prog='pipeline.mapdata')
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('rs')
    b.add_argument('--scene', required=True)
    b.add_argument('--buffer', type=float, default=500.0)
    b.add_argument('--lidar', action='store_true', help='USGS 3DEP LiDAR points within 60 m of the route')
    b.add_argument('--aerial', action='store_true', help='NAIP roof colours (anonymous USGS service)')
    b.add_argument('--no-align', action='store_true')
    b.add_argument('--no-overture', action='store_true')
    ds = sub.add_parser('devscene', help='drape the synthetic drive on the built terrain and write drive.json')
    ds.add_argument('rs')
    ds.add_argument('--scene', required=True)
    d = sub.add_parser('devtrack')
    d.add_argument('rs')
    d.add_argument('--length', type=float, default=1000.0)
    a = ap.parse_args(argv)
    if a.cmd == 'devscene':
        z = track.drape_on_terrain(a.rs, a.scene)
        track.write_drive_json(a.rs, a.scene, z)
        print('devscene: drive.json, z range %.2f..%.2f m' % (z.min(), z.max()))
        return 0
    if a.cmd == 'devtrack':
        devtrack(a.rs, a.length)
        return 0
    md = buildmod.build(a.rs, a.scene, buffer_m=a.buffer, lidar=a.lidar, aerial=a.aerial, do_align=not a.no_align,
                        ovt=not a.no_overture)
    return 0 if md else 2


if __name__ == '__main__':
    sys.exit(main())
