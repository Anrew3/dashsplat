"""Map data layer: fetch (cached), conflate, project to ENU, terrain, align, export N8.

Entry point: `python -m pipeline.mapdata <RS> --scene <scene dir> [--buffer 500] [--lidar] [--aerial]`
(see __main__.py and README.md).
"""
import json
import os
import sys

import numpy as np

from . import align as alignmod
from . import conflate, fetch, osmdata, terrain
from .geo import ENU, load_drive_gps, route_bbox_enu

ATTRIBUTION = ['© OpenStreetMap contributors (ODbL)', 'Overture Maps Foundation', 'U.S. Geological Survey']
NAIP_CREDIT = 'NAIP imagery, USDA Farm Service Agency'

ROOF_DEFAULT_H = dict(flat=0.0, hipped=2.5, gabled=2.5, pyramidal=3.0, skillion=1.5, dome=3.0, gambrel=3.0,
                      round=2.5, mansard=2.5)
ROAD_WIDTH = dict(motorway=14.0, trunk=12.0, primary=10.5, secondary=9.0, tertiary=7.5, residential=6.5,
                  unclassified=6.0, service=4.0, living_street=5.0, footway=1.8, cycleway=2.0, path=1.5,
                  pedestrian=3.0, steps=1.5, track=3.0)


def log(*a):
    print('[mapdata]', *a, file=sys.stderr, flush=True)


def _roof(m):
    shape = m.get('roof_shape') or 'flat'
    if shape not in ROOF_DEFAULT_H:
        shape = 'flat'
    xy = m['xy']
    short = float(np.sqrt(m['poly'].minimum_rotated_rectangle.area)) if not m['poly'].is_empty else 10.0
    rh = m.get('roof_height')
    if rh is None:
        rh = min(ROOF_DEFAULT_H[shape], 0.3 * short)
    rh = float(min(rh, 0.6 * m['height']))
    if shape == 'flat':
        rh = 0.0
    return shape, rh


def _roof_colors(buildings, naip, enu):
    """Median RGB of the NAIP pixels inside each footprint, as '#rrggbb' (None if too few pixels)."""
    if naip is None:
        return
    from matplotlib.path import Path
    rgb, (w, s, e, n) = naip
    ny, nx = rgb.shape[:2]
    for b in buildings:
        lat, lon = enu.to_ll(b['xy'][:, 0], b['xy'][:, 1])
        col = (lon - w) / (e - w) * nx
        row = (n - lat) / (n - s) * ny
        c0, c1 = int(max(0, col.min())), int(min(nx, col.max() + 1))
        r0, r1 = int(max(0, row.min())), int(min(ny, row.max() + 1))
        if c1 - c0 < 2 or r1 - r0 < 2:
            b['color'] = None
            continue
        gx, gy = np.meshgrid(np.arange(c0, c1) + 0.5, np.arange(r0, r1) + 0.5)
        ins = Path(np.stack([col, row], 1)).contains_points(np.stack([gx.ravel(), gy.ravel()], 1), radius=-0.5)
        px = rgb[r0:r1, c0:c1].reshape(-1, 3)[ins]
        b['color'] = None if len(px) < 6 else '#%02x%02x%02x' % tuple(int(v) for v in np.median(px, 0))


def build(rs, scene, buffer_m=500.0, lidar=False, aerial=False, do_align=True, cell=2.0, ovt=True):
    """Returns the mapdata.json dict, or None when the drive has no GPS (skipped cleanly)."""
    gps = load_drive_gps(rs)
    if gps is None:
        print('mapdata: this drive has no GPS (data/drive/timeline.npz lacks lat/lon). Skipping the map layer. '
              'A location is never inferred from the road shape.', file=sys.stderr)
        return None
    enu = ENU(gps['lat0'], gps['lon0'])
    rx, ry = enu.to_enu(gps['lat'], gps['lon'])
    route = np.stack([rx, ry], 1)
    bb = route_bbox_enu(route, buffer_m)
    bb_ll = enu.bbox_ll(*bb)
    cache = os.path.join(rs, 'mapdata', 'cache')
    log('route %.0f m, box %.0f x %.0f m' % (np.hypot(*np.diff(route, axis=0).T).sum(), bb[2] - bb[0], bb[3] - bb[1]))

    js = fetch.fetch_osm(bb_ll, cache)
    osm_b, osm_r, osm_p, osm_bar = osmdata.parse_osm(js)
    ovt_b, ovt_r = [], []
    if ovt:
        try:
            ovt_b = osmdata.parse_overture_buildings(fetch.fetch_overture(bb_ll, cache, ('buildings', 'building')))
            ovt_r = osmdata.parse_overture_segments(fetch.fetch_overture(bb_ll, cache, ('transportation', 'segment')))
        except Exception as ex:  # no network / pyarrow S3: OSM alone still works
            log('Overture unavailable (%s); using OSM only' % str(ex)[:120])
    log('osm: %d buildings, %d roads, %d pois; overture: %d buildings, %d segments' %
        (len(osm_b), len(osm_r), len(osm_p), len(ovt_b), len(ovt_r)))

    blds = conflate.conflate(conflate.to_enu_buildings(osm_b, enu), conflate.to_enu_buildings(ovt_b, enu))

    # terrain ----------------------------------------------------------------
    dem_ll_bb = enu.bbox_ll(bb[0] - 20, bb[1] - 20, bb[2] + 20, bb[3] + 20)
    dem, dbb, dres = fetch.fetch_dem(dem_ll_bb, cache, res_m=1.0)
    D = terrain.Dem(dem, dbb, enu)
    z0 = float(D.elevation(np.array([0.0]), np.array([0.0]))[0])
    tg = terrain.terrain_grid(D, enu, bb, cell=cell, z0=z0)

    # roads in ENU, with width / lanes, and z from the terrain
    roads = []
    for r in osm_r:
        p = np.asarray(r['pts'])
        x, y = enu.to_enu(p[:, 0], p[:, 1])
        roads.append(dict(id=r['id'], highway=r['highway'], name=r.get('name'), lanes=r.get('lanes'),
                          oneway=r.get('oneway'), pts=np.stack([x, y], 1), width=r.get('width'), src='osm'))
    osm_names = {(r['highway'], r.get('name')) for r in roads}

    # aerial (optional) ------------------------------------------------------
    naip = None
    credits = list(ATTRIBUTION)
    if aerial:
        naip = fetch.fetch_naip(bb_ll, cache)
        if naip is None:
            log('--aerial: NAIP not available anonymously for this box; roofs stay untinted')
        else:
            credits.append(NAIP_CREDIT)
            _roof_colors(blds, naip, enu)

    # alignment against the reconstruction (when it exists) ------------------
    tr = dict(ok=False, reason='no observations (maps/semantics not found)', theta=0.0, t=[0.0, 0.0], center=[0.0, 0.0])
    vox = os.path.join(rs, 'maps', 'semantics', 'voxels.npz')
    lanes_p = os.path.join(rs, 'maps', 'semantics', 'lanes.json')
    if do_align and (os.path.exists(vox) or os.path.exists(lanes_p)):
        eb = alignmod.building_evidence(vox) if os.path.exists(vox) else np.zeros((0, 2))
        el = alignmod.lane_evidence(lanes_p) if os.path.exists(lanes_p) else np.zeros((0, 2))
        tr = alignmod.align([m['xy'] for m in blds], [r for r in roads if r['highway'] not in ('footway', 'path')],
                            eb, el, center=route.mean(0))
        log('alignment:', {k: tr.get(k) for k in ('ok', 't', 'theta', 'sigma', 'reason')})
    # the drive's own ego height vs the DEM (one offset; assumes ego z is the road surface)
    dz = 0.0
    ego = os.path.join(rs, 'poses', 'ego.npz')
    if os.path.exists(ego):
        T = np.load(ego)['T_world_ego']
        ez = T[:, 2, 3]
        dz = float(np.median(ez - (D.elevation(T[:, 0, 3], T[:, 1, 3]) - z0)))
    shift = dict(x=tr['t'][0], y=tr['t'][1], theta_deg=float(np.degrees(tr['theta'])), z=dz,
                 center=tr['center'], applied=bool(tr['ok']), sigma=tr.get('sigma'), reason=tr.get('reason', ''),
                 residual_before=tr.get('residual_before'), residual_after=tr.get('residual_after'))

    def mv(xy):
        return alignmod.apply_transform(np.asarray(xy, np.float64), tr)

    os.makedirs(os.path.join(scene, 'mapdata'), exist_ok=True)
    out = os.path.join(scene, 'mapdata')

    # buildings --------------------------------------------------------------
    bitems = []
    stats = dict(h_height=0, h_levels=0, h_overture=0, h_default=0)
    for m in blds:
        xy = mv(m['xy'])
        zb = float(np.median(D.elevation(m['xy'][:, 0], m['xy'][:, 1])) - z0 + dz)
        shape, rh = _roof(m)
        stats['h_' + m['hsrc']] += 1
        bitems.append(dict(id=m['ids'][0], src=m['src'], ring=[round(float(v), 2) for v in xy.ravel()],
                           zb=round(zb, 2), h=round(m['height'], 2), minH=round(float(m['min_height']), 2),
                           roof=shape, roofH=round(rh, 2), hsrc=m['hsrc'], predicted=bool(m['predicted']),
                           color=m.get('color')))
    json.dump(dict(format='dashsplat-mapdata-buildings', version=1, items=bitems), open(os.path.join(out, 'buildings.json'), 'w'),
              separators=(',', ':'))

    # roads ------------------------------------------------------------------
    ritems = []
    for r in roads:
        xy = mv(r['pts'])
        z = D.elevation(r['pts'][:, 0], r['pts'][:, 1]) - z0 + dz
        w = r['width'] or ((r['lanes'] or 0) * 3.4 or ROAD_WIDTH.get(r['highway'], 6.0))
        flat = np.stack([xy[:, 0], xy[:, 1], z], 1).ravel()
        ritems.append(dict(id=r['id'], hw=r['highway'], name=r.get('name'), lanes=r.get('lanes'), oneway=bool(r['oneway']),
                           width=round(float(w), 1), pts=[round(float(v), 2) for v in flat]))
    json.dump(dict(format='dashsplat-mapdata-roads', version=1, items=ritems), open(os.path.join(out, 'roads.json'), 'w'),
              separators=(',', ':'))

    # pois -------------------------------------------------------------------
    pitems = []
    for p in osm_p:
        x, y = enu.to_enu(p['lat'], p['lon'])
        q = mv(np.array([[float(x), float(y)]]))[0]
        z = float(D.elevation(np.array([x]), np.array([y]))[0] - z0 + dz)
        it = dict(kind=p['kind'], x=round(float(q[0]), 2), y=round(float(q[1]), 2), z=round(z, 2))
        if p.get('height'):
            it['h'] = p['height']
        if p.get('crown'):
            it['crown'] = p['crown']
        pitems.append(it)
    json.dump(dict(format='dashsplat-mapdata-pois', version=1, items=pitems), open(os.path.join(out, 'pois.json'), 'w'),
              separators=(',', ':'))

    # terrain (not moved with the map: the DEM is georeferenced to the same GPS frame, and the shift is applied to
    # vector features; the dz offset puts it on the drive's ground) --------------
    q, zmin = terrain.quantize(tg['z'] + dz)
    q.astype('<i2').tofile(os.path.join(out, 'terrain.bin'))

    res_note = '1 m' if dres <= 1.6 else '%.0f m' % dres
    md = dict(format='dashsplat-mapdata', version=1, attribution=credits,
              origin=dict(lat=enu.lat0, lon=enu.lon0, z0=z0), extent=[round(v, 1) for v in bb],
              shift=shift, buffer_m=buffer_m,
              buildings=dict(file='buildings.json', count=len(bitems), predicted=sum(b['predicted'] for b in bitems)),
              roads=dict(file='roads.json', count=len(ritems)),
              pois=dict(file='pois.json', count=len(pitems)),
              terrain=dict(file='terrain.bin', cols=tg['cols'], rows=tg['rows'], x0=tg['x0'], y0=tg['y0'], cell=tg['cell'],
                           zmin=zmin, scale=0.01, source='USGS 3DEP', requested_res=res_note),
              sources=dict(osm=dict(buildings=len(osm_b), roads=len(osm_r), pois=len(osm_p)),
                           overture=dict(buildings=len(ovt_b), segments=len(ovt_r)),
                           heights=stats, naip=bool(naip), lidar=False, missing_tiles=list(fetch.MISSING_TILES)))
    if lidar:
        ld = fetch.fetch_lidar(enu, route, cache, dem=D)
        if ld is not None:
            _write_lidar(ld, out, md, mv, z0, dz)
    json.dump(md, open(os.path.join(out, 'mapdata.json'), 'w'), indent=1)
    log('wrote', out, 'buildings', len(bitems), 'roads', len(ritems), 'terrain %dx%d' % (tg['cols'], tg['rows']))
    return md


def _write_lidar(pts, out, md, mv, z0, dz):
    xy = mv(pts[:, :2])
    x0, y0 = float(xy[:, 0].min()), float(xy[:, 1].min())
    z_min = float(pts[:, 2].min()) - z0 + dz
    res = 0.05
    qx = np.clip(np.round((xy[:, 0] - x0) / res), 0, 65535).astype('<u2')
    qy = np.clip(np.round((xy[:, 1] - y0) / res), 0, 65535).astype('<u2')
    qz = np.clip(np.round((pts[:, 2] - z0 + dz - z_min) / res), 0, 65535).astype('<u2')
    rec = np.zeros(len(pts), dtype=[('x', '<u2'), ('y', '<u2'), ('z', '<u2'), ('c', 'u1')])
    rec['x'], rec['y'], rec['z'], rec['c'] = qx, qy, qz, pts[:, 3].astype(np.uint8)
    rec.tofile(os.path.join(out, 'lidar.bin'))
    md['lidar'] = dict(file='lidar.bin', count=int(len(pts)), x0=x0, y0=y0, z0=z_min, res=res)
    md['sources']['lidar'] = True
