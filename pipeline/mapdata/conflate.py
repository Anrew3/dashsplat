"""Merge OSM and Overture buildings into one list in local ENU, with a height and roof for each.

Rules (PLAN Task M):
- Overture vs OSM duplicates (IoU > 0.5): keep one footprint. Geometry and roof tags from OSM, height from
  whichever source has one (OSM height > OSM levels > Overture height > Overture floors).
- Height per building: OSM `height`, else `building:levels` * 3 m (+ roof:levels), else Overture `height`, else
  Overture `num_floors` * 3 m, else DEFAULT_HEIGHT (6 m) and `predicted: true`.
- A `building:part` set that covers a main building replaces it (the parts carry the real heights).
"""
import numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree

DEFAULT_HEIGHT = 6.0
LEVEL_M = 3.0


def _poly(xy):
    p = Polygon(xy)
    if not p.is_valid:
        p = p.buffer(0)
    return p


def _height(b):
    """(height_m, source, predicted). height is the top of the roof above the building's base."""
    if b.get('height'):
        return float(b['height']), 'height', False
    if b.get('levels'):
        return float(b['levels']) * LEVEL_M + float(b.get('roof_levels') or 0) * LEVEL_M, 'levels', False
    return None, None, True


def to_enu_buildings(feats, enu):
    out = []
    for f in feats:
        ring = np.asarray(f['ring'], np.float64)
        x, y = enu.to_enu(ring[:, 0], ring[:, 1])
        xy = np.stack([x, y], 1)
        if len(xy) > 1 and np.allclose(xy[0], xy[-1]):
            xy = xy[:-1]
        if len(xy) < 3:
            continue
        p = _poly(xy)
        if p.is_empty or p.area < 4.0:
            continue
        g = dict(f)
        g['xy'] = xy
        g['poly'] = p
        out.append(g)
    return out


def conflate(osm, ovt, iou_thr=0.5):
    """osm, ovt: lists from to_enu_buildings. Returns merged list of dicts with xy, height, hsrc, predicted,
    roof_shape, roof_height, src ('osm'|'overture'|'osm+overture'), min_height, ids."""
    # parts replace parents
    parts = [b for b in osm if b.get('part')]
    mains = [b for b in osm if not b.get('part')]
    if parts:
        tree = STRtree([b['poly'] for b in parts])
        keep = []
        for b in mains:
            cov = 0.0
            for i in tree.query(b['poly']):
                cov += b['poly'].intersection(parts[i]['poly']).area
            if cov < 0.7 * b['poly'].area:
                keep.append(b)
        mains = keep
    osm = mains + parts

    merged = []
    ovt_tree = STRtree([b['poly'] for b in ovt]) if ovt else None
    used = set()
    for b in osm:
        h, hs, pred = _height(b)
        m = dict(xy=b['xy'], poly=b['poly'], src='osm', ids=[b['id']], roof_shape=b.get('roof_shape'),
                 roof_height=b.get('roof_height'), min_height=b.get('min_height') or 0.0, height=h, hsrc=hs)
        if ovt_tree is not None and not b.get('part'):
            best, bi = 0.0, None
            for i in ovt_tree.query(b['poly']):
                o = ovt[i]
                inter = b['poly'].intersection(o['poly']).area
                iou = inter / (b['poly'].union(o['poly']).area or 1.0)
                if iou > best:
                    best, bi = iou, i
            if bi is not None and best > iou_thr:
                o = ovt[bi]
                used.add(bi)
                m['src'] = 'osm+overture'
                m['ids'].append(o['id'])
                if m['height'] is None:
                    oh = o.get('height') or (o['levels'] * LEVEL_M if o.get('levels') else None)
                    if oh:
                        m['height'], m['hsrc'] = float(oh), 'overture'
                if not m['roof_shape'] and o.get('roof_shape'):
                    m['roof_shape'] = o['roof_shape']
                if m['roof_height'] is None and o.get('roof_height'):
                    m['roof_height'] = o['roof_height']
        merged.append(m)
    for i, o in enumerate(ovt):
        if i in used:
            continue
        oh = o.get('height') or (o['levels'] * LEVEL_M if o.get('levels') else None)
        merged.append(dict(xy=o['xy'], poly=o['poly'], src='overture', ids=[o['id']], roof_shape=o.get('roof_shape'),
                           roof_height=o.get('roof_height'), min_height=o.get('min_height') or 0.0,
                           height=float(oh) if oh else None, hsrc='overture' if oh else None))
    for m in merged:
        m['predicted'] = m['height'] is None
        if m['predicted']:
            m['height'], m['hsrc'] = DEFAULT_HEIGHT, 'default'
        m['height'] = float(max(m['height'], m['min_height'] + 2.0))
    return merged
