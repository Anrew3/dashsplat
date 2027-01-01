"""Parse raw Overpass / Overture rows into plain feature dicts in lat/lon. Conflation and projection come later.

Feature dicts:
  building: {src, id, ring [(lat,lon)...], height, levels, min_height, roof_shape, roof_height, tags}
  road:     {src, id, pts [(lat,lon)...], highway, name, lanes, oneway, width, sidewalk, surface}
  poi:      {kind: tree|street_lamp|traffic_signals|crossing|stop|sign, lat, lon, height?, crown?}
  barrier:  {kind, pts}
"""
import re

ROOF_OK = {'flat', 'hipped', 'gabled', 'pyramidal', 'skillion', 'dome', 'gambrel', 'half-hipped', 'round', 'mansard'}


def _num(s):
    """First number in an OSM value like '12', '12.5 m', '40 ft' (converted to m); None if absent."""
    if s is None:
        return None
    m = re.match(r'\s*(-?\d+(?:[.,]\d+)?)\s*(m|ft|\'|feet)?', str(s))
    if not m:
        return None
    v = float(m.group(1).replace(',', '.'))
    if m.group(2) in ('ft', "'", 'feet'):
        v *= 0.3048
    return v


def parse_osm(js):
    buildings, roads, pois, barriers = [], [], [], []
    for el in js.get('elements', []):
        t = el.get('tags', {})
        geom = el.get('geometry')
        if el['type'] == 'way' and geom:
            pts = [(g['lat'], g['lon']) for g in geom]
            if 'building' in t or 'building:part' in t:
                if len(pts) >= 4:
                    rs = t.get('roof:shape')
                    buildings.append(dict(
                        src='osm', id='w%d' % el['id'], ring=pts, height=_num(t.get('height')),
                        levels=_num(t.get('building:levels')), min_height=_num(t.get('min_height')),
                        roof_shape=rs if rs in ROOF_OK else None, roof_height=_num(t.get('roof:height')),
                        roof_levels=_num(t.get('roof:levels')), part='building:part' in t and 'building' not in t))
            elif 'highway' in t:
                roads.append(dict(
                    src='osm', id='w%d' % el['id'], pts=pts, highway=t['highway'], name=t.get('name'),
                    lanes=_num(t.get('lanes')), oneway=t.get('oneway') in ('yes', '1', 'true'),
                    width=_num(t.get('width')), sidewalk=t.get('sidewalk'), surface=t.get('surface'),
                    footway=t.get('footway')))
            elif 'barrier' in t:
                barriers.append(dict(kind=t['barrier'], pts=pts))
            elif t.get('natural') == 'tree_row':
                for p in pts:
                    pois.append(dict(kind='tree', lat=p[0], lon=p[1], height=_num(t.get('height')), crown=None))
        elif el['type'] == 'node' and 'lat' in el:
            if t.get('natural') == 'tree':
                pois.append(dict(kind='tree', lat=el['lat'], lon=el['lon'], height=_num(t.get('height')),
                                 crown=_num(t.get('diameter_crown')), leaf=t.get('leaf_type')))
            elif t.get('highway') in ('street_lamp', 'traffic_signals', 'crossing', 'stop', 'give_way'):
                pois.append(dict(kind=t['highway'], lat=el['lat'], lon=el['lon']))
            elif 'crossing' in t:
                pois.append(dict(kind='crossing', lat=el['lat'], lon=el['lon']))
            elif 'traffic_sign' in t:
                pois.append(dict(kind='sign', lat=el['lat'], lon=el['lon'], sign=t.get('traffic_sign')))
    return buildings, roads, pois, barriers


def _rings(geom):
    """Exterior rings (lon,lat lists) of a shapely (Multi)Polygon."""
    if geom.geom_type == 'Polygon':
        return [list(geom.exterior.coords)]
    if geom.geom_type == 'MultiPolygon':
        return [list(g.exterior.coords) for g in geom.geoms]
    return []


def parse_overture_buildings(tb):
    from shapely import wkb
    out = []
    for r in tb.to_pylist():
        try:
            g = wkb.loads(r['geometry'])
        except Exception:
            continue
        rs = r.get('roof_shape')
        for k, ring in enumerate(_rings(g)):
            out.append(dict(src='overture', id='%s#%d' % (r['id'], k), ring=[(c[1], c[0]) for c in ring],
                            height=r.get('height'), levels=r.get('num_floors'), min_height=r.get('min_height'),
                            roof_shape=rs if rs in ROOF_OK else None, roof_height=r.get('roof_height'),
                            roof_levels=None, part=False,
                            osm_derived=any((s or {}).get('provider') == 'osm' for s in (r.get('sources') or []))))
    return out


def parse_overture_segments(tb):
    from shapely import wkb
    out = []
    for r in tb.to_pylist():
        if r.get('subtype') not in (None, 'road'):
            continue
        try:
            g = wkb.loads(r['geometry'])
        except Exception:
            continue
        geoms = list(g.geoms) if g.geom_type == 'MultiLineString' else [g]
        for k, ls in enumerate(geoms):
            if ls.geom_type != 'LineString':
                continue
            nm = (r.get('names') or {}).get('primary') if isinstance(r.get('names'), dict) else None
            out.append(dict(src='overture', id='%s#%d' % (r['id'], k), pts=[(c[1], c[0]) for c in ls.coords],
                            highway=r.get('class'), name=nm, lanes=None, oneway=False, width=None, sidewalk=None,
                            surface=r.get('road_surface')))
    return out
