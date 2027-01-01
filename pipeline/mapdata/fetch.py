"""Fetch and cache raw map data for a lat/lon box. Nothing here is committed; the cache lives in
$RS/mapdata/cache/ and is capped (see CACHE_LIMIT_BYTES).

Sources (research/09 section B1): OpenStreetMap through Overpass (ODbL), Overture Maps buildings and
transportation from the public GeoParquet on S3 (ODbL / CDLA / CC-BY per source), USGS 3DEP DEM and optional
LiDAR (public domain), optional NAIP imagery from the USGS National Map image service (public domain, anonymous).
Never Google 3D Tiles. Every request identifies itself generically as UA and the Overpass client sleeps at least
OVERPASS_GAP_S between calls (one query per second at most).
"""
import hashlib
import io
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

UA = 'dashsplat-mapdata/0.1'
OVERPASS_GAP_S = 1.2
OVERPASS_MIRRORS = ['https://overpass-api.de/api/interpreter',
                    'https://overpass.private.coffee/api/interpreter',
                    'https://overpass.kumi.systems/api/interpreter']
OVERTURE_RELEASES_URL = 'https://overturemaps-us-west-2.s3.amazonaws.com/?list-type=2&prefix=release/&delimiter=/'
OVERTURE_BUCKET = 'overturemaps-us-west-2'
DEM_URL = 'https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage'
NAIP_URL = 'https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage'
EPT_RESOURCES = 'https://usgs.entwine.io/boundaries/resources.geojson'
CACHE_LIMIT_BYTES = 1 << 30

_last_overpass = [0.0]
MISSING_TILES = []


def log(*a):
    print('[mapdata]', *a, file=sys.stderr, flush=True)


def _key(*parts):
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def cache_size(cache):
    tot = 0
    for r, _, fs in os.walk(cache):
        for f in fs:
            tot += os.path.getsize(os.path.join(r, f))
    return tot


def _check_cache(cache):
    os.makedirs(cache, exist_ok=True)
    if cache_size(cache) > CACHE_LIMIT_BYTES:
        raise RuntimeError('mapdata cache over 1 GB, clear %s' % cache)


def http(url, data=None, timeout=90, tries=1, headers=None):
    h = {'User-Agent': UA}
    h.update(headers or {})
    if isinstance(data, dict):
        data = urllib.parse.urlencode(data).encode()
    req = urllib.request.Request(url, data=data, headers=h)
    last = None
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (429, 406, 502, 503, 504):
                time.sleep(min(30, 5 * 2 ** k))
            else:
                raise
        except Exception as e:  # timeouts, resets
            last = e
            time.sleep(min(30, 3 * 2 ** k))
    raise last


# ---------------------------------------------------------------- OpenStreetMap (Overpass)

def overpass_query(bbox_ll):
    w, s, e, n = bbox_ll
    b = '(%.6f,%.6f,%.6f,%.6f)' % (s, w, n, e)
    return ('[out:json][timeout:60];('
            'way["building"]%s;way["building:part"]%s;'
            'way["highway"]%s;'
            'node["highway"~"^(crossing|traffic_signals|street_lamp|stop|give_way)$"]%s;'
            'node["natural"="tree"]%s;'
            'way["natural"="tree_row"]%s;'
            'node["crossing"]%s;'
            'way["barrier"~"^(fence|wall|retaining_wall|guard_rail)$"]%s;'
            'node["traffic_sign"]%s;'
            ');out geom tags;') % ((b,) * 9)


def fetch_osm_raw(q, cache, tries=6):
    """Run one Overpass query (cached by text when `cache` is given). Retries with backoff across mirrors."""
    p = None
    if cache:
        _check_cache(cache)
        p = os.path.join(cache, 'osm_%s.json' % _key(q))
        if os.path.exists(p):
            return json.load(open(p))
    last = None
    for attempt in range(tries):
        url = OVERPASS_MIRRORS[attempt % len(OVERPASS_MIRRORS)]
        wait = OVERPASS_GAP_S - (time.time() - _last_overpass[0])
        if wait > 0:
            time.sleep(wait)
        _last_overpass[0] = time.time()
        try:
            js = json.loads(http(url, {'data': q}, timeout=120))
            if 'elements' in js:
                if p:
                    json.dump(js, open(p, 'w'))
                return js
            last = RuntimeError('overpass: no elements (%s)' % str(js.get('remark', ''))[:120])
        except Exception as e:
            last = e
        log('overpass attempt', attempt + 1, 'failed:', str(last)[:100])
        time.sleep(min(60, 8 * 2 ** attempt))
    raise RuntimeError('Overpass unavailable: %s' % last)


def _osm_tile(tb, cache, depth=0):
    """One tile; when the server cannot answer it (too big for its time limit) split it in four and retry."""
    try:
        return fetch_osm_raw(overpass_query(tb), cache, tries=3 if depth < 2 else 6)['elements']
    except RuntimeError:
        if depth >= 2:
            log('WARNING: Overpass could not answer a %.0f m tile (%s); that part of the map stays empty' % ((tb[2] - tb[0]) * 88000, [round(v, 4) for v in tb]))
            MISSING_TILES.append([round(v, 5) for v in tb])
            return []
        w, s, e, n = tb
        mx, my = (w + e) / 2, (s + n) / 2
        out = []
        for q in ((w, s, mx, my), (mx, s, e, my), (w, my, mx, n), (mx, my, e, n)):
            out += _osm_tile(q, cache, depth + 1)
        return out


def fetch_osm(bbox_ll, cache, tile_deg=0.006):
    """Raw Overpass JSON for the box (elements with geometry). Boxes wider than ~500 m are fetched as tiles of
    `tile_deg` degrees, one query at a time (the public instance rejects big queries), and merged by element id."""
    w, s, e, n = bbox_ll
    nx = max(1, int(np.ceil((e - w) / tile_deg)))
    ny = max(1, int(np.ceil((n - s) / tile_deg)))
    seen, els = set(), []
    for j in range(ny):
        for i in range(nx):
            tb = (w + (e - w) * i / nx, s + (n - s) * j / ny, w + (e - w) * (i + 1) / nx, s + (n - s) * (j + 1) / ny)
            for el in _osm_tile(tb, cache):
                k = (el['type'], el['id'])
                if k not in seen:
                    seen.add(k)
                    els.append(el)
    log('osm: %d tiles, %d elements' % (nx * ny, len(els)))
    return {'elements': els}


# ---------------------------------------------------------------- Overture Maps

def overture_release():
    import re
    xml = http(OVERTURE_RELEASES_URL, timeout=30).decode()
    rel = sorted(re.findall(r'release/([0-9-]+\.[0-9]+)/', xml))
    if not rel:
        raise RuntimeError('no Overture release listed')
    return rel[-1]


def fetch_overture(bbox_ll, cache, theme_type):
    """Rows of an Overture theme/type inside the box: list of dicts with 'geometry' as WKB bytes. theme_type is
    ('buildings','building') or ('transportation','segment'). Uses pyarrow's anonymous S3 reader with a bbox
    filter on the GeoParquet bbox column (what `overturemaps download --bbox` does)."""
    _check_cache(cache)
    rel = overture_release()
    p = os.path.join(cache, 'overture_%s_%s_%s.parquet' % (theme_type[1], rel, _key([round(v, 5) for v in bbox_ll])))
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    import pyarrow.fs as pf
    import pyarrow.parquet as pq
    if os.path.exists(p):
        return pq.read_table(p)
    w, s, e, n = bbox_ll
    fs = pf.S3FileSystem(anonymous=True, region='us-west-2')
    root = '%s/release/%s/theme=%s/type=%s/' % (OVERTURE_BUCKET, rel, theme_type[0], theme_type[1])
    d = ds.dataset(root, filesystem=fs, format='parquet')
    f = ((pc.field('bbox', 'xmin') <= e) & (pc.field('bbox', 'xmax') >= w) &
         (pc.field('bbox', 'ymin') <= n) & (pc.field('bbox', 'ymax') >= s))
    cols = [c for c in d.schema.names if c in (
        'id', 'geometry', 'bbox', 'height', 'num_floors', 'roof_shape', 'roof_height', 'class', 'subclass', 'subtype',
        'is_underground', 'sources', 'level', 'road_surface', 'names', 'speed_limits', 'min_height', 'facade_color',
        'roof_color', 'has_parts')]
    tb = d.to_table(filter=f, columns=cols)
    pq.write_table(tb, p)
    log('overture', theme_type[1], rel, tb.num_rows, 'rows')
    return tb


# ---------------------------------------------------------------- USGS 3DEP DEM / NAIP

def fetch_dem(bbox_ll, cache, res_m=1.0, max_px=2000):
    """USGS 3DEP bare-earth DEM from the National Map ImageServer as a float32 grid in EPSG:4326 over the box
    (returns (array[ny,nx] row 0 = north, (w,s,e,n), requested_res_m)). The service serves the best source it has
    at the requested size (1 m where the area is covered, else 1/3 arc-second ~10 m): we request ~res_m and
    record the effective resolution by comparing against a coarse request."""
    _check_cache(cache)
    from .geo import ENU
    w, s, e, n = bbox_ll
    enu = ENU((s + n) / 2, (w + e) / 2)
    x1, y1 = enu.to_enu(n, e)
    x0, y0 = enu.to_enu(s, w)
    nx = int(min(max_px, max(8, round((x1 - x0) / res_m))))
    ny = int(min(max_px, max(8, round((y1 - y0) / res_m))))
    res_eff = max((x1 - x0) / nx, (y1 - y0) / ny)
    p = os.path.join(cache, 'dem_%s.npz' % _key([round(v, 5) for v in bbox_ll], nx, ny))
    if os.path.exists(p):
        z = np.load(p)
        return z['dem'], tuple(z['bbox']), float(z['res'])
    q = {'bbox': '%.7f,%.7f,%.7f,%.7f' % (w, s, e, n), 'bboxSR': 4326, 'imageSR': 4326, 'size': '%d,%d' % (nx, ny),
         'format': 'tiff', 'pixelType': 'F32', 'interpolation': 'RSP_BilinearInterpolation', 'f': 'image',
         'noData': -9999}
    raw = http(DEM_URL + '?' + urllib.parse.urlencode(q), timeout=180, tries=3)
    import tifffile
    dem = tifffile.imread(io.BytesIO(raw)).astype(np.float32)
    dem[(dem < -500) | (dem > 9000)] = np.nan
    np.savez_compressed(p, dem=dem, bbox=np.array([w, s, e, n]), res=res_eff)
    return dem, (w, s, e, n), res_eff


def fetch_naip(bbox_ll, cache, res_m=0.6, max_px=2000):
    """NAIP RGB mosaic from the USGS National Map image service (anonymous, public domain; not the
    requester-pays AWS buckets). Returns (uint8[ny,nx,3] row 0 = north, bbox) or None if the service has no
    coverage."""
    _check_cache(cache)
    from .geo import ENU
    w, s, e, n = bbox_ll
    enu = ENU((s + n) / 2, (w + e) / 2)
    x1, y1 = enu.to_enu(n, e)
    x0, y0 = enu.to_enu(s, w)
    nx = int(min(max_px, max(8, round((x1 - x0) / res_m))))
    ny = int(min(max_px, max(8, round((y1 - y0) / res_m))))
    p = os.path.join(cache, 'naip_%s.npz' % _key([round(v, 5) for v in bbox_ll], nx, ny))
    if os.path.exists(p):
        z = np.load(p)
        return z['rgb'], tuple(z['bbox'])
    q = {'bbox': '%.7f,%.7f,%.7f,%.7f' % (w, s, e, n), 'bboxSR': 4326, 'imageSR': 4326, 'size': '%d,%d' % (nx, ny),
         'format': 'jpg', 'f': 'image'}
    try:
        raw = http(NAIP_URL + '?' + urllib.parse.urlencode(q), timeout=120, tries=2)
        from PIL import Image
        rgb = np.asarray(Image.open(io.BytesIO(raw)).convert('RGB'))
    except Exception as ex:
        log('NAIP unavailable (%s): skipping roof colour' % str(ex)[:80])
        return None
    if rgb.std() < 2:
        return None
    np.savez_compressed(p, rgb=rgb, bbox=np.array([w, s, e, n]))
    return rgb, (w, s, e, n)


# ---------------------------------------------------------------- USGS 3DEP LiDAR (EPT)

def fetch_lidar(enu, route_xy, cache, dem=None, buffer_m=60.0, max_points=5_000_000, min_spacing=0.3):
    """Optional: USGS 3DEP LiDAR from the anonymous EPT bucket s3://usgs-lidar-public, clipped to `buffer_m`
    around the route polyline `route_xy` (N,2 ENU about `enu`) and thinned to <= max_points. Needs pyproj and
    laspy[lazrs]. Returns float32 (M, 4): ENU x, y, absolute z (project vertical datum, shifted so its ground
    points match the DEM when `dem` is given) and the ASPRS class, or None if no project covers the route.
    Reads only the octree nodes that intersect the buffered route box, down to ~`min_spacing` m point spacing."""
    _check_cache(cache)
    try:
        import laspy
        import pyproj
    except ImportError:
        log("--lidar needs pyproj and laspy[lazrs]: VIRTUAL_ENV=<venv> uv pip install pyproj 'laspy[lazrs]'")
        return None
    from scipy.spatial import cKDTree
    from shapely.geometry import Point, shape
    p = os.path.join(cache, 'lidar_%s.npz' % _key(np.round(route_xy[::20], 1).tolist(), buffer_m, max_points))
    if os.path.exists(p):
        return np.load(p)['pts']
    route_xy = np.asarray(route_xy, np.float64)
    lat0, lon0 = enu.to_ll(route_xy[0, 0], route_xy[0, 1])
    res = json.loads(http(EPT_RESOURCES, timeout=120))
    cands = [f for f in res['features'] if shape(f['geometry']).contains(Point(float(lon0), float(lat0)))]
    if not cands:
        log('no USGS LiDAR project covers the route')
        return None
    # the newest project is usually the best; the name ends in the year
    cands.sort(key=lambda f: f['properties']['name'][-4:] if f['properties']['name'][-4:].isdigit() else '0', reverse=True)
    prop = cands[0]['properties']
    base = prop['url'].rsplit('/', 1)[0] + '/'
    ept = json.loads(http(base + 'ept.json', timeout=60))
    wkt = ept['srs'].get('wkt') or 'EPSG:%s' % ept['srs']['horizontal']
    crs = pyproj.CRS.from_user_input(wkt)
    to_crs = pyproj.Transformer.from_crs('EPSG:4326', crs, always_xy=True)
    to_ll = pyproj.Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)
    log('lidar project', prop['name'], '(%s points in the project)' % prop.get('count'))
    # route box in the project's CRS (x/y expanded by the buffer; CRS scale distortion < 30% at 3857 so pad)
    lat, lon = enu.to_ll(route_xy[:, 0], route_xy[:, 1])
    cx, cy = to_crs.transform(lon, lat)
    pad = buffer_m * 1.5
    box = (cx.min() - pad, cy.min() - pad, cx.max() + pad, cy.max() + pad)
    b = ept['bounds']
    bmin, size = np.array(b[:3], float), float(b[3] - b[0])
    span = float(ept.get('span', 128))
    max_depth = 0
    while size / span / 2 ** max_depth > min_spacing and max_depth < 16:
        max_depth += 1

    def node_box(d, x, y):
        s = size / 2 ** d
        return bmin[0] + x * s, bmin[1] + y * s, bmin[0] + (x + 1) * s, bmin[1] + (y + 1) * s

    def hits(d, x, y):
        a = node_box(d, x, y)
        return not (a[2] < box[0] or a[0] > box[2] or a[3] < box[1] or a[1] > box[3])

    nodes, seen = [], set()

    def walk(key, pages):
        d, x, y, z = (int(v) for v in key.split('-'))
        if key in seen or not hits(d, x, y) or d > max_depth:
            return
        seen.add(key)
        n = pages.get(key)
        if n is None:
            return
        if n == -1:  # subtree in its own hierarchy page
            sub = json.loads(http(base + 'ept-hierarchy/%s.json' % key, timeout=60))
            pages = dict(pages)
            pages.update(sub)
            n = pages.get(key, 0)
        if n > 0:
            nodes.append(key)
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    walk('%d-%d-%d-%d' % (d + 1, 2 * x + dx, 2 * y + dy, 2 * z + dz), pages)

    root = json.loads(http(base + 'ept-hierarchy/0-0-0-0.json', timeout=60))
    walk('0-0-0-0', root)
    log('lidar: %d octree nodes intersect the route box (max depth %d)' % (len(nodes), max_depth))
    chunks = []
    for k, key in enumerate(nodes):
        raw = http(base + 'ept-data/%s.laz' % key, timeout=120, tries=3)
        las = laspy.read(io.BytesIO(raw))
        x, y, z = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)
        lo, la = to_ll.transform(x, y)
        ex, ey = enu.to_enu(la, lo)
        chunks.append(np.stack([ex, ey, z, np.asarray(las.classification, np.float64)], 1))
        if k % 20 == 0:
            log('lidar node %d/%d' % (k + 1, len(nodes)))
    if not chunks:
        return None
    pts = np.concatenate(chunks)
    # clip to buffer_m around the route polyline (distance to densely sampled route)
    seg = np.hypot(*np.diff(route_xy, axis=0).T)
    cs = np.concatenate([[0], np.cumsum(seg)])
    dense = np.stack([np.interp(np.arange(0, cs[-1], 2.0), cs, route_xy[:, i]) for i in (0, 1)], 1)
    d, _ = cKDTree(dense).query(pts[:, :2])
    pts = pts[d <= buffer_m]
    if len(pts) > max_points:
        pts = pts[np.random.default_rng(0).choice(len(pts), max_points, replace=False)]
    if dem is not None and len(pts):
        g = pts[pts[:, 3] == 2]
        if len(g) > 50:
            off = float(np.median(dem.elevation(g[::20, 0], g[::20, 1]) - g[::20, 2]))
            log('lidar vertical offset to DEM %.2f m' % off)
            pts[:, 2] += off
    pts = pts.astype(np.float32)
    np.savez_compressed(p, pts=pts)
    log('lidar: %d points kept' % len(pts))
    return pts
