# Map data layer (Task M)

Open map data as background fill around a drive that has GPS: buildings with height and roof shape, terrain, roads,
trees and lamps, optional LiDAR points and NAIP roof colour. Photos first: the viewer draws it only where nothing
was observed (see "Viewer"). A drive without GPS is skipped with a message (`hf5min` has none on purpose; a
location is never guessed from the road shape).

```
python -m pipeline.mapdata build $RS --scene <scene dir> [--buffer 500] [--lidar] [--aerial] [--no-align] [--no-overture]
python -m pipeline.mapdata devtrack $RS       # synthetic dev drive, see below
python -m pytest pipeline/mapdata/tests -q    # alignment tests, no network
```

Venv: `~/orca/dashsplat/.venv` with `shapely` (needed), `pyproj` and `laspy[lazrs]` (only for
`--lidar`), `pyarrow` (Overture). The `overturemaps` package is not needed: `fetch.fetch_overture` reads the same
GeoParquet with pyarrow's anonymous S3 filesystem and a bbox filter on the `bbox` column.

## Sources and rules (research/09 section B)

| Source | Access | Limits we keep |
|---|---|---|
| OSM | Overpass, one query for the whole box | at most 1 query/s (`OVERPASS_GAP_S` 1.2), generic `User-Agent: dashsplat-mapdata/0.1`, exponential back-off over three mirrors on 429/502/timeouts, cached by query |
| Overture buildings + transportation | GeoParquet on public S3, newest release | the first query lists about 500 files and takes 1-3 minutes; cached per box and release |
| USGS 3DEP DEM | National Map ImageServer `exportImage`, EPSG:4326 float32, requested at 1 m (the service returns 1 m where it has it, else the 1/3 arc-second DEM) | one request per box |
| USGS 3DEP LiDAR (`--lidar`) | EPT `s3://usgs-lidar-public`, project chosen from `usgs.entwine.io/boundaries/resources.geojson`, only the octree nodes that touch the route box, down to 0.3 m spacing | clipped to 60 m around the route, thinned to at most 5 M points, ground points shifted onto the DEM |
| NAIP (`--aerial`) | USGS National Map `USGSNAIPImagery` ImageServer (anonymous) | the requester-pays AWS buckets are not used; if the service returns nothing the roofs stay untinted and the log says so |

Not used: Google Photorealistic 3D Tiles (licence). The cache `$RS/mapdata/cache` refuses to grow past 1 GB.

## Pipeline (`build.py`)

1. `geo.load_drive_gps`: `data/drive/timeline.npz` `lat`/`lon` + `meta.json` `origin_lat/lon` (ingest.py:188, :228).
   ENU is `x = (lon - lon0) R cos(lat0)`, `y = (lat - lat0) R`, the same formula as ingest's `gps_x/gps_y`.
2. `fetch`: OSM, Overture, DEM, optional NAIP / LiDAR for the route bbox plus `--buffer` (500 m = the viewer's far field).
3. `osmdata` parses; `conflate.conflate` merges: Overture vs OSM footprints with IoU > 0.5 become one building (OSM
   geometry and roof tags, height from whichever has one); `building:part` sets replace the parent they cover.
   Height: `height`, else `building:levels` x 3 m, else Overture `height` / floors, else **6 m flagged `predicted`**.
4. `terrain`: DEM to a 2 m ENU grid (row 0 south), relative to the DEM elevation at the drive origin (`z0`).
   `dz` = median(ego z - terrain z) along the drive when `poses/ego.npz` exists (assumes ego z is the road surface).
5. `align`: when `maps/semantics/voxels.npz` (N2) and/or `lanes.json` (N4) exist, 2D rigid ICP of the map against
   them (below). The map is shifted, never the drive. Without them the shift is 0 and the log says so.
6. Export N8 into `<scene>/mapdata/`.

### N8: `mapdata.json`

`{format:"dashsplat-mapdata", version:1, attribution[], origin{lat,lon,z0}, extent[xmin,ymin,xmax,ymax],
shift{x,y,theta_deg,z,center,applied,sigma,reason,residual_before,residual_after}, buildings{file,count,predicted},
roads{file,count}, pois{file,count}, terrain{file,cols,rows,x0,y0,cell,zmin,scale,source,requested_res},
lidar{file,count,x0,y0,z0,res}|false, sources{...}}` plus:

- `buildings.json` items `{id, src, ring[x,y,...] (shift applied), zb, h (to the ridge), minH, roof, roofH, hsrc,
  predicted, color|null}`.
- `roads.json` items `{id, hw, name, lanes, oneway, width, pts[x,y,z,...]}`; `pois.json` items `{kind,x,y,z,h?,crown?}`.
- `terrain.bin`: int16 LE centimetres, `z = zmin + v * scale`, row-major from the south, drive frame.
- `lidar.bin`: records of `uint16 x, y, z` (0.05 m steps from `x0, y0, z0`) + `uint8` ASPRS class (7 bytes).

## Alignment (`align.py`)

Evidence: building / wall voxels (classes 2, 3) of N2 in a 0.5-4 m height band, one point per 0.25 m cell; N4 lane
lines (`lane_solid`, `lane_dashed`, `road_edge`). Map side: footprint edges sampled every 0.5 m with normals, and
predicted painted lines from each road (edges at +-width/2, lane boundaries every width / lanes). Point-to-line ICP
(translation + rotation about the route centre), gate 6, 4, 3, 2 m, Huber weights, 15 % trimmed, lanes gated to half
a lane. Rejected (map left in place) when the shift exceeds 8 m or the rotation 3 degrees. `sigma` is the
Gauss-Newton standard deviation (x m, y m, rotation deg); along-track is the weak direction on a straight road.
`tests/test_align.py` shifts a synthetic city (2 roads, 33 buildings, 10 cm noise) by a known offset and checks the
recovered transform brings the map back to within 0.3 m and 0.25 degrees (translations up to 5 m, rotation 0.6 degrees,
buildings only, lanes + buildings, zero shift, over-limit shift rejected, no evidence).

## Dev location and fixtures

Public, well-mapped US suburban arterial: **El Camino Real in Sunnyvale, California** (OSM `highway=primary`, one-way
eastbound carriageway, 3-5 lanes), starting 37.3522 N 122.0004 W, about 1 km east. `devtrack` chains the OSM ways
(`w50108417` onward) into a 10 Hz, 10 m/s track and writes a synthetic `$RS` (`data/drive/timeline.npz` with lat/lon,
`meta.json` origin, `poses/ego.npz`) with no camera data. The work directory is
`~/orca/dashsplat-work/mapdev/` (not in git). The user's HW3 clips and the HF dataset's location
are not used.

## Viewer

`viewer/src/scene/mapdata.ts` loads N8; `viewer/src/render/mapLayer.ts` draws it:

- buildings extruded with `flat`, `hipped`, `gabled`, `pyramidal` (and `skillion`; `dome`, `mansard`, `gambrel`,
  `round` fall back to the nearest of those) roofs by splitting the footprint triangulation along the roof's crease
  lines in the footprint's oriented box; walls to the eaves, roof height from `roof:height` else 2.5-3 m capped at
  30 % of the short side; muted massing material, predicted heights tinted blue-grey, NAIP roof colour mixed in;
- terrain mesh from the DEM (4 m cells for large grids), road ribbons draped on it, OSM trees and lamps instanced,
  LiDAR as small points when fetched; haze from 140 m to full fog at 480 m;
- observed wins: a wall piece is dropped where an N2 building / wall voxel is within 1.5 m (the roof goes when half
  the walls are observed), terrain and road vertices sink under the textured ground wherever the atlas has a surface
  (`atlas.surfaceAt`);
- an always-visible credit line while the layer is on; `?map=0` switches the layer off.
