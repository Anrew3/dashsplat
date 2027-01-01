"""DEM (EPSG:4326 raster from fetch_dem) -> regular ENU terrain grid + height lookup.

The grid is x east, y north, row 0 = south (the ground atlas convention, pipeline/groundtex/FORMAT.md). Heights are
relative to z0, the DEM elevation at the drive origin, so terrain z = 0 at the first frame like every other
dashsplat world coordinate.
"""
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter


class Dem:
    def __init__(self, dem, bbox_ll, enu):
        self.dem = dem.astype(np.float32)
        self.w, self.s, self.e, self.n = bbox_ll
        self.enu = enu
        ny, nx = dem.shape
        self.nx, self.ny = nx, ny
        # fill nodata with nearest valid so lookups never return NaN inside the box
        bad = ~np.isfinite(self.dem)
        if bad.any():
            if bad.all():
                self.dem[:] = 0.0
            else:
                from scipy.ndimage import distance_transform_edt
                idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
                self.dem = self.dem[tuple(idx)]

    def elevation(self, x, y):
        """absolute DEM elevation (m) at ENU x, y (arrays)."""
        lat, lon = self.enu.to_ll(x, y)
        col = (np.asarray(lon) - self.w) / (self.e - self.w) * self.nx - 0.5
        row = (self.n - np.asarray(lat)) / (self.n - self.s) * self.ny - 0.5
        return map_coordinates(self.dem, [row, col], order=1, mode='nearest')


def terrain_grid(dem, enu, bbox_enu, cell=2.0, z0=None, smooth_m=1.0):
    """Sample the DEM on a regular ENU grid. Returns dict(x0, y0, cell, cols, rows, z (rows, cols) float32 relative
    to z0, z0)."""
    xmin, ymin, xmax, ymax = bbox_enu
    cols = int(np.ceil((xmax - xmin) / cell)) + 1
    rows = int(np.ceil((ymax - ymin) / cell)) + 1
    xs = xmin + np.arange(cols) * cell
    ys = ymin + np.arange(rows) * cell
    X, Y = np.meshgrid(xs, ys)
    z = dem.elevation(X.ravel(), Y.ravel()).reshape(rows, cols)
    if smooth_m > 0:
        z = gaussian_filter(z, smooth_m / cell)
    if z0 is None:
        z0 = float(dem.elevation(np.array([0.0]), np.array([0.0]))[0])
    return dict(x0=float(xmin), y0=float(ymin), cell=float(cell), cols=cols, rows=rows,
                z=(z - z0).astype(np.float32), z0=float(z0))


def quantize(z):
    """int16 centimetres relative to zmin; returns (int16 array, zmin)."""
    zmin = float(np.floor(z.min()))
    q = np.clip(np.round((z - zmin) * 100.0), 0, 32767).astype(np.int16)
    return q, zmin
