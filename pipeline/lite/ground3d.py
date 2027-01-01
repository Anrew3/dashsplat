"""Photo ground atlas draped on the real ground: ipm_atlas.py's views, scores and blending, but every texel is
projected into the cameras at its measured height (pipeline/lite/heightfield.py) instead of the flat plane z = 0,
and each tile's height grid carries that height field (65x65 = 16 cm vertex spacing near the path, 9x9 beyond).

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pipeline.lite.ground3d --root $RS --t0 20 --t1 30 \
        --heights $RS/work-texture/heightfield.npz --out $SCENE/ground [--refine-pitch] [--grid 65]

Why re-project: a 15 cm curb top seen from a camera 1.5 m up and 8 m away lands 0.8 m off on a flat-ground
projection, so a flat atlas draped on a 3D ground would put the curb's texture on the road. With the height in the
projection the photo lands where the surface is. Same output format (reality-ground v1, pipeline/groundtex/FORMAT.md);
viewers read the larger `grid` as they read the 9x9 one. The coarse projection node spacing is 4 texels (8 cm at
2 cm texels; ipm_atlas uses 8) so a curb edge is not smeared over 16 cm.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.lite import ipm_atlas as ipm  # noqa: E402
from pipeline.lite.common import atomic_write_json  # noqa: E402


class HeightField:
    """Bilinear h(x, y) over the fused 5 cm field; unknown cells are filled by wide normalised convolution, and
    far from any measurement the height eases to the ego path's height (nearest path sample; 0 for the planar
    dead-reckoned poses)."""

    def __init__(self, npz, fill_sigma_m=1.5, path_xyz=None):
        d = np.load(npz)
        self.origin, self.cell = d["origin"].astype(np.float64), float(d["cell"])
        h = d["h"].astype(np.float32)
        ok = np.isfinite(h)
        self.known = ok
        s = fill_sigma_m / self.cell
        small = 4  # fill on a 4x coarser grid (cheap), then upsample
        hc = ndimage.zoom(np.where(ok, h, 0), 1 / small, order=1)
        wc = ndimage.zoom(ok.astype(np.float32), 1 / small, order=1)
        num = ndimage.gaussian_filter(hc * wc, s / small)
        den = ndimage.gaussian_filter(wc, s / small)
        base = np.zeros_like(hc)
        if path_xyz is not None and len(path_xyz):
            from scipy.spatial import cKDTree
            gy, gx = np.mgrid[:hc.shape[0], :hc.shape[1]]
            xy = np.stack([self.origin[0] + (gx + 0.5) * self.cell * small, self.origin[1] + (gy + 0.5) * self.cell * small], -1)
            _, i = cKDTree(path_xyz[:, :2]).query(xy.reshape(-1, 2))
            base = path_xyz[i, 2].reshape(hc.shape).astype(np.float32)
        a = np.clip(den / 0.05, 0, 1)
        fill = np.where(den > 1e-4, num / np.maximum(den, 1e-9), 0) * a + base * (1 - a)
        fill = ndimage.zoom(fill, (h.shape[0] / fill.shape[0], h.shape[1] / fill.shape[1]), order=1)
        self.path_xyz = path_xyz
        self.h = np.where(ok, h, fill[:h.shape[0], :h.shape[1]]).astype(np.float32)

    def __call__(self, x, y):
        c = (np.asarray(x) - self.origin[0]) / self.cell - 0.5
        r = (np.asarray(y) - self.origin[1]) / self.cell - 0.5
        v = ndimage.map_coordinates(self.h, [r.ravel(), c.ravel()], order=1, mode="constant", cval=np.nan)
        out = np.where(np.isfinite(v), v, 0.0)
        if self.path_xyz is not None and (~np.isfinite(v)).any():
            from scipy.spatial import cKDTree
            q = np.stack([np.ravel(x), np.ravel(y)], 1)[~np.isfinite(v)]
            out[~np.isfinite(v)] = self.path_xyz[cKDTree(self.path_xyz[:, :2]).query(q)[1], 2]
        return out.reshape(np.shape(x))

    def measured_near(self, x, y, r_m=1.0):
        c = np.clip(((np.asarray(x) - self.origin[0]) / self.cell).astype(int), 0, self.h.shape[1] - 1)
        r = np.clip(((np.asarray(y) - self.origin[1]) / self.cell).astype(int), 0, self.h.shape[0] - 1)
        k = max(1, int(r_m / self.cell))
        kn = ndimage.maximum_filter(self.known[::k, ::k], 3)
        return kn[np.clip(r // k, 0, kn.shape[0] - 1), np.clip(c // k, 0, kn.shape[1] - 1)]


class HeightAtlas(ipm.Atlas):
    def __init__(self, *a, heights=None, **k):
        super().__init__(*a, **k)
        self.H = heights

    def tile_geom(self, tx, ty, ts):
        p, N, K, Xw, h = super().tile_geom(tx, ty, ts)
        Xw = Xw.copy()
        Xw[..., 2] = self.H(Xw[..., 0], Xw[..., 1])
        return p, N, K, Xw, h


def write_grids(ground_json, H, grid_n=65):
    g = json.loads(Path(ground_json).read_text())
    n_fine = 0
    for t in g["tiles"]:
        x0, y0, x1, y1 = t["bounds"]
        xs = np.linspace(x0, x1, grid_n)
        X, Y = np.meshgrid(xs, np.linspace(y0, y1, grid_n))
        fine = bool(H.measured_near(X, Y, 1.0).any())
        n = grid_n if fine else 9
        X, Y = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
        z = H(X, Y)
        t["grid"] = {"rows": n, "cols": n, "z": [round(float(v), 3) for v in z.ravel()]}
        n_fine += fine
    g["heights"] = {"source": "pipeline/lite/heightfield.py", "fine_grid": grid_n, "fine_tiles": n_fine}
    atomic_write_json(ground_json, g)
    return n_fine


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--heights", required=True, type=Path)
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=60.0)
    ap.add_argument("--cams", default=",".join(ipm.CAMS))
    ap.add_argument("--grid", type=int, default=65)
    ap.add_argument("--coarse", type=int, default=4, help="projection node spacing in texels (ipm_atlas: 8)")
    ap.add_argument("--refine-pitch", action="store_true")
    ap.add_argument("--pitch-from", help="pitch.json of an earlier --refine-pitch run of the same window (skips the search)")
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--no-deband", action="store_true", help="V5 atlas: per-camera gains + near-hard view ownership")
    ap.add_argument("--tau-low", type=float, default=0.35)
    ap.add_argument("--blend-k", type=int, default=16)
    ap.add_argument("--owner-dir", help="write per-texel owning-view index PNGs (diagnostics)")
    ipm.add_v9_args(ap)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--grids-only", action="store_true", help="only rewrite the height grids of an existing atlas")
    a = ap.parse_args(argv)
    T0 = time.time()
    from pipeline.common.rig import Trajectory
    tr = Trajectory(a.root / "poses/ego.npz")
    H = HeightField(a.heights, path_xyz=tr.T_world_ego(np.arange(max(a.t0 - 5, float(tr.t[0])), min(a.t1 + 5, float(tr.t[-1])), 0.1))[:, :3, 3])
    if not a.grids_only:
        ipm.COARSE = a.coarse
        pitch = {}
        if a.pitch_from:
            table = json.loads(Path(a.pitch_from).read_text())["t_raw_smoothed_rad"]
            pitch = ipm.pitch_offsets(a.root, a.t0, a.t1, table)
            atomic_write_json(a.out / "pitch.json", {"t_raw_smoothed_rad": table})
        elif a.refine_pitch:
            pitch, table = ipm.lane_pitch(a.root, a.t0, a.t1)
            atomic_write_json(a.out / "pitch.json", {"t_raw_smoothed_rad": table})
        at = HeightAtlas(a.root, a.t0, a.t1, cams=[c for c in a.cams.split(",")], pitch=pitch, heights=H,
                        deband=not a.no_deband, tau_low=a.tau_low, blend_k=a.blend_k, owner_dir=a.owner_dir, **ipm.v9_kwargs(a))
        at.run(a.out, quality=a.quality, limit=a.limit)
    n = write_grids(a.out / "ground.json", H, a.grid)
    print(f"{a.out}/ground.json: height grids written ({n} tiles at {a.grid}x{a.grid}), {time.time() - T0:.0f} s")


if __name__ == "__main__":
    main()
