"""Synthetic ground atlas in the "reality-ground" v1 format (pipeline/groundtex/FORMAT.md)."""

import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import world as W

TILE = 10.24
GUTTER = 8
COVER_HALF = 20.0  # atlas coverage: |d - ego lane| <= 20 m
OBS_HALF = 10.5  # observed (255) within 10.5 m of the ego path, predicted (127) beyond
S_COVER = (-10.0, 170.0)
S_OBS = (-3.0, 163.0)
TAPER = 1.5


def _hash(ix, iy, seed):
    h = (ix.astype(np.int64) * 73856093) ^ (iy.astype(np.int64) * 19349663) ^ (seed * 83492791)
    h &= 0xFFFFFFFF
    h = (h ^ (h >> 13)) * 1274126177 & 0xFFFFFFFF
    h ^= h >> 16
    return (h & 0xFFFF) / 65535.0


def ground_rgb(x, y, texel=0.02, centre="dashed"):
    """Colour of the textured ground at world points (float arrays of the same shape) -> (...,3) float32."""
    lab = W.ground_label(x, y)
    pnt = W.paint(x, y, centre)
    base = np.zeros(x.shape + (3,), np.float32)
    base[lab == W.ROAD] = (74, 74, 78)
    base[lab == W.SIDEWALK] = (166, 162, 152)
    base[lab == W.TERRAIN] = (96, 118, 66)
    s, d = W.sd(x, y)
    # sidewalk slab joints every 1.5 m, darker lines
    joint = (lab == W.SIDEWALK) & ((np.mod(s, 1.5) < 0.02) | (np.abs(np.abs(d) - W.HALF_ROAD - 0.15) < 0.01))
    base[joint] *= 0.8
    lowfreq = 1.0 + 0.05 * np.sin(x * 0.37 + 0.5) * np.sin(y * 0.29) + 0.03 * np.sin(x * 1.7) * np.sin(y * 2.1)
    ix, iy = np.floor(x / texel), np.floor(y / texel)
    noise = 1.0 + 0.09 * (_hash(ix, iy, 1) - 0.5) * 2
    wear = 0.78 + 0.22 * _hash(np.floor(x / 0.1), np.floor(y / 0.1), 2)
    rgb = base * (lowfreq * noise)[..., None]
    white = (pnt == 1)[..., None]
    yellow = (pnt == 2)[..., None]
    rgb = np.where(white, np.array([232, 232, 226], np.float32) * wear[..., None], rgb)
    rgb = np.where(yellow, np.array([226, 182, 38], np.float32) * wear[..., None], rgb)
    return np.clip(rgb, 0, 255).astype(np.float32)


def coverage_provenance(x, y):
    """alpha (0..1 float) and provenance code (0, 127, 255) at world points."""
    s, d = W.sd(x, y)
    lat = np.abs(d - W.EGO_D)
    a = np.clip((COVER_HALF - lat) / TAPER, 0, 1) * np.clip((s - S_COVER[0]) / TAPER, 0, 1) * np.clip((S_COVER[1] - s) / TAPER, 0, 1)
    obs = (lat <= OBS_HALF) & (s >= S_OBS[0]) & (s <= S_OBS[1])
    # occlusion shadows behind the parked cars (outer right lane), and slow blobs of unseen road
    for cs in (48.0, 85.0, 124.0):
        obs &= ~((s > cs + 2.5) & (s < cs + 7.5) & (d < -3.8) & (d > -7.2))
    blob = np.sin(x * 0.131 + 1.3) * np.sin(y * 0.117 + 0.4) * np.sin((x + y) * 0.071)
    obs &= ~((blob > 0.80) & (np.abs(d) < 12))
    prov = np.where(a > 0, np.where(obs & (a >= 1), 255, 127), 0).astype(np.uint8)
    return a, prov


def _png_bytes(arr):
    bio = io.BytesIO()
    Image.fromarray(arr).save(bio, "PNG", optimize=True)
    return bio.getvalue()


def write_atlas(out: Path, centre="dashed"):
    """Write <out>/ground.json plus tiles/ and prov/. Returns the manifest dict."""
    (out / "tiles").mkdir(parents=True, exist_ok=True)
    (out / "prov").mkdir(parents=True, exist_ok=True)
    ss = np.arange(S_COVER[0], S_COVER[1] + 1, 1.0)
    dd = np.arange(W.EGO_D - COVER_HALF, W.EGO_D + COVER_HALF + 1, 1.0)
    sg, dg = np.meshgrid(ss, dd)
    px, py, _ = W.at(sg.ravel(), dg.ravel())
    ids = set(zip(np.floor(px / TILE).astype(int).tolist(), np.floor(py / TILE).astype(int).tolist()))
    ids |= {(i + a, j + b) for i, j in list(ids) for a in (-1, 0, 1) for b in (-1, 0, 1)}  # neighbours; empty ones are dropped
    tiles = []
    rng = np.random.default_rng(7)
    for i, j in sorted(ids):
        x0, y0 = i * TILE, j * TILE
        # pitch: 2 cm if the tile touches the road, else 4 cm
        cx, cy = np.meshgrid(x0 + np.linspace(0, TILE, 12), y0 + np.linspace(0, TILE, 12))
        a_c, _ = coverage_provenance(cx, cy)
        if not (a_c > 0).any():
            continue
        road = (W.ground_label(cx, cy) == W.ROAD).any()
        ts = 0.02 if road else 0.04
        pix = int(round(TILE / ts))
        size = pix + 2 * GUTTER
        ax = x0 + ts * (np.arange(size) + 0.5 - GUTTER)
        ay = y0 + ts * (np.arange(size) + 0.5 - GUTTER)
        X, Y = np.meshgrid(ax, ay)  # row index = south to north
        alpha, prov = coverage_provenance(X, Y)
        if not (alpha > 0).any():
            continue
        rgb = ground_rgb(X, Y, ts, centre)
        rgb = cv2.GaussianBlur(rgb, (0, 0), 0.7 * 0.02 / ts + 0.4)  # slight blur so paint edges are not razor sharp
        rgb += rng.normal(0, 2.5, rgb.shape).astype(np.float32)  # sensor-like noise on top
        out_rgba = np.zeros((size, size, 4), np.uint8)
        out_rgba[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
        out_rgba[..., 3] = np.round(alpha * 255).astype(np.uint8)
        out_rgba[out_rgba[..., 3] == 0, :3] = 0
        bio = io.BytesIO()
        Image.fromarray(out_rgba).save(bio, "WEBP", quality=90, method=2, exact=True)
        wb = bio.getvalue()
        pb = _png_bytes(prov)
        name, pname = f"tiles/{i}_{j}.webp", f"prov/{i}_{j}.png"
        (out / name).write_bytes(wb)
        (out / pname).write_bytes(pb)
        tiles.append(dict(id=f"{i}_{j}", bounds=[round(x0, 5), round(y0, 5), round(x0 + TILE, 5), round(y0 + TILE, 5)],
                          pixels=pix, gutter=GUTTER, texelSize=ts, texture=name, bytes=len(wb),
                          provenance=pname, provenanceBytes=len(pb),
                          grid=dict(rows=9, cols=9, z=[0.0] * 81)))
    man = dict(format="reality-ground", version=1, colour="camera-rgb-code", alpha="straight-coverage",
               mips="viewer-generated", provenance=dict(codes={"0": "unsupported", "127": "predicted", "255": "observed"}),
               hideGroundSplats=dict(layer="ground", opaqueAlpha=0.98, heightTolerance=0.20),
               intervals=[[0.0, 20.0]], tiles=tiles)
    (out / "ground.json").write_text(json.dumps(man, separators=(",", ":")))
    return man
