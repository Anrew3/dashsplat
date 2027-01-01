# Lanes

`pipeline/semantics/lanes.py` turns the ground atlas into the N4 file `maps/semantics/lanes.json` with classical
computer vision (no model). Run it with:

    python -m pipeline.semantics.lanes --ground <scene>/ground/ground.json --out maps/semantics/lanes.json \
        [--truth lanes_truth.json] [--preview overlay.png] [--no-road-edges]

Test: `python -m pytest pipeline/semantics/tests/test_lanes.py -s` from the repository root.

## Method

1. Mosaic. Tiles are read from `ground.json` (RGBA WebP, optional provenance PNG). Only the interior of each tile is
   used (the 8-texel gutter duplicates neighbours), placed at `(xMin - x0, yMin - y0) / 4 cm`; 1 and 2 cm tiles are
   box-averaged to the 4 cm working pitch (colour weighted by alpha). A 4 cm block counts as observed when it is
   covered and at least half of its covered texels have provenance 255. Predicted (127) and unsupported texels never
   produce paint. Raster row 0 is south, texel (col,row) centre = `(x0,y0) + 0.04*(col+0.5,row+0.5)`, which is the
   same mapping as `viewer/src/render/groundAtlas.ts` (`geometry()`).
2. Paint. Luminance (blurred 1 px, unobserved texels filled with the median) goes through a white top-hat with a
   0.8 m ellipse; threshold = Otsu clamped to [25, 90]. Yellow = HSV hue 15-38 (OpenCV scale), S >= 90, V >= 110,
   accepted when the top-hat is at least half the threshold. Small blobs (< 0.04 m^2) are dropped.
3. Crosswalks. Rectangular components 1.5-6.5 m x 0.15-0.9 m are linked when parallel (12 deg), with similar length
   and width (30 %), centres 0.3-1.8 m apart across the long axis and within 0.8 m along it. A group of three or more
   becomes a `crosswalk` polygon (convex hull, first point repeated at the end).
4. Lines. The remaining paint is skeletonised (skimage), split at junction pixels into branches, each branch traced
   into the longest path and simplified with Douglas-Peucker at 5 cm. Branches are chained greedily along their end
   tangents: gap <= 12.5 m (fits the common 3 m paint / 9 m gap), heading difference < 10 deg, connector direction < 10 deg, lateral offset < 0.6 m, same
   colour. A gap of at least 0.8 m whose connector is >= 70 % observed is a real dash gap; chains never bridge a real
   gap next to a segment longer than 8 m.
5. Classification of a chain. `stop_line`: straight (>= 0.92), 2.5-14 m, one segment run without real gaps, and within
   25 deg of perpendicular to the nearest long (>= 10 m or >= 3 dashes) chain within 40 m. `lane_dashed`: at least two
   segments with a real gap and median segment <= 8 m, or a single painted piece shorter than 4.5 m. Everything else
   long and thin is `lane_solid`. Colour is yellow when most of the line's pixels are yellow.
6. `road_edge` (heuristic). The road colour is the median colour within 1.5 m of the lane lines but off the paint; the
   connected region of similar colour (plus paint and its blur halo) is cleaned morphologically and its outer contour
   is cut where it touches unobserved texels. It needs asphalt that differs in colour from the verge and is the least
   reliable output; `--no-road-edges` switches it off.
7. Output points are world metres; z comes from the tile 9x9 grid using the viewer's mesh split (SW-NE diagonal,
   triangles SW,SE,NE and SW,NE,NW), so it agrees with `surfaceAt`. `observed_frac` is the fraction of samples (
   10 cm) along the line that fall on observed texels, including dash gaps.

Conventions worth knowing in the viewer: a `lane_dashed` line is one polyline through all its dashes (the gaps are the
straight connectors; the dash pattern has to be re-drawn), a `crosswalk` repeats its first point as its last, ids are
integers.

## Measured (synthetic 2x2-tile atlas, 20.48 m x 20.48 m, 2 cm)

Point-to-polyline distance < 15 cm, samples every 5 cm, see `report/lanes-synthetic.png`. The atlas has Gaussian and
speckle noise, a predicted block, and a dash crossing the tile seam. Recall over truth samples that are on
observed texels / over all truth samples (the missed part lies in the predicted block):

| kind | precision | recall (observed) | recall (all) |
|---|---|---|---|
| all | 1.00 | 0.995 | 0.877 |
| lane_solid | 1.00 | 1.00 | 0.843 |
| lane_dashed | 1.00 | 0.997 | 0.997 |
| stop_line | 1.00 | 0.966 | 0.966 |
| crosswalk | 1.00 | 1.00 | 1.00 |
| road_edge | 1.00 | 0.991 | 0.832 |

Runtime on that atlas 0.5 s, 115 MB. Results on the full fixture (Task A) are not measured yet.

## Limits

- The mosaic is held in memory (uint8 RGB + two masks, about 5 bytes per 4 cm texel): a 1 km x 90 m outer band is
  roughly 280 MB before the temporary arrays.
- Arrows, text and hatching are discarded (not long and thin); a stop line touching a crossing line is split at the
  junction and relies on chaining to be rejoined.
- A short solid piece at the end of the observed area (< 4.5 m) is labelled `lane_dashed`.
- Stop-line orientation is judged against the nearest long line, which is wrong near a cross-street whose lines are
  longer than the main road's.
