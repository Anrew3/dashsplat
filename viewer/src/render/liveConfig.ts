// What Live mode draws on top of the splats (V5): how the photographed road is composited with the splats, and
// whether reconstructed instances are drawn. Resolved from the URL, else the scene's map.json / rsb index "live"
// block, else the defaults below (chosen on hf-v5, viewer/README.md "Live road").
//
//   road: "a" atlas + all splats (ground splats give way only within 0.2 m of the mesh: the old behaviour)
//         "b" atlas + splats that give way more widely where the atlas is opaque: ground-layer splats up to
//             `groundUp` m above the mesh, other splats up to `sceneryUp` m (road fuzz, kerb-height scatter),
//             both down to `below` m under it
//         "c" atlas drawn again over the splats (no depth bias needed: splats do not write depth); whatever a
//             splat draws in front of the road is overdrawn too, so it is an upper bound, not a default
//   atlas: "all" the whole photo atlas (default); "road" ground/ground-road.json, the atlas only on road-class texels
//         (pipeline/lite/atlas_roadmask.py; sidewalk / verge / grass stay splats), falls back to "all" without that file
//   instances: reconstructed poles / signs / lights / trees drawn in Live (photo colours only)
export type LiveConfig = { road: "a" | "b" | "c"; groundUp: number; sceneryUp: number; below: number; instances: boolean; atlas: "all" | "road" };

export const LIVE_DEFAULT: LiveConfig = { road: "b", groundUp: 1.0, sceneryUp: 0.35, below: 1.0, instances: false, atlas: "all" };

type Src = { live?: { road?: string; groundUp?: number; sceneryUp?: number; below?: number; instances?: boolean; atlas?: string } } | null | undefined;

export function resolveLive(params: URLSearchParams, ...sources: Src[]): LiveConfig {
  const c: LiveConfig = { ...LIVE_DEFAULT };
  for (const s of sources.slice().reverse()) {
    const l = s?.live;
    if (!l) continue;
    if (l.road === "a" || l.road === "b" || l.road === "c") c.road = l.road;
    for (const k of ["groundUp", "sceneryUp", "below"] as const) if (typeof l[k] === "number") c[k] = l[k]!;
    if (typeof l.instances === "boolean") c.instances = l.instances;
    if (l.atlas === "all" || l.atlas === "road") c.atlas = l.atlas;
  }
  const r = params.get("road");
  if (r === "a" || r === "b" || r === "c") c.road = r;
  const up = params.get("roadUp");
  if (up) {
    const v = up.split(",").map(Number);
    if (Number.isFinite(v[0])) c.groundUp = v[0];
    if (Number.isFinite(v[1])) c.sceneryUp = v[1];
    if (Number.isFinite(v[2])) c.below = v[2];
  }
  const at = params.get("atlas");
  if (at === "all" || at === "road") c.atlas = at;
  const inst = params.get("instances");
  if (inst === "1" || inst === "live") c.instances = true;
  else if (inst === "0" || inst === "clean") c.instances = false;
  return c;
}
