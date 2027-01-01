// The scene's semantic map (interface N5, written by pipeline/semantics/export.py): semantics/semantics.json with
// the voxel size, the class table and the voxel files, 8-byte little-endian records (int16 i, j, k, uint8 label,
// uint8 conf*255; voxel centre = origin + (ijk + 0.5) * size), and copies of lanes.json (N4) and static.json (N3).
// Version 2 splits the voxels into chunks of voxel columns, each with its own origin and file (`voxel.chunks`),
// so a map is no longer limited to int16 indices (8.19 km at 0.25 m); version 1 has one origin and one file.
// Both decode to one Voxels block with int32 indices relative to the first chunk's origin, drawn as a single
// instanced mesh. Everything is optional: a scene without semantics/ simply has no Clean layers.

export type VoxelChunk = { origin: [number, number, number]; count: number; file: string };

export type SemanticClass = { id: number; name: string; color: string };

export type SemanticsJson = {
  format: "dashsplat-semantics";
  version: number;
  /** version 1: origin + file; version 2: chunks */
  voxel: { size: number; origin: [number, number, number]; count: number; file?: string; chunks?: VoxelChunk[] };
  classes: SemanticClass[];
  lanes: string;
  static: string;
};

export type LaneKind = "lane_solid" | "lane_dashed" | "stop_line" | "crosswalk" | "road_edge";
/** N4: a lane_dashed line is one polyline through all its dashes (straight connectors over the gaps); a crosswalk
 *  is a closed polygon whose first point is repeated at the end */
export type LaneLine = { id: number; kind: LaneKind; color: "white" | "yellow"; width_m: number; points: [number, number, number][]; observed_frac?: number };
export type LanesJson = { format: "dashsplat-lanes"; version: number; lines: LaneLine[] };

export type StaticKind = "pole" | "traffic_light" | "sign" | "street_light";
/** N3: x, y, z is the base on the ground (z = ground height under the object); yaw points from the post towards
 *  the arm / lamp head, for a sign it is the plate's facing; size = [across yaw, along yaw, height]. A
 *  traffic_light is one object per mast: its base is the post, `head` the centre of the farthest lamp head,
 *  `arm_length` the post-to-head distance and `lamps` every head on the mast (older files have none of these and
 *  put a traffic_light at its head's xy instead) */
export type StaticObject = {
  id: number; kind: StaticKind; x: number; y: number; z: number; height: number; yaw: number; size: [number, number, number];
  n_voxels?: number; conf?: number; head?: [number, number, number]; arm_length?: number; lamps?: [number, number, number][];
};
export type StaticJson = { format: "dashsplat-static"; version: number; objects: StaticObject[] };

/** ijk relative to origin (int32: a long drive exceeds int16) */
export type Voxels = { size: number; origin: [number, number, number]; count: number; ijk: Int32Array; label: Uint8Array; conf: Uint8Array };

export type Semantics = { meta: SemanticsJson; voxels: Voxels | null; lanes: LaneLine[]; objects: StaticObject[] };

async function getJson<T>(url: string): Promise<T | null> {
  try {
    const r = await fetch(url);
    return r.ok ? ((await r.json()) as T) : null;
  } catch {
    return null;
  }
}

function chunksOf(meta: SemanticsJson): VoxelChunk[] {
  const v = meta.voxel;
  if (!v) return [];
  if (meta.version >= 2) return (v.chunks ?? []).filter((c) => c.count > 0 && c.file);
  return v.count > 0 && v.file ? [{ origin: v.origin, count: v.count, file: v.file }] : [];
}

/** all chunks into one block, indices relative to the first chunk's origin (chunk origins lie on the voxel grid) */
function decodeVoxels(bufs: (ArrayBuffer | null)[], chunks: VoxelChunk[], size: number): Voxels | null {
  let total = 0;
  const ns = chunks.map((c, i) => {
    const n = bufs[i] ? Math.min(c.count, Math.floor(bufs[i]!.byteLength / 8)) : 0;
    total += n;
    return n;
  });
  const first = chunks.findIndex((_, i) => ns[i] > 0);
  if (first < 0) return null;
  const origin = chunks[first].origin;
  const ijk = new Int32Array(total * 3);
  const label = new Uint8Array(total);
  const conf = new Uint8Array(total);
  let r = 0;
  chunks.forEach((c, ci) => {
    const buf = bufs[ci];
    if (!buf || !ns[ci]) return;
    const di = Math.round((c.origin[0] - origin[0]) / size);
    const dj = Math.round((c.origin[1] - origin[1]) / size);
    const dk = Math.round((c.origin[2] - origin[2]) / size);
    const dv = new DataView(buf);
    for (let q = 0; q < ns[ci]; q++, r++) {
      const o = q * 8;
      ijk[r * 3] = dv.getInt16(o, true) + di;
      ijk[r * 3 + 1] = dv.getInt16(o + 2, true) + dj;
      ijk[r * 3 + 2] = dv.getInt16(o + 4, true) + dk;
      label[r] = dv.getUint8(o + 6);
      conf[r] = dv.getUint8(o + 7);
    }
  });
  return { size, origin, count: total, ijk, label, conf };
}

/** the scene's semantics/ folder, or null when it has none (or it is not N5 version 1 or 2) */
export async function loadSemantics(base: string): Promise<Semantics | null> {
  const dir = base + "semantics/";
  const meta = await getJson<SemanticsJson>(dir + "semantics.json");
  if (!meta || meta.format !== "dashsplat-semantics" || (meta.version !== 1 && meta.version !== 2)) return null;
  const at = (f: string) => new URL(f, new URL(dir, location.href)).href;
  const chunks = chunksOf(meta);
  const [vox, lanes, stat] = await Promise.all([
    Promise.all(chunks.map((c) => fetch(at(c.file)).then((r) => (r.ok ? r.arrayBuffer() : null)).catch(() => null))),
    meta.lanes ? getJson<LanesJson>(at(meta.lanes)) : null,
    meta.static ? getJson<StaticJson>(at(meta.static)) : null,
  ]);
  return {
    meta,
    voxels: chunks.length ? decodeVoxels(vox, chunks, meta.voxel.size) : null,
    lanes: lanes?.format === "dashsplat-lanes" ? lanes.lines ?? [] : [],
    objects: stat?.format === "dashsplat-static" ? stat.objects ?? [] : [],
  };
}
