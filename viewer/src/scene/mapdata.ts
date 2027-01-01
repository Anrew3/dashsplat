// The scene's map data (interface N8, written by pipeline/mapdata/): <scene>/mapdata/mapdata.json plus
// buildings.json, roads.json, pois.json, terrain.bin (int16 centimetres above `zmin`, row 0 = south) and optional
// lidar.bin. Everything is already in the drive's ENU frame, shifted onto the observations when the pipeline had
// them to align against (the drive is never moved, the map is). Optional: a scene without mapdata/ simply has no
// map layer, and a drive without GPS never gets one.

export type MapRoof = "flat" | "hipped" | "gabled" | "pyramidal" | "skillion" | "dome" | "gambrel" | "round" | "mansard";

export type MapBuilding = {
  id: string;
  src: "osm" | "overture" | "osm+overture";
  /** footprint x, y, x, y ... (ENU m) */
  ring: number[];
  /** base height of the footprint (m, drive frame) and total height above the base (to the roof ridge) */
  zb: number;
  h: number;
  minH: number;
  roof: MapRoof;
  roofH: number;
  hsrc: "height" | "levels" | "overture" | "default";
  /** height is the 6 m default, not data */
  predicted: boolean;
  /** NAIP roof colour, when fetched */
  color: string | null;
};

export type MapRoad = { id: string; hw: string; name: string | null; lanes: number | null; oneway: boolean; width: number; pts: number[] };
export type MapPoi = { kind: string; x: number; y: number; z: number; h?: number; crown?: number };

export type MapTerrain = {
  cols: number; rows: number; x0: number; y0: number; cell: number;
  /** metres, row-major from the south, drive frame */
  z: Float32Array;
};

export type MapLidar = { count: number; pos: Float32Array; cls: Uint8Array };

export type MapDataJson = {
  format: "dashsplat-mapdata";
  version: number;
  attribution: string[];
  origin: { lat: number; lon: number; z0: number };
  extent: [number, number, number, number];
  shift: { x: number; y: number; theta_deg: number; z: number; applied: boolean; sigma?: number[] | null; reason?: string };
  buildings: { file: string; count: number; predicted: number };
  roads: { file: string; count: number };
  pois: { file: string; count: number };
  terrain: { file: string; cols: number; rows: number; x0: number; y0: number; cell: number; zmin: number; scale: number };
  lidar?: { file: string; count: number; x0: number; y0: number; z0: number; res: number } | false;
};

export type MapData = {
  meta: MapDataJson;
  buildings: MapBuilding[];
  roads: MapRoad[];
  pois: MapPoi[];
  terrain: MapTerrain | null;
  lidar: MapLidar | null;
};

async function getJson<T>(url: string): Promise<T | null> {
  try {
    const r = await fetch(url);
    return r.ok ? ((await r.json()) as T) : null;
  } catch {
    return null;
  }
}

async function getBuf(url: string): Promise<ArrayBuffer | null> {
  try {
    const r = await fetch(url);
    return r.ok ? await r.arrayBuffer() : null;
  } catch {
    return null;
  }
}

/** the scene's mapdata/ folder, or null when it has none */
export async function loadMapData(base: string): Promise<MapData | null> {
  const dir = base + "mapdata/";
  const meta = await getJson<MapDataJson>(dir + "mapdata.json");
  if (!meta || meta.format !== "dashsplat-mapdata" || meta.version !== 1) return null;
  const at = (f: string) => dir + f;
  const [b, r, p, tbuf, lbuf] = await Promise.all([
    getJson<{ items: MapBuilding[] }>(at(meta.buildings.file)),
    getJson<{ items: MapRoad[] }>(at(meta.roads.file)),
    getJson<{ items: MapPoi[] }>(at(meta.pois.file)),
    meta.terrain ? getBuf(at(meta.terrain.file)) : null,
    meta.lidar ? getBuf(at(meta.lidar.file)) : null,
  ]);
  let terrain: MapTerrain | null = null;
  if (tbuf && meta.terrain) {
    const t = meta.terrain;
    const q = new Int16Array(tbuf, 0, Math.min(t.cols * t.rows, tbuf.byteLength >> 1));
    if (q.length === t.cols * t.rows) {
      const z = new Float32Array(q.length);
      for (let i = 0; i < q.length; i++) z[i] = t.zmin + q[i] * t.scale;
      terrain = { cols: t.cols, rows: t.rows, x0: t.x0, y0: t.y0, cell: t.cell, z };
    }
  }
  let lidar: MapLidar | null = null;
  if (lbuf && meta.lidar) {
    const l = meta.lidar;
    const n = Math.min(l.count, Math.floor(lbuf.byteLength / 7));
    const dv = new DataView(lbuf);
    const pos = new Float32Array(n * 3);
    const cls = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const o = i * 7;
      pos[i * 3] = l.x0 + dv.getUint16(o, true) * l.res;
      pos[i * 3 + 1] = l.y0 + dv.getUint16(o + 2, true) * l.res;
      pos[i * 3 + 2] = l.z0 + dv.getUint16(o + 4, true) * l.res;
      cls[i] = dv.getUint8(o + 6);
    }
    lidar = { count: n, pos, cls };
  }
  return { meta, buildings: b?.items ?? [], roads: r?.items ?? [], pois: p?.items ?? [], terrain, lidar };
}
