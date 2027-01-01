// The map layer (Task M): OpenStreetMap / Overture buildings extruded with their roof shape, a terrain mesh from
// the USGS 3DEP DEM, road ribbons, trees / lamps from OSM and (optionally) LiDAR points, out to the 500 m far
// field with fog. Photos first: this is background fill in a muted material. It is drawn only where nothing
// was observed: wall segments with an observed building / wall voxel within 1.5 m are dropped, terrain and road
// cells sink under the textured ground wherever the atlas has a surface. An attribution line is on screen for as
// long as the layer is shown. Data: scene/mapdata.ts (N8).

import * as THREE from "three";
import type { MapBuilding, MapData, MapRoof } from "../scene/mapdata";
import type { Voxels } from "../scene/semantics";
import { HAZE_GLSL, hazeUniforms } from "./semanticVoxels";

/** observed evidence closer than this hides the map's version of the surface */
const OBSERVED_M = 1.5;
/** the far field is fogged out between these distances from the focus */
const FOG_START = 140;
const FOG_END = 480;

const SHADE_GLSL = /* glsl */ `
varying vec3 vW;
varying vec3 vN;
varying vec3 vC;
`;

const vert = /* glsl */ `
${SHADE_GLSL}
attribute vec3 color;
void main() {
  vW = (modelMatrix * vec4(position, 1.0)).xyz;
  vN = normalize(mat3(modelMatrix) * normal);
  vC = color;
  gl_Position = projectionMatrix * viewMatrix * vec4(vW, 1.0);
}`;

const frag = /* glsl */ `
${SHADE_GLSL}
${HAZE_GLSL}
void main() {
  vec3 n = normalize(vN);
  float sun = max(dot(n, normalize(vec3(0.35, 0.25, 0.9))), 0.0);
  float sky = 0.5 + 0.5 * n.z;
  vec3 c = vC * (0.5 + 0.3 * sky + 0.4 * sun);
  gl_FragColor = vec4(applyHaze(c, vW), 1.0);
}`;

const pointVert = /* glsl */ `
varying vec3 vW;
varying vec3 vC;
attribute vec3 color;
uniform float size;
void main() {
  vW = (modelMatrix * vec4(position, 1.0)).xyz;
  vC = color;
  vec4 mv = viewMatrix * vec4(vW, 1.0);
  gl_Position = projectionMatrix * mv;
  gl_PointSize = clamp(size * 40.0 / max(-mv.z, 1.0), 1.0, 3.0);
}`;
const pointFrag = /* glsl */ `
varying vec3 vW;
varying vec3 vC;
${HAZE_GLSL}
void main() { gl_FragColor = vec4(applyHaze(vC, vW), 1.0); }`;

type V2 = [number, number];
type Tri = [V2, V2, V2];

/** colours are display code values, like the other layers */
const col = (hex: string) => new THREE.Color().setStyle(hex, THREE.NoColorSpace);
const WALL = col("#bdb8ae");
const ROOF = col("#9c8f88");
const WALL_PRED = col("#b4b9c2");
const ROOF_PRED = col("#98a0ab");
const GROUND = col("#8d9684");
const ROAD = col("#6a6d72");
const FOOT = col("#a6a49d");

/** minimum-area bounding rectangle of a ring: centre, unit axes (u long, v short) and half sizes */
function obb(ring: V2[]) {
  let best: { a: number; area: number; cx: number; cy: number; hl: number; hw: number } | null = null;
  for (let i = 0; i < ring.length; i++) {
    const p = ring[i], q = ring[(i + 1) % ring.length];
    const a = Math.atan2(q[1] - p[1], q[0] - p[0]);
    const c = Math.cos(a), s = Math.sin(a);
    let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity;
    for (const r of ring) {
      const u = r[0] * c + r[1] * s, v = -r[0] * s + r[1] * c;
      u0 = Math.min(u0, u); u1 = Math.max(u1, u); v0 = Math.min(v0, v); v1 = Math.max(v1, v);
    }
    const area = (u1 - u0) * (v1 - v0);
    if (!best || area < best.area) {
      const mu = (u0 + u1) / 2, mv = (v0 + v1) / 2;
      best = { a, area, cx: mu * c - mv * s, cy: mu * s + mv * c, hl: (u1 - u0) / 2, hw: (v1 - v0) / 2 };
    }
  }
  let { a, cx, cy, hl, hw } = best!;
  if (hw > hl) { [hl, hw] = [hw, hl]; a += Math.PI / 2; }
  return { cx, cy, ux: Math.cos(a), uy: Math.sin(a), hl, hw };
}

/** split a triangle by the line f = 0 (f linear in x, y); returns the pieces */
function splitTri(t: Tri, f: (p: V2) => number): Tri[] {
  const d = t.map(f);
  const eps = 1e-6;
  if (d.every((v) => v >= -eps) || d.every((v) => v <= eps)) return [t];
  // rotate so vertex 0 is alone on its side
  let k = 0;
  for (let i = 0; i < 3; i++) if (Math.sign(d[i]) !== Math.sign(d[(i + 1) % 3]) && Math.sign(d[i]) !== Math.sign(d[(i + 2) % 3])) k = i;
  if (Math.sign(d[0]) === Math.sign(d[1]) && Math.sign(d[0]) === Math.sign(d[2])) return [t];
  const a = t[k], b = t[(k + 1) % 3], c = t[(k + 2) % 3];
  const da = d[k], db = d[(k + 1) % 3], dc = d[(k + 2) % 3];
  const lerp = (p: V2, q: V2, dp: number, dq: number): V2 => {
    const s = dp / (dp - dq);
    return [p[0] + (q[0] - p[0]) * s, p[1] + (q[1] - p[1]) * s];
  };
  const ab = lerp(a, b, da, db), ac = lerp(a, c, da, dc);
  return [[a, ab, ac], [ab, b, c], [ab, c, ac]];
}

/** flat shading geometry builder */
class Soup {
  pos: number[] = [];
  nrm: number[] = [];
  clr: number[] = [];
  tri(a: number[], b: number[], c: number[], color: THREE.Color, flip = false) {
    if (flip) [b, c] = [c, b];
    const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const l = Math.hypot(nx, ny, nz) || 1;
    nx /= l; ny /= l; nz /= l;
    for (const p of [a, b, c]) {
      this.pos.push(p[0], p[1], p[2]);
      this.nrm.push(nx, ny, nz);
      this.clr.push(color.r, color.g, color.b);
    }
  }
  geometry() {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(this.pos, 3));
    g.setAttribute("normal", new THREE.Float32BufferAttribute(this.nrm, 3));
    g.setAttribute("color", new THREE.Float32BufferAttribute(this.clr, 3));
    return g;
  }
}

/** roof height above the eaves at (u, v) in the building's box frame, and the crease lines to split along */
function roofProfile(shape: MapRoof, hl: number, hw: number, rh: number) {
  const eff: MapRoof = shape === "dome" ? "pyramidal" : shape === "mansard" ? "hipped" : shape === "gambrel" || shape === "round" ? "gabled" : shape;
  const sq = hl < hw * 1.08;
  if (eff === "gabled") {
    return { h: (_u: number, v: number) => rh * Math.max(0, 1 - Math.abs(v) / hw), lines: [(p: V2) => p[1]] };
  }
  if (eff === "skillion") {
    return { h: (_u: number, v: number) => (rh * (v + hw)) / (2 * hw), lines: [] as ((p: V2) => number)[] };
  }
  if (eff === "pyramidal" || (eff === "hipped" && sq)) {
    return {
      h: (u: number, v: number) => rh * Math.max(0, 1 - Math.max(Math.abs(u) / hl, Math.abs(v) / hw)),
      lines: [(p: V2) => p[0] / hl - p[1] / hw, (p: V2) => p[0] / hl + p[1] / hw],
    };
  }
  // hipped: ridge along u, hips at 45 degrees from the corners of the eaves rectangle
  const u0 = hl - hw, s = rh / hw;
  return {
    h: (u: number, v: number) => Math.max(0, Math.min(rh * (1 - Math.abs(v) / hw), s * (hl - Math.abs(u)))),
    lines: [(p: V2) => p[1], (p: V2) => p[0] - p[1] - u0, (p: V2) => p[0] + p[1] - u0, (p: V2) => -p[0] - p[1] - u0, (p: V2) => -p[0] + p[1] - u0],
  };
}

type Hit = (x: number, y: number, z: number) => boolean;

/** coverage hash of observed building voxels: cells of OBSERVED_M */
export class ObservedHash {
  private cells = new Set<number>();
  private static key(i: number, j: number, k: number) {
    return ((i + 4096) * 8192 + (j + 4096)) * 512 + (k + 256);
  }
  constructor(vox: Voxels | null, labels: number[] = [2, 3]) {
    if (!vox) return;
    const keep = new Set(labels);
    const c = OBSERVED_M;
    for (let n = 0; n < vox.count; n++) {
      if (!keep.has(vox.label[n])) continue;
      const x = vox.origin[0] + (vox.ijk[n * 3] + 0.5) * vox.size;
      const y = vox.origin[1] + (vox.ijk[n * 3 + 1] + 0.5) * vox.size;
      const z = vox.origin[2] + (vox.ijk[n * 3 + 2] + 0.5) * vox.size;
      this.cells.add(ObservedHash.key(Math.floor(x / c), Math.floor(y / c), Math.floor(z / c)));
    }
  }
  get size() { return this.cells.size; }
  /** any observed voxel in the cell of the point or the 26 around it, which is within OBSERVED_M plus a cell */
  near(x: number, y: number, z: number) {
    if (!this.cells.size) return false;
    const c = OBSERVED_M;
    const i = Math.floor(x / c), j = Math.floor(y / c), k = Math.floor(z / c);
    for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (let d = -1; d <= 1; d++) if (this.cells.has(ObservedHash.key(i + a, j + b, k + d))) return true;
    return false;
  }
}

export type MapLayerStats = { buildings: number; hidden: number; predicted: number; tris: number; roads: number; trees: number; lidar: number };

export class MapLayer {
  readonly group = new THREE.Group();
  readonly stats: MapLayerStats = { buildings: 0, hidden: 0, predicted: 0, tris: 0, roads: 0, trees: 0, lidar: 0 };
  readonly credit: HTMLDivElement;
  private haze = hazeUniforms();
  private terrain?: { mesh: THREE.Mesh; base: Float32Array; cols: number; rows: number; stride: number; cell: number; x0: number; y0: number; cols0: number; rows0: number };
  private roadsMesh?: THREE.Mesh;
  private roadBase?: Float32Array;
  private observedSurface: ((x: number, y: number) => number | null) | null = null;
  private lastRefresh = { x: 1e9, y: 1e9, t: 0 };
  private mat: THREE.ShaderMaterial;
  private data: MapData;

  constructor(data: MapData, opts: { observed?: Voxels | null; observedSurface?: ((x: number, y: number) => number | null) | null } = {}) {
    this.data = data;
    this.group.name = "mapdata";
    this.haze.haze.value.set(FOG_START, FOG_END, 1);
    this.observedSurface = opts.observedSurface ?? null;
    this.mat = new THREE.ShaderMaterial({ vertexShader: vert, fragmentShader: frag, uniforms: this.haze, side: THREE.DoubleSide });
    const hash = new ObservedHash(opts.observed ?? null);
    if (data.terrain) this.buildTerrain(data);
    this.buildBuildings(data, (x, y, z) => hash.near(x, y, z));
    this.buildRoads(data);
    this.buildPois(data);
    if (data.lidar?.count) this.buildLidar(data);
    this.credit = this.makeCredit(data);
  }

  /** the textured ground atlas' surfaceAt, set (and changed) by main.ts as tiles load */
  setObservedSurface(fn: ((x: number, y: number) => number | null) | null) {
    this.observedSurface = fn;
    this.lastRefresh.t = 0;
  }

  setVisible(on: boolean) {
    this.group.visible = on;
    this.credit.style.display = on ? "block" : "none";
  }

  private makeCredit(d: MapData) {
    const el = document.createElement("div");
    el.id = "map-credit";
    el.style.cssText =
      "position:fixed;left:8px;bottom:6px;z-index:5;max-width:min(560px,70vw);font:11px/1.35 system-ui,sans-serif;color:rgba(255,255,255,.88);" +
      "background:rgba(20,22,26,.55);padding:3px 7px;border-radius:4px;pointer-events:none;text-shadow:0 1px 1px rgba(0,0,0,.5)";
    const pred = this.stats.predicted;
    el.textContent = "Map data: " + d.meta.attribution.join(", ") + (pred ? ` · ${pred} buildings at a default 6 m height (predicted)` : "");
    document.body.appendChild(el);
    return el;
  }

  // ---------------------------------------------------------------- terrain
  private heightAt(x: number, y: number) {
    const t = this.data.terrain;
    if (!t) return 0;
    const fx = THREE.MathUtils.clamp((x - t.x0) / t.cell, 0, t.cols - 1.0001);
    const fy = THREE.MathUtils.clamp((y - t.y0) / t.cell, 0, t.rows - 1.0001);
    const c = Math.floor(fx), r = Math.floor(fy), a = fx - c, b = fy - r;
    const Z = (rr: number, cc: number) => t.z[rr * t.cols + cc];
    return (Z(r, c) * (1 - a) + Z(r, c + 1) * a) * (1 - b) + (Z(r + 1, c) * (1 - a) + Z(r + 1, c + 1) * a) * b;
  }

  private buildTerrain(d: MapData) {
    const t = d.terrain!;
    // 4 m cells for a big grid keeps the mesh near 150k triangles
    const stride = t.cols * t.rows > 260_000 ? 2 : 1;
    const cols = Math.floor((t.cols - 1) / stride) + 1, rows = Math.floor((t.rows - 1) / stride) + 1;
    const pos = new Float32Array(cols * rows * 3);
    const clr = new Float32Array(cols * rows * 3);
    const nrm = new Float32Array(cols * rows * 3);
    const base = new Float32Array(cols * rows);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const i = r * cols + c;
        const z = t.z[r * stride * t.cols + c * stride];
        pos[i * 3] = t.x0 + c * stride * t.cell;
        pos[i * 3 + 1] = t.y0 + r * stride * t.cell;
        pos[i * 3 + 2] = z;
        base[i] = z;
        const tone = 0.98 + 0.04 * Math.sin(c * 0.7) * Math.sin(r * 0.6);
        clr[i * 3] = GROUND.r * tone; clr[i * 3 + 1] = GROUND.g * tone; clr[i * 3 + 2] = GROUND.b * tone;
      }
    }
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const zl = base[r * cols + Math.max(c - 1, 0)], zr = base[r * cols + Math.min(c + 1, cols - 1)];
        const zd = base[Math.max(r - 1, 0) * cols + c], zu = base[Math.min(r + 1, rows - 1) * cols + c];
        const dx = (zr - zl) / (Math.min(c + 1, cols - 1) - Math.max(c - 1, 0) || 1) / (stride * t.cell);
        const dy = (zu - zd) / (Math.min(r + 1, rows - 1) - Math.max(r - 1, 0) || 1) / (stride * t.cell);
        const l = Math.hypot(dx, dy, 1);
        const i = r * cols + c;
        nrm[i * 3] = -dx / l; nrm[i * 3 + 1] = -dy / l; nrm[i * 3 + 2] = 1 / l;
      }
    }
    const idx = new Uint32Array((cols - 1) * (rows - 1) * 6);
    let k = 0;
    for (let r = 0; r < rows - 1; r++) for (let c = 0; c < cols - 1; c++) {
      const a = r * cols + c, b = a + 1, e = a + cols, f = e + 1;
      idx[k++] = a; idx[k++] = b; idx[k++] = f; idx[k++] = a; idx[k++] = f; idx[k++] = e;
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("normal", new THREE.BufferAttribute(nrm, 3));
    g.setAttribute("color", new THREE.BufferAttribute(clr, 3));
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    const m = new THREE.Mesh(g, this.mat);
    m.frustumCulled = false;
    this.group.add(m);
    this.stats.tris += idx.length / 3;
    this.terrain = { mesh: m, base, cols, rows, stride, cell: t.cell * stride, x0: t.x0, y0: t.y0, cols0: t.cols, rows0: t.rows };
  }

  /** sink terrain / road vertices under the textured ground wherever it has a surface (observed wins) */
  private refreshObserved(fx: number, fy: number, radius = 90) {
    const T = this.terrain;
    if (!T || !this.observedSurface) return;
    const pos = T.mesh.geometry.getAttribute("position") as THREE.BufferAttribute;
    const c0 = Math.max(0, Math.floor((fx - radius - T.x0) / T.cell)), c1 = Math.min(T.cols - 1, Math.ceil((fx + radius - T.x0) / T.cell));
    const r0 = Math.max(0, Math.floor((fy - radius - T.y0) / T.cell)), r1 = Math.min(T.rows - 1, Math.ceil((fy + radius - T.y0) / T.cell));
    for (let r = r0; r <= r1; r++) for (let c = c0; c <= c1; c++) {
      const i = r * T.cols + c;
      const s = this.observedSurface(T.x0 + c * T.cell, T.y0 + r * T.cell);
      pos.setZ(i, s != null ? Math.min(T.base[i], s) - 0.4 : T.base[i]);
    }
    pos.needsUpdate = true;
    if (this.roadsMesh && this.roadBase) {
      const rp = this.roadsMesh.geometry.getAttribute("position") as THREE.BufferAttribute;
      for (let i = 0; i < rp.count; i++) {
        const x = rp.getX(i), y = rp.getY(i);
        if (Math.abs(x - fx) > radius || Math.abs(y - fy) > radius) continue;
        const s = this.observedSurface(x, y);
        rp.setZ(i, s != null ? Math.min(this.roadBase[i], s) - 0.4 : this.roadBase[i]);
      }
      rp.needsUpdate = true;
    }
  }

  // ---------------------------------------------------------------- buildings
  private buildBuildings(d: MapData, observed: Hit) {
    const wall = new Soup();
    for (const b of d.buildings) {
      this.stats.buildings++;
      if (b.predicted) this.stats.predicted++;
      this.addBuilding(wall, b, observed);
    }
    const g = wall.geometry();
    const m = new THREE.Mesh(g, this.mat);
    m.frustumCulled = false;
    this.group.add(m);
    this.stats.tris += wall.pos.length / 9;
  }

  private addBuilding(s: Soup, b: MapBuilding, observed: Hit) {
    let ring: V2[] = [];
    for (let i = 0; i + 1 < b.ring.length; i += 2) ring.push([b.ring[i], b.ring[i + 1]]);
    if (ring.length < 3) return;
    // CCW
    if (THREE.ShapeUtils.isClockWise(ring.map((p) => new THREE.Vector2(p[0], p[1])))) ring = ring.reverse();
    const wallCol = (b.predicted ? WALL_PRED : WALL).clone();
    let roofCol = (b.predicted ? ROOF_PRED : ROOF).clone();
    if (b.color) roofCol = roofCol.lerp(col(b.color), 0.55);
    const eaves = b.roof === "flat" ? b.zb + b.h : b.zb + b.h - b.roofH;
    const z0 = b.zb + b.minH;
    let seen = 0, n = 0;
    for (let i = 0; i < ring.length; i++) {
      const p = ring[i], q = ring[(i + 1) % ring.length];
      const len = Math.hypot(q[0] - p[0], q[1] - p[1]);
      const pieces = Math.max(1, Math.ceil(len / 4));
      for (let k = 0; k < pieces; k++) {
        const t0 = k / pieces, t1 = (k + 1) / pieces;
        const a: V2 = [p[0] + (q[0] - p[0]) * t0, p[1] + (q[1] - p[1]) * t0];
        const c: V2 = [p[0] + (q[0] - p[0]) * t1, p[1] + (q[1] - p[1]) * t1];
        n++;
        // observed building / wall evidence on the segment at a few heights: the map yields
        const mx = (a[0] + c[0]) / 2, my = (a[1] + c[1]) / 2;
        const hit = observed(mx, my, z0 + Math.min(2.0, (eaves - z0) * 0.4)) || observed(mx, my, z0 + Math.min(4.0, (eaves - z0) * 0.8));
        if (hit) { seen++; continue; }
        // outward normal of a CCW ring points right of the edge direction
        s.tri([a[0], a[1], z0], [c[0], c[1], z0], [c[0], c[1], eaves], wallCol);
        s.tri([a[0], a[1], z0], [c[0], c[1], eaves], [a[0], a[1], eaves], wallCol);
      }
    }
    if (n && seen / n >= 0.5) {
      this.stats.hidden++;
      return;
    }
    // roof
    const tris = THREE.ShapeUtils.triangulateShape(ring.map((p) => new THREE.Vector2(p[0], p[1])), []);
    let pieces: Tri[] = tris.map((t) => [ring[t[0]], ring[t[1]], ring[t[2]]] as Tri);
    let height = (_x: number, _y: number) => 0;
    if (b.roof !== "flat" && b.roofH > 0.2) {
      const o = obb(ring);
      const prof = roofProfile(b.roof, Math.max(o.hl, 0.5), Math.max(o.hw, 0.5), b.roofH);
      const loc = (p: V2): V2 => [(p[0] - o.cx) * o.ux + (p[1] - o.cy) * o.uy, -(p[0] - o.cx) * o.uy + (p[1] - o.cy) * o.ux];
      for (const line of prof.lines) {
        const f = (p: V2) => line(loc(p));
        pieces = pieces.flatMap((t) => splitTri(t, f));
      }
      height = (x, y) => {
        const l = loc([x, y]);
        return prof.h(l[0], l[1]);
      };
    }
    for (const t of pieces) {
      const P = t.map((p) => [p[0], p[1], eaves + height(p[0], p[1])]);
      s.tri(P[0], P[1], P[2], roofCol, false);
    }
  }

  // ---------------------------------------------------------------- roads
  private buildRoads(d: MapData) {
    const s = new Soup();
    for (const r of d.roads) {
      if (r.hw === "steps" || r.hw === "corridor") continue;
      const foot = ["footway", "path", "pedestrian", "cycleway"].includes(r.hw);
      const color = foot ? FOOT : ROAD;
      // resample every 4 m, drape on the terrain
      const P: V2[] = [];
      for (let i = 0; i + 2 < r.pts.length; i += 3) P.push([r.pts[i], r.pts[i + 1]]);
      const S: V2[] = [];
      for (let i = 0; i + 1 < P.length; i++) {
        const len = Math.hypot(P[i + 1][0] - P[i][0], P[i + 1][1] - P[i][1]);
        const k = Math.max(1, Math.ceil(len / 4));
        for (let j = 0; j < k; j++) S.push([P[i][0] + ((P[i + 1][0] - P[i][0]) * j) / k, P[i][1] + ((P[i + 1][1] - P[i][1]) * j) / k]);
      }
      if (P.length) S.push(P[P.length - 1]);
      if (S.length < 2) continue;
      const hw = r.width / 2;
      const L: number[][] = [], R: number[][] = [];
      for (let i = 0; i < S.length; i++) {
        const a = S[Math.max(i - 1, 0)], b = S[Math.min(i + 1, S.length - 1)];
        const dx = b[0] - a[0], dy = b[1] - a[1], l = Math.hypot(dx, dy) || 1;
        const nx = -dy / l, ny = dx / l;
        const lift = foot ? 0.1 : 0.06;
        L.push([S[i][0] + nx * hw, S[i][1] + ny * hw, this.heightAt(S[i][0] + nx * hw, S[i][1] + ny * hw) + lift]);
        R.push([S[i][0] - nx * hw, S[i][1] - ny * hw, this.heightAt(S[i][0] - nx * hw, S[i][1] - ny * hw) + lift]);
      }
      for (let i = 0; i + 1 < S.length; i++) {
        s.tri(L[i], R[i], R[i + 1], color);
        s.tri(L[i], R[i + 1], L[i + 1], color);
      }
      this.stats.roads++;
    }
    if (!s.pos.length) return;
    const g = s.geometry();
    // ribbons face up whatever the winding
    const nr = g.getAttribute("normal") as THREE.BufferAttribute;
    for (let i = 0; i < nr.count; i++) nr.setXYZ(i, 0, 0, 1);
    const m = new THREE.Mesh(g, this.mat);
    m.frustumCulled = false;
    this.group.add(m);
    this.roadsMesh = m;
    const p = g.getAttribute("position") as THREE.BufferAttribute;
    this.roadBase = new Float32Array(p.count);
    for (let i = 0; i < p.count; i++) this.roadBase[i] = p.getZ(i);
    this.stats.tris += p.count / 3;
  }

  // ---------------------------------------------------------------- trees, lamps
  private buildPois(d: MapData) {
    const trees = d.pois.filter((p) => p.kind === "tree");
    const poles = d.pois.filter((p) => p.kind === "street_lamp" || p.kind === "traffic_signals");
    const mk = (geo: THREE.BufferGeometry, color: THREE.Color, n: number) => {
      const cc = new Float32Array(geo.attributes.position.count * 3);
      for (let i = 0; i < cc.length; i += 3) { cc[i] = color.r; cc[i + 1] = color.g; cc[i + 2] = color.b; }
      geo.setAttribute("color", new THREE.BufferAttribute(cc, 3));
      return new THREE.InstancedMesh(geo, this.instMat(), n);
    };
    if (trees.length) {
      const crown = mk(new THREE.IcosahedronGeometry(1, 1), col("#7d8d78"), trees.length);
      const trunk = mk(new THREE.CylinderGeometry(0.15, 0.2, 1, 6).rotateX(Math.PI / 2).translate(0, 0, 0.5), col("#7d6f63"), trees.length);
      const M = new THREE.Matrix4(), Q = new THREE.Quaternion(), S = new THREE.Vector3(), Pp = new THREE.Vector3();
      trees.forEach((t, i) => {
        const h = t.h ?? 8, r = (t.crown ?? 5.5) / 2;
        const z = this.data.terrain ? this.heightAt(t.x, t.y) : t.z;
        Pp.set(t.x, t.y, z); S.set(1, 1, h * 0.45);
        trunk.setMatrixAt(i, M.compose(Pp, Q, S));
        Pp.set(t.x, t.y, z + h * 0.62); S.set(r, r, Math.max(1.2, h * 0.38));
        crown.setMatrixAt(i, M.compose(Pp, Q, S));
      });
      crown.frustumCulled = false; trunk.frustumCulled = false;
      this.group.add(crown, trunk);
      this.stats.trees = trees.length;
    }
    if (poles.length) {
      const pm = mk(new THREE.CylinderGeometry(0.08, 0.11, 1, 6).rotateX(Math.PI / 2).translate(0, 0, 0.5), col("#8f949a"), poles.length);
      const M = new THREE.Matrix4(), Q = new THREE.Quaternion(), S = new THREE.Vector3(), Pp = new THREE.Vector3();
      poles.forEach((t, i) => {
        Pp.set(t.x, t.y, this.data.terrain ? this.heightAt(t.x, t.y) : t.z);
        S.set(1, 1, t.kind === "street_lamp" ? 8 : 6);
        pm.setMatrixAt(i, M.compose(Pp, Q, S));
      });
      pm.frustumCulled = false;
      this.group.add(pm);
    }
  }

  private instMat() {
    return new THREE.ShaderMaterial({
      uniforms: this.haze,
      vertexShader: vert.replace("(modelMatrix * vec4(position, 1.0))", "(modelMatrix * instanceMatrix * vec4(position, 1.0))").replace("mat3(modelMatrix)", "mat3(modelMatrix * instanceMatrix)"),
      fragmentShader: frag,
    });
  }

  // ---------------------------------------------------------------- lidar
  private buildLidar(d: MapData) {
    const L = d.lidar!;
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(L.pos, 3));
    const c = new Float32Array(L.count * 3);
    let zmin = Infinity, zmax = -Infinity;
    for (let i = 0; i < L.count; i++) { zmin = Math.min(zmin, L.pos[i * 3 + 2]); zmax = Math.max(zmax, L.pos[i * 3 + 2]); }
    for (let i = 0; i < L.count; i++) {
      const k = L.cls[i];
      // ASPRS: 2 ground, 5 high vegetation, 6 building
      const base = k === 6 ? col("#b9a99a") : k === 5 || k === 4 || k === 3 ? col("#7f9680") : col("#98a0a8");
      const t = 0.8 + 0.3 * ((L.pos[i * 3 + 2] - zmin) / Math.max(1, zmax - zmin));
      c[i * 3] = base.r * t; c[i * 3 + 1] = base.g * t; c[i * 3 + 2] = base.b * t;
    }
    g.setAttribute("color", new THREE.BufferAttribute(c, 3));
    const m = new THREE.Points(g, new THREE.ShaderMaterial({ vertexShader: pointVert, fragmentShader: pointFrag, uniforms: { ...this.haze, size: { value: 1.0 } } }));
    m.frustumCulled = false;
    this.group.add(m);
    this.stats.lidar = L.count;
  }

  /** fog colour, focus and night as the rest of the scene has them; refreshes the "observed wins" sinking */
  update(fogColor: THREE.Color, cx: number, cy: number, night: number) {
    this.haze.fogColor.value.copy(fogColor);
    this.haze.hazeCentre.value.set(cx, cy);
    this.haze.night.value = night;
    const now = performance.now();
    if (this.observedSurface && this.group.visible && (Math.hypot(cx - this.lastRefresh.x, cy - this.lastRefresh.y) > 8 || now - this.lastRefresh.t > 2000)) {
      this.refreshObserved(cx, cy);
      this.lastRefresh = { x: cx, y: cy, t: now };
    }
  }

  dispose() {
    this.credit.remove();
    this.group.traverse((o) => {
      const m = o as THREE.Mesh;
      if (m.geometry) m.geometry.dispose();
      const mt = m.material as THREE.Material | undefined;
      if (mt && mt !== this.mat) mt.dispose();
    });
    this.mat.dispose();
  }
}
