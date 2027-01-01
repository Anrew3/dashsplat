// Reconstructed street furniture and trees (interface N9, written by pipeline/semantics/instances.py): the actual
// tree / pole / light / sign the cameras saw, as surface points with their photographed colour (soft round
// splats lit by their normal) plus, for posts and signs, a fitted core mesh (cylinders per 25 cm slab, sign plates,
// lamp-head boxes) drawn slightly inside the points so it closes gaps without covering the photo colour.
// Points never seen by any camera of the drive are flagged `predicted` (completion by rotational symmetry); they
// are drawn a little paler, or magenta with ?pred=1. Instances that were rejected by the multi-view check (false
// seeds), merged as duplicates, or reconstructed are removed from the procedural furniture; only `fallback`
// instances (fewer than 4 views show them) keep their stock model. Two draw calls: splats, core mesh.

import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import type { Semantics } from "../scene/semantics";
import { HAZE_GLSL, type HazeUniforms } from "./semanticVoxels";

export type InstanceStatus = "observed" | "fallback" | "rejected" | "duplicate";
export type InstanceMesh = {
  /** x0, y0, z0, x1, y1, z1, radius, colour */
  cylinders: [number, number, number, number, number, number, number, string][];
  plates: { corners: [number, number, number][]; normal: [number, number, number]; front: string; back: string }[];
  boxes: { lo: [number, number, number]; hi: [number, number, number]; color: string }[];
};
export type Instance = {
  id: number;
  kind: "pole" | "street_light" | "traffic_light" | "sign" | "tree";
  status: InstanceStatus;
  seed: { source: "static" | "vegetation"; id: number };
  bbox: [number, number, number, number, number, number];
  points?: { offset: number; count: number };
  mesh?: InstanceMesh;
  n_observed?: number;
  n_predicted?: number;
};
export type InstancesJson = {
  format: "dashsplat-instances";
  version: number;
  origin: [number, number, number];
  points: { file: string; count: number; record_bytes: number };
  instances: Instance[];
};
export type Instances = { meta: InstancesJson; data: DataView | null };

/** the scene's semantics/instances.json + .bin, or null */
export async function loadInstances(base: string): Promise<Instances | null> {
  const dir = new URL(base + "semantics/", location.href);
  try {
    const r = await fetch(new URL("instances.json", dir));
    if (!r.ok) return null;
    const meta = (await r.json()) as InstancesJson;
    if (meta.format !== "dashsplat-instances" || meta.version !== 1) return null;
    let data: DataView | null = null;
    if (meta.points?.count) {
      const b = await fetch(new URL(meta.points.file, dir));
      if (b.ok) data = new DataView(await b.arrayBuffer());
    }
    return { meta, data };
  } catch {
    return null;
  }
}

/** Clean mode's semantics minus what the instances replace: N3 objects that were reconstructed, rejected or
 *  merged (fallbacks keep their stock model) and vegetation voxels inside reconstructed trees. */
export function cullReplaced(sem: Semantics, inst: Instances): Semantics {
  const gone = new Set<number>();
  const trees: Instance["bbox"][] = [];
  for (const i of inst.meta.instances) {
    if (i.seed.source === "static" && i.status !== "fallback") gone.add(i.seed.id);
    if (i.kind === "tree" && i.status === "observed") trees.push(i.bbox);
  }
  let voxels = sem.voxels;
  if (voxels && trees.length) {
    const v = voxels;
    const keep = new Uint8Array(v.count);
    let n = 0;
    for (let r = 0; r < v.count; r++) {
      let k = 1;
      if (v.label[r] === 8) {
        const x = v.origin[0] + (v.ijk[r * 3] + 0.5) * v.size;
        const y = v.origin[1] + (v.ijk[r * 3 + 1] + 0.5) * v.size;
        const z = v.origin[2] + (v.ijk[r * 3 + 2] + 0.5) * v.size;
        for (const b of trees) if (x >= b[0] && y >= b[1] && z >= b[2] && x <= b[3] && y <= b[4] && z <= b[5]) { k = 0; break; }
      }
      keep[r] = k;
      n += k;
    }
    const ijk = new Int32Array(n * 3), label = new Uint8Array(n), conf = new Uint8Array(n);
    for (let r = 0, q = 0; r < v.count; r++) {
      if (!keep[r]) continue;
      ijk.set(v.ijk.subarray(r * 3, r * 3 + 3), q * 3);
      label[q] = v.label[r];
      conf[q] = v.conf[r];
      q++;
    }
    voxels = { ...v, count: n, ijk, label, conf };
  }
  return { ...sem, voxels, objects: sem.objects.filter((o) => !gone.has(o.id)) };
}

const col = (hex: string) => new THREE.Color().setStyle(hex, THREE.NoColorSpace);

function paint(g: THREE.BufferGeometry, c: THREE.Color) {
  const ng = g.index ? g.toNonIndexed() : g;
  if (ng !== g) g.dispose();
  ng.deleteAttribute("uv");
  const n = ng.getAttribute("position").count;
  const a = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) a.set([c.r, c.g, c.b], i * 3);
  ng.setAttribute("color", new THREE.BufferAttribute(a, 3));
  return ng;
}

function coreMesh(list: Instance[], o: THREE.Vector3) {
  const parts: THREE.BufferGeometry[] = [];
  const up = new THREE.Vector3(0, 1, 0);
  for (const i of list) {
    const m = i.mesh;
    if (!m) continue;
    for (const [x0, y0, z0, x1, y1, z1, r, c] of m.cylinders) {
      const a = new THREE.Vector3(x0 - o.x, y0 - o.y, z0 - o.z), b = new THREE.Vector3(x1 - o.x, y1 - o.y, z1 - o.z);
      const d = b.clone().sub(a);
      const L = d.length();
      if (L < 1e-3) continue;
      // inside the splats (they carry the photographed colour), closing their gaps
      const g = new THREE.CylinderGeometry(r * 0.85, r * 0.85, L, 10, 1, false);
      g.applyQuaternion(new THREE.Quaternion().setFromUnitVectors(up, d.normalize()));
      g.translate((a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2);
      parts.push(paint(g, col(c)));
    }
    for (const p of m.plates) {
      const n = new THREE.Vector3(...p.normal).multiplyScalar(0.006);
      for (const [side, hex] of [[1, p.front], [-1, p.back]] as const) {
        const v = p.corners.map(([x, y, z]) => new THREE.Vector3(x - o.x, y - o.y, z - o.z).addScaledVector(n, side));
        const g = new THREE.BufferGeometry();
        const tri = side > 0 ? [0, 1, 2, 0, 2, 3] : [0, 2, 1, 0, 3, 2];
        g.setAttribute("position", new THREE.Float32BufferAttribute(tri.flatMap((k) => [v[k].x, v[k].y, v[k].z]), 3));
        g.computeVertexNormals();
        parts.push(paint(g, col(hex)));
      }
    }
    for (const b of m.boxes) {
      const s = [b.hi[0] - b.lo[0], b.hi[1] - b.lo[1], b.hi[2] - b.lo[2]].map((x) => Math.max(0.02, x * 0.9));
      const g = new THREE.BoxGeometry(s[0], s[1], s[2]).translate(
        (b.lo[0] + b.hi[0]) / 2 - o.x, (b.lo[1] + b.hi[1]) / 2 - o.y, (b.lo[2] + b.hi[2]) / 2 - o.z);
      parts.push(paint(g, col(b.color)));
    }
  }
  if (!parts.length) return null;
  const geo = mergeGeometries(parts, false);
  for (const p of parts) p.dispose();
  if (!geo) return null;
  geo.computeBoundingSphere();
  const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.75, metalness: 0.1, side: THREE.DoubleSide }));
  mesh.position.copy(o);
  mesh.name = "instance-core";
  return mesh;
}

/** soft round splats, one instanced camera-facing quad per point */
function splatMesh(inst: Instances, list: Instance[], haze: HazeUniforms, highlightPredicted: boolean) {
  const dv = inst.data;
  if (!dv) return null;
  const rb = inst.meta.points.record_bytes;
  let total = 0;
  for (const i of list) total += i.points?.count ?? 0;
  if (!total) return null;
  const pos = new Float32Array(total * 4);
  const rgb = new Uint8Array(total * 4);
  const nrm = new Int8Array(total * 4);
  let n = 0;
  for (const i of list) {
    if (!i.points) continue;
    for (let k = 0; k < i.points.count; k++, n++) {
      const o = (i.points.offset + k) * rb;
      if (o + rb > dv.byteLength) break;
      pos[n * 4] = dv.getFloat32(o, true);
      pos[n * 4 + 1] = dv.getFloat32(o + 4, true);
      pos[n * 4 + 2] = dv.getFloat32(o + 8, true);
      pos[n * 4 + 3] = dv.getUint8(o + 19) * 0.002; // radius (m)
      rgb[n * 4] = dv.getUint8(o + 12);
      rgb[n * 4 + 1] = dv.getUint8(o + 13);
      rgb[n * 4 + 2] = dv.getUint8(o + 14);
      rgb[n * 4 + 3] = dv.getUint8(o + 15); // flags
      nrm[n * 4] = dv.getInt8(o + 16);
      nrm[n * 4 + 1] = dv.getInt8(o + 17);
      nrm[n * 4 + 2] = dv.getInt8(o + 18);
    }
  }
  const geo = new THREE.InstancedBufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], 3));
  geo.setIndex([0, 1, 2, 0, 2, 3]);
  geo.setAttribute("iPos", new THREE.InstancedBufferAttribute(pos.subarray(0, n * 4), 4));
  geo.setAttribute("iCol", new THREE.InstancedBufferAttribute(rgb.subarray(0, n * 4), 4, true));
  geo.setAttribute("iNrm", new THREE.InstancedBufferAttribute(nrm.subarray(0, n * 4), 4, true));
  geo.instanceCount = n;
  const lo = new THREE.Vector3(Infinity, Infinity, Infinity), hi = new THREE.Vector3(-Infinity, -Infinity, -Infinity);
  for (let k = 0; k < n; k++) {
    lo.min(new THREE.Vector3(pos[k * 4], pos[k * 4 + 1], pos[k * 4 + 2]));
    hi.max(new THREE.Vector3(pos[k * 4], pos[k * 4 + 1], pos[k * 4 + 2]));
  }
  geo.boundingBox = new THREE.Box3(lo.subScalar(1), hi.addScalar(1));
  geo.boundingSphere = geo.boundingBox.getBoundingSphere(new THREE.Sphere());
  const mat = new THREE.ShaderMaterial({
    uniforms: { ...haze, highlight: { value: highlightPredicted ? 1 : 0 } },
    vertexShader: /* glsl */ `
      attribute vec4 iPos;
      attribute vec4 iCol;
      attribute vec4 iNrm;
      varying vec2 vQ;
      varying vec3 vCol;
      varying vec3 vN;
      varying vec3 vWorld;
      varying float vPred;
      void main() {
        vQ = position.xy;
        vCol = iCol.rgb;
        vN = normalize(iNrm.xyz + vec3(0.0, 0.0, 1e-4));
        vPred = step(1.5, mod(iCol.a * 255.0, 4.0));
        vec4 w = modelMatrix * vec4(iPos.xyz, 1.0);
        vWorld = w.xyz;
        vec4 v = viewMatrix * w;
        // camera-facing quad, a little larger than the cell so neighbours overlap
        v.xy += position.xy * iPos.w * 1.35;
        gl_Position = projectionMatrix * v;
      }`,
    fragmentShader: /* glsl */ `
      ${HAZE_GLSL}
      uniform float highlight;
      varying vec2 vQ;
      varying vec3 vCol;
      varying vec3 vN;
      varying vec3 vWorld;
      varying float vPred;
      void main() {
        float r2 = dot(vQ, vQ);
        if (r2 > 1.0) discard;
        vec3 n = normalize(vN);
        float sun = max(dot(n, normalize(vec3(0.42, 0.55, 0.72))), 0.0);
        float shade = 0.80 + 0.10 * n.z + 0.22 * sun;
        // the photo colour already holds the light it was seen in: shade gently, darken the rim a touch
        vec3 c = vCol * shade * (1.0 - 0.12 * r2);
        c = mix(c, mix(vec3(dot(c, vec3(0.333))), vec3(0.86, 0.25, 0.67), highlight), vPred * mix(0.25, 0.85, highlight));
        gl_FragColor = vec4(applyHaze(c, vWorld), 1.0);
      }`,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = "instance-splats";
  mesh.frustumCulled = true;
  return { mesh, count: n };
}

export class InstanceLayer {
  readonly group = new THREE.Group();
  readonly stats = { observed: 0, fallback: 0, rejected: 0, duplicate: 0, points: 0 };

  constructor(inst: Instances, haze: HazeUniforms, opts: { highlightPredicted?: boolean } = {}) {
    this.group.name = "instances";
    const list = inst.meta.instances.filter((i) => i.status === "observed");
    for (const i of inst.meta.instances) this.stats[i.status]++;
    const o = new THREE.Vector3(...inst.meta.origin);
    const s = splatMesh(inst, list, haze, !!opts.highlightPredicted);
    if (s) {
      s.mesh.position.copy(o);
      this.group.add(s.mesh);
      this.stats.points = s.count;
    }
    const core = coreMesh(list.filter((i) => i.kind !== "tree"), o);
    if (core) this.group.add(core);
  }
}
