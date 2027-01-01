// Photo-textured meshes (texmesh/texmesh.json, format "dashsplat-texmesh" v1, written by pipeline/lite/texmesh.py):
// curbs (vertical face + top) and planar facades / fences / walls, each chunk one draw with its own packed WebP
// photo atlas. Drawn in the photo (Live) look together with the ground atlas, under / among the splats, with the
// atlas's colour path (grade, haze, night) so the photo textures match the ground. Chunks stream in around the
// focus like the atlas tiles; a texmesh.json that is still being written (complete: false) is re-read until done.
// ?texmesh=0 turns the layer off.

import * as THREE from "three";
import { GRADE_GLSL, NIGHT_GLSL, type SplatGlobals } from "./splatShader";

export type TexMeshChunk = {
  id: string;
  file: string;
  texture: string;
  origin: [number, number, number];
  bounds: [[number, number, number], [number, number, number]];
  vertices: number;
  triangles: number;
};
export type TexMeshJson = { format: "dashsplat-texmesh"; version: number; complete: boolean; chunks: TexMeshChunk[] };

const vert = /* glsl */ `
varying vec2 vUv;
varying vec3 vW;
void main() {
  vUv = uv;
  vec4 w = modelMatrix * vec4(position, 1.0);
  vW = w.xyz;
  gl_Position = projectionMatrix * viewMatrix * w;
}`;

const frag = /* glsl */ `
uniform sampler2D map;
uniform vec4 GR;
uniform vec4 G2;
uniform vec4 P;
uniform vec4 F;
uniform vec4 HC;
uniform vec3 fogColor;
uniform vec4 car;
uniform vec4 lights;
uniform float opacity;
varying vec2 vUv;
varying vec3 vW;
${GRADE_GLSL}
${NIGHT_GLSL}
void main() {
  vec3 rgb = texture2D(map, vUv).rgb;
  if (GR.w > 0.0) rgb = rsGrade(rgb, GR, G2);
  if (P.y > 0.0) rgb = rsNight(rgb, vW, car, lights, P.y);
  float dH = length(vW.xy - HC.xy);
  float hz = smoothstep(F.x, F.y, dH);
  float hk = F.z * hz * (2.0 - hz);
  rgb = mix(rgb, fogColor, hk);
  gl_FragColor = vec4(mix(fogColor, rgb, opacity), 1.0);
}`;

type Res = { c: TexMeshChunk; mesh?: THREE.Mesh; loading?: boolean; cx: number; cy: number };

export class TexMeshLayer {
  readonly group = new THREE.Group();
  private readonly res = new Map<string, Res>();
  private readonly uniforms: Record<string, THREE.IUniform>;
  private complete: boolean;
  private lastPoll = 0;
  stats = { chunks: 0, loaded: 0, triangles: 0 };

  constructor(private readonly base: string, json: TexMeshJson, G: SplatGlobals, private readonly radius = 160) {
    this.group.name = "texmesh";
    this.complete = json.complete;
    this.uniforms = {
      GR: { value: G.grade.value },
      G2: { value: G.grade2.value },
      P: { value: G.params.value },
      F: { value: G.fog.value },
      HC: { value: G.hazeCentre.value },
      fogColor: { value: G.fogColor.value },
      car: { value: G.car.value },
      lights: { value: G.lights.value },
      opacity: { value: 1 },
    };
    this.add(json);
  }

  static async load(base: string, G: SplatGlobals) {
    try {
      const r = await fetch(base + "texmesh/texmesh.json");
      if (!r.ok) return null;
      const j = (await r.json()) as TexMeshJson;
      if (j.format !== "dashsplat-texmesh" || j.version !== 1) return null;
      return new TexMeshLayer(base + "texmesh/", j, G);
    } catch {
      return null;
    }
  }

  private add(j: TexMeshJson) {
    for (const c of j.chunks) {
      if (this.res.has(c.id)) continue;
      const [a, b] = c.bounds;
      this.res.set(c.id, { c, cx: (a[0] + b[0]) / 2, cy: (a[1] + b[1]) / 2 });
    }
    this.stats.chunks = this.res.size;
  }

  private async fetchChunk(r: Res) {
    r.loading = true;
    try {
      const [bin, img] = await Promise.all([
        fetch(this.base + r.c.file).then((x) => x.arrayBuffer()),
        fetch(this.base + r.c.texture).then((x) => x.blob()).then((b) => createImageBitmap(b, { colorSpaceConversion: "none", premultiplyAlpha: "none" })),
      ]);
      const V = r.c.vertices, T = r.c.triangles;
      const pos = new Float32Array(bin, 0, V * 3);
      const uv = new Float32Array(bin, 12 * V, V * 2);
      const idx = new Uint32Array(bin, 20 * V + V + ((4 - (V % 4)) % 4), T * 3);
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
      g.setIndex(new THREE.BufferAttribute(idx, 1));
      g.computeBoundingSphere();
      const tex = new THREE.Texture(img);
      tex.flipY = false; // uv v = image row / height
      tex.colorSpace = THREE.NoColorSpace;
      // charts are small strips packed tightly: mip levels would blend neighbours (and the empty atlas) into grazing
      // curb faces, so sample the base level only
      tex.generateMipmaps = false;
      tex.minFilter = THREE.LinearFilter;
      tex.needsUpdate = true;
      const mat = new THREE.ShaderMaterial({ vertexShader: vert, fragmentShader: frag, uniforms: { ...this.uniforms, map: { value: tex } }, side: THREE.DoubleSide });
      const m = new THREE.Mesh(g, mat);
      m.position.set(...r.c.origin);
      m.renderOrder = -1; // with the atlas: before the splats
      this.group.add(m);
      r.mesh = m;
      this.stats.loaded++;
      this.stats.triangles += T;
    } catch {
      /* a chunk that fails to load stays out */
    }
  }

  /** stream chunks within `radius` of the focus; poll an unfinished texmesh.json every 5 s */
  update(fx: number, fy: number, visible: boolean, now: number) {
    this.group.visible = visible;
    if (!visible) return;
    for (const r of this.res.values()) {
      const near = Math.hypot(r.cx - fx, r.cy - fy) < this.radius;
      if (near && !r.mesh && !r.loading) void this.fetchChunk(r);
      if (r.mesh) r.mesh.visible = near;
    }
    if (!this.complete && now - this.lastPoll > 5000) {
      this.lastPoll = now;
      fetch(this.base + "texmesh.json").then((x) => x.json()).then((j: TexMeshJson) => {
        this.complete = j.complete;
        this.add(j);
      }).catch(() => {});
    }
  }

  dispose() {
    for (const r of this.res.values()) {
      if (!r.mesh) continue;
      r.mesh.geometry.dispose();
      const m = r.mesh.material as THREE.ShaderMaterial;
      m.uniforms.map.value?.dispose();
      m.dispose();
    }
    this.res.clear();
  }
}
