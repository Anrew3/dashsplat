// Clean / Real modes, surface layer: the static scene as smooth meshes (interface N7, semantics/surface.json,
// written by pipeline/semantics/surface.py: TSDF fusion + marching cubes, decimated) instead of voxel boxes.
//
// Two looks over the same meshes: "clean" colours every vertex by its class in a calm palette and replaces the
// building surfaces with massing blocks (footprint extruded to the observed height, flat roof); "real" uses the
// per-vertex photo colours and the measured building surfaces. Lit by a hemisphere light and a sun that casts
// shadows (onto the meshes and, through a shadow-catcher plane, onto the textured ground), with a soft
// AO-like darkening near the ground and on down-facing surfaces, and the scene's haze and night. One draw per chunk.

import * as THREE from "three";

export type SurfaceChunk = {
  file: string;
  /** near / far: measured surfaces; "-objects": vegetation, poles, lights, signs (left out by default: drawn per
   *  instance by another layer); massing: predicted building blocks where no surface was measured */
  layer: "near" | "far" | "near-objects" | "far-objects" | "massing";
  /** made up, not measured (massing) */
  predicted?: boolean;
  /** world position the chunk's float32 positions are relative to */
  origin: [number, number, number];
  bounds: [[number, number, number], [number, number, number]];
  vertices: number;
  triangles: number;
};
export type SurfaceJson = {
  format: "dashsplat-surface";
  version: number;
  colors: "photo" | "class";
  classes: { id: number; name: string; color: string }[];
  chunks: SurfaceChunk[];
};
export type SurfaceLook = "clean" | "real";

/** clean-look colours by class name (display values) */
const PALETTE: Record<string, string> = {
  road: "#a3a6aa",
  sidewalk: "#a3a6aa",
  terrain: "#a3a6aa",
  building: "#d2d4d8",
  wall: "#bfc2c6",
  fence: "#868b91",
  pole: "#9aa0a6",
  "traffic light": "#5c6066",
  "traffic sign": "#c9ccd0",
  vegetation: "#93a596",
};
const BUILDING = 2;
const SHOW_OBJECTS = new URLSearchParams(location.search).get("surfaceObjects") === "1";
/** predicted geometry: a quiet violet, as the other layers mark predicted content */
const PREDICTED_TINT = new THREE.Color(0.62, 0.56, 0.78);
/** pole, traffic light, sign: the clean look leaves them to the procedural models */
const FURNITURE = new Set([5, 6, 7]);

/** a display-space hex colour in the renderer's linear working space */
const linear = (hex: string) => new THREE.Color().setStyle(hex, THREE.NoColorSpace).convertSRGBToLinear();
const SRGB_TO_LINEAR = new Float32Array(256).map((_, i) => {
  const c = i / 255;
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
});

function surfaceMaterial(u: SurfaceUniforms, flat: boolean) {
  const mat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.92, metalness: 0, envMapIntensity: 0.55, flatShading: flat,
    // the fused surfaces are open shells (only the street side is seen): draw the inside too, so their edges do
    // not show the sky through a slit
    side: flat ? THREE.FrontSide : THREE.DoubleSide, shadowSide: THREE.DoubleSide });
  mat.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, u);
    sh.vertexShader = sh.vertexShader
      .replace("#include <common>", "#include <common>\nvarying vec3 vSurfW;\nvarying vec3 vSurfN;")
      .replace("#include <worldpos_vertex>", "#include <worldpos_vertex>\nvSurfW = (modelMatrix * vec4(transformed, 1.0)).xyz;\nvSurfN = normalize(mat3(modelMatrix) * objectNormal);");
    sh.fragmentShader = sh.fragmentShader
      .replace("#include <common>", /* glsl */ `#include <common>
        varying vec3 vSurfW;
        varying vec3 vSurfN;
        uniform vec3 fogColor;
        uniform vec2 hazeCentre;
        uniform vec3 haze;
        uniform float night;
        uniform float groundZ;
        uniform float unlit;`)
      // the real look's colours already carry the photographed light: only part of the shading is added
      .replace("#include <opaque_fragment>", "outgoingLight = mix(outgoingLight, diffuseColor.rgb, unlit);\n#include <opaque_fragment>")
      // AO-like: darker close to the ground and on surfaces facing down
      .replace("#include <color_fragment>", /* glsl */ `#include <color_fragment>
        float hgt = vSurfW.z - groundZ;
        float ao = mix(0.62, 1.0, smoothstep(0.0, 2.5, hgt)) * mix(0.75, 1.0, smoothstep(-0.6, 0.2, vSurfN.z));
        diffuseColor.rgb *= ao;`)
      .replace("#include <colorspace_fragment>", /* glsl */ `#include <colorspace_fragment>
        gl_FragColor.rgb *= mix(1.0, 0.2, night);
        float hz = smoothstep(haze.x, haze.y, distance(vSurfW.xy, hazeCentre)) * haze.z;
        gl_FragColor.rgb = mix(gl_FragColor.rgb, fogColor, hz * (2.0 - hz));`);
  };
  return mat;
}

type SurfaceUniforms = {
  fogColor: { value: THREE.Color };
  hazeCentre: { value: THREE.Vector2 };
  haze: { value: THREE.Vector3 };
  night: { value: number };
  groundZ: { value: number };
  unlit: { value: number };
};

type Group = "building" | "furniture" | "rest";
type Part = { mesh: THREE.Mesh; layer: SurfaceChunk["layer"]; kind: Group; photo: THREE.BufferAttribute; clean: THREE.BufferAttribute };

export class SurfaceLayer {
  readonly group = new THREE.Group();
  readonly uniforms: SurfaceUniforms = {
    fogColor: { value: new THREE.Color(0.78, 0.81, 0.83) },
    hazeCentre: { value: new THREE.Vector2() },
    haze: { value: new THREE.Vector3(50, 140, 1) },
    night: { value: 0 },
    groundZ: { value: 0 },
    unlit: { value: 0 },
  };
  readonly stats = { chunks: 0, triangles: 0, massing: 0 };
  readonly hasPhoto: boolean;
  private parts: Part[] = [];
  look: SurfaceLook = "clean";
  private sun = new THREE.DirectionalLight(0xfff6ea, 1.5);
  private hemi = new THREE.HemisphereLight(0xe4ecf4, 0x6d6a64, 0.9);
  private catcher: THREE.Mesh;

  constructor(doc: SurfaceJson, bufs: (ArrayBuffer | null)[]) {
    this.group.name = "semantic-surface";
    this.group.visible = false;
    this.hasPhoto = doc.colors === "photo";
    const pal = new Map<number, THREE.Color>();
    for (const c of doc.classes ?? []) {
      const hex = PALETTE[c.name];
      if (hex) pal.set(c.id, linear(hex));
      else {
        const col = linear(c.color);
        const g = (col.r + col.g + col.b) / 3;
        pal.set(c.id, col.lerp(new THREE.Color(g, g, g), 0.7));
      }
    }
    const grey = linear("#b8bbbf");
    const smooth = surfaceMaterial(this.uniforms, false);
    const flat = surfaceMaterial(this.uniforms, true);
    // predicted (massing) reads as a translucent violet ghost: never mistaken for something the cameras saw
    flat.transparent = true;
    flat.opacity = 0.55;
    flat.depthWrite = false;
    doc.chunks.forEach((c, i) => {
      const buf = bufs[i];
      if (!buf || buf.byteLength < c.vertices * 16 + c.triangles * 12) return;
      const nv = c.vertices;
      const pos = new Float32Array(buf, 0, nv * 3);
      const rgb = new Uint8Array(buf, nv * 12, nv * 3);
      const cls = new Uint8Array(buf, nv * 15, nv);
      const idx = new Uint32Array(buf, nv * 16, c.triangles * 3);
      const photo = new Float32Array(nv * 3);
      const clean = new Float32Array(nv * 3);
      for (let v = 0; v < nv; v++) {
        photo[v * 3] = SRGB_TO_LINEAR[rgb[v * 3]];
        photo[v * 3 + 1] = SRGB_TO_LINEAR[rgb[v * 3 + 1]];
        photo[v * 3 + 2] = SRGB_TO_LINEAR[rgb[v * 3 + 2]];
        let k = pal.get(cls[v]) ?? grey;
        if (c.predicted) k = k.clone().lerp(PREDICTED_TINT, 0.35);
        clean[v * 3] = k.r;
        clean[v * 3 + 1] = k.g;
        clean[v * 3 + 2] = k.b;
      }
      if (c.predicted) photo.set(clean); // no photo of what was not seen
      const posAttr = new THREE.BufferAttribute(pos, 3);
      const photoAttr = new THREE.BufferAttribute(photo, 3);
      const cleanAttr = new THREE.BufferAttribute(clean, 3);
      // normals over the whole chunk, then the triangles split into building / the rest (two draws sharing the
      // vertex buffers) so the clean look can swap building surfaces for massing
      const all = new THREE.BufferGeometry();
      all.setAttribute("position", posAttr);
      all.setIndex(new THREE.BufferAttribute(idx, 1));
      if (c.layer !== "massing") all.computeVertexNormals();
      const nrm = all.getAttribute("normal") as THREE.BufferAttribute | undefined;
      const splits: [Group, number[]][] = c.layer === "massing" ? [["rest", Array.from(idx)]] : [["building", []], ["furniture", []], ["rest", []]];
      if (c.layer !== "massing") {
        for (let t = 0; t < c.triangles; t++) {
          const a = idx[t * 3], b = idx[t * 3 + 1], d = idx[t * 3 + 2];
          // the triangle's class: majority of its vertices
          const ca = cls[a], cb = cls[b], cd = cls[d];
          const tc = ca === cb || ca === cd ? ca : cb === cd ? cb : ca;
          splits[tc === BUILDING ? 0 : FURNITURE.has(tc) ? 1 : 2][1].push(a, b, d);
        }
      }
      for (const [kind, ids] of splits) {
        if (!ids.length) continue;
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", posAttr);
        if (nrm) g.setAttribute("normal", nrm);
        g.setAttribute("color", cleanAttr);
        g.setIndex(new THREE.BufferAttribute(new Uint32Array(ids), 1));
        g.computeBoundingSphere();
        const mesh = new THREE.Mesh(g, c.layer === "massing" ? flat : smooth);
        mesh.position.set(c.origin[0], c.origin[1], c.origin[2]);
        mesh.castShadow = !c.predicted;
        if (c.predicted) mesh.renderOrder = 2;
        mesh.receiveShadow = true;
        mesh.name = `surface-${c.layer}`;
        this.group.add(mesh);
        this.parts.push({ mesh, layer: c.layer, kind, photo: photoAttr, clean: cleanAttr });
      }
      all.dispose();
      this.stats.chunks++;
      this.stats.triangles += c.triangles;
      if (c.layer === "massing") this.stats.massing += c.triangles;
    });
    // sun with shadows, following the focus
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    const sc = this.sun.shadow.camera as THREE.OrthographicCamera;
    sc.left = -70; sc.right = 70; sc.top = 70; sc.bottom = -70; sc.near = 1; sc.far = 400;
    this.sun.shadow.bias = -0.0004;
    this.sun.shadow.normalBias = 0.04;
    this.hemi.position.set(0, 0, 1); // sky from +z (this world is z-up)
    this.group.add(this.sun, this.sun.target, this.hemi);
    // shadows on the textured ground: a plane that only draws shadow
    this.catcher = new THREE.Mesh(new THREE.PlaneGeometry(240, 240), new THREE.ShadowMaterial({ opacity: 0.3, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 }));
    this.catcher.receiveShadow = true;
    this.catcher.renderOrder = 5;
    this.group.add(this.catcher);
    this.setLook("clean");
  }

  /** real (the default): photo colours; clean: class palette. Both draw the measured surfaces, the predicted
   *  massing only where nothing was measured (tinted, `showPredicted`), and leave vegetation and street furniture
   *  to their own layers (`?surfaceObjects=1` draws the fused ones) */
  setLook(look: SurfaceLook) {
    this.look = look;
    this.uniforms.unlit.value = look === "real" ? 0.55 : 0;
    for (const p of this.parts) {
      const g = p.mesh.geometry;
      const want = look === "real" ? p.photo : p.clean;
      if (g.getAttribute("color") !== want) g.setAttribute("color", want);
      p.mesh.visible = p.layer === "massing" ? this.showPredicted
        : p.layer.endsWith("-objects") ? SHOW_OBJECTS
        : p.kind !== "furniture" || SHOW_OBJECTS;
    }
    this.hideVoxels(this.semGroup);
  }
  /** draw the predicted massing blocks */
  showPredicted = new URLSearchParams(location.search).get("massing") !== "0";

  /** haze and night as the rest of the scene has them; the sun, its shadow box and the catcher follow (x, y, z) */
  update(fogColor: THREE.Color, cx: number, cy: number, h0: number, h1: number, strength: number, night: number, fx: number, fy: number, groundZ: number) {
    const u = this.uniforms;
    u.fogColor.value.copy(fogColor);
    u.hazeCentre.value.set(cx, cy);
    u.haze.value.set(h0, h1, strength);
    u.night.value = night;
    u.groundZ.value = groundZ;
    this.sun.intensity = 1.5 * (1 - 0.9 * night);
    this.hemi.intensity = 0.9 * (1 - 0.8 * night);
    // snap to 2 m so the shadow map does not shimmer as the focus moves
    const sx = Math.round(fx / 2) * 2, sy = Math.round(fy / 2) * 2;
    this.sun.target.position.set(sx, sy, groundZ);
    this.sun.position.set(sx + 60, sy - 45, groundZ + 110);
    this.sun.target.updateMatrixWorld();
    this.catcher.position.set(sx, sy, groundZ + 0.03);
  }

  private semGroup?: THREE.Object3D;
  /** hide the voxel boxes of the semantic layer (the surface replaces them) */
  hideVoxels(semGroup?: THREE.Object3D) {
    this.semGroup = semGroup;
    semGroup?.traverse((o) => {
      if (o.name === "semantic-voxels" || (o as THREE.Mesh).geometry instanceof THREE.InstancedBufferGeometry) o.visible = false;
    });
  }

  dispose() {
    const mats = new Set<THREE.Material>();
    this.group.traverse((o) => {
      const m = o as THREE.Mesh;
      if (m.isMesh) {
        m.geometry.dispose();
        mats.add(m.material as THREE.Material);
      }
    });
    mats.forEach((m) => m.dispose());
    this.sun.shadow.map?.dispose();
  }
}

/** the scene's semantics/surface.json and its chunks, or null when it has none */
export async function loadSurface(base: string): Promise<SurfaceLayer | null> {
  const dir = new URL(base + "semantics/", location.href);
  let doc: SurfaceJson | null = null;
  try {
    const r = await fetch(new URL("surface.json", dir).href);
    doc = r.ok ? ((await r.json()) as SurfaceJson) : null;
  } catch {
    doc = null;
  }
  if (!doc || doc.format !== "dashsplat-surface" || doc.version !== 1 || !doc.chunks?.length) return null;
  const bufs = await Promise.all(doc.chunks.map((c) => fetch(new URL(c.file, dir).href).then((r) => (r.ok ? r.arrayBuffer() : null)).catch(() => null)));
  return new SurfaceLayer(doc, bufs);
}
