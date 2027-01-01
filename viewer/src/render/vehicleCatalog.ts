// Curated vehicle models (public/models/vehicles/manifest.json): CC0 / CC-BY glTF files picked by body type and
// repainted to the colour the pipeline observed. Only entries whose `file` is present and whose licence was
// verified are loaded; every other kind (and any kind whose measured box no model fits) keeps the existing
// look (Model 3 for saloons, procedural bodies for the rest), so an empty catalogue changes nothing.
//
// Selection (research/09): among the models of the tracked vehicle's kind choose the one whose length : width :
// height best matches the (clamped) measured box, and accept it only when a uniform scale to the box length
// leaves width and height within MAX_MISFIT: scaling wheels non-uniformly looks wrong.

import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";
import type { VehicleKind } from "./vehicles";

export type CatalogEntry = {
  id: string;
  kind: VehicleKind;
  file: string | null; // null: listed, not downloaded
  /** axes in the loaded glTF scene (after its node transforms) */
  up: "y" | "z";
  forward: "+x" | "-x" | "+z" | "-z" | "+y" | "-y";
  /** native size in metres, forward x lateral x up */
  size: [number, number, number];
  /** material names that take the observed paint colour */
  paintMaterials: string[];
  glassMaterials?: string[];
  author: string;
  licence: string;
  url: string;
  status: "downloaded" | "candidate" | "rejected";
};

const MAX_MISFIT = 0.15;
const AXIS: Record<string, THREE.Vector3> = {
  "+x": new THREE.Vector3(1, 0, 0), "-x": new THREE.Vector3(-1, 0, 0),
  "+y": new THREE.Vector3(0, 1, 0), "-y": new THREE.Vector3(0, -1, 0),
  "+z": new THREE.Vector3(0, 0, 1), "-z": new THREE.Vector3(0, 0, -1),
};

export class VehicleCatalog {
  private readonly scenes = new Map<string, THREE.Object3D>();
  constructor(readonly entries: CatalogEntry[]) {}

  static async load(baseUrl: string): Promise<VehicleCatalog> {
    const res = await fetch(`${baseUrl}/manifest.json`);
    if (!res.ok) return new VehicleCatalog([]);
    const doc = (await res.json()) as { models: CatalogEntry[] };
    const cat = new VehicleCatalog(doc.models.filter((e) => e.status === "downloaded" && e.file));
    const loader = new GLTFLoader();
    loader.setMeshoptDecoder(MeshoptDecoder);
    await Promise.all(cat.entries.map(async (e) => {
      try {
        const g = await loader.loadAsync(`${baseUrl}/${e.file}`);
        cat.scenes.set(e.id, orient(g.scene, e));
      } catch (err) {
        console.warn(`vehicle model ${e.id} failed to load`, err);
      }
    }));
    return new VehicleCatalog(cat.entries.filter((e) => cat.scenes.has(e.id))).adopt(cat.scenes);
  }

  private adopt(s: Map<string, THREE.Object3D>) {
    for (const [k, v] of s) this.scenes.set(k, v);
    return this;
  }

  /** the best-fitting model for a kind and measured box [L, W, H], or null */
  pick(kind: VehicleKind, dims: [number, number, number]): { entry: CatalogEntry; scene: THREE.Object3D; scale: number } | null {
    let best: { entry: CatalogEntry; scene: THREE.Object3D; scale: number } | null = null;
    let bestErr = MAX_MISFIT;
    for (const entry of this.entries) {
      const scene = this.scenes.get(entry.id);
      if (entry.kind !== kind || !scene) continue;
      const k = dims[0] / entry.size[0];
      const err = Math.max(Math.abs((entry.size[1] * k) / dims[1] - 1), Math.abs((entry.size[2] * k) / dims[2] - 1));
      if (err < bestErr) { bestErr = err; best = { entry, scene, scale: k }; }
    }
    return best;
  }
}

/** a wrapper whose +x is forward, +z up, origin at the centre of the footprint on the ground */
export function orient(scene: THREE.Object3D, e: CatalogEntry): THREE.Object3D {
  const f = AXIS[e.forward].clone();
  const u = e.up === "y" ? AXIS["+y"].clone() : AXIS["+z"].clone();
  const y = new THREE.Vector3().crossVectors(u, f);
  const basis = new THREE.Matrix4().makeBasis(f, y, u); // columns: where the model's axes should go ... inverse maps model to world
  const inner = scene.clone(true);
  inner.applyMatrix4(basis.clone().invert());
  inner.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(inner);
  inner.position.set(-(box.min.x + box.max.x) / 2, -(box.min.y + box.max.y) / 2, -box.min.z);
  const wrap = new THREE.Group();
  wrap.add(inner);
  return wrap;
}

/** an instance of a picked model: shared geometry, the observed paint on the paint materials */
export function instantiate(p: { entry: CatalogEntry; scene: THREE.Object3D; scale: number }, paint: THREE.Material, glass: THREE.Material, mats: THREE.Material[]): THREE.Object3D {
  const root = p.scene.clone(true);
  root.scale.setScalar(p.scale);
  root.traverse((o) => {
    const m = o as THREE.Mesh;
    if (!m.isMesh) return;
    const conv = (mat0: THREE.Material) => {
      if (p.entry.paintMaterials.includes(mat0.name)) return paint;
      if (p.entry.glassMaterials?.includes(mat0.name)) return glass;
      const c = mat0.clone();
      mats.push(c);
      return c;
    };
    m.material = Array.isArray(m.material) ? m.material.map(conv) : conv(m.material);
  });
  return root;
}
