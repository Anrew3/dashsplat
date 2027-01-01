// Clean mode's layers (Tesla-style understanding view): occupancy voxels, lane ribbons and street furniture built
// from the scene's semantic map (scene/semantics.ts), one draw call each. main.ts shows the group in Clean mode,
// with the textured ground and the clean vehicles, and hides the splats.

import * as THREE from "three";
import type { Semantics } from "../scene/semantics";
import type { Drive } from "../scene/drive";
import { buildVoxels, hazeUniforms } from "./semanticVoxels";
import { buildLanes } from "./semanticLanes";
import { buildObjects } from "./semanticObjects";

export class SemanticLayer {
  readonly group = new THREE.Group();
  readonly haze = hazeUniforms();
  readonly stats = { voxels: 0, lanes: 0, objects: 0 };

  constructor(sem: Semantics, drive: Drive, opts: { hasAtlas: boolean }) {
    this.group.name = "semantics";
    this.group.visible = false;
    if (sem.voxels?.count) {
      const v = buildVoxels(sem.voxels, sem.meta.classes ?? [], this.haze, { skipGround: opts.hasAtlas });
      this.stats.voxels = v.count;
      if (v.count) this.group.add(v.mesh);
    }
    if (sem.lanes.length) {
      this.group.add(buildLanes(sem.lanes, this.haze));
      this.stats.lanes = sem.lanes.length;
    }
    // lamps face back along the drive where it passes nearest
    const step = Math.max(1, Math.floor(drive.n / 4000));
    const faceAt = (x: number, y: number) => {
      let bi = 0, bd = Infinity;
      for (let i = 0; i < drive.n; i += step) {
        const d = (drive.x[i] - x) ** 2 + (drive.y[i] - y) ** 2;
        if (d < bd) { bd = d; bi = i; }
      }
      return drive.yaw[bi] + Math.PI;
    };
    const objs = buildObjects(sem.objects, { faceAt });
    if (objs) {
      this.group.add(objs);
      this.stats.objects = sem.objects.length;
    }
  }

  /** haze and night as the rest of the scene has them */
  update(fogColor: THREE.Color, cx: number, cy: number, h0: number, h1: number, strength: number, night: number) {
    const u = this.haze;
    u.fogColor.value.copy(fogColor);
    u.hazeCentre.value.set(cx, cy);
    u.haze.value.set(h0, h1, strength);
    u.night.value = night;
  }

  dispose() {
    this.group.traverse((o) => {
      const m = o as THREE.Mesh;
      if (m.isMesh) {
        m.geometry.dispose();
        (m.material as THREE.Material).dispose();
      }
    });
  }
}
