/** stickerGeometry — builds ONE merged BufferGeometry per layer (shadow quad + sticker quad per sticker). */
import * as THREE from "three";
import { atlasRectToThreeUV, stickerToWorld } from "./sceneTransform";
import type { CanvasSize, StickerNode } from "./sceneTransform";

const CORNERS: Array<[number, number]> = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]];
const IDLE_ID: Record<string, number> = { none: 0, sway_gentle: 1, bob_soft: 2, steam_rise: 3, warm_glow: 4 };

export interface StickerPlacement {
  sticker: StickerNode;
  center: [number, number, number];
  rotationZ: number;
  size: [number, number];
}

export interface LayerGeometry {
  geometry: THREE.BufferGeometry;
  placements: StickerPlacement[];
  hasIdle: boolean;
  setDyn(i: number, sx: number, sy: number, lift: number, pop: number): void;
  setFlag(i: number, ring: number, hover: number): void;
  commit(): void;
}

export function buildLayerGeometry(stickers: StickerNode[], canvas: CanvasSize): LayerGeometry {
  const sorted = [...stickers].sort((a, b) => a.render_order - b.render_order);
  const n = sorted.length, V = n * 8;
  const position = new Float32Array(V * 3), uv = new Float32Array(V * 2), aCorner = new Float32Array(V * 2);
  const aSize = new Float32Array(V * 3), aMisc = new Float32Array(V * 4), aDyn = new Float32Array(V * 4), aFlag = new Float32Array(V * 2);
  const index = new Uint32Array(n * 12);
  const placements: StickerPlacement[] = [];
  let hasIdle = false;

  sorted.forEach((s, i) => {
    const wp = stickerToWorld(s, canvas, 0, 0, false);
    placements.push({ sticker: s, center: wp.position, rotationZ: wp.rotationZ, size: wp.size });
    const uvr = atlasRectToThreeUV(s.atlas_rect), idle = IDLE_ID[s.idle_anim] ?? 0, phase = (s.id * 0.731) % 3.0;
    if (idle) hasIdle = true;
    for (let q = 0; q < 2; q++) {
      const base = i * 8 + q * 4;
      for (let c = 0; c < 4; c++) {
        const v = base + c, [cx, cy] = CORNERS[c];
        position.set([wp.position[0], wp.position[1], wp.position[2] - (q === 0 ? 0.0005 : 0)], v * 3);
        uv.set([uvr.offset[0] + (cx + 0.5) * uvr.repeat[0], uvr.offset[1] + (cy + 0.5) * uvr.repeat[1]], v * 2);
        aCorner.set([cx, cy], v * 2);
        aSize.set([wp.size[0], wp.size[1], wp.rotationZ], v * 3);
        aMisc.set([idle, q === 0 ? 1 : 0, phase, 0], v * 4);
        aDyn.set([1, 1, 0, 1], v * 4);
      }
      index.set([base, base + 1, base + 2, base, base + 2, base + 3], i * 12 + q * 6);
    }
  });

  const g = new THREE.BufferGeometry();
  const dyn = new THREE.BufferAttribute(aDyn, 4).setUsage(THREE.DynamicDrawUsage);
  const flag = new THREE.BufferAttribute(aFlag, 2).setUsage(THREE.DynamicDrawUsage);
  g.setAttribute("position", new THREE.BufferAttribute(position, 3));
  g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
  g.setAttribute("aCorner", new THREE.BufferAttribute(aCorner, 2));
  g.setAttribute("aSize", new THREE.BufferAttribute(aSize, 3));
  g.setAttribute("aMisc", new THREE.BufferAttribute(aMisc, 4));
  g.setAttribute("aDyn", dyn);
  g.setAttribute("aFlag", flag);
  g.setIndex(new THREE.BufferAttribute(index, 1));
  g.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), Math.hypot(canvas.canvas_w, canvas.canvas_h));

  return {
    geometry: g, placements, hasIdle,
    setDyn(i, sx, sy, lift, pop) { for (let v = i * 8; v < i * 8 + 8; v++) dyn.setXYZW(v, sx, sy, lift, pop); },
    setFlag(i, ring, hover) { for (let v = i * 8; v < i * 8 + 8; v++) flag.setXY(v, ring, hover); },
    commit() { dyn.needsUpdate = true; flag.needsUpdate = true; },
  };
}
