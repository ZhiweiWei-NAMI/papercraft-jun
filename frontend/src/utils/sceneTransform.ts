/**
 * sceneTransform.ts — SINGLE coordinate-conversion boundary.
 * Canvas space (y-down, top-left, CW deg) <-> World space (Three.js y-up, centre, CCW rad).
 * RULE: no component may negate y, flip v, or negate rotation itself. Import from here.
 */
import type { components } from "../api/schema";

export type SceneManifest = components["schemas"]["SceneManifest"];
export type StickerNode = components["schemas"]["StickerNode"];
export type LayerMeta = components["schemas"]["LayerMeta"];
export type AtlasRect = components["schemas"]["AtlasRect"];
export type Transform2D = components["schemas"]["Transform2D"];
export interface CanvasSize { canvas_w: number; canvas_h: number; }
export interface Vec2 { x: number; y: number; }
export interface StickerWorldPlacement { position: [number, number, number]; rotationZ: number; size: [number, number]; }

export const RENDER_ORDER_Z_STEP = 0.001;

export const canvasToWorld = (cx: number, cy: number, size: CanvasSize): Vec2 => ({ x: cx - size.canvas_w / 2, y: size.canvas_h / 2 - cy });
export const worldToCanvas = (x: number, y: number, size: CanvasSize): Vec2 => ({ x: x + size.canvas_w / 2, y: size.canvas_h / 2 - y });
export const rotationToWorld = (rotationDeg: number): number => (-rotationDeg * Math.PI) / 180;
export const stickerSize = (s: StickerNode): { w: number; h: number } => ({ w: s.atlas_rect.pixel_w * s.transform.scale, h: s.atlas_rect.pixel_h * s.transform.scale });
export const stickerWorldZ = (renderOrder: number, zBase: number, layerSpacing: number, exploded: boolean): number =>
  (exploded ? zBase * layerSpacing : 0) + renderOrder * RENDER_ORDER_Z_STEP;

export function stickerToWorld(s: StickerNode, size: CanvasSize, zBase: number, layerSpacing: number, exploded: boolean): StickerWorldPlacement {
  const p = canvasToWorld(s.transform.cx, s.transform.cy, size);
  const { w, h } = stickerSize(s);
  return { position: [p.x, p.y, stickerWorldZ(s.render_order, zBase, layerSpacing, exploded)], rotationZ: rotationToWorld(s.transform.rotation_deg), size: [w, h] };
}

export const atlasRectToThreeUV = (r: AtlasRect): { offset: [number, number]; repeat: [number, number] } =>
  ({ offset: [r.u, 1 - r.v - r.h], repeat: [r.w, r.h] });

export function stickerCssBox(s: StickerNode): { left: number; top: number; width: number; height: number; rotateDeg: number } {
  const { w, h } = stickerSize(s);
  return { left: s.transform.cx - w / 2, top: s.transform.cy - h / 2, width: w, height: h, rotateDeg: s.transform.rotation_deg };
}

export const canvasPointToCssCentreOffset = (cx: number, cy: number, size: CanvasSize): Vec2 => ({ x: size.canvas_w / 2 - cx, y: size.canvas_h / 2 - cy });

export function atlasRectToCssBackground(r: AtlasRect): { backgroundSize: string; backgroundPosition: string } {
  const pos = (start: number, extent: number) => (extent >= 1 ? 0 : (start / (1 - extent)) * 100);
  return { backgroundSize: `${100 / r.w}% ${100 / r.h}%`, backgroundPosition: `${pos(r.u, r.w)}% ${pos(r.v, r.h)}%` };
}

export const dollyDistanceForFov = (viewHeight: number, fovDeg: number): number => viewHeight / (2 * Math.tan((fovDeg * Math.PI) / 360));
export const stickerFocusDistance = (radius: number, thetaEffDeg: number, margin = 1.3): number => (radius / Math.sin((thetaEffDeg * Math.PI) / 360)) * margin;
export const fitScale = (viewW: number, viewH: number, size: CanvasSize, padding = 0.86): number =>
  viewW <= 0 || viewH <= 0 ? 1 : Math.min(viewW / size.canvas_w, viewH / size.canvas_h) * padding;
