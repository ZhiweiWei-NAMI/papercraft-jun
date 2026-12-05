/** stageTextures — canvas-drawn frosted layer ruler plates & fallback rounded cardstock base sheet. */
import * as THREE from "three";

const PAPER = "#FAF6EE", UMBER_INK = "#3B2A1F", VERMILION = "#D94F33", CARD_FILL = "#EFE9DC", CARD_EDGE = "#E4D9C3";
const TAB_SCALE = 0.72, MAX_TEX_SIDE = 1400;
export const RULER_TAB_H = Math.round(40 * TAB_SCALE);

export interface RulerTexture { texture: THREE.CanvasTexture; width: number; height: number; offsetY: number; }
export interface BaseSheetTexture { texture: THREE.CanvasTexture; width: number; height: number; }

function newCanvas(w: number, h: number): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const k = Math.min(1, MAX_TEX_SIDE / Math.max(w, h));
  const c = Object.assign(document.createElement("canvas"), { width: Math.max(2, Math.ceil(w * k)), height: Math.max(2, Math.ceil(h * k)) });
  const ctx = c.getContext("2d");
  if (!ctx) throw new Error("stageTextures: 2D context unavailable");
  ctx.scale(k, k);
  return [c, ctx];
}

function finish(c: HTMLCanvasElement, anisotropy: number): THREE.CanvasTexture {
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = anisotropy;
  t.needsUpdate = true;
  return t;
}

export function makeRulerTexture(canvasW: number, canvasH: number, index: number, kicker: string, tabLeft: number, anisotropy: number, focused = false): RulerTexture {
  const W = canvasW, H = canvasH + RULER_TAB_H, top = RULER_TAB_H;
  const [c, ctx] = newCanvas(W, H);

  const g = ctx.createLinearGradient(0, top, W, H);
  g.addColorStop(0, `rgba(250,246,238,${focused ? 0.16 : 0.1})`);
  g.addColorStop(1, `rgba(250,246,238,${focused ? 0.05 : 0.02})`);
  ctx.fillStyle = g; ctx.fillRect(0, top, W, canvasH);
  ctx.strokeStyle = `rgba(59,42,31,${focused ? 0.55 : 0.26})`; ctx.lineWidth = 2; ctx.strokeRect(1, top + 1, W - 2, canvasH - 2);

  ctx.strokeStyle = "rgba(59,42,31,0.55)"; ctx.lineWidth = 2.5;
  ctx.beginPath();
  for (const [x, y, dx, dy] of [[1.25, top + 1.25, 1, 1], [W - 1.25, top + 1.25, -1, 1], [1.25, H - 1.25, 1, -1], [W - 1.25, H - 1.25, -1, -1]]) {
    ctx.moveTo(x + dx * 18, y); ctx.lineTo(x, y); ctx.lineTo(x, y + dy * 18);
  }
  ctx.stroke();

  const label = `L${String(index + 1).padStart(2, "0")}`, fs = Math.round(24 * TAB_SCALE);
  const mono = `800 ${fs}px "JetBrains Mono", ui-monospace, monospace`;
  const sans = `700 ${fs}px "Noto Sans SC", "IBM Plex Sans", "PingFang SC", sans-serif`;
  ctx.font = mono;
  const labelW = ctx.measureText(label).width;
  let extraW = 0;
  if (focused) { ctx.font = sans; extraW = ctx.measureText(` · ${kicker}`).width; }
  const padX = 8, tabW = padX * 2 + labelW + extraW, tabTop = 3, x = Math.min(tabLeft, W - tabW - 6), r = 6;

  ctx.fillStyle = PAPER; ctx.strokeStyle = UMBER_INK; ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(x, top); ctx.lineTo(x, tabTop + r); ctx.quadraticCurveTo(x, tabTop, x + r, tabTop);
  ctx.lineTo(x + tabW - r, tabTop); ctx.quadraticCurveTo(x + tabW, tabTop, x + tabW, tabTop + r); ctx.lineTo(x + tabW, top);
  ctx.closePath(); ctx.fill(); ctx.stroke();
  ctx.fillStyle = PAPER; ctx.fillRect(x + 1.5, top - 2, tabW - 3, 4);

  ctx.textBaseline = "middle";
  const ty = tabTop + (top - tabTop) / 2 + 1;
  ctx.fillStyle = VERMILION; ctx.font = mono; ctx.fillText(label, x + padX, ty);
  if (focused) { ctx.fillStyle = UMBER_INK; ctx.font = sans; ctx.fillText(` · ${kicker}`, x + padX + labelW, ty); }
  return { texture: finish(c, anisotropy), width: W, height: H, offsetY: RULER_TAB_H / 2 };
}

export function makeBaseSheetTexture(canvasW: number, canvasH: number, anisotropy: number): BaseSheetTexture {
  const inset = 14, pad = 44, cw = canvasW + inset * 2, ch = canvasH + inset * 2, W = cw + pad * 2, H = ch + pad * 2;
  const [c, ctx] = newCanvas(W, H);
  const rr = (x: number, y: number, w: number, h: number) => { ctx.beginPath(); ctx.roundRect(x, y, w, h, 10); };

  ctx.save();
  ctx.fillStyle = CARD_FILL;
  for (const [color, blur, dy] of [["rgba(74,52,38,0.18)", 16, 6], ["rgba(74,52,38,0.28)", 2, 1.5]] as const) {
    ctx.shadowColor = color; ctx.shadowBlur = blur; ctx.shadowOffsetY = dy;
    rr(pad, pad, cw, ch); ctx.fill();
  }
  ctx.restore();

  ctx.fillStyle = CARD_FILL; rr(pad, pad, cw, ch); ctx.fill();
  ctx.save();
  rr(pad, pad, cw, ch); ctx.clip();
  ctx.fillStyle = CARD_EDGE;
  ctx.fillRect(pad, pad + ch - 1.5, cw, 1.5);
  ctx.fillRect(pad + cw - 1.5, pad, 1.5, ch);
  ctx.restore();

  ctx.strokeStyle = "rgba(59,42,31,0.30)"; ctx.lineWidth = 1;
  rr(pad + 0.5, pad + 0.5, cw - 1, ch - 1); ctx.stroke();
  return { texture: finish(c, anisotropy), width: W, height: H };
}
