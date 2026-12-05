/** perspectiveCrop — pure-TS 4-corner projective homography & bilinear photo straightening. */
export interface Pt { x: number; y: number; }
export type Quad = [Pt, Pt, Pt, Pt]; // TL, TR, BR, BL
export const MAX_CROP_SIDE = 2048;

export const fullQuad = (): Quad => [{ x: 0, y: 0 }, { x: 1, y: 0 }, { x: 1, y: 1 }, { x: 0, y: 1 }];

export function insetQuad(q: Quad, frac = 0.04): Quad {
  const cx = (q[0].x + q[1].x + q[2].x + q[3].x) / 4, cy = (q[0].y + q[1].y + q[2].y + q[3].y) / 4;
  const step = (v: number, c: number) => (Math.abs(c - v) <= frac ? c : v + Math.sign(c - v) * frac);
  return q.map((p) => ({ x: step(p.x, cx), y: step(p.y, cy) })) as Quad;
}

const cross = (o: Pt, a: Pt, b: Pt) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);

export function isValidQuad(q: Quad, minArea = 0.04): boolean {
  const signs = [cross(q[0], q[1], q[2]), cross(q[1], q[2], q[3]), cross(q[2], q[3], q[0]), cross(q[3], q[0], q[1])];
  const convex = signs.every((s) => s > 1e-9) || signs.every((s) => s < -1e-9);
  return convex && Math.abs(cross(q[0], q[1], q[2]) + cross(q[0], q[2], q[3])) / 2 >= minArea;
}

export function homography(from: Pt[], to: Pt[]): number[] {
  const A: number[][] = [];
  for (let i = 0; i < 4; i++) {
    const { x, y } = from[i], { x: u, y: v } = to[i];
    A.push([x, y, 1, 0, 0, 0, -x * u, -y * u, u], [0, 0, 0, x, y, 1, -x * v, -y * v, v]);
  }
  for (let c = 0; c < 8; c++) {
    let p = c;
    for (let r = c + 1; r < 8; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    if (Math.abs(A[p][c]) < 1e-12) throw new Error("degenerate quadrilateral");
    [A[c], A[p]] = [A[p], A[c]];
    for (let r = 0; r < 8; r++) {
      if (r === c) continue;
      const f = A[r][c] / A[c][c];
      if (f) for (let k = c; k < 9; k++) A[r][k] -= f * A[c][k];
    }
  }
  return [...A.map((row, i) => row[8] / row[i]), 1];
}

export const applyHomography = (h: number[], x: number, y: number): Pt => {
  const w = h[6] * x + h[7] * y + h[8];
  return { x: (h[0] * x + h[1] * y + h[2]) / w, y: (h[3] * x + h[4] * y + h[5]) / w };
};

export function destSize(quadPx: Quad, maxSide = MAX_CROP_SIDE): { w: number; h: number } {
  const d = (a: Pt, b: Pt) => Math.hypot(a.x - b.x, a.y - b.y);
  const w = (d(quadPx[0], quadPx[1]) + d(quadPx[3], quadPx[2])) / 2;
  const h = (d(quadPx[0], quadPx[3]) + d(quadPx[1], quadPx[2])) / 2;
  const s = Math.min(1, maxSide / Math.max(w, h, 1));
  return { w: Math.max(16, Math.round(w * s)), h: Math.max(16, Math.round(h * s)) };
}

export function warpToCanvas(img: HTMLImageElement, quad: Quad, maxSide = MAX_CROP_SIDE): HTMLCanvasElement {
  const sw = img.naturalWidth, sh = img.naturalHeight;
  const src = Object.assign(document.createElement("canvas"), { width: sw, height: sh });
  const sctx = src.getContext("2d", { willReadFrequently: true });
  if (!sctx) throw new Error("2D canvas unavailable");
  sctx.drawImage(img, 0, 0);
  const sp = sctx.getImageData(0, 0, sw, sh).data;
  src.width = src.height = 0;

  const quadPx = quad.map((p) => ({ x: p.x * sw, y: p.y * sh })) as Quad;
  const { w, h } = destSize(quadPx, maxSide);
  const H = homography([{ x: 0, y: 0 }, { x: w, y: 0 }, { x: w, y: h }, { x: 0, y: h }], quadPx);

  const out = Object.assign(document.createElement("canvas"), { width: w, height: h });
  const octx = out.getContext("2d");
  if (!octx) throw new Error("2D canvas unavailable");
  const dst = octx.createImageData(w, h), dp = dst.data, maxX = sw - 1, maxY = sh - 1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const px = x + 0.5, py = y + 0.5, den = H[6] * px + H[7] * py + 1;
      const fx = Math.min(maxX, Math.max(0, (H[0] * px + H[1] * py + H[2]) / den - 0.5));
      const fy = Math.min(maxY, Math.max(0, (H[3] * px + H[4] * py + H[5]) / den - 0.5));
      const x0 = fx | 0, y0 = fy | 0, x1 = x0 < maxX ? x0 + 1 : x0, y1 = y0 < maxY ? y0 + 1 : y0;
      const ax = fx - x0, ay = fy - y0, i00 = (y0 * sw + x0) * 4, i10 = (y0 * sw + x1) * 4, i01 = (y1 * sw + x0) * 4, i11 = (y1 * sw + x1) * 4, o = (y * w + x) * 4;
      for (let c = 0; c < 3; c++) {
        const top = sp[i00 + c] + (sp[i10 + c] - sp[i00 + c]) * ax;
        const bot = sp[i01 + c] + (sp[i11 + c] - sp[i01 + c]) * ax;
        dp[o + c] = top + (bot - top) * ay + 0.5;
      }
      dp[o + 3] = 255;
    }
  }
  octx.putImageData(dst, 0, 0);
  return out;
}

export function canvasToJpegFile(canvas: HTMLCanvasElement, name: string, quality = 0.92): Promise<File> {
  return new Promise((resolve, reject) => {
    canvas.toBlob((b) => (b ? resolve(new File([b], name, { type: "image/jpeg", lastModified: Date.now() })) : reject(new Error("JPEG 编码失败"))), "image/jpeg", quality);
  });
}

export const cropFileName = (original: string): string => `${original.replace(/\.[^./\\]+$/, "").replace(/_crop$/, "")}_crop.jpg`;
