/** fastImagePrep — client-side pre-shrink (≤1600 px JPEG q0.88) + instant ≤256 px local pre-QC. */
import type { UploadQualityReport } from "../api/client";

export const FAST_MAX_SIDE = 1600;
export const FAST_MAX_BYTES = 1.2 * 1024 * 1024;
export const FAST_JPEG_QUALITY = 0.88;
export const LOCAL_QC_SIDE = 256;
const MIN_REAL_SIDE = 600;

export const needsPreShrink = (w: number, h: number, bytes: number): boolean => Math.max(w, h) > FAST_MAX_SIDE || bytes > FAST_MAX_BYTES;

export async function prepareForUpload(file: File): Promise<File> {
  if (typeof createImageBitmap !== "function") return file;
  let bmp: ImageBitmap | null = null;
  try {
    bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
    const w = bmp.width, h = bmp.height;
    if (!needsPreShrink(w, h, file.size)) return file;
    const k = Math.min(1, FAST_MAX_SIDE / Math.max(w, h));
    const canvas = Object.assign(document.createElement("canvas"), { width: Math.max(1, Math.round(w * k)), height: Math.max(1, Math.round(h * k)) });
    const ctx = canvas.getContext("2d");
    if (!ctx) return file;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(bmp, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/jpeg", FAST_JPEG_QUALITY));
    canvas.width = canvas.height = 0;
    if (!blob || (k === 1 && blob.size >= file.size)) return file;
    return new File([blob], `${file.name.replace(/\.[^./\\]+$/, "")}.jpg`, { type: "image/jpeg", lastModified: file.lastModified });
  } catch { return file; }
  finally { bmp?.close(); }
}

function entityQuad(rgb: Uint8ClampedArray, w: number, h: number): number[][] | null {
  const ring = Math.max(2, Math.round(Math.min(w, h) * 0.04));
  const rs: number[] = [], gs: number[] = [], bs: number[] = [];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (x < ring || y < ring || x >= w - ring || y >= h - ring) {
        const i = (y * w + x) * 4;
        rs.push(rgb[i]); gs.push(rgb[i + 1]); bs.push(rgb[i + 2]);
      }
    }
  }
  const med = (a: number[]) => a.sort((p, q) => p - q)[a.length >> 1];
  const br = med(rs), bg = med(gs), bb = med(bs);
  const colCount = new Uint16Array(w), rowCount = new Uint16Array(h);
  let total = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4, dr = rgb[i] - br, dg = rgb[i + 1] - bg, db = rgb[i + 2] - bb;
      if (dr * dr + dg * dg + db * db > 36 * 36) { colCount[x]++; rowCount[y]++; total++; }
    }
  }
  if (total < w * h * 0.04) return null;
  const minCol = Math.max(2, Math.round(h * 0.015)), minRow = Math.max(2, Math.round(w * 0.015));
  let x0 = 0, x1 = w - 1, y0 = 0, y1 = h - 1;
  while (x0 < w && colCount[x0] < minCol) x0++;
  while (x1 > x0 && colCount[x1] < minCol) x1--;
  while (y0 < h && rowCount[y0] < minRow) y0++;
  while (y1 > y0 && rowCount[y1] < minRow) y1--;
  const area = ((x1 - x0 + 1) / w) * ((y1 - y0 + 1) / h);
  if (area < 0.1 || area > 0.985) return null;
  const nx0 = x0 / w, nx1 = (x1 + 1) / w, ny0 = y0 / h, ny1 = (y1 + 1) / h;
  return [[nx0, ny0], [nx1, ny0], [nx1, ny1], [nx0, ny1]];
}

export async function runInstantLocalQc(file: File): Promise<UploadQualityReport | null> {
  if (typeof createImageBitmap !== "function") return null;
  let bmp: ImageBitmap | null = null;
  try {
    bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
    const W = bmp.width, H = bmp.height;
    if (W < 2 || H < 2) return null;
    const k = Math.min(1, LOCAL_QC_SIDE / Math.max(W, H)), w = Math.max(2, Math.round(W * k)), h = Math.max(2, Math.round(H * k));
    const canvas = Object.assign(document.createElement("canvas"), { width: w, height: h });
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return null;
    ctx.drawImage(bmp, 0, 0, w, h);
    const rgb = ctx.getImageData(0, 0, w, h).data;
    canvas.width = canvas.height = 0;

    const n = w * h, gray = new Float32Array(n);
    let sum = 0, sum2 = 0, glare = 0;
    for (let i = 0, p = 0; i < n; i++, p += 4) {
      const r = rgb[p], g = rgb[p + 1], b = rgb[p + 2], v = Math.max(r, g, b), mn = Math.min(r, g, b);
      if (v > 245 && (v === 0 ? 0 : ((v - mn) / v) * 255) < 20) glare++;
      const y = 0.299 * r + 0.587 * g + 0.114 * b;
      gray[i] = y; sum += y; sum2 += y * y;
    }
    const mean = sum / n, std = Math.sqrt(Math.max(0, sum2 / n - mean * mean));
    let lsum = 0, lsum2 = 0, cnt = 0;
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const i = y * w + x, l = 4 * gray[i] - gray[i - 1] - gray[i + 1] - gray[i - w] - gray[i + w];
        lsum += l; lsum2 += l * l; cnt++;
      }
    }
    const lmean = cnt ? lsum / cnt : 0, lvar = cnt ? lsum2 / cnt - lmean * lmean : 0;
    const blur = mean > 1 ? lvar / (mean * mean) : 0, glareRatio = glare / n, blank = std < 4;
    const quad = blank ? null : entityQuad(rgb, w, h);
    const reasons: string[] = [];
    if (blank) reasons.push("画面几乎是纯色，像是空白或镜头被遮挡");
    if (Math.min(W, H) < MIN_REAL_SIDE) reasons.push(`分辨率偏低（${W}×${H}）`);
    if (glareRatio > 0.12) reasons.push(`反光面积较大（${(glareRatio * 100).toFixed(1)}%）`);
    return { passed: !blank && Math.min(W, H) >= MIN_REAL_SIDE, width: W, height: H, blur_score: blur, glare_ratio: glareRatio, quad_valid: quad !== null, reasons, detected_quad_norm: quad, auto_cropped: false };
  } catch { return null; }
  finally { bmp?.close(); }
}
