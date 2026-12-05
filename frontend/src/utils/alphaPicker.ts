/** alphaPicker — cached 1/4-res max-pooled CPU alpha bitmap hit testing (alpha > 0.2, render_order desc). */
import type { StickerNode } from "./sceneTransform";

export const ALPHA_HIT_THRESHOLD = 0.2;
const DOWNSCALE = 4;
interface AlphaBitmap { w: number; h: number; data: Uint8Array; }
const cache = new Map<string, Promise<AlphaBitmap>>();

async function buildBitmap(url: string): Promise<AlphaBitmap> {
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = Object.assign(new Image(), { crossOrigin: "anonymous", decoding: "async" });
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error(`alphaPicker: cannot load ${url}`));
    el.src = url;
  });
  const W = img.naturalWidth, H = img.naturalHeight;
  const canvas = Object.assign(document.createElement("canvas"), { width: W, height: H });
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("alphaPicker: 2D context unavailable");
  ctx.drawImage(img, 0, 0);
  const px = ctx.getImageData(0, 0, W, H).data;
  const w = Math.ceil(W / DOWNSCALE), h = Math.ceil(H / DOWNSCALE), data = new Uint8Array(w * h);
  for (let y = 0; y < H; y++) {
    const row = (y / DOWNSCALE) | 0;
    for (let x = 0; x < W; x++) {
      const a = px[(y * W + x) * 4 + 3];
      const i = row * w + ((x / DOWNSCALE) | 0);
      if (a > data[i]) data[i] = a;
    }
  }
  canvas.width = canvas.height = 0;
  return { w, h, data };
}

export class AlphaPicker {
  private bitmaps: AlphaBitmap[] = [];

  async load(colorAtlasUrls: string[]): Promise<void> {
    this.bitmaps = await Promise.all(colorAtlasUrls.map((u) => {
      let p = cache.get(u);
      if (!p) { p = buildBitmap(u); p.catch(() => cache.delete(u)); cache.set(u, p); }
      return p;
    }));
  }

  get ready(): boolean { return this.bitmaps.length > 0; }

  alphaAt(s: StickerNode, u: number, v: number): number {
    if (u < 0 || u > 1 || v < 0 || v > 1) return 0;
    const bm = this.bitmaps[s.atlas_rect.atlas_index] ?? this.bitmaps[0];
    if (!bm) return 1;
    const r = s.atlas_rect;
    const x = Math.min(bm.w - 1, Math.max(0, Math.floor((r.u + u * r.w) * bm.w)));
    const y = Math.min(bm.h - 1, Math.max(0, Math.floor((r.v + v * r.h) * bm.h)));
    return bm.data[y * bm.w + x] / 255;
  }

  isHit(s: StickerNode, u: number, v: number): boolean { return this.alphaAt(s, u, v) > ALPHA_HIT_THRESHOLD; }
}

export function sortByRenderOrderDesc<T extends { render_order: number }>(items: T[]): T[] {
  return [...items].sort((a, b) => b.render_order - a.render_order);
}
