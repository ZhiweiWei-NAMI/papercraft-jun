/** Atlas-crop thumbnails & flat scene composites (pure CSS backgrounds, no WebGL). */
import { useLayoutEffect, useRef, useState } from "react";
import type { CSSProperties } from "react";
import { assetUrl } from "../api/client";
import { atlasRectToCssBackground, stickerCssBox } from "../utils/sceneTransform";
import type { SceneManifest, StickerNode } from "../utils/sceneTransform";

export const AtlasCrop = ({ sticker, atlasUrl, style, className }: { sticker: StickerNode; atlasUrl: string; style?: CSSProperties; className?: string }) => (
  <span className={`atlas-crop ${className ?? ""}`} style={{ backgroundImage: `url(${assetUrl(atlasUrl)})`, ...atlasRectToCssBackground(sticker.atlas_rect), ...style }} />
);

export function StickerFan({ stickers, manifest, max = 3 }: { stickers: StickerNode[]; manifest: SceneManifest; max?: number }) {
  const picks = [...stickers].sort((a, b) => b.transform.scale - a.transform.scale).slice(0, max);
  return <>{picks.map((s, i) => (
    <AtlasCrop key={s.id} sticker={s} atlasUrl={manifest.color_atlas_urls[s.atlas_rect.atlas_index] ?? manifest.color_atlas_urls[0]}
      style={{ position: "absolute", width: picks.length === 1 ? "100%" : "70%", height: picks.length === 1 ? "100%" : "92%", left: picks.length === 1 ? 0 : `${(i * 30) / Math.max(1, picks.length - 1)}%`, top: "4%", transform: `rotate(${(i - 1) * 6}deg)` }} />
  ))}</>;
}

export function SceneComposite({ manifest }: { manifest: SceneManifest }) {
  const ref = useRef<HTMLDivElement>(null), [k, setK] = useState(0);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setK(Math.min(e.contentRect.width / manifest.canvas_w, e.contentRect.height / manifest.canvas_h)));
    ro.observe(el);
    return () => ro.disconnect();
  }, [manifest.canvas_w, manifest.canvas_h]);
  const zOf = (s: StickerNode) => manifest.layers.find((l) => l.layer_id === s.layer_id)?.z_base ?? 0;
  const sorted = [...manifest.stickers].sort((a, b) => zOf(a) - zOf(b) || a.render_order - b.render_order);
  return (
    <div ref={ref} style={{ position: "absolute", inset: "6%" }}>
      <div style={{ position: "absolute", left: "50%", top: "50%", width: manifest.canvas_w, height: manifest.canvas_h, transform: `translate(-50%, -50%) scale(${k})` }}>
        {sorted.map((s) => {
          const b = stickerCssBox(s);
          return <AtlasCrop key={s.id} sticker={s} atlasUrl={manifest.color_atlas_urls[s.atlas_rect.atlas_index] ?? manifest.color_atlas_urls[0]}
            style={{ position: "absolute", left: b.left, top: b.top, width: b.width, height: b.height, rotate: `${b.rotateDeg}deg` }} />;
        })}
      </div>
    </div>
  );
}
