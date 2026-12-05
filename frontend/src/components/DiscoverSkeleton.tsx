/** DiscoverSkeleton — zine cover hero (live diorama w/ parallax) + die-cut filter strip + asymmetric specimen grid. */
import { useEffect, useState } from "react";
import type { CSSProperties } from "react";
import { ArrowRight, Heart } from "lucide-react";
import { useSceneStore } from "../store/useSceneStore";
import { DioramaCanvas } from "./DioramaCanvas";
import { assetUrl, listScenes } from "../api/client";
import type { SceneSummary } from "../api/client";
import { navigate, sharePath } from "../router";
import { soundManager } from "../audio/soundManager";
import { AtlasCrop, SceneComposite } from "./StickerThumb";
import { InkButton, PaperCard, StampBadge } from "./ui/CraftPrimitives";
import type { SceneManifest } from "../utils/sceneTransform";

const FILTERS = [["all", "全部", 128], ["home", "温馨小屋", 32], ["shop", "街角小店", 27], ["garden", "花园日记", 41], ["desk", "桌面角落", 28]] as const;
const MAT = "linear-gradient(var(--mat-grid) 1px, transparent 1px) 0 0 / 16px 16px, linear-gradient(90deg, var(--mat-grid) 1px, transparent 1px) 0 0 / 16px 16px";
type Piece = { id: number; x: number; y: number; w: number; r?: number };
const SPECIMENS = [
  { no: "002", title: "窗边阅读时光", by: "晴天书匣", likes: 521, area: "1 / 8 / 3 / 13", tilt: 0.6, plate: `${MAT}, var(--kraft-tray)`, pieces: [{ id: 3, x: 6, y: 4, w: 44 }, { id: 10, x: 44, y: 34, w: 40 }, { id: 11, x: 58, y: 22, w: 18, r: -6 }, { id: 15, x: 76, y: 18, w: 30, r: 4 }] },
  { no: "003", title: "猫店长的早班", by: "橘子汽水", likes: 913, area: "3 / 8 / 6 / 13", tilt: -0.5, plate: "var(--ink-primary)", pieces: [{ id: 16, x: 4, y: 20, w: 36, r: -3 }, { id: 14, x: 30, y: 12, w: 46 }, { id: 12, x: 66, y: 50, w: 30, r: 7 }, { id: 13, x: 68, y: 10, w: 28, r: -8 }] },
  { no: "004", title: "雨天面包店", by: "面包酱", likes: 732, area: "4 / 1 / 6 / 5", tilt: -0.8, plate: `${MAT}, var(--paper-card)`, pieces: [{ id: 8, x: 8, y: 10, w: 44, r: -2 }, { id: 12, x: 50, y: 40, w: 42, r: 4 }, { id: 5, x: 46, y: 0, w: 46 }] },
  { no: "005", title: "阳台小花园", by: "植物小栈", likes: 489, area: "4 / 5 / 6 / 8", tilt: 0.9, plate: "#E3E8DF", pieces: [{ id: 15, x: 2, y: 6, w: 62, r: -3 }, { id: 9, x: 52, y: 30, w: 48, r: 5 }] },
] as const;

function Collage({ manifest, pieces }: { manifest: SceneManifest; pieces: readonly Piece[] }) {
  return <>{pieces.map((p, i) => {
    const st = manifest.stickers.find((s) => s.id === p.id);
    return st ? (
      <AtlasCrop key={`${p.id}-${i}`} sticker={st} atlasUrl={manifest.color_atlas_urls[st.atlas_rect.atlas_index] ?? manifest.color_atlas_urls[0]} className="collage-piece"
        style={{ left: `${p.x}%`, top: `${p.y}%`, width: `${p.w}%`, height: "auto", aspectRatio: "1 / 1", rotate: `${p.r ?? 0}deg`, "--dy": `${-4 - i * 3}px`, transitionDelay: `${i * 45}ms` } as CSSProperties} />
    ) : null;
  })}</>;
}

const SceneArt = ({ summary }: { summary: SceneSummary }) =>
  summary.thumbnail_url
    ? <img src={assetUrl(summary.thumbnail_url)} alt={summary.title} style={{ position: "absolute", inset: 0, width: "100%", height: "100%", objectFit: "contain" }} />
    : <span className="t-display" style={{ position: "absolute", inset: 0, display: "grid", placeItems: "center", fontSize: 54, color: "var(--ink-muted)" }}>{summary.title.trim().charAt(0) || "纸"}</span>;

export function DiscoverSkeleton() {
  const manifest = useSceneStore((s) => s.manifest), { setActiveTab, loadManifest } = useSceneStore.getState();
  const [filter, setFilter] = useState("all"), [live, setLive] = useState<SceneSummary[]>([]);

  useEffect(() => {
    let alive = true;
    listScenes().then((r) => alive && setLive(r.source === "api" ? r.data.scenes : [])).catch(() => alive && setLive([]));
    return () => { alive = false; };
  }, []);

  if (!manifest) return null;
  const featured = live[0], featuredIsCurrent = !featured || featured.scene_id === manifest.scene_id;
  const openInEditor = async (sceneId?: string) => { soundManager.playUi("press"); if (sceneId && sceneId !== manifest.scene_id) await loadManifest(sceneId); setActiveTab("editor"); };
  const openShare = (code: string) => { soundManager.playUi("press"); navigate(sharePath(code)); };

  return (
    <div className="discover">
      <PaperCard as="section" className="hero">
        <div className="hero__spine">第壹號 · PAPERCRAFT ZINE · 冬</div>
        <div className="hero__copy">
          <span className="t-kicker">VOL.01 — 纸艺造景志 / DIORAMA STUDIO</span>
          <h1>把小小贴纸，<br />变成<em>立体</em>小世界</h1>
          <p style={{ margin: 0, maxWidth: 380, color: "var(--ink-muted)", fontSize: 15 }}>拍下素材页与完成示意图，我们把每一枚贴纸剪下、分层、立起来 —— 像翻开一本会动的立体书。</p>
          <div style={{ display: "flex", gap: 14, marginTop: 6 }}>
            <InkButton variant="primary" size="lg" onClick={() => setActiveTab("upload")}>开始造景</InkButton>
            <InkButton size="lg" onClick={() => void openInEditor()}>打开示例作品</InkButton>
          </div>
          <div className="t-mono" style={{ display: "flex", gap: 18, fontSize: 11, color: "var(--ink-muted)", marginTop: 8 }}>
            <span>{String(manifest.stickers.length).padStart(2, "0")} STICKERS</span>
            <span>{String(manifest.layers.length).padStart(2, "0")} LAYERS</span>
            <span>{manifest.canvas_w}×{manifest.canvas_h}</span>
          </div>
        </div>
        <div className="hero__stage cutting-mat">
          <StampBadge className="hero__stamp" tilt={6}>可以展开的小世界</StampBadge>
          <DioramaCanvas variant="hero" />
        </div>
      </PaperCard>
      <section style={{ display: "flex", flexDirection: "column", gap: 18 }}>
        <div style={{ display: "flex", alignItems: "baseline", justifyContent: "space-between" }}>
          <h2 className="t-display" style={{ margin: 0, fontSize: 28 }}>逛逛大家的小世界 <span className="t-kicker">SPECIMENS</span></h2>
          <InkButton variant="ghost" size="sm">查看全部 <ArrowRight size={14} /></InkButton>
        </div>
        <div className="filter-strip" role="tablist">
          {FILTERS.map(([key, label, count]) => (
            <button key={key} role="tab" aria-selected={filter === key} className="filter-strip__tab" onClick={() => setFilter(key)}>
              {label}<span className="filter-strip__count tabular">{count}</span>
            </button>
          ))}
        </div>
        <div className="specimen-grid">
          <PaperCard as="article" lift className="specimen" style={{ gridArea: "1 / 1 / 4 / 8", ["--tilt" as string]: "-0.4deg" }} onClick={() => void openInEditor(featured?.scene_id)} data-testid="discover-featured">
            <div className="specimen__plate cutting-mat">
              {featuredIsCurrent ? <SceneComposite manifest={manifest} /> : <SceneArt summary={featured} />}
              <StampBadge mono tone="ink" tilt={-4} style={{ position: "absolute", left: 16, top: 14 }}>FEATURED · 本期封面</StampBadge>
            </div>
            <div className="specimen__label">
              <span className="specimen__no tabular">No.001</span>
              <div>
                <div className="specimen__title" style={{ fontSize: 20 }}>{(featuredIsCurrent ? manifest.title : featured.title).split(" · ")[0]}</div>
                <div className="specimen__by">
                  小鹿的纸世界 · {featuredIsCurrent ? manifest.layers.length : featured.layer_count} 层立体 ·{" "}
                  <button type="button" className="t-mono" style={{ all: "unset", cursor: "pointer", textDecoration: "underline" }} onClick={(e) => { e.stopPropagation(); openShare(featured?.share_code ?? manifest.share_code); }}>分享页</button>
                </div>
              </div>
              <span className="specimen__likes tabular"><Heart size={14} /> 684</span>
            </div>
          </PaperCard>
          {SPECIMENS.map((sp, i) => {
            const liveScene = live.length > 1 ? live[i + 1] : undefined;
            if (live.length > 1 && !liveScene) return null;
            return (
              <PaperCard key={sp.no} as="article" lift className="specimen" style={{ gridArea: sp.area, ["--tilt" as string]: `${sp.tilt}deg`, cursor: "pointer" }} onClick={() => openShare(liveScene?.share_code ?? manifest.share_code)} data-testid={`discover-card-${sp.no}`}>
                <div className="specimen__plate" style={{ background: sp.plate }}>{liveScene ? <SceneArt summary={liveScene} /> : <Collage manifest={manifest} pieces={sp.pieces} />}</div>
                <div className="specimen__label">
                  <span className="specimen__no tabular">No.{sp.no}</span>
                  <div>
                    <div className="specimen__title">{liveScene ? liveScene.title.split(" · ")[0] : sp.title}</div>
                    <div className="specimen__by">{liveScene ? `${liveScene.layer_count} 层 · ${liveScene.sticker_count} 枚` : sp.by}</div>
                  </div>
                  <span className="specimen__likes tabular"><Heart size={14} /> {sp.likes}</span>
                </div>
              </PaperCard>
            );
          })}
        </div>
      </section>
    </div>
  );
}

export default DiscoverSkeleton;
