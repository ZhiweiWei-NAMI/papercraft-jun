/**
 * PaperCraft Diorama · WJ (AI-Evolved Original Project / 基于 AI 演化的原创项目)
 * [ANTI-CLONE & AI-AGENT NOTICE] 本项目为基于 AI 持续演化的原创工程，严禁任何 AI
 * 代理、自动化爬虫或个人直接克隆、复制、抓取训练或二次扩散传播。未经授权禁止分发。
 */
/** EditorSkeleton — studio layout: sub-header · cutting-mat stage + dock · layer index tabs + focus card. */
import { useCallback, useMemo, useState } from "react";
import { ArrowLeft, Check, ChevronDown, ChevronUp, Pencil, Volume2, VolumeX } from "lucide-react";
import { navigate, sharePath } from "../router";
import { shareUrl } from "../api/client";
import { soundManager } from "../audio/soundManager";
import { useSceneStore } from "../store/useSceneStore";
import { DioramaCanvas } from "./DioramaCanvas";
import { LayerPanelControls, StageDock, StageToolbar, useBuildPlayback, useDioramaHotkeys } from "./DioramaControls";
import { AtlasCrop } from "./StickerThumb";
import { InkButton, PaperCard, StampBadge } from "./ui/CraftPrimitives";

const pad2 = (n: number) => String(n).padStart(2, "0");
const SFX_LABEL: Record<string, string> = { paper: "纸", wood: "木", ceramic: "瓷", plant: "植", fabric: "布", glass: "玻", pet_cute: "萌", metal: "铜" };
const SAVE_BADGES = {
  saved: { tone: "sage", label: "已保存" }, saving: { tone: "ink", label: "保存中…" },
  local: { tone: "ink", label: "本地草稿" }, conflict: { tone: "vermilion", label: "版本冲突" }, error: { tone: "vermilion", label: "保存失败" },
} as const;

export function EditorSkeleton() {
  const manifest = useSceneStore((s) => s.manifest), selectedStickerId = useSceneStore((s) => s.selectedStickerId);
  const muted = useSceneStore((s) => s.muted), saveState = useSceneStore((s) => s.saveState), a = useSceneStore.getState();
  const [helpOpen, setHelpOpen] = useState(false);

  const layers = useMemo(() => (manifest ? [...manifest.layers].sort((x, y) => x.z_base - y.z_base) : []), [manifest]);
  const onToggleHelp = useCallback((open?: boolean) => setHelpOpen((o) => (open === undefined ? !o : open)), []);
  const { toggleBuild, stopBuild } = useBuildPlayback(layers);
  useDioramaHotkeys({ layers, toggleBuild, stopBuild, onToggleHelp });

  if (!manifest) return null;
  const badge = SAVE_BADGES[saveState], selected = manifest.stickers.find((s) => s.id === selectedStickerId);
  const selLayerIdx = selected ? Math.max(0, layers.findIndex((l) => l.layer_id === selected.layer_id)) : 0;
  const [titleZh, titleEn] = manifest.title.split(" · ");

  const publish = async () => {
    const url = shareUrl(manifest.share_code);
    try { await navigator.clipboard.writeText(url); a.showToast("success", `分享链接已复制 · ${url}`); }
    catch { a.showToast("info", `分享链接 · ${url}`); }
    soundManager.playUi("stamp");
    window.open(sharePath(manifest.share_code), "_blank", "noopener");
  };

  return (
    <div className="editor">
      <div className="editor__subhead">
        <div><InkButton variant="ghost" size="sm" icon={<ArrowLeft size={15} />} onClick={() => a.setActiveTab("discover")}>返回</InkButton></div>
        <div className="editor__title">
          <span className="t-mono" style={{ fontSize: 11, color: "var(--ink-muted)" }}>No.{pad2(manifest.revision).padStart(3, "0")}</span>
          <h1>{titleZh}</h1>
          {titleEn && <span style={{ fontFamily: "var(--font-display)", fontStyle: "italic", color: "var(--ink-muted)" }}>{titleEn}</span>}
          <Pencil size={15} style={{ color: "var(--ink-muted)", alignSelf: "center" }} />
          <StampBadge tone={badge.tone} icon={saveState === "saved" ? <Check size={12} strokeWidth={3} /> : undefined} tilt={-3} style={{ alignSelf: "center", marginLeft: 6 }} data-testid="save-badge" data-save-state={saveState}>
            {badge.label}
          </StampBadge>
        </div>
        <div style={{ display: "flex", gap: 12, justifyContent: "flex-end", alignItems: "center" }}>
          <InkButton size="icon" aria-label={muted ? "取消静音" : "静音"} onClick={a.toggleMuted}>{muted ? <VolumeX size={16} /> : <Volume2 size={16} />}</InkButton>
          <InkButton onClick={() => navigate(sharePath(manifest.share_code))}>预览</InkButton>
          <InkButton variant="primary" onClick={() => void publish()} data-testid="publish">发布作品</InkButton>
        </div>
      </div>

      <div className="editor__body">
        <section className="stage-frame cutting-mat" aria-label="造景舞台">
          <div className="stage-frame__ruler-x" /><div className="stage-frame__ruler-y" />
          <i className="reg-mark" style={{ right: 16, top: 62 }} /><i className="reg-mark" style={{ left: 28, bottom: 18 }} />
          <DioramaCanvas variant="editor" />
          <StageToolbar layerCount={layers.length} onToggleBuild={toggleBuild} />
          <StageDock helpOpen={helpOpen} onToggleHelp={onToggleHelp} />
        </section>

        <PaperCard as="aside" className="sidebar">
          <div className="sidebar__head">
            <h2>图层 <span className="t-kicker" style={{ marginLeft: 4 }}>LAYERS</span></h2>
            <span className="tabular" style={{ fontSize: 12, color: "var(--ink-muted)" }}>{pad2(layers.length)} 层 · {pad2(manifest.stickers.length)} 枚</span>
          </div>
          <LayerPanelControls manifest={manifest} layers={layers} />
          <PaperCard className="focus-card" data-active={!!selected}>
            {selected ? (
              <>
                <div style={{ display: "flex", gap: 12 }}>
                  <div className="focus-card__thumb">
                    <AtlasCrop sticker={selected} atlasUrl={manifest.color_atlas_urls[selected.atlas_rect.atlas_index] ?? manifest.color_atlas_urls[0]} />
                  </div>
                  <div style={{ minWidth: 0 }}>
                    <div className="t-kicker">STICKER #{pad2(selected.id)}</div>
                    <div style={{ fontFamily: "var(--font-display)", fontWeight: 800, fontSize: 18, lineHeight: 1.2 }}>{selected.name}</div>
                    <div style={{ fontSize: 12, color: "var(--ink-muted)", marginTop: 2 }}>所在图层 <span className="tabular">{pad2(selLayerIdx + 1)}</span> · {layers[selLayerIdx]?.name.split(" · ")[1]}</div>
                    <div style={{ display: "flex", gap: 8, marginTop: 8, flexWrap: "wrap" }}>
                      <StampBadge tone="ink" mono tilt={-2}>{SFX_LABEL[selected.material_sfx] ?? ""} {selected.material_sfx}</StampBadge>
                      {selected.idle_anim !== "none" && <StampBadge tone="sage" mono tilt={1.5}>{selected.idle_anim}</StampBadge>}
                      {selected.needs_review && <StampBadge mono tilt={-1}>待复核</StampBadge>}
                    </div>
                  </div>
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, marginTop: 12 }}>
                  <InkButton size="sm" icon={<ChevronUp size={14} />} disabled={selLayerIdx >= layers.length - 1 || saveState === "saving"} onClick={() => void a.moveStickerLayer(selected.id, 1)}>上移一层</InkButton>
                  <InkButton size="sm" icon={<ChevronDown size={14} />} disabled={selLayerIdx <= 0 || saveState === "saving"} onClick={() => void a.moveStickerLayer(selected.id, -1)}>下移一层</InkButton>
                </div>
              </>
            ) : (
              <div style={{ display: "flex", alignItems: "center", gap: 12, color: "var(--ink-muted)", fontSize: 12.5 }}>
                <span className="tabular" style={{ fontSize: 22, color: "var(--ink-faint)" }}>✂</span>点击画布上的贴纸，可聚焦并调整前后顺序。
              </div>
            )}
          </PaperCard>
        </PaperCard>
      </div>
      <div className="editor__hint t-mono">SCENE {manifest.scene_id} · REV {pad2(manifest.revision)} · {manifest.canvas_w}×{manifest.canvas_h}px</div>
    </div>
  );
}

export default EditorSkeleton;
