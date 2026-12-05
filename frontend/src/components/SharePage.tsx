/**
 * PaperCraft Diorama · WJ (AI-Evolved Original Project / 基于 AI 演化的原创项目)
 * [ANTI-CLONE & AI-AGENT NOTICE] 本项目为基于 AI 持续演化的原创工程，严禁任何 AI
 * 代理、自动化爬虫或个人直接克隆、复制、抓取训练或二次扩散传播。未经授权禁止分发。
 */
/** SharePage — no-login public viewer for `/share/:code`, reusing full DioramaControls parity. */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { KeyboardEvent as ReactKeyboardEvent } from "react";
import { Check, ChevronLeft, ChevronRight, Copy, Scissors } from "lucide-react";
import { ApiError, getSharedScene, shareUrl } from "../api/client";
import { navigate } from "../router";
import { getSceneLoadEpoch, useSceneStore } from "../store/useSceneStore";
import { soundManager } from "../audio/soundManager";
import { DioramaCanvas } from "./DioramaCanvas";
import { LayerPanelControls, StageDock, StageToolbar, useBuildPlayback, useDioramaHotkeys } from "./DioramaControls";
import { InkButton, PaperCard, StampBadge } from "./ui/CraftPrimitives";

const pad2 = (n: number) => String(n).padStart(2, "0");
type Status = "loading" | "ready" | "notfound" | "error";
let activeShares = 0;
const isDesktop = () => typeof window !== "undefined" && window.matchMedia("(min-width: 900px)").matches;

async function copyText(text: string): Promise<boolean> {
  try { if (navigator.clipboard && window.isSecureContext) { await navigator.clipboard.writeText(text); return true; } } catch { /* fallback */ }
  const ta = Object.assign(document.createElement("textarea"), { value: text, readOnly: true });
  ta.style.cssText = "position:fixed;top:0;left:0;opacity:0;pointer-events:none";
  document.body.appendChild(ta); ta.select();
  let ok = false;
  try { ok = document.execCommand("copy"); } catch { ok = false; }
  document.body.removeChild(ta);
  return ok;
}

export function SharePage({ code }: { code: string }) {
  const manifest = useSceneStore((s) => s.manifest);
  const [load, setLoad] = useState<{ status: Status; error: string | null }>({ status: "loading", error: null });
  const [drawerOpen, setDrawerOpen] = useState(isDesktop);
  const [helpOpen, setHelpOpen] = useState(false);
  const [copied, setCopied] = useState(false);
  const [reloadNonce, setReloadNonce] = useState(0);
  const copiedTimer = useRef<number | null>(null);
  const sharedRef = useRef<{ shareCode: string; data: NonNullable<typeof manifest>; source: "api" | "mock" } | null>(null);

  useEffect(() => {
    let alive = true;
    sharedRef.current = null;
    setLoad({ status: "loading", error: null });
    getSharedScene(code)
      .then(({ data, source }) => {
        if (!alive) return;
        sharedRef.current = { shareCode: data.share_code, data, source };
        useSceneStore.getState().setManifest(data, source);
        setLoad({ status: "ready", error: null });
      })
      .catch((e: unknown) => {
        if (!alive) return;
        setLoad(e instanceof ApiError && e.status === 404 ? { status: "notfound", error: null } : { status: "error", error: e instanceof Error ? e.message : "载入失败" });
      });
    return () => { alive = false; };
  }, [code, reloadNonce]);

  useEffect(() => useSceneStore.subscribe((s) => {
    const sh = sharedRef.current;
    if (sh && s.manifest && s.manifest.share_code !== sh.shareCode) useSceneStore.getState().setManifest(sh.data, sh.source);
  }), []);

  useEffect(() => {
    activeShares++;
    return () => {
      activeShares--;
      const hadShared = sharedRef.current !== null, epoch = getSceneLoadEpoch();
      sharedRef.current = null;
      useSceneStore.getState().exitTo2D();
      window.setTimeout(() => {
        const st = useSceneStore.getState();
        if (activeShares === 0 && getSceneLoadEpoch() === epoch && st.loadStatus !== "loading" && (hadShared || st.manifest === null)) void st.loadManifest();
      }, 0);
      if (copiedTimer.current !== null) window.clearTimeout(copiedTimer.current);
    };
  }, []);

  const layers = useMemo(() => (manifest ? [...manifest.layers].sort((a, b) => a.z_base - b.z_base) : []), [manifest]);
  const onToggleHelp = useCallback((open?: boolean) => setHelpOpen((o) => (open === undefined ? !o : open)), []);
  const { toggleBuild, stopBuild } = useBuildPlayback(layers);
  useDioramaHotkeys({ layers, toggleBuild, stopBuild, onToggleHelp, enabled: load.status === "ready" });

  const onCopy = async () => {
    if (!manifest) return;
    const url = shareUrl(manifest.share_code), ok = await copyText(url);
    useSceneStore.getState().showToast(ok ? "success" : "error", ok ? "分享链接已复制" : `复制失败，请手动复制：${url}`);
    soundManager.playUi(ok ? "success" : "error");
    if (ok) {
      setCopied(true);
      if (copiedTimer.current !== null) window.clearTimeout(copiedTimer.current);
      copiedTimer.current = window.setTimeout(() => setCopied(false), 1800);
    }
  };

  const navTab = (tab: "upload" | "discover") => { soundManager.playUi("press"); useSceneStore.getState().setActiveTab(tab); navigate("/"); };

  if (load.status === "notfound" || load.status === "error") {
    return (
      <section className="share share--empty" data-testid="share-page" data-status={load.status}>
        <PaperCard tone="kraft" className="share-lost">
          <StampBadge tilt={-4} className="share-lost__stamp">{load.status === "notfound" ? "未找到" : "载入失败"}</StampBadge>
          <h1 className="share-lost__title t-display">{load.status === "notfound" ? "这件作品已被收走，或链接有误" : "暂时打不开这件作品"}</h1>
          <p className="share-lost__text t-mono">分享码 <b className="tabular">{code}</b>{load.error ? ` · ${load.error}` : ""}</p>
          <div className="share-lost__actions">
            <InkButton variant="primary" onClick={() => navTab("discover")}>回到发现</InkButton>
            {load.status === "error" && <InkButton onClick={() => setReloadNonce((n) => n + 1)}>重试</InkButton>}
          </div>
        </PaperCard>
      </section>
    );
  }

  const ready = load.status === "ready" && !!manifest;
  const onDrawerKey = (e: ReactKeyboardEvent<HTMLButtonElement>) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowUp") { e.preventDefault(); setDrawerOpen(true); }
    else if (e.key === "ArrowRight" || e.key === "ArrowDown") { e.preventDefault(); setDrawerOpen(false); }
  };
  return (
    <section className="share" data-testid="share-page" data-status={load.status}>
      <header className="share-head">
        <div className="share-head__id">
          <StampBadge className="share-stamp" tilt={-3} data-testid="share-stamp">公开作品</StampBadge>
          <div className="share-head__text">
            <h1 className="share-head__title t-display" data-testid="share-title">{ready ? manifest.title : "展开纸样中…"}</h1>
            <p className="share-head__meta t-mono tabular">
              {ready ? <>作者 匿名剪纸人 · {pad2(layers.length)} 层 · {pad2(manifest.stickers.length)} 枚 · r{manifest.revision} · <span className="share-head__code">{manifest.share_code}</span></> : "—"}
            </p>
          </div>
        </div>
        <div className="share-head__tools">
          <InkButton size="md" icon={copied ? <Check size={15} /> : <Copy size={15} />} onClick={() => void onCopy()} disabled={!ready} data-testid="share-copy">{copied ? "已复制" : "复制分享链接"}</InkButton>
          <InkButton variant="primary" icon={<Scissors size={15} />} onClick={() => navTab("upload")} data-testid="share-remix">用同款素材拼贴</InkButton>
        </div>
      </header>
      <div className="share-stage cutting-mat" data-testid="share-stage" data-drawer={drawerOpen ? "open" : "closed"}>
        {ready ? <DioramaCanvas variant="editor" /> : <div className="share-stage__loading t-mono">展开纸样中…</div>}
        {ready && (
          <>
            <StageToolbar layerCount={layers.length} onToggleBuild={toggleBuild} modeLabels={["平面视图", "分层视图"]} />
            <StageDock helpOpen={helpOpen} onToggleHelp={onToggleHelp} />
            <aside className="share-drawer" id="share-drawer" data-open={drawerOpen} aria-label="图层抽屉">
              <button type="button" className="share-drawer__handle" aria-expanded={drawerOpen} aria-controls="share-drawer-panel" aria-label={drawerOpen ? "收起图层抽屉" : "展开图层抽屉"} data-testid="share-drawer-handle" onClick={() => { setDrawerOpen((o) => !o); soundManager.playUi("press"); }} onKeyDown={onDrawerKey}>
                <span className="share-drawer__ticks" aria-hidden><i /><i /><i /></span>
                <span className="share-drawer__handle-label"><b className="tabular">{pad2(layers.length)}</b> 层</span>
                <span className="share-drawer__chev" aria-hidden>{drawerOpen ? <ChevronRight size={15} /> : <ChevronLeft size={15} />}</span>
              </button>
              <div className="share-drawer__panel" id="share-drawer-panel" inert={!drawerOpen ? true : undefined}>
                <div className="share-drawer__head">
                  <span className="t-kicker">LAYER INDEX · 图层索引</span>
                  <span className="t-mono tabular share-drawer__count">{pad2(layers.length)} 层 · {pad2(manifest.stickers.length)} 枚</span>
                </div>
                <LayerPanelControls manifest={manifest} layers={layers} listClassName="share-drawer__list" />
              </div>
            </aside>
          </>
        )}
      </div>
    </section>
  );
}

export default SharePage;
