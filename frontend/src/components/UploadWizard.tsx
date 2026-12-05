/**
 * PaperCraft Diorama · WJ (AI-Evolved Original Project / 基于 AI 演化的原创项目)
 * [ANTI-CLONE & AI-AGENT NOTICE] 本项目为基于 AI 持续演化的原创工程，严禁任何 AI
 * 代理、自动化爬虫或个人直接克隆、复制、抓取训练或二次扩散传播。未经授权禁止分发。
 */
/**
 * UploadWizard — 3-step capture flow in kraft specimen trays with an analog viewfinder.
 * Live backend: single createJob → parallel uploadFile (QC + auto-crop) → startJob → SSE/poll → editor.
 * Offline / VITE_API_MODE=mock: 演示模式 simulation with deterministic fake QC, demo boxes, and mock manifest.
 */
import { useEffect, useRef, useState } from "react";
import type { ChangeEvent, DragEvent, ReactNode } from "react";
import { ArrowLeft, ArrowRight, Camera, Crop, ImagePlus, RefreshCw, RotateCcw, ScanSearch, Scissors, Trash2 } from "lucide-react";
import {
  ApiError, MOCK_ONLY, assetUrl, createJob, deleteJobFile, deleteSheetObject, getScene, getSheetObjects,
  isOfflineError, loadMockManifest, segmentSheetPoint, startJob, subscribeJobEvents, uploadFile,
} from "../api/client";
import type { DetectedSheetObject, JobProgressEvent, SceneManifest, UploadQualityReport, UploadRole } from "../api/client";
import { useSceneStore } from "../store/useSceneStore";
import { soundManager } from "../audio/soundManager";
import { InkButton, PaperCard, StampBadge } from "./ui/CraftPrimitives";
import { PerspectiveCropModal } from "./PerspectiveCropModal";
import { ClosedBoundaryOverlay, SheetObjectsOverlay, normalizeQuad } from "./ViewfinderOverlays";
import { prepareForUpload, runInstantLocalQc } from "../utils/fastImagePrep";
import "../styles/upload-extras.css";

const MAX_SHEETS = 4, MIN_REAL_BYTES = 30 * 1024, DEMO_MS = 4200, HUD_MS = 3600;
const STAGES = [
  { key: "upload_qc", label: "质检校正", hint: "检查清晰度 · 反光 · 四边形" },
  { key: "flatten_cutout", label: "展平抠图", hint: "纸面展平 · 贴纸轮廓" },
  { key: "register", label: "配准定位", hint: "对齐示意图画布" },
  { key: "depth_evidence", label: "深度线索", hint: "估计前后遮挡" },
  { key: "layering", label: "图层推理", hint: "排出前后层次" },
  { key: "packing", label: "打包图集", hint: "色彩与 SDF 图集" },
] as const;
const ROLE_TAG: Record<UploadRole, string> = { sheet: "SHEET", reference: "REF", blank_card: "BLANK" };
const ROLE_LABEL: Record<UploadRole, string> = { sheet: "素材页", reference: "完成示意图", blank_card: "空白底图" };
const fmtBlur = (b: number) => (b < 1 ? (b * 1000).toFixed(1) : b.toFixed(1));
const pad2 = (n: number) => String(n).padStart(2, "0");
const isImageFile = (f: File) => f.type.startsWith("image/") || /\.(jpe?g|png|webp|heic|heif|avif|bmp)$/i.test(f.name);
const isNetOffline = (e: unknown) => e instanceof TypeError || (e instanceof ApiError && e.status === 0);
const errMsg = (e: unknown, fb: string) => (e instanceof Error ? e.message : fb);
const uid = () => `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;

type SlotStatus = "uploading" | "passed" | "failed" | "error";
type Phase = "collect" | "running" | "done" | "error";
interface Slot {
  id: string; role: UploadRole; file: File; url: string; localUrl: string; status: SlotStatus;
  fileId?: string; jobId?: string; objects?: { status: "loading" | "ready" | "error"; list: DetectedSheetObject[] };
  progress?: number; localQc?: UploadQualityReport; autoCropped?: boolean; fromCrop?: boolean;
  quality?: UploadQualityReport; error?: string; demo?: boolean;
}
interface RunState { phase: Phase; stage: string; fraction: number; message: string; error: string | null; note: string | null; }
const INIT_RUN: RunState = { phase: "collect", stage: "upload_qc", fraction: 0, message: "", error: null, note: null };

function hash32(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return h >>> 0;
}

async function fakeQc(file: File, url: string): Promise<UploadQualityReport> {
  const h = hash32(`${file.name}:${file.size}`);
  const sz = await new Promise<{ w: number; h: number }>((resolve) => {
    const img = new Image(), t = window.setTimeout(() => resolve({ w: 4032, h: 3024 }), 1500);
    img.onload = () => { window.clearTimeout(t); resolve({ w: img.naturalWidth, h: img.naturalHeight }); };
    img.onerror = () => { window.clearTimeout(t); resolve({ w: 4032, h: 3024 }); };
    img.src = url;
  });
  const tooSmall = file.size < MIN_REAL_BYTES;
  await new Promise((r) => window.setTimeout(r, 260 + (h % 340)));
  return {
    passed: !tooSmall, width: sz.w, height: sz.h, blur_score: 120 + (h % 3000) / 10, glare_ratio: ((h >>> 8) % 400) / 10000,
    quad_valid: !tooSmall, reasons: tooSmall ? [`文件过小（${(file.size / 1024).toFixed(1)} KB < 30 KB），疑似缩略图`] : [],
    auto_cropped: false, detected_quad_norm: [[0.03, 0.03], [0.97, 0.03], [0.97, 0.97], [0.03, 0.97]],
  };
}

function demoObjects(file: File): DetectedSheetObject[] {
  const h = hash32(`${file.name}:${file.size}:obj`);
  return [0, 1, 2, 3].map((i) => {
    const cx = 0.28 + (i % 2) * 0.44 + (((h >>> (i * 3)) % 7) - 3) * 0.006, cy = 0.28 + Math.floor(i / 2) * 0.44 + (((h >>> (i * 5)) % 7) - 3) * 0.006, w = 0.17, hh = 0.19;
    return {
      object_id: `demo-${i + 1}`, index: i + 1, bbox_norm: [cx - w, cy - hh, cx + w, cy + hh],
      polygon_norm: [[cx - w * 0.8, cy - hh], [cx + w * 0.8, cy - hh], [cx + w, cy - hh * 0.7], [cx + w, cy + hh * 0.7], [cx + w * 0.8, cy + hh], [cx - w * 0.8, cy + hh], [cx - w, cy + hh * 0.7], [cx - w, cy - hh * 0.7]],
      area_ratio: 4 * w * hh * 0.9, confidence: 0.9, source: "auto",
    };
  });
}

function syncText(slot: Slot): { text: string; pct: number | null } {
  const pct = slot.progress !== undefined && slot.progress < 100 ? slot.progress : null;
  if (!slot.localQc) return { text: slot.progress === undefined ? "上传质检中…" : slot.progress < 100 ? `上传 ${slot.progress}%` : "质检与自动裁切边界中…", pct };
  const head = slot.localQc.passed ? "本地瞬检通过" : "本地瞬检提示";
  return { text: slot.progress === undefined ? `${head} · 同步中…` : slot.progress < 100 ? `${head} · 同步中 ${slot.progress}%` : `${head} · 质检与自动裁切边界中…`, pct };
}

function seedQuadFor(slot: Slot): Array<[number, number]> | null {
  const full = [[0, 0], [1, 0], [1, 1], [0, 1]];
  for (const c of slot.autoCropped ? [slot.localQc?.detected_quad_norm] : [slot.quality?.detected_quad_norm, slot.localQc?.detected_quad_norm]) {
    const n = normalizeQuad(c);
    if (n && !n.every((p, i) => Math.abs(p[0] - full[i][0]) < 0.015 && Math.abs(p[1] - full[i][1]) < 0.015)) return n;
  }
  return null;
}

function QcGrid({ q, local }: { q: UploadQualityReport; local?: boolean }) {
  const pre = local ? "本地·" : "";
  return (
    <>
      <dl className={`upl-qc__grid ${local ? "upl-qc__grid--local " : ""}t-mono tabular`} data-testid={local ? "upl-local-qc" : undefined}>
        <dt>{pre}尺寸</dt><dd>{q.width}×{q.height}</dd>
        <dt>{pre}清晰度</dt><dd>{fmtBlur(q.blur_score)}</dd>
        <dt>{pre}反光</dt><dd>{(q.glare_ratio * 100).toFixed(1)}%</dd>
        <dt>{local ? "本地·边界" : "四边形"}</dt><dd data-ok={q.quad_valid}>{q.quad_valid ? (local ? "已框出" : "有效") : (local ? "未找到" : "无效")}</dd>
      </dl>
      {q.reasons && q.reasons.length > 0 && <ul className="upl-qc__reasons">{q.reasons.map((r, i) => <li key={i}>{r}</li>)}</ul>}
    </>
  );
}

function StepCard({ n, title, count, done, active, onOpen, dragProps, children }: {
  n: 1 | 2 | 3; title: string; count?: string; done?: boolean; active: boolean; onOpen: () => void; dragProps?: Record<string, unknown>; children: ReactNode;
}) {
  return (
    <PaperCard tone="kraft" className="upl-step" data-active={active} data-state={done ? "done" : "todo"} {...dragProps}>
      <button type="button" className="upl-step__head" onClick={onOpen} aria-expanded={active}>
        <StampBadge mono tone="ink" tilt={-3}>STEP 0{n} / 03</StampBadge>
        <span className="upl-step__title t-display">{title}</span>
        {count && <span className="upl-step__count t-mono tabular">{count}</span>}
        {done && n < 3 && <StampBadge tone="sage" tilt={2}>齐</StampBadge>}
      </button>
      <div className="upl-step__body" hidden={!active}>{children}</div>
    </PaperCard>
  );
}

function Tray({ no, role, slot, selected, emptyLabel, onSelect, onRetake, onPick, onCrop, onDelete, onObjects }: {
  no: number; role: UploadRole; slot: Slot | undefined; selected: boolean; emptyLabel: string;
  onSelect: () => void; onRetake: () => void; onPick: () => void; onCrop: () => void; onDelete: () => void; onObjects?: () => void;
}) {
  if (!slot) {
    return (
      <button type="button" className="upl-tray upl-tray--empty" onClick={onPick} data-testid={`upl-tray-empty-${role}-${no}`}>
        <span className="upl-tray__no tabular">{pad2(no)}</span>
        <span className="upl-tray__plus"><ImagePlus size={20} strokeWidth={1.6} /></span>
        <span className="upl-tray__empty-label">{emptyLabel}</span>
      </button>
    );
  }
  const bad = slot.status === "failed" || slot.status === "error", objCount = slot.objects?.status === "ready" ? slot.objects.list.length : null;
  const sync = syncText(slot);
  return (
    <div className="upl-tray" data-selected={selected} data-status={slot.status} data-testid={`upl-tray-${slot.role}-${no}`}>
      <span className="upl-tray__no tabular">{pad2(no)}</span>
      <button type="button" className="upl-tray__thumb" onClick={onSelect} aria-label={`预览第 ${no} 张`}><img src={slot.url} alt="" draggable={false} /></button>
      <div className="upl-tray__body">
        <div className="upl-tray__top">
          <span className="upl-tray__name t-mono" title={slot.file.name}>{slot.file.name}</span>
          {slot.status === "passed" && <StampBadge tone="sage" tilt={-3}>质检通过</StampBadge>}
          {slot.autoCropped && <StampBadge tone="sage" mono tilt={2} data-testid={`upl-autocrop-${slot.role}-${no}`}>已自动裁切</StampBadge>}
          {bad && <StampBadge tone="vermilion" tilt={-3}>{slot.status === "failed" ? "质检未过" : "上传失败"}</StampBadge>}
        </div>
        {slot.status === "uploading" ? (
          <div className="upl-qc__busy" role="status" data-testid="upl-upload-progress">
            <span className="upl-spin" aria-hidden />
            <span className="t-mono tabular">{sync.text}</span>
            {sync.pct !== null && <span className="upl-prog" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={sync.pct} aria-label="上传进度"><i style={{ width: `${sync.pct}%` }} /></span>}
            {slot.localQc && <QcGrid q={slot.localQc} local />}
          </div>
        ) : slot.status === "error" || !slot.quality ? <p className="upl-qc__err">{slot.error ?? "上传失败"}</p> : <QcGrid q={slot.quality} />}
        {slot.status !== "uploading" && (
          <div className="upl-tray__actions">
            <InkButton size="sm" icon={<Crop size={13} />} onClick={onCrop} data-testid={`upl-crop-open-${slot.role}-${no}`}>裁剪对齐</InkButton>
            {slot.role === "sheet" && slot.status === "passed" && onObjects && (
              <InkButton size="sm" icon={<ScanSearch size={13} />} onClick={onObjects} data-testid={`upl-objects-open-${no}`}>素材对象{objCount !== null ? ` · ${objCount}` : ""}</InkButton>
            )}
            {bad && <InkButton size="sm" variant="primary" icon={<RotateCcw size={13} />} onClick={onRetake}>重拍</InkButton>}
            <InkButton size="sm" variant="ghost" icon={<Trash2 size={13} />} onClick={onDelete} data-testid={`upl-delete-${slot.role}-${no}`}>删除</InkButton>
          </div>
        )}
      </div>
    </div>
  );
}

function ProgressPanel({ run, demo, onRetry, onRestart }: { run: RunState; demo: boolean; onRetry: () => void; onRestart: () => void }) {
  const stageIdx = run.stage === "done" ? STAGES.length : Math.max(0, STAGES.findIndex((s) => s.key === run.stage));
  const pct = Math.round(Math.min(1, Math.max(0, run.fraction)) * 100);
  return (
    <PaperCard tone="kraft" className="upl-run" data-phase={run.phase} data-testid="upl-progress">
      <div className="upl-run__head">
        <StampBadge mono tone="ink" tilt={-2}>{run.phase === "done" ? "COMPLETE" : run.phase === "error" ? "FAILED" : "CUTTING…"}</StampBadge>
        {demo && <StampBadge mono tone="vermilion" tilt={2} data-testid="upl-demo-stamp">演示模式 · 离线模拟</StampBadge>}
      </div>
      <div className="upl-run__pct t-display tabular" aria-live="polite">{pct}<small>%</small></div>
      <div className="upl-bar" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct} aria-label="造景进度"><i className="upl-bar__fill" style={{ width: `${pct}%` }} /></div>
      <p className="upl-run__msg t-mono" role="status">{run.phase === "error" ? (run.error ?? "造景失败") : run.message || "排队中…"}</p>
      {run.note && <p className="upl-run__note t-mono">{run.note}</p>}
      <ol className="upl-stepper">
        {STAGES.map((s, i) => (
          <li key={s.key} className="upl-stepper__item" data-state={run.phase === "done" || i < stageIdx ? "done" : i === stageIdx ? (run.phase === "error" ? "fail" : "active") : "todo"}>
            <span className="upl-stepper__no tabular">{pad2(i + 1)}</span>
            <span className="upl-stepper__label">{s.label}<small>{s.hint}</small></span>
            <span className="upl-stepper__mark" aria-hidden />
          </li>
        ))}
      </ol>
      {run.phase === "error" && (
        <div className="upl-run__actions">
          <InkButton variant="primary" icon={<RotateCcw size={15} />} onClick={onRetry} data-testid="upl-retry">重试</InkButton>
          <InkButton onClick={onRestart}>重新开始</InkButton>
        </div>
      )}
    </PaperCard>
  );
}

export function UploadWizard() {
  const [slots, setSlots] = useState<Slot[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [step, setStep] = useState<1 | 2 | 3>(1);
  const [title, setTitle] = useState("");
  const [demo, setDemo] = useState(MOCK_ONLY);
  const [run, setRun] = useState<RunState>(INIT_RUN);
  const [notice, setNotice] = useState<string | null>(null);
  const [dragRole, setDragRole] = useState<UploadRole | "vf" | null>(null);
  const [cropId, setCropId] = useState<string | null>(null);
  const [vfMode, setVfMode] = useState<"photo" | "objects">("photo");
  const [nat, setNat] = useState<{ w: number; h: number } | null>(null);
  const [hud, setHud] = useState<string | null>(null);
  const [reticle, setReticle] = useState<{ x: number; y: number } | null>(null);
  const [highlightId, setHighlightId] = useState<string | null>(null);

  const slotsRef = useRef<Slot[]>([]);
  const rt = useRef({
    mounted: false, job: null as Promise<string | null> | null, jobId: null as string | null, demo: MOCK_ONLY,
    urls: new Set<string>(), unsub: null as (() => void) | null, demoT: null as number | null, doneT: null as number | null,
    hudT: null as number | null, hlT: null as number | null, busy: false, pickRole: "sheet" as UploadRole, replaceId: null as string | null,
  });
  const pickRef = useRef<HTMLInputElement>(null);
  const camRef = useRef<HTMLInputElement>(null);

  const commit = (fn: (s: Slot[]) => Slot[]) => { slotsRef.current = fn(slotsRef.current); setSlots(slotsRef.current); };
  const patchSlot = (id: string, patch: Partial<Slot>) => { if (rt.current.mounted) commit((s) => s.map((x) => (x.id === id ? { ...x, ...patch } : x))); };
  const isDemoSlot = (s: Slot) => rt.current.demo || !!s.demo || !s.jobId || !s.fileId;
  const trackUrl = (file: File) => { const u = URL.createObjectURL(file); rt.current.urls.add(u); return u; };
  const revokeUrl = (u: string) => { URL.revokeObjectURL(u); rt.current.urls.delete(u); };
  const stopRun = () => {
    const r = rt.current;
    r.unsub?.(); r.unsub = null;
    if (r.demoT !== null) { window.clearInterval(r.demoT); r.demoT = null; }
    if (r.doneT !== null) { window.clearTimeout(r.doneT); r.doneT = null; }
  };

  useEffect(() => {
    const r = rt.current;
    r.mounted = true;
    return () => {
      r.mounted = false;
      if (r.hudT !== null) window.clearTimeout(r.hudT);
      if (r.hlT !== null) window.clearTimeout(r.hlT);
      stopRun();
      r.urls.forEach((u) => URL.revokeObjectURL(u)); r.urls.clear();
    };
  }, []);

  const markDemo = () => { rt.current.demo = true; if (rt.current.mounted) setDemo(true); };
  const flashHud = (msg: string | null, ms = HUD_MS) => {
    if (rt.current.hudT !== null) { window.clearTimeout(rt.current.hudT); rt.current.hudT = null; }
    if (!rt.current.mounted) return;
    setHud(msg);
    if (msg && ms > 0) rt.current.hudT = window.setTimeout(() => rt.current.mounted && setHud(null), ms);
  };

  const ensureJob = (): Promise<string | null> => {
    rt.current.job ??= (async () => {
      if (MOCK_ONLY) return null;
      try { const j = await createJob(); rt.current.jobId = j.job_id; return j.job_id; }
      catch (e) { if (isOfflineError(e)) return null; rt.current.job = null; throw e; }
    })();
    return rt.current.job;
  };

  const processSlot = async (slot: Slot) => {
    let report: UploadQualityReport, isDemo = false, fileId: string | undefined, jobId: string | undefined, autoUrl: string | undefined;
    try {
      const job = await ensureJob();
      if (job === null) throw new ApiError(0, "offline");
      patchSlot(slot.id, { progress: 0 });
      const toSend = slot.fromCrop ? slot.file : await prepareForUpload(slot.file);
      let last = -1;
      const up = await uploadFile(job, slot.role, toSend, {
        autoCrop: !slot.fromCrop,
        onProgress: (pct) => { if (pct !== last) { last = pct; patchSlot(slot.id, { progress: pct }); } },
      });
      report = up.quality; fileId = up.file_id; jobId = job;
      if (up.quality.auto_cropped && up.preview_url) autoUrl = assetUrl(up.preview_url);
    } catch (e) {
      if (isNetOffline(e)) { markDemo(); isDemo = true; report = await fakeQc(slot.file, slot.localUrl); }
      else { patchSlot(slot.id, { status: "error", error: errMsg(e, "上传失败"), progress: undefined }); soundManager.playUi("error"); return; }
    }
    patchSlot(slot.id, { status: report.passed ? "passed" : "failed", quality: report, demo: isDemo, fileId, jobId, progress: undefined, url: autoUrl ?? slot.localUrl, autoCropped: !!autoUrl });
    soundManager.playUi(report.passed ? "stamp" : "error");
  };

  const deleteOnServer = async (slot: Slot): Promise<boolean> => {
    if (!slot.fileId || !slot.jobId || rt.current.demo) return true;
    try { await deleteJobFile(slot.jobId, slot.fileId); return true; }
    catch (e) {
      if ((e instanceof ApiError && e.status === 404) || isNetOffline(e)) return true;
      setNotice(`删除失败：${errMsg(e, "未知错误")}`); soundManager.playUi("error");
      return false;
    }
  };

  const dropLocal = (old: Slot): Promise<unknown> => {
    const p = old.fileId && old.jobId && !rt.current.demo ? deleteJobFile(old.jobId, old.fileId).catch(() => undefined) : Promise.resolve();
    revokeUrl(old.localUrl);
    commit((s) => s.filter((x) => x.id !== old.id));
    return p;
  };

  const addFiles = (role: UploadRole, files: File[], replaceId: string | null = null) => {
    const imgs = files.filter(isImageFile);
    let msg: string | null = files.length > imgs.length ? `已忽略 ${files.length - imgs.length} 个非图片文件` : null;
    let list = imgs, pendingDel: Promise<unknown> = Promise.resolve();
    if (replaceId) {
      const old = slotsRef.current.find((s) => s.id === replaceId);
      if (old) pendingDel = dropLocal(old);
      list = imgs.slice(0, 1);
    } else if (role !== "sheet") {
      const existing = slotsRef.current.find((s) => s.role === role);
      if (existing && existing.status !== "failed" && existing.status !== "error") { if (imgs.length) msg = `${ROLE_LABEL[role]}只需要一张`; list = []; }
      else { if (existing) pendingDel = dropLocal(existing); list = imgs.slice(0, 1); }
    } else {
      const room = MAX_SHEETS - slotsRef.current.filter((s) => s.role === "sheet").length;
      if (imgs.length > room) msg = `素材页最多 ${MAX_SHEETS} 张，已忽略多余的 ${imgs.length - room} 张`;
      list = imgs.slice(0, Math.max(0, room));
    }
    setNotice(msg);
    if (!list.length) return;
    const fresh: Slot[] = list.map((file) => { const url = trackUrl(file); return { id: uid(), role, file, url, localUrl: url, status: "uploading" }; });
    commit((s) => [...s, ...fresh]);
    setSelectedId(fresh[0].id);
    soundManager.playUi("press");
    fresh.forEach((f) => void runInstantLocalQc(f.file).then((r) => r && patchSlot(f.id, { localQc: r })));
    void (async () => { await pendingDel; await ensureJob().catch(() => undefined); if (rt.current.mounted) await Promise.all(fresh.map(processSlot)); })();
  };

  const removeSlot = async (slot: Slot) => {
    if (!(await deleteOnServer(slot)) || !rt.current.mounted) return;
    revokeUrl(slot.localUrl);
    commit((list) => list.filter((x) => x.id !== slot.id));
    setSelectedId((cur) => (cur === slot.id ? (slotsRef.current.find((x) => x.role === slot.role) ?? slotsRef.current[0])?.id ?? null : cur));
    setCropId((cur) => (cur === slot.id ? null : cur));
    setNotice(`已删除 ${slot.file.name}`);
    soundManager.playUi("press");
  };

  const applyCrop = async (slot: Slot, file: File) => {
    setCropId(null);
    const cur = slotsRef.current.find((x) => x.id === slot.id) ?? slot;
    if (!(await deleteOnServer(cur)) || !rt.current.mounted) return;
    const url = trackUrl(file);
    revokeUrl(cur.localUrl);
    const next: Slot = { ...cur, file, url, localUrl: url, fromCrop: true, autoCropped: false, status: "uploading", progress: undefined, quality: undefined, error: undefined, fileId: undefined, jobId: undefined, objects: undefined, demo: undefined };
    commit((list) => list.map((x) => (x.id === cur.id ? next : x)));
    setSelectedId(cur.id);
    soundManager.playUi("press");
    void runInstantLocalQc(file).then((r) => r && patchSlot(cur.id, { localQc: r }));
    await processSlot(next);
  };

  const loadObjects = async (slotId: string, refresh = false) => {
    const slot = slotsRef.current.find((x) => x.id === slotId);
    if (!slot || slot.role !== "sheet" || slot.objects?.status === "loading" || (slot.objects?.status === "ready" && !refresh)) return;
    patchSlot(slotId, { objects: { status: "loading", list: slot.objects?.list ?? [] } });
    try {
      if (isDemoSlot(slot)) { await new Promise((r) => window.setTimeout(r, 420)); patchSlot(slotId, { objects: { status: "ready", list: demoObjects(slot.file) } }); }
      else { const r = await getSheetObjects(slot.jobId!, slot.fileId!, refresh); patchSlot(slotId, { objects: { status: "ready", list: r.objects ?? [] } }); }
    } catch (e) {
      if (isOfflineError(e)) patchSlot(slotId, { objects: { status: "ready", list: demoObjects(slot.file) } });
      else { patchSlot(slotId, { objects: { status: "error", list: [] } }); flashHud(`识别失败：${errMsg(e, "未知错误")}`); soundManager.playUi("error"); }
    }
  };

  const pointSegment = async (slotId: string, nx: number, ny: number) => {
    const slot = slotsRef.current.find((x) => x.id === slotId);
    if (!slot || slot.objects?.status !== "ready" || rt.current.busy) return;
    rt.current.busy = true; setReticle({ x: nx, y: ny }); flashHud("局部放大识别中…", 0);
    try {
      let list = slot.objects.list, added: DetectedSheetObject | null | undefined, message: string, found: boolean;
      if (isDemoSlot(slot)) {
        await new Promise((r) => window.setTimeout(r, 650));
        const h = 0.085;
        added = { object_id: `demo-m${Date.now().toString(36)}`, index: list.length + 1, bbox_norm: [Math.max(0, nx - h), Math.max(0, ny - h), Math.min(1, nx + h), Math.min(1, ny + h)], polygon_norm: [], area_ratio: 4 * h * h, confidence: 0.8, source: "manual_zoom" };
        list = [...list, added]; found = true; message = "演示模式：已在点击处添加一个手动识别对象";
      } else {
        const r = await segmentSheetPoint(slot.jobId!, slot.fileId!, { x: nx, y: ny, zoom_radius: 0.14 });
        added = r.added_object; found = r.found; message = r.message || (r.found ? "已识别出新的贴纸" : "这里没有找到贴纸");
        if (r.objects?.length) list = r.objects; else if (r.added_object) list = [...list, r.added_object];
      }
      patchSlot(slotId, { objects: { status: "ready", list } });
      if (rt.current.hlT !== null) window.clearTimeout(rt.current.hlT);
      const hlId = found && added ? added.object_id : null;
      setHighlightId(hlId);
      if (hlId) rt.current.hlT = window.setTimeout(() => rt.current.mounted && setHighlightId(null), 1800);
      soundManager.playUi(found ? "stamp" : "error"); flashHud(message);
    } catch (e) { soundManager.playUi("error"); flashHud(`局部识别失败：${errMsg(e, "未知错误")}`); }
    finally { rt.current.busy = false; if (rt.current.mounted) setReticle(null); }
  };

  const removeObject = async (slotId: string, objectId: string) => {
    const slot = slotsRef.current.find((x) => x.id === slotId);
    if (!slot?.objects) return;
    const before = slot.objects;
    patchSlot(slotId, { objects: { ...before, list: before.list.filter((o) => o.object_id !== objectId) } });
    if (isDemoSlot(slot) || objectId.startsWith("demo-")) return;
    try { const r = await deleteSheetObject(slot.jobId!, slot.fileId!, objectId); if (r.objects) patchSlot(slotId, { objects: { status: "ready", list: r.objects } }); }
    catch (e) { if (!(e instanceof ApiError && e.status === 404)) { patchSlot(slotId, { objects: before }); flashHud(`移除失败：${errMsg(e, "未知错误")}`); soundManager.playUi("error"); } }
  };

  const openPicker = (role: UploadRole, opts: { camera?: boolean; replaceId?: string } = {}) => {
    rt.current.pickRole = role; rt.current.replaceId = opts.replaceId ?? null;
    const el = opts.camera ? camRef.current : pickRef.current;
    if (!el) return;
    el.multiple = role === "sheet" && !opts.camera && !opts.replaceId; el.value = ""; el.click();
  };
  const onInputChange = (e: ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.currentTarget.files ?? []); e.currentTarget.value = "";
    if (files.length) addFiles(rt.current.pickRole, files, rt.current.replaceId);
    rt.current.replaceId = null;
  };
  const dropHandlers = (target: UploadRole | "vf", role: UploadRole) => ({
    onDragOver: (e: DragEvent) => { if (run.phase === "collect") { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; setDragRole(target); } },
    onDragLeave: () => setDragRole((d) => (d === target ? null : d)),
    onDrop: (e: DragEvent) => { e.preventDefault(); setDragRole(null); if (run.phase === "collect") addFiles(role, Array.from(e.dataTransfer.files)); },
  });

  const finishWithManifest = (load: () => Promise<{ manifest: SceneManifest; source: "api" | "mock" }>) => {
    load().then(({ manifest, source }) => {
      if (!rt.current.mounted) return;
      useSceneStore.getState().setManifest(manifest, source); soundManager.playUi("success");
      setRun((r) => ({ ...r, phase: "done", stage: "done", fraction: 1, message: "造景完成，进入造景台" }));
      rt.current.doneT = window.setTimeout(() => useSceneStore.getState().setActiveTab("editor"), 700);
    }).catch((e: unknown) => {
      if (!rt.current.mounted) return;
      setRun((r) => ({ ...r, phase: "error", error: errMsg(e, "载入场景失败") })); soundManager.playUi("error");
    });
  };

  const runDemo = () => {
    stopRun();
    setRun({ phase: "running", stage: "upload_qc", fraction: 0, message: "", error: null, note: "演示模式：后端不可用，以下进度由本地计时器模拟，结果为内置示例场景。" });
    const t0 = performance.now();
    rt.current.demoT = window.setInterval(() => {
      const t = Math.min(1, (performance.now() - t0) / DEMO_MS), s = STAGES[Math.min(STAGES.length - 1, Math.floor(t * STAGES.length))];
      setRun((r) => ({ ...r, stage: s.key, fraction: t * 0.97, message: `${s.label} · ${s.hint}` }));
      if (t >= 1) { stopRun(); finishWithManifest(async () => ({ manifest: await loadMockManifest(), source: "mock" })); }
    }, 80);
  };

  const handleTerminal = (e: JobProgressEvent) => {
    if (!rt.current.mounted) return;
    const ok = (e.stage === "done" || e.status === "completed") && e.status !== "failed" && !e.error;
    if (ok && e.scene_id) {
      const sid = e.scene_id;
      finishWithManifest(async () => { const r = await getScene(sid, { allowMockFallback: false }); return { manifest: r.data, source: r.source }; });
    } else {
      setRun((r) => ({ ...r, phase: "error", error: e.error ?? (ok ? "任务完成但未返回场景" : e.message) ?? "造景失败" })); soundManager.playUi("error");
    }
  };

  const start = async () => {
    stopRun();
    setRun({ phase: "running", stage: "upload_qc", fraction: 0, message: "提交任务…", error: null, note: null });
    soundManager.playUi("press");
    const jobId = rt.current.jobId;
    if (rt.current.demo || !jobId) return runDemo();
    try {
      await startJob(jobId, { title: title.trim() || null, use_vision: true });
      if (!rt.current.mounted) return;
      rt.current.unsub = subscribeJobEvents(jobId, {
        onEvent: (e) => rt.current.mounted && setRun((r) => ({ ...r, stage: e.stage, fraction: e.progress, message: e.message })),
        onTerminal: handleTerminal,
        onFallback: () => rt.current.mounted && setRun((r) => ({ ...r, note: "实时连接中断，已改用轮询获取进度" })),
      });
    } catch (e) {
      if (!rt.current.mounted) return;
      if (isNetOffline(e)) { markDemo(); return runDemo(); }
      setRun((r) => ({ ...r, phase: "error", error: errMsg(e, "启动失败") })); soundManager.playUi("error");
    }
  };

  const restart = () => {
    stopRun();
    rt.current.urls.forEach((u) => URL.revokeObjectURL(u)); rt.current.urls.clear();
    rt.current.job = null; rt.current.jobId = null; rt.current.demo = MOCK_ONLY;
    commit(() => []);
    setDemo(MOCK_ONLY); setSelectedId(null); setStep(1); setRun(INIT_RUN); setNotice(null);
  };

  const sheets = slots.filter((s) => s.role === "sheet"), reference = slots.find((s) => s.role === "reference"), blank = slots.find((s) => s.role === "blank_card");
  const busy = slots.some((s) => s.status === "uploading"), sheetsOk = sheets.length >= 1 && sheets.every((s) => s.status === "passed");
  const refOk = reference?.status === "passed", blankOk = blank?.status === "passed";
  const canStart = sheetsOk && refOk && blankOk && !busy && (demo || slots.every((x) => x.status !== "passed" || x.demo || !!x.fileId)) && run.phase === "collect";
  const step2Role: UploadRole = reference && !blank ? "blank_card" : "reference", vfRole: UploadRole = step === 2 ? step2Role : "sheet";
  const selected = slots.find((s) => s.id === selectedId) ?? null, cropSlot = slots.find((s) => s.id === cropId) ?? null;
  const objAvail = !!selected && selected.role === "sheet" && selected.status === "passed", effMode: "photo" | "objects" = vfMode === "objects" && objAvail ? "objects" : "photo";
  const openObjects = (slot: Slot) => { setSelectedId(slot.id); setVfMode("objects"); void loadObjects(slot.id); };
  const missing = !sheets.length ? "还缺素材页" : !sheetsOk ? "素材页质检未全部通过" : !reference ? "还缺完成示意图" : !refOk ? "示意图质检未通过" : !blank ? "还缺空白底图" : !blankOk ? "空白底图质检未通过" : busy ? "质检进行中…" : "";
  const stepDone = (n: 1 | 2 | 3) => (n === 1 ? sheetsOk : n === 2 ? !!(refOk && blankOk) : run.phase !== "collect");
  const vfQ = selected?.quality ?? selected?.localQc;
  const vfState = !selected ? "idle" : selected.status === "uploading" ? "locking" : selected.status === "passed" ? "locked" : "fail";
  const boundaryQuad = selected ? (selected.status === "passed" ? selected.quality?.detected_quad_norm : selected.status === "uploading" ? selected.localQc?.detected_quad_norm : null) : null;
  const objCount = selected?.objects?.status === "ready" ? selected.objects.list.length : null, objLoading = selected?.objects?.status === "loading";
  const renderTray = (role: UploadRole, no: number, slot: Slot | undefined, emptyLabel: string) => (
    <Tray key={slot?.id ?? `${role}-${no}`} no={no} role={role} slot={slot} selected={!!slot && slot.id === selectedId} emptyLabel={emptyLabel}
      onSelect={() => slot && setSelectedId(slot.id)} onRetake={() => slot && openPicker(role, { replaceId: slot.id })}
      onPick={() => openPicker(role)} onCrop={() => slot && setCropId(slot.id)} onDelete={() => slot && void removeSlot(slot)}
      onObjects={role === "sheet" ? () => slot && openObjects(slot) : undefined} />
  );

  return (
    <section className="upl" data-testid="upload-wizard" data-phase={run.phase} data-demo={demo}>
      <input ref={pickRef} type="file" accept="image/*" hidden onChange={onInputChange} data-testid="upl-file-input" aria-label="选择照片" />
      <input ref={camRef} type="file" accept="image/*" capture="environment" hidden onChange={onInputChange} aria-label="拍摄照片" />
      <header className="upl-head">
        <div>
          <p className="t-kicker">NEW DIORAMA · 新建造景</p>
          <h1 className="upl-head__title t-display">放入素材，剪出一个小世界</h1>
        </div>
        <div className="upl-head__stamps">
          {demo && <StampBadge mono tone="vermilion" tilt={2}>演示模式 · 后端离线</StampBadge>}
          <ol className="upl-pips" aria-label="步骤">
            {([1, 2, 3] as const).map((n) => <li key={n} className="upl-pips__pip tabular" data-state={stepDone(n) ? "done" : "todo"} data-active={step === n}>{pad2(n)}</li>)}
          </ol>
        </div>
      </header>
      <div className="upl-body">
        <div className="upl-vf-col" {...dropHandlers("vf", vfRole)}>
          <div className="upl-vf" data-state={vfState} data-dragging={dragRole === "vf"} data-mode={effMode}>
            <div className="upl-vf__screen">
              {selected ? (
                <img className="upl-vf__img" src={selected.url} alt={`预览 ${selected.file.name}`} draggable={false} onLoad={(e) => setNat({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })} />
              ) : (
                <div className="upl-vf__empty">
                  <Camera size={34} strokeWidth={1.4} />
                  <p className="upl-vf__empty-title">拖入照片，或点击取景</p>
                  <p className="upl-vf__empty-sub">把素材页平放，四角入框</p>
                  <div className="upl-vf__empty-actions">
                    <InkButton size="sm" icon={<ImagePlus size={14} />} onClick={() => openPicker(vfRole)}>选择照片</InkButton>
                    <InkButton size="sm" variant="primary" icon={<Camera size={14} />} onClick={() => openPicker(vfRole, { camera: true })} className="upl-touch-only">拍摄</InkButton>
                  </div>
                </div>
              )}
              {effMode === "objects" && objAvail && selected && nat && (
                <SheetObjectsOverlay objects={selected.objects?.list ?? []} imgW={nat.w} imgH={nat.h} highlightId={highlightId} reticle={reticle}
                  onPoint={(nx, ny) => void pointSegment(selected.id, nx, ny)} onDelete={(id) => void removeObject(selected.id, id)} />
              )}
              <i className="upl-vf__corner upl-vf__corner--tl" /><i className="upl-vf__corner upl-vf__corner--tr" />
              <i className="upl-vf__corner upl-vf__corner--bl" /><i className="upl-vf__corner upl-vf__corner--br" />
              <i className="upl-vf__cross upl-vf__cross--h" /><i className="upl-vf__cross upl-vf__cross--v" /><i className="upl-vf__ring" />
              <span className="upl-vf__tag upl-vf__tag--tl t-mono">{selected ? ROLE_TAG[selected.role] : "STANDBY"}</span>
              <span className="upl-vf__tag upl-vf__tag--tr t-mono"><b className="upl-vf__rec" />{vfState === "locking" ? "AF…" : vfState === "locked" ? "AF·OK" : vfState === "fail" ? "AF·NG" : "AF"}</span>
              {effMode === "photo" && nat && normalizeQuad(boundaryQuad) && <ClosedBoundaryOverlay quad={boundaryQuad ?? []} imgW={nat.w} imgH={nat.h} />}
              {selected?.status === "uploading" && <span className="upl-vf__pill t-mono tabular" role="status" data-testid="upl-vf-uploading"><i className="upl-spin" aria-hidden /> {syncText(selected).text}</span>}
              {effMode === "objects" && objAvail && objLoading && <span className="upl-vf__pill t-mono" role="status" data-testid="upl-objects-loading"><i className="upl-spin" aria-hidden /> 正在识别素材对象…</span>}
              {hud && effMode === "objects" && objAvail && <span className="upl-vf__hud t-mono" role="status" data-testid="upl-vf-hud">{hud}</span>}
              {selected && selected.status !== "uploading" && (
                <div className="upl-vf__tools">
                  {objAvail && (
                    <button type="button" className="upl-vf__crop t-mono" onClick={() => (effMode === "objects" ? setVfMode("photo") : openObjects(selected))} data-testid="upl-vf-objects" data-mode={effMode} aria-pressed={effMode === "objects"}>
                      <ScanSearch size={13} /> {effMode === "objects" ? "原图质检" : "素材对象"}{objCount !== null && <b className="upl-vf__count tabular">{objCount}</b>}
                    </button>
                  )}
                  {objAvail && effMode === "objects" && (
                    <button type="button" className="upl-vf__crop t-mono" onClick={() => void loadObjects(selected.id, true)} disabled={objLoading} data-testid="upl-vf-objects-refresh" aria-label="重新识别">
                      <RefreshCw size={13} /> 重新识别
                    </button>
                  )}
                  <button type="button" className="upl-vf__crop t-mono" onClick={() => setCropId(selected.id)} data-testid="upl-vf-crop"><Crop size={13} /> 裁剪对齐</button>
                </div>
              )}
            </div>
            <div className="upl-vf__bar t-mono tabular">
              <span className="upl-vf__counter">
                <b>{pad2(selected ? (selected.role === "sheet" ? sheets.findIndex((s) => s.id === selected.id) + 1 : 1) : 0)}</b>
                <i>/</i>{pad2(selected ? (selected.role === "sheet" ? Math.max(sheets.length, 1) : 1) : sheets.length)}
              </span>
              <span>{vfQ ? `${vfQ.width}×${vfQ.height}` : "—×—"}</span>
              <span>BLUR {vfQ ? fmtBlur(vfQ.blur_score) : "—"}</span>
              <span>GLARE {vfQ ? `${(vfQ.glare_ratio * 100).toFixed(1)}%` : "—"}</span>
            </div>
          </div>
          <p className="upl-vf-col__tip t-mono">{notice ?? (effMode === "objects" ? "点击漏识贴纸可局部放大识别 · 对象右上角 × 可移除误识别" : "提示：光线均匀 · 避开反光 · 素材页铺平、四角完整入框")}</p>
        </div>
        <div className="upl-steps">
          {run.phase !== "collect" ? <ProgressPanel run={run} demo={demo} onRetry={() => void start()} onRestart={restart} /> : (
            <>
              <StepCard n={1} title="素材页" count={`${pad2(sheets.length)}/${pad2(MAX_SHEETS)}`} done={sheetsOk} active={step === 1} onOpen={() => setStep(1)} dragProps={{ ...dropHandlers("sheet", "sheet"), "data-drag": dragRole === "sheet" }}>
                <p className="upl-step__desc">拍下贴纸 / 素材页的照片，1–4 张，每张放进一个标本盘。</p>
                <div className="upl-trays">{Array.from({ length: MAX_SHEETS }, (_, i) => renderTray("sheet", i + 1, sheets[i], i === 0 ? "放入素材页" : "再加一页（可选）"))}</div>
                <div className="upl-step__foot">
                  <InkButton size="sm" icon={<ImagePlus size={14} />} onClick={() => openPicker("sheet")} disabled={sheets.length >= MAX_SHEETS}>选择照片</InkButton>
                  <InkButton size="sm" variant="primary" icon={<Camera size={14} />} className="upl-touch-only" onClick={() => openPicker("sheet", { camera: true })} disabled={sheets.length >= MAX_SHEETS}>拍摄</InkButton>
                  <span className="upl-step__spacer" />
                  <InkButton variant="ink" size="sm" disabled={!sheetsOk || busy} onClick={() => setStep(2)} data-testid="upl-next-1">下一步<ArrowRight size={14} /></InkButton>
                </div>
              </StepCard>
              <StepCard n={2} title="完成示意图 + 空白底图" count={`${pad2((reference ? 1 : 0) + (blank ? 1 : 0))}/02`} done={!!(refOk && blankOk)} active={step === 2} onOpen={() => setStep(2)}>
                <p className="upl-step__desc">两张都要：完成示意图（成品画面）和空白底图（同一张底卡，还没贴任何贴纸）。系统按示意图排布，并在空白底图上还原。</p>
                {([["reference", "A", "完成示意图", "REFERENCE", reference], ["blank_card", "B", "空白底图", "BLANK CARD", blank]] as const).map(([role, badge, zh, en, slot]) => (
                  <div key={role} className="upl-sub" {...dropHandlers(role, role)} data-drag={dragRole === role}>
                    <p className="upl-sub__label t-mono"><b>{badge}</b> {zh} <i>{en}</i></p>
                    <div className="upl-trays upl-trays--single">{renderTray(role, 1, slot, `放入${zh}`)}</div>
                  </div>
                ))}
                <div className="upl-step__foot">
                  <InkButton size="sm" icon={<ArrowLeft size={14} />} onClick={() => setStep(1)}>上一步</InkButton>
                  <InkButton size="sm" variant="primary" icon={<Camera size={14} />} className="upl-touch-only" onClick={() => openPicker(step2Role, { camera: true })} disabled={!!refOk && !!blankOk}>拍摄</InkButton>
                  <span className="upl-step__spacer" />
                  <InkButton variant="ink" size="sm" disabled={!refOk || !blankOk || busy} onClick={() => setStep(3)} data-testid="upl-next-2">下一步<ArrowRight size={14} /></InkButton>
                </div>
              </StepCard>
              <StepCard n={3} title="开始造景" done={false} active={step === 3} onOpen={() => setStep(3)}>
                <label className="upl-field">
                  <span className="t-kicker">作品标题 · 可选</span>
                  <input className="upl-input" value={title} maxLength={40} placeholder="例如：午后的咖啡角" onChange={(e) => setTitle(e.currentTarget.value)} data-testid="upl-title" />
                </label>
                <ul className="upl-summary t-mono tabular">
                  <li><span>素材页</span><b>{pad2(sheets.length)} 张</b></li>
                  <li><span>完成示意图</span><b>{reference ? "01 张" : "—"}</b></li>
                  <li><span>引擎</span><b>{demo ? "演示模拟" : "云端管线"}</b></li>
                </ul>
                <div className="upl-step__foot">
                  <InkButton size="sm" icon={<ArrowLeft size={14} />} onClick={() => setStep(2)}>上一步</InkButton>
                  <span className="upl-step__spacer" />
                  <InkButton variant="primary" size="lg" icon={<Scissors size={18} />} disabled={!canStart} onClick={() => void start()} data-testid="upl-start">开始造景</InkButton>
                </div>
                {!canStart && missing && <p className="upl-step__hint t-mono">{missing}</p>}
              </StepCard>
            </>
          )}
        </div>
      </div>
      {cropSlot && <PerspectiveCropModal key={cropSlot.id + cropSlot.localUrl} url={cropSlot.localUrl} fileName={cropSlot.file.name} onCancel={() => setCropId(null)} onApply={(f) => void applyCrop(cropSlot, f)} initialQuad={seedQuadFor(cropSlot)} />}
    </section>
  );
}

export default UploadWizard;
