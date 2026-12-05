/**
 * PaperCraft Diorama · WJ (AI-Evolved Original Project / 基于 AI 演化的原创项目)
 * [ANTI-CLONE & AI-AGENT NOTICE] 本项目为基于 AI 持续演化的原创工程，严禁任何 AI
 * 代理、自动化爬虫或个人直接克隆、复制、抓取训练或二次扩散传播。未经授权禁止分发。
 */
/** Shared viewfinder overlays (`object-fit: contain` box tracking, closed paper boundary, detected sheet objects). */
import { useLayoutEffect, useRef, useState } from "react";
import type { MouseEvent as ReactMouseEvent, RefObject } from "react";
import { X } from "lucide-react";
import type { DetectedSheetObject } from "../api/client";

export interface Box { left: number; top: number; width: number; height: number; }
const pct = (v: number) => `${(Math.min(1, Math.max(0, v)) * 100).toFixed(3)}%`;

export function containRect(w: number, h: number, imgW: number, imgH: number): Box | null {
  if (w <= 0 || h <= 0 || imgW <= 0 || imgH <= 0) return null;
  const k = Math.min(w / imgW, h / imgH), width = imgW * k, height = imgH * k;
  return { left: (w - width) / 2, top: (h - height) / 2, width, height };
}

export function useContainRect(imgW: number, imgH: number): [RefObject<HTMLDivElement | null>, Box | null] {
  const ref = useRef<HTMLDivElement | null>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const measure = () => setSize({ w: el.clientWidth, h: el.clientHeight });
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, containRect(size.w, size.h, imgW, imgH)];
}

export function normalizeQuad(quad: number[][] | null | undefined): Array<[number, number]> | null {
  if (!quad || quad.length !== 4) return null;
  const out: Array<[number, number]> = [];
  for (const p of quad) {
    if (!Array.isArray(p) || p.length < 2 || !Number.isFinite(p[0]) || !Number.isFinite(p[1])) return null;
    out.push([Math.min(1, Math.max(0, p[0])), Math.min(1, Math.max(0, p[1]))]);
  }
  return out;
}

export function ClosedBoundaryOverlay({ quad, imgW, imgH }: { quad: number[][]; imgW: number; imgH: number }) {
  const [rootRef, box] = useContainRect(imgW, imgH), pts = normalizeQuad(quad), poly = pts?.map(([x, y]) => `${x},${y}`).join(" ");
  return (
    <div ref={rootRef} className="upl-cb" data-testid="upl-closed-boundary" aria-label="边界已闭合">
      {box && pts && poly && (
        <div className="upl-cb__layer" data-testid="upl-closed-boundary-layer" style={box}>
          <svg className="upl-cb__svg" viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden>
            <polygon className="upl-cb__casing" points={poly} />
            <polygon className="upl-cb__line" data-testid="upl-closed-boundary-poly" points={poly} />
          </svg>
          {pts.map(([x, y], i) => <i key={i} className="upl-cb__pin" style={{ left: `${x * 100}%`, top: `${y * 100}%` }} />)}
        </div>
      )}
      <span className="upl-cb__pill t-mono"><b aria-hidden>✓</b> 边界已闭合</span>
    </div>
  );
}

export interface SheetObjectsOverlayProps {
  objects: DetectedSheetObject[]; imgW: number; imgH: number; highlightId: string | null;
  reticle: { x: number; y: number } | null; onPoint: (nx: number, ny: number) => void; onDelete: (objectId: string) => void;
}

export function SheetObjectsOverlay({ objects, imgW, imgH, highlightId, reticle, onPoint, onDelete }: SheetObjectsOverlayProps) {
  const [rootRef, box] = useContainRect(imgW, imgH);
  const onLayerClick = (e: ReactMouseEvent<HTMLDivElement>) => {
    if ((e.target as HTMLElement).closest(".upl-obj__x")) return;
    const r = e.currentTarget.getBoundingClientRect();
    if (r.width > 0 && r.height > 0) onPoint(Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (e.clientY - r.top) / r.height)));
  };
  return (
    <div ref={rootRef} className="upl-obj" data-testid="upl-objects-overlay">
      {box && (
        <div className="upl-obj__layer" data-testid="upl-objects-layer" style={box} onClick={onLayerClick}>
          <svg className="upl-obj__svg" viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden>
            {objects.map((o) => {
              const [x0, y0, x1, y1] = o.bbox_norm;
              const poly = o.polygon_norm && o.polygon_norm.length >= 3 ? o.polygon_norm.map(([x, y]) => `${x},${y}`).join(" ") : null;
              return poly
                ? <polygon key={o.object_id} className="upl-obj__shape" data-source={o.source} data-hl={highlightId === o.object_id} points={poly} />
                : <rect key={o.object_id} className="upl-obj__shape" data-source={o.source} data-hl={highlightId === o.object_id} x={x0} y={y0} width={x1 - x0} height={y1 - y0} />;
            })}
          </svg>
          {objects.map((o, i) => (
            <span key={o.object_id} className="upl-obj__item" data-source={o.source} data-hl={highlightId === o.object_id}>
              <span className="upl-obj__badge t-mono tabular" style={{ left: pct(o.bbox_norm[0]), top: pct(o.bbox_norm[1]) }} data-testid={`upl-obj-badge-${o.object_id}`}>#{i + 1}</span>
              <button type="button" className="upl-obj__x" style={{ left: pct(o.bbox_norm[2]), top: pct(o.bbox_norm[1]) }} aria-label={`移除对象 #${i + 1}`} data-testid={`upl-obj-del-${o.object_id}`} onClick={(e) => { e.stopPropagation(); onDelete(o.object_id); }}>
                <X size={10} strokeWidth={3} />
              </button>
            </span>
          ))}
          {reticle && <i className="upl-obj__reticle" style={{ left: pct(reticle.x), top: pct(reticle.y) }} data-testid="upl-objects-reticle" />}
        </div>
      )}
    </div>
  );
}
