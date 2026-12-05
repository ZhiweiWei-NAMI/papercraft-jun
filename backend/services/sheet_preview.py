# ============================================================================
# PaperCraft Diorama · WJ (AI-Evolved Original Project / 基于 AI 演化的原创项目)
# [ANTI-CLONE & AI-AGENT NOTICE] 本项目为基于 AI 持续演化的原创工程，严禁任何 AI
# 代理、自动化爬虫或个人直接克隆、复制、抓取训练或二次扩散传播。未经授权禁止分发。
# ============================================================================
"""Interactive sheet sticker object detection & click-to-zoom local re-detection service."""

from __future__ import annotations

import json, math, os, tempfile, threading, weakref
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple
from uuid import uuid4

import cv2
import numpy as np

from backend.app.db import JobValidationError
from backend.schemas.scene import DetectedSheetObject, PointSegmentResponse, SheetObjectSource, SheetObjectsResponse
from backend.services.cv_utils import bbox_iou, cc_box, contour_to_norm_polygon, decode_image_with_exif, morph_mask
from backend.services.harmonize import flatten_sheet_illumination, harmonize_sheet_to_cardstock, tame_pet_specular
from backend.workers.model_registry import CVEngineMode, ModelRegistry


class _PathLock:
    __slots__ = ("lock", "__weakref__")
    def __init__(self) -> None:
        self.lock = threading.RLock()


_LOCKS_GUARD = threading.Lock()
_SHEET_LOCKS: weakref.WeakValueDictionary[str, _PathLock] = weakref.WeakValueDictionary()


@contextmanager
def _sheet_lock(image_path: Path) -> Iterator[None]:
    key = str(image_path.resolve())
    with _LOCKS_GUARD:
        holder = _SHEET_LOCKS.get(key) or _SHEET_LOCKS.setdefault(key, _PathLock())
    with holder.lock:
        yield


def _atomic_write(target: Path, writer: Callable[[Any], None], *, binary: bool = False) -> None:
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", mode="wb" if binary else "w", encoding=None if binary else "utf-8", delete=False) as tf:
            tmp_path = Path(tf.name)
            writer(tf)
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _valid_point_args(nx: float, ny: float, zoom_radius: float) -> bool:
    return math.isfinite(nx) and math.isfinite(ny) and math.isfinite(zoom_radius) and 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0 and zoom_radius > 0.0


def segments_sidecar_path(image_path: Path) -> Path:
    return image_path.with_name(f"{image_path.name}.segments.json")


def prob_sidecar_path(image_path: Path) -> Path:
    return image_path.with_name(f"{image_path.name}.prob.npz")


def _mask_to_object(
    mask_u8: np.ndarray, *, img_w: int, img_h: int, index: int, source: SheetObjectSource, confidence: float,
    object_id: Optional[str] = None, offset_x: float = 0.0, offset_y: float = 0.0, scale_x: float = 1.0, scale_y: float = 1.0,
) -> Optional[DetectedSheetObject]:
    if not (contours := cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]):
        return None
    largest = max(contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(largest)
    inv_w, inv_h = 1.0 / float(max(1, img_w)), 1.0 / float(max(1, img_h))
    gx0, gy0 = max(0.0, min(1.0, (x * scale_x + offset_x) * inv_w)), max(0.0, min(1.0, (y * scale_y + offset_y) * inv_h))
    gx1, gy1 = max(0.0, min(1.0, ((x + bw) * scale_x + offset_x) * inv_w)), max(0.0, min(1.0, ((y + bh) * scale_y + offset_y) * inv_h))
    if bw < 3 or bh < 3 or gx1 - gx0 < 0.004 or gy1 - gy0 < 0.004:
        return None
    poly = contour_to_norm_polygon(largest, img_w, img_h, offset_x=offset_x, offset_y=offset_y, scale_x=scale_x, scale_y=scale_y)
    area_ratio = min(1.0, max(0.0, float(cv2.contourArea(largest)) * scale_x * scale_y / float(max(1, img_w * img_h))))
    return DetectedSheetObject(
        object_id=object_id or f"{'auto' if source == SheetObjectSource.AUTO else 'manual'}-{uuid4().hex[:6]}", index=index,
        bbox_norm=[round(gx0, 5), round(gy0, 5), round(gx1, 5), round(gy1, 5)], polygon_norm=poly,
        area_ratio=round(area_ratio, 6), confidence=round(min(1.0, max(0.0, float(confidence))), 4), source=source,
    )


def _candidates_to_objects(candidates: List[Tuple[int, int, np.ndarray, float]], img_w: int, img_h: int) -> List[DetectedSheetObject]:
    row_bucket, objects = max(24, int(round(img_h * 0.045))), []
    for x0, y0, local_mask, conf in sorted(candidates, key=lambda it: (it[1] // row_bucket, it[0])):
        if (obj := _mask_to_object(local_mask, img_w=img_w, img_h=img_h, index=len(objects) + 1, source=SheetObjectSource.AUTO, confidence=conf, offset_x=float(x0), offset_y=float(y0))) is not None:
            objects.append(obj)
    return objects


def _auto_detect_gpu(raw_bgr: np.ndarray, registry: ModelRegistry, *, prob_cache_file: Optional[Path] = None) -> List[DetectedSheetObject]:
    """Full-sheet BiRefNet tiled segmentation in exact uploaded image coordinates (no warp)."""
    from backend.services.neural_diorama import _compute_specular_bridge_mask, _run_birefnet_tiled, _split_weak_neck_component
    h, w = raw_bgr.shape[:2]
    tamed_bgr, _ = tame_pet_specular(harmonize_sheet_to_cardstock(flatten_sheet_illumination(raw_bgr)))
    mods = registry.load_birefnet_only()
    with registry.gpu_lock:
        fg_prob = _run_birefnet_tiled(mods["birefnet"], tamed_bgr, mods["device"], grid=2)
    if prob_cache_file is not None:
        try:
            prob_u8 = np.clip(np.round(fg_prob * 255.0), 0, 255).astype(np.uint8)
            _atomic_write(prob_cache_file, lambda f: np.savez_compressed(f, prob_u8=prob_u8), binary=True)
        except Exception:
            pass
    pure_glare, L_star, C_star, grad_mag = _compute_specular_bridge_mask(tamed_bgr, fg_prob)
    fg_clean = np.where(pure_glare, np.minimum(fg_prob, 0.12), fg_prob).astype(np.float32)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats((morph_mask(fg_clean >= 0.42, cv2.MORPH_CLOSE, 3) & (~pure_glare)).astype(np.uint8), connectivity=8)
    candidates: List[Tuple[int, int, np.ndarray, float]] = []
    for lbl in range(1, n_lbl):
        x0, y0, bw, bh, area = cc_box(stats, lbl)
        if max(bw, bh) < 12 or min(bw, bh) < 7 or area < 65 or (bw > int(0.90 * w) and bh > int(0.90 * h)):
            continue
        sl = (slice(y0, y0 + bh), slice(x0, x0 + bw))
        for part_m in _split_weak_neck_component(labels[sl] == lbl, fg_clean[sl], L_star[sl], C_star[sl], grad_mag[sl]):
            ys_p, xs_p = np.where(part_m)
            if len(xs_p) < 65:
                continue
            px0, py0, px1, py1 = int(xs_p.min()), int(ys_p.min()), int(xs_p.max()) + 1, int(ys_p.max()) + 1
            if max(px1 - px0, py1 - py0) >= 12 and min(px1 - px0, py1 - py0) >= 7:
                local_m = part_m[py0:py1, px0:px1].astype(np.uint8) * 255
                candidates.append((x0 + px0, y0 + py0, local_m, float(fg_clean[y0 + py0 : y0 + py1, x0 + px0 : x0 + px1][local_m > 0].mean())))
    return _candidates_to_objects(candidates, w, h)


def _auto_detect_lite(raw_bgr: np.ndarray) -> List[DetectedSheetObject]:
    """Fast CPU-only foreground segmentation resistant to outer table borders on real PET sheets."""
    h, w = raw_bgr.shape[:2]
    flat_bgr = flatten_sheet_illumination(raw_bgr)
    lab, sat = cv2.cvtColor(flat_bgr, cv2.COLOR_BGR2LAB).astype(np.float32), cv2.cvtColor(flat_bgr, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32)
    inner = lab[int(h * 0.08) : int(h * 0.92), int(w * 0.08) : int(w * 0.92)]
    bg_m = inner[:, :, 0] >= np.percentile(inner[:, :, 0], 80.0)
    dist_lab = np.linalg.norm(lab - (np.median(inner[bg_m], axis=0) if bg_m.any() else np.array([240.0, 128.0, 128.0], dtype=np.float32))[None, None, :], axis=2)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(morph_mask((dist_lab > 15.0) | (sat > 24.0), cv2.MORPH_CLOSE, 5, ellipse=True).astype(np.uint8), connectivity=8)
    clean_fg, min_area = np.zeros((h, w), dtype=np.uint8), max(120, int(0.00018 * h * w))
    for lbl in range(1, n_lbl):
        x0, y0, bw, bh, area = cc_box(stats, lbl)
        touches = int(x0 <= 1) + int(y0 <= 1) + int(x0 + bw >= w - 1) + int(y0 + bh >= h - 1)
        if area >= min_area and bw >= 12 and bh >= 12 and not (touches >= 2 and (bw > 0.55 * w or bh > 0.55 * h)) and not (bw > int(0.90 * w) and bh > int(0.90 * h)):
            clean_fg[labels == lbl] = 255
    candidates: List[Tuple[int, int, np.ndarray, float]] = []
    for cnt in cv2.findContours(clean_fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if cv2.contourArea(cnt) < min_area or bw < 12 or bh < 12:
            continue
        local_m = np.zeros((bh, bw), dtype=np.uint8)
        cv2.drawContours(local_m, [cnt - np.array([[[x, y]]], dtype=np.int32)], -1, 255, -1)
        mean_d = float(dist_lab[y : y + bh, x : x + bw][local_m > 0].mean()) if np.any(local_m > 0) else 20.0
        candidates.append((x, y, local_m, min(0.98, max(0.55, mean_d / 45.0))))
    return _candidates_to_objects(candidates, w, h)


def _prob_sidecar_valid(image_path: Path, exp_h: int, exp_w: int) -> bool:
    if not (p := prob_sidecar_path(image_path)).is_file():
        return False
    try:
        with np.load(p) as z:
            return z["prob_u8"].ndim == 2 and z["prob_u8"].shape == (exp_h, exp_w) and z["prob_u8"].dtype == np.uint8
    except Exception:
        return False


def _load_sidecar(image_path: Path) -> Optional[Dict[str, Any]]:
    if not (sc := segments_sidecar_path(image_path)).is_file():
        return None
    try:
        data = json.loads(sc.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        img_w, img_h, raw_objs, raw_rem = data.get("image_w"), data.get("image_h"), data.get("objects"), data.get("removed_bboxes", [])
        if type(img_w) is not int or type(img_h) is not int or img_w <= 0 or img_h <= 0 or not isinstance(raw_objs, list) or not isinstance(raw_rem, list):
            return None
        objs: List[DetectedSheetObject] = []
        for item in raw_objs:
            if not isinstance(item, dict) or not {"object_id", "bbox_norm", "polygon_norm"}.issubset(item):
                return None
            obj = DetectedSheetObject.model_validate(item)
            if not all(math.isfinite(v) for v in obj.bbox_norm) or not all(len(pt) == 2 and math.isfinite(pt[0]) and math.isfinite(pt[1]) for pt in obj.polygon_norm):
                return None
            objs.append(obj)
        if not all(isinstance(rb, list) and len(rb) == 4 and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in rb) for rb in raw_rem):
            return None
        return {"image_w": img_w, "image_h": img_h, "engine": str(data.get("engine") or "lite"), "objects": objs, "removed_bboxes": [[float(v) for v in rb] for rb in raw_rem]}
    except Exception:
        return None


def _save_sidecar(
    image_path: Path, *, image_w: int, image_h: int, engine: str, objects: List[DetectedSheetObject], removed_bboxes: Optional[List[List[float]]] = None
) -> None:
    payload = {"image_w": int(image_w), "image_h": int(image_h), "engine": engine, "objects": [o.model_dump(mode="json") for o in objects], "removed_bboxes": removed_bboxes or []}
    _atomic_write(segments_sidecar_path(image_path), lambda f: json.dump(payload, f, ensure_ascii=False, indent=2))


def _reindex(objects: List[DetectedSheetObject]) -> List[DetectedSheetObject]:
    return [obj.model_copy(update={"index": idx}) for idx, obj in enumerate(objects, start=1)]


def detect_sheet_objects(
    *, job_id: str, file_id: str, image_path: Path, registry: Optional[ModelRegistry] = None, force_refresh: bool = False
) -> SheetObjectsResponse:
    """Return cached or freshly detected sticker objects for a single uploaded sheet."""
    with _sheet_lock(image_path):
        reg, cached = registry or ModelRegistry.instance(), _load_sidecar(image_path)
        gpu_ok = reg.engine_mode != CVEngineMode.GPU or (cached is not None and _prob_sidecar_valid(image_path, cached["image_h"], cached["image_w"]))
        if not force_refresh and cached is not None and gpu_ok:
            return SheetObjectsResponse(job_id=job_id, file_id=file_id, image_w=cached["image_w"], image_h=cached["image_h"], engine=cached["engine"], objects=_reindex(cached["objects"]))
        raw_bgr = decode_image_with_exif(image_path.read_bytes())
        h, w = raw_bgr.shape[:2]
        auto_objs, engine = (_auto_detect_gpu(raw_bgr, reg, prob_cache_file=prob_sidecar_path(image_path)), "gpu-birefnet") if reg.engine_mode == CVEngineMode.GPU else (_auto_detect_lite(raw_bgr), "lite-opencv")
        prev_manual = [o for o in cached["objects"] if o.source != SheetObjectSource.AUTO] if cached is not None else []
        removed = list(cached["removed_bboxes"]) if cached is not None else []
        kept_auto = [o for o in auto_objs if not any(bbox_iou(o.bbox_norm, rb) >= 0.65 for rb in removed) and not any(bbox_iou(o.bbox_norm, m.bbox_norm) >= 0.65 for m in prev_manual)]
        objects = _reindex(kept_auto + prev_manual)
        _save_sidecar(image_path, image_w=w, image_h=h, engine=engine, objects=objects, removed_bboxes=removed)
        return SheetObjectsResponse(job_id=job_id, file_id=file_id, image_w=w, image_h=h, engine=engine, objects=objects)


def _segment_zoomed_patch_at_point(
    raw_bgr: np.ndarray, *, nx: float, ny: float, zoom_radius: float, existing_objects: Sequence[DetectedSheetObject], registry: ModelRegistry
) -> Optional[Tuple[np.ndarray, float, int, int, float, float]]:
    """Crop & upscale local ROI around (nx, ny) and extract the sticker component containing the click."""
    if not _valid_point_args(nx, ny, zoom_radius):
        return None
    h, w = raw_bgr.shape[:2]
    cx, cy, is_gpu = int(round(nx * (w - 1))), int(round(ny * (h - 1))), (registry.engine_mode == CVEngineMode.GPU)
    radii = [zoom_radius, max(0.055, zoom_radius * 0.58), min(0.32, zoom_radius * 1.55)]
    for rad in radii:
        half_px = max(48, int(round(min(h, w) * rad)))
        rx0, ry0, rx1, ry1 = max(0, cx - half_px), max(0, cy - half_px), min(w, cx + half_px), min(h, cy + half_px)
        rw, rh = rx1 - rx0, ry1 - ry0
        if rw < 24 or rh < 24:
            continue
        up_sc = min(3.5, max(1.0, (512.0 if is_gpu else 384.0) / float(max(rw, rh))))
        up_w, up_h = max(64, int(round(rw * up_sc))), max(64, int(round(rh * up_sc)))
        crop_up = cv2.resize(raw_bgr[ry0:ry1, rx0:rx1], (up_w, up_h), interpolation=cv2.INTER_CUBIC)
        l_ch, a_ch, b_ch = cv2.split(cv2.cvtColor(crop_up, cv2.COLOR_BGR2LAB))
        enh_bgr = cv2.addWeighted(crop_up, 0.55, cv2.cvtColor(cv2.merge([cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4)).apply(l_ch), a_ch, b_ch]), cv2.COLOR_LAB2BGR), 0.45, 0.0)
        px, py = max(0, min(up_w - 1, int(round((cx - rx0) * up_w / float(rw))))), max(0, min(up_h - 1, int(round((cy - ry0) * up_h / float(rh)))))
        nbr_blk = np.zeros((up_h, up_w), dtype=bool)
        for obj in existing_objects:
            bx0, by0, bx1, by1 = obj.bbox_norm
            if not (bx0 <= nx <= bx1 and by0 <= ny <= by1):
                ix0, iy0 = max(0, int(round((bx0 * w - rx0) * up_w / float(rw))) + 2), max(0, int(round((by0 * h - ry0) * up_h / float(rh))) + 2)
                ix1, iy1 = min(up_w, int(round((bx1 * w - rx0) * up_w / float(rw))) - 2), min(up_h, int(round((by1 * h - ry0) * up_h / float(rh))) - 2)
                if ix1 > ix0 and iy1 > iy0:
                    nbr_blk[iy0:iy1, ix0:ix1] = True
        lab_up = cv2.cvtColor(enh_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        border_m, bw_pad = np.zeros((up_h, up_w), dtype=bool), max(4, min(14, up_w // 18))
        border_m[:bw_pad, :] = border_m[-bw_pad:, :] = border_m[:, :bw_pad] = border_m[:, -bw_pad:] = True
        b_lab = lab_up[(border_m & (~nbr_blk)) if int((border_m & (~nbr_blk)).sum()) >= 24 else border_m]
        bright = b_lab[:, 0] >= np.percentile(b_lab[:, 0], 55.0)
        dist_lab = np.linalg.norm(lab_up - np.median(b_lab[bright] if bright.any() else b_lab, axis=0)[None, None, :], axis=2)
        seed_r = max(4, min(12, min(up_w, up_h) // 30))
        seed_p = dist_lab[max(0, py - seed_r) : min(up_h, py + seed_r + 1), max(0, px - seed_r) : min(up_w, px + seed_r + 1)]
        click_c = float(np.percentile(seed_p, 80.0)) if seed_p.size else 0.0
        if is_gpu:
            from backend.services.neural_diorama import _run_birefnet_single
            mods = registry.load_birefnet_only()
            with registry.gpu_lock:
                prob = _run_birefnet_single(mods["birefnet"], enh_bgr, mods["device"], size=1024)
            fused = np.maximum(prob, 0.55 * prob + 0.45 * np.clip((dist_lab - 8.0) / 22.0, 0.0, 1.0).astype(np.float32))
            fg_m, conf = (fused >= (0.36 if float(fused[py, px]) >= 0.36 else 0.28)) & (~nbr_blk), float(np.clip(fused[py, px], 0.55, 0.99))
        else:
            sat_up = cv2.cvtColor(enh_bgr, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32)
            lab_bin = ((dist_lab > max(10.0, click_c * 0.42)) | (sat_up > 24.0)) & (~nbr_blk)
            gc_m = np.full((up_h, up_w), cv2.GC_PR_BGD, dtype=np.uint8)
            gc_m[border_m | nbr_blk], gc_m[lab_bin] = cv2.GC_BGD, cv2.GC_PR_FGD
            cv2.circle(gc_m, (px, py), seed_r, int(cv2.GC_FGD), -1)
            try:
                cv2.grabCut(enh_bgr, gc_m, None, np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64), 3, cv2.GC_INIT_WITH_MASK)
                fg_m = ((gc_m == cv2.GC_FGD) | (gc_m == cv2.GC_PR_FGD)) & (~nbr_blk) & ((dist_lab > 7.5) | (sat_up > 18.0))
            except Exception:
                fg_m = lab_bin
            conf = float(min(0.95, max(0.55, click_c / 35.0)))
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(morph_mask(fg_m, cv2.MORPH_CLOSE, 5, ellipse=True).astype(np.uint8), connectivity=8)
        if n_lbl <= 1:
            continue
        chosen = int(labels[py, px])
        if chosen == 0:
            snap_r = max(12, int(round(min(up_w, up_h) * 0.08)))
            y0s, x0s = max(0, py - snap_r), max(0, px - snap_r)
            sub_l = labels[y0s : min(up_h, py + snap_r + 1), x0s : min(up_w, px + snap_r + 1)]
            nz_y, nz_x = np.where(sub_l > 0)
            if len(nz_x) > 0:
                bi = int(np.argmin((nz_x + x0s - px) ** 2 + (nz_y + y0s - py) ** 2))
                chosen = int(sub_l[nz_y[bi], nz_x[bi]])
        if chosen == 0:
            continue
        bx, by, bbw, bbh, area = cc_box(stats, chosen)
        sides = int(bx <= 2) + int(by <= 2) + int(bx + bbw >= up_w - 2) + int(by + bbh >= up_h - 2)
        if 45 <= area <= 0.84 * up_w * up_h and not (sides >= 3 and rad < radii[-1]):
            return np.where(labels == chosen, np.uint8(255), np.uint8(0)), conf, rx0, ry0, float(rw) / float(up_w), float(rh) / float(up_h)
    return None


def segment_sheet_point(
    *, job_id: str, file_id: str, image_path: Path, nx: float, ny: float, zoom_radius: float = 0.14, registry: Optional[ModelRegistry] = None
) -> PointSegmentResponse:
    """Locally crop & magnify around user click (nx, ny) to detect a missed sticker object."""
    if not _valid_point_args(nx, ny, zoom_radius):
        raise JobValidationError("点击坐标 (x, y) 必须为 [0, 1] 范围内的有限数值")
    reg = registry or ModelRegistry.instance()
    with _sheet_lock(image_path):
        if (cached := _load_sidecar(image_path)) is None:
            base = detect_sheet_objects(job_id=job_id, file_id=file_id, image_path=image_path, registry=reg)
            existing, engine, removed = list(base.objects), base.engine, []
        else:
            existing, engine, removed = _reindex(cached["objects"]), cached["engine"], list(cached["removed_bboxes"])
        miss = lambda msg: PointSegmentResponse(job_id=job_id, file_id=file_id, found=False, message=msg, added_object=None, objects=existing)
        raw_bgr = decode_image_with_exif(image_path.read_bytes())
        h, w = raw_bgr.shape[:2]
        if (res := _segment_zoomed_patch_at_point(raw_bgr, nx=nx, ny=ny, zoom_radius=zoom_radius, existing_objects=existing, registry=reg)) is None:
            return miss("该位置未检测到独立素材轮廓，请点击贴纸图案中心重试")
        comp_m, conf, rx0, ry0, sx, sy = res
        if (cand := _mask_to_object(comp_m, img_w=w, img_h=h, index=len(existing) + 1, source=SheetObjectSource.MANUAL_ZOOM, confidence=conf, offset_x=float(rx0), offset_y=float(ry0), scale_x=sx, scale_y=sy)) is None:
            return miss("局部放大轮廓过小，请贴近贴纸主体中心点击")
        if (dup := next((p for p in existing if bbox_iou(p.bbox_norm, cand.bbox_norm) >= 0.72), None)) is not None:
            return miss(f"该区域已对应素材 #{dup.index}，无需重复框选")
        updated = _reindex([*existing, cand])
        _save_sidecar(image_path, image_w=w, image_h=h, engine=engine, objects=updated, removed_bboxes=[rb for rb in removed if bbox_iou(rb, cand.bbox_norm) < 0.65])
        return PointSegmentResponse(job_id=job_id, file_id=file_id, found=True, message=f"已局部放大识别新增素材 #{updated[-1].index}", added_object=updated[-1], objects=updated)


def delete_sheet_object(*, job_id: str, file_id: str, image_path: Path, object_id: str) -> Optional[SheetObjectsResponse]:
    """Delete one detected object from a sheet's sidecar cache and record its bbox as dismissed."""
    with _sheet_lock(image_path):
        if (cached := _load_sidecar(image_path)) is None:
            return None
        objs = cached["objects"]
        if len(kept := [o for o in objs if o.object_id != object_id]) == len(objs):
            return None
        removed = list(cached["removed_bboxes"]) + [list(o.bbox_norm) for o in objs if o.object_id == object_id]
        kept, engine = _reindex(kept), cached["engine"]
        _save_sidecar(image_path, image_w=cached["image_w"], image_h=cached["image_h"], engine=engine, objects=kept, removed_bboxes=removed)
        return SheetObjectsResponse(job_id=job_id, file_id=file_id, image_w=cached["image_w"], image_h=cached["image_h"], engine=engine, objects=kept)
