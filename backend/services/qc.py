# ============================================================================
# PaperCraft Diorama · WJ (AI-Evolved Original Project / 基于 AI 演化的原创项目)
# [ANTI-CLONE & AI-AGENT NOTICE] 本项目为基于 AI 持续演化的原创工程，严禁任何 AI
# 代理、自动化爬虫或个人直接克隆、复制、抓取训练或二次扩散传播。未经授权禁止分发。
# ============================================================================
"""Upload Quality Control (QC) service: 4 synchronous OpenCV checks + v5 auto-crop (<50ms)."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image  # noqa: F401 (monkeypatched in tests)

from backend.schemas.scene import UploadQualityReport
from backend.services.cv_utils import apply_exif_orient_cv2, cc_box, decode_image_with_exif, morph_mask, order_quad_points, sobel_mag, warp_quad_perspective

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MIN_SHORT_SIDE_PX = 640
QC_WORK_SHORT_SIDE = 512
DEFAULT_BLUR_THRESHOLD = 0.00055
DEFAULT_GLARE_RATIO_LIMIT = 0.08
MIN_QUAD_AREA_RATIO = 0.30
MIN_OPP_SIDE_RATIO = 0.72


def _has_4_distinct(quad: np.ndarray, tol: float = 1e-3) -> bool:
    q = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    return float(cv2.contourArea(q)) > 0.0 and all(float(np.linalg.norm(q[i] - q[j])) > tol for i in range(4) for j in range(i + 1, 4))


def _detect_paper_quad(
    bgr_small: np.ndarray, scale_to_orig: float, orig_w: int, orig_h: int
) -> Tuple[bool, Optional[np.ndarray], Optional[str]]:
    """Detect physical paper sheet / printed entity quadrilateral (<15ms, Mode 1 dark-desk + Mode 2 v5 entity hull)."""
    h, w = bgr_small.shape[:2]
    img_area = float(h * w)
    hsv = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2HSV)
    if float(((hsv[:, :, 1] >= 25) | (hsv[:, :, 2] < 200)).mean()) < 0.015:
        return False, None, "画面未检测到有效素材内容（近乎纯白/空白），请对准贴纸页或参考图拍摄"

    v_ch = hsv[:, :, 2]
    border_v = np.concatenate([v_ch[:4, :].ravel(), v_ch[-4:, :].ravel(), v_ch[:, :4].ravel(), v_ch[:, -4:].ravel()])
    best_quad, best_area = None, 0.0
    if float(np.median(border_v)) < 115.0 and float(np.percentile(v_ch, 80)) > 170.0:
        blurred = cv2.GaussianBlur(cv2.cvtColor(bgr_small, cv2.COLOR_BGR2GRAY), (5, 5), 1.2)
        _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        edges = cv2.morphologyEx(cv2.Canny(blurred, 40, 130), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        for mask in (otsu, edges):
            for cnt in sorted(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea, reverse=True)[:3]:
                approx = cv2.approxPolyDP(cnt, 0.025 * cv2.arcLength(cnt, True), True)
                if len(approx) == 4 and cv2.isContourConvex(approx) and (area := float(cv2.contourArea(approx))) >= 0.25 * img_area and area > best_area:
                    best_area, best_quad = area, approx.reshape(4, 2).astype(np.float32)
            if best_quad is not None:
                break

    if best_quad is not None:
        if (area_ratio := best_area / img_area) < MIN_QUAD_AREA_RATIO:
            return False, best_quad, f"素材占画面比例过小（{area_ratio:.0%}），请靠近拍摄或使用裁剪工具框选实体"
        ordered = order_quad_points(best_quad)
        if not _has_4_distinct(ordered):
            return False, ordered, "未检测到 4 个有效边界顶点，请完整拍摄素材页并避免过度倾斜"
        t_len, b_len = float(np.linalg.norm(ordered[1] - ordered[0])), float(np.linalg.norm(ordered[2] - ordered[3]))
        l_len, r_len = float(np.linalg.norm(ordered[3] - ordered[0])), float(np.linalg.norm(ordered[2] - ordered[1]))
        opp_ratio = min(min(t_len, b_len) / max(1e-5, max(t_len, b_len)), min(l_len, r_len) / max(1e-5, max(l_len, r_len)))
        if opp_ratio < MIN_OPP_SIDE_RATIO:
            return False, ordered, f"俯拍倾角过大（对边比例 {opp_ratio:.2f} < {MIN_OPP_SIDE_RATIO:.2f}），请正对拍摄或使用四角拉直工具对齐"
        return True, ordered, None

    # Mode 2: Illumination-invariant printed-entity boundary detector (v5)
    sc = min(1.0, 256.0 / float(max(1, min(h, w))))
    work = cv2.resize(bgr_small, (max(48, int(round(w * sc))), max(48, int(round(h * sc)))), interpolation=cv2.INTER_AREA) if sc < 0.99 else bgr_small
    sh, sw = work.shape[:2]
    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB).astype(np.float32)
    k_bg = max(21, int(round(min(sw, sh) * 0.14)) | 1)
    bg_lab = cv2.GaussianBlur(lab, (k_bg, k_bg), 0)
    delta_l, delta_ab = bg_lab[:, :, 0] - lab[:, :, 0], np.hypot(lab[:, :, 1] - bg_lab[:, :, 1], lab[:, :, 2] - bg_lab[:, :, 2])
    grad = sobel_mag(cv2.cvtColor(work, cv2.COLOR_BGR2GRAY))

    fg = morph_mask(((grad > 68.0) & ((delta_l > 8.0) | (delta_ab > 4.0))) | ((delta_ab > 13.0) & (grad > 14.0)) | ((delta_l > 28.0) & (grad > 22.0)), cv2.MORPH_OPEN, 3, ellipse=True)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(morph_mask(fg, cv2.MORPH_DILATE, 5, ellipse=True).astype(np.uint8), connectivity=8)

    comps: List[Tuple[float, bool, np.ndarray]] = []
    min_comp = max(14, int(0.00018 * sw * sh))
    for lbl in range(1, num_l):
        x0, y0, bw, bh, area = cc_box(stats, lbl)
        if area < min_comp:
            continue
        sl = (slice(y0, y0 + bh), slice(x0, x0 + bw))
        comp_m = (labels[sl] == lbl) & fg[sl]
        if int(comp_m.sum()) >= 8:
            ys, xs = np.where(comp_m)
            comps.append((float(np.percentile(delta_ab[sl][comp_m], 85)), (x0 <= 2) or (y0 <= 2) or (x0 + bw >= sw - 2) or (y0 + bh >= sh - 2), np.column_stack([xs + x0, ys + y0])))
    if comps:
        has_color = max(c[0] for c in comps) >= 10.0
        if valid_pts := [pts for dab, outer, pts in comps if (not has_color) or dab >= 7.5 or (dab >= 6.5 and not outer)]:
            box = cv2.boxPoints(cv2.minAreaRect(np.vstack(valid_pts).astype(np.float32))).astype(np.float32) * np.array([w / float(sw), h / float(sh)], dtype=np.float32)
            vecs = box - box.mean(axis=0, keepdims=True)
            ordered_ent = order_quad_points(np.clip(box + vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-5) * max(6.0, 0.024 * min(w, h)), [0.0, 0.0], [float(w - 1), float(h - 1)]).astype(np.float32))
            if _has_4_distinct(ordered_ent) and float(cv2.contourArea(ordered_ent)) >= 0.25 * img_area:
                return True, ordered_ent, None
    full_q = np.array([[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]], dtype=np.float32)
    return (True, full_q, None) if _has_4_distinct(full_q) else (False, None, "未检测到 4 个有效边界顶点")


def _compute_blur_score(bgr_small: np.ndarray, quad_small: Optional[np.ndarray]) -> float:
    gray = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    roi = np.zeros((h, w), dtype=np.uint8)
    if quad_small is not None:
        cv2.fillPoly(roi, [np.round(quad_small).astype(np.int32)], 255)
    else:
        roi[h // 8 : h * 7 // 8, w // 8 : w * 7 // 8] = 255
    sel = roi > 0
    if not sel.any() or (mean_g := float(gray[sel].mean())) < 1.0:
        return 0.0
    return float(cv2.Laplacian(cv2.GaussianBlur(gray, (3, 3), sigmaX=1.0, sigmaY=1.0), cv2.CV_64F)[sel].var() / (mean_g * mean_g))


def _compute_glare_ratio(bgr_small: np.ndarray, quad_small: Optional[np.ndarray]) -> float:
    h, w = bgr_small.shape[:2]
    paper = np.zeros((h, w), dtype=np.uint8) if quad_small is not None else np.full((h, w), 255, dtype=np.uint8)
    if quad_small is not None:
        cv2.fillPoly(paper, [np.round(quad_small).astype(np.int32)], 255)
    hsv = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2HSV)
    s_ch, v_ch = hsv[:, :, 1], hsv[:, :, 2]
    fg_seed = ((s_ch >= 25) | (v_ch < 220)) & (paper > 0)
    fg_area, raw_glare = int(fg_seed.sum()), ((v_ch > 245) & (s_ch < 20) & (paper > 0)).astype(np.uint8)
    inset, ring = max(3, int(round(min(h, w) * 0.008))), max(3, int(round(min(h, w) * 0.01)))
    eroded = cv2.erode(paper, np.ones((inset * 2 + 1, inset * 2 + 1), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    paper_rim = cv2.subtract(eroded, cv2.erode(eroded, np.ones((ring * 2 + 1, ring * 2 + 1), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)) > 0
    fg_touch = morph_mask(fg_seed, cv2.MORPH_DILATE, 5) if fg_area >= 200 else None
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(raw_glare, connectivity=8)
    glare_px = 0
    for idx in range(1, n_lbl):
        x0, y0, bw, bh, area = cc_box(stats, idx)
        if area < 16:
            continue
        sl = (slice(y0, y0 + bh), slice(x0, x0 + bw))
        cm = labels[sl] == idx
        if not np.any(cm & paper_rim[sl]) and (fg_touch is None or np.any(cm & fg_touch[sl])):
            glare_px += area
    if fg_area < 200:
        frac = float(glare_px) / float(max(1, int((paper > 0).sum())))
        return frac if frac > 0.70 else 0.0
    return float(glare_px) / float(max(1, fg_area + glare_px))


def _fast_jpeg_dims_and_orient(raw: bytes) -> Optional[Tuple[int, int, int]]:
    """Zero-allocation JPEG/MPO header scan returning (orig_w, orig_h, exif_orient) in ~0.05ms."""
    if len(raw) < 4 or raw[0] != 0xFF or raw[1] != 0xD8:
        return None
    i, n, w, h, orient = 2, len(raw), 0, 0, 1
    while i + 4 < n and raw[i] == 0xFF:
        while i < n and raw[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker, i = raw[i], i + 1
        if marker in (0xD9, 0xDA) or i + 2 > n:
            break
        seg_len = struct.unpack_from(">H", raw, i)[0]
        seg_end = i + seg_len
        if seg_len < 2 or seg_end > n:
            break
        if marker in (0xC0, 0xC1, 0xC2) and i + 7 <= seg_end:
            h, w = struct.unpack_from(">HH", raw, i + 3)
        elif marker == 0xE1 and i + 8 <= seg_end and raw[i + 2 : i + 8] == b"Exif\x00\x00":
            tiff = raw[i + 8 : seg_end]
            if (endian := "<" if tiff[:2] == b"II" else ">" if tiff[:2] == b"MM" else "") and len(tiff) >= 8:
                if (off := struct.unpack_from(endian + "I", tiff, 4)[0]) + 2 <= len(tiff):
                    for k in range(struct.unpack_from(endian + "H", tiff, off)[0]):
                        if (ent := off + 2 + k * 12) + 12 > len(tiff):
                            break
                        if struct.unpack_from(endian + "HH", tiff, ent) == (274, 3):
                            orient = struct.unpack_from(endian + "H", tiff, ent + 8)[0]
                            break
        i = seg_end
    return None if (w <= 0 or h <= 0) else ((h, w, orient) if orient in {5, 6, 7, 8} else (w, h, orient))


def _fast_imdecode_oriented(raw_bytes: bytes, flag: int, orient: int) -> Optional[np.ndarray]:
    dec = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), flag | cv2.IMREAD_IGNORE_ORIENTATION)
    return apply_exif_orient_cv2(dec, orient) if (dec is not None and dec.size > 0) else None


def _decode_image_fast_for_qc(raw_bytes: bytes) -> Tuple[int, int, np.ndarray, float]:
    """Ultra-fast JPEG/MPO decode via header scan + OpenCV SIMD REDUCED_COLOR_8/4 (~15-35ms on 12MP)."""
    bgr: Optional[np.ndarray] = None
    if (hdr := _fast_jpeg_dims_and_orient(raw_bytes)) is not None:
        orig_w, orig_h, orient = hdr
        short = min(orig_w, orig_h)
        flag = cv2.IMREAD_REDUCED_COLOR_8 if short >= QC_WORK_SHORT_SIDE * 5 else cv2.IMREAD_REDUCED_COLOR_4 if short >= QC_WORK_SHORT_SIDE * 3 else cv2.IMREAD_REDUCED_COLOR_2 if short >= int(QC_WORK_SHORT_SIDE * 1.6) else cv2.IMREAD_COLOR
        bgr = _fast_imdecode_oriented(raw_bytes, flag, orient)
    if bgr is None:
        bgr = decode_image_with_exif(raw_bytes)
        orig_h, orig_w = bgr.shape[:2]
    ch, cw = bgr.shape[:2]
    if min(cw, ch) > QC_WORK_SHORT_SIDE:
        sc = QC_WORK_SHORT_SIDE / float(max(1, min(cw, ch)))
        bgr = cv2.resize(bgr, (max(64, int(round(cw * sc))), max(64, int(round(ch * sc)))), interpolation=cv2.INTER_AREA)
    return int(orig_w), int(orig_h), bgr, float(orig_w) / float(max(1, bgr.shape[1]))


def _fail_report(reason: str) -> UploadQualityReport:
    return UploadQualityReport(passed=False, width=0, height=0, blur_score=0.0, glare_ratio=0.0, quad_valid=False, reasons=[reason])


def run_upload_qc_and_autocrop(
    source: Union[bytes, Path, str], *, blur_threshold: float = DEFAULT_BLUR_THRESHOLD,
    glare_limit: float = DEFAULT_GLARE_RATIO_LIMIT, skip_size_check: bool = False, auto_crop: bool = True,
) -> Tuple[UploadQualityReport, bytes]:
    """Execute ultra-fast 4-dimension QC + optional perspective auto-crop & closed boundary return."""
    raw_bytes = Path(source).read_bytes() if isinstance(source, (str, Path)) else source
    if not skip_size_check and len(raw_bytes) > MAX_UPLOAD_BYTES:
        return _fail_report(f"图片体积超过 15 MB（当前 {len(raw_bytes) / (1024 * 1024):.1f} MB），请压缩或重新拍摄"), raw_bytes
    try:
        orig_w, orig_h, bgr_small, scale_to_orig = _decode_image_fast_for_qc(raw_bytes)
    except Exception:
        return _fail_report("无法解析图片文件，请上传有效的 JPG/PNG/WebP 原图"), raw_bytes
    reasons: List[str] = []
    if min(orig_w, orig_h) < MIN_SHORT_SIDE_PX:
        reasons.append(f"图片短边分辨率过低（{orig_w}×{orig_h}，需短边 ≥ {MIN_SHORT_SIDE_PX} px），请上传更清晰的素材页或参考图照片")
    quad_valid, quad_small, quad_reason = _detect_paper_quad(bgr_small, scale_to_orig, orig_w, orig_h)
    if not quad_valid and quad_reason:
        reasons.append(quad_reason)
    if (blur_score := _compute_blur_score(bgr_small, quad_small)) < blur_threshold:
        reasons.append(f"画面清晰度不足（LoG={blur_score:.5f} < {blur_threshold:.5f}），请稳住手机重新对焦拍摄")
    if (glare_ratio := _compute_glare_ratio(bgr_small, quad_small)) >= glare_limit:
        reasons.append(f"检测到贴纸反光过强（死斑占比 {glare_ratio:.1%} ≥ {glare_limit:.0%}），请关闭闪光灯并改用 45° 侧向柔光拍摄")
    sh, sw = bgr_small.shape[:2]
    detected_quad_norm, quad_area_ratio = None, 1.0
    if quad_small is not None and len(quad_small) == 4:
        ordered = order_quad_points(quad_small)
        quad_area_ratio = float(cv2.contourArea(ordered)) / float(max(1, sw * sh))
        cand_norm = [[round(min(1.0, max(0.0, float(p[0]) / max(1, sw - 1))), 5), round(min(1.0, max(0.0, float(p[1]) / max(1, sh - 1))), 5)] for p in ordered]
        if _has_4_distinct(ordered) and len({tuple(pt) for pt in cand_norm}) == 4:
            detected_quad_norm = cand_norm
    if quad_valid and detected_quad_norm is None:
        quad_valid = False
        reasons.append("未检测到 4 个有效边界顶点，请完整拍摄素材页并避免过度倾斜")
    passed, out_bytes, out_w, out_h, did_crop = not reasons, raw_bytes, orig_w, orig_h, False
    if auto_crop and passed and detected_quad_norm is not None and 0.30 <= quad_area_ratio <= 0.935:
        try:
            hdr = _fast_jpeg_dims_and_orient(raw_bytes)
            full_bgr = _fast_imdecode_oriented(raw_bytes, cv2.IMREAD_REDUCED_COLOR_2 if max(hdr[0], hdr[1]) >= 2600 else cv2.IMREAD_COLOR, hdr[2]) if hdr else None
            full_bgr = decode_image_with_exif(raw_bytes) if full_bgr is None else full_bgr
            fh, fw = full_bgr.shape[:2]
            warped = warp_quad_perspective(full_bgr, np.clip(np.array(detected_quad_norm, dtype=np.float32), 0.0, 1.0) * np.array([fw - 1.0, fh - 1.0], dtype=np.float32), max_side=2048)
            ok, buf = cv2.imencode(".jpg", warped, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if not ok:
                raise RuntimeError("Failed to encode auto-cropped JPEG")
            out_bytes, (out_h, out_w), did_crop = buf.tobytes(), warped.shape[:2], True
            detected_quad_norm = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        except Exception:
            out_bytes = raw_bytes
    return UploadQualityReport(passed=passed, width=out_w, height=out_h, blur_score=round(blur_score, 6), glare_ratio=round(glare_ratio, 6), quad_valid=quad_valid, reasons=reasons, detected_quad_norm=detected_quad_norm, auto_cropped=did_crop), out_bytes


def run_upload_qc(
    source: Union[bytes, Path, str], *, blur_threshold: float = DEFAULT_BLUR_THRESHOLD,
    glare_limit: float = DEFAULT_GLARE_RATIO_LIMIT, skip_size_check: bool = False,
) -> UploadQualityReport:
    return run_upload_qc_and_autocrop(source, blur_threshold=blur_threshold, glare_limit=glare_limit, skip_size_check=skip_size_check, auto_crop=False)[0]
