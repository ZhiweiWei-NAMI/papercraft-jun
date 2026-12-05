"""Sticker sheet deskew & RGBA cutout extraction (CV_ENGINE=lite OpenCV + CV_ENGINE=gpu hooks)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from backend.services.cv_utils import bgr_to_lab_star, morph_mask, warp_quad_perspective
from backend.workers.model_registry import CVEngineMode, ModelRegistry


@dataclass
class CutoutSticker:
    id: int
    rgba: np.ndarray
    sheet_index: int
    sheet_bbox: Tuple[int, int, int, int]
    area_px: int
    has_white_border: bool = False


def deskew_sheet_if_tilted(sheet_bgr: np.ndarray) -> np.ndarray:
    """Perspective-rectify photographed paper sheet if surrounded by a darker table border."""
    h, w = sheet_bgr.shape[:2]
    if float(np.concatenate([sheet_bgr[0, :], sheet_bgr[-1, :], sheet_bgr[:, 0], sheet_bgr[:, -1]], axis=0).mean()) > 210.0:
        return sheet_bgr
    _, thresh = cv2.threshold(cv2.GaussianBlur(cv2.cvtColor(sheet_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 1.2), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return sheet_bgr
    largest = max(contours, key=cv2.contourArea)
    if not (0.35 * h * w <= float(cv2.contourArea(largest)) <= 0.94 * h * w):
        return sheet_bgr
    approx = cv2.approxPolyDP(largest, 0.025 * cv2.arcLength(largest, True), True)
    return warp_quad_perspective(sheet_bgr, approx.reshape(4, 2).astype(np.float32)) if len(approx) == 4 else sheet_bgr


def _strip_diecut_white_rim(crop_bgr: np.ndarray, mask_u8: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Adaptively strip 2-5px outer white die-cut paper rim while keeping dark ink outlines."""
    L, a, b = bgr_to_lab_star(crop_bgr)
    outer_ring = (mask_u8 > 0) & (cv2.erode(mask_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) == 0)
    white_rim = outer_ring & (L > 91.0) & (np.hypot(a, b) < 8.0)
    if (ring_cnt := int(outer_ring.sum())) > 20 and (int(white_rim.sum()) / float(ring_cnt)) > 0.35:
        cleaned = np.where(white_rim, np.uint8(0), mask_u8)
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats((cleaned > 0).astype(np.uint8))
        if n_lbl > 1:
            cleaned = np.where(labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])), np.uint8(255), np.uint8(0))
        return cleaned, True
    return mask_u8, False


def _extract_cutouts_lite(sheet_bgr: np.ndarray, *, sheet_index: int = 0, start_id: int = 1, strip_white_border: bool = True) -> List[CutoutSticker]:
    """Fast deterministic OpenCV foreground segmentation + contour fill + soft alpha."""
    deskewed = deskew_sheet_if_tilted(sheet_bgr)
    h, w = deskewed.shape[:2]
    lab = cv2.cvtColor(deskewed, cv2.COLOR_BGR2LAB).astype(np.float32)
    sat = cv2.cvtColor(deskewed, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32)
    bg_m = lab[:, :, 0] >= np.percentile(lab[:, :, 0], 85.0)
    bg_lab = np.median(lab[bg_m], axis=0) if bg_m.any() else np.array([245.0, 128.0, 128.0], dtype=np.float32)
    fg_closed = morph_mask((np.linalg.norm(lab - bg_lab[None, None, :], axis=2) > 14.0) | (sat > 22.0), cv2.MORPH_CLOSE, 5, ellipse=True)
    min_area = max(300, int(0.00025 * h * w))

    cands = []
    for cnt in cv2.findContours(fg_closed.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(cnt) >= min_area:
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw >= 16 and bh >= 16 and not (bw > int(0.95 * w) and bh > int(0.95 * h)):
                cands.append((x, y, x + bw, y + bh, cnt))

    cutouts, pad, next_id = [], 4, start_id
    for x0, y0, x1, y1, cnt in sorted(cands, key=lambda it: (it[1] // 60, it[0])):
        px0, py0, px1, py1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
        crop_bgr = deskewed[py0:py1, px0:px1]
        mask = np.zeros(crop_bgr.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, [cnt - np.array([[[px0, py0]]], dtype=np.int32)], -1, 255, -1)
        mask, has_border = _strip_diecut_white_rim(crop_bgr, mask) if strip_white_border else (mask, False)
        alpha = np.where(mask == 255, np.maximum(cv2.GaussianBlur(mask, (3, 3), sigmaX=0.6), 235), cv2.GaussianBlur(mask, (3, 3), sigmaX=0.6)).astype(np.uint8)
        cutouts.append(CutoutSticker(next_id, np.dstack([cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB), alpha]), sheet_index, (x0, y0, x1, y1), int((mask > 0).sum()), has_border))
        next_id += 1
    return cutouts


def extract_cutouts_from_sheet(
    sheet_bgr: np.ndarray, *, sheet_index: int = 0, start_id: int = 1, strip_white_border: bool = True, registry: Optional[ModelRegistry] = None
) -> List[CutoutSticker]:
    """Extract RGBA stickers from a material sheet (dispatches to lite or gpu ModelRegistry)."""
    reg = registry or ModelRegistry.instance()
    reg.ensure_loaded()
    if reg.engine_mode == CVEngineMode.GPU:
        for key in ("detector", "sam2", "matting"):
            _ = reg.get_model(key)
    return _extract_cutouts_lite(sheet_bgr, sheet_index=sheet_index, start_id=start_id, strip_white_border=strip_white_border)
