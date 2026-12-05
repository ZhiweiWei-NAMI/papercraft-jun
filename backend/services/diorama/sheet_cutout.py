# ============================================================================
# PaperCraft Diorama · WJ (AI-Evolved Original Project / 基于 AI 演化的原创项目)
# 欢迎个人学习、技术交流与研究使用；未经授权请勿用于商业用途。详见 NOTICE.md。
# ============================================================================
"""Blank card alignment, glare repair, and neural sticker sheet cutout extraction."""

from __future__ import annotations

import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from backend.services.cutout import CutoutSticker, deskew_sheet_if_tilted
from backend.services.cv_utils import (
    bbox_iou,
    bgr_to_lab_star,
    border_touching_labels,
    decode_image_with_exif,
    lab_delta_e,
    lab_star_to_bgr,
    morph_mask,
    resize_max_side,
    sobel_mag,
)
from backend.services.diorama.common import _is_fast_mode
from backend.services.diorama.models import _aliked_lightglue_match, _run_birefnet_single, _run_birefnet_tiled
from backend.services.harmonize import (
    decontaminate_cutout_edges,
    flatten_sheet_illumination,
    harmonize_sheet_to_cardstock,
    tame_pet_specular,
)

def _shift_scan_half_lab(ref_bgr: np.ndarray, blank_bgr: np.ndarray, *, use_sobel: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Half-res 3x3 shift-tolerant Lab min-dE + Sobel-grad (or 11x11 gray) NCC scan."""
    rh, rw = ref_bgr.shape[:2]
    r_lab, b_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32), cv2.cvtColor(blank_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    sw, sh = max(64, rw // 2), max(64, rh // 2)
    rl, bl = cv2.resize(r_lab, (sw, sh), interpolation=cv2.INTER_AREA), cv2.resize(b_lab, (sw, sh), interpolation=cv2.INTER_AREA)
    rg = cv2.resize(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    bg = cv2.resize(cv2.cvtColor(blank_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    min_de, max_ncc = np.full((sh, sw), 999.0, dtype=np.float32), np.full((sh, sw), -1.0, dtype=np.float32)

    if use_sobel:
        ax, ay = cv2.Sobel(rg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(rg, cv2.CV_32F, 0, 1, ksize=3)
        bx, by = cv2.Sobel(bg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(bg, cv2.CV_32F, 0, 1, ksize=3)
        ea = cv2.boxFilter(ax * ax + ay * ay, -1, (9, 9))
    else:
        mr = cv2.boxFilter(rg, -1, (11, 11))
        vr = np.maximum(0.0, cv2.boxFilter(rg * rg, -1, (11, 11)) - mr * mr)

    for dy in (-2, 0, 2):
        for dx in (-2, 0, 2):
            M_s = np.float32([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]])
            bls = bl if (dx == 0 and dy == 0) else cv2.warpAffine(bl, M_s, (sw, sh), borderMode=cv2.BORDER_REPLICATE)
            min_de = np.minimum(min_de, lab_delta_e(rl, bls))
            if use_sobel:
                bxs = bx if (dx == 0 and dy == 0) else cv2.warpAffine(bx, M_s, (sw, sh), borderMode=cv2.BORDER_REPLICATE)
                bys = by if (dx == 0 and dy == 0) else cv2.warpAffine(by, M_s, (sw, sh), borderMode=cv2.BORDER_REPLICATE)
                eb = cv2.boxFilter(bxs * bxs + bys * bys, -1, (9, 9))
                max_ncc = np.maximum(max_ncc, cv2.boxFilter(ax * bxs + ay * bys, -1, (9, 9)) / (np.sqrt(np.maximum(0.0, ea * eb)) + 16.0))
            else:
                bgs = bg if (dx == 0 and dy == 0) else cv2.warpAffine(bg, M_s, (sw, sh), borderMode=cv2.BORDER_REPLICATE)
                mb = cv2.boxFilter(bgs, -1, (11, 11))
                vb = np.maximum(0.0, cv2.boxFilter(bgs * bgs, -1, (11, 11)) - mb * mb)
                max_ncc = np.maximum(max_ncc, (cv2.boxFilter(rg * bgs, -1, (11, 11)) - mr * mb) / (np.sqrt(vr * vb) + 40.0))
    return min_de, max_ncc, rl, bl, r_lab, b_lab


def _isolate_and_align_blank_card(ref_bgr_raw: np.ndarray, blank_bgr_raw: np.ndarray, mods: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Segment architectural shell from blank_scene_card, align onto reference, and crop architectural canvas."""
    device, birefnet = mods["device"], mods["birefnet"]
    blank_flat = flatten_sheet_illumination(blank_bgr_raw)
    prob_flat, prob_raw = _run_birefnet_single(birefnet, blank_flat, device), _run_birefnet_single(birefnet, blank_bgr_raw, device)
    blank_prob = np.where((prob_flat >= 0.38) & (prob_raw >= 0.25), np.maximum(prob_flat, prob_raw), np.minimum(prob_flat, prob_raw)).astype(np.float32)

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats((blank_prob >= 0.44).astype(np.uint8), connectivity=8)
    if n_lbl > 1:
        blank_prob = np.where(morph_mask(labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])), cv2.MORPH_DILATE, 7), blank_prob, 0.0)

    pts_b, pts_r = _aliked_lightglue_match(mods["aliked"], mods["lightglue"], device, blank_flat, ref_bgr_raw, src_mask=(blank_prob >= 0.30).astype(np.uint8) * 255)
    rh_raw, rw_raw = ref_bgr_raw.shape[:2]
    H_mat: Optional[np.ndarray] = None
    if len(pts_b) >= 8:
        H_c, inl = cv2.findHomography(pts_b, pts_r, cv2.USAC_MAGSAC, 4.5)
        if H_c is not None and inl is not None and int(inl.sum()) >= 8 and 0.20 <= float(np.linalg.det(H_c[:2, :2])) <= 5.0 and abs(H_c[2, 0]) < 2e-3 and abs(H_c[2, 1]) < 2e-3:
            H_mat = H_c
    if H_mat is None and len(pts_b) >= 4 and (A_c := cv2.estimateAffinePartial2D(pts_b, pts_r, method=cv2.RANSAC, ransacReprojThreshold=5.0)[0]) is not None:
        H_mat = np.vstack([A_c, [0.0, 0.0, 1.0]])
    H_mat = H_mat if H_mat is not None else np.eye(3, dtype=np.float64)

    warped_alpha = cv2.warpPerspective(blank_prob, H_mat, (rw_raw, rh_raw), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    warped_blank = cv2.warpPerspective(blank_flat, H_mat, (rw_raw, rh_raw), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ys, xs = np.where(warped_alpha >= 0.35)
    pad = max(8, int(round(min(rw_raw, rh_raw) * 0.012)))
    rx0, ry0, rx1, ry1 = (0, 0, rw_raw, rh_raw) if len(xs) < 64 else (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad), min(rw_raw, int(xs.max()) + 1 + pad), min(rh_raw, int(ys.max()) + 1 + pad))

    ref_crop, blank_crop, alpha_crop = ref_bgr_raw[ry0:ry1, rx0:rx1].copy(), warped_blank[ry0:ry1, rx0:rx1].copy(), warped_alpha[ry0:ry1, rx0:rx1].copy()
    max_side = 1024 if _is_fast_mode() else 1440
    ref_crop, sc = resize_max_side(ref_crop, max_side)
    if sc < 1.0:
        nh, nw = ref_crop.shape[:2]
        blank_crop = cv2.resize(blank_crop, (nw, nh), interpolation=cv2.INTER_AREA)
        alpha_crop = cv2.resize(alpha_crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return ref_crop, blank_crop, alpha_crop, np.array([rx0, ry0, rx1, ry1], dtype=np.int32)


def _repair_blank_card_glare_and_exterior_mask(
    ref_crop_harm: np.ndarray, aligned_blank_harm: np.ndarray, blank_alpha_f: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Repair localized blank-card specular glare and extract unchanged exterior shell mask."""
    rh, rw = ref_crop_harm.shape[:2]
    shell_mask = blank_alpha_f >= 0.35
    if not shell_mask.any():
        return aligned_blank_harm.copy(), np.zeros((rh, rw), dtype=bool)

    min_de_s, hp_ncc_s, _, _, r_lab, b_lab = _shift_scan_half_lab(ref_crop_harm, aligned_blank_harm, use_sobel=True)
    hp_ncc, min_shift_de = cv2.resize(hp_ncc_s, (rw, rh), interpolation=cv2.INTER_LINEAR), cv2.resize(min_de_s, (rw, rh), interpolation=cv2.INTER_LINEAR)
    L_ref, L_blank = r_lab[:, :, 0] / 2.55, b_lab[:, :, 0] / 2.55
    C_ref, C_blank = np.hypot(r_lab[:, :, 1] - 128.0, r_lab[:, :, 2] - 128.0), np.hypot(b_lab[:, :, 1] - 128.0, b_lab[:, :, 2] - 128.0)
    shell_f = shell_mask.astype(np.float32)
    L_b_loc = cv2.GaussianBlur(L_blank * shell_f, (35, 35), 10.0) / np.maximum(cv2.GaussianBlur(shell_f, (35, 35), 10.0), 1e-3)

    glare_open = morph_mask(shell_mask & ((L_blank - L_ref) > 7.5) & (hp_ncc >= 0.38) & (L_b_loc < 78.0) & (C_blank < 18.0) & (C_ref < 18.0), cv2.MORPH_OPEN, 3)
    glare_filled = glare_open.copy()
    if glare_open.any():
        glare_union = glare_open | (morph_mask(glare_open, cv2.MORPH_DILATE, 25) & shell_mask & ((L_blank - L_ref) > 7.5) & (L_b_loc < 78.0) & (L_ref < 56.0) & (C_ref < 18.0) & (C_blank < 18.0))
        n_gc, gc_lbls = cv2.connectedComponents(glare_union.astype(np.uint8), connectivity=8)
        if n_gc > 1 and (seed_lbls := set(np.unique(gc_lbls[glare_open])) - {0}):
            glare_filled = np.isin(gc_lbls, list(seed_lbls))
        glare_filled = morph_mask(glare_filled, cv2.MORPH_CLOSE, 9) & shell_mask & (L_b_loc < 78.0)

    repaired_blank = aligned_blank_harm.copy()
    if glare_filled.any():
        glare_dil = morph_mask(glare_filled, cv2.MORPH_DILATE, 7) & shell_mask & (L_b_loc < 80.0)
        w = np.where(shell_mask, np.clip(cv2.GaussianBlur(glare_dil.astype(np.float32), (15, 15), 4.0) * 0.96, 0.0, 1.0), 0.0)[:, :, None]
        repaired_blank = cv2.cvtColor(np.clip(np.round(b_lab * (1.0 - w) + r_lab * w), 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

    ext_raw = shell_mask & (((hp_ncc >= 0.52) & ((min_shift_de < 11.5) | ((L_ref < 56.0) & (C_ref < 15.0)))) | (glare_filled & (L_ref < 56.0) & (C_ref < 15.0)))
    return repaired_blank, morph_mask(ext_raw, cv2.MORPH_CLOSE, 3) & shell_mask


def _is_divider_or_glare_artifact(crop_bgr: np.ndarray, alpha_u8: np.ndarray, *, sheet_area: int) -> bool:
    """Filter out printed dashed divider lines, tiny floor labels, and pure PET glare streaks."""
    fg = alpha_u8 >= 96
    area_px, (h, w) = int(fg.sum()), crop_bgr.shape[:2]
    if area_px < max(70, int(0.00009 * sheet_area)) or max(h, w) < 12:
        return True
    L_s, a_s, b_s = bgr_to_lab_star(crop_bgr)
    L_fg, C_fg = L_s[fg], np.hypot(a_s[fg], b_s[fg])
    c_p90, l_med, ink_frac = float(np.percentile(C_fg, 90.0)), float(np.median(L_fg)), float((L_fg < 48.0).mean())
    if l_med > 82.0 and c_p90 < 8.5 and ink_frac < 0.035:
        return True
    if c_p90 < 16.0:
        short_side, fill = max(1, min(h, w)), float(area_px) / float(max(1, h * w))
        max_r = float(cv2.distanceTransform(fg.astype(np.uint8), cv2.DIST_L2, 3).max())
        if (short_side <= 11 and float(max(h, w)) / short_side >= 2.5) or (fill < 0.16 and max_r <= 3.6) or (c_p90 < 11.5 and area_px < 360 and l_med < 70.0 and max_r <= 4.6) or (c_p90 < 10.0 and ink_frac < 0.04 and l_med > 55.0 and fill < 0.50):
            return True
    return False


def _compute_specular_bridge_mask(
    bgr: np.ndarray, fg_prob: np.ndarray, *, l_thresh: float = 86.0, c_thresh: float = 8.5, ink_thresh: float = 30.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Detect pure PET specular-glare bridges while protecting closed-ink white painted interiors."""
    L_star, a_star, b_star = bgr_to_lab_star(bgr)
    C_star = np.hypot(a_star, b_star).astype(np.float32)
    grad_mag = sobel_mag(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32))
    raw_glare = (L_star > l_thresh) & (C_star < c_thresh) & (grad_mag < ink_thresh)
    if not raw_glare.any():
        return raw_glare, L_star, C_star, grad_mag

    ink_closed = morph_mask(((L_star < 52.0) | (grad_mag >= ink_thresh)) & (fg_prob >= 0.12), cv2.MORPH_CLOSE, 3)
    n_op, op_lbls, op_st, _ = cv2.connectedComponentsWithStats((~ink_closed).astype(np.uint8), connectivity=4)
    enclosed = np.zeros(bgr.shape[:2], dtype=bool)
    if n_op > 1:
        border_lbls, max_a, low_p = border_touching_labels(op_lbls), int(0.18 * bgr.shape[0] * bgr.shape[1]), fg_prob < 0.22
        for ol in range(1, n_op):
            if ol in border_lbls or int(op_st[ol, cv2.CC_STAT_AREA]) > max_a:
                continue
            x0, y0, wo, ho = (int(op_st[ol, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
            sl = (slice(y0, y0 + ho), slice(x0, x0 + wo))
            sub_m = op_lbls[sl] == ol
            if float(low_p[sl][sub_m].mean()) <= 0.20:
                enclosed[sl] |= sub_m
    return raw_glare & (~enclosed), L_star, C_star, grad_mag


def _valid_ink_seeds(
    lbls: np.ndarray, stats: np.ndarray, n_lbl: int, sub_L: np.ndarray, sub_C: np.ndarray, *, min_sa: int, min_long: int, min_short: int = 0
) -> List[int]:
    return [
        lb for lb in range(1, n_lbl)
        if int(stats[lb, cv2.CC_STAT_AREA]) >= min_sa
        and max(int(stats[lb, cv2.CC_STAT_WIDTH]), int(stats[lb, cv2.CC_STAT_HEIGHT])) >= min_long
        and min(int(stats[lb, cv2.CC_STAT_WIDTH]), int(stats[lb, cv2.CC_STAT_HEIGHT])) >= min_short
        and (int((sub_L[lbls == lb] < 58.0).sum()) >= 6 or float(np.percentile(sub_C[lbls == lb], 90.0)) >= 10.0)
    ]


def _split_weak_neck_component(
    comp_mask: np.ndarray, sub_prob: np.ndarray, sub_L: np.ndarray, sub_C: np.ndarray, sub_grad: np.ndarray
) -> List[np.ndarray]:
    """Split a merged component across un-inked low-probability/thin glare necks without breaking dark-ink thin rods."""
    comp_area = int(comp_mask.sum())
    if comp_area < 140 or max(comp_mask.shape) < 24:
        return [comp_mask]
    ink_prot = morph_mask((sub_L < 55.0) | (sub_grad >= 28.0), cv2.MORPH_DILATE, 3)
    dist = cv2.distanceTransform(comp_mask.astype(np.uint8), cv2.DIST_L2, 3)
    core = comp_mask & (~(comp_mask & ((sub_prob < 0.55) | (dist <= 2.0)) & (~ink_prot))) & (sub_prob >= 0.50)
    n_s, s_lbls, s_st, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8), connectivity=8)
    if n_s <= 2 or len(valid := _valid_ink_seeds(s_lbls, s_st, n_s, sub_L, sub_C, min_sa=max(55, int(0.05 * comp_area)), min_long=10)) < 2:
        return [comp_mask]
    seed_map = np.zeros_like(s_lbls, dtype=np.int32)
    for i, sl in enumerate(valid, start=1):
        seed_map[s_lbls == sl] = i
    _, (iy, ix) = distance_transform_edt(seed_map == 0, return_indices=True)
    assigned, keep_fg = seed_map[iy, ix], comp_mask & (sub_prob >= 0.45)
    parts = [p for idx in range(1, len(valid) + 1) if int((p := keep_fg & (assigned == idx)).sum()) >= 65]
    return parts if len(parts) >= 2 else [comp_mask]


def _deskew_sheet_border_with_transform(sheet_bgr: np.ndarray) -> Tuple[np.ndarray, bool, Optional[np.ndarray]]:
    """Deskew tilted sheet border; return `(aligned, did_deskew, rot_M_if_affine_only)`."""
    rectified = deskew_sheet_if_tilted(sheet_bgr)
    persp_warped = rectified is not sheet_bgr
    h, w = rectified.shape[:2]
    grad = sobel_mag(cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY))
    ink_pts = np.column_stack(np.where(grad > np.percentile(grad, 94.0)))
    if len(ink_pts) >= 200:
        ang = float(cv2.minAreaRect(ink_pts[:, ::-1].astype(np.float32))[2])
        ang = ang - 90.0 if ang > 45.0 else (ang + 90.0 if ang < -45.0 else ang)
        if 0.6 <= abs(ang) <= 10.0:
            col = tuple(int(v) for v in np.median(rectified[:8, :8], axis=(0, 1)))
            rot_M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, 1.0)
            return cv2.warpAffine(rectified, rot_M, (w, h), flags=cv2.INTER_LINEAR, borderValue=col), True, (None if persp_warped else rot_M)
    return rectified, persp_warped, None


def _deskew_sheet_border(sheet_bgr: np.ndarray) -> np.ndarray:
    """Deskew tilted matte paper or translucent PET sheet border before segmentation."""
    return _deskew_sheet_border_with_transform(sheet_bgr)[0]


def _punch_out_pet_hollow_shadows(
    crop_flat_bgr: np.ndarray, alpha_u8: np.ndarray, comp_zone: np.ndarray, other_fg: np.ndarray,
    crop_L_star: np.ndarray, crop_grad_mag: np.ndarray, *, fallback_bg_lab: Tuple[float, float, float] = (82.0, 0.0, 4.0),
) -> np.ndarray:
    """Clear border-reachable muddy gray PET film/shadow pockets while guarding >= 45% solid foreground."""
    if (orig_cnt := int((alpha_u8 >= 128).sum())) < 60:
        return alpha_u8
    L_f, a_f, b_f = bgr_to_lab_star(crop_flat_bgr)
    C_f = np.hypot(a_f, b_f)
    ring = morph_mask(comp_zone, cv2.MORPH_DILATE, 11) & (~comp_zone) & (~other_fg)
    if int(ring.sum()) < 16:
        ring = (~comp_zone) & (~other_fg) & (alpha_u8 < 64)
    L_bg, a_bg, b_bg = (float(np.median(L_f[ring])), float(np.median(a_f[ring])), float(np.median(b_f[ring]))) if int(ring.sum()) >= 12 else fallback_bg_lab

    ink_bar = (crop_L_star < 52.0) | (crop_grad_mag >= 26.0)
    _, cc_lbl = cv2.connectedComponents((~ink_bar).astype(np.uint8), connectivity=4)
    if not (b_lbls := border_touching_labels(cc_lbl)):
        return alpha_u8
    de_bg = np.sqrt((L_f - L_bg) ** 2 + (a_f - a_bg) ** 2 + (b_f - b_bg) ** 2)
    pet = ((de_bg < 9.5) | ((C_f < 9.0) & (np.abs(a_f - a_bg) < 4.5) & (np.abs(b_f - b_bg) < 5.5))) & (C_f < 9.5)
    punch = np.isin(cc_lbl, list(b_lbls)) & pet & (~ink_bar) & (L_f <= L_bg + min(8.0, max(2.5, 86.0 - L_bg)))
    if not punch.any():
        return alpha_u8
    rem = int(((alpha_u8 >= 128) & (~punch)).sum())
    return np.where(punch, np.uint8(0), alpha_u8).astype(np.uint8) if (rem >= int(math.ceil(0.45 * orig_cnt)) and rem >= 60) else alpha_u8


def _extract_stickers_neural_with_probs(sheet_paths: Sequence[Path], mods: Dict[str, Any]) -> Tuple[List[CutoutSticker], Dict[int, np.ndarray]]:
    """Preprocess/deskew sheet borders + illuminate/WB, then extract crisp neural RGBA cutouts and raw probs."""
    device, birefnet, fast_mode = mods["device"], mods["birefnet"], _is_fast_mode()
    all_cutouts, raw_probs, next_id = [], {}, 1

    for sheet_idx, spath in enumerate(sheet_paths):
        raw_bgr = decode_image_with_exif(spath.read_bytes())
        orig_shape = raw_bgr.shape[:2]
        aligned, was_deskewed, rot_M = _deskew_sheet_border_with_transform(raw_bgr)
        if fast_mode:
            aligned, _ = resize_max_side(aligned, 1280)
        flat_bgr = flatten_sheet_illumination(aligned)
        studio_bgr = harmonize_sheet_to_cardstock(flat_bgr)
        tamed_bgr, _ = tame_pet_specular(studio_bgr)
        h, w = tamed_bgr.shape[:2]

        fg_prob: Optional[np.ndarray] = None
        if (not was_deskewed or rot_M is not None) and (pc := spath.with_name(f"{spath.name}.prob.npz")).is_file():
            try:
                with np.load(pc) as npz:
                    cu8 = npz["prob_u8"]
                if rot_M is not None and cu8.shape == orig_shape:
                    cu8 = cv2.warpAffine(cu8, rot_M, (orig_shape[1], orig_shape[0]), flags=cv2.INTER_LINEAR, borderValue=0)
                if cu8.shape == (h, w):
                    fg_prob = cu8.astype(np.float32) / 255.0
                elif cu8.shape == orig_shape:
                    fg_prob = cv2.resize(cu8, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            except Exception:
                fg_prob = None
        if fg_prob is None:
            fg_prob = _run_birefnet_tiled(birefnet, tamed_bgr, device, grid=2 if (fast_mode or max(h, w) < 1400) else 3)

        pure_glare, L_star, C_star, grad_mag = _compute_specular_bridge_mask(tamed_bgr, fg_prob)
        fg_clean = np.where(pure_glare, np.minimum(fg_prob, 0.12), fg_prob).astype(np.float32)
        flat_grad = sobel_mag(cv2.cvtColor(flat_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), scale=0.125)
        fL, fa, fb = bgr_to_lab_star(flat_bgr)
        bg_m = fg_clean < 0.12
        fallback_bg = (float(np.median(fL[bg_m])), float(np.median(fa[bg_m])), float(np.median(fb[bg_m]))) if int(bg_m.sum()) >= 64 else (82.0, 0.0, 4.0)

        bin_fg = morph_mask(fg_clean >= 0.42, cv2.MORPH_CLOSE, 3) & (~pure_glare)
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(bin_fg.astype(np.uint8), connectivity=8)
        final_lbls, next_lbl, cands = np.zeros_like(labels, dtype=np.int32), 1, []
        for lbl in range(1, n_lbl):
            x0, y0, bw, bh, area = (int(stats[lbl, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT, cv2.CC_STAT_AREA))
            if max(bw, bh) < 12 or min(bw, bh) < 7 or area < 65 or (bw > int(0.92 * w) and bh > int(0.92 * h)):
                continue
            sl = (slice(y0, y0 + bh), slice(x0, x0 + bw))
            for pm in _split_weak_neck_component(labels[sl] == lbl, fg_clean[sl], L_star[sl], C_star[sl], grad_mag[sl]):
                ys_p, xs_p = np.where(pm)
                if len(xs_p) < 65:
                    continue
                px0, py0, px1, py1 = int(xs_p.min()), int(ys_p.min()), int(xs_p.max()) + 1, int(ys_p.max()) + 1
                if max(px1 - px0, py1 - py0) >= 12 and min(px1 - px0, py1 - py0) >= 7:
                    final_lbls[sl][pm] = next_lbl
                    cands.append((x0 + px0, y0 + py0, x0 + px1, y0 + py1, next_lbl))
                    next_lbl += 1

        if (not was_deskewed or rot_M is not None) and (sc_file := spath.with_name(f"{spath.name}.segments.json")).is_file():
            try:
                sc_data = json.loads(sc_file.read_text(encoding="utf-8"))
                oh, ow = max(1, orig_shape[0] - 1), max(1, orig_shape[1] - 1)
                def _xf_pts(pts: Sequence[Sequence[float]]) -> List[List[float]]:
                    if rot_M is None:
                        return [[float(p[0]), float(p[1])] for p in pts]
                    arr = np.array([[float(p[0]) * ow, float(p[1]) * oh, 1.0] for p in pts], dtype=np.float64)
                    tr = (rot_M @ arr.T).T
                    return [[min(1.0, max(0.0, float(x) / ow)), min(1.0, max(0.0, float(y) / oh))] for x, y in tr]
                def _xf_box(b: Sequence[float]) -> List[float]:
                    pts = _xf_pts([(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])])
                    return [min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)]
                if rem_norm := [_xf_box(rb) for rb in (sc_data.get("removed_bboxes") or []) if len(rb) == 4]:
                    kept = []
                    for x0, y0, x1, y1, lbl in cands:
                        if any(bbox_iou([x0 / max(1, w), y0 / max(1, h), x1 / max(1, w), y1 / max(1, h)], rb) >= 0.65 for rb in rem_norm):
                            final_lbls[final_lbls == lbl] = 0
                        else:
                            kept.append((x0, y0, x1, y1, lbl))
                    cands = kept
                for obj in sc_data.get("objects") or []:
                    raw_bn = obj.get("bbox_norm")
                    if obj.get("source") != "manual_zoom" or not raw_bn or len(raw_bn) != 4:
                        continue
                    bn = _xf_box(raw_bn)
                    if any(bbox_iou(bn, [cx0 / max(1, w), cy0 / max(1, h), cx1 / max(1, w), cy1 / max(1, h)]) >= 0.65 for cx0, cy0, cx1, cy1, _ in cands):
                        continue
                    mx0, my0, mx1, my1 = max(0, int(round(bn[0] * w))), max(0, int(round(bn[1] * h))), min(w, int(round(bn[2] * w))), min(h, int(round(bn[3] * h)))
                    if mx1 - mx0 < 6 or my1 - my0 < 6:
                        continue
                    if len(poly := _xf_pts(obj.get("polygon_norm") or [])) >= 3:
                        pm_u8 = np.zeros((h, w), dtype=np.uint8)
                        cv2.fillPoly(pm_u8, [np.array([[int(round(px * (w - 1))), int(round(py * (h - 1)))] for px, py in poly], dtype=np.int32)], 255)
                        pm = pm_u8 > 0
                    else:
                        pm = np.zeros((h, w), dtype=bool)
                        pm[my0:my1, mx0:mx1] = True
                    final_lbls[pm], fg_clean[pm] = next_lbl, np.maximum(fg_clean[pm], 0.90)
                    cands.append((mx0, my0, mx1, my1, next_lbl))
                    next_lbl += 1
            except Exception:
                pass

        pending, pad, sheet_area = [], 4, h * w
        for x0, y0, x1, y1, lbl in sorted(cands, key=lambda it: (it[1] // 60, it[0])):
            sl = (slice(max(0, y0 - pad), min(h, y1 + pad)), slice(max(0, x0 - pad), min(w, x1 + pad)))
            crop_bgr, sub_lbl, sub_prob = studio_bgr[sl], final_lbls[sl], fg_clean[sl]
            other_fg = (sub_lbl > 0) & (sub_lbl != lbl)
            comp_zone = morph_mask(sub_lbl == lbl, cv2.MORPH_DILATE, 5) & (~other_fg)
            alpha_f = np.where(comp_zone, sub_prob, 0.0)
            a_u8 = np.clip(np.round(np.where(alpha_f < 0.08, 0.0, alpha_f) * 255.0), 0, 255).astype(np.uint8)
            a_u8 = np.where((sub_lbl == lbl) & (a_u8 >= 150), np.maximum(a_u8, 240), a_u8)
            if _is_divider_or_glare_artifact(crop_bgr, a_u8, sheet_area=sheet_area):
                continue
            a_u8 = _punch_out_pet_hollow_shadows(flat_bgr[sl], a_u8, comp_zone, other_fg, L_star[sl], flat_grad[sl], fallback_bg_lab=fallback_bg)
            pending.append((x0, y0, x1, y1, np.dstack([cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB), a_u8]), comp_zone, sub_prob))

        if pending:
            if len(pending) >= 6:
                with ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 8)) as pool:
                    decons = list(pool.map(lambda it: decontaminate_cutout_edges(it[4], erode_px=0.5), pending))
            else:
                decons = [decontaminate_cutout_edges(it[4], erode_px=0.5) for it in pending]
            for (x0, y0, x1, y1, _, comp_zone, sub_prob), rgba in zip(pending, decons):
                if int((rgba[:, :, 3] >= 128).sum()) >= 60:
                    raw_probs[next_id] = np.where(comp_zone & (rgba[:, :, 3] > 0), sub_prob, 0.0).astype(np.float32)
                    all_cutouts.append(CutoutSticker(next_id, rgba, sheet_idx, (x0, y0, x1, y1), int((rgba[:, :, 3] > 0).sum()), False))
                    next_id += 1
    return all_cutouts, raw_probs


def _split_unplaced_cutout_candidates(
    cutout: CutoutSticker, raw_prob: Optional[np.ndarray], *, start_id: int, sheet_area: int
) -> List[CutoutSticker]:
    """Split an unplaced large/medium cutout (`max(w,h) >= 48`) into 2–4 sub-cutouts for closed-loop retry."""
    h, w = cutout.rgba.shape[:2]
    a_u8, fg_full = cutout.rgba[:, :, 3], cutout.rgba[:, :, 3] >= 100
    if max(h, w) < 48 or cutout.area_px < 250 or int(fg_full.sum()) < 180:
        return []

    crop_bgr = cv2.cvtColor(cutout.rgba[:, :, :3], cv2.COLOR_RGB2BGR)
    prob = raw_prob if (raw_prob is not None and raw_prob.shape == (h, w)) else (a_u8.astype(np.float32) / 255.0)
    L_sub, a_sub, b_sub = bgr_to_lab_star(crop_bgr)
    C_sub = np.hypot(a_sub, b_sub)
    ink_prot = morph_mask((L_sub < 55.0) | (sobel_mag(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)) >= 28.0), cv2.MORPH_DILATE, 3)

    strict = fg_full & ((prob >= 0.68) | ink_prot)
    strict = (strict & morph_mask(strict, cv2.MORPH_OPEN, 3)) | (fg_full & ink_prot & (prob >= 0.55))
    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(strict.astype(np.uint8), connectivity=8)
    valid = _valid_ink_seeds(lbls, stats, n_lbl, L_sub, C_sub, min_sa=max(65, int(0.06 * cutout.area_px)), min_long=12, min_short=7)

    seed_map = np.zeros((h, w), dtype=np.int32)
    if 2 <= len(valid) <= 4:
        for i, lb in enumerate(valid, start=1):
            seed_map[lbls == lb] = i
    else:
        fg_bin = a_u8 >= 128
        dist = cv2.distanceTransform(fg_bin.astype(np.uint8), cv2.DIST_L2, 5)
        if float(dist.max()) < 5.0:
            return []
        n_pk, pk_lbls, pk_st, pk_c = cv2.connectedComponentsWithStats((fg_bin & (dist >= max(3.5, 0.42 * float(dist.max())))).astype(np.uint8), connectivity=8)
        keep_pks: List[int] = []
        for lb in range(1, n_pk):
            if int(pk_st[lb, cv2.CC_STAT_AREA]) >= 24 and all(math.hypot(float(pk_c[lb][0] - pk_c[o][0]), float(pk_c[lb][1] - pk_c[o][1])) >= 18.0 for o in keep_pks):
                keep_pks.append(lb)
        if not (2 <= len(keep_pks) <= 4):
            return []
        _, rm_l = cv2.connectedComponents((fg_bin & (~(fg_bin & (dist <= 3.0) & (~ink_prot)))).astype(np.uint8), connectivity=8)
        if len({int(rm_l[int(round(pk_c[lb][1])), int(round(pk_c[lb][0]))]) for lb in keep_pks} - {0}) < 2:
            return []
        for i, lb in enumerate(keep_pks, start=1):
            seed_map[pk_lbls == lb] = i

    _, (iy, ix) = distance_transform_edt(seed_map == 0, return_indices=True)
    assigned, subs, cur_id, pad, (bx0, by0, _, _) = seed_map[iy, ix], [], start_id, 4, cutout.sheet_bbox
    for idx_s in range(1, int(seed_map.max()) + 1):
        part_m = fg_full & (assigned == idx_s)
        ys_p, xs_p = np.where(part_m)
        if len(xs_p) < 60:
            continue
        x0, y0, x1, y1 = max(0, int(xs_p.min()) - pad), max(0, int(ys_p.min()) - pad), min(w, int(xs_p.max()) + 1 + pad), min(h, int(ys_p.max()) + 1 + pad)
        if max(x1 - x0, y1 - y0) < 16:
            continue
        sub_rgba = cutout.rgba[y0:y1, x0:x1].copy()
        pz = morph_mask(part_m[y0:y1, x0:x1], cv2.MORPH_DILATE, 3)
        sub_rgba[:, :, 3] = np.where(pz & (~(fg_full[y0:y1, x0:x1] & (~part_m[y0:y1, x0:x1]))), sub_rgba[:, :, 3], 0)
        if int((sub_rgba[:, :, 3] >= 128).sum()) >= 60 and not _is_divider_or_glare_artifact(cv2.cvtColor(sub_rgba[:, :, :3], cv2.COLOR_RGB2BGR), sub_rgba[:, :, 3], sheet_area=sheet_area):
            subs.append(CutoutSticker(cur_id, sub_rgba, cutout.sheet_index, (bx0 + int(xs_p.min()), by0 + int(ys_p.min()), bx0 + int(xs_p.max()) + 1, by0 + int(ys_p.max()) + 1), int((sub_rgba[:, :, 3] > 0).sum()), cutout.has_white_border))
            cur_id += 1
    return subs if 2 <= len(subs) <= 4 else []
