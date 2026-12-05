"""Studio editorial harmonization calibrated to docs/arch/aesthetic_color_spec.md (§1.1–§1.7)."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

from backend.services.cutout import CutoutSticker
from backend.services.cv_utils import bgr_to_lab_star, lab_star_to_bgr, morph_mask, resize_max_side, signed_dist_from_alpha

TARGET_PAPER_L_STAR = 96.8
TARGET_PAPER_A_STAR = 0.0
TARGET_PAPER_B_STAR = 4.3
CARDSTOCK_LAB = (TARGET_PAPER_L_STAR * 2.55, 128.0 + TARGET_PAPER_A_STAR, 128.0 + TARGET_PAPER_B_STAR)

_TONE_PCHIP = PchipInterpolator(
    np.array([0.0, 16.0, 35.0, 55.0, 75.0, 88.0, 96.8, 115.0], dtype=np.float64),
    np.array([7.0, 13.0, 32.5, 55.0, 77.0, 90.0, 96.8, 98.6], dtype=np.float64),
    extrapolate=False,
)
_TONE_LUT_X = np.linspace(0.0, 130.0, 521)
_TONE_LUT_Y = np.where(_TONE_LUT_X >= 115.0, 98.6, _TONE_PCHIP(np.clip(_TONE_LUT_X, 0.0, 115.0))).astype(np.float32)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _bleed_rgb_from_valid(rgb_u8: np.ndarray, valid: np.ndarray, radius: int) -> np.ndarray:
    """Iteratively diffuse valid foreground RGB outward into invalid pixels via 3x3 box filtering."""
    work = rgb_u8.astype(np.float32)
    work[~valid] = 0.0
    vis, vis_f = valid.copy(), valid.astype(np.float32)
    for _ in range(radius):
        sum_rgb = cv2.boxFilter(work, -1, (3, 3), normalize=False, borderType=cv2.BORDER_REPLICATE)
        cnt = cv2.boxFilter(vis_f, -1, (3, 3), normalize=False, borderType=cv2.BORDER_REPLICATE)
        frontier = (~vis) & (cnt > 0.5)
        if not frontier.any():
            break
        work[frontier] = sum_rgb[frontier] / cnt[frontier, None]
        vis[frontier] = True
        vis_f[frontier] = 1.0
    return np.clip(np.round(work), 0, 255).astype(np.uint8)


def ciede2000(lab1: Tuple[float, float, float], lab2: Tuple[float, float, float]) -> float:
    """Compute scalar CIEDE2000 color difference between two CIE L*a*b* (0..100, -128..127) tuples."""
    L1, a1, b1 = lab1
    L2, a2, b2 = lab2
    C_bar = 0.5 * (float(np.hypot(a1, b1)) + float(np.hypot(a2, b2)))
    G = 0.5 * (1.0 - float(np.sqrt(C_bar**7 / (C_bar**7 + 25.0**7)))) if C_bar > 0 else 0.5
    a1p, a2p = (1.0 + G) * a1, (1.0 + G) * a2
    C1p, C2p = float(np.hypot(a1p, b1)), float(np.hypot(a2p, b2))
    h1p = 0.0 if (a1p == 0.0 and b1 == 0.0) else float(np.degrees(np.arctan2(b1, a1p))) % 360.0
    h2p = 0.0 if (a2p == 0.0 and b2 == 0.0) else float(np.degrees(np.arctan2(b2, a2p))) % 360.0
    if C1p * C2p == 0.0:
        dhp, hbp = 0.0, h1p + h2p
    else:
        dh = h2p - h1p
        dhp = dh if abs(dh) <= 180.0 else (dh - 360.0 if dh > 180.0 else dh + 360.0)
        hbp = 0.5 * (h1p + h2p) if abs(h1p - h2p) <= 180.0 else 0.5 * (h1p + h2p + (360.0 if h1p + h2p < 360.0 else -360.0))

    dLp, dCp = L2 - L1, C2p - C1p
    dHp = 2.0 * float(np.sqrt(C1p * C2p)) * float(np.sin(np.radians(dhp * 0.5)))
    Lbp, Cbp = 0.5 * (L1 + L2), 0.5 * (C1p + C2p)
    T = 1.0 - 0.17 * float(np.cos(np.radians(hbp - 30.0))) + 0.24 * float(np.cos(np.radians(2.0 * hbp))) + 0.32 * float(np.cos(np.radians(3.0 * hbp + 6.0))) - 0.20 * float(np.cos(np.radians(4.0 * hbp - 63.0)))
    RC = 2.0 * float(np.sqrt(Cbp**7 / (Cbp**7 + 25.0**7))) if Cbp > 0 else 0.0
    SL, SC, SH = 1.0 + (0.015 * (Lbp - 50.0) ** 2) / float(np.sqrt(20.0 + (Lbp - 50.0) ** 2)), 1.0 + 0.045 * Cbp, 1.0 + 0.015 * Cbp * T
    RT = -float(np.sin(np.radians(60.0 * float(np.exp(-(((hbp - 275.0) / 25.0) ** 2)))))) * RC
    return float(np.sqrt((dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2 + RT * (dCp / SC) * (dHp / SH)))


def _estimate_paper_white_lab_star(bgr: np.ndarray) -> Tuple[float, float, float]:
    """§1.2 Estimate neutral paper highlight white point in CIE L*a*b* (falls back to #FAF6EE if scarce)."""
    L_star, a_star, b_star = bgr_to_lab_star(bgr)
    hi = (L_star >= float(np.percentile(L_star, 80.0))) & (np.hypot(a_star, b_star) <= 18.0)
    if int(hi.sum()) < max(64, int(0.005 * L_star.size)):
        return (TARGET_PAPER_L_STAR, TARGET_PAPER_A_STAR, TARGET_PAPER_B_STAR)
    return float(np.median(L_star[hi])), float(np.median(a_star[hi])), float(np.median(b_star[hi]))


def flatten_sheet_illumination(bgr: np.ndarray) -> np.ndarray:
    """§1.1 Flatten uneven illumination gradients via foreground-excluded paper-field division (gain [0.85, 1.30])."""
    if bgr.size == 0:
        return bgr
    h, w = bgr.shape[:2]
    small, _ = resize_max_side(bgr, 320)
    sh, sw = small.shape[:2]
    lab_s = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    L_s, C_s = lab_s[:, :, 0], np.hypot(lab_s[:, :, 1] - 128.0, lab_s[:, :, 2] - 128.0)

    k_dim = max(15, (min(sh, sw) // 11) | 1)
    closed = cv2.morphologyEx(L_s.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dim, k_dim))).astype(np.float32)
    paper_hi = float(np.percentile(closed, 88.0))
    bg_mask = ((closed >= 0.72 * paper_hi) & (C_s <= 24.0)).astype(np.float32)
    if float(bg_mask.sum()) < 16.0:
        bg_mask = (closed >= 0.72 * paper_hi).astype(np.float32)

    sigma = max(8.0, float(min(sh, sw)) / 14.0)
    num, den = cv2.GaussianBlur(closed * bg_mask, (0, 0), sigmaX=sigma, sigmaY=sigma), cv2.GaussianBlur(bg_mask, (0, 0), sigmaX=sigma, sigmaY=sigma)
    bg_full = cv2.resize(np.where(den > 0.05, num / np.maximum(den, 1e-4), paper_hi), (w, h), interpolation=cv2.INTER_LINEAR)
    bg_sel = closed[bg_mask > 0.5]
    gain = np.clip((float(np.percentile(bg_sel, 88.0)) if bg_sel.size > 0 else paper_hi) / np.maximum(bg_full, 24.0), 0.85, 1.30)

    border_vals = np.concatenate([L_s[0, :], L_s[-1, :], L_s[:, 0], L_s[:, -1]])
    if float(border_vals.mean()) < 120.0 and paper_hi > 170.0:
        gain = 1.0 + (gain - 1.0) * _smoothstep(0.25 * paper_hi, 0.45 * paper_hi, cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32))
    bgr_f = bgr.astype(np.float32)
    safe_gain = np.where(gain > 1.0, np.minimum(gain, 253.0 / np.maximum(bgr_f.max(axis=2), 1.0)), gain)
    return np.clip(np.round(bgr_f * safe_gain[:, :, None]), 0, 255).astype(np.uint8)


def tame_pet_specular(bgr: np.ndarray, *, alpha: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """§1.4 Suppress narrow PET specular glare hotspots while preserving ink lines (L* < 40) & chroma."""
    if bgr.size == 0:
        return bgr, np.zeros(bgr.shape[:2], dtype=bool)
    L_star, a_star, b_star = bgr_to_lab_star(bgr)
    C_star = np.hypot(a_star, b_star)
    L_bg = cv2.morphologyEx(np.clip(np.round(L_star * 2.55), 0, 255).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))).astype(np.float32) / 2.55

    glare = ((L_star - L_bg) > 5.0) & (C_star < 8.0) & (L_star >= 40.0) & (alpha > 128 if alpha is not None else True)
    if not glare.any():
        return bgr, glare

    glare_dil = morph_mask(glare, cv2.MORPH_DILATE, 5, ellipse=True) & (L_star >= 40.0)
    mask_f = np.where(L_star >= 40.0, cv2.GaussianBlur(glare_dil.astype(np.float32), (0, 0), sigmaX=1.5, sigmaY=1.5), 0.0)
    L_out = L_star + mask_f * ((L_bg + 0.30 * np.maximum(0.0, L_star - L_bg)) - L_star)

    C_med = cv2.medianBlur(np.clip(np.round(C_star), 0, 255).astype(np.uint8), 7).astype(np.float32)
    c_scale = np.where(C_star > 1.5, np.minimum(2.5, np.maximum(C_star, C_med) / np.maximum(C_star, 1e-3)), 1.0)
    a_res, b_res = a_star * c_scale, b_star * c_scale

    washed = glare_dil & (C_star <= 1.5)
    valid_ab = (~glare_dil) & (C_star > 1.5) & (alpha > 128 if alpha is not None else True)
    if washed.any() and valid_ab.any():
        w_ab = valid_ab.astype(np.float32)
        w_den = cv2.GaussianBlur(w_ab, (15, 15), sigmaX=4.0, sigmaY=4.0)
        a_nbr = np.where(w_den > 1e-3, cv2.GaussianBlur(a_star * w_ab, (15, 15), sigmaX=4.0, sigmaY=4.0) / np.maximum(w_den, 1e-4), 0.0)
        b_nbr = np.where(w_den > 1e-3, cv2.GaussianBlur(b_star * w_ab, (15, 15), sigmaX=4.0, sigmaY=4.0) / np.maximum(w_den, 1e-4), 0.0)
        C_nbr = np.hypot(a_nbr, b_nbr)
        use_nbr = washed & (w_den > 1e-3) & (C_nbr > 1.5)
        if use_nbr.any():
            nbr_sc = np.where(C_med > 1.5, np.minimum(C_med, C_nbr * 2.5), C_nbr) / np.maximum(C_nbr, 1e-3)
            a_res, b_res = np.where(use_nbr, a_nbr * nbr_sc, a_res), np.where(use_nbr, b_nbr * nbr_sc, b_res)

    return lab_star_to_bgr(L_out, a_star + mask_f * (a_res - a_star), b_star + mask_f * (b_res - b_star)), glare_dil


def _apply_lab_studio_transform(
    bgr: np.ndarray, *, src_white: Tuple[float, float, float], strength_a: float = 0.90, strength_b: float = 0.80,
    apply_clahe: bool = True, specular_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply §1.2 WB/exposure + §1.3 PCHIP/CLAHE + §1.5 LCh vibrance."""
    L_star, a_star, b_star = bgr_to_lab_star(bgr)
    src_Lw, src_aw, src_bw = src_white
    exp_gain = float(np.clip(TARGET_PAPER_L_STAR / max(30.0, src_Lw), 0.95, 1.30))
    L_curved = np.interp(np.clip(L_star * exp_gain, 0.0, 130.0), _TONE_LUT_X, _TONE_LUT_Y).astype(np.float32)

    if apply_clahe:
        L_clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(8, 8)).apply(np.clip(np.round(L_curved * 2.55), 0, 255).astype(np.uint8)).astype(np.float32) / 2.55
        L_blended = 0.85 * L_curved + 0.15 * L_clahe
        L_new = np.where(specular_mask, L_curved, L_blended) if (specular_mask is not None and specular_mask.any()) else L_blended
    else:
        L_new = L_curved

    w_lum = 0.20 + 0.80 * _smoothstep(25.0, 70.0, L_star)
    a_new = a_star + float(np.clip((TARGET_PAPER_A_STAR - src_aw) * strength_a, -16.0, 16.0)) * w_lum
    b_new = b_star + float(np.clip((TARGET_PAPER_B_STAR - src_bw) * strength_b, -16.0, 16.0)) * w_lum
    C_new = np.hypot(a_new, b_new)
    C_tgt = np.where((C_new >= 6.0) & (C_new <= 45.0) & (L_new >= 25.0), C_new * (1.0 + 0.18 * (1.0 - C_new / 45.0)), C_new)
    C_tgt = np.minimum(np.where((L_new > 92.0) & (C_new < 10.0), 0.60 * C_new, C_tgt), 62.0)
    c_sc = np.where(C_new > 1e-4, C_tgt / np.maximum(C_new, 1e-4), 1.0)
    return lab_star_to_bgr(L_new, a_new * c_sc, b_new * c_sc)


def harmonize_sheet_to_cardstock(sheet_bgr: np.ndarray, *, strength: float = 1.0) -> np.ndarray:
    """Align physical sticker sheet white point, exposure & PET gloss to studio cardstock (#FAF6EE)."""
    if sheet_bgr.size == 0:
        return sheet_bgr
    tamed, spec_mask = tame_pet_specular(sheet_bgr)
    return _apply_lab_studio_transform(tamed, src_white=_estimate_paper_white_lab_star(tamed), strength_a=0.90 * strength, strength_b=0.80 * strength, apply_clahe=True, specular_mask=spec_mask)


def _estimate_cutouts_highlight_lab_star(cutouts: Sequence[CutoutSticker], fallback: Tuple[float, float, float]) -> Tuple[float, float, float]:
    L_s, a_s, b_s = [], [], []
    for c in cutouts:
        if c.rgba.size == 0 or not (c.rgba[:, :, 3] >= 160).any():
            continue
        L, a, b = bgr_to_lab_star(cv2.cvtColor(c.rgba[:, :, :3], cv2.COLOR_RGB2BGR))
        if (hi := (c.rgba[:, :, 3] >= 160) & (L >= 76.0) & (np.hypot(a, b) <= 18.0)).any():
            L_s.append(L[hi])
            a_s.append(a[hi])
            b_s.append(b[hi])
    if not L_s or (all_L := np.concatenate(L_s)).size < 120:
        return fallback
    return float(np.median(all_L)), float(np.median(np.concatenate(a_s))), float(np.median(np.concatenate(b_s)))


def harmonize_scene_lighting(reference_bgr: np.ndarray, cutouts: Sequence[CutoutSticker], *, strength: float = 1.0) -> Tuple[np.ndarray, List[CutoutSticker]]:
    """Harmonize reference diorama & cutouts into unified #FAF6EE studio editorial lighting."""
    if reference_bgr.size == 0:
        return reference_bgr, list(cutouts)
    harmonized_ref = _apply_lab_studio_transform(reference_bgr, src_white=_estimate_paper_white_lab_star(reference_bgr), strength_a=0.90 * strength, strength_b=0.80 * strength, apply_clahe=True)
    cut_white = _estimate_cutouts_highlight_lab_star(cutouts, (TARGET_PAPER_L_STAR, TARGET_PAPER_A_STAR, TARGET_PAPER_B_STAR))
    out_cutouts: List[CutoutSticker] = []
    for c in cutouts:
        rgba = c.rgba.copy()
        if (fg := rgba[:, :, 3] > 0).any():
            tamed_c, _ = tame_pet_specular(cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR), alpha=rgba[:, :, 3])
            bgr_h = _apply_lab_studio_transform(tamed_c, src_white=cut_white, strength_a=0.90 * strength, strength_b=0.80 * strength, apply_clahe=False)
            rgba[:, :, :3] = np.where(fg[:, :, None], cv2.cvtColor(bgr_h, cv2.COLOR_BGR2RGB), rgba[:, :, :3])
        out_cutouts.append(CutoutSticker(c.id, rgba, c.sheet_index, c.sheet_bbox, c.area_px, c.has_white_border))
    return harmonized_ref, out_cutouts


def decontaminate_cutout_edges(rgba: np.ndarray, *, erode_px: float = 0.5) -> np.ndarray:
    """§1.6 Decontaminate semi-transparent rim RGB (pymatting if available, else inward bleed) + subpixel alpha erode."""
    if rgba.size == 0:
        return rgba.copy()
    out = rgba.copy()
    alpha = out[:, :, 3]
    fg_core, rim = alpha >= 230, (alpha > 0) & (alpha < 230)
    if not fg_core.any():
        return out
    if rim.any():
        try:
            from pymatting import estimate_foreground_ml  # type: ignore[import-not-found]
            fg_est = np.clip(np.round(estimate_foreground_ml(out[:, :, :3].astype(np.float64) / 255.0, alpha.astype(np.float64) / 255.0) * 255.0), 0, 255).astype(np.uint8)
        except Exception:
            fg_est = _bleed_rgb_from_valid(out[:, :, :3], fg_core, 3)
        out[:, :, :3] = np.where(rim[:, :, None], fg_est, out[:, :, :3])
    if erode_px > 0.0:
        out[:, :, 3] = np.minimum(alpha, np.clip(np.round(_smoothstep(-0.5, 0.5, signed_dist_from_alpha(alpha) - erode_px) * 255.0), 0, 255).astype(np.uint8))
    return out


def unsharp_mask_luma(rgba: np.ndarray, *, amount: float = 0.45, threshold_l: float = 2.0, overshoot_l: float = 1.5) -> np.ndarray:
    """§1.7 L*-only unsharp mask at final atlas resolution with 3x3 overshoot clamp (zero white halos)."""
    if rgba.size == 0 or amount <= 0.0:
        return rgba.copy()
    out = rgba.copy()
    L_star, a_star, b_star = bgr_to_lab_star(cv2.cvtColor(out[:, :, :3], cv2.COLOR_RGB2BGR))
    sigma = max(0.5, 0.8 * (float(max(out.shape[0], out.shape[1])) / 1024.0))
    detail = L_star - cv2.GaussianBlur(L_star, (0, 0), sigmaX=sigma, sigmaY=sigma)
    k3 = np.ones((3, 3), dtype=np.uint8)
    L_clamped = np.clip(np.where(np.abs(detail) > threshold_l, L_star + amount * detail, L_star), cv2.erode(L_star, k3) - overshoot_l, cv2.dilate(L_star, k3) + overshoot_l)
    fg = (out[:, :, 3] > 0) if (out.ndim == 3 and out.shape[2] == 4) else None
    rgb_sharp = cv2.cvtColor(lab_star_to_bgr(np.where(fg, L_clamped, L_star) if fg is not None else L_clamped, a_star, b_star), cv2.COLOR_BGR2RGB)
    out[:, :, :3] = np.where(fg[:, :, None], rgb_sharp, out[:, :, :3]) if fg is not None else rgb_sharp
    return out


def bleed_rgba_margins(rgba: np.ndarray, radius: int = 4) -> np.ndarray:
    """Dilate/bleed edge RGB pixels into alpha == 0 transparent padding to eliminate WebGL bilinear fringes."""
    if rgba.size == 0 or radius <= 0:
        return rgba.copy()
    out = rgba.copy()
    alpha = out[:, :, 3]
    valid = (alpha >= 32) if (alpha >= 32).any() else (alpha > 0)
    if valid.any():
        out[:, :, :3] = np.where((alpha == 0)[:, :, None], _bleed_rgb_from_valid(out[:, :, :3], valid, radius), out[:, :, :3])
    return out
