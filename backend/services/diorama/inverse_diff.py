# ============================================================================
# PaperCraft Diorama · WJ (AI-Evolved Original Project / 基于 AI 演化的原创项目)
# 欢迎个人学习、技术交流与研究使用；未经授权请勿用于商业用途。详见 NOTICE.md。
# ============================================================================
"""Foreground diff masks, Lab/SSIM metrics, residual blobs, and batched DINOv2+Lab inverse retrieval."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.services.cutout import CutoutSticker
from backend.services.cv_utils import bgr_to_lab_star, border_touching_labels, lab_delta_e, morph_mask, sobel_mag
from backend.services.diorama.common import _IMAGENET_MEAN, _IMAGENET_STD, _PAPER_PAD_BGR
from backend.services.diorama.sheet_cutout import _shift_scan_half_lab

def _compute_fg_diff_mask(ref_crop_harm: np.ndarray, aligned_blank_harm: np.ndarray, blank_alpha_f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Build shift-tolerant CIE Lab + local-NCC foreground difference mask strictly inside L0 silhouette."""
    rh, rw = ref_crop_harm.shape[:2]
    shell_mask = blank_alpha_f >= 0.35
    min_de, max_ncc, rl, bl, r_lab, b_lab = _shift_scan_half_lab(ref_crop_harm, aligned_blank_harm, use_sobel=False)
    de_full = np.where(shell_mask, lab_delta_e(r_lab, b_lab), 0.0).astype(np.float32)

    sh, sw = rl.shape[:2]
    shell_s = cv2.resize(shell_mask.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    L_r_s, L_b_s = rl[:, :, 0] / 2.55, bl[:, :, 0] / 2.55
    L_b_blur = cv2.GaussianBlur(L_b_s * shell_s, (35, 35), 10.0) / np.maximum(cv2.GaussianBlur(shell_s, (35, 35), 10.0), 1e-3)
    glare = (L_b_s - L_r_s > 6.0) & (L_r_s < 52.0) & (L_b_blur < 72.0) & (np.hypot(bl[:, :, 1] - 128.0, bl[:, :, 2] - 128.0) < 15.0) & (np.hypot(rl[:, :, 1] - 128.0, rl[:, :, 2] - 128.0) < 14.0)

    fg_s = morph_mask(morph_mask((((min_de > 9.5) & (max_ncc < 0.55)) | ((min_de > 18.0) & (max_ncc < 0.68))) & (~glare), cv2.MORPH_OPEN, 3, ellipse=True), cv2.MORPH_CLOSE, 7, ellipse=True)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg_s.astype(np.uint8), connectivity=8)
    clean_s = np.zeros((sh, sw), dtype=np.uint8)
    for lbl in range(1, n_lbl):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= 48:
            clean_s[labels == lbl] = 255
    clean_s = cv2.dilate(clean_s, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return (cv2.resize(clean_s, (rw, rh), interpolation=cv2.INTER_NEAREST) > 127) & shell_mask, de_full


def _ssim_7x7(Lp: np.ndarray, Lr: np.ndarray, mu_r: Optional[np.ndarray] = None, sr2: Optional[np.ndarray] = None) -> np.ndarray:
    if mu_r is None or sr2 is None:
        mu_r = cv2.boxFilter(Lr, -1, (7, 7))
        sr2 = np.maximum(0.0, cv2.boxFilter(Lr * Lr, -1, (7, 7)) - mu_r * mu_r)
    mu_p = cv2.boxFilter(Lp, -1, (7, 7))
    sp2 = np.maximum(0.0, cv2.boxFilter(Lp * Lp, -1, (7, 7)) - mu_p * mu_p)
    cov = cv2.boxFilter(Lp * Lr, -1, (7, 7)) - mu_p * mu_r
    return np.clip(((2.0 * mu_p * mu_r + 6.5025) * (2.0 * cov + 58.5225)) / ((mu_p * mu_p + mu_r * mu_r + 6.5025) * (sp2 + sr2 + 58.5225) + 1e-6), 0.0, 1.0)


def _compute_local_sim_maps(patch_bgr: np.ndarray, ref_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-pixel combined Lab color + 7x7 luminance SSIM similarity in [0, 1] and Lab delta-E."""
    p_lab, r_lab = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2LAB).astype(np.float32), cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    de = lab_delta_e(p_lab, r_lab)
    return np.clip(0.65 * np.exp(-((de / 22.0) ** 2)) + 0.35 * _ssim_7x7(p_lab[:, :, 0], r_lab[:, :, 0]), 0.0, 1.0).astype(np.float32), de


def _build_roi_sim_cache(c_roi: np.ndarray, r_roi: np.ndarray, eval_roi: np.ndarray) -> Tuple[Any, ...]:
    r_lab = cv2.cvtColor(r_roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    Lr = r_lab[:, :, 0]
    mu_r = cv2.boxFilter(Lr, -1, (7, 7))
    sr2 = np.maximum(0.0, cv2.boxFilter(Lr * Lr, -1, (7, 7)) - mu_r * mu_r)
    sb_map, db_map = _compute_local_sim_maps(c_roi, r_roi)
    return (r_lab, mu_r, sr2, Lr, sb_map, db_map, eval_roi, float(sb_map[eval_roi].mean()))


def _compute_local_sim(patch_bgr: np.ndarray, ref_bgr: np.ndarray, valid_mask: Optional[np.ndarray] = None) -> float:
    sim_map, _ = _compute_local_sim_maps(patch_bgr, ref_bgr)
    if valid_mask is None:
        return float(sim_map.mean())
    if valid_mask.dtype == bool:
        return float(sim_map[valid_mask].mean()) if valid_mask.any() else 0.0
    w = valid_mask.astype(np.float32)
    return float((sim_map * w).sum() / float(w.sum())) if float(w.sum()) > 1e-6 else 0.0


def _compute_lab_ssim_metrics(canvas_bgr: np.ndarray, ref_bgr: np.ndarray, mask: np.ndarray) -> Tuple[float, float]:
    """Compute global structural SSIM (11x11 over RGB channels) and mean CIE Lab ΔE inside mask."""
    valid = mask.astype(bool)
    if not valid.any():
        return 0.0, 0.0
    c_f, r_f, c1, c2 = canvas_bgr.astype(np.float32), ref_bgr.astype(np.float32), (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    ssim_acc = np.zeros(canvas_bgr.shape[:2], dtype=np.float32)
    for ch in range(3):
        xc, xr = c_f[:, :, ch], r_f[:, :, ch]
        m1, m2 = cv2.GaussianBlur(xc, (11, 11), 1.5), cv2.GaussianBlur(xr, (11, 11), 1.5)
        s1, s2 = np.maximum(0.0, cv2.GaussianBlur(xc * xc, (11, 11), 1.5) - m1 * m1), np.maximum(0.0, cv2.GaussianBlur(xr * xr, (11, 11), 1.5) - m2 * m2)
        s12 = cv2.GaussianBlur(xc * xr, (11, 11), 1.5) - m1 * m2
        ssim_acc += np.clip(((2.0 * m1 * m2 + c1) * (2.0 * s12 + c2)) / ((m1 * m1 + m2 * m2 + c1) * (s1 + s2 + c2) + 1e-6), 0.0, 1.0) / 3.0
    de = lab_delta_e(cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2LAB).astype(np.float32), cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32))
    return float(ssim_acc[valid].mean()), float(de[valid].mean())


def _compute_residual_mask(
    canvas_bgr: np.ndarray, ref_lab: np.ndarray, ref_gray: np.ndarray, scene_sil_mask: np.ndarray,
    base_glare_mask: Optional[np.ndarray], round_idx: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute unexplained residual mask R_t = ΔE_Lab(canvas, ref) > thresh inside silhouette."""
    c_gray, rg = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), ref_gray.astype(np.float32)
    de = lab_delta_e(ref_lab, cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2LAB).astype(np.float32))
    hp = np.abs((rg - cv2.GaussianBlur(rg, (9, 9), 2.0)) - (c_gray - cv2.GaussianBlur(c_gray, (9, 9), 2.0)))
    raw = ((de > (9.5 if round_idx <= 2 else 8.0)) | ((de > (7.0 if round_idx <= 2 else 6.0)) & (hp > 11.0))) & scene_sil_mask
    if base_glare_mask is not None:
        raw &= ~base_glare_mask
    res_m = morph_mask(morph_mask(raw, cv2.MORPH_OPEN, 3, ellipse=True), cv2.MORPH_CLOSE, 5, ellipse=True)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(res_m.astype(np.uint8), connectivity=8)
    clean = np.zeros(raw.shape, dtype=bool)
    for lbl in range(1, n_lbl):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= 32:
            clean[labels == lbl] = True
    return morph_mask(clean, cv2.MORPH_DILATE, 3) & scene_sil_mask, de


def _extract_residual_blobs(res_mask: np.ndarray, *, min_area: int = 40, max_blobs: int = 14) -> List[Tuple[int, int, int, int, int]]:
    if not res_mask.any():
        return []
    nb, _, st, _ = cv2.connectedComponentsWithStats(res_mask.astype(np.uint8), connectivity=8)
    return sorted(
        [(int(st[lb, cv2.CC_STAT_AREA]), int(st[lb, cv2.CC_STAT_LEFT]), int(st[lb, cv2.CC_STAT_TOP]), int(st[lb, cv2.CC_STAT_LEFT] + st[lb, cv2.CC_STAT_WIDTH]), int(st[lb, cv2.CC_STAT_TOP] + st[lb, cv2.CC_STAT_HEIGHT]))
         for lb in range(1, nb) if int(st[lb, cv2.CC_STAT_AREA]) >= min_area],
        key=lambda t: -t[0],
    )[:max_blobs]


def _should_early_break_round(round_idx: int, new_placed: int, zero_gain_streak: int, *, remaining_unplaced: int, has_residual_blobs: bool) -> bool:
    return True if remaining_unplaced <= 0 else (not (round_idx == 3 and has_residual_blobs) if (round_idx >= 3 and new_placed == 0 and zero_gain_streak >= 1) else False)


def _check_export_mask_gate(alpha_u8: np.ndarray, M: np.ndarray, scene_sil_mask: np.ndarray, *, min_fg_px: int = 24, min_in_sil: float = 0.78) -> Tuple[bool, np.ndarray, np.ndarray]:
    """Verify Step-D export mask gates (`>= 128` warped alpha: `fg_px >= 24`, `in_sil >= 0.78`)."""
    rh, rw = scene_sil_mask.shape[:2]
    w_a = cv2.warpAffine(alpha_u8, M, (rw, rh), flags=cv2.INTER_LINEAR)
    w_m = w_a >= 128
    return (int(w_m.sum()) >= min_fg_px and float(scene_sil_mask[w_m].mean()) >= min_in_sil), w_a, w_m


def _filter_mfas_broken_overlap_edges(overlap_edges: Sequence[dict], mfas_broken_edges: Sequence[Tuple[int, int]]) -> List[dict]:
    broken = {(int(u), int(v)) for u, v in mfas_broken_edges}
    if not broken:
        return list(overlap_edges)
    return [e for e in overlap_edges if not (len(p := (e.get("pair") or [])) == 2 and (int(p[1]) if int(e["winner"]) == int(p[0]) else int(p[0]), int(e["winner"])) in broken)]


def _estimate_global_scale(
    anchor_scales_by_sheet: Dict[int, List[Tuple[float, float]]], cutouts: Sequence[CutoutSticker], fg_area: int, *, is_grid_sheet: bool
) -> Tuple[float, Dict[int, Tuple[float, float, float]]]:
    """Estimate robust s_global (and per-sheet [sc_lo, sc_hi] bounds) from top-K geometric anchors."""
    area_pr = float(np.clip(math.sqrt(max(1.0, float(fg_area)) / (max(1.0, float(sum(c.area_px for c in cutouts))) / (1.15 if is_grid_sheet else 1.20))), 0.42, 1.35))
    top_k = [sc for _, sc in sorted([p for ps in anchor_scales_by_sheet.values() for p in ps], key=lambda x: -x[0])[:16]]
    if len(top_k) >= 3:
        med = float(np.median(top_k))
        s_global = float(0.45 * med + 0.55 * area_pr) if (is_grid_sheet and med < 0.72 * area_pr) else med
    else:
        s_global = float(0.65 * np.median(top_k) + 0.35 * area_pr) if top_k else area_pr

    bounds: Dict[int, Tuple[float, float, float]] = {}
    for si in sorted({c.sheet_index for c in cutouts}):
        sp = sorted(anchor_scales_by_sheet.get(si, []), key=lambda x: -x[0])
        if len(sp) >= 4:
            vals = [sc for _, sc in sp[:12]]
            med = float(np.median(vals))
            in_b = [v for v in vals if 0.80 * med <= v <= 1.22 * med]
            s_sh = float(np.median(in_b)) if len(in_b) >= 3 else med
        else:
            s_sh = s_global
        bounds[si] = (s_sh, max(0.35, 0.78 * s_sh), min(1.80, 1.22 * s_sh)) if is_grid_sheet else (s_sh, max(0.30, 0.88 * s_sh), min(1.80, 1.12 * s_sh))
    return s_global, bounds


def _sheet_scale_range(bounds_by_sheet: Dict[int, Tuple[float, float, float]], sheet_idx: int, area_px: int, is_grid_sheet: bool, round_idx: int) -> Tuple[float, float, float]:
    """Return `(s_sh, sc_min, sc_max)` for a sheet & stage (round_idx=0 for C2)."""
    s_sh, sc_lo_s, sc_hi_s = bounds_by_sheet[sheet_idx]
    if not is_grid_sheet:
        sc_min = max(0.30, 0.80 * s_sh) if (round_idx == 0 or (round_idx >= 2 and area_px >= 900)) else sc_lo_s
        return s_sh, sc_min, sc_hi_s
    if round_idx == 1:
        return s_sh, sc_lo_s, sc_hi_s
    sc_min = max(0.42 if round_idx in (0, 4) else 0.44, (0.52 if round_idx == 0 else (0.50 if round_idx == 4 else 0.54)) * s_sh)
    sc_max = min(1.68, 1.85 * s_sh) if area_px >= 28000 else min(1.38 if round_idx == 4 else 1.42, (1.55 if round_idx == 4 else 1.60) * s_sh)
    return s_sh, sc_min, sc_max


def _compute_normalized_edge_map(bgr: np.ndarray) -> np.ndarray:
    mag = sobel_mag(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32))
    return np.clip(mag / max(1e-3, float(np.percentile(mag, 98.0)) if mag.size > 0 else 1.0), 0.0, 1.5).astype(np.float32)


def _compute_lab_fg_hist(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute L2-normalized Lab marginal + 6x6 2D chroma histogram over foreground mask."""
    if not mask.any():
        return np.zeros(84, dtype=np.float32)
    pix = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[mask]
    L, a, b = pix[:, 0].astype(np.int32), np.clip(pix[:, 1].astype(np.int32), 64, 191) - 64, np.clip(pix[:, 2].astype(np.int32), 64, 191) - 64
    feat = np.concatenate([np.bincount(L >> 4, minlength=16), np.bincount(a >> 3, minlength=16), np.bincount(b >> 3, minlength=16), np.bincount(np.minimum(5, (a * 6) // 128) * 6 + np.minimum(5, (b * 6) // 128), minlength=36)]).astype(np.float32)
    return feat / float(n) if (n := float(np.linalg.norm(feat))) > 1e-6 else feat


def _letterbox_masked_crop(bgr: np.ndarray, mask: np.ndarray, *, out_size: int = 224, patch_size: int = 14) -> Tuple[np.ndarray, np.ndarray]:
    """Letterbox foreground crop onto studio cardstock (245, 240, 232) and return (rgb, patch_weights)."""
    h, w = bgr.shape[:2]
    fg = mask.astype(bool)
    sc = min((out_size - 8) / max(1.0, float(w)), (out_size - 8) / max(1.0, float(h)))
    nw, nh = max(4, min(out_size, int(round(w * sc)))), max(4, min(out_size, int(round(h * sc))))
    ox, oy = (out_size - nw) // 2, (out_size - nh) // 2
    c_bgr, c_msk = np.full((out_size, out_size, 3), _PAPER_PAD_BGR, dtype=np.uint8), np.zeros((out_size, out_size), dtype=np.float32)
    c_bgr[oy : oy + nh, ox : ox + nw] = cv2.resize(np.where(fg[:, :, None], bgr, _PAPER_PAD_BGR), (nw, nh), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR)
    c_msk[oy : oy + nh, ox : ox + nw] = cv2.resize(fg.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)
    g = out_size // patch_size
    pw = cv2.resize(c_msk, (g, g), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(c_bgr, cv2.COLOR_BGR2RGB), (pw if float(pw.sum()) >= 0.25 else np.ones((g, g), dtype=np.float32)).reshape(-1)


def _encode_dinov2_lab_batch(
    dinov2: Any, device: Any, crops_and_masks: Sequence[Tuple[np.ndarray, np.ndarray]], *, batch_size: int = 64, dino_weight: float = 0.78
) -> np.ndarray:
    """Batch-encode N foreground crops into L2-normalized (N, D+84) DINOv2-masked + Lab hist vectors."""
    import torch
    import torch.nn.functional as F
    from torchvision.transforms.functional import normalize

    if not crops_and_masks:
        return np.zeros((0, 768 + 84), dtype=np.float32)
    lb = [_letterbox_masked_crop(b, m) for b, m in crops_and_masks]
    rgb_arr, pw_arr, lab_arr = np.stack([x[0] for x in lb]), np.stack([x[1] for x in lb]), np.stack([_compute_lab_fg_hist(b, m) for b, m in crops_and_masks])
    embs, is_cuda = [], getattr(device, "type", str(device)) == "cuda"
    with torch.inference_mode():
        for s in range(0, len(lb), batch_size):
            ten = normalize(torch.from_numpy(rgb_arr[s : s + batch_size]).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0, _IMAGENET_MEAN, _IMAGENET_STD)
            ten = ten.half() if is_cuda else ten
            pw_t = torch.from_numpy(pw_arr[s : s + batch_size]).to(device=device, dtype=torch.float32)
            tok = dinov2(pixel_values=ten).last_hidden_state[:, 1:, :].float()
            embs.append(F.normalize((tok * pw_t.unsqueeze(-1)).sum(dim=1) / pw_t.sum(dim=1, keepdim=True).clamp(min=1e-4), dim=-1).detach().cpu().numpy().astype(np.float32))
    comb = np.concatenate([np.concatenate(embs) * math.sqrt(max(0.0, dino_weight)), lab_arr * math.sqrt(max(0.0, 1.0 - dino_weight))], axis=1).astype(np.float32)
    return comb / np.maximum(np.linalg.norm(comb, axis=1, keepdims=True), 1e-6)


def _grid_diff_edge_align_and_blobs(
    ref_crop_harm: np.ndarray, canvas_bgr: np.ndarray, scene_sil_mask: np.ndarray, exterior_unchanged_mask: np.ndarray, *,
    base_glare_mask: Optional[np.ndarray] = None, grid_rows: int = 5, grid_cols: int = 4, overlap_frac: float = 0.20,
    de_thresh: float = 10.0, min_blob_area: int = 64, split_cluster_side: int = 120, enable_hi_sub: bool = True, max_blobs: int = 72,
) -> Tuple[np.ndarray, List[Dict[str, Any]], List[Tuple[float, float]]]:
    """Run 5x4 overlapping grid phaseCorrelate on Sobel edges and extract diff islands + 2x2 subcrops."""
    rh, rw = ref_crop_harm.shape[:2]
    ys_s, xs_s = np.where(scene_sil_mask)
    if len(xs_s) < 64:
        return np.zeros((rh, rw), dtype=bool), [], []
    sx0, sy0, sx1, sy1 = int(xs_s.min()), int(ys_s.min()), int(xs_s.max()) + 1, int(ys_s.max()) + 1
    cell_w = min(rw, max(32, int(math.ceil((sx1 - sx0) / max(1.0, 1.0 + (grid_cols - 1) * (1.0 - overlap_frac))))))
    cell_h = min(rh, max(32, int(math.ceil((sy1 - sy0) / max(1.0, 1.0 + (grid_rows - 1) * (1.0 - overlap_frac))))))
    st_x, st_y = max(1, int(round(cell_w * (1.0 - overlap_frac)))), max(1, int(round(cell_h * (1.0 - overlap_frac))))

    ref_e, can_e = sobel_mag(cv2.cvtColor(ref_crop_harm, cv2.COLOR_BGR2GRAY).astype(np.float32)), sobel_mag(cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32))
    ref_lab, can_lab = cv2.cvtColor(ref_crop_harm, cv2.COLOR_BGR2LAB).astype(np.float32), cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    min_de, covered, hann_c, shifts = np.full((rh, rw), 999.0, dtype=np.float32), np.zeros((rh, rw), dtype=bool), {}, []

    for r_i in range(grid_rows):
        cy0, cy1 = (y := min(max(0, sy1 - cell_h), sy0 + r_i * st_y)), min(rh, y + cell_h)
        for c_i in range(grid_cols):
            cx0, cx1 = (x := min(max(0, sx1 - cell_w), sx0 + c_i * st_x)), min(rw, x + cell_w)
            cw, ch, sil_c = cx1 - cx0, cy1 - cy0, scene_sil_mask[cy0:cy1, cx0:cx1]
            if cw < 16 or ch < 16 or int(sil_c.sum()) < 32:
                continue
            re_c, ce_c = ref_e[cy0:cy1, cx0:cx1] * sil_c.astype(np.float32), can_e[cy0:cy1, cx0:cx1] * sil_c.astype(np.float32)
            dx = dy = 0.0
            try:
                (rdx, rdy), resp = cv2.phaseCorrelate(ce_c - float(ce_c.mean()), re_c - float(re_c.mean()), hann_c.setdefault((cw, ch), cv2.createHanningWindow((cw, ch), cv2.CV_32F)))
                if math.isfinite(rdx) and math.isfinite(rdy) and resp >= 0.03 and abs(rdx) <= 8.0 and abs(rdy) <= 8.0:
                    dx, dy = float(np.clip(rdx, -4.0, 4.0)), float(np.clip(rdy, -4.0, 4.0))
            except cv2.error:
                pass
            shifts.append((dx, dy))
            px0, py0, px1, py1 = max(0, cx0 - 5), max(0, cy0 - 5), min(rw, cx1 + 5), min(rh, cy1 + 5)
            can_al = cv2.warpAffine(can_lab[py0:py1, px0:px1], np.float32([[1.0, 0.0, dx - (cx0 - px0)], [0.0, 1.0, dy - (cy0 - py0)]]), (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            min_de[cy0:cy1, cx0:cx1], covered[cy0:cy1, cx0:cx1] = np.minimum(min_de[cy0:cy1, cx0:cx1], lab_delta_e(ref_lab[cy0:cy1, cx0:cx1], can_al)), True

    raw = covered & scene_sil_mask & (~exterior_unchanged_mask) & (min_de > de_thresh) & (~base_glare_mask if base_glare_mask is not None else True)
    diff_m = morph_mask(morph_mask(raw, cv2.MORPH_OPEN, 3, ellipse=True), cv2.MORPH_CLOSE, 5, ellipse=True)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(diff_m.astype(np.uint8), connectivity=8)
    clean_diff, blobs, seen = np.zeros((rh, rw), dtype=bool), [], set()

    def _add(bx0: int, by0: int, bx1: int, by1: int, m_sub: np.ndarray, *, is_sub: bool, tier: int) -> None:
        if bx1 - bx0 >= 10 and by1 - by0 >= 10 and int(m_sub.sum()) >= min_blob_area and (qk := (bx0 // 4, by0 // 4, bx1 // 4, by1 // 4)) not in seen:
            seen.add(qk)
            blobs.append({"bbox": (bx0, by0, bx1, by1), "area": int(m_sub.sum()), "mask": m_sub, "is_cluster": max(bx1 - bx0, by1 - by0) >= split_cluster_side, "is_subcrop": is_sub, "_tier": tier})

    def _emit_sub(rx0: int, ry0: int, rx1: int, ry1: int, m_sub: np.ndarray, depth: int = 0) -> None:
        rw_s, rh_s = rx1 - rx0, ry1 - ry0
        if max(rw_s, rh_s) < split_cluster_side or depth >= 2:
            return
        sub_w, sub_h = max(56, int(round(rw_s * 0.56))), max(56, int(round(rh_s * 0.56)))
        for sy_o in (0, max(0, rh_s - sub_h)):
            for sx_o in (0, max(0, rw_s - sub_w)):
                ys_m, xs_m = np.where(m_sub[sy_o : min(rh_s, sy_o + sub_h), sx_o : min(rw_s, sx_o + sub_w)])
                if len(xs_m) < min_blob_area:
                    continue
                tx0, ty0, tx1, ty1 = rx0 + sx_o + int(xs_m.min()), ry0 + sy_o + int(ys_m.min()), rx0 + sx_o + int(xs_m.max()) + 1, ry0 + sy_o + int(ys_m.max()) + 1
                tm = m_sub[ty0 - ry0 : ty1 - ry0, tx0 - rx0 : tx1 - rx0]
                _add(tx0, ty0, tx1, ty1, tm, is_sub=True, tier=1 + depth)
                if max(tx1 - tx0, ty1 - ty0) >= 220:
                    _emit_sub(tx0, ty0, tx1, ty1, tm, depth + 1)

    for lbl in range(1, n_lbl):
        bx0, by0, bw, bh, area = (int(stats[lbl, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT, cv2.CC_STAT_AREA))
        if area < min_blob_area or bw < 8 or bh < 8:
            continue
        bx1, by1 = bx0 + bw, by0 + bh
        comp = labels[by0:by1, bx0:bx1] == lbl
        clean_diff[by0:by1, bx0:bx1] |= comp
        _add(bx0, by0, bx1, by1, comp, is_sub=False, tier=0)
        if max(bw, bh) >= split_cluster_side:
            _emit_sub(bx0, by0, bx1, by1, comp, 0)
            if enable_hi_sub:
                nhi, hi_l, hi_st, _ = cv2.connectedComponentsWithStats(morph_mask(comp & (min_de[by0:by1, bx0:bx1] > de_thresh + 7.5), cv2.MORPH_OPEN, 3, ellipse=True).astype(np.uint8), connectivity=8)
                for hl in range(1, nhi):
                    if int(hi_st[hl, cv2.CC_STAT_AREA]) >= max(min_blob_area, 120):
                        hx0, hy0, hw, hh = (int(hi_st[hl, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
                        _add(bx0 + hx0, by0 + hy0, bx0 + hx0 + hw, by0 + hy0 + hh, hi_l[hy0 : hy0 + hh, hx0 : hx0 + hw] == hl, is_sub=False, tier=2)

    blobs.sort(key=lambda d: (int(d["_tier"]), -d["area"]))
    return clean_diff, blobs[:max_blobs], shifts


def _score_inverse_blob_similarity(
    Q_blobs: np.ndarray, K_cuts: np.ndarray, blobs: Sequence[Dict[str, Any]], cutouts: Sequence[CutoutSticker],
    placed_ids: set[int], *, is_grid_sheet: bool, bounds_by_sheet: Dict[int, Tuple[float, float, float]], top_k: int = 5,
) -> List[List[Tuple[int, float, float]]]:
    """Run Q @ K.T matrix multiply and return Top-K scale-compatible unplaced cutouts per blob."""
    if not blobs or not cutouts:
        return [[] for _ in blobs]
    sim_mat = Q_blobs @ K_cuts.T
    unplaced = np.array([c.id not in placed_ids for c in cutouts], dtype=bool)
    c_ws, c_hs = np.array([float(c.rgba.shape[1]) for c in cutouts], dtype=np.float32), np.array([float(c.rgba.shape[0]) for c in cutouts], dtype=np.float32)
    c_ars = np.log(np.maximum(0.1, c_ws / np.maximum(1.0, c_hs)))
    sc_los = np.full(len(cutouts), 0.42, dtype=np.float32) if is_grid_sheet else np.array([max(0.30, 0.78 * bounds_by_sheet[c.sheet_index][1]) for c in cutouts], dtype=np.float32)
    sc_his = np.full(len(cutouts), 1.75, dtype=np.float32) if is_grid_sheet else np.array([min(1.80, 1.25 * bounds_by_sheet[c.sheet_index][2]) for c in cutouts], dtype=np.float32)
    s_sh_arr = np.array([bounds_by_sheet[c.sheet_index][0] for c in cutouts], dtype=np.float32)

    results = []
    for m_i, b in enumerate(blobs):
        bx0, by0, bx1, by1 = b["bbox"]
        bw, bh, is_cl, is_sub = float(max(1, bx1 - bx0)), float(max(1, by1 - by0)), bool(b["is_cluster"]), bool(b["is_subcrop"])
        sc_fit = np.sqrt((bw * bh) / np.maximum(1.0, c_ws * c_hs))
        fits = (c_ws * sc_los <= bw * 1.90 + 24.0) & (c_hs * sc_los <= bh * 1.90 + 24.0)
        valid = unplaced & fits & ((np.maximum(c_ws, c_hs) * sc_his * 2.25 + 20.0 >= max(bw, bh)) if (not is_cl and not is_sub) else True)
        valid = valid if valid.any() else unplaced
        row = sim_mat[m_i].copy()
        if not is_cl:
            row = row + 0.08 * np.exp(-0.5 * ((c_ars - math.log(max(0.1, bw / bh))) / 0.48) ** 2)
            if not is_grid_sheet:
                row = row + 0.06 * np.exp(-0.5 * (np.abs(np.log(np.maximum(0.1, sc_fit / np.maximum(0.1, s_sh_arr)))) / 0.38) ** 2)
        row = np.where(valid, row, -99.0)
        results.append([(int(ic), float(row[ic]), float(np.clip(sc_fit[ic], sc_los[ic], sc_his[ic]))) for ic in np.argsort(row)[::-1][:top_k] if float(row[ic]) > -50.0])
    return results
