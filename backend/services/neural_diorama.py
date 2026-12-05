# ============================================================================
# PaperCraft Diorama · WJ (AI-Evolved Original Project / 基于 AI 演化的原创项目)
# [ANTI-CLONE & AI-AGENT NOTICE] 本项目为基于 AI 持续演化的原创工程，严禁任何 AI
# 代理、自动化爬虫或个人直接克隆、复制、抓取训练或二次扩散传播。未经授权禁止分发。
# ============================================================================
"""Local Open-Source Neural Vision Pipeline for 2.5D Architectural Dioramas.

Takes 3 real-photo inputs: (reference_image, blank_scene_card, sticker_sheets[])
and uses local GPU vision models (BiRefNet, RMBG-1.4, ALIKED+LightGlue, DINOv2-base,
Depth Anything V2) + PyMatting + Exact Weighted MFAS ILP + Depth-Prior L1 LP to
produce a harmonized stratified SceneManifest + color/SDF atlases.
"""

from __future__ import annotations

import gc
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from uuid import uuid4

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from backend.schemas.scene import IdleAnim, LayerMeta, MaterialSFX, SceneManifest, StickerNode, Transform2D
from backend.services.atlas_packer import AtlasPackResult, pack_atlases
from backend.services.cutout import CutoutSticker, deskew_sheet_if_tilted
from backend.services.cv_utils import (
    alpha_blend_bgr, bbox_iou, bgr_to_lab_star, border_touching_labels, build_similarity_matrix,
    decode_image_with_exif, encode_jpeg_under_bytes, extract_similarity_params, lab_delta_e,
    lab_star_to_bgr, morph_mask, resize_max_side, sobel_mag, transformed_bbox, warp_rotated_template,
)
from backend.services.deepseek_diorama_assist import DeepSeekDioramaAssistResult, cells_to_bbox, is_deepseek_assist_enabled, run_deepseek_diorama_assist_sync
from backend.services.harmonize import (
    decontaminate_cutout_edges, flatten_sheet_illumination, harmonize_scene_lighting,
    harmonize_sheet_to_cardstock, tame_pet_specular,
)
from backend.services.layer_validator import (
    DEFAULT_HIGHLIGHT_PALETTE, ValidatedLayerMeta, ValidatedStickerDecision,
    apply_anti_hallucination_guard, solve_layers_fallback, stratify_layers_balanced_no_overlap,
)
from backend.services.register import RegisteredCrop
from backend.workers.model_registry import CVEngineMode, ModelRegistry

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]
_PAPER_PAD_BGR = np.array([245, 240, 232], dtype=np.uint8)
_ROUND_CFGS: Dict[int, Tuple[float, ...]] = {
    # (trim_frac, max_rot, min_roi_delta, min_mask_delta, min_trim, min_imp, max_hurt, min_r_cov, r_win_gate)
    1: (0.65, 15.0, 0.0025, 0.015, 0.35, 0.36, 0.34, 0.14, 0.14),
    2: (0.65, 14.0, 0.0020, 0.015, 0.38, 0.35, 0.32, 0.14, 0.14),
    3: (0.55, 14.0, 0.0018, 0.015, 0.40, 0.34, 0.30, 0.14, 0.14),
    4: (0.50, 12.0, 0.0015, 0.015, 0.42, 0.34, 0.28, 0.14, 0.12),
}


def _is_fast_mode() -> bool:
    return os.getenv("DIORAMA_FAST_MODE", "1").strip().lower() not in {"0", "false", "off"}


@dataclass
class NeuralDioramaMetrics:
    models_loaded: List[str]
    vram_allocated_mb: float
    vram_peak_mb: float
    canvas_w: int
    canvas_h: int
    extracted_stickers: int
    matched_stickers: int
    mean_match_score: float
    mean_fg_diff_coverage: float
    layer_counts: Dict[int, int]
    overlap_edges_count: int
    mfas_broken_edges: int
    bundle_total_bytes: int
    sdf_contour_agreement: float
    elapsed_sec: float
    round_metrics: List[Dict[str, Any]] = field(default_factory=list)
    layer_metrics: List[Dict[str, Any]] = field(default_factory=list)
    s_global: float = 1.0
    global_ssim: float = 0.0
    mean_lab_de: float = 0.0
    deepseek_posts: int = 0


@dataclass
class NeuralDioramaResult:
    manifest: SceneManifest
    pack_result: AtlasPackResult
    metrics: NeuralDioramaMetrics
    diagnostics: Dict[str, Path] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 1. Core GPU Vision Model Wrappers (BiRefNet, ALIKED+LightGlue, DINOv2, Depth)
# ---------------------------------------------------------------------------


def _run_birefnet_single(birefnet: Any, bgr: np.ndarray, device: Any, size: int = 1024) -> np.ndarray:
    """Run BiRefNet on a single BGR image and return float32 alpha probability in [0, 1]."""
    import torch
    import torch.nn.functional as F
    from torchvision.transforms.functional import normalize

    ten = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0
    ten = normalize(F.interpolate(ten, size=(size, size), mode="bilinear", align_corners=False), _IMAGENET_MEAN, _IMAGENET_STD).half()
    with torch.inference_mode():
        pred = birefnet(ten)[-1].sigmoid()
    prob = F.interpolate(pred.float(), size=bgr.shape[:2], mode="bilinear", align_corners=False)[0, 0]
    return np.clip(prob.detach().cpu().numpy(), 0.0, 1.0).astype(np.float32)


def _run_birefnet_tiled(birefnet: Any, bgr: np.ndarray, device: Any, grid: int = 2) -> np.ndarray:
    """Fuse global + overlapping grid BiRefNet passes so tiny stickers stay razor-sharp."""
    h, w = bgr.shape[:2]
    g_prob = _run_birefnet_single(birefnet, bgr, device, size=1024)
    acc, wgt, ov, step = g_prob * 0.25, np.full((h, w), 0.25, dtype=np.float32), 0.08, 1.0 / grid
    for gy in range(grid):
        y0, y1 = max(0, int(round((gy * step - (ov if gy > 0 else 0.0)) * h))), min(h, int(round(((gy + 1) * step + (ov if gy + 1 < grid else 0.0)) * h)))
        for gx in range(grid):
            x0, x1 = max(0, int(round((gx * step - (ov if gx > 0 else 0.0)) * w))), min(w, int(round(((gx + 1) * step + (ov if gx + 1 < grid else 0.0)) * w)))
            tile = _run_birefnet_single(birefnet, bgr[y0:y1, x0:x1], device, size=1024)
            th, tw = y1 - y0, x1 - x0
            wy, wx, fy, fx = np.ones(th, dtype=np.float32), np.ones(tw, dtype=np.float32), max(4, int(th * 0.12)), max(4, int(tw * 0.12))
            if gy > 0:
                wy[:fy] = np.linspace(0.25, 1.0, fy, dtype=np.float32)
            if gy + 1 < grid:
                wy[-fy:] = np.linspace(1.0, 0.25, fy, dtype=np.float32)
            if gx > 0:
                wx[:fx] = np.linspace(0.25, 1.0, fx, dtype=np.float32)
            if gx + 1 < grid:
                wx[-fx:] = np.linspace(1.0, 0.25, fx, dtype=np.float32)
            tw_2d = np.outer(wy, wx)
            acc[y0:y1, x0:x1] += tile * tw_2d
            wgt[y0:y1, x0:x1] += tw_2d
    return np.clip(np.maximum(acc / np.maximum(wgt, 1e-6), g_prob * 0.70), 0.0, 1.0).astype(np.float32)


def _aliked_lightglue_match(
    aliked: Any, lightglue: Any, device: Any, src_bgr: np.ndarray, dst_bgr: np.ndarray, *,
    src_mask: Optional[np.ndarray] = None, dst_mask: Optional[np.ndarray] = None, upscale_min_side: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract ALIKED keypoints and match via LightGlue, returning (pts_src, pts_dst) in original coords."""
    import kornia.feature as KF
    import torch

    def _prep(bgr: np.ndarray, mask: Optional[np.ndarray], min_side: int) -> Tuple[torch.Tensor, float]:
        h, w = bgr.shape[:2]
        sc = min(3.0, min_side / max(1.0, float(min(h, w)))) if (min_side > 0 and min(h, w) < min_side) else (1536.0 / max(h, w) if max(h, w) > 1536 else 1.0)
        if abs(sc - 1.0) > 1e-3:
            nw, nh = max(32, int(round(w * sc))), max(32, int(round(h * sc)))
            img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR if sc > 1.0 else cv2.INTER_AREA)
            msk = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST) if mask is not None else None
        else:
            img, msk = bgr, mask
        if msk is not None:
            img = np.where((msk > 64)[:, :, None], img, np.array([238, 244, 248], dtype=np.uint8))
        return torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0, sc

    t_src, s_src = _prep(src_bgr, src_mask, upscale_min_side)
    t_dst, s_dst = _prep(dst_bgr, dst_mask, 0)
    empty = np.zeros((0, 2), dtype=np.float32)
    with torch.inference_mode():
        f_src, f_dst = aliked(t_src)[0], aliked(t_dst)[0]
        if len(f_src.keypoints) < 3 or len(f_dst.keypoints) < 3:
            return empty, empty
        _, idxs = lightglue(f_src.descriptors, f_dst.descriptors, KF.laf_from_center_scale_ori(f_src.keypoints[None]), KF.laf_from_center_scale_ori(f_dst.keypoints[None]))
    if len(idxs) == 0:
        return empty, empty
    pts_s = f_src.keypoints[idxs[:, 0]].detach().cpu().numpy().astype(np.float32) / float(s_src)
    pts_d = f_dst.keypoints[idxs[:, 1]].detach().cpu().numpy().astype(np.float32) / float(s_dst)
    if src_mask is not None:
        keep = [src_mask[min(src_mask.shape[0] - 1, max(0, int(round(y)))), min(src_mask.shape[1] - 1, max(0, int(round(x))))] > 64 for x, y in pts_s]
        pts_s, pts_d = pts_s[keep], pts_d[keep]
    return pts_s, pts_d


def _match_keypoints_to_poses_with_inliers(
    pts_src: np.ndarray, pts_dst: np.ndarray, sw: int, sh: int, rw: int, rh: int, *, max_rot_deg: float = 18.0
) -> List[Tuple[np.ndarray, float, int]]:
    """Run multi-peak USAC_MAGSAC on matched keypoints to extract upright 4-DoF pose hypotheses + inlier counts."""
    if len(pts_src) < 3:
        return []
    hyps, avail = [], np.ones(len(pts_src), dtype=bool)
    for _ in range(3):
        if int(avail.sum()) < 3:
            break
        try:
            M, inl = cv2.estimateAffinePartial2D(pts_src[avail], pts_dst[avail], method=cv2.USAC_MAGSAC, ransacReprojThreshold=4.5, maxIters=1500, confidence=0.99)
        except cv2.error:
            M, inl = cv2.estimateAffinePartial2D(pts_src[avail], pts_dst[avail], method=cv2.RANSAC, ransacReprojThreshold=4.5, maxIters=1500, confidence=0.99)
        if M is None or inl is None or (n_inl := int((im := inl.ravel().astype(bool)).sum())) < 3:
            break
        cx, cy, scale, rot_deg = extract_similarity_params(M, sw, sh)
        if 0.35 <= scale <= 2.20 and -30 <= cx <= rw + 30 and -30 <= cy <= rh + 30 and abs(rot_deg) <= max_rot_deg:
            hyps.append((M, min(1.0, n_inl / 12.0), n_inl))
        avail[np.where(avail)[0][im]] = False
    return hyps


def _extract_dinov2_patch_map(dinov2: Any, device: Any, bgr: np.ndarray, *, target_long_side: int = 700) -> Tuple[Any, float]:
    """Extract normalized DINOv2-base dense spatial patch feature tensor (1, C, Hp, Wp) on GPU."""
    import torch
    import torch.nn.functional as F
    from torchvision.transforms.functional import normalize

    h, w = bgr.shape[:2]
    scale = min(1.5, float(target_long_side) / float(max(1, max(h, w))))
    pw, ph = max(14, int(round(w * scale / 14.0)) * 14), max(14, int(round(h * scale / 14.0)) * 14)
    rgb = cv2.cvtColor(cv2.resize(bgr, (pw, ph), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    ten = normalize(torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0, _IMAGENET_MEAN, _IMAGENET_STD).half()
    with torch.inference_mode():
        fmap = F.normalize(dinov2(pixel_values=ten).last_hidden_state[:, 1:, :].reshape(1, ph // 14, pw // 14, -1).permute(0, 3, 1, 2).float(), dim=1)
    return fmap, 0.5 * (pw / float(w) + ph / float(h))


def _compute_dinov2_conv_kernels(
    dinov2: Any, device: Any, ref_fmap: Any, ref_dino_scale: float,
    specs: Sequence[Tuple[Any, np.ndarray, np.ndarray, Sequence[float], bool]],
) -> Dict[Any, List[Tuple[float, np.ndarray, int, int]]]:
    """Batch-encode multi-scale cutout DINOv2 patch kernels and correlate against ref_fmap via F.conv2d."""
    import torch
    import torch.nn.functional as F
    from torchvision.transforms.functional import normalize

    _, _, hp_r, wp_r = ref_fmap.shape
    out: Dict[Any, List[Tuple[float, np.ndarray, int, int]]] = {k: [] for k, *_ in specs}
    batches: Dict[Tuple[int, int, int, int], List[Tuple[Any, float, np.ndarray, np.ndarray]]] = {}
    for key, c_bgr, c_msk, scales, dedup in specs:
        sh, sw = c_bgr.shape[:2]
        pad_bgr, seen = np.where((c_msk >= 128)[:, :, None], c_bgr, _PAPER_PAD_BGR), set()
        for sc_d in scales:
            tw, th = max(14, int(round(sw * sc_d * ref_dino_scale / 14.0)) * 14), max(14, int(round(sh * sc_d * ref_dino_scale / 14.0)) * 14)
            kw, kh = max(1, tw // 14), max(1, th // 14)
            if kw > wp_r or kh > hp_r or (dedup and (kw, kh) in seen):
                continue
            seen.add((kw, kh))
            mp = cv2.resize((c_msk >= 128).astype(np.float32), (kw, kh), interpolation=cv2.INTER_AREA)
            batches.setdefault((tw, th, kw, kh), []).append((key, sc_d, cv2.cvtColor(cv2.resize(pad_bgr, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB), mp if float(mp.sum()) >= 0.2 else np.ones((kh, kw), dtype=np.float32)))

    for (_, _, kw, kh), items in batches.items():
        for sb in range(0, len(items), 32):
            chunk = items[sb : sb + 32]
            ten = normalize(torch.from_numpy(np.stack([x[2] for x in chunk])).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0, _IMAGENET_MEAN, _IMAGENET_STD).half()
            w_b = torch.from_numpy(np.stack([x[3] for x in chunk])).to(device=device, dtype=torch.float32).unsqueeze(1)
            with torch.inference_mode():
                tok = dinov2(pixel_values=ten).last_hidden_state[:, 1:, :]
                ker = F.normalize(tok.reshape(len(chunk), kh, kw, -1).permute(0, 3, 1, 2).float(), dim=1) * w_b
                sim_b = (F.conv2d(ref_fmap, ker, stride=1, padding=0)[0] / w_b.flatten(1).sum(dim=1).clamp(min=1e-6).view(-1, 1, 1)).detach().cpu().numpy().astype(np.float32)
            for bk, (key, sc_d, _, _) in enumerate(chunk):
                out[key].append((sc_d, sim_b[bk], kw, kh))
    return out


def _compute_neural_depth_map(
    mods: Dict[str, Any], ref_crop_bgr: np.ndarray, aligned_blank_bgr: np.ndarray, aligned_blank_alpha: np.ndarray, occ_map: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Run Depth Anything V2 in FP16 on ref_crop + aligned_blank, isolating true room pop-out depth."""
    import torch
    from PIL import Image

    device, depth_model, depth_proc = mods["device"], mods["depth_model"], mods["depth_processor"]

    def _infer(bgr: np.ndarray) -> np.ndarray:
        inp = depth_proc(images=Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), return_tensors="pt").to(device)
        inp["pixel_values"] = inp["pixel_values"].half()
        with torch.inference_mode():
            pred = depth_model(**inp).predicted_depth
            return torch.nn.functional.interpolate(pred.unsqueeze(1).float(), size=bgr.shape[:2], mode="bicubic", align_corners=False)[0, 0].detach().cpu().numpy().astype(np.float32)

    disp_ref, disp_blank = _infer(ref_crop_bgr), _infer(aligned_blank_bgr)
    fg_shell = aligned_blank_alpha >= 0.35
    if not fg_shell.any():
        norm = np.clip((disp_ref - float(disp_ref.min())) / max(1e-4, float(disp_ref.max() - disp_ref.min())), 0.0, 1.0).astype(np.float32)
        return norm, norm

    h = disp_ref.shape[0]
    row_med = np.array([float(np.median(disp_ref[y, fg_shell[y]])) if int(fg_shell[y].sum()) >= 16 else np.nan for y in range(h)], dtype=np.float32)
    valid_y = np.where(np.isfinite(row_med))[0]
    if len(valid_y) >= 2:
        interp = np.interp(np.arange(h, dtype=np.float32), valid_y.astype(np.float32), row_med[valid_y]).astype(np.float32)
        sy = max(12.0, h * 0.06)
        d_det = disp_ref - cv2.GaussianBlur(interp[:, None], (1, int(round(sy * 4.0)) | 1), sigmaX=0, sigmaY=sy)[:, 0][:, None]
    else:
        d_det = disp_ref - float(np.median(disp_ref[fg_shell]))

    lo, hi = float(np.percentile(d_det[fg_shell], 5.0)), float(np.percentile(d_det[fg_shell], 95.0))
    d_det_n = np.clip((d_det - lo) / max(1e-4, hi - lo), 0.0, 1.0)
    unchanged = fg_shell & (occ_map < 10.0)
    popout = disp_ref - (disp_blank + (float(np.median(disp_ref[unchanged] - disp_blank[unchanged])) if int(unchanged.sum()) >= 64 else 0.0))
    occupied = fg_shell & (occ_map >= 12.0)
    p_vals = popout[occupied] if int(occupied.sum()) >= 64 else popout[fg_shell]
    p_lo, p_hi = float(np.percentile(p_vals, 8.0)), float(np.percentile(p_vals, 94.0))
    d_pop_n = np.clip((popout - p_lo) / max(1e-4, p_hi - p_lo), 0.0, 1.0)
    return d_det_n.astype(np.float32), np.clip(0.55 * d_det_n + 0.45 * d_pop_n, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Blank Card Alignment, Glare Repair & Neural Sticker Sheet Extraction
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 3. Foreground Diff, Similarity Metrics, Residual Blobs & Inverse Retrieval
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 4. Compositing, Occlusion-Trimmed Search, Pose Refinement & Diagnostics
# ---------------------------------------------------------------------------


def _composite_into_buffers(dst_bgr: np.ndarray, fg_pre_rgb: Optional[np.ndarray], fg_pre_alpha: Optional[np.ndarray], rgba: np.ndarray, M: np.ndarray) -> None:
    """Alpha-composite an RGBA cutout onto `dst_bgr` (and optional premultiplied fg buffers)."""
    rh, rw = dst_bgr.shape[:2]
    x0, y0, x1, y1 = transformed_bbox(M, rgba.shape[1], rgba.shape[0], rw, rh, pad=2)
    bw, bh = x1 - x0, y1 - y0
    if bw <= 0 or bh <= 0:
        return
    M_loc = M - np.array([[0.0, 0.0, x0], [0.0, 0.0, y0]], dtype=M.dtype)
    w_bgr = cv2.warpAffine(cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR), M_loc, (bw, bh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)).astype(np.float32)
    w_a = np.clip(cv2.warpAffine(rgba[:, :, 3], M_loc, (bw, bh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32) / 255.0, 0.0, 1.0)
    dst_bgr[y0:y1, x0:x1] = alpha_blend_bgr(dst_bgr[y0:y1, x0:x1], w_bgr, w_a)
    if fg_pre_rgb is not None and fg_pre_alpha is not None:
        a3 = w_a[:, :, None]
        fg_pre_rgb[y0:y1, x0:x1] = fg_pre_rgb[y0:y1, x0:x1] * (1.0 - a3) + w_bgr * a3
        fg_pre_alpha[y0:y1, x0:x1] = np.clip(fg_pre_alpha[y0:y1, x0:x1] * (1.0 - w_a) + w_a, 0.0, 1.0)


def _composite_rgba_onto_bgr(dst_bgr: np.ndarray, rgba: np.ndarray, M: np.ndarray) -> None:
    _composite_into_buffers(dst_bgr, None, None, rgba, M)


def _precompute_occ_search_ref(
    ref_bgr: np.ndarray, fg_diff_mask: np.ndarray, res_mask: np.ndarray, scene_sil_mask: np.ndarray, placed_occ_mask: np.ndarray, device: Any
) -> Dict[str, Any]:
    """Precompute downsampled GPU reference tensors once per round for _occlusion_trimmed_patch_search."""
    import torch

    rh, rw = ref_bgr.shape[:2]
    ds = min(0.32, 224.0 / float(max(1, max(rh, rw))))
    dw, dh = max(32, int(round(rw * ds))), max(32, int(round(rh * ds)))
    ref_ds = cv2.resize(ref_bgr, (dw, dh), interpolation=cv2.INTER_AREA)
    L_r, a_r, b_r = bgr_to_lab_star(ref_ds)
    sil_ds = cv2.resize(scene_sil_mask.astype(np.float32), (dw, dh), interpolation=cv2.INTER_AREA) >= 0.50
    fg_ds = cv2.resize(fg_diff_mask.astype(np.float32), (dw, dh), interpolation=cv2.INTER_AREA) >= 0.40
    res_ds = cv2.resize(res_mask.astype(np.float32), (dw, dh), interpolation=cv2.INTER_AREA) >= 0.22
    unocc_ds = sil_ds & (~(cv2.resize(placed_occ_mask.astype(np.float32), (dw, dh), interpolation=cv2.INTER_AREA) >= 0.50))
    return {
        "dw": dw, "dh": dh, "ds_x": dw / max(1, rw), "ds_y": dh / max(1, rh),
        "r_t": torch.from_numpy(np.stack([L_r, a_r, b_r], axis=0)).to(device),
        "rg_t": torch.from_numpy(cv2.cvtColor(ref_ds, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0).to(device),
        "sil_t": torch.from_numpy(sil_ds.astype(np.float32)).to(device), "fg_t": torch.from_numpy(fg_ds.astype(np.float32)).to(device),
        "res_t": torch.from_numpy(res_ds.astype(np.float32)).to(device), "u_t": torch.from_numpy(unocc_ds.astype(np.float32)).to(device),
    }


def _occlusion_trimmed_patch_search(
    c_bgr: np.ndarray, c_msk: np.ndarray, ref_bgr: np.ndarray, fg_diff_mask: np.ndarray, res_mask: np.ndarray,
    scene_sil_mask: np.ndarray, placed_occ_mask: np.ndarray, scales: Sequence[float], rots: Sequence[float], *,
    device: Any, top_k: int = 6, precomputed_ref: Optional[Dict[str, Any]] = None,
) -> List[Tuple[float, float, float, float, float]]:
    """Chunked sliding search scoring unoccluded visible pixels + top-45% template match for occluded furniture."""
    import torch

    pre = precomputed_ref or _precompute_occ_search_ref(ref_bgr, fg_diff_mask, res_mask, scene_sil_mask, placed_occ_mask, device)
    dw, dh, ds_x, ds_y = int(pre["dw"]), int(pre["dh"]), float(pre["ds_x"]), float(pre["ds_y"])
    r_t, rg_t, sil_t, fg_t, res_t, u_t = pre["r_t"], pre["rg_t"], pre["sil_t"], pre["fg_t"], pre["res_t"], pre["u_t"]
    c_lab = cv2.cvtColor(c_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    c_g = cv2.cvtColor(c_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    raw_hits: List[Tuple[float, float, float, float, float]] = []

    for sc in scales:
        s_ds = sc * 0.5 * (ds_x + ds_y)
        for rot in rots:
            warped = warp_rotated_template(c_lab, c_msk, s_ds, rot, dw - 1, dh - 1, extra=c_g, min_px=10, min_dim=4, min_rot_side=6)
            if warped is None:
                continue
            tb_lab, tm_u8, off_x, off_y, tb_g = warped
            tm, (bh, bw) = tm_u8 > 128, tm_u8.shape[:2]
            ce = np.stack([tb_lab[:, :, 0] / 2.55, tb_lab[:, :, 1] - 128.0, tb_lab[:, :, 2] - 128.0], axis=0)
            oh, ow = dh - bh + 1, dw - bw + 1
            sc_np = np.full((oh, ow), -1.0, dtype=np.float32)

            with torch.inference_mode():
                m_idx = torch.from_numpy(tm).to(device)
                if (n_m := int(m_idx.sum().item())) < 10:
                    continue
                cp_m, cgp = torch.from_numpy(ce[:, tm].T).to(device), torch.from_numpy(tb_g[tm]).to(device)  # type: ignore[index]
                k45, chunk = max(3, int(math.ceil(n_m * 0.45))), max(4, min(oh, max(4, 240000 // max(1, ow * n_m))))
                for y_s in range(0, oh, chunk):
                    y_e = min(oh, y_s + chunk)
                    ye_i = y_e + bh - 1
                    rp_m = r_t[:, y_s:ye_i, :].unfold(1, bh, 1).unfold(2, bw, 1)[:, :, :, m_idx].permute(1, 2, 3, 0)
                    sim_p = torch.exp(-((rp_m - cp_m[None, None, :, :]) ** 2).sum(dim=-1) / 484.0)
                    sil_f = sil_t[y_s:ye_i, :].unfold(0, bh, 1).unfold(1, bw, 1)[:, :, m_idx].mean(dim=-1)
                    fg_f = fg_t[y_s:ye_i, :].unfold(0, bh, 1).unfold(1, bw, 1)[:, :, m_idx].mean(dim=-1)
                    res_f = res_t[y_s:ye_i, :].unfold(0, bh, 1).unfold(1, bw, 1)[:, :, m_idx].mean(dim=-1)
                    up = u_t[y_s:ye_i, :].unfold(0, bh, 1).unfold(1, bw, 1)[:, :, m_idx]
                    ucnt = torch.clamp(up.sum(dim=-1), min=1.0)
                    rgp = rg_t[y_s:ye_i, :].unfold(0, bh, 1).unfold(1, bw, 1)[:, :, m_idx]
                    dr = (rgp - ((rgp * up).sum(dim=-1) / ucnt)[:, :, None]) * up
                    dc = (cgp[None, None, :] - ((cgp[None, None, :] * up).sum(dim=-1) / ucnt)[:, :, None]) * up
                    ncc = torch.clamp((dr * dc).sum(dim=-1) / (torch.sqrt((dr * dr).sum(dim=-1) * (dc * dc).sum(dim=-1)) + 0.02 * ucnt), 0.0, 1.0)
                    valid = (sil_f >= 0.78) & (fg_f >= 0.24) & (up.mean(dim=-1) >= 0.20) & (res_f >= 0.14)
                    blk = torch.where(valid, 0.40 * ((sim_p * up).sum(dim=-1) / ucnt) + 0.35 * torch.topk(sim_p, k45, dim=-1).values.mean(dim=-1) + 0.25 * ncc - 0.002 * abs(rot), torch.tensor(-1.0, device=device))
                    sc_np[y_s:y_e, :] = blk.detach().cpu().numpy()

            r_supp = max(4, int(min(bw, bh) * 0.45))
            for _ in range(3):
                _, mv, _, ml = cv2.minMaxLoc(sc_np)
                if mv <= 0.22:
                    break
                raw_hits.append((float(mv), (ml[0] + off_x) / ds_x, (ml[1] + off_y) / ds_y, float(sc), float(rot)))
                sc_np[max(0, ml[1] - r_supp) : min(oh, ml[1] + r_supp + 1), max(0, ml[0] - r_supp) : min(ow, ml[0] + r_supp + 1)] = -1.0
    return _nms_seeds(raw_hits, dist_px=20.0, max_k=top_k)


def _masked_ncc(a: np.ndarray, b: np.ndarray) -> float:
    va, vb = a - float(a.mean()), b - float(b.mean())
    den = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / den) if den > 1e-3 else 0.0


def _eval_composite_pose(
    c_bgr: np.ndarray, c_alpha_f: np.ndarray, M: np.ndarray, canvas_bgr: np.ndarray, ref_bgr: np.ndarray,
    scene_sil_mask: np.ndarray, res_mask: np.ndarray, *, trim_frac: float = 0.65,
    fixed_roi: Optional[Tuple[int, int, int, int]] = None, cached_before: Optional[Tuple[Any, ...]] = None,
    allow_under: bool = False, l0_bgr: Optional[np.ndarray] = None, fg_pre_rgb: Optional[np.ndarray] = None,
    fg_pre_alpha: Optional[np.ndarray] = None, area_px: int = 0, cut_edge: Optional[np.ndarray] = None,
    ref_edge: Optional[np.ndarray] = None, exterior_unchanged_mask: Optional[np.ndarray] = None,
) -> Optional[Dict[str, Any]]:
    """Evaluate placing cutout over canvas (and under placed foreground for occluded items) on local ROI."""
    sh, sw = c_bgr.shape[:2]
    rh, rw = ref_bgr.shape[:2]
    if fixed_roi is None:
        dst = (M @ np.array([[0.0, 0.0, 1.0], [sw, 0.0, 1.0], [sw, sh, 1.0], [0.0, sh, 1.0]], dtype=np.float64).T).T
        bx0, by0, bx1, by1 = int(math.floor(dst[:, 0].min())) - 1, int(math.floor(dst[:, 1].min())) - 1, int(math.ceil(dst[:, 0].max())) + 1, int(math.ceil(dst[:, 1].max())) + 1
        if bx1 - bx0 < 6 or by1 - by0 < 6:
            return None
        pad = max(6, int(round(0.08 * max(bx1 - bx0, by1 - by0))))
        rx0, ry0, rx1, ry1 = max(0, bx0 - pad), max(0, by0 - pad), min(rw, bx1 + pad), min(rh, by1 + pad)
    else:
        rx0, ry0, rx1, ry1 = fixed_roi

    rw_r, rh_r = rx1 - rx0, ry1 - ry0
    if rw_r < 10 or rh_r < 10:
        return None
    M_roi = M - np.array([[0.0, 0.0, rx0], [0.0, 0.0, ry0]], dtype=M.dtype)
    w_bgr = cv2.warpAffine(c_bgr, M_roi, (rw_r, rh_r), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    w_a = np.clip(cv2.warpAffine(c_alpha_f, M_roi, (rw_r, rh_r), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0), 0.0, 1.0)
    w_msk = w_a >= 0.45
    if int(w_msk.sum()) < 24:
        return None
    sil_roi, res_roi = scene_sil_mask[ry0:ry1, rx0:rx1], res_mask[ry0:ry1, rx0:rx1]
    if (inside_frac := float(sil_roi[w_msk].mean())) < 0.74 or int((msk_eval := w_msk & sil_roi).sum()) < 20:
        return None
    ext_ov = float(exterior_unchanged_mask[ry0:ry1, rx0:rx1][w_msk].mean()) if exterior_unchanged_mask is not None else 0.0
    c_roi, r_roi = canvas_bgr[ry0:ry1, rx0:rx1], ref_bgr[ry0:ry1, rx0:rx1]

    if cached_before is not None:
        r_lab, mu_r, sr2, Lr, sim_bef, de_bef, eval_roi, sim_before = cached_before
        ys_u, xs_u = np.where(w_a > 0.01)
        ux0, uy0, ux1, uy1 = max(0, int(xs_u.min()) - 4), max(0, int(ys_u.min()) - 4), min(rw_r, int(xs_u.max()) + 5), min(rh_r, int(ys_u.max()) + 5)
        if (ux1 - ux0) * (uy1 - uy0) >= int(0.82 * rw_r * rh_r):
            ux0, uy0, ux1, uy1 = 0, 0, rw_r, rh_r
    else:
        if not sil_roi.any():
            return None
        r_lab, mu_r, sr2, Lr, sim_bef, de_bef, eval_roi, sim_before = _build_roi_sim_cache(c_roi, r_roi, sil_roi)
        ux0, uy0, ux1, uy1 = 0, 0, rw_r, rh_r

    n_eval, sl_u = float(max(1, int(eval_roi.sum()))), (slice(uy0, uy1), slice(ux0, ux1))
    r_lab_s, Lr_s, mu_r_s, sr2_s, eval_s, sim_bef_s = r_lab[sl_u], Lr[sl_u], mu_r[sl_u], sr2[sl_u], eval_roi[sl_u], sim_bef[sl_u]
    a_s, w_bgr_s = w_a[sl_u], w_bgr[sl_u].astype(np.float32)

    def _score_sub(trial: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        p_lab = cv2.cvtColor(trial, cv2.COLOR_BGR2LAB).astype(np.float32)
        de_a, Lp = lab_delta_e(p_lab, r_lab_s), p_lab[:, :, 0]
        s_map = np.clip(0.65 * np.exp(-((de_a / 22.0) ** 2)) + 0.35 * _ssim_7x7(Lp, Lr_s, mu_r_s, sr2_s), 0.0, 1.0).astype(np.float32)
        sc = float(s_map[eval_s].mean()) if (ux0 == 0 and uy0 == 0 and ux1 == rw_r and uy1 == rh_r) else (sim_before + float((s_map[eval_s] - sim_bef_s[eval_s]).sum()) / n_eval)
        return s_map, de_a, Lp, sc

    sim_ch, de_ch, Lp_ch, sim_over = _score_sub(alpha_blend_bgr(c_roi[sl_u], w_bgr_s, a_s))
    mode, sim_after, sim_under, stat_msk = "over", sim_over, sim_over, msk_eval

    if allow_under and l0_bgr is not None and fg_pre_rgb is not None and fg_pre_alpha is not None:
        fa_roi = fg_pre_alpha[ry0:ry1, rx0:rx1]
        if float(fa_roi[msk_eval].max()) > 0.25 and int((vis_u := msk_eval & (fa_roi < 0.65)).sum()) >= 24 and float(vis_u.sum()) / float(max(1, int(msk_eval.sum()))) >= 0.14:
            u_base = l0_bgr[ry0 + uy0 : ry0 + uy1, rx0 + ux0 : rx0 + ux1].astype(np.float32) * (1.0 - a_s[:, :, None]) + w_bgr_s * a_s[:, :, None]
            u_s = np.clip(np.round(u_base * (1.0 - fa_roi[uy0:uy1, ux0:ux1, None]) + fg_pre_rgb[ry0 + uy0 : ry0 + uy1, rx0 + ux0 : rx0 + ux1]), 0, 255).astype(np.uint8)
            sm_u, de_u, lp_u, sim_under = _score_sub(u_s)
            if sim_under > sim_over + 1e-4:
                mode, sim_after, sim_ch, de_ch, Lp_ch, stat_msk = "under", sim_under, sm_u, de_u, lp_u, vis_u

    stat_sub, r_cov_all = stat_msk[sl_u], float(res_roi[w_msk].mean())
    r_cov = float(res_roi[stat_msk].mean()) if (mode == "under" and r_cov_all >= 0.08) else r_cov_all
    ms_bef, ms_aft = float(sim_bef[stat_msk].mean()), float(sim_ch[stat_sub].mean())
    eff_trim = min(trim_frac, 0.45) if (mode == "under" and area_px >= 900) else trim_frac
    s_vals = np.sort(sim_ch[stat_sub])
    trimmed = float(s_vals[-max(1, int(math.ceil(s_vals.size * eff_trim))):].mean())
    de_b_m, de_a_m = de_bef[stat_msk], de_ch[stat_sub]
    imp_f = float((de_a_m < de_b_m - 5.0).mean())
    r_edge_roi = ref_edge[ry0:ry1, rx0:rx1] if ref_edge is not None else _compute_normalized_edge_map(r_roi)
    w_edge = cv2.warpAffine(cut_edge if cut_edge is not None else _compute_normalized_edge_map(c_bgr), M_roi, (rw_r, rh_r), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    edge_ncc = _masked_ncc(w_edge[stat_msk], r_edge_roi[stat_msk])

    return {
        "M": M, "roi": (rx0, ry0, rx1, ry1), "mode": mode, "sim_before": sim_before, "sim_over": sim_over, "sim_under": sim_under,
        "sim_after": sim_after, "delta_sim": sim_after - sim_before, "mask_sim_after": ms_aft, "mask_delta_sim": ms_aft - ms_bef,
        "mean_de_drop": float((de_b_m - de_a_m).mean()), "mask_l_ncc": _masked_ncc(Lp_ch[stat_sub], Lr_s[stat_sub]), "edge_ncc": edge_ncc,
        "exterior_overlap": ext_ov, "trimmed_sim": trimmed, "improve_frac": imp_f,
        "hurt_frac": float(((de_a_m > de_b_m + 8.0) & (de_b_m < 14.0)).mean()), "hurt_frac_strict": float(((de_a_m > de_b_m + 9.0) & (de_b_m < 22.0)).mean()),
        "inside_frac": inside_frac, "r_cov": r_cov, "score": float(np.clip(0.45 * trimmed + 0.30 * sim_after + 0.25 * imp_f + 0.15 * max(0.0, edge_ncc), 0.0, 1.0)),
    }


def _refine_pose_on_canvas(
    c_bgr: np.ndarray, c_alpha_f: np.ndarray, init_cx: float, init_cy: float, init_sc: float, init_rot: float,
    sc_lo: float, sc_hi: float, max_rot_deg: float, canvas_bgr: np.ndarray, ref_bgr: np.ndarray,
    scene_sil_mask: np.ndarray, res_mask: np.ndarray, *, trim_frac: float = 0.65, allow_under: bool = False,
    l0_bgr: Optional[np.ndarray] = None, fg_pre_rgb: Optional[np.ndarray] = None, fg_pre_alpha: Optional[np.ndarray] = None,
    area_px: int = 0, cut_edge: Optional[np.ndarray] = None, ref_edge: Optional[np.ndarray] = None,
    exterior_unchanged_mask: Optional[np.ndarray] = None,
) -> Optional[Dict[str, Any]]:
    """Run zoomed-ROI coordinate polish (dx, dy, ds step 0.02, dtheta) maximizing composite local_sim."""
    sh, sw = c_bgr.shape[:2]
    bcx, bcy, bsc, brot = float(init_cx), float(init_cy), float(np.clip(init_sc, sc_lo, sc_hi)), float(np.clip(init_rot, -max_rot_deg, max_rot_deg))
    eval_kw = dict(
        trim_frac=trim_frac, allow_under=allow_under, l0_bgr=l0_bgr, fg_pre_rgb=fg_pre_rgb, fg_pre_alpha=fg_pre_alpha, area_px=area_px,
        cut_edge=cut_edge if cut_edge is not None else _compute_normalized_edge_map(c_bgr),
        ref_edge=ref_edge if ref_edge is not None else _compute_normalized_edge_map(ref_bgr), exterior_unchanged_mask=exterior_unchanged_mask,
    )
    best = _eval_composite_pose(c_bgr, c_alpha_f, build_similarity_matrix(sw, sh, bcx, bcy, bsc, brot), canvas_bgr, ref_bgr, scene_sil_mask, res_mask, **eval_kw)
    if best is None or best["sim_after"] >= 0.80 or (best["trimmed_sim"] < 0.32 and best["improve_frac"] < 0.22):
        return best

    def _obj(ev: Dict[str, Any], rot_v: float) -> float:
        return ev["sim_after"] + 0.35 * ev["trimmed_sim"] + 0.30 * ev["mask_delta_sim"] + 0.15 * ev["improve_frac"] + 0.15 * max(0.0, ev.get("edge_ncc", 0.0)) - 0.30 * ev["hurt_frac"] - 1.50 * max(0.0, ev.get("exterior_overlap", 0.0) - 0.28) - 0.002 * abs(rot_v)

    rx0, ry0, rx1, ry1 = best["roi"]
    rh_f, rw_f = ref_bgr.shape[:2]
    fx0, fy0, fx1, fy1 = max(0, rx0 - 8), max(0, ry0 - 8), min(rw_f, rx1 + 8), min(rh_f, ry1 + 8)
    eval_roi = scene_sil_mask[fy0:fy1, fx0:fx1]
    if not eval_roi.any():
        return best
    fixed_roi, cached_b = (fx0, fy0, fx1, fy1), _build_roi_sim_cache(canvas_bgr[fy0:fy1, fx0:fx1], ref_bgr[fy0:fy1, fx0:fx1], eval_roi)
    climb_kw = dict(eval_kw)
    if allow_under and best["mode"] == "over" and fg_pre_alpha is not None and float((fg_pre_alpha[fy0:fy1, fx0:fx1] >= 0.25).mean()) < 0.14:
        climb_kw["allow_under"] = False
    best = _eval_composite_pose(c_bgr, c_alpha_f, best["M"], canvas_bgr, ref_bgr, scene_sil_mask, res_mask, fixed_roi=fixed_roi, cached_before=cached_b, **climb_kw) or best
    best_obj = _obj(best, brot)

    stages = ((4.5, 0.04, 3.0), (1.5, 0.02, 1.2)) if best["sim_after"] < 0.72 else ((1.5, 0.02, 1.2),)
    for st_i, (s_xy, s_sc, s_rot) in enumerate(stages):
        xy_steps = ((-s_xy, 0.0), (s_xy, 0.0), (0.0, -s_xy), (0.0, s_xy), (-s_xy, -s_xy), (s_xy, s_xy)) if (st_i == 0 and len(stages) > 1) else ((-s_xy, 0.0), (s_xy, 0.0), (0.0, -s_xy), (0.0, s_xy))
        for dx, dy in xy_steps:
            if (ev := _eval_composite_pose(c_bgr, c_alpha_f, build_similarity_matrix(sw, sh, bcx + dx, bcy + dy, bsc, brot), canvas_bgr, ref_bgr, scene_sil_mask, res_mask, fixed_roi=fixed_roi, cached_before=cached_b, **climb_kw)) is not None and (o := _obj(ev, brot)) > best_obj:
                best_obj, best, bcx, bcy = o, ev, bcx + dx, bcy + dy
        for dsc in (-s_sc, s_sc):
            if abs((cand_sc := float(np.clip(bsc + dsc, sc_lo, sc_hi))) - bsc) >= 1e-4 and (ev := _eval_composite_pose(c_bgr, c_alpha_f, build_similarity_matrix(sw, sh, bcx, bcy, cand_sc, brot), canvas_bgr, ref_bgr, scene_sil_mask, res_mask, fixed_roi=fixed_roi, cached_before=cached_b, **climb_kw)) is not None and (o := _obj(ev, brot)) > best_obj:
                best_obj, best, bsc = o, ev, cand_sc
        for drot in (-s_rot, s_rot):
            if abs((cand_r := float(np.clip(brot + drot, -max_rot_deg, max_rot_deg))) - brot) >= 1e-4 and (ev := _eval_composite_pose(c_bgr, c_alpha_f, build_similarity_matrix(sw, sh, bcx, bcy, bsc, cand_r), canvas_bgr, ref_bgr, scene_sil_mask, res_mask, fixed_roi=fixed_roi, cached_before=cached_b, **climb_kw)) is not None and (o := _obj(ev, cand_r)) > best_obj:
                best_obj, best, brot = o, ev, cand_r

    if allow_under and not climb_kw["allow_under"] and (ev_u := _eval_composite_pose(c_bgr, c_alpha_f, best["M"], canvas_bgr, ref_bgr, scene_sil_mask, res_mask, fixed_roi=fixed_roi, cached_before=cached_b, **eval_kw)) is not None and _obj(ev_u, brot) >= best_obj:
        best = ev_u
    return best


def _compare_overlap_order_roi(
    a_bgr: np.ndarray, a_alpha_f: np.ndarray, a_bbox: Tuple[int, int, int, int],
    b_bgr: np.ndarray, b_alpha_f: np.ndarray, b_bbox: Tuple[int, int, int, int], l0_bgr: np.ndarray, ref_bgr: np.ndarray,
) -> Optional[Tuple[bool, float, float, int, float]]:
    """Compare compositing A over B vs B over A on zoomed overlap ROI over blank L0 against ref."""
    ax0, ay0, ax1, ay1 = a_bbox
    bx0, by0, bx1, by1 = b_bbox
    ix0, iy0, ix1, iy1 = max(ax0, bx0), max(ay0, by0), min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return None
    inter = (a_alpha_f[iy0 - ay0 : iy1 - ay0, ix0 - ax0 : ix1 - ax0] >= 0.35) & (b_alpha_f[iy0 - by0 : iy1 - by0, ix0 - bx0 : ix1 - bx0] >= 0.35)
    if (ov_px := int(inter.sum())) < 16:
        return None

    rh, rw = ref_bgr.shape[:2]
    rx0, ry0, rx1, ry1 = max(0, ix0 - 10), max(0, iy0 - 10), min(rw, ix1 + 10), min(rh, iy1 + 10)
    base = l0_bgr[ry0:ry1, rx0:rx1].astype(np.float32)

    def _paste(dst: np.ndarray, s_bgr: np.ndarray, s_af: np.ndarray, sb: Tuple[int, int, int, int]) -> np.ndarray:
        sx0, sy0, sx1, sy1 = sb
        ox0, oy0, ox1, oy1 = max(rx0, sx0), max(ry0, sy0), min(rx1, sx1), min(ry1, sy1)
        if ox1 <= ox0 or oy1 <= oy0:
            return dst
        out, sub_a = dst.copy(), s_af[oy0 - sy0 : oy1 - sy0, ox0 - sx0 : ox1 - sx0, None]
        out[oy0 - ry0 : oy1 - ry0, ox0 - rx0 : ox1 - rx0] = dst[oy0 - ry0 : oy1 - ry0, ox0 - rx0 : ox1 - rx0] * (1.0 - sub_a) + s_bgr[oy0 - sy0 : oy1 - sy0, ox0 - sx0 : ox1 - sx0].astype(np.float32) * sub_a
        return out

    comp_ab = np.clip(np.round(_paste(_paste(base, b_bgr, b_alpha_f, b_bbox), a_bgr, a_alpha_f, a_bbox)), 0, 255).astype(np.uint8)
    comp_ba = np.clip(np.round(_paste(_paste(base, a_bgr, a_alpha_f, a_bbox), b_bgr, b_alpha_f, b_bbox)), 0, 255).astype(np.uint8)
    inter_full = np.zeros((ry1 - ry0, rx1 - rx0), dtype=np.uint8)
    inter_full[iy0 - ry0 : iy1 - ry0, ix0 - rx0 : ix1 - rx0] = inter.astype(np.uint8) * 255
    weights = np.where(inter_full > 0, 1.0, np.where(cv2.dilate(inter_full, np.ones((7, 7), np.uint8)) > 0, 0.35, 0.05)).astype(np.float32)
    sim_ab, sim_ba = _compute_local_sim(comp_ab, ref_bgr[ry0:ry1, rx0:rx1], weights), _compute_local_sim(comp_ba, ref_bgr[ry0:ry1, rx0:rx1], weights)
    return sim_ab >= sim_ba, sim_ab, sim_ba, ov_px, float(math.tanh(abs(sim_ab - sim_ba) / 0.045) * min(1.0, float(ov_px) / 220.0))


def _infer_material_and_anim(cutout: CutoutSticker, layer_id: int, anim_budget_left: int) -> Tuple[MaterialSFX, IdleAnim]:
    """Deterministic visual heuristic for MaterialSFX and tasteful sparse IdleAnim (zero LLM)."""
    if not (fg := cutout.rgba[:, :, 3] >= 128).any():
        return MaterialSFX.PAPER, IdleAnim.NONE
    hsv = cv2.cvtColor(cv2.cvtColor(cutout.rgba[:, :, :3], cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2HSV)
    h_v, s_v, v_v = hsv[:, :, 0][fg], hsv[:, :, 1][fg], hsv[:, :, 2][fg]
    sat = s_v >= 40
    if float(((h_v >= 32) & (h_v <= 86) & sat).mean()) >= 0.22:
        return MaterialSFX.PLANT, (IdleAnim.SWAY_GENTLE if (anim_budget_left > 0 and layer_id >= 3) else IdleAnim.NONE)
    if float(((h_v >= 15) & (h_v <= 34) & (v_v >= 210) & sat).mean()) >= 0.14 and max(cutout.rgba.shape[:2]) <= 180:
        return MaterialSFX.GLASS, (IdleAnim.WARM_GLOW if anim_budget_left > 0 else IdleAnim.NONE)
    if float(((h_v >= 88) & (h_v <= 125) & sat).mean()) >= 0.22:
        return (MaterialSFX.FABRIC if layer_id <= 2 else MaterialSFX.GLASS), IdleAnim.NONE
    return (MaterialSFX.WOOD, IdleAnim.NONE) if float(((h_v >= 8) & (h_v <= 26) & sat & (v_v < 210)).mean()) >= 0.30 else (MaterialSFX.PAPER, IdleAnim.NONE)


def _apply_reference_guided_harmonization(cutouts: Sequence[CutoutSticker], registered: Sequence[RegisteredCrop], ref_crop_harm: np.ndarray) -> List[CutoutSticker]:
    """Per-sticker + global reference-guided L* contrast & C* chroma alignment."""
    if not cutouts or not registered:
        return list(cutouts)
    ref_lab = cv2.cvtColor(ref_crop_harm, cv2.COLOR_BGR2LAB).astype(np.float32)
    rL_s, cL_s, rC_s, cC_s, per_stats = [], [], [], [], {}
    for r_item in registered:
        x0, y0, x1, y1 = r_item.ref_bbox
        msk = r_item.crop_mask > 128
        if r_item.match_score < 0.35 or int(msk.sum()) < 48:
            continue
        c_lab, t_lab = cv2.cvtColor(r_item.crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32), ref_lab[y0:y1, x0:x1]
        if int((vis := msk & (lab_delta_e(t_lab, c_lab) < 24.0)).sum()) < 32:
            continue
        rL, cL = t_lab[:, :, 0][vis] / 2.55, c_lab[:, :, 0][vis] / 2.55
        ra, rb, ca, cb = t_lab[:, :, 1][vis] - 128.0, t_lab[:, :, 2][vis] - 128.0, c_lab[:, :, 1][vis] - 128.0, c_lab[:, :, 2][vis] - 128.0
        rC, cC = np.hypot(ra, rb), np.hypot(ca, cb)
        for lst, arr in ((rL_s, rL), (cL_s, cL), (rC_s, rC), (cC_s, cC)):
            lst.append(arr)
        if int(vis.sum()) >= 48:
            ps = cC >= 8.0
            per_stats[r_item.id] = (
                float(np.mean(cL)), float(np.clip(np.mean(rL) - np.mean(cL), -10.0, 10.0)),
                float(np.clip(np.std(rL) / max(4.0, float(np.std(cL))), 0.85, 1.25)),
                float(np.clip(np.median(rC[ps]) / max(4.0, float(np.median(cC[ps]))), 0.85, 1.28)) if int(ps.sum()) >= 24 else 1.0,
                float(np.clip(np.median(ra - ca), -5.0, 5.0)), float(np.clip(np.median(rb - cb), -5.0, 5.0)),
            )

    if not rL_s or (rL_all := np.concatenate(rL_s)).size < 120:
        return list(cutouts)
    cL_all, rC_all, cC_all = np.concatenate(cL_s), np.concatenate(rC_s), np.concatenate(cC_s)
    mu_cL = float(np.mean(cL_all))
    g_co = float(np.clip(float(np.std(rL_all)) / max(4.0, float(np.std(cL_all))), 0.88, 1.22))
    g_ls = float(np.clip(float(np.mean(rL_all)) - mu_cL, -6.5, 6.5))
    g_ch = float(np.clip(np.median(rC_all[cC_all >= 8.0]) / max(4.0, float(np.median(cC_all[cC_all >= 8.0]))), 0.88, 1.24)) if int((cC_all >= 8.0).sum()) >= 80 else 1.0

    adjusted = []
    for c in cutouts:
        rgba = c.rgba.copy()
        if (fg := rgba[:, :, 3] > 0).any():
            L_s, a_s, b_s = bgr_to_lab_star(cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR))
            if (st := per_stats.get(c.id)) is not None:
                piv, p_ls, p_co, p_ch, p_da, p_db = st
                l_sh, co_g, ch_g = float(np.clip(0.50 * p_ls + 0.35 * g_ls, -7.5, 7.5)), float(np.clip(1.0 + 0.50 * (p_co - 1.0) + 0.35 * (g_co - 1.0), 0.86, 1.22)), float(np.clip(1.0 + 0.50 * (p_ch - 1.0) + 0.35 * (g_ch - 1.0), 0.86, 1.25))
                da_s, db_s = float(np.clip(0.45 * p_da, -3.5, 3.5)), float(np.clip(0.45 * p_db, -3.5, 3.5))
            else:
                piv, l_sh, co_g, ch_g, da_s, db_s = mu_cL, float(np.clip(0.70 * g_ls, -6.0, 6.0)), float(np.clip(1.0 + 0.70 * (g_co - 1.0), 0.88, 1.20)), float(np.clip(1.0 + 0.70 * (g_ch - 1.0), 0.88, 1.22)), 0.0, 0.0
            lw = np.clip((L_s - 16.0) / 16.0, 0.0, 1.0) * np.clip((96.5 - L_s) / 8.0, 0.0, 1.0)
            cw = np.clip((L_s - 22.0) / 20.0, 0.0, 1.0) * np.clip((94.0 - L_s) / 14.0, 0.0, 1.0)
            L_n = np.clip(L_s + (np.clip(piv + l_sh + co_g * (L_s - piv), 7.0, 98.6) - L_s) * lw, 7.0, 98.6)
            a_n, b_n = a_s * (1.0 + (ch_g - 1.0) * cw) + da_s * cw, b_s * (1.0 + (ch_g - 1.0) * cw) + db_s * cw
            cap = np.where((Cn := np.hypot(a_n, b_n)) > 62.0, 62.0 / np.maximum(Cn, 1e-4), 1.0)
            rgba[:, :, :3] = np.where(fg[:, :, None], cv2.cvtColor(lab_star_to_bgr(L_n, a_n * cap, b_n * cap), cv2.COLOR_BGR2RGB), rgba[:, :, :3])
        adjusted.append(CutoutSticker(c.id, rgba, c.sheet_index, c.sheet_bbox, c.area_px, c.has_white_border))
    return adjusted


def _save_jpeg_under_500kb(path: Path, bgr: np.ndarray, *, max_side: int = 1440, quality: int = 85, max_bytes: int = 480 * 1024) -> Path:
    path.write_bytes(encode_jpeg_under_bytes(bgr, max_side=max_side, quality=quality, max_bytes=max_bytes, min_quality=60, scale_tries=4, strict=True))
    return path


def _save_diagnostics(
    diag_dir: Path, *, cutouts: Sequence[CutoutSticker], ref_crop_bgr: np.ndarray, depth_norm: np.ndarray,
    registered: Sequence[RegisteredCrop], layer_by_id: Dict[int, int], render_order_by_id: Dict[int, int],
    layer0_cutout: CutoutSticker, fg_diff_mask: Optional[np.ndarray] = None,
) -> Dict[str, Path]:
    """Render compact diagnostic JPEGs (< 500 KB each) for cutouts, depth, registration, and reconstruction."""
    diag_dir.mkdir(parents=True, exist_ok=True)
    paths, cut_by_id = {}, {c.id: c for c in cutouts}
    rh, rw = ref_crop_bgr.shape[:2]
    if cutouts:
        cols, cell = 8, 112
        sheet = np.full((max(1, (len(cutouts) + cols - 1) // cols) * cell, cols * cell, 3), (222, 232, 240), dtype=np.uint8)
        for idx, c in enumerate(cutouts):
            r, col = divmod(idx, cols)
            sc = min((cell - 16) / max(1, c.rgba.shape[1]), (cell - 16) / max(1, c.rgba.shape[0]))
            nw, nh = max(4, int(round(c.rgba.shape[1] * sc))), max(4, int(round(c.rgba.shape[0] * sc)))
            rs = cv2.resize(c.rgba, (nw, nh), interpolation=cv2.INTER_AREA)
            ox, oy = col * cell + (cell - nw) // 2, r * cell + (cell - nh) // 2
            sheet[oy : oy + nh, ox : ox + nw] = alpha_blend_bgr(sheet[oy : oy + nh, ox : ox + nw], cv2.cvtColor(rs[:, :, :3], cv2.COLOR_RGB2BGR), rs[:, :, 3].astype(np.float32) / 255.0)
            cv2.putText(sheet, f"#{c.id}", (col * cell + 4, r * cell + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (45, 35, 30), 1)
        paths["cutouts"] = _save_jpeg_under_500kb(diag_dir / "diag_cutouts.jpg", sheet)

    paths["depth"] = _save_jpeg_under_500kb(diag_dir / "diag_depth.jpg", cv2.addWeighted(ref_crop_bgr, 0.35, cv2.applyColorMap(np.clip(np.round(depth_norm * 255.0), 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO), 0.65, 0.0))
    reg_vis = ref_crop_bgr.copy()
    if fg_diff_mask is not None:
        cv2.drawContours(reg_vis, cv2.findContours(fg_diff_mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (220, 210, 120), 1)
    for r_item in registered:
        x0, y0, x1, y1 = r_item.ref_bbox
        cv2.rectangle(reg_vis, (x0, y0), (x1, y1), (97, 162, 244), 2)
        cv2.putText(reg_vis, f"{r_item.id}:L{layer_by_id.get(r_item.id, 1)}", (x0 + 2, max(12, y0 + 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
    paths["registration"] = _save_jpeg_under_500kb(diag_dir / "diag_registration.jpg", reg_vis)

    recon = alpha_blend_bgr(np.full((rh, rw, 3), (240, 236, 226), dtype=np.uint8), cv2.cvtColor(layer0_cutout.rgba[:, :, :3], cv2.COLOR_RGB2BGR), layer0_cutout.rgba[:, :, 3].astype(np.float32) / 255.0)
    for r_item in sorted(registered, key=lambda r: render_order_by_id.get(r.id, r.id)):
        cut = cut_by_id.get(r_item.id, r_item.cutout)
        _composite_rgba_onto_bgr(recon, cut.rgba, build_similarity_matrix(cut.rgba.shape[1], cut.rgba.shape[0], r_item.cx, r_item.cy, r_item.scale, r_item.rotation_deg))
    paths["reconstructed"] = _save_jpeg_under_500kb(diag_dir / "diag_reconstructed_on_blank.jpg", np.hstack([ref_crop_bgr, recon]), max_side=1600)
    return paths


# ---------------------------------------------------------------------------
# 5. Reusable Registration Helpers (Deduplicating C0.5 / R1-4 / C2 / Split)
# ---------------------------------------------------------------------------


def _q_obj(ev: Dict[str, Any]) -> float:
    return ev["delta_sim"] + 0.35 * ev["mask_delta_sim"] + 0.25 * ev["improve_frac"] - 0.30 * ev["hurt_frac"] + 0.15 * ev["trimmed_sim"] + 0.15 * max(0.0, ev.get("edge_ncc", 0.0)) - 1.50 * max(0.0, ev.get("exterior_overlap", 0.0) - 0.28)


def _pose_priority(ev: Dict[str, Any], area_px: int, hurt_key: str) -> float:
    return ev["delta_sim"] * math.sqrt(max(32.0, float(area_px))) + 1.8 * ev["mask_delta_sim"] + ev["trimmed_sim"] + 0.15 * max(0.0, ev.get("edge_ncc", 0.0)) - ev[hurt_key]


def _warp_fg_cov(c_msk: np.ndarray, M: np.ndarray, fg_diff_mask: np.ndarray) -> float:
    wm = cv2.warpAffine(c_msk, M, (fg_diff_mask.shape[1], fg_diff_mask.shape[0]), flags=cv2.INTER_NEAREST) >= 128
    return float(fg_diff_mask[wm].mean()) if wm.any() else 0.0


def _aliked_seeds_in_bounds(
    poses: Sequence[Tuple[np.ndarray, float, int]], sw: int, sh: int, sc_lo: float, sc_hi: float, max_rot: float, *,
    roi_box: Optional[Tuple[int, int, int, int]] = None, base_pri: float = 0.85, sc_w: float = 0.35,
    lo_fn: Optional[Callable[[float], float]] = None, hi_fn: Optional[Callable[[float], float]] = None,
) -> List[Tuple[float, float, float, float, float]]:
    out = []
    for M_a, alg_sc, _ in poses:
        acx, acy, asc, arot = extract_similarity_params(M_a, sw, sh)
        lo_a, hi_a = (lo_fn(alg_sc) if lo_fn else sc_lo), (hi_fn(alg_sc) if hi_fn else sc_hi)
        if lo_a <= asc <= hi_a and abs(arot) <= max_rot and (roi_box is None or (roi_box[0] <= acx <= roi_box[2] and roi_box[1] <= acy <= roi_box[3])):
            out.append((base_pri + sc_w * alg_sc, acx, acy, asc, arot))
    return out


def _nms_seeds(seeds: Sequence[Tuple[float, float, float, float, float]], *, dist_px: float = 18.0, scale_tol: Optional[float] = None, max_k: int = 8) -> List[Tuple[float, float, float, float, float]]:
    out: List[Tuple[float, float, float, float, float]] = []
    for s in sorted(seeds, key=lambda x: -x[0]):
        if not any(math.hypot(s[1] - u[1], s[2] - u[2]) < dist_px and (scale_tol is None or abs(s[3] - u[3]) <= scale_tol) for u in out):
            out.append(s)
            if len(out) >= max_k:
                break
    return out


def _gather_dino_seeds(
    dino_entries: Sequence[Tuple[float, np.ndarray, int, int]], r_grid: np.ndarray, sh_grid: Optional[np.ndarray],
    wp_r: int, hp_r: int, rw: int, rh: int, sc_min: float, sc_max: float, *,
    r_gate: float = 0.14, sh_gate: float = 0.52, top_n: int = 10, fg_w: float = 0.22, roi_box: Optional[Tuple[int, int, int, int]] = None,
) -> List[Tuple[float, float, float, float, float]]:
    """Extract top-N residual-gated DINOv2 seed poses `(pri, cx, cy, scale, 0.0)`."""
    seeds, sx, sy = [], float(rw) / max(1, wp_r), float(rh) / max(1, hp_r)
    for sc_d, sim_np, kw, kh in dino_entries:
        if sc_d < sc_min * 0.90 or sc_d > sc_max * 1.05:
            continue
        oh, ow = sim_np.shape
        fg_win = cv2.boxFilter(r_grid, -1, (kw, kh), normalize=True)[kh // 2 : kh // 2 + oh, kw // 2 : kw // 2 + ow][:oh, :ow]
        cond = fg_win >= r_gate
        if sh_grid is not None:
            cond &= cv2.boxFilter(sh_grid, -1, (kw, kh), normalize=True)[kh // 2 : kh // 2 + oh, kw // 2 : kw // 2 + ow][:oh, :ow] >= sh_gate
        gated = np.where(cond, sim_np + fg_w * fg_win, -10.0)
        for fi in np.argsort(gated.ravel())[::-1][:top_n]:
            py, px = divmod(int(fi), ow)
            if (gv := float(gated[py, px])) <= -5.0:
                break
            cx, cy = (px + kw * 0.5) * sx, (py + kh * 0.5) * sy
            if roi_box is None or (roi_box[0] <= cx <= roi_box[2] and roi_box[1] <= cy <= roi_box[3]):
                seeds.append((gv, cx, cy, float(np.clip(sc_d, sc_min, sc_max)), 0.0))
    return seeds


def _gather_masked_ncc_seeds(
    c_bgr: np.ndarray, c_msk: np.ndarray, target_ds: np.ndarray, ds_x: float, ds_y: float,
    scales: Sequence[float], rots: Sequence[float], *, offset_x: float = 0.0, offset_y: float = 0.0,
    fg_ds: Optional[np.ndarray] = None, sh_ds: Optional[np.ndarray] = None, r_gate: float = 0.14, sh_gate: float = 0.56,
    min_val: float = 0.16, fg_w: float = 0.20, rot_pen: float = 0.004, pri_bonus: float = 0.25, peaks: int = 2,
) -> List[Tuple[float, float, float, float, float]]:
    """Run multi-scale/rotation masked TM_CCOEFF_NORMED search returning `(pri, cx, cy, scale, rot)` seeds."""
    th_ref, tw_ref = target_ds.shape[:2]
    seeds: List[Tuple[float, float, float, float, float]] = []
    for sc in scales:
        s_ds = sc * 0.5 * (ds_x + ds_y)
        for rot in rots:
            warped = warp_rotated_template(c_bgr, c_msk, s_ds, rot, tw_ref - 1, th_ref - 1, min_px=12, min_dim=5, min_rot_side=8, fast_zero_rot=True)
            if warped is None:
                continue
            tb, tm, off_x, off_y, _ = warped
            bh_t, bw_t = tm.shape[:2]
            rmap = cv2.matchTemplate(target_ds, tb, cv2.TM_CCOEFF_NORMED, mask=tm)
            rmap = np.where(np.isfinite(rmap) & (np.abs(rmap) <= 1.001), rmap, -1.0)
            oh_r, ow_r = rmap.shape
            gated = rmap - rot_pen * abs(rot)
            if fg_ds is not None or sh_ds is not None:
                cond = np.ones((oh_r, ow_r), dtype=bool)
                if sh_ds is not None:
                    cond &= cv2.boxFilter(sh_ds, -1, (bw_t, bh_t), normalize=True)[bh_t // 2 : bh_t // 2 + oh_r, bw_t // 2 : bw_t // 2 + ow_r][:oh_r, :ow_r] >= sh_gate
                if fg_ds is not None:
                    fb = cv2.boxFilter(fg_ds, -1, (bw_t, bh_t), normalize=True)[bh_t // 2 : bh_t // 2 + oh_r, bw_t // 2 : bw_t // 2 + ow_r][:oh_r, :ow_r]
                    cond &= fb >= r_gate
                    gated = gated + fg_w * fb
                gated = np.where(cond, gated, -2.0)
            r_supp = max(5, int(min(bw_t, bh_t) * 0.48))
            for _ in range(peaks):
                _, mv, _, ml = cv2.minMaxLoc(gated)
                if mv <= min_val:
                    break
                seeds.append((float(mv) + pri_bonus, offset_x + (ml[0] + off_x) / ds_x, offset_y + (ml[1] + off_y) / ds_y, float(sc), float(rot)))
                gated[max(0, ml[1] - r_supp) : min(oh_r, ml[1] + r_supp + 1), max(0, ml[0] - r_supp) : min(ow_r, ml[0] + r_supp + 1)] = -2.0
    return seeds


def _gather_blob_ncc_seeds(
    c_bgr: np.ndarray, c_msk: np.ndarray, ref_bgr: np.ndarray, blobs: Sequence[Tuple[int, int, int, int, int]], scales: Sequence[float], *, min_val: float = 0.25
) -> List[Tuple[float, float, float, float, float]]:
    sh, sw = c_bgr.shape[:2]
    rh, rw = ref_bgr.shape[:2]
    seeds = []
    for sc_b in scales:
        nw, nh = max(6, int(round(sw * sc_b))), max(6, int(round(sh * sc_b)))
        tb, tm = cv2.resize(c_bgr, (nw, nh), interpolation=cv2.INTER_AREA), cv2.resize(c_msk, (nw, nh), interpolation=cv2.INTER_NEAREST)
        if int((tm >= 128).sum()) < 24:
            continue
        for _, bx0, by0, bx1, by1 in blobs:
            if nw > (bx1 - bx0) * 2.2 + 32 or nh > (by1 - by0) * 2.2 + 32:
                continue
            pad = max(24, int(round(0.45 * max(nw, nh))))
            rx0, ry0, rx1, ry1 = max(0, bx0 - pad), max(0, by0 - pad), min(rw, bx1 + pad), min(rh, by1 + pad)
            if rx1 - rx0 <= nw + 2 or ry1 - ry0 <= nh + 2:
                continue
            rb = cv2.matchTemplate(ref_bgr[ry0:ry1, rx0:rx1], tb, cv2.TM_CCOEFF_NORMED, mask=tm)
            _, mv, _, ml = cv2.minMaxLoc(np.where(np.isfinite(rb) & (np.abs(rb) <= 1.001), rb, -1.0))
            if mv >= min_val:
                seeds.append((float(mv) + 0.40, float(rx0 + ml[0] + nw * 0.5), float(ry0 + ml[1] + nh * 0.5), float(sc_b), 0.0))
    return seeds


def _passes_accept_gate(
    ev: Dict[str, Any], *, hurt_key: str, min_roi_delta: float, min_mask_delta: float, min_drop: float,
    min_lncc: float, min_imp: float, imp_margin: float, min_trim: float, max_hurt: float,
    max_ext: float = 0.28, min_in: float = 0.78, min_rc: Optional[float] = None, fg_cov: Optional[float] = None, min_fg_cov: float = 0.0,
) -> bool:
    return (
        ev["exterior_overlap"] <= max_ext and ev["inside_frac"] >= min_in and ev["delta_sim"] >= min_roi_delta
        and ev["mask_delta_sim"] >= min_mask_delta and ev["mean_de_drop"] >= min_drop and ev["mask_l_ncc"] >= min_lncc
        and ev["improve_frac"] >= min_imp and ev["improve_frac"] >= ev[hurt_key] + imp_margin and ev["trimmed_sim"] >= min_trim
        and ev[hurt_key] <= max_hurt and (min_rc is None or ev["r_cov"] >= min_rc) and (fg_cov is None or fg_cov >= min_fg_cov)
    )


class _LiveCanvas:
    """Shared live compositing canvas + over/under occlusion buffers across all registration stages."""

    def __init__(
        self, canvas_base: np.ndarray, ref_crop_harm: np.ndarray, ref_edge: np.ndarray,
        scene_sil_mask: np.ndarray, exterior_unchanged_mask: np.ndarray, fg_diff_mask: np.ndarray, shell_mask: np.ndarray, cutouts: List[CutoutSticker],
    ) -> None:
        self.canvas_base, self.canvas = canvas_base, canvas_base.copy()
        self.ref_crop_harm, self.ref_edge = ref_crop_harm, ref_edge
        self.scene_sil_mask, self.exterior_unchanged_mask, self.fg_diff_mask, self.shell_mask = scene_sil_mask, exterior_unchanged_mask, fg_diff_mask, shell_mask
        self.rh, self.rw = ref_crop_harm.shape[:2]
        self.cutouts = cutouts
        self.cut_bgrs = [cv2.cvtColor(c.rgba[:, :, :3], cv2.COLOR_RGB2BGR) for c in cutouts]
        self.cut_alphas = [c.rgba[:, :, 3].astype(np.float32) / 255.0 for c in cutouts]
        self.cut_msks = [(c.rgba[:, :, 3] >= 128).astype(np.uint8) * 255 for c in cutouts]
        self.cut_edges = [_compute_normalized_edge_map(b) for b in self.cut_bgrs]
        self.placed: Dict[int, Dict[str, Any]] = {}
        self.explained_mask, self.placed_occ_mask = np.zeros((self.rh, self.rw), dtype=bool), np.zeros((self.rh, self.rw), dtype=bool)
        self.under_items: List[int] = []
        self.over_items: List[int] = []
        self.fg_over_rgb, self.fg_over_alpha = np.zeros((self.rh, self.rw, 3), dtype=np.float32), np.zeros((self.rh, self.rw), dtype=np.float32)
        self._under_cache: Dict[Tuple[int, ...], np.ndarray] = {}
        self._above_cache: Dict[Tuple[int, ...], Tuple[np.ndarray, np.ndarray]] = {}

    def _is_below(self, existing_pid: int, cand_area_px: int) -> bool:
        return self.cutouts[self.placed[existing_pid]["idx_c"]].area_px > cand_area_px * 1.15

    def get_under_buffers(self, cand_area_px: int, *, min_area: int = 900) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        if cand_area_px < min_area or not self.placed:
            return False, None, None, None
        if not self.under_items:
            return True, self.canvas_base, self.fg_over_rgb, self.fg_over_alpha
        below = tuple(pid for pid in self.under_items if self._is_below(pid, cand_area_px))
        above = tuple(pid for pid in self.under_items if pid not in below)
        if below not in self._under_cache:
            lb = self.canvas_base.copy()
            for pid in below:
                info = self.placed[pid]
                _composite_rgba_onto_bgr(lb, self.cutouts[info["idx_c"]].rgba, info["M"])
            self._under_cache[below] = lb
        if not above:
            return True, self._under_cache[below], self.fg_over_rgb, self.fg_over_alpha
        if above not in self._above_cache:
            f_rgb, f_alp, dummy = np.zeros((self.rh, self.rw, 3), dtype=np.float32), np.zeros((self.rh, self.rw), dtype=np.float32), np.zeros((self.rh, self.rw, 3), dtype=np.uint8)
            for pid in (*above, *self.over_items):
                info = self.placed[pid]
                _composite_into_buffers(dummy, f_rgb, f_alp, self.cutouts[info["idx_c"]].rgba, info["M"])
            self._above_cache[above] = (f_rgb, f_alp)
        return True, self._under_cache[below], *self._above_cache[above]

    def _clear_caches(self) -> None:
        self._under_cache.clear()
        self._above_cache.clear()

    def rebuild(self, *, refresh_masks: bool = False) -> None:
        self.canvas[:] = self.canvas_base
        self.fg_over_rgb.fill(0.0)
        self.fg_over_alpha.fill(0.0)
        for pid in self.under_items:
            info = self.placed[pid]
            _composite_rgba_onto_bgr(self.canvas, self.cutouts[info["idx_c"]].rgba, info["M"])
        for pid in self.over_items:
            info = self.placed[pid]
            _composite_into_buffers(self.canvas, self.fg_over_rgb, self.fg_over_alpha, self.cutouts[info["idx_c"]].rgba, info["M"])
        self._clear_caches()
        if refresh_masks:
            self.explained_mask.fill(False)
            self.placed_occ_mask.fill(False)
            for info in self.placed.values():
                _, _, wm = _check_export_mask_gate(self.cutouts[info["idx_c"]].rgba[:, :, 3], info["M"], self.scene_sil_mask)
                np.logical_or(self.explained_mask, wm, out=self.explained_mask)
                np.logical_or(self.placed_occ_mask, wm, out=self.placed_occ_mask)

    def commit(self, c_obj: CutoutSticker, idx_cut: int, ev: Dict[str, Any], wm: np.ndarray, r_idx: int) -> None:
        M, mode = ev["M"], str(ev.get("mode", "over"))
        cx, cy, sc, rot = extract_similarity_params(M, c_obj.rgba.shape[1], c_obj.rgba.shape[0])
        self.placed[c_obj.id] = {"idx_c": idx_cut, "M": M, "cx": cx, "cy": cy, "scale": sc, "rot_deg": rot, "score": ev["score"], "round": r_idx, "mode": mode}
        np.logical_or(self.explained_mask, wm, out=self.explained_mask)
        np.logical_or(self.placed_occ_mask, wm, out=self.placed_occ_mask)
        if mode == "under":
            self.under_items.insert(sum(1 for uid in self.under_items if self._is_below(uid, c_obj.area_px)), c_obj.id)
            self.rebuild()
        else:
            self.over_items.append(c_obj.id)
            _composite_into_buffers(self.canvas, self.fg_over_rgb, self.fg_over_alpha, c_obj.rgba, M)
            self._clear_caches()

    def eval_pose(self, c_bgr: np.ndarray, c_af: np.ndarray, c_edge: np.ndarray, area_px: int, M: np.ndarray, res_mask: np.ndarray, *, trim_frac: float, min_under_area: int = 900, sil_mask: Optional[np.ndarray] = None) -> Optional[Dict[str, Any]]:
        allow_u, l0_u, f_rgb, f_alp = self.get_under_buffers(area_px, min_area=min_under_area)
        return _eval_composite_pose(c_bgr, c_af, M, self.canvas, self.ref_crop_harm, sil_mask if sil_mask is not None else self.scene_sil_mask, res_mask, trim_frac=trim_frac, allow_under=allow_u, l0_bgr=l0_u, fg_pre_rgb=f_rgb, fg_pre_alpha=f_alp, area_px=area_px, cut_edge=c_edge, ref_edge=self.ref_edge, exterior_unchanged_mask=self.exterior_unchanged_mask)

    def refine_pose(self, c_bgr: np.ndarray, c_af: np.ndarray, c_edge: np.ndarray, area_px: int, cx: float, cy: float, sc: float, rot: float, sc_lo: float, sc_hi: float, max_rot: float, res_mask: np.ndarray, *, trim_frac: float, min_under_area: int = 900, sil_mask: Optional[np.ndarray] = None) -> Optional[Dict[str, Any]]:
        allow_u, l0_u, f_rgb, f_alp = self.get_under_buffers(area_px, min_area=min_under_area)
        return _refine_pose_on_canvas(c_bgr, c_af, cx, cy, sc, rot, sc_lo, sc_hi, max_rot, self.canvas, self.ref_crop_harm, sil_mask if sil_mask is not None else self.scene_sil_mask, res_mask, trim_frac=trim_frac, allow_under=allow_u, l0_bgr=l0_u, fg_pre_rgb=f_rgb, fg_pre_alpha=f_alp, area_px=area_px, cut_edge=c_edge, ref_edge=self.ref_edge, exterior_unchanged_mask=self.exterior_unchanged_mask)

    def metric_row(self, round_label: Any, new_placed: int, n_cutouts: int, res_mask: np.ndarray, **extra: Any) -> Dict[str, Any]:
        ssim_v, de_v = _compute_lab_ssim_metrics(self.canvas, self.ref_crop_harm, self.shell_mask)
        return {"round": round_label, **extra, "new_placed": new_placed, "placed_count": len(self.placed), "matched_total": f"{len(self.placed)}/{n_cutouts}", "global_ssim": round(ssim_v, 4), "mean_lab_de": round(de_v, 2), "residual_frac": round(float(res_mask[self.shell_mask].mean()) if self.shell_mask.any() else 0.0, 4)}


def _refine_and_pick_best_pose(
    live: _LiveCanvas, c_bgr: np.ndarray, c_af: np.ndarray, c_msk: np.ndarray, c_edge: np.ndarray, area_px: int,
    seeds: Sequence[Tuple[float, float, float, float, float]], sc_lo: float, sc_hi: float, max_rot: float, res_mask: np.ndarray, *,
    trim_frac: float, min_under_area: int = 900, sil_mask: Optional[np.ndarray] = None, n_refine: int = 2,
    need_distinct: bool = False, extra_rank: Optional[Callable[[Dict[str, Any], float, float], float]] = None, min_seed_fg: float = 0.0, max_seed_ext: float = 1.0,
) -> Tuple[List[Tuple[float, float, float, float, float, bool]], List[Tuple[float, float, float, bool, Dict[str, Any]]]]:
    """Quick-score NMS seeds, refine top-K (plus optional spatially distinct seed), and return `(scored_seeds, refined_pool)`."""
    sh, sw = c_bgr.shape[:2]
    scored: List[Tuple[float, float, float, float, float, bool]] = []
    for _, scx, scy, ssc, srot in seeds:
        M0 = build_similarity_matrix(sw, sh, scx, scy, ssc, srot)
        ev0 = live.eval_pose(c_bgr, c_af, c_edge, area_px, M0, res_mask, trim_frac=trim_frac, min_under_area=min_under_area, sil_mask=sil_mask)
        if ev0 is None or ev0["exterior_overlap"] > max_seed_ext or (fg0 := _warp_fg_cov(c_msk, M0, live.fg_diff_mask)) < min_seed_fg:
            continue
        scored.append((extra_rank(ev0, ssc, fg0) if extra_rank else _q_obj(ev0), scx, scy, ssc, srot, (ev0["exterior_overlap"] <= 0.28) and (fg0 >= 0.20)))
    scored.sort(key=lambda x: -x[0])
    if not scored:
        return [], []

    ref_list = list(scored[:n_refine])
    if need_distinct and len(scored) > n_refine:
        t_cx, t_cy, t_sc = scored[0][1], scored[0][2], scored[0][3]
        if not any(math.hypot(r[1] - t_cx, r[2] - t_cy) >= 36.0 for r in ref_list[1:]):
            if (extra := next((c for c in scored[n_refine:] if c[5] and (math.hypot(c[1] - t_cx, c[2] - t_cy) >= 36.0 or abs(c[3] - t_sc) >= 0.18)), None)) is not None:
                ref_list.append(extra)

    pool: List[Tuple[float, float, float, bool, Dict[str, Any]]] = []
    for _, scx, scy, ssc, srot, _ in ref_list:
        if (ev_r := live.refine_pose(c_bgr, c_af, c_edge, area_px, scx, scy, ssc, srot, min(sc_lo, ssc), max(sc_hi, ssc), max_rot, res_mask, trim_frac=trim_frac, min_under_area=min_under_area, sil_mask=sil_mask)) is None:
            continue
        fg_c = _warp_fg_cov(c_msk, ev_r["M"], live.fg_diff_mask)
        rcx, rcy, _, _ = extract_similarity_params(ev_r["M"], sw, sh)
        ev_r["_fg_cov_chk"], ev_r["_rcx"], ev_r["_rcy"] = fg_c, rcx, rcy
        pool.append((_q_obj(ev_r), rcx, rcy, (ev_r["exterior_overlap"] <= 0.28) and (fg_c >= 0.20), ev_r))
    return scored, pool


def _run_stage_c05_inverse_pass(
    live: _LiveCanvas, dinov2: Any, device: Any, ref_lab: np.ndarray, ref_gray: np.ndarray, base_glare_mask: np.ndarray,
    alg_poses_by_cutout: Sequence[Sequence[Tuple[np.ndarray, float, int]]], bounds_by_sheet: Dict[int, Tuple[float, float, float]],
    is_grid_sheet: bool, round_metrics: List[Dict[str, Any]],
) -> None:
    """Stage C0.5: Edge-Aligned Grid-Diff Inverse Lookup Pre-Pass."""
    n_cutouts = len(live.cutouts)
    K_cuts = _encode_dinov2_lab_batch(dinov2, device, [(live.cut_bgrs[i], live.cut_msks[i] >= 128) for i in range(n_cutouts)], batch_size=64)
    hurt_key = "hurt_frac_strict" if is_grid_sheet else "hurt_frac"
    gate_base = dict(hurt_key=hurt_key, min_roi_delta=0.0025, min_mask_delta=0.015, min_drop=1.5 if is_grid_sheet else 1.0, min_lncc=0.15 if is_grid_sheet else 0.12, min_imp=0.38, imp_margin=0.12, max_hurt=0.24 if is_grid_sheet else 0.26, max_ext=0.25)

    for inv_pass in (1, 2):
        if len(live.placed) >= n_cutouts:
            break
        clean_diff, blobs_inv, _ = _grid_diff_edge_align_and_blobs(live.ref_crop_harm, live.canvas, live.scene_sil_mask, live.exterior_unchanged_mask, base_glare_mask=base_glare_mask, de_thresh=10.0 if inv_pass == 1 else 9.0, enable_hi_sub=not is_grid_sheet, max_blobs=64 if inv_pass == 1 else 56)
        if not blobs_inv:
            break
        blob_crops = [(live.ref_crop_harm[b["bbox"][1] : b["bbox"][3], b["bbox"][0] : b["bbox"][2]], morph_mask(b["mask"], cv2.MORPH_DILATE, 5)) for b in blobs_inv]
        top5 = _score_inverse_blob_similarity(_encode_dinov2_lab_batch(dinov2, device, blob_crops, batch_size=64), K_cuts, blobs_inv, live.cutouts, set(live.placed), is_grid_sheet=is_grid_sheet, bounds_by_sheet=bounds_by_sheet, top_k=5)
        res_inv, _ = _compute_residual_mask(live.canvas, ref_lab, ref_gray, live.scene_sil_mask, base_glare_mask, inv_pass)
        res_inv &= ~live.exterior_unchanged_mask
        active_res, min_trim, winners = res_inv | clean_diff, (0.52 if inv_pass == 1 else 0.48), []

        for b_i, b in enumerate(blobs_inv):
            bx0, by0, bx1, by1 = b["bbox"]
            bw_b, bh_b, is_cl = bx1 - bx0, by1 - by0, bool(b["is_cluster"])
            bcx, bcy, pad_m = bx0 + bw_b * 0.5, by0 + bh_b * 0.5, max(18, int(round(0.30 * max(bw_b, bh_b))))
            rx0, ry0, rx1, ry1 = max(0, bx0 - pad_m), max(0, by0 - pad_m), min(live.rw, bx1 + pad_m), min(live.rh, by1 + pad_m)
            sub_ref_ds, _ = resize_max_side(live.ref_crop_harm[ry0:ry1, rx0:rx1], 260)
            ds_rx, ds_ry = sub_ref_ds.shape[1] / max(1, rx1 - rx0), sub_ref_ds.shape[0] / max(1, ry1 - ry0)

            pre_scored = []
            for idx_c, _, sc_fit in top5[b_i]:
                c = live.cutouts[idx_c]
                if c.id in live.placed:
                    continue
                sh, sw = live.cut_bgrs[idx_c].shape[:2]
                s_sh = bounds_by_sheet[c.sheet_index][0]
                sc_lo, sc_hi = (0.42, 1.75) if is_grid_sheet else (max(0.30, 0.78 * s_sh), min(1.75, 1.18 * s_sh))
                sc_cands = [float(np.clip(sc_fit, sc_lo, sc_hi))]
                if abs(sc_cands[0] - s_sh) > 0.08:
                    sc_cands.append(float(np.clip(s_sh, sc_lo, sc_hi)))
                if is_grid_sheet and (is_cl or b["is_subcrop"]) and sc_fit > 1.12 * s_sh and all(abs((sc_sm := float(np.clip(0.68 * s_sh, sc_lo, sc_hi))) - s0) > 0.07 for s0 in sc_cands):
                    sc_cands.append(sc_sm)

                seeds = [(0.55, bcx, bcy, st, 0.0) for st in sc_cands if sw * st <= bw_b * 1.45 + 16 and sh * st <= bh_b * 1.45 + 16]
                seeds.extend(_aliked_seeds_in_bounds(alg_poses_by_cutout[idx_c], sw, sh, sc_lo, sc_hi, 14.0, roi_box=(rx0, ry0, rx1, ry1)))
                fast_ok = False
                if not is_cl and not b["is_subcrop"] and seeds:
                    ev_f = live.eval_pose(live.cut_bgrs[idx_c], live.cut_alphas[idx_c], live.cut_edges[idx_c], c.area_px, build_similarity_matrix(sw, sh, *seeds[0][1:]), active_res, trim_frac=0.62)
                    if ev_f is not None and ev_f["trimmed_sim"] >= 0.60 and ev_f["delta_sim"] >= 0.004:
                        pre_scored.append((_q_obj(ev_f), *seeds[0][1:], sc_lo, sc_hi, idx_c))
                        fast_ok = True
                if not fast_ok:
                    seeds.extend(_gather_masked_ncc_seeds(live.cut_bgrs[idx_c], live.cut_msks[idx_c], sub_ref_ds, ds_rx, ds_ry, sc_cands, (0.0,), offset_x=rx0, offset_y=ry0, min_val=0.18, pri_bonus=0.30, peaks=1))
                    best_q, best_trim, best_s = -99.0, 0.0, None
                    for _, scx, scy, ssc, srot in _nms_seeds(seeds, dist_px=14.0, scale_tol=0.12, max_k=3):
                        ev0 = live.eval_pose(live.cut_bgrs[idx_c], live.cut_alphas[idx_c], live.cut_edges[idx_c], c.area_px, build_similarity_matrix(sw, sh, scx, scy, ssc, srot), active_res, trim_frac=0.62)
                        if ev0 is not None and ev0["exterior_overlap"] <= 0.25 and (q0 := _q_obj(ev0)) > best_q:
                            best_q, best_trim, best_s = q0, float(ev0["trimmed_sim"]), (scx, scy, ssc, srot)
                    if best_s is not None and best_trim >= 0.38:
                        pre_scored.append((best_q, *best_s, sc_lo, sc_hi, idx_c))

            if not pre_scored:
                continue
            pre_scored.sort(key=lambda t: -t[0])
            cand_evs = []
            for ri in ([0, 1] if (len(pre_scored) > 1 and (pre_scored[0][0] - pre_scored[1][0] <= 0.08 or is_cl)) else [0]):
                _, scx, scy, ssc, srot, sc_lo, sc_hi, idx_c = pre_scored[ri]
                if (ev_r := live.refine_pose(live.cut_bgrs[idx_c], live.cut_alphas[idx_c], live.cut_edges[idx_c], live.cutouts[idx_c].area_px, scx, scy, ssc, srot, sc_lo, sc_hi, 12.0, active_res, trim_frac=0.62)) is not None:
                    rcx, rcy, _, _ = extract_similarity_params(ev_r["M"], live.cut_bgrs[idx_c].shape[1], live.cut_bgrs[idx_c].shape[0])
                    if rx0 <= rcx <= rx1 and ry0 <= rcy <= ry1:
                        cand_evs.append((_q_obj(ev_r), rcx, rcy, idx_c, ev_r))

            for q_top, cx_t, cy_t, idx_c, ev_top in sorted(cand_evs, key=lambda x: -x[0]):
                comp = [x[0] for x in cand_evs if x[3] != idx_c and math.hypot(x[1] - cx_t, x[2] - cy_t) < 28.0] or [p[0] for p in pre_scored if p[7] != idx_c and math.hypot(p[1] - cx_t, p[2] - cy_t) < 28.0]
                if ((q_top - comp[0]) if comp else 0.25) >= 0.04 and (ev_top["edge_ncc"] >= 0.05 or ev_top["trimmed_sim"] >= 0.62) and _passes_accept_gate(ev_top, min_trim=min_trim, **gate_base):
                    winners.append((_pose_priority(ev_top, live.cutouts[idx_c].area_px, hurt_key), idx_c, ev_top))
                    if not is_cl:
                        break

        inv_new = 0
        for _, idx_c, ev_c in sorted(winners, key=lambda t: -t[0]):
            c = live.cutouts[idx_c]
            if c.id in live.placed:
                continue
            ev_live = live.eval_pose(live.cut_bgrs[idx_c], live.cut_alphas[idx_c], live.cut_edges[idx_c], c.area_px, ev_c["M"], active_res, trim_frac=0.62)
            if ev_live is None or not _passes_accept_gate(ev_live, min_trim=min_trim, **gate_base):
                continue
            ok_exp, _, wm_exp = _check_export_mask_gate(c.rgba[:, :, 3], ev_live["M"], live.scene_sil_mask)
            if ok_exp and float(live.exterior_unchanged_mask[wm_exp].mean()) <= 0.25 and float(live.fg_diff_mask[wm_exp].mean()) >= (0.34 if is_grid_sheet else 0.28):
                live.commit(c, idx_c, ev_live, wm_exp, -inv_pass)
                inv_new += 1
        round_metrics.append(live.metric_row(f"C0.5-{inv_pass}", inv_new, n_cutouts, res_inv))
    del K_cuts


def _run_deepseek_c2_pass(
    live: _LiveCanvas, area_rank_sorted: Sequence[int], ref_lab: np.ndarray, ref_gray: np.ndarray, base_glare_mask: np.ndarray,
    dino_maps_cache: Sequence[Sequence[Tuple[float, np.ndarray, int, int]]], alg_poses_by_cutout: Sequence[Sequence[Tuple[np.ndarray, float, int]]],
    bounds_by_sheet: Dict[int, Tuple[float, float, float]], wp_r: int, hp_r: int, is_grid_sheet: bool, fast_mode: bool,
    title: str, device: Any, res_mask_r2: np.ndarray, round_metrics: List[Dict[str, Any]],
) -> Tuple[DeepSeekDioramaAssistResult, bool]:
    """Stage C2: Single-shot DeepSeek Multimodal Thinking Coarse-Grid + Vis-Tol Backstop."""
    cut_by_id = {c.id: c for c in live.cutouts}
    anchored = [{"id": pid, "cx": p["cx"], "cy": p["cy"], "bbox": list(transformed_bbox(p["M"], cut_by_id[pid].rgba.shape[1], cut_by_id[pid].rgba.shape[0], live.rw, live.rh))} for pid, p in live.placed.items()]
    assist_res = run_deepseek_diorama_assist_sync(
        ref_crop_harm=live.ref_crop_harm, exterior_unchanged_mask=live.exterior_unchanged_mask, anchored_items=anchored,
        uncertain_cutouts=[live.cutouts[i] for i in area_rank_sorted if live.cutouts[i].id not in live.placed],
        cutout_by_id=cut_by_id, scene_title_hint=title, reasoning_effort=("" if fast_mode else None), timeout_sec=(20.0 if fast_mode else 120.0),
    )

    if suspect_set := {s for s in assist_res.suspect_anchor_ids if s in live.placed}:
        for sid_rm in suspect_set:
            live.placed.pop(sid_rm, None)
        live.under_items[:] = [pid for pid in live.under_items if pid not in suspect_set]
        live.over_items[:] = [pid for pid in live.over_items if pid not in suspect_set]
        live.rebuild(refresh_masks=True)

    c2_cands = [i for i in area_rank_sorted if live.cutouts[i].id not in live.placed and live.cutouts[i].id in assist_res.uncertain and assist_res.uncertain[live.cutouts[i].id].cells][: (16 if fast_mode else None)]
    c2_new = 0
    if c2_cands:
        res_c2, _ = _compute_residual_mask(live.canvas, ref_lab, ref_gray, live.scene_sil_mask, base_glare_mask, 3)
        res_c2 &= ~live.exterior_unchanged_mask
        r_grid_c2 = cv2.resize(res_c2.astype(np.float32), (wp_r, hp_r), interpolation=cv2.INTER_AREA)

        for idx_c in c2_cands:
            c, u_item = live.cutouts[idx_c], assist_res.uncertain[live.cutouts[idx_c].id]
            if (roi_box := cells_to_bbox(u_item.cells, live.rw, live.rh, expand_frac=0.22)) is None:
                continue
            bx0, by0, bx1, by1 = roi_box
            roi_sil = np.zeros((live.rh, live.rw), dtype=bool)
            roi_sil[by0:by1, bx0:bx1] = live.scene_sil_mask[by0:by1, bx0:bx1]
            if not (roi_sil & (~live.exterior_unchanged_mask)).any():
                continue

            c_bgr, c_af, c_msk, c_edge = live.cut_bgrs[idx_c], live.cut_alphas[idx_c], live.cut_msks[idx_c], live.cut_edges[idx_c]
            sh, sw = c_bgr.shape[:2]
            s_sh, c_lo, c_hi = _sheet_scale_range(bounds_by_sheet, c.sheet_index, c.area_px, is_grid_sheet, 0)
            c2_scales, c2_trim = [float(v) for v in np.linspace(c_lo, c_hi, 5)], float(np.clip(u_item.vis_tol, 0.25, 0.70))

            ref_box = live.ref_crop_harm[by0:by1, bx0:bx1]
            ref_box_ds, _ = resize_max_side(ref_box, 260)
            box_ok = ~live.exterior_unchanged_mask[by0:by1, bx0:bx1]
            sil_b = cv2.resize((roi_sil[by0:by1, bx0:bx1] & box_ok).astype(np.float32), (ref_box_ds.shape[1], ref_box_ds.shape[0]), interpolation=cv2.INTER_AREA)
            fg_b = cv2.resize((live.fg_diff_mask[by0:by1, bx0:bx1] & box_ok).astype(np.float32), (ref_box_ds.shape[1], ref_box_ds.shape[0]), interpolation=cv2.INTER_AREA)

            c2_seeds = _gather_masked_ncc_seeds(c_bgr, c_msk, ref_box_ds, ref_box_ds.shape[1] / max(1, bx1 - bx0), ref_box_ds.shape[0] / max(1, by1 - by0), c2_scales, (-6.0, 0.0, 6.0), offset_x=bx0, offset_y=by0, fg_ds=fg_b, sh_ds=sil_b, r_gate=0.14, sh_gate=0.55, min_val=0.14, fg_w=0.18, rot_pen=0.003)
            if c.area_px >= 800:
                c2_seeds.extend((0.70 + mv, bx0 + cx, by0 + cy, sc, r) for mv, cx, cy, sc, r in _occlusion_trimmed_patch_search(c_bgr, c_msk, ref_box, live.fg_diff_mask[by0:by1, bx0:bx1] & box_ok, res_c2[by0:by1, bx0:bx1], roi_sil[by0:by1, bx0:bx1] & box_ok, live.placed_occ_mask[by0:by1, bx0:bx1], c2_scales[::2], (0.0,), device=device, top_k=4))
            c2_seeds.extend(_gather_dino_seeds(dino_maps_cache[idx_c], r_grid_c2, None, wp_r, hp_r, live.rw, live.rh, c_lo, c_hi, r_gate=0.08, top_n=12, fg_w=0.18, roi_box=roi_box))
            c2_seeds.extend(_aliked_seeds_in_bounds(alg_poses_by_cutout[idx_c], sw, sh, c_lo, c_hi, 12.0, roi_box=roi_box))
            if not c2_seeds:
                continue

            rank_c2 = lambda ev_x, sc_x, fg_x: _q_obj(ev_x) + 0.08 * min(1.0, float(ev_x["r_cov"])) + 0.06 * min(1.0, fg_x) - 0.12 * max(0.0, 0.72 * s_sh - sc_x)
            _, ref_pool = _refine_and_pick_best_pose(live, c_bgr, c_af, c_msk, c_edge, c.area_px, _nms_seeds(c2_seeds, dist_px=18.0, scale_tol=0.14, max_k=10), c_lo, c_hi, 12.0, res_c2, trim_frac=c2_trim, min_under_area=500, sil_mask=roi_sil, n_refine=2, need_distinct=(c.area_px >= 1200), extra_rank=rank_c2, min_seed_fg=0.18, max_seed_ext=0.28)
            best_c2: Tuple[float, Optional[Dict[str, Any]], Optional[np.ndarray]] = (-99.0, None, None)
            for _, rcx, rcy, _, ev_r in ref_pool:
                if not (bx0 <= rcx <= bx1 and by0 <= rcy <= by1):
                    continue
                if (ev_l := live.eval_pose(c_bgr, c_af, c_edge, c.area_px, ev_r["M"], res_c2, trim_frac=c2_trim, min_under_area=500, sil_mask=roi_sil)) is None:
                    continue
                ok_exp, _, wm_exp = _check_export_mask_gate(c.rgba[:, :, 3], ev_l["M"], live.scene_sil_mask)
                if not ok_exp or ev_l["exterior_overlap"] > 0.28 or float(live.exterior_unchanged_mask[wm_exp].mean()) > 0.25 or (fg_l := float(live.fg_diff_mask[wm_exp].mean()) if wm_exp.any() else 0.0) < 0.20:
                    continue
                mode_l = ev_l.get("mode", "over")
                under_ok = mode_l == "under" and ev_l["trimmed_sim"] >= 0.46 and (ev_l["edge_ncc"] >= 0.16 or ev_l["improve_frac"] >= 0.28) and ev_l["hurt_frac"] <= 0.30
                over_ok = ev_l["delta_sim"] >= 0.0008 and (mode_l != "over" or (ev_l["hurt_frac"] <= 0.36 and ev_l["trimmed_sim"] >= 0.36 and ev_l["mask_l_ncc"] >= -0.05))
                if (under_ok or over_ok) and (ov := rank_c2(ev_l, extract_similarity_params(ev_l["M"], sw, sh)[2], fg_l)) > best_c2[0]:
                    best_c2 = (ov, ev_l, wm_exp)
            if best_c2[1] is not None and best_c2[2] is not None:
                live.commit(c, idx_c, best_c2[1], best_c2[2], 25)
                c2_new += 1
                if best_c2[1].get("mode", "over") == "over":
                    res_c2 &= ~best_c2[2]

    if assist_res.posts_made > 0 or c2_new > 0 or suspect_set:
        round_metrics.append(live.metric_row("C2", c2_new, len(live.cutouts), res_mask_r2, deepseek_posts=assist_res.posts_made, unplaced_suspects=len(suspect_set)))
    return assist_res, not assist_res.used_fallback


def _run_split_retry_pass(
    live: _LiveCanvas, all_extracted_cutouts: List[CutoutSticker], raw_probs_by_id: Dict[int, np.ndarray],
    area_rank_sorted: Sequence[int], ref_lab: np.ndarray, ref_gray: np.ndarray, base_glare_mask: np.ndarray,
    dinov2: Any, device: Any, ref_fmap: Any, ref_dino_scale: float, sh_grid_dino: np.ndarray, wp_r: int, hp_r: int,
    bounds_by_sheet: Dict[int, Tuple[float, float, float]], is_grid_sheet: bool, round_metrics: List[Dict[str, Any]],
) -> Tuple[List[CutoutSticker], set[int]]:
    """Stage 1.C: Closed-loop split retry on unplaced medium/large merged cutouts."""
    replaced: set[int] = set()
    cands = [live.cutouts[i] for i in area_rank_sorted if live.cutouts[i].id not in live.placed and max(live.cutouts[i].rgba.shape[:2]) >= 48 and live.cutouts[i].area_px >= 250]
    if not cands or ref_fmap is None:
        return all_extracted_cutouts, replaced
    res_sp, _ = _compute_residual_mask(live.canvas, ref_lab, ref_gray, live.scene_sil_mask, base_glare_mask, 4)
    res_sp &= ~live.exterior_unchanged_mask
    if not res_sp.any():
        return all_extracted_cutouts, replaced

    r_grid_sp, top_blobs = cv2.resize(res_sp.astype(np.float32), (wp_r, hp_r), interpolation=cv2.INTER_AREA), _extract_residual_blobs(res_sp)
    next_id, split_new = max((c.id for c in live.cutouts), default=0) + 1, 0
    gate_sp = dict(hurt_key="hurt_frac_strict" if is_grid_sheet else "hurt_frac", min_roi_delta=0.0015, min_mask_delta=0.015, min_drop=1.5 if is_grid_sheet else 0.4, min_lncc=0.14 if is_grid_sheet else 0.04, min_imp=0.34, imp_margin=0.10, min_trim=0.42, max_hurt=0.26 if is_grid_sheet else 0.28, min_fg_cov=0.34 if is_grid_sheet else 0.26)

    for parent_c in cands:
        if not (sub_cuts := _split_unplaced_cutout_candidates(parent_c, raw_probs_by_id.get(parent_c.id), start_id=next_id, sheet_area=max(1, live.rh * live.rw))):
            continue
        next_id = max(sc.id for sc in sub_cuts) + 1
        s_sh, sc_lo_s, sc_hi_s = bounds_by_sheet[parent_c.sheet_index]
        sc_min, sc_max = (max(0.45, 0.52 * s_sh) if is_grid_sheet else sc_lo_s), sc_hi_s
        sub_scales = sorted({round(sc_min, 3), round(0.5 * (sc_min + sc_max), 3), round(sc_max, 3)})
        sub_prep = [(sc, cv2.cvtColor(sc.rgba[:, :, :3], cv2.COLOR_RGB2BGR), sc.rgba[:, :, 3].astype(np.float32) / 255.0, (sc.rgba[:, :, 3] >= 128).astype(np.uint8) * 255) for sc in sub_cuts]
        dino_by_sub = _compute_dinov2_conv_kernels(dinov2, device, ref_fmap, ref_dino_scale, [(sc.id, b, m, sub_scales, False) for sc, b, _, m in sub_prep])
        committed, unplaced_s = [], []

        for sub_c, sub_bgr, sub_af, sub_msk in sub_prep:
            sub_edge = _compute_normalized_edge_map(sub_bgr)
            seed_sp = _gather_dino_seeds(dino_by_sub[sub_c.id], r_grid_sp, sh_grid_dino, wp_r, hp_r, live.rw, live.rh, sc_min, sc_max, r_gate=0.12, top_n=6)
            if sub_c.area_px >= 900:
                seed_sp.extend((0.68 + mv, cx, cy, sc, r) for mv, cx, cy, sc, r in _occlusion_trimmed_patch_search(sub_bgr, sub_msk, live.ref_crop_harm, live.fg_diff_mask, res_sp, live.scene_sil_mask, live.placed_occ_mask, [sc_min, 0.5 * (sc_min + sc_max), sc_max], (-5.0, 0.0, 5.0), device=device, top_k=4))
            if top_blobs:
                seed_sp.extend(_gather_blob_ncc_seeds(sub_bgr, sub_msk, live.ref_crop_harm, top_blobs, (sc_min, sc_max), min_val=0.28))

            best_sp: Tuple[float, Optional[Dict[str, Any]], Optional[np.ndarray]] = (-99.0, None, None)
            for _, scx, scy, ssc, srot in _nms_seeds(seed_sp, dist_px=18.0, max_k=6)[:3]:
                if (ev_sp := live.refine_pose(sub_bgr, sub_af, sub_edge, sub_c.area_px, scx, scy, ssc, srot, sc_min, sc_max, 12.0, res_sp, trim_frac=0.50)) is None:
                    continue
                if _passes_accept_gate(ev_sp, fg_cov=_warp_fg_cov(sub_msk, ev_sp["M"], live.fg_diff_mask), **gate_sp):
                    ok_sp, _, wm_exp = _check_export_mask_gate(sub_c.rgba[:, :, 3], ev_sp["M"], live.scene_sil_mask)
                    if ok_sp and float(live.exterior_unchanged_mask[wm_exp].mean()) <= 0.25 and (pri := ev_sp["delta_sim"] * math.sqrt(max(32.0, float(sub_c.area_px))) + ev_sp["trimmed_sim"]) > best_sp[0]:
                        best_sp = (pri, ev_sp, wm_exp)

            if best_sp[1] is not None and best_sp[2] is not None:
                for lst, val in ((live.cutouts, sub_c), (live.cut_bgrs, sub_bgr), (live.cut_alphas, sub_af), (live.cut_msks, sub_msk), (live.cut_edges, sub_edge)):
                    lst.append(val)
                live.commit(sub_c, len(live.cutouts) - 1, best_sp[1], best_sp[2], 5)
                committed.append(sub_c)
                split_new += 1
                res_sp &= ~best_sp[2]
            else:
                unplaced_s.append(sub_c)
        if committed:
            replaced.add(parent_c.id)
            all_extracted_cutouts.extend(committed + unplaced_s)

    if replaced:
        all_extracted_cutouts = [x for x in all_extracted_cutouts if x.id not in replaced]
    if split_new > 0:
        round_metrics.append(live.metric_row(5, split_new, len(all_extracted_cutouts), res_sp))
    return all_extracted_cutouts, replaced


# ---------------------------------------------------------------------------
# 6. Main End-to-End Neural Diorama Orchestrator
# ---------------------------------------------------------------------------


def run_neural_diorama_pipeline(
    *, reference_path: Path, blank_card_path: Path, sheet_paths: Sequence[Path], output_dir: Path,
    scene_id: Optional[str] = None, share_code: Optional[str] = None, title: str = "纸艺立体造景",
    public_bundle_prefix: str = "/bundles", registry: Optional[ModelRegistry] = None,
    save_diagnostics: bool = True, unload_after: bool = False, on_progress: Optional[Callable[[str, float, str], None]] = None,
) -> NeuralDioramaResult:
    """Execute 100% local open-source GPU neural CV + MFAS/LP diorama reconstruction."""
    def _report(stage_key: str, frac: float, msg: str) -> None:
        if on_progress is not None:
            try:
                on_progress(stage_key, frac, msg)
            except Exception:
                pass

    if not sheet_paths:
        raise ValueError("sheet_paths must contain at least 1 sticker sheet")
    for p in [reference_path, blank_card_path, *sheet_paths]:
        if not Path(p).exists():
            raise FileNotFoundError(f"Input photo not found: {p}")

    t0, reg = time.perf_counter(), registry or ModelRegistry.instance()
    if reg.engine_mode != CVEngineMode.GPU:
        raise RuntimeError("run_neural_diorama_pipeline requires CV_ENGINE=gpu")
    sid, scode = scene_id or f"neural-{uuid4().hex[:10]}", share_code or uuid4().hex[:8]
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        import kornia.feature as KF
        import torch

        mods = reg.load_neural_modules()
        device, aliked, lightglue, dinov2 = mods["device"], mods["aliked"], mods["lightglue"], mods["dinov2"]

        # Step A: Blank Card (Layer 0) & Reference Alignment
        _report("flatten_cutout", 0.14, "正在对齐空白底图与完成示意图边界...")
        ref_raw, blank_raw, blank_af, _ = _isolate_and_align_blank_card(decode_image_with_exif(Path(reference_path).read_bytes()), decode_image_with_exif(Path(blank_card_path).read_bytes()), mods)
        rh, rw = ref_raw.shape[:2]
        l0_a = np.clip(np.round(blank_af * 255.0), 0, 255).astype(np.uint8)
        ref_crop_harm, l0_h = harmonize_scene_lighting(ref_raw, [CutoutSticker(900001, np.dstack([cv2.cvtColor(blank_raw, cv2.COLOR_BGR2RGB), l0_a]), -1, (0, 0, rw, rh), int((l0_a > 0).sum()), True)])
        l0_rgba = decontaminate_cutout_edges(l0_h[0].rgba, erode_px=0.5)
        aligned_blank_harm, ext_unchanged = _repair_blank_card_glare_and_exterior_mask(ref_crop_harm, cv2.cvtColor(l0_rgba[:, :, :3], cv2.COLOR_RGB2BGR), blank_af)
        l0_rgba[:, :, :3] = cv2.cvtColor(aligned_blank_harm, cv2.COLOR_BGR2RGB)
        l0_cutout = CutoutSticker(900001, l0_rgba, -1, (0, 0, rw, rh), int((l0_rgba[:, :, 3] > 0).sum()), True)
        canvas_base = alpha_blend_bgr(np.full((rh, rw, 3), (240, 236, 226), dtype=np.uint8), aligned_blank_harm, l0_rgba[:, :, 3].astype(np.float32) / 255.0)

        # Step B: Sticker Sheet Extraction
        _report("flatten_cutout", 0.24, "正在使用 GPU BiRefNet 精细抠取贴纸素材...")
        all_extracted, raw_probs = _extract_stickers_neural_with_probs(sheet_paths, mods)
        if not all_extracted:
            raise RuntimeError("No stickers extracted from input sheets")
        cutouts, n_cutouts = list(all_extracted), len(all_extracted)
        diags_s = [math.hypot(c.rgba.shape[1], c.rgba.shape[0]) for c in cutouts]
        is_grid_sheet = bool(n_cutouts >= 8 and float(np.std(diags_s) / max(1.0, float(np.mean(diags_s)))) <= 0.34)

        # Step C0: Reference Features, Anchors & Global Scale
        _report("register", 0.36, f"已抠取 {n_cutouts} 枚素材，正在提取 DINOv2 / ALIKED 特征与锚点...")
        ref_lab, ref_gray, ref_edge = cv2.cvtColor(ref_crop_harm, cv2.COLOR_BGR2LAB).astype(np.float32), cv2.cvtColor(ref_crop_harm, cv2.COLOR_BGR2GRAY), _compute_normalized_edge_map(ref_crop_harm)
        shell_mask, scene_sil = blank_af >= 0.35, morph_mask(blank_af >= 0.30, cv2.MORPH_DILATE, 11)
        fg_diff, occ_raw = _compute_fg_diff_mask(ref_crop_harm, aligned_blank_harm, blank_af)
        occ_map = cv2.GaussianBlur(occ_raw, (5, 5), 1.0)
        L_rf, a_rf, b_rf = bgr_to_lab_star(ref_crop_harm)
        L_bf, a_bf, b_bf = bgr_to_lab_star(aligned_blank_harm)
        C_rf, C_bf = np.hypot(a_rf, b_rf), np.hypot(a_bf, b_bf)
        roof_sup = morph_mask(shell_mask & (L_bf < 78.0) & (L_rf < 64.0) & (C_rf < 14.0) & (C_bf < 16.0) & (((L_bf - L_rf > 5.0) & (occ_raw < 28.0)) | (occ_raw < 22.0)), cv2.MORPH_DILATE, 3)
        fg_diff &= (~roof_sup) & (~ext_unchanged)

        outer_clear = ~morph_mask(shell_mask, cv2.MORPH_DILATE, 9)
        n_ext, ext_l, ext_st, _ = cv2.connectedComponentsWithStats(((L_rf < 84.0) | (C_rf > 14.0)).astype(np.uint8), connectivity=8)
        if n_ext > 1:
            dist_in, inset_ex = cv2.distanceTransform(shell_mask.astype(np.uint8), cv2.DIST_L2, 5), np.zeros((rh, rw), dtype=bool)
            for el in range(1, n_ext):
                if int(ext_st[el, cv2.CC_STAT_AREA]) >= 600 and int(((em := ext_l == el) & outer_clear).sum()) >= 400 and int((em & shell_mask).sum()) >= 60:
                    inset_ex |= em & (dist_in <= 52.0)
            if inset_ex.any():
                inset_ex = morph_mask(inset_ex, cv2.MORPH_DILATE, 5)
                fg_diff &= ~inset_ex
                scene_sil &= ~(inset_ex & (dist_in <= 48.0))
        base_glare = (shell_mask & (~fg_diff) & (occ_raw > 8.0)) | roof_sup | ext_unchanged

        fg_kp_zone = morph_mask(fg_diff, cv2.MORPH_DILATE, 13)
        with torch.inference_mode():
            f_ref_raw = aliked(torch.from_numpy(cv2.cvtColor(np.where(shell_mask[:, :, None], ref_crop_harm, _PAPER_PAD_BGR), cv2.COLOR_BGR2RGB)).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0)[0]
            fg_idx = [i for i, (kx, ky) in enumerate(f_ref_raw.keypoints.detach().cpu().numpy()) if fg_kp_zone[min(rh - 1, max(0, int(ky))), min(rw - 1, max(0, int(kx)))]]
            f_ref_kp, f_ref_desc = (f_ref_raw.keypoints[fg_idx], f_ref_raw.descriptors[fg_idx]) if len(fg_idx) >= 12 else (f_ref_raw.keypoints, f_ref_raw.descriptors)
            lafs_ref = KF.laf_from_center_scale_ori(f_ref_kp[None]) if len(f_ref_kp) > 0 else None
            kp_ref_np = f_ref_kp.detach().cpu().numpy() if len(f_ref_kp) > 0 else np.zeros((0, 2), dtype=np.float32)

        live = _LiveCanvas(canvas_base, ref_crop_harm, ref_edge, scene_sil, ext_unchanged, fg_diff, shell_mask, cutouts)
        aliked_cpu: List[Optional[Tuple[Any, Any, float]]] = [None] * n_cutouts
        alg_poses: List[List[Tuple[np.ndarray, float, int]]] = [[] for _ in range(n_cutouts)]
        anc_scales: Dict[int, List[Tuple[float, float]]] = {}
        order_area = sorted(range(n_cutouts), key=lambda i: -cutouts[i].area_px)
        sh_cnt: Dict[int, int] = {}
        pre_probe = [i for i in order_area if (sh_cnt.setdefault(cutouts[i].sheet_index, 0) < 24 and not sh_cnt.__setitem__(cutouts[i].sheet_index, sh_cnt[cutouts[i].sheet_index] + 1))]
        probed_set = set(pre_probe)

        def _extract_aliked(idxs_t: Sequence[int], *, collect_anchors: bool) -> None:
            max_anc = 1.15 if is_grid_sheet else 1.55
            for idx_c in idxs_t:
                c, cb, caf, cm = cutouts[idx_c], live.cut_bgrs[idx_c], live.cut_alphas[idx_c], live.cut_msks[idx_c]
                sh, sw = cb.shape[:2]
                mc = np.where((cm >= 128)[:, :, None], cb, _PAPER_PAD_BGR)
                up = min(2.5, 160.0 / max(1, min(sh, sw))) if min(sh, sw) < 140 else 1.0
                cin = cv2.resize(mc, (max(32, int(round(sw * up))), max(32, int(round(sh * up)))), interpolation=cv2.INTER_LINEAR) if up > 1.0 else mc
                with torch.inference_mode():
                    fc = aliked(torch.from_numpy(cv2.cvtColor(cin, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0)[0]
                    if len(fc.keypoints) >= 3:
                        aliked_cpu[idx_c] = (fc.keypoints.detach().cpu(), fc.descriptors.detach().cpu(), up)
                    hyps = []
                    if lafs_ref is not None and len(fc.keypoints) >= 3 and len(f_ref_kp) >= 3:
                        _, m_idx = lightglue(fc.descriptors, f_ref_desc, KF.laf_from_center_scale_ori(fc.keypoints[None]), lafs_ref)
                        if len(m_idx) >= 3:
                            hyps = _match_keypoints_to_poses_with_inliers(fc.keypoints[m_idx[:, 0]].detach().cpu().numpy().astype(np.float32) / float(up), f_ref_kp[m_idx[:, 1]].detach().cpu().numpy().astype(np.float32), sw, sh, rw, rh, max_rot_deg=14.0)
                alg_poses[idx_c] = hyps
                if collect_anchors:
                    for Ma, asc, _ in hyps:
                        _, _, sce, rote = extract_similarity_params(Ma, sw, sh)
                        if 0.40 <= sce <= max_anc and abs(rote) <= 12.0 and (ev_a := live.eval_pose(cb, caf, live.cut_edges[idx_c], c.area_px, Ma, fg_diff, trim_frac=0.65)) and ev_a["inside_frac"] >= 0.78 and ev_a["exterior_overlap"] <= 0.28 and ev_a["delta_sim"] > 0.004 and ev_a["hurt_frac"] < 0.30 and (ev_a["trimmed_sim"] >= 0.45 or ev_a["improve_frac"] >= 0.50) and (asc >= 0.42 or ev_a["trimmed_sim"] >= 0.62):
                            anc_scales.setdefault(c.sheet_index, []).append((float(0.6 * asc + 0.4 * ev_a["trimmed_sim"]) * (math.sqrt(max(32.0, float(c.area_px))) if is_grid_sheet else 1.0), sce))

        _extract_aliked(pre_probe, collect_anchors=True)
        s_global, bounds_by_sheet = _estimate_global_scale(anc_scales, cutouts, int(fg_diff.sum()), is_grid_sheet=is_grid_sheet)
        if is_grid_sheet:
            area_pr = float(np.clip(math.sqrt(max(1.0, float(fg_diff.sum())) / (max(1.0, float(sum(c.area_px for c in cutouts))) / 1.15)), 0.42, 1.05))
            if s_global > 1.04 * area_pr:
                s_global = float(min(s_global, 1.02 * area_pr))
                bounds_by_sheet = {k: (s_global, max(0.35, 0.78 * s_global), min(1.18, 1.22 * s_global)) for k in bounds_by_sheet}

        round_metrics: List[Dict[str, Any]] = [live.metric_row(0, 0, n_cutouts, fg_diff)]
        _report("register", 0.48, "正在执行边缘对齐网格差值反查定位...")
        _run_stage_c05_inverse_pass(live, dinov2, device, ref_lab, ref_gray, base_glare, alg_poses, bounds_by_sheet, is_grid_sheet, round_metrics)

        rem_inv = [i for i in order_area if cutouts[i].id not in live.placed]
        if rem_alg := [i for i in rem_inv if i not in probed_set]:
            _extract_aliked(rem_alg, collect_anchors=False)

        ref_fmap, ref_dino_scale, hp_r, wp_r = None, 1.0, max(1, rh // 14), max(1, rw // 14)
        dino_cache: List[List[Tuple[float, np.ndarray, int, int]]] = [[] for _ in range(n_cutouts)]
        sh_grid_dino = cv2.resize(scene_sil.astype(np.float32), (wp_r, hp_r), interpolation=cv2.INTER_AREA)

        def _populate_dino_cache(target_idxs: Sequence[int]) -> None:
            nonlocal ref_fmap, ref_dino_scale, hp_r, wp_r, sh_grid_dino
            if not target_idxs:
                return
            if ref_fmap is None:
                ref_fmap, ref_dino_scale = _extract_dinov2_patch_map(dinov2, device, ref_crop_harm, target_long_side=700)
                _, _, hp_r, wp_r = ref_fmap.shape
                sh_grid_dino = cv2.resize(scene_sil.astype(np.float32), (wp_r, hp_r), interpolation=cv2.INTER_AREA)
            specs = [
                (i, live.cut_bgrs[i], live.cut_msks[i], ([max(0.42, 0.55 * s), 0.78 * s, s, min(1.45, 1.28 * s)] if is_grid_sheet else [float(np.clip(s * m, lo, hi)) for m in (0.90, 1.00, 1.10)]), not is_grid_sheet)
                for i in target_idxs for s, lo, hi in (bounds_by_sheet[cutouts[i].sheet_index],)
            ]
            for idx_c, entries in _compute_dinov2_conv_kernels(dinov2, device, ref_fmap, ref_dino_scale, specs).items():
                dino_cache[idx_c] = entries

        _populate_dino_cache(rem_inv)

        # Rounds 1..3/4 Progressive Residual Registration + Stage C2
        fast_mode, ds_active = _is_fast_mode(), is_deepseek_assist_enabled()
        assist_res, assist_posts, hurt_key = DeepSeekDioramaAssistResult(enabled=ds_active, used_fallback=True), 0, ("hurt_frac_strict" if is_grid_sheet else "hurt_frac")
        ds_fft = min(0.30, (192.0 if fast_mode else 300.0) / max(1, max(rh, rw))) if (fast_mode or max(rh, rw) > 1024) else 0.36
        ref_ds = cv2.resize(ref_crop_harm, (max(32, int(round(rw * ds_fft))), max(32, int(round(rh * ds_fft)))), interpolation=cv2.INTER_AREA)
        ds_x, ds_y = ref_ds.shape[1] / max(1, rw), ref_ds.shape[0] / max(1, rh)
        sh_ds_fft = cv2.resize(scene_sil.astype(np.float32), (ref_ds.shape[1], ref_ds.shape[0]), interpolation=cv2.INTER_AREA)
        large_pool, zero_streak = set(order_area[: max(min(n_cutouts, 12), int(math.ceil(n_cutouts * 0.62)))]), 0

        for r_idx in ((1, 2, 3) if fast_mode else (1, 2, 3, 4)):
            _report("register", {1: 0.54, 2: 0.62, 3: 0.72, 4: 0.75}.get(r_idx, 0.65), f"第 {r_idx} 轮精配准（已定位 {len(live.placed)}/{n_cutouts} 枚素材）...")
            unplaced = [i for i in order_area if cutouts[i].id not in live.placed]
            if not unplaced:
                break
            res_m, _ = _compute_residual_mask(live.canvas, ref_lab, ref_gray, scene_sil, base_glare, r_idx)
            res_m &= ~ext_unchanged
            if not res_m.any():
                break

            occ_pre = _precompute_occ_search_ref(ref_crop_harm, fg_diff, res_m, scene_sil, live.placed_occ_mask, device)
            r_grid, res_ds = cv2.resize(res_m.astype(np.float32), (wp_r, hp_r), interpolation=cv2.INTER_AREA), cv2.resize(res_m.astype(np.float32), (ref_ds.shape[1], ref_ds.shape[0]), interpolation=cv2.INTER_AREA)
            res_kp = res_desc = res_lafs = None
            if r_idx in (2, 3) and len(kp_ref_np) > 0:
                rz = morph_mask(res_m, cv2.MORPH_DILATE, 11)
                if len(rk := [i for i, (kx, ky) in enumerate(kp_ref_np) if rz[min(rh - 1, max(0, int(ky))), min(rw - 1, max(0, int(kx)))]]) >= 6:
                    res_kp, res_desc, res_lafs = f_ref_kp[rk], f_ref_desc[rk], KF.laf_from_center_scale_ori(f_ref_kp[rk][None])

            top_blobs = _extract_residual_blobs(res_m) if r_idx == 4 else []
            trim_f, max_rot, min_rd, min_md, min_tr, min_imp, max_h, min_rc, r_gate = _ROUND_CFGS[r_idx]
            eff_d, eff_l, eff_fg = (1.5, 0.14, 0.34) if is_grid_sheet else (0.4, 0.04, 0.26)
            eff_h = min(max_h, 0.26) if is_grid_sheet else max_h

            def _round_gate_ok(ev: Dict[str, Any], area_px: int, n_alg: int, peak_m: float, fg_cov: float) -> bool:
                eff_tr = max(min_tr, 0.45) if (is_grid_sheet and area_px < 2500) else min_tr
                tier1 = (not (ds_active and r_idx in (1, 2))) or (n_alg >= 4 and ev["trimmed_sim"] >= 0.48) or (ev["trimmed_sim"] >= 0.54 and ev["mask_l_ncc"] >= 0.14 and peak_m >= 0.065)
                return tier1 and _passes_accept_gate(ev, hurt_key=hurt_key, min_roi_delta=min_rd, min_mask_delta=min_md, min_drop=eff_d, min_lncc=eff_l, min_imp=min_imp, imp_margin=0.10, min_trim=eff_tr, max_hurt=eff_h, min_rc=(min_rc if ev.get("mode", "over") == "over" else min(min_rc, 0.10)), fg_cov=fg_cov, min_fg_cov=eff_fg)

            round_cands: List[Tuple[float, int, List[Dict[str, Any]]]] = []

            for idx_c in ([i for i in unplaced if i in large_pool] if r_idx == 1 else unplaced):
                c = cutouts[idx_c]
                s_sh, sc_min, sc_max = _sheet_scale_range(bounds_by_sheet, c.sheet_index, c.area_px, is_grid_sheet, r_idx)
                cb, caf, cm, ce = live.cut_bgrs[idx_c], live.cut_alphas[idx_c], live.cut_msks[idx_c], live.cut_edges[idx_c]
                sh, sw = cb.shape[:2]
                seeds = _gather_dino_seeds(dino_cache[idx_c], r_grid, sh_grid_dino, wp_r, hp_r, rw, rh, sc_min, max(sc_max, min(1.36 * s_sh, 1.32)) if (is_grid_sheet and c.area_px >= 12000) else sc_max, r_gate=r_gate)
                cand_alg = list(alg_poses[idx_c])
                seeds.extend(_aliked_seeds_in_bounds(cand_alg, sw, sh, sc_min, sc_max, max_rot, base_pri=0.75, sc_w=0.4, lo_fn=(lambda a: max(0.45, 0.52 * s_sh) if (is_grid_sheet and a >= 0.55) else sc_min), hi_fn=(lambda a: min(1.35 * s_sh, 1.35) if (is_grid_sheet and a >= 0.50) else sc_max)))

                if r_idx in (2, 3) and res_kp is not None and aliked_cpu[idx_c] is not None:
                    kc, dc, up = aliked_cpu[idx_c]  # type: ignore[misc]
                    with torch.inference_mode():
                        _, idx_r = lightglue(dc.to(device), res_desc, KF.laf_from_center_scale_ori(kc.to(device)[None]), res_lafs)
                        if len(idx_r) >= 3:
                            extra_alg = _match_keypoints_to_poses_with_inliers(kc[idx_r[:, 0].cpu()].numpy().astype(np.float32) / float(up), res_kp[idx_r[:, 1]].detach().cpu().numpy().astype(np.float32), sw, sh, rw, rh, max_rot_deg=max_rot)
                            cand_alg.extend(extra_alg)
                            seeds.extend(_aliked_seeds_in_bounds(extra_alg, sw, sh, sc_min, sc_max, max_rot, base_pri=0.80, sc_w=0.4))

                max_dp, ncc_sc = max((s[0] for s in seeds), default=0.0), sorted({round(sc_min, 3), round(0.5 * (sc_min + sc_max), 3), round(sc_max, 3)})
                if max_dp < 0.56 or min(sw, sh) < 64 or max(sw, sh) / max(1, min(sw, sh)) > 1.7 or is_grid_sheet:
                    rots_n = (-9.0, 0.0, 9.0) if (c.area_px >= 3000 and max_dp < 0.45) else ((-7.0, 0.0, 7.0) if (r_idx >= 3 or (r_idx == 2 and (not ds_active or max_dp < 0.48)) or max(sw, sh) / max(1, min(sw, sh)) > 1.7 or max_dp < 0.40) else (0.0,))
                    seeds.extend(_gather_masked_ncc_seeds(cb, cm, ref_ds, ds_x, ds_y, ncc_sc, rots_n, fg_ds=res_ds, sh_ds=sh_ds_fft, r_gate=r_gate))
                if (((r_idx >= 3 if not is_grid_sheet else r_idx == 3) if ds_active else r_idx >= 2) and c.area_px >= ((1800 if fast_mode else 900) if not is_grid_sheet else 18000)):
                    occ_sc = list(ncc_sc) + ([round(min(1.28 * s_sh, 1.32), 3)] if (is_grid_sheet and c.area_px >= 20000 and min(1.28 * s_sh, 1.32) > ncc_sc[-1] + 0.03) else [])
                    seeds.extend((0.68 + mv, cx, cy, sc, r) for mv, cx, cy, sc, r in _occlusion_trimmed_patch_search(cb, cm, ref_crop_harm, fg_diff, res_m, scene_sil, live.placed_occ_mask, occ_sc, (0.0,) if (fast_mode or (ds_active and r_idx == 2)) else (-5.0, 0.0, 5.0), device=device, top_k=6, precomputed_ref=occ_pre))
                if r_idx == 4 and top_blobs:
                    seeds.extend(_gather_blob_ncc_seeds(cb, cm, ref_crop_harm, top_blobs, ncc_sc))
                if not seeds:
                    continue

                scored_s, ref_pool = _refine_and_pick_best_pose(live, cb, caf, cm, ce, c.area_px, _nms_seeds(seeds, dist_px=18.0, max_k=8 if c.area_px >= 900 else 6), sc_min, min(1.30 * s_sh, 1.32) if (is_grid_sheet and c.area_px >= 20000) else sc_max, max_rot, res_m, trim_frac=trim_f, n_refine=3 if (c.area_px >= 2500 and r_idx >= 3) else 2, need_distinct=(ds_active and r_idx in (1, 2)))
                valid_rp = sorted([p for p in ref_pool if p[3]], key=lambda t: -t[0])
                peak_m = 0.0 if not valid_rp else ((valid_rp[0][0] - d2[0]) if (d2 := ([p[0] for p in valid_rp[1:] if math.hypot(p[1] - valid_rp[0][1], p[2] - valid_rp[0][2]) >= 36.0] or [s[0] for s in scored_s if s[5] and math.hypot(s[1] - valid_rp[0][1], s[2] - valid_rp[0][2]) >= 36.0])) else 0.25)

                refined_evs = []
                for _, rcx, rcy, _, ev_r in ref_pool:
                    n_alg = max((ni for Ma, _, ni in cand_alg if math.hypot(extract_similarity_params(Ma, sw, sh)[0] - rcx, extract_similarity_params(Ma, sw, sh)[1] - rcy) <= 32.0), default=0)
                    ev_r["peak_margin"], ev_r["n_aliked_inliers"] = peak_m, n_alg
                    if _round_gate_ok(ev_r, c.area_px, n_alg, peak_m, float(ev_r["_fg_cov_chk"])):
                        refined_evs.append(ev_r)
                if refined_evs:
                    refined_evs.sort(key=lambda e: -_pose_priority(e, c.area_px, hurt_key))
                    round_cands.append((_pose_priority(refined_evs[0], c.area_px, hurt_key), idx_c, refined_evs))

            new_placed = 0
            for _, idx_c, refined_evs in sorted(round_cands, key=lambda t: -t[0]):
                c = cutouts[idx_c]
                for ev_c in refined_evs:
                    if (ev_l := live.eval_pose(live.cut_bgrs[idx_c], live.cut_alphas[idx_c], live.cut_edges[idx_c], c.area_px, ev_c["M"], res_m, trim_frac=trim_f)) is None:
                        continue
                    fg_l = _warp_fg_cov(live.cut_msks[idx_c], ev_l["M"], fg_diff)
                    if _round_gate_ok(ev_l, c.area_px, int(ev_c.get("n_aliked_inliers", 0)), float(ev_c.get("peak_margin", 0.0)), fg_l):
                        ok_e, _, wm_e = _check_export_mask_gate(c.rgba[:, :, 3], ev_l["M"], scene_sil)
                        if ok_e and float(ext_unchanged[wm_e].mean()) <= 0.25:
                            live.commit(c, idx_c, ev_l, wm_e, r_idx)
                            res_m &= ~wm_e
                            new_placed += 1
                            break

            round_metrics.append(live.metric_row(r_idx, new_placed, n_cutouts, res_m))
            if r_idx == 2 and ds_active and not (fast_mode and len(live.placed) / max(1, n_cutouts) >= 0.85):
                _report("register", 0.66, "正在执行多模态思考兜底定位与低置信贴纸补全...")
                assist_res, ds_active = _run_deepseek_c2_pass(live, order_area, ref_lab, ref_gray, base_glare, dino_cache, alg_poses, bounds_by_sheet, wp_r, hp_r, is_grid_sheet, fast_mode, title, device, res_m, round_metrics)
                assist_posts = assist_res.posts_made
                if evicted := [i for i in order_area if cutouts[i].id not in live.placed and not dino_cache[i]]:
                    if miss_alg := [i for i in evicted if i not in probed_set]:
                        _extract_aliked(miss_alg, collect_anchors=False)
                        probed_set.update(miss_alg)
                    _populate_dino_cache(evicted)

            zero_streak = (zero_streak + 1) if (r_idx >= 2 and new_placed == 0) else 0
            rem_u = n_cutouts - len(live.placed)
            if _should_early_break_round(r_idx, new_placed, zero_streak, remaining_unplaced=rem_u, has_residual_blobs=bool(_extract_residual_blobs(res_m)) if (r_idx == 3 and new_placed == 0 and rem_u > 0) else False):
                break

        # Stage 1.C: Split Retry & GPU Cache Cleanup
        all_extracted, replaced_ids = _run_split_retry_pass(live, all_extracted, raw_probs, order_area, ref_lab, ref_gray, base_glare, dinov2, device, ref_fmap, ref_dino_scale, sh_grid_dino, wp_r, hp_r, bounds_by_sheet, is_grid_sheet, round_metrics)
        n_cutouts = len(all_extracted)
        del ref_fmap, f_ref_kp, f_ref_desc, lafs_ref, dino_cache, aliked_cpu
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Step D: Depth Anything V2 + Overlap Evidence + MFAS ILP + Balanced Stratification
        _report("layering", 0.78, "正在估计深度先验、遮挡光度证据与 MFAS 严格分层...")
        _, depth_comb = _compute_neural_depth_map(mods, ref_crop_harm, aligned_blank_harm, blank_af, occ_map)
        above_occ, acc_above = {}, np.zeros((rh, rw), dtype=bool)
        for pid in reversed([*live.under_items, *live.over_items]):
            above_occ[pid], info_p = acc_above.copy(), live.placed[pid]
            acc_above |= cv2.warpAffine(cutouts[info_p["idx_c"]].rgba[:, :, 3], info_p["M"], (rw, rh), flags=cv2.INTER_LINEAR) >= 128

        registered, crop_alphas, accepted, fg_covs, area_ratios, depth_meds = [], {}, [], [], [], []
        for c in cutouts:
            if c.id not in live.placed or c.id in replaced_ids:
                continue
            info = live.placed[c.id]
            ok_e, wa_u8, wm = _check_export_mask_gate(c.rgba[:, :, 3], info["M"], scene_sil)
            if not ok_e or len(xs := np.where(wm)[1]) == 0:
                continue
            ys = np.where(wm)[0]
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            crop_bgr = cv2.warpAffine(live.cut_bgrs[info["idx_c"]], info["M"], (rw, rh), flags=cv2.INTER_LINEAR)[y0:y1, x0:x1].copy()
            crop_msk = np.where(wm[y0:y1, x0:x1], np.uint8(255), np.uint8(0))
            fg_sub, ab_sub = crop_msk > 0, above_occ.get(c.id)
            vis_d = (fg_sub & (~ab_sub[y0:y1, x0:x1])) if (ab_sub is not None and info.get("mode") == "under") else fg_sub
            d_med = float(np.median(depth_comb[y0:y1, x0:x1][vis_d if int(vis_d.sum()) >= 24 else fg_sub]))
            ar, sc = float(fg_sub.sum()) / float(max(1, rw * rh)), info["scale"]
            sc_anom = (sc < 0.38 or sc > 1.75) if is_grid_sheet else (abs(sc - s_global) > 0.14 * max(1e-4, s_global))
            accepted.append(c)
            crop_alphas[c.id] = (wa_u8[y0:y1, x0:x1].astype(np.float32) / 255.0).copy()
            fg_covs.append(float(fg_diff[y0:y1, x0:x1][fg_sub].mean()))
            area_ratios.append(ar)
            depth_meds.append(d_med)
            registered.append(RegisteredCrop(c.id, c, round(info["cx"], 2), round(info["cy"], 2), round(sc, 4), round(info["rot_deg"], 2), (x0, y0, x1, y1), round(float(np.clip(info["score"], 0.0, 1.0)), 4), sc_anom, round(d_med, 4), crop_bgr, crop_msk))

        log_a = [math.log(max(a, 1e-5)) for a in area_ratios]
        la_max, la_span = max(log_a, default=-1.0), max(1e-4, max(log_a, default=-1.0) - min(log_a, default=-5.0))
        stickers_meta = [
            {
                "id": r.id, "name": f"贴纸#{r.id}", "cx_norm": round(r.cx / max(1, rw), 4), "cy_norm": round(r.cy / max(1, rh), 4),
                "bottom_y_norm": round(min(0.35, pr) if live.placed.get(r.id, {}).get("mode") == "under" else pr, 4),
                "area_ratio": round(area_ratios[i], 5), "depth_median": round(depth_meds[i], 4), "scale_anomaly": r.scale_anomaly,
            }
            for i, r in enumerate(registered) for pr in (float(np.clip(0.60 * depth_meds[i] + 0.40 * float(np.clip((la_max - log_a[i]) / la_span, 0.0, 1.0)), 0.0, 1.0)),)
        ]

        overlap_edges, any_ov_pairs = [], []
        for i, ri in enumerate(registered):
            ai, (bx0i, by0i, bx1i, by1i) = crop_alphas[ri.id], ri.ref_bbox
            for rj in registered[i + 1 :]:
                bx0j, by0j, bx1j, by1j = rj.ref_bbox
                ix0, iy0, ix1, iy1 = max(bx0i, bx0j), max(by0i, by0j), min(bx1i, bx1j), min(by1i, by1j)
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                aj = crop_alphas[rj.id]
                if bool(np.any((ai[iy0 - by0i : iy1 - by0i, ix0 - bx0i : ix1 - bx0i] >= 0.08) & (aj[iy0 - by0j : iy1 - by0j, ix0 - bx0j : ix1 - bx0j] >= 0.08))):
                    any_ov_pairs.append((ri.id, rj.id))
                if (cmp_r := _compare_overlap_order_roi(ri.crop_bgr, ai, ri.ref_bbox, rj.crop_bgr, aj, rj.ref_bbox, canvas_base, ref_crop_harm)) is not None:
                    win_i, _, _, ov_px, conf = cmp_r
                    overlap_edges.append({"pair": [ri.id, rj.id], "winner": ri.id if win_i else rj.id, "conf": round(conf, 4), "overlap_px": ov_px})

        final_title = assist_res.scene_title if (assist_res.scene_title and title.strip() in {"", "纸艺立体造景", "手绘纸艺立体造景"}) else title
        layering = solve_layers_fallback(stickers_meta, overlap_edges, scene_title=final_title, num_layers=4) if stickers_meta else None
        l_stks, mfas_broken = (list(layering.stickers), list(layering.mfas_broken_edges)) if layering else ([], [])
        n_stk = max(1, len(l_stks))
        q_layer = {s.id: (1 if f < 0.24 else 2 if f < 0.54 else 3 if f < 0.80 else 4) for i, s in enumerate(sorted(l_stks, key=lambda s: (s.layer_id, s.render_order))) for f in (i / max(1, n_stk - 1),)}
        p_rank = {pid: k for k, pid in enumerate([*live.under_items, *live.over_items])}
        ds_meta = {**assist_res.uncertain, **assist_res.anchored}
        fused = [
            ValidatedStickerDecision(s.id, dm.name if (dm := ds_meta.get(s.id)) else f"贴纸#{s.id}", max(1, min(4, int(dm.layer_id))) if dm else q_layer[s.id], ro, dm.sfx if dm else MaterialSFX.PAPER, dm.anim if dm else IdleAnim.NONE, s.needs_review)
            for ro, s in enumerate(sorted(l_stks, key=lambda s: (0 if live.placed.get(s.id, {}).get("mode") == "under" else 1, p_rank.get(s.id, s.render_order), s.render_order)))
        ]
        guard_edges = _filter_mfas_broken_overlap_edges(overlap_edges, mfas_broken)
        checked = apply_anti_hallucination_guard(fused, [ValidatedLayerMeta(lid, f"L{lid}", DEFAULT_HIGHLIGHT_PALETTE[lid % len(DEFAULT_HIGHLIGHT_PALETTE)], float(lid)) for lid in range(1, 5)], guard_edges, conf_threshold=0.45)[1] if fused else []
        pre_strat = sorted(checked, key=lambda s: (max(1, min(4, s.layer_id)), s.render_order))
        for ro_i, s in enumerate(pre_strat, start=1):
            s.render_order = ro_i
        s_rank = {s.id: s.render_order for s in pre_strat}
        strict_ov = [(b if w == a else a, w) for ed in guard_edges for a, b, w in ((int(ed["pair"][0]), int(ed["pair"][1]), int(ed["winner"])),) if (b if w == a else a) in s_rank and w in s_rank] + [(a, b) if s_rank[a] < s_rank[b] else (b, a) for a, b in any_ov_pairs if a in s_rank and b in s_rank]

        strat_layers, final_sorted = stratify_layers_balanced_no_overlap(pre_strat, strict_ov, has_bg_layer0=True, max_fraction_per_layer=0.15, max_total_layers=8)
        layer_by_id, reg_by_id = {s.id: s.layer_id for s in final_sorted}, {r.id: r for r in registered}
        accepted_harm = _apply_reference_guided_harmonization(accepted, registered, ref_crop_harm)
        cut_by_id = {c.id: c for c in accepted_harm}

        prog = canvas_base.copy()
        s0, d0 = _compute_lab_ssim_metrics(prog, ref_crop_harm, shell_mask)
        layer_metrics, cum_cnt, fg_lids = [{"up_to_layer": 0, "cumulative_stickers": 1, "global_ssim": round(s0, 4), "mean_lab_de": round(d0, 2)}], 1, [lm.layer_id for lm in strat_layers if lm.layer_id >= 1]
        for lid in fg_lids:
            for s in final_sorted:
                if layer_by_id[s.id] == lid:
                    ri, cut = reg_by_id[s.id], cut_by_id[s.id]
                    _composite_rgba_onto_bgr(prog, cut.rgba, build_similarity_matrix(cut.rgba.shape[1], cut.rgba.shape[0], ri.cx, ri.cy, ri.scale, ri.rotation_deg))
                    cum_cnt += 1
            if (not fast_mode) or lid == fg_lids[-1]:
                sl, dl = _compute_lab_ssim_metrics(prog, ref_crop_harm, shell_mask)
                layer_metrics.append({"up_to_layer": lid, "cumulative_stickers": cum_cnt, "global_ssim": round(sl, 4), "mean_lab_de": round(dl, 2)})

        # Step E: Atlas Packing & Manifest Export
        _report("packing", 0.90, "正在统一影棚光照并打包 4K 图集与 SDF 距离场...")
        pack_res: Optional[AtlasPackResult] = None
        for q_try in (90, 80, 72, 64):
            pack_res = pack_atlases([l0_cutout, *accepted_harm], out_dir, webp_quality=q_try)
            if pack_res.total_bytes <= 6 * 1024 * 1024:
                break
        if pack_res is None or pack_res.total_bytes > 6 * 1024 * 1024:
            raise RuntimeError(f"Packed atlases exceed 6 MB cap: {pack_res.total_bytes if pack_res else 0} bytes")

        base_url = f"{public_bundle_prefix.rstrip('/')}/{sid}"
        layer_counts = {lm.layer_id: (1 if lm.layer_id == 0 else 0) for lm in strat_layers}
        sticker_nodes = [StickerNode(id=l0_cutout.id, name="建筑底卡壳体", layer_id=0, render_order=0, atlas_rect=pack_res.atlas_rects[l0_cutout.id], transform=Transform2D(cx=round(rw * 0.5, 2), cy=round(rh * 0.5, 2), scale=1.0, rotation_deg=0.0), material_sfx=MaterialSFX.PAPER, idle_anim=IdleAnim.NONE, confidence=1.0, needs_review=False, source_type="cutout")]
        anim_budget, final_ro = max(2, int(round(len(final_sorted) * 0.22))), {}
        for idx_s, s in enumerate(final_sorted):
            lid, ri = layer_by_id[s.id], reg_by_id[s.id]
            layer_counts[lid] = layer_counts.get(lid, 0) + 1
            sfx, anim = (dm.sfx, dm.anim if (dm.anim != IdleAnim.NONE and anim_budget > 0) else IdleAnim.NONE) if (dm := ds_meta.get(s.id)) else _infer_material_and_anim(cut_by_id[s.id], lid, anim_budget)
            if anim != IdleAnim.NONE:
                anim_budget -= 1
            final_ro[s.id] = idx_s + 1
            sticker_nodes.append(StickerNode(id=s.id, name=s.name, layer_id=lid, render_order=idx_s + 1, atlas_rect=pack_res.atlas_rects[s.id], transform=Transform2D(cx=ri.cx, cy=ri.cy, scale=ri.scale, rotation_deg=ri.rotation_deg), material_sfx=sfx, idle_anim=anim, confidence=ri.match_score, needs_review=bool(s.needs_review or ri.match_score < 0.42), source_type="cutout"))

        manifest = SceneManifest(
            scene_id=sid, share_code=scode, title=final_title, canvas_w=int(rw), canvas_h=int(rh),
            color_atlas_urls=[f"{base_url}/{p.name}" for p in pack_res.color_atlas_paths], sdf_atlas_urls=[f"{base_url}/{p.name}" for p in pack_res.sdf_atlas_paths],
            layers=[LayerMeta(layer_id=lm.layer_id, name=lm.name, highlight_hex=lm.highlight_hex, z_base=lm.z_base) for lm in strat_layers], stickers=sticker_nodes, revision=1,
        )
        (out_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        diags = _save_diagnostics(out_dir / "diagnostics", cutouts=[cut_by_id.get(c.id, c) for c in all_extracted], ref_crop_bgr=ref_crop_harm, depth_norm=depth_comb, registered=registered, layer_by_id=layer_by_id, render_order_by_id=final_ro, layer0_cutout=l0_cutout, fg_diff_mask=fg_diff) if save_diagnostics else {}

        return NeuralDioramaResult(
            manifest=manifest, pack_result=pack_res, diagnostics=diags,
            metrics=NeuralDioramaMetrics(
                models_loaded=["BiRefNet", "DINOv2-base", "ALIKED-n16+LightGlue", "Depth-Anything-V2"], vram_allocated_mb=reg.vram_allocated_mb(), vram_peak_mb=reg.vram_peak_mb(),
                canvas_w=int(rw), canvas_h=int(rh), extracted_stickers=n_cutouts, matched_stickers=len(registered),
                mean_match_score=round(float(np.mean([r.match_score for r in registered])) if registered else 0.0, 4),
                mean_fg_diff_coverage=round(float(np.mean(fg_covs)) if fg_covs else 0.0, 4), layer_counts=layer_counts, overlap_edges_count=len(overlap_edges),
                mfas_broken_edges=len(mfas_broken), bundle_total_bytes=pack_res.total_bytes, sdf_contour_agreement=round(pack_res.sdf_contour_agreement, 4),
                elapsed_sec=round(time.perf_counter() - t0, 2), round_metrics=round_metrics, layer_metrics=layer_metrics, s_global=round(s_global, 4),
                global_ssim=float(layer_metrics[-1]["global_ssim"]), mean_lab_de=float(layer_metrics[-1]["mean_lab_de"]), deepseek_posts=assist_posts,
            ),
        )
    finally:
        gc.collect()
        if reg._owner_pid == os.getpid():
            if unload_after:
                reg.unload_all()
            else:
                try:
                    import torch
                    if torch.cuda.is_initialized():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
