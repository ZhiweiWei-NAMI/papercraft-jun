#!/usr/bin/env python3
"""Side-branch experiment: Edge-Aligned Grid-Diff Crop -> Batched Inverse Cutout Retrieval.

Benchmarks head-to-head against Mainline v5 (`data/bundles/neural_run_summary.json`) on
`real-infeelme-manor` and `sim-kyoto-bookshop`, saving structured metrics to
`data/bundles/exp_grid_diff_comparison.json`.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.schemas.scene import (
    IdleAnim,
    LayerMeta,
    MaterialSFX,
    SceneManifest,
    StickerNode,
    Transform2D,
)
from backend.services.atlas_packer import AtlasPackResult, pack_atlases
from backend.services.cutout import CutoutSticker
from backend.services.deepseek_diorama_assist import (
    DeepSeekDioramaAssistResult,
    cells_to_bbox,
    is_deepseek_assist_enabled,
    run_deepseek_diorama_assist_sync,
)
from backend.services.harmonize import decontaminate_cutout_edges, harmonize_scene_lighting
from backend.services.layer_validator import (
    DEFAULT_HIGHLIGHT_PALETTE,
    ValidatedLayerMeta,
    ValidatedStickerDecision,
    apply_anti_hallucination_guard,
    solve_layers_fallback,
)
from backend.services.neural_diorama import (
    FIVE_LAYER_DEFS,
    _aliked_lightglue_match,
    _apply_reference_guided_harmonization,
    _check_export_mask_gate,
    _compare_overlap_order_roi,
    _composite_into_buffers,
    _composite_rgba_onto_bgr,
    _compute_fg_diff_mask,
    _compute_lab_ssim_metrics,
    _compute_neural_depth_map,
    _compute_normalized_edge_map,
    _compute_residual_mask,
    _estimate_global_scale,
    _eval_composite_pose,
    _extract_stickers_neural_with_probs,
    _filter_mfas_broken_overlap_edges,
    _infer_material_and_anim,
    _isolate_and_align_blank_card,
    _match_keypoints_to_poses_with_inliers,
    _occlusion_trimmed_patch_search,
    _refine_pose_on_canvas,
    _repair_blank_card_glare_and_exterior_mask,
    _save_diagnostics,
)
from backend.services.qc import _decode_image_with_exif
from backend.services.register import (
    RegisteredCrop,
    _build_similarity_matrix,
    _extract_similarity_params,
)
from backend.workers.model_registry import CVEngineMode, LicenseMode, ModelRegistry


EXPERIMENT_KITS: List[Dict[str, Any]] = [
    {
        "slug": "real-infeelme-manor",
        "title": "欧邸微缩庄园 · Infeel.Me 实拍",
        "dir": ROOT / "fixtures" / "real_photos" / "infeelme_manor",
        "reference": ["reference.jpg", "reference.png"],
        "blank": ["scene_card_blank.jpg", "scene_card_blank.png"],
        "sheets": [["sheet_1.jpg", "sheet_1.png"], ["sheet_2.jpg", "sheet_2.png"]],
    },
    {
        "slug": "sim-kyoto-bookshop",
        "title": "京都三层町家旧书店与茶室",
        "dir": ROOT / "fixtures" / "real_sim" / "kit_01_kyoto_bookshop",
        "reference": ["reference.jpg", "reference.png"],
        "blank": ["scene_card_blank.jpg", "scene_card_blank.png"],
        "sheets": [["sheet_1.jpg", "sheet_1.png"]],
    },
]


def _pick_existing(base_dir: Path, candidates: List[str]) -> Optional[Path]:
    for name in candidates:
        p = base_dir / name
        if p.exists():
            return p
    return None


def _compute_lab_fg_hist(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute L2-normalized Lab marginal + 2D chroma histogram over foreground mask."""
    if not mask.any():
        return np.zeros(84, dtype=np.float32)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    pix = lab[mask]  # (K, 3) uint8
    L = pix[:, 0].astype(np.int32)
    a = np.clip(pix[:, 1].astype(np.int32), 64, 191) - 64
    b = np.clip(pix[:, 2].astype(np.int32), 64, 191) - 64

    h_L = np.bincount(L >> 4, minlength=16).astype(np.float32)
    h_a = np.bincount(a >> 3, minlength=16).astype(np.float32)
    h_b = np.bincount(b >> 3, minlength=16).astype(np.float32)
    # Use 6x6 over [64..191] -> width 128
    a6 = np.minimum(5, (a * 6) // 128)
    b6 = np.minimum(5, (b * 6) // 128)
    h_ab = np.bincount(a6 * 6 + b6, minlength=36).astype(np.float32)

    feat = np.concatenate([h_L, h_a, h_b, h_ab], axis=0)
    norm = float(np.linalg.norm(feat))
    if norm > 1e-6:
        feat /= norm
    return feat


def _letterbox_masked_crop(
    bgr: np.ndarray,
    mask: np.ndarray,
    *,
    out_size: int = 224,
    patch_size: int = 14,
) -> Tuple[np.ndarray, np.ndarray]:
    """Letterbox foreground crop onto studio cardstock (245, 240, 232) and return (rgb, patch_mask)."""
    h, w = bgr.shape[:2]
    pad_col = np.array([245, 240, 232], dtype=np.uint8)
    fg = mask.astype(bool)
    masked = np.where(fg[:, :, None], bgr, pad_col)

    scale = min((out_size - 8) / float(max(1, w)), (out_size - 8) / float(max(1, h)))
    nw = max(4, min(out_size, int(round(w * scale))))
    nh = max(4, min(out_size, int(round(h * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    rs_bgr = cv2.resize(masked, (nw, nh), interpolation=interp)
    rs_msk = cv2.resize(fg.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)

    canvas_bgr = np.full((out_size, out_size, 3), pad_col, dtype=np.uint8)
    canvas_msk = np.zeros((out_size, out_size), dtype=np.float32)
    ox = (out_size - nw) // 2
    oy = (out_size - nh) // 2
    canvas_bgr[oy : oy + nh, ox : ox + nw] = rs_bgr
    canvas_msk[oy : oy + nh, ox : ox + nw] = rs_msk

    grid_n = out_size // patch_size
    patch_w = cv2.resize(canvas_msk, (grid_n, grid_n), interpolation=cv2.INTER_AREA)
    if float(patch_w.sum()) < 0.25:
        patch_w = np.ones((grid_n, grid_n), dtype=np.float32)
    rgb = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)
    return rgb, patch_w.reshape(-1)


def _encode_dinov2_lab_batch(
    dinov2: Any,
    device: Any,
    crops_and_masks: Sequence[Tuple[np.ndarray, np.ndarray]],
    *,
    batch_size: int = 64,
    dino_weight: float = 0.78,
) -> np.ndarray:
    """Batch-encode N crops into L2-normalized (N, 768 + 84) DINOv2-masked + Lab hist descriptors."""
    import torch
    import torch.nn.functional as F
    from torchvision.transforms.functional import normalize

    if not crops_and_masks:
        return np.zeros((0, 768 + 84), dtype=np.float32)

    rgbs: List[np.ndarray] = []
    patch_ws: List[np.ndarray] = []
    lab_hists: List[np.ndarray] = []
    for bgr, msk in crops_and_masks:
        rgb, pw = _letterbox_masked_crop(bgr, msk, out_size=224, patch_size=14)
        rgbs.append(rgb)
        patch_ws.append(pw)
        lab_hists.append(_compute_lab_fg_hist(bgr, msk))

    rgb_arr = np.stack(rgbs, axis=0)  # (N, 224, 224, 3)
    pw_arr = np.stack(patch_ws, axis=0)  # (N, 256)
    lab_arr = np.stack(lab_hists, axis=0)  # (N, 84)

    embs: List[np.ndarray] = []
    mean_t = [0.485, 0.456, 0.406]
    std_t = [0.229, 0.224, 0.225]
    with torch.inference_mode():
        for start in range(0, len(rgbs), batch_size):
            end = min(len(rgbs), start + batch_size)
            ten = (
                torch.from_numpy(rgb_arr[start:end])
                .permute(0, 3, 1, 2)
                .to(device=device, dtype=torch.float32)
                / 255.0
            )
            ten = normalize(ten, mean_t, std_t).half()
            pw_t = torch.from_numpy(pw_arr[start:end]).to(device=device, dtype=torch.float32)
            out = dinov2(pixel_values=ten)
            tok = out.last_hidden_state[:, 1:, :].float()  # (B, 256, 768)
            pooled = (tok * pw_t.unsqueeze(-1)).sum(dim=1) / pw_t.sum(dim=1, keepdim=True).clamp(min=1e-4)
            pooled = F.normalize(pooled, dim=-1)
            embs.append(pooled.detach().cpu().numpy().astype(np.float32))

    dino_mat = np.concatenate(embs, axis=0)
    w_d = math.sqrt(max(0.0, dino_weight))
    w_l = math.sqrt(max(0.0, 1.0 - dino_weight))
    comb = np.concatenate([dino_mat * w_d, lab_arr * w_l], axis=1).astype(np.float32)
    norms = np.linalg.norm(comb, axis=1, keepdims=True)
    comb = comb / np.maximum(norms, 1e-6)
    return comb


def _grid_diff_edge_align_and_blobs(
    ref_crop_harm: np.ndarray,
    canvas_bgr: np.ndarray,
    scene_sil_mask: np.ndarray,
    exterior_unchanged_mask: np.ndarray,
    *,
    base_glare_mask: Optional[np.ndarray] = None,
    grid_rows: int = 5,
    grid_cols: int = 4,
    overlap_frac: float = 0.20,
    de_thresh: float = 10.0,
    min_blob_area: int = 64,
    split_cluster_side: int = 120,
    enable_hi_sub: bool = True,
    max_blobs: int = 120,
) -> Tuple[np.ndarray, List[Dict[str, Any]], List[Tuple[float, float]]]:
    """Run 5x4 overlapping grid phaseCorrelate on high-pass Sobel edge maps and extract diff islands + 2x2 subcrops."""
    rh, rw = ref_crop_harm.shape[:2]
    ys_s, xs_s = np.where(scene_sil_mask)
    if len(xs_s) < 64:
        return np.zeros((rh, rw), dtype=bool), [], []

    sx0, sy0 = int(xs_s.min()), int(ys_s.min())
    sx1, sy1 = int(xs_s.max()) + 1, int(ys_s.max()) + 1
    w_s, h_s = sx1 - sx0, sy1 - sy0

    cell_w = max(32, int(math.ceil(w_s / max(1.0, 1.0 + (grid_cols - 1) * (1.0 - overlap_frac)))))
    cell_h = max(32, int(math.ceil(h_s / max(1.0, 1.0 + (grid_rows - 1) * (1.0 - overlap_frac)))))
    cell_w = min(cell_w, rw)
    cell_h = min(cell_h, rh)
    stride_x = max(1, int(round(cell_w * (1.0 - overlap_frac))))
    stride_y = max(1, int(round(cell_h * (1.0 - overlap_frac))))

    ref_gray = cv2.cvtColor(ref_crop_harm, cv2.COLOR_BGR2GRAY).astype(np.float32)
    can_gray = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ref_edge = cv2.magnitude(
        cv2.Sobel(ref_gray, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(ref_gray, cv2.CV_32F, 0, 1, ksize=3),
    )
    can_edge = cv2.magnitude(
        cv2.Sobel(can_gray, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(can_gray, cv2.CV_32F, 0, 1, ksize=3),
    )
    ref_lab = cv2.cvtColor(ref_crop_harm, cv2.COLOR_BGR2LAB).astype(np.float32)
    can_lab = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    min_de_global = np.full((rh, rw), 999.0, dtype=np.float32)
    covered_global = np.zeros((rh, rw), dtype=bool)
    hann_cache: Dict[Tuple[int, int], np.ndarray] = {}
    cell_shifts: List[Tuple[float, float]] = []

    for r_i in range(grid_rows):
        cy0 = min(max(0, sy1 - cell_h), sy0 + r_i * stride_y)
        cy1 = min(rh, cy0 + cell_h)
        for c_i in range(grid_cols):
            cx0 = min(max(0, sx1 - cell_w), sx0 + c_i * stride_x)
            cx1 = min(rw, cx0 + cell_w)
            cw, ch = cx1 - cx0, cy1 - cy0
            if cw < 16 or ch < 16:
                continue
            sil_c = scene_sil_mask[cy0:cy1, cx0:cx1]
            if int(sil_c.sum()) < 32:
                continue

            if (cw, ch) not in hann_cache:
                hann_cache[(cw, ch)] = cv2.createHanningWindow((cw, ch), cv2.CV_32F)
            hann = hann_cache[(cw, ch)]

            re_c = ref_edge[cy0:cy1, cx0:cx1] * sil_c.astype(np.float32)
            ce_c = can_edge[cy0:cy1, cx0:cx1] * sil_c.astype(np.float32)
            re_c = re_c - float(re_c.mean())
            ce_c = ce_c - float(ce_c.mean())

            dx, dy = 0.0, 0.0
            try:
                (raw_dx, raw_dy), resp = cv2.phaseCorrelate(ce_c, re_c, hann)
                if math.isfinite(raw_dx) and math.isfinite(raw_dy) and resp >= 0.03:
                    if abs(raw_dx) <= 8.0 and abs(raw_dy) <= 8.0:
                        dx = float(np.clip(raw_dx, -4.0, 4.0))
                        dy = float(np.clip(raw_dy, -4.0, 4.0))
            except cv2.error:
                dx, dy = 0.0, 0.0
            cell_shifts.append((dx, dy))

            # Warp padded canvas_lab cell by (dx, dy) so borders don't smear
            pad_b = 5
            px0, py0 = max(0, cx0 - pad_b), max(0, cy0 - pad_b)
            px1, py1 = min(rw, cx1 + pad_b), min(rh, cy1 + pad_b)
            M_shift = np.float32([[1.0, 0.0, dx - (cx0 - px0)], [0.0, 1.0, dy - (cy0 - py0)]])
            can_aligned_lab = cv2.warpAffine(
                can_lab[py0:py1, px0:px1],
                M_shift,
                (cw, ch),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )

            rl_c = ref_lab[cy0:cy1, cx0:cx1]
            dL = (rl_c[:, :, 0] - can_aligned_lab[:, :, 0]) / 2.55
            da = rl_c[:, :, 1] - can_aligned_lab[:, :, 1]
            db = rl_c[:, :, 2] - can_aligned_lab[:, :, 2]
            de_c = np.sqrt(dL * dL + da * da + db * db).astype(np.float32)

            min_de_global[cy0:cy1, cx0:cx1] = np.minimum(min_de_global[cy0:cy1, cx0:cx1], de_c)
            covered_global[cy0:cy1, cx0:cx1] = True

    raw_diff = covered_global & scene_sil_mask & (~exterior_unchanged_mask) & (min_de_global > de_thresh)
    if base_glare_mask is not None:
        raw_diff &= ~base_glare_mask

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    diff_u8 = cv2.morphologyEx(raw_diff.astype(np.uint8) * 255, cv2.MORPH_OPEN, k_open)
    diff_u8 = cv2.morphologyEx(diff_u8, cv2.MORPH_CLOSE, k_close)

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats((diff_u8 > 127).astype(np.uint8), connectivity=8)
    clean_diff_mask = np.zeros((rh, rw), dtype=bool)
    blobs: List[Dict[str, Any]] = []
    seen_boxes: set[Tuple[int, int, int, int]] = set()

    def _add_blob(
        bx0: int, by0: int, bx1: int, by1: int, mask_sub: np.ndarray, *, is_subcrop: bool, tier: int
    ) -> None:
        bw_i, bh_i = bx1 - bx0, by1 - by0
        if bw_i < 10 or bh_i < 10 or int(mask_sub.sum()) < min_blob_area:
            return
        q_key = (bx0 // 4, by0 // 4, bx1 // 4, by1 // 4)
        if q_key in seen_boxes:
            return
        seen_boxes.add(q_key)
        blobs.append(
            {
                "bbox": (bx0, by0, bx1, by1),
                "area": int(mask_sub.sum()),
                "mask": mask_sub,
                "is_cluster": max(bw_i, bh_i) >= split_cluster_side,
                "is_subcrop": is_subcrop,
                "_tier": tier,
            }
        )

    def _emit_subcrops_recursive(
        rx0: int, ry0: int, rx1: int, ry1: int, mask_sub: np.ndarray, depth: int = 0
    ) -> None:
        rw_s, rh_s = rx1 - rx0, ry1 - ry0
        if max(rw_s, rh_s) < split_cluster_side or depth >= 2:
            return
        sub_w = max(56, int(round(rw_s * 0.56)))
        sub_h = max(56, int(round(rh_s * 0.56)))
        xs_sub = [0, max(0, rw_s - sub_w)]
        ys_sub = [0, max(0, rh_s - sub_h)]
        for sy_off in ys_sub:
            for sx_off in xs_sub:
                sx_e = min(rw_s, sx_off + sub_w)
                sy_e = min(rh_s, sy_off + sub_h)
                sm = mask_sub[sy_off:sy_e, sx_off:sx_e]
                ys_m, xs_m = np.where(sm)
                if len(xs_m) < min_blob_area:
                    continue
                tx0 = rx0 + sx_off + int(xs_m.min())
                ty0 = ry0 + sy_off + int(ys_m.min())
                tx1 = rx0 + sx_off + int(xs_m.max()) + 1
                ty1 = ry0 + sy_off + int(ys_m.max()) + 1
                tight_m = mask_sub[ty0 - ry0 : ty1 - ry0, tx0 - rx0 : tx1 - rx0]
                _add_blob(tx0, ty0, tx1, ty1, tight_m, is_subcrop=True, tier=1 + depth)
                if max(tx1 - tx0, ty1 - ty0) >= 200:
                    _emit_subcrops_recursive(tx0, ty0, tx1, ty1, tight_m, depth + 1)

    for lbl in range(1, n_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_blob_area:
            continue
        bx0 = int(stats[lbl, cv2.CC_STAT_LEFT])
        by0 = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if bw < 8 or bh < 8:
            continue
        bx1, by1 = bx0 + bw, by0 + bh
        comp_sub = labels[by0:by1, bx0:bx1] == lbl
        clean_diff_mask[by0:by1, bx0:bx1] |= comp_sub
        # Tier 0: primary connected diff islands (never evicted by sub-fragments!)
        _add_blob(bx0, by0, bx1, by1, comp_sub, is_subcrop=False, tier=0)

        # For large merged clusters (max(bw, bh) >= 120 px):
        # 1) Emit recursive 2x2 overlapping sub-crops (Tier 1..2)
        # 2) On dense rooms (enable_hi_sub), also split high-contrast cores (dE > de_thresh + 7.5)
        if max(bw, bh) >= split_cluster_side:
            _emit_subcrops_recursive(bx0, by0, bx1, by1, comp_sub, depth=0)
            if enable_hi_sub:
                hi_sub = comp_sub & (min_de_global[by0:by1, bx0:bx1] > (de_thresh + 7.5))
                hi_u8 = cv2.morphologyEx(hi_sub.astype(np.uint8) * 255, cv2.MORPH_OPEN, k_open)
                nhi, hi_lbls, hi_st, _ = cv2.connectedComponentsWithStats((hi_u8 > 127).astype(np.uint8), connectivity=8)
                for h_lbl in range(1, nhi):
                    h_area = int(hi_st[h_lbl, cv2.CC_STAT_AREA])
                    if h_area < max(min_blob_area, 120):
                        continue
                    hx0 = int(hi_st[h_lbl, cv2.CC_STAT_LEFT])
                    hy0 = int(hi_st[h_lbl, cv2.CC_STAT_TOP])
                    hw = int(hi_st[h_lbl, cv2.CC_STAT_WIDTH])
                    hh = int(hi_st[h_lbl, cv2.CC_STAT_HEIGHT])
                    hm = hi_lbls[hy0 : hy0 + hh, hx0 : hx0 + hw] == h_lbl
                    _add_blob(bx0 + hx0, by0 + hy0, bx0 + hx0 + hw, by0 + hy0 + hh, hm, is_subcrop=False, tier=2)

    # Keep all Tier 0 raw islands + Tier 1 2x2 sub-crops first, then Tier 2 deeper splits / hi-sub cores
    blobs.sort(key=lambda d: (int(d["_tier"]), -d["area"]))
    if len(blobs) > max_blobs:
        blobs = blobs[:max_blobs]
    return clean_diff_mask, blobs, cell_shifts


def _score_inverse_blob_similarity(
    Q_blobs: np.ndarray,
    K_cuts: np.ndarray,
    blobs: Sequence[Dict[str, Any]],
    cutouts: Sequence[CutoutSticker],
    placed_ids: set[int],
    *,
    is_grid_sheet: bool,
    bounds_by_sheet: Dict[int, Tuple[float, float, float]],
    top_k: int = 5,
) -> List[List[Tuple[int, float, float]]]:
    """Run Q @ K.T matrix multiply and return Top-K scale-compatible unplaced cutouts per blob.

    Returns list per blob of `(idx_c, comb_sim, sc_fit)`.
    """
    if len(blobs) == 0 or len(cutouts) == 0:
        return [[] for _ in blobs]

    # Single GPU-speed BLAS matmul (< 1 ms)
    sim_mat = Q_blobs @ K_cuts.T  # (M, N)

    unplaced_mask = np.array([c.id not in placed_ids for c in cutouts], dtype=bool)
    cut_ws = np.array([float(c.rgba.shape[1]) for c in cutouts], dtype=np.float32)
    cut_hs = np.array([float(c.rgba.shape[0]) for c in cutouts], dtype=np.float32)
    cut_ars = np.log(np.maximum(0.1, cut_ws / np.maximum(1.0, cut_hs)))

    if not is_grid_sheet:
        sc_los = np.array([max(0.30, 0.78 * bounds_by_sheet[c.sheet_index][1]) for c in cutouts], dtype=np.float32)
        sc_his = np.array([min(1.80, 1.25 * bounds_by_sheet[c.sheet_index][2]) for c in cutouts], dtype=np.float32)
    else:
        sc_los = np.full(len(cutouts), 0.40, dtype=np.float32)
        sc_his = np.full(len(cutouts), 1.80, dtype=np.float32)

    results: List[List[Tuple[int, float, float]]] = []
    for m_i, b in enumerate(blobs):
        bx0, by0, bx1, by1 = b["bbox"]
        bw = float(max(1, bx1 - bx0))
        bh = float(max(1, by1 - by0))
        is_cluster = bool(b["is_cluster"])
        is_subcrop = bool(b["is_subcrop"])

        sc_fit_arr = np.sqrt((bw * bh) / np.maximum(1.0, cut_ws * cut_hs))
        # Scale compatibility gate:
        # Cutout cannot be much larger than blob at its minimum scale
        fits_inside = (cut_ws * sc_los <= bw * 1.95 + 24.0) & (cut_hs * sc_los <= bh * 1.95 + 24.0)
        if not is_cluster and not is_subcrop:
            # Isolated single-object blob shouldn't match a tiny speck 3x smaller than the blob
            not_tiny = (np.maximum(cut_ws, cut_hs) * sc_his * 2.35 + 20.0) >= max(bw, bh)
            valid = unplaced_mask & fits_inside & not_tiny
        else:
            valid = unplaced_mask & fits_inside

        if not valid.any():
            valid = unplaced_mask

        row = sim_mat[m_i].copy()
        if not is_cluster:
            b_ar = math.log(max(0.1, bw / bh))
            ar_bonus = 0.08 * np.exp(-0.5 * ((cut_ars - b_ar) / 0.48) ** 2)
            row = row + ar_bonus
        if not is_grid_sheet:
            # Soft scale consistency bonus relative to sheet scale s_sh
            s_sh_arr = np.array([bounds_by_sheet[c.sheet_index][0] for c in cutouts], dtype=np.float32)
            sc_ratio = np.abs(np.log(np.maximum(0.1, sc_fit_arr / np.maximum(0.1, s_sh_arr))))
            if not is_cluster:
                row = row + 0.06 * np.exp(-0.5 * (sc_ratio / 0.38) ** 2)

        row = np.where(valid, row, -99.0)
        order = np.argsort(row)[::-1][:top_k]
        top_list: List[Tuple[int, float, float]] = []
        for idx_c in order:
            v = float(row[idx_c])
            if v <= -50.0:
                break
            sc_clamped = float(np.clip(sc_fit_arr[idx_c], sc_los[idx_c], sc_his[idx_c]))
            top_list.append((int(idx_c), v, sc_clamped))
        results.append(top_list)
    return results


def _run_grid_diff_inverse_on_kit(cfg: Dict[str, Any], reg: ModelRegistry) -> Dict[str, Any]:
    """Run the Grid-Diff Inverse Lookup side-branch pipeline on one kit and measure timing + accuracy."""
    t_start = time.perf_counter()
    slug = cfg["slug"]
    kit_dir: Path = cfg["dir"]
    ref_path = _pick_existing(kit_dir, cfg["reference"])
    blank_path = _pick_existing(kit_dir, cfg["blank"])
    sheet_paths = [p for cands in cfg["sheets"] if (p := _pick_existing(kit_dir, cands)) is not None]
    assert ref_path is not None and blank_path is not None and len(sheet_paths) == len(cfg["sheets"])

    out_dir = ROOT / "data" / "bundles" / "exp_grid_diff" / slug
    out_dir.mkdir(parents=True, exist_ok=True)

    import kornia.feature as KF
    import torch

    mods = reg.load_neural_modules()
    device = mods["device"]
    dinov2 = mods["dinov2"]
    aliked = mods["aliked"]
    lightglue = mods["lightglue"]

    # --- Step A & B (100% identical to mainline) ---
    t_ab0 = time.perf_counter()
    ref_bgr_raw = _decode_image_with_exif(ref_path.read_bytes())
    blank_bgr_raw = _decode_image_with_exif(blank_path.read_bytes())
    ref_crop_raw, blank_crop_raw, blank_alpha_f, _ = _isolate_and_align_blank_card(
        ref_bgr_raw, blank_bgr_raw, mods
    )
    rh, rw = ref_crop_raw.shape[:2]

    l0_alpha_u8 = np.clip(np.round(blank_alpha_f * 255.0), 0, 255).astype(np.uint8)
    l0_cutout_raw = CutoutSticker(
        id=900001,
        rgba=np.dstack([cv2.cvtColor(blank_crop_raw, cv2.COLOR_BGR2RGB), l0_alpha_u8]),
        sheet_index=-1,
        sheet_bbox=(0, 0, rw, rh),
        area_px=int((l0_alpha_u8 > 0).sum()),
        has_white_border=True,
    )
    ref_crop_harm, l0_harm_list = harmonize_scene_lighting(ref_crop_raw, [l0_cutout_raw])
    l0_rgba = decontaminate_cutout_edges(l0_harm_list[0].rgba, erode_px=0.5)
    aligned_blank_harm = cv2.cvtColor(l0_rgba[:, :, :3], cv2.COLOR_RGB2BGR)
    aligned_blank_harm, exterior_unchanged_mask = _repair_blank_card_glare_and_exterior_mask(
        ref_crop_harm, aligned_blank_harm, blank_alpha_f
    )
    l0_rgba[:, :, :3] = cv2.cvtColor(aligned_blank_harm, cv2.COLOR_BGR2RGB)
    l0_cutout = CutoutSticker(
        id=900001,
        rgba=l0_rgba,
        sheet_index=-1,
        sheet_bbox=(0, 0, rw, rh),
        area_px=int((l0_rgba[:, :, 3] > 0).sum()),
        has_white_border=True,
    )

    canvas_base = np.full((rh, rw, 3), (240, 236, 226), dtype=np.uint8)
    l0_a3 = l0_rgba[:, :, 3:4].astype(np.float32) / 255.0
    canvas_base = np.clip(
        np.round(canvas_base.astype(np.float32) * (1.0 - l0_a3) + aligned_blank_harm.astype(np.float32) * l0_a3),
        0,
        255,
    ).astype(np.uint8)

    all_extracted_cutouts, _ = _extract_stickers_neural_with_probs(sheet_paths, mods)
    cutouts: List[CutoutSticker] = list(all_extracted_cutouts)
    n_cutouts = len(cutouts)
    sheet_diags = [math.hypot(c.rgba.shape[1], c.rgba.shape[0]) for c in cutouts]
    cv_diag = float(np.std(sheet_diags) / max(1.0, float(np.mean(sheet_diags))))
    is_grid_sheet = bool(n_cutouts >= 8 and cv_diag <= 0.34)
    t_step_ab = time.perf_counter() - t_ab0

    # --- Precompute Scene Masks & Fast Scale Prior ---
    t_c0_start = time.perf_counter()
    ref_lab = cv2.cvtColor(ref_crop_harm, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_gray = cv2.cvtColor(ref_crop_harm, cv2.COLOR_BGR2GRAY)
    ref_edge = _compute_normalized_edge_map(ref_crop_harm)
    shell_mask = blank_alpha_f >= 0.35
    scene_sil_mask = cv2.dilate((blank_alpha_f >= 0.30).astype(np.uint8) * 255, np.ones((11, 11), np.uint8)) > 0

    fg_diff_mask, occ_raw = _compute_fg_diff_mask(ref_crop_harm, aligned_blank_harm, blank_alpha_f)
    occ_map = cv2.GaussianBlur(occ_raw, (5, 5), 1.0)
    b_lab = cv2.cvtColor(aligned_blank_harm, cv2.COLOR_BGR2LAB).astype(np.float32)
    L_r_f, L_b_f = ref_lab[:, :, 0] / 2.55, b_lab[:, :, 0] / 2.55
    C_r_f = np.hypot(ref_lab[:, :, 1] - 128.0, ref_lab[:, :, 2] - 128.0)
    C_b_f = np.hypot(b_lab[:, :, 1] - 128.0, b_lab[:, :, 2] - 128.0)
    roof_glare_sup = (
        shell_mask
        & (L_b_f < 78.0)
        & (L_r_f < 64.0)
        & (C_r_f < 14.0)
        & (C_b_f < 16.0)
        & (((L_b_f - L_r_f > 5.0) & (occ_raw < 28.0)) | (occ_raw < 22.0))
    )
    roof_glare_sup = cv2.dilate(roof_glare_sup.astype(np.uint8) * 255, np.ones((3, 3), np.uint8)) > 0
    fg_diff_mask = fg_diff_mask & (~roof_glare_sup) & (~exterior_unchanged_mask)

    # Exclude exterior packaging inset graphics straddling outer shell rim
    outer_clear = ~(cv2.dilate(shell_mask.astype(np.uint8) * 255, np.ones((9, 9), np.uint8)) > 0)
    ref_ink_or_col = (L_r_f < 84.0) | (C_r_f > 14.0)
    n_ext, ext_lbls, ext_stats, _ = cv2.connectedComponentsWithStats(ref_ink_or_col.astype(np.uint8), connectivity=8)
    if n_ext > 1:
        dist_in_shell = cv2.distanceTransform(shell_mask.astype(np.uint8), cv2.DIST_L2, 5)
        inset_excl = np.zeros((rh, rw), dtype=bool)
        for elbl in range(1, n_ext):
            if int(ext_stats[elbl, cv2.CC_STAT_AREA]) < 600:
                continue
            em = ext_lbls == elbl
            if int((em & outer_clear).sum()) >= 400 and int((em & shell_mask).sum()) >= 60:
                inset_excl |= em & (dist_in_shell <= 52.0)
        if inset_excl.any():
            inset_excl = cv2.dilate(inset_excl.astype(np.uint8) * 255, np.ones((5, 5), np.uint8)) > 0
            fg_diff_mask = fg_diff_mask & (~inset_excl)
            scene_sil_mask = scene_sil_mask & (~(inset_excl & (dist_in_shell <= 48.0)))

    base_glare_mask = (shell_mask & (~fg_diff_mask) & (occ_raw > 8.0)) | roof_glare_sup | exterior_unchanged_mask

    cut_bgrs = [cv2.cvtColor(c.rgba[:, :, :3], cv2.COLOR_RGB2BGR) for c in cutouts]
    cut_alphas = [c.rgba[:, :, 3].astype(np.float32) / 255.0 for c in cutouts]
    cut_msks = [(c.rgba[:, :, 3] >= 128).astype(np.uint8) * 255 for c in cutouts]
    cut_edges = [_compute_normalized_edge_map(b) for b in cut_bgrs]
    area_rank_sorted = sorted(range(n_cutouts), key=lambda idx: -cutouts[idx].area_px)

    # Fast s_global estimation via top-24 ALIKED anchors (on physical sheets) or area prior
    anchor_scales_by_sheet: Dict[int, List[Tuple[float, float]]] = {}
    alg_poses_by_cutout: List[List[Tuple[np.ndarray, float, int]]] = [[] for _ in range(n_cutouts)]
    fg_kp_zone = cv2.dilate(fg_diff_mask.astype(np.uint8) * 255, np.ones((13, 13), np.uint8)) > 0
    with torch.inference_mode():
        ref_masked_bgr = np.where(shell_mask[:, :, None], ref_crop_harm, np.array([245, 240, 232], dtype=np.uint8))
        ref_rgb = cv2.cvtColor(ref_masked_bgr, cv2.COLOR_BGR2RGB)
        t_ref = torch.from_numpy(ref_rgb).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0
        f_ref_raw = aliked(t_ref)[0]
        kp_raw_np = f_ref_raw.keypoints.detach().cpu().numpy()
        fg_kp_idx = [
            i for i, (kx, ky) in enumerate(kp_raw_np)
            if fg_kp_zone[min(rh - 1, max(0, int(ky))), min(rw - 1, max(0, int(kx)))]
        ]
        f_ref_kp = f_ref_raw.keypoints[fg_kp_idx] if len(fg_kp_idx) >= 12 else f_ref_raw.keypoints
        f_ref_desc = f_ref_raw.descriptors[fg_kp_idx] if len(fg_kp_idx) >= 12 else f_ref_raw.descriptors
        lafs_ref = KF.laf_from_center_scale_ori(f_ref_kp[None]) if len(f_ref_kp) > 0 else None

    # Probe ALIKED anchors on up to 24 top cutouts per sheet (fast!)
    probe_idxs: List[int] = []
    by_sheet_cnt: Dict[int, int] = {}
    for idx_c in area_rank_sorted:
        si = cutouts[idx_c].sheet_index
        if by_sheet_cnt.get(si, 0) < 20:
            probe_idxs.append(idx_c)
            by_sheet_cnt[si] = by_sheet_cnt.get(si, 0) + 1

    for idx_c in probe_idxs:
        c = cutouts[idx_c]
        c_bgr = cut_bgrs[idx_c]
        c_af = cut_alphas[idx_c]
        c_msk = cut_msks[idx_c]
        sh, sw = c_bgr.shape[:2]
        pad_col = np.array([245, 240, 232], dtype=np.uint8)
        masked_c = np.where((c_msk >= 128)[:, :, None], c_bgr, pad_col)
        up_scale = min(2.5, 160.0 / float(max(1, min(sh, sw)))) if min(sh, sw) < 140 else 1.0
        cw_up, ch_up = max(32, int(round(sw * up_scale))), max(32, int(round(sh * up_scale)))
        c_in = cv2.resize(masked_c, (cw_up, ch_up), interpolation=cv2.INTER_LINEAR) if up_scale > 1.0 else masked_c
        with torch.inference_mode():
            t_c = torch.from_numpy(cv2.cvtColor(c_in, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0
            f_c = aliked(t_c)[0]
            hyps_alg: List[Tuple[np.ndarray, float, int]] = []
            if lafs_ref is not None and len(f_c.keypoints) >= 3 and len(f_ref_kp) >= 3:
                lafs_c = KF.laf_from_center_scale_ori(f_c.keypoints[None])
                _, idxs = lightglue(f_c.descriptors, f_ref_desc, lafs_c, lafs_ref)
                if len(idxs) >= 3:
                    pts_s = f_c.keypoints[idxs[:, 0]].detach().cpu().numpy().astype(np.float32) / float(up_scale)
                    pts_d = f_ref_kp[idxs[:, 1]].detach().cpu().numpy().astype(np.float32)
                    hyps_alg = _match_keypoints_to_poses_with_inliers(pts_s, pts_d, sw, sh, rw, rh, max_rot_deg=14.0)
        alg_poses_by_cutout[idx_c] = hyps_alg
        max_anc_sc = 1.65 if is_grid_sheet else 1.55
        for M_a, alg_sc, _ in hyps_alg:
            _, _, sc_est, rot_est = _extract_similarity_params(M_a, sw, sh)
            if not (0.35 <= sc_est <= max_anc_sc) or abs(rot_est) > 12.0:
                continue
            ev_a = _eval_composite_pose(
                c_bgr, c_af, M_a, canvas_base, ref_crop_harm, scene_sil_mask, fg_diff_mask,
                trim_frac=0.65, cut_edge=cut_edges[idx_c], ref_edge=ref_edge,
                exterior_unchanged_mask=exterior_unchanged_mask,
            )
            if ev_a is None:
                continue
            if ev_a["inside_frac"] >= 0.78 and ev_a["exterior_overlap"] <= 0.28 and ev_a["delta_sim"] > 0.004 and ev_a["hurt_frac"] < 0.30:
                w_area = math.sqrt(max(32.0, float(c.area_px))) if is_grid_sheet else 1.0
                conf_a = float(0.6 * alg_sc + 0.4 * ev_a["trimmed_sim"]) * w_area
                if alg_sc >= 0.42 or ev_a["trimmed_sim"] >= 0.62:
                    anchor_scales_by_sheet.setdefault(c.sheet_index, []).append((conf_a, sc_est))

    s_global, bounds_by_sheet = _estimate_global_scale(
        anchor_scales_by_sheet, cutouts, int(fg_diff_mask.sum()), is_grid_sheet=is_grid_sheet
    )

    # Encode ALL N candidate cutouts ONCE in a single GPU batch (< 0.5s!)
    t_enc_c0 = time.perf_counter()
    cut_crops_and_masks = [(cut_bgrs[i], cut_msks[i] >= 128) for i in range(n_cutouts)]
    K_cuts = _encode_dinov2_lab_batch(dinov2, device, cut_crops_and_masks, batch_size=64)
    t_encode_cutouts = time.perf_counter() - t_enc_c0

    # --- Live Canvas State ---
    canvas = canvas_base.copy()
    placed: Dict[int, Dict[str, Any]] = {}
    explained_mask = np.zeros((rh, rw), dtype=bool)
    placed_occ_mask = np.zeros((rh, rw), dtype=bool)
    under_items: List[int] = []
    over_items: List[int] = []
    fg_over_rgb = np.zeros((rh, rw, 3), dtype=np.float32)
    fg_over_alpha = np.zeros((rh, rw), dtype=np.float32)
    under_base_cache: Dict[Tuple[int, ...], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    above_buf_cache: Dict[Tuple[int, ...], Tuple[np.ndarray, np.ndarray]] = {}

    def _get_under_eval_buffers(cand_area_px: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not under_items:
            return canvas_base, fg_over_rgb, fg_over_alpha
        below_ids = tuple(pid for pid in under_items if cutouts[placed[pid]["idx_c"]].area_px > cand_area_px * 1.15)
        above_under_ids = tuple(pid for pid in under_items if pid not in below_ids)
        if not above_under_ids and below_ids in under_base_cache:
            return under_base_cache[below_ids][0], fg_over_rgb, fg_over_alpha
        if below_ids not in under_base_cache:
            l_below = canvas_base.copy()
            for pid in below_ids:
                info_u = placed[pid]
                _composite_rgba_onto_bgr(l_below, cutouts[info_u["idx_c"]].rgba, info_u["M"])
            under_base_cache[below_ids] = (l_below, fg_over_rgb, fg_over_alpha)
        l_below = under_base_cache[below_ids][0]
        if not above_under_ids:
            return l_below, fg_over_rgb, fg_over_alpha
        if above_under_ids not in above_buf_cache:
            f_rgb = np.zeros((rh, rw, 3), dtype=np.float32)
            f_alp = np.zeros((rh, rw), dtype=np.float32)
            dummy = np.zeros((rh, rw, 3), dtype=np.uint8)
            for pid in (*above_under_ids, *over_items):
                info_a = placed[pid]
                _composite_into_buffers(dummy, f_rgb, f_alp, cutouts[info_a["idx_c"]].rgba, info_a["M"])
            above_buf_cache[above_under_ids] = (f_rgb, f_alp)
        f_rgb, f_alp = above_buf_cache[above_under_ids]
        return l_below, f_rgb, f_alp

    def _rebuild_canvas_and_buffers() -> None:
        canvas[:] = canvas_base
        fg_over_rgb.fill(0.0)
        fg_over_alpha.fill(0.0)
        for pid in under_items:
            info_u = placed[pid]
            _composite_rgba_onto_bgr(canvas, cutouts[info_u["idx_c"]].rgba, info_u["M"])
        for pid in over_items:
            info_o = placed[pid]
            _composite_into_buffers(canvas, fg_over_rgb, fg_over_alpha, cutouts[info_o["idx_c"]].rgba, info_o["M"])
        under_base_cache.clear()
        above_buf_cache.clear()

    def _commit_placed(
        c_obj: CutoutSticker,
        idx_cut: int,
        ev_chosen: Dict[str, Any],
        wm_chosen: np.ndarray,
        r_idx: int,
    ) -> None:
        M_best = ev_chosen["M"]
        sh_c, sw_c = c_obj.rgba.shape[:2]
        cx, cy, scale_val, rot_deg = _extract_similarity_params(M_best, sw_c, sh_c)
        mode = str(ev_chosen.get("mode", "over"))
        placed[c_obj.id] = {
            "idx_c": idx_cut,
            "M": M_best,
            "cx": cx,
            "cy": cy,
            "scale": scale_val,
            "rot_deg": rot_deg,
            "score": ev_chosen["score"],
            "round": r_idx,
            "mode": mode,
        }
        np.logical_or(explained_mask, wm_chosen, out=explained_mask)
        np.logical_or(placed_occ_mask, wm_chosen, out=placed_occ_mask)
        if mode == "under":
            ins_idx = 0
            for ui, u_id in enumerate(under_items):
                if c_obj.area_px < cutouts[placed[u_id]["idx_c"]].area_px * 0.90:
                    ins_idx = ui + 1
            under_items.insert(ins_idx, c_obj.id)
            _rebuild_canvas_and_buffers()
        else:
            over_items.append(c_obj.id)
            _composite_into_buffers(canvas, fg_over_rgb, fg_over_alpha, c_obj.rgba, M_best)
            under_base_cache.clear()
            above_buf_cache.clear()

    def _q_obj(ev: Dict[str, Any]) -> float:
        return (
            ev["delta_sim"]
            + 0.35 * ev["mask_delta_sim"]
            + 0.25 * ev["improve_frac"]
            - 0.30 * ev["hurt_frac"]
            + 0.15 * ev["trimmed_sim"]
            + 0.15 * max(0.0, ev.get("edge_ncc", 0.0))
            - 1.50 * max(0.0, ev.get("exterior_overlap", 0.0) - 0.28)
        )

    round_metrics: List[Dict[str, Any]] = []
    ssim0, de0 = _compute_lab_ssim_metrics(canvas, ref_crop_harm, shell_mask)
    round_metrics.append({
        "round": 0, "new_placed": 0, "placed_count": 0,
        "matched_total": f"0/{n_cutouts}", "global_ssim": round(ssim0, 4), "mean_lab_de": round(de0, 2),
    })

    pass_timings: Dict[str, float] = {}
    pass_stats: List[Dict[str, Any]] = []

    # --- 2 Inverse Passes ---
    for inv_pass in (1, 2):
        t_p0 = time.perf_counter()
        if len(placed) >= n_cutouts:
            break

        clean_diff, blobs, cell_shifts = _grid_diff_edge_align_and_blobs(
            ref_crop_harm,
            canvas,
            scene_sil_mask,
            exterior_unchanged_mask,
            base_glare_mask=base_glare_mask,
            grid_rows=5,
            grid_cols=4,
            overlap_frac=0.20,
            de_thresh=10.0 if inv_pass == 1 else 9.0,
            min_blob_area=64,
            split_cluster_side=120,
            enable_hi_sub=not is_grid_sheet,
            max_blobs=110,
        )
        if not blobs:
            pass_timings[f"pass_{inv_pass}"] = round(time.perf_counter() - t_p0, 3)
            break

        # Build masked blob crops and batch encode on GPU
        blob_crops_and_masks: List[Tuple[np.ndarray, np.ndarray]] = []
        for b in blobs:
            bx0, by0, bx1, by1 = b["bbox"]
            # Slightly dilate foreground mask inside blob crop so ink outlines aren't clipped
            bm_dil = cv2.dilate(b["mask"].astype(np.uint8) * 255, np.ones((5, 5), np.uint8)) > 0
            blob_crops_and_masks.append((ref_crop_harm[by0:by1, bx0:bx1], bm_dil))

        t_q0 = time.perf_counter()
        Q_blobs = _encode_dinov2_lab_batch(dinov2, device, blob_crops_and_masks, batch_size=64)
        t_q_enc = time.perf_counter() - t_q0

        t_mat0 = time.perf_counter()
        top5_per_blob = _score_inverse_blob_similarity(
            Q_blobs,
            K_cuts,
            blobs,
            cutouts,
            set(placed.keys()),
            is_grid_sheet=is_grid_sheet,
            bounds_by_sheet=bounds_by_sheet,
            top_k=5,
        )
        t_matmul = time.perf_counter() - t_mat0

        # Verify ONLY Top-5 cutouts directly inside each diff blob's exact ROI
        res_mask_inv, _ = _compute_residual_mask(canvas, ref_lab, ref_gray, scene_sil_mask, base_glare_mask, inv_pass)
        res_mask_inv &= ~exterior_unchanged_mask
        # Combine grid clean diff and residual mask so Pass 1/2 ROI scoring sees crisp diff regions
        active_res_mask = res_mask_inv | clean_diff

        winner_cands: List[Tuple[float, int, Dict[str, Any]]] = []
        for b_i, b in enumerate(blobs):
            top5 = top5_per_blob[b_i]
            if not top5:
                continue
            bx0, by0, bx1, by1 = b["bbox"]
            bw_b, bh_b = bx1 - bx0, by1 - by0
            bcx, bcy = bx0 + bw_b * 0.5, by0 + bh_b * 0.5
            is_cluster = bool(b["is_cluster"])

            # Pre-score Top-5 cutouts inside blob ROI first; ONLY refine Top-2 passing pre-score!
            pre_scored: List[Tuple[float, float, float, float, float, float, float, int, int, int, int, int]] = []
            for idx_c, inv_sim, sc_fit in top5:
                c = cutouts[idx_c]
                if c.id in placed:
                    continue
                c_bgr = cut_bgrs[idx_c]
                c_af = cut_alphas[idx_c]
                c_msk = cut_msks[idx_c]
                c_edge = cut_edges[idx_c]
                sh, sw = c_bgr.shape[:2]

                s_sh, _, _ = bounds_by_sheet[c.sheet_index]
                if not is_grid_sheet:
                    sc_lo = max(0.30, 0.78 * s_sh)
                    sc_hi = min(1.75, 1.18 * s_sh)
                else:
                    sc_lo = 0.40
                    sc_hi = 1.80

                sc_cands = [float(np.clip(sc_fit, sc_lo, sc_hi))]
                if not is_grid_sheet and abs(sc_cands[0] - s_sh) > 0.08:
                    sc_cands.append(float(np.clip(s_sh, sc_lo, sc_hi)))
                if is_cluster or b["is_subcrop"]:
                    for mult in (0.80, 1.22):
                        sc_m = float(np.clip(sc_fit * mult, sc_lo, sc_hi))
                        if all(abs(sc_m - s0) > 0.07 for s0 in sc_cands):
                            sc_cands.append(sc_m)

                pad_max = max(18, int(round(0.32 * max(bw_b, bh_b))))
                rx0 = max(0, bx0 - pad_max)
                ry0 = max(0, by0 - pad_max)
                rx1 = min(rw, bx1 + pad_max)
                ry1 = min(rh, by1 + pad_max)
                sub_ref = ref_crop_harm[ry0:ry1, rx0:rx1]
                roi_w, roi_h = rx1 - rx0, ry1 - ry0

                seeds: List[Tuple[float, float, float, float, float]] = []
                for sc_t in sc_cands:
                    nw_t, nh_t = sw * sc_t, sh * sc_t
                    if nw_t <= bw_b * 1.45 + 16 and nh_t <= bh_b * 1.45 + 16:
                        seeds.append((0.55, bcx, bcy, sc_t, 0.0))

                for M_a, alg_sc, _ in alg_poses_by_cutout[idx_c]:
                    acx, acy, asc, arot = _extract_similarity_params(M_a, sw, sh)
                    if rx0 <= acx <= rx1 and ry0 <= acy <= ry1 and sc_lo <= asc <= sc_hi and abs(arot) <= 14.0:
                        seeds.append((0.85 + 0.35 * alg_sc, acx, acy, asc, arot))

                # Fast direct-centroid check on isolated blobs before calling matchTemplate
                allow_under_c = bool(c.area_px >= 900 and placed)
                l0_u, f_rgb_u, f_alp_u = _get_under_eval_buffers(c.area_px) if allow_under_c else (None, None, None)

                skip_tm = False
                if not is_cluster and not b["is_subcrop"] and seeds:
                    scx0, scy0, ssc0, srot0 = seeds[0][1], seeds[0][2], seeds[0][3], seeds[0][4]
                    M_fast = _build_similarity_matrix(sw, sh, scx0, scy0, ssc0, srot0)
                    ev_fast = _eval_composite_pose(
                        c_bgr, c_af, M_fast, canvas, ref_crop_harm, scene_sil_mask, active_res_mask,
                        trim_frac=0.62, allow_under=allow_under_c, l0_bgr=l0_u,
                        fg_pre_rgb=f_rgb_u, fg_pre_alpha=f_alp_u, area_px=c.area_px,
                        cut_edge=c_edge, ref_edge=ref_edge, exterior_unchanged_mask=exterior_unchanged_mask,
                    )
                    if ev_fast is not None and ev_fast["trimmed_sim"] >= 0.62 and ev_fast["delta_sim"] >= 0.004:
                        pre_scored.append((_q_obj(ev_fast), scx0, scy0, ssc0, srot0, sc_lo, sc_hi, idx_c, rx0, ry0, rx1, ry1))
                        skip_tm = True

                if not skip_tm:
                    ds_roi = min(1.0, 260.0 / float(max(1, max(roi_w, roi_h))))
                    sub_ref_ds = (
                        cv2.resize(sub_ref, (max(16, int(round(roi_w * ds_roi))), max(16, int(round(roi_h * ds_roi)))), interpolation=cv2.INTER_AREA)
                        if ds_roi < 0.999
                        else sub_ref
                    )
                    ds_rx = sub_ref_ds.shape[1] / float(max(1, roi_w))
                    ds_ry = sub_ref_ds.shape[0] / float(max(1, roi_h))
                    rots_try = (0.0,) if (inv_pass == 1 or b_i >= 36) else (-6.0, 0.0, 6.0)

                    for sc_t in sc_cands:
                        s_ds = sc_t * 0.5 * (ds_rx + ds_ry)
                        for rot_t in rots_try:
                            rad = math.radians(abs(rot_t))
                            rot_w = max(8, int(math.ceil((sw * math.cos(rad) + sh * math.sin(rad)) * s_ds)))
                            rot_h = max(8, int(math.ceil((sw * math.sin(rad) + sh * math.cos(rad)) * s_ds)))
                            M_r = cv2.getRotationMatrix2D((sw / 2.0, sh / 2.0), -rot_t, s_ds)
                            M_r[0, 2] += rot_w / 2.0 - sw / 2.0
                            M_r[1, 2] += rot_h / 2.0 - sh / 2.0
                            tm_full = cv2.warpAffine(c_msk, M_r, (rot_w, rot_h), flags=cv2.INTER_NEAREST)
                            ys_t, xs_t = np.where(tm_full > 128)
                            if len(xs_t) < 12:
                                continue
                            mx0, my0 = int(xs_t.min()), int(ys_t.min())
                            mx1, my1 = int(xs_t.max()) + 1, int(ys_t.max()) + 1
                            bw_t, bh_t = mx1 - mx0, my1 - my0
                            if bw_t < 5 or bh_t < 5 or bw_t >= sub_ref_ds.shape[1] - 1 or bh_t >= sub_ref_ds.shape[0] - 1:
                                continue
                            tb = cv2.warpAffine(c_bgr, M_r, (rot_w, rot_h), flags=cv2.INTER_LINEAR)[my0:my1, mx0:mx1]
                            tm = tm_full[my0:my1, mx0:mx1]
                            off_x = rot_w / 2.0 - mx0
                            off_y = rot_h / 2.0 - my0
                            res_t = cv2.matchTemplate(sub_ref_ds, tb, cv2.TM_CCOEFF_NORMED, mask=tm)
                            res_t = np.where(np.isfinite(res_t) & (res_t >= -1.001) & (res_t <= 1.001), res_t, -1.0)
                            _, mv_t, _, ml_t = cv2.minMaxLoc(res_t)
                            if mv_t > 0.16:
                                seeds.append((
                                    float(mv_t) + 0.30,
                                    rx0 + (ml_t[0] + off_x) / ds_rx,
                                    ry0 + (ml_t[1] + off_y) / ds_ry,
                                    sc_t,
                                    rot_t,
                                ))

                    if not seeds:
                        continue

                    seeds.sort(key=lambda s: -s[0])
                    uniq_s: List[Tuple[float, float, float, float, float]] = []
                    for s_t in seeds:
                        if any(math.hypot(s_t[1] - u[1], s_t[2] - u[2]) < 14.0 and abs(s_t[3] - u[3]) < 0.12 for u in uniq_s):
                            continue
                        uniq_s.append(s_t)
                        if len(uniq_s) >= 3:
                            break

                    best_seed = None
                    best_seed_q = -99.0
                    best_trim = 0.0
                    for _, scx, scy, ssc, srot in uniq_s:
                        M_0 = _build_similarity_matrix(sw, sh, scx, scy, ssc, srot)
                        ev0 = _eval_composite_pose(
                            c_bgr, c_af, M_0, canvas, ref_crop_harm, scene_sil_mask, active_res_mask,
                            trim_frac=0.62, allow_under=allow_under_c, l0_bgr=l0_u,
                            fg_pre_rgb=f_rgb_u, fg_pre_alpha=f_alp_u, area_px=c.area_px,
                            cut_edge=c_edge, ref_edge=ref_edge, exterior_unchanged_mask=exterior_unchanged_mask,
                        )
                        if ev0 is None or ev0["exterior_overlap"] > 0.28:
                            continue
                        q0 = _q_obj(ev0)
                        if q0 > best_seed_q:
                            best_seed_q = q0
                            best_trim = float(ev0["trimmed_sim"])
                            best_seed = (scx, scy, ssc, srot)

                    if best_seed is not None and best_trim >= 0.34:
                        pre_scored.append((best_seed_q, best_seed[0], best_seed[1], best_seed[2], best_seed[3], sc_lo, sc_hi, idx_c, rx0, ry0, rx1, ry1))

            if not pre_scored:
                continue
            pre_scored.sort(key=lambda t: -t[0])
            n_ref_blob = 3 if is_cluster else 2
            cand_evs: List[Tuple[float, float, float, int, Dict[str, Any]]] = []
            for _, scx, scy, ssc, srot, sc_lo, sc_hi, idx_c, rx0, ry0, rx1, ry1 in pre_scored[:n_ref_blob]:
                c = cutouts[idx_c]
                c_bgr, c_af, c_edge = cut_bgrs[idx_c], cut_alphas[idx_c], cut_edges[idx_c]
                sh, sw = c_bgr.shape[:2]
                allow_under_c = bool(c.area_px >= 900 and placed)
                l0_u, f_rgb_u, f_alp_u = _get_under_eval_buffers(c.area_px) if allow_under_c else (None, None, None)
                ev_r = _refine_pose_on_canvas(
                    c_bgr, c_af, scx, scy, ssc, srot,
                    sc_lo, sc_hi, 14.0, canvas, ref_crop_harm, scene_sil_mask, active_res_mask,
                    trim_frac=0.62, allow_under=allow_under_c, l0_bgr=l0_u,
                    fg_pre_rgb=f_rgb_u, fg_pre_alpha=f_alp_u, area_px=c.area_px,
                    cut_edge=c_edge, ref_edge=ref_edge, exterior_unchanged_mask=exterior_unchanged_mask,
                )
                if ev_r is None:
                    continue
                rcx, rcy, _, _ = _extract_similarity_params(ev_r["M"], sw, sh)
                if not (rx0 <= rcx <= rx1 and ry0 <= rcy <= ry1):
                    continue
                cand_evs.append((_q_obj(ev_r), rcx, rcy, idx_c, ev_r))

            if not cand_evs:
                continue

            cand_evs.sort(key=lambda x: -x[0])
            # Compute Peak-Margin among Top-5 cutouts competing for the SAME spatial region (< 28 px)
            for q_top, cx_top, cy_top, idx_c, ev_top in cand_evs:
                competing = [
                    x[0] for x in cand_evs
                    if x[3] != idx_c and math.hypot(x[1] - cx_top, x[2] - cy_top) < 28.0
                ]
                peak_margin = (q_top - competing[0]) if competing else 0.25

                hurt_key = "hurt_frac_strict" if is_grid_sheet else "hurt_frac"
                min_trim = 0.50 if inv_pass == 1 else 0.45
                min_margin = 0.04 if inv_pass == 1 else 0.025
                if (
                    peak_margin >= min_margin
                    and ev_top["exterior_overlap"] <= 0.28
                    and ev_top["inside_frac"] >= 0.78
                    and ev_top["delta_sim"] >= 0.0020
                    and ev_top["mask_delta_sim"] >= 0.015
                    and ev_top["mean_de_drop"] >= (0.8 if not is_grid_sheet else 1.4)
                    and ev_top["mask_l_ncc"] >= (0.08 if not is_grid_sheet else 0.14)
                    and ev_top["improve_frac"] >= 0.36
                    and ev_top["improve_frac"] >= ev_top[hurt_key] + 0.10
                    and ev_top["trimmed_sim"] >= min_trim
                    and ev_top[hurt_key] <= (0.28 if not is_grid_sheet else 0.25)
                    and (ev_top["edge_ncc"] >= 0.05 or ev_top["trimmed_sim"] >= 0.60)
                ):
                    pri = (
                        ev_top["delta_sim"] * math.sqrt(max(32.0, float(cutouts[idx_c].area_px)))
                        + 1.8 * ev_top["mask_delta_sim"]
                        + ev_top["trimmed_sim"]
                        + 0.15 * max(0.0, ev_top.get("edge_ncc", 0.0))
                        - ev_top[hurt_key]
                    )
                    ev_top["peak_margin"] = peak_margin
                    winner_cands.append((pri, idx_c, ev_top))
                    if not is_cluster:
                        break

        # Commit deterministic winners greedily on live canvas
        winner_cands.sort(key=lambda t: -t[0])
        new_placed = 0
        for _, idx_c, ev_cand in winner_cands:
            c = cutouts[idx_c]
            if c.id in placed:
                continue
            allow_under_live = bool(c.area_px >= 900 and placed)
            l0_u_l, f_rgb_u_l, f_alp_u_l = _get_under_eval_buffers(c.area_px) if allow_under_live else (None, None, None)
            ev_live = _eval_composite_pose(
                cut_bgrs[idx_c], cut_alphas[idx_c], ev_cand["M"], canvas, ref_crop_harm,
                scene_sil_mask, active_res_mask, trim_frac=0.62, allow_under=allow_under_live,
                l0_bgr=l0_u_l, fg_pre_rgb=f_rgb_u_l, fg_pre_alpha=f_alp_u_l, area_px=c.area_px,
                cut_edge=cut_edges[idx_c], ref_edge=ref_edge, exterior_unchanged_mask=exterior_unchanged_mask,
            )
            if ev_live is None:
                continue
            hurt_key = "hurt_frac_strict" if is_grid_sheet else "hurt_frac"
            if not (
                ev_live["exterior_overlap"] <= 0.28
                and ev_live["inside_frac"] >= 0.78
                and ev_live["delta_sim"] >= 0.0020
                and ev_live["mask_delta_sim"] >= 0.015
                and ev_live["mean_de_drop"] >= (0.8 if not is_grid_sheet else 1.4)
                and ev_live["mask_l_ncc"] >= (0.08 if not is_grid_sheet else 0.14)
                and ev_live["improve_frac"] >= 0.36
                and ev_live["improve_frac"] >= ev_live[hurt_key] + 0.10
                and ev_live["trimmed_sim"] >= (0.50 if inv_pass == 1 else 0.45)
                and ev_live[hurt_key] <= (0.28 if not is_grid_sheet else 0.25)
            ):
                continue
            export_ok, _, wm_exp = _check_export_mask_gate(c.rgba[:, :, 3], ev_live["M"], scene_sil_mask)
            if not export_ok or float(exterior_unchanged_mask[wm_exp].mean()) > 0.28:
                continue
            fg_cov_l = float(fg_diff_mask[wm_exp].mean()) if wm_exp.any() else 0.0
            if fg_cov_l < (0.26 if not is_grid_sheet else 0.32):
                continue
            _commit_placed(c, idx_c, ev_live, wm_exp, inv_pass)
            new_placed += 1

        ssim_p, de_p = _compute_lab_ssim_metrics(canvas, ref_crop_harm, shell_mask)
        t_p_tot = time.perf_counter() - t_p0
        pass_timings[f"pass_{inv_pass}"] = round(t_p_tot, 3)
        pass_stats.append({
            "pass": inv_pass,
            "num_blobs": len(blobs),
            "q_encode_sec": round(t_q_enc, 3),
            "matmul_ms": round(t_matmul * 1000.0, 2),
            "new_placed": new_placed,
            "placed_total": len(placed),
        })
        round_metrics.append({
            "round": f"Inv{inv_pass}", "new_placed": new_placed, "placed_count": len(placed),
            "matched_total": f"{len(placed)}/{n_cutouts}", "global_ssim": round(ssim_p, 4), "mean_lab_de": round(de_p, 2),
        })

    # --- Route ONLY remaining unplaced items into 1-shot DeepSeek C2 + boxed zoomed search ---
    t_c2_0 = time.perf_counter()
    deepseek_active = is_deepseek_assist_enabled()
    assist_res = DeepSeekDioramaAssistResult(enabled=deepseek_active, used_fallback=True)
    assist_posts_made = 0
    if deepseek_active and len(placed) < n_cutouts:
        cutout_by_id_raw = {c.id: c for c in cutouts}
        anchored_items_c2: List[dict] = []
        for pid_a, pinfo_a in placed.items():
            pc_a = cutout_by_id_raw[pid_a]
            sh_a, sw_a = pc_a.rgba.shape[:2]
            corners_a = np.array([[0.0, 0.0, 1.0], [sw_a, 0.0, 1.0], [sw_a, sh_a, 1.0], [0.0, sh_a, 1.0]], dtype=np.float64)
            dst_a = (pinfo_a["M"] @ corners_a.T).T
            anchored_items_c2.append({
                "id": pid_a, "cx": pinfo_a["cx"], "cy": pinfo_a["cy"],
                "bbox": [
                    max(0, int(math.floor(dst_a[:, 0].min()))),
                    max(0, int(math.floor(dst_a[:, 1].min()))),
                    min(rw, int(math.ceil(dst_a[:, 0].max()))),
                    min(rh, int(math.ceil(dst_a[:, 1].max()))),
                ],
            })
        uncertain_cutouts_c2 = [cutouts[i] for i in area_rank_sorted if cutouts[i].id not in placed]
        assist_res = run_deepseek_diorama_assist_sync(
            ref_crop_harm=ref_crop_harm,
            exterior_unchanged_mask=exterior_unchanged_mask,
            anchored_items=anchored_items_c2,
            uncertain_cutouts=uncertain_cutouts_c2,
            cutout_by_id=cutout_by_id_raw,
            scene_title_hint=cfg["title"],
        )
        assist_posts_made = assist_res.posts_made

        suspect_set = {sid_s for sid_s in assist_res.suspect_anchor_ids if sid_s in placed}
        if suspect_set:
            for sid_rm in suspect_set:
                placed.pop(sid_rm, None)
            under_items[:] = [pid for pid in under_items if pid not in suspect_set]
            over_items[:] = [pid for pid in over_items if pid not in suspect_set]
            _rebuild_canvas_and_buffers()
            explained_mask.fill(False)
            placed_occ_mask.fill(False)
            for pinfo_rem in placed.values():
                _, _, wm_rem = _check_export_mask_gate(
                    cutouts[pinfo_rem["idx_c"]].rgba[:, :, 3], pinfo_rem["M"], scene_sil_mask
                )
                np.logical_or(explained_mask, wm_rem, out=explained_mask)
                np.logical_or(placed_occ_mask, wm_rem, out=placed_occ_mask)

        c2_new_placed = 0
        c2_candidates = [
            i for i in area_rank_sorted
            if cutouts[i].id not in placed
            and cutouts[i].id in assist_res.uncertain
            and len(assist_res.uncertain[cutouts[i].id].cells) > 0
        ]
        if c2_candidates:
            res_mask_c2, _ = _compute_residual_mask(canvas, ref_lab, ref_gray, scene_sil_mask, base_glare_mask, 3)
            res_mask_c2 &= ~exterior_unchanged_mask

            for idx_c in c2_candidates:
                c = cutouts[idx_c]
                u_item = assist_res.uncertain[c.id]
                roi_box = cells_to_bbox(u_item.cells, rw, rh, expand_frac=0.22)
                if roi_box is None:
                    continue
                bx0, by0, bx1, by1 = roi_box
                bw_roi, bh_roi = bx1 - bx0, by1 - by0
                roi_rect_mask = np.zeros((rh, rw), dtype=bool)
                roi_rect_mask[by0:by1, bx0:bx1] = True
                roi_sil_mask = scene_sil_mask & roi_rect_mask
                if not (roi_sil_mask & (~exterior_unchanged_mask)).any():
                    continue

                c_bgr, c_af, c_msk, c_edge = cut_bgrs[idx_c], cut_alphas[idx_c], cut_msks[idx_c], cut_edges[idx_c]
                sh, sw = c_bgr.shape[:2]
                s_sh, _, sc_hi_s = bounds_by_sheet[c.sheet_index]
                if not is_grid_sheet:
                    c_lo, c_hi = max(0.30, 0.80 * s_sh), sc_hi_s
                else:
                    c_lo, c_hi = 0.34, 1.80
                c2_scales = [float(v) for v in np.linspace(c_lo, c_hi, 5)]
                c2_trim = float(np.clip(u_item.vis_tol, 0.25, 0.70))

                c2_seeds: List[Tuple[float, float, float, float, float]] = []
                ds_box = min(1.0, 400.0 / float(max(1, max(bw_roi, bh_roi))))
                ref_box = ref_crop_harm[by0:by1, bx0:bx1]
                ref_box_ds = (
                    cv2.resize(ref_box, (max(24, int(round(bw_roi * ds_box))), max(24, int(round(bh_roi * ds_box)))), interpolation=cv2.INTER_AREA)
                    if ds_box < 0.999 else ref_box
                )
                ds_bx = ref_box_ds.shape[1] / float(max(1, bw_roi))
                ds_by = ref_box_ds.shape[0] / float(max(1, bh_roi))
                sil_box_ds = cv2.resize(
                    (roi_sil_mask[by0:by1, bx0:bx1] & (~exterior_unchanged_mask[by0:by1, bx0:bx1])).astype(np.float32),
                    (ref_box_ds.shape[1], ref_box_ds.shape[0]), interpolation=cv2.INTER_AREA,
                )
                fg_box_ds = cv2.resize(
                    (fg_diff_mask[by0:by1, bx0:bx1] & (~exterior_unchanged_mask[by0:by1, bx0:bx1])).astype(np.float32),
                    (ref_box_ds.shape[1], ref_box_ds.shape[0]), interpolation=cv2.INTER_AREA,
                )
                for sc_ncc in c2_scales:
                    s_ds = sc_ncc * 0.5 * (ds_bx + ds_by)
                    for rot_n in (-6.0, 0.0, 6.0):
                        rad = math.radians(abs(rot_n))
                        rot_w = max(8, int(math.ceil((sw * math.cos(rad) + sh * math.sin(rad)) * s_ds)))
                        rot_h = max(8, int(math.ceil((sw * math.sin(rad) + sh * math.cos(rad)) * s_ds)))
                        M_r = cv2.getRotationMatrix2D((sw / 2.0, sh / 2.0), -rot_n, s_ds)
                        M_r[0, 2] += rot_w / 2.0 - sw / 2.0
                        M_r[1, 2] += rot_h / 2.0 - sh / 2.0
                        tm_full = cv2.warpAffine(c_msk, M_r, (rot_w, rot_h), flags=cv2.INTER_NEAREST)
                        ys_t, xs_t = np.where(tm_full > 128)
                        if len(xs_t) < 12:
                            continue
                        mx0, my0 = int(xs_t.min()), int(ys_t.min())
                        mx1, my1 = int(xs_t.max()) + 1, int(ys_t.max()) + 1
                        bw_t, bh_t = mx1 - mx0, my1 - my0
                        if bw_t < 5 or bh_t < 5 or bw_t >= ref_box_ds.shape[1] - 1 or bh_t >= ref_box_ds.shape[0] - 1:
                            continue
                        tb = cv2.warpAffine(c_bgr, M_r, (rot_w, rot_h), flags=cv2.INTER_LINEAR)[my0:my1, mx0:mx1]
                        tm = tm_full[my0:my1, mx0:mx1]
                        off_x = rot_w / 2.0 - mx0
                        off_y = rot_h / 2.0 - my0
                        res_map_t = cv2.matchTemplate(ref_box_ds, tb, cv2.TM_CCOEFF_NORMED, mask=tm)
                        res_map_t = np.where(np.isfinite(res_map_t) & (res_map_t >= -1.001) & (res_map_t <= 1.001), res_map_t, -1.0)
                        oh_r, ow_r = res_map_t.shape
                        sil_bx = cv2.boxFilter(sil_box_ds, -1, (bw_t, bh_t), normalize=True)[bh_t // 2 : bh_t // 2 + oh_r, bw_t // 2 : bw_t // 2 + ow_r][:oh_r, :ow_r]
                        fg_bx = cv2.boxFilter(fg_box_ds, -1, (bw_t, bh_t), normalize=True)[bh_t // 2 : bh_t // 2 + oh_r, bw_t // 2 : bw_t // 2 + ow_r][:oh_r, :ow_r]
                        gated_t = np.where((sil_bx >= 0.55) & (fg_bx >= 0.14), res_map_t + 0.18 * fg_bx - 0.003 * abs(rot_n), -2.0)
                        r_supp = max(5, int(min(bw_t, bh_t) * 0.45))
                        for _ in range(2):
                            _, max_v, _, max_l = cv2.minMaxLoc(gated_t)
                            if max_v <= 0.14:
                                break
                            c2_seeds.append((float(max_v) + 0.25, bx0 + (max_l[0] + off_x) / ds_bx, by0 + (max_l[1] + off_y) / ds_by, sc_ncc, rot_n))
                            gated_t[max(0, max_l[1] - r_supp) : min(oh_r, max_l[1] + r_supp + 1), max(0, max_l[0] - r_supp) : min(ow_r, max_l[0] + r_supp + 1)] = -2.0

                if c.area_px >= 800:
                    occ_hits = _occlusion_trimmed_patch_search(
                        c_bgr, c_msk, ref_box,
                        fg_diff_mask[by0:by1, bx0:bx1] & (~exterior_unchanged_mask[by0:by1, bx0:bx1]),
                        res_mask_c2[by0:by1, bx0:bx1],
                        roi_sil_mask[by0:by1, bx0:bx1] & (~exterior_unchanged_mask[by0:by1, bx0:bx1]),
                        placed_occ_mask[by0:by1, bx0:bx1],
                        c2_scales[::2], (0.0,), device=device, top_k=4,
                    )
                    for mv_o, cx_o, cy_o, sc_o, rot_o in occ_hits:
                        c2_seeds.append((0.70 + mv_o, bx0 + cx_o, by0 + cy_o, sc_o, rot_o))

                if not c2_seeds:
                    continue
                c2_seeds.sort(key=lambda x: -x[0])
                uniq_c2: List[Tuple[float, float, float, float, float]] = []
                for s_t in c2_seeds:
                    if any(math.hypot(s_t[1] - u[1], s_t[2] - u[2]) < 18.0 and abs(s_t[3] - u[3]) <= 0.14 for u in uniq_c2):
                        continue
                    uniq_c2.append(s_t)
                    if len(uniq_c2) >= 10:
                        break

                allow_under_c2 = bool(c.area_px >= 500 and placed)
                l0_c2, f_rgb_c2, f_alp_c2 = _get_under_eval_buffers(c.area_px) if allow_under_c2 else (None, None, None)
                scored_c2: List[Tuple[float, float, float, float, float]] = []
                for _, scx, scy, ssc, srot in uniq_c2:
                    M_0_c2 = _build_similarity_matrix(sw, sh, scx, scy, ssc, srot)
                    ev0 = _eval_composite_pose(
                        c_bgr, c_af, M_0_c2, canvas, ref_crop_harm, roi_sil_mask, res_mask_c2,
                        trim_frac=c2_trim, allow_under=allow_under_c2, l0_bgr=l0_c2,
                        fg_pre_rgb=f_rgb_c2, fg_pre_alpha=f_alp_c2, area_px=c.area_px,
                        cut_edge=c_edge, ref_edge=ref_edge, exterior_unchanged_mask=exterior_unchanged_mask,
                    )
                    if ev0 is None or ev0["exterior_overlap"] > 0.28:
                        continue
                    wm_0_c2 = cv2.warpAffine(c_msk, M_0_c2, (rw, rh), flags=cv2.INTER_NEAREST) >= 128
                    fg_0_c2 = float(fg_diff_mask[wm_0_c2].mean()) if wm_0_c2.any() else 0.0
                    if fg_0_c2 < 0.18:
                        continue
                    scored_c2.append((_q_obj(ev0) + 0.08 * min(1.0, float(ev0["r_cov"])) + 0.06 * min(1.0, fg_0_c2), scx, scy, ssc, srot))
                scored_c2.sort(key=lambda x: -x[0])

                best_c2_ev = None
                best_c2_wm: Optional[np.ndarray] = None
                best_c2_obj = -99.0
                for _, scx, scy, ssc, srot in scored_c2[:2]:
                    ev_r = _refine_pose_on_canvas(
                        c_bgr, c_af, scx, scy, ssc, srot, c_lo, c_hi, 12.0, canvas, ref_crop_harm,
                        roi_sil_mask, res_mask_c2, trim_frac=c2_trim, allow_under=allow_under_c2,
                        l0_bgr=l0_c2, fg_pre_rgb=f_rgb_c2, fg_pre_alpha=f_alp_c2, area_px=c.area_px,
                        cut_edge=c_edge, ref_edge=ref_edge, exterior_unchanged_mask=exterior_unchanged_mask,
                    )
                    if ev_r is None:
                        continue
                    rcx_e, rcy_e, _, _ = _extract_similarity_params(ev_r["M"], sw, sh)
                    if not (bx0 <= rcx_e <= bx1 and by0 <= rcy_e <= by1):
                        continue
                    ev_live = _eval_composite_pose(
                        c_bgr, c_af, ev_r["M"], canvas, ref_crop_harm, roi_sil_mask, res_mask_c2,
                        trim_frac=c2_trim, allow_under=allow_under_c2, l0_bgr=l0_c2,
                        fg_pre_rgb=f_rgb_c2, fg_pre_alpha=f_alp_c2, area_px=c.area_px,
                        cut_edge=c_edge, ref_edge=ref_edge, exterior_unchanged_mask=exterior_unchanged_mask,
                    )
                    if ev_live is None or ev_live["exterior_overlap"] > 0.28:
                        continue
                    export_ok, _, wm_exp = _check_export_mask_gate(c.rgba[:, :, 3], ev_live["M"], scene_sil_mask)
                    if not export_ok or float(exterior_unchanged_mask[wm_exp].mean()) > 0.28:
                        continue
                    fg_live_c2 = float(fg_diff_mask[wm_exp].mean()) if wm_exp.any() else 0.0
                    if fg_live_c2 < 0.20:
                        continue
                    mode_l = ev_live.get("mode", "over")
                    under_ok = (
                        mode_l == "under" and ev_live["trimmed_sim"] >= 0.46
                        and (ev_live["edge_ncc"] >= 0.16 or ev_live["improve_frac"] >= 0.28)
                        and ev_live["hurt_frac"] <= 0.30
                    )
                    over_ok = (
                        ev_live["delta_sim"] >= 0.0008
                        and (mode_l != "over" or (ev_live["hurt_frac"] <= 0.36 and ev_live["trimmed_sim"] >= 0.36 and ev_live["mask_l_ncc"] >= -0.05))
                    )
                    if not (over_ok or under_ok):
                        continue
                    obj_v = _q_obj(ev_live) + 0.08 * min(1.0, float(ev_live["r_cov"])) + 0.06 * min(1.0, fg_live_c2)
                    if obj_v > best_c2_obj:
                        best_c2_obj = obj_v
                        best_c2_ev = ev_live
                        best_c2_wm = wm_exp

                if best_c2_ev is not None and best_c2_wm is not None:
                    _commit_placed(c, idx_c, best_c2_ev, best_c2_wm, 25)
                    c2_new_placed += 1
                    if best_c2_ev.get("mode", "over") == "over":
                        res_mask_c2 &= ~best_c2_wm

        ssim_c2, de_c2 = _compute_lab_ssim_metrics(canvas, ref_crop_harm, shell_mask)
        round_metrics.append({
            "round": "C2", "deepseek_posts": assist_posts_made, "new_placed": c2_new_placed,
            "placed_count": len(placed), "matched_total": f"{len(placed)}/{n_cutouts}",
            "global_ssim": round(ssim_c2, 4), "mean_lab_de": round(de_c2, 2),
        })
    t_c2_tot = time.perf_counter() - t_c2_0

    # --- Step D & E: Depth, Overlap MFAS, Harmonization, Diagnostics ---
    t_de0 = time.perf_counter()
    depth_raw_norm, depth_combined = _compute_neural_depth_map(
        mods, ref_crop_harm, aligned_blank_harm, blank_alpha_f, occ_map
    )
    above_occ_by_id: Dict[int, np.ndarray] = {}
    acc_above = np.zeros((rh, rw), dtype=bool)
    for pid in reversed([*under_items, *over_items]):
        above_occ_by_id[pid] = acc_above.copy()
        info_p = placed[pid]
        w_p = cv2.warpAffine(cutouts[info_p["idx_c"]].rgba[:, :, 3], info_p["M"], (rw, rh), flags=cv2.INTER_LINEAR)
        acc_above |= w_p >= 128

    registered: List[RegisteredCrop] = []
    crop_alphas_by_id: Dict[int, np.ndarray] = {}
    accepted_cutouts: List[CutoutSticker] = []
    exterior_fp_count = 0
    area_ratios: List[float] = []
    depth_meds: List[float] = []

    for c in cutouts:
        if c.id not in placed:
            continue
        info = placed[c.id]
        M = info["M"]
        export_ok, w_alpha_u8, w_msk = _check_export_mask_gate(c.rgba[:, :, 3], M, scene_sil_mask)
        if not export_ok:
            continue
        ext_ov = float(exterior_unchanged_mask[w_msk].mean()) if w_msk.any() else 0.0
        if ext_ov > 0.28:
            exterior_fp_count += 1
        ys, xs = np.where(w_msk)
        if len(xs) == 0:
            continue
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        w_bgr = cv2.warpAffine(cut_bgrs[info["idx_c"]], M, (rw, rh), flags=cv2.INTER_LINEAR)
        crop_bgr = w_bgr[y0:y1, x0:x1].copy()
        crop_mask = np.where(w_msk[y0:y1, x0:x1], np.uint8(255), np.uint8(0))
        crop_alpha_f = (w_alpha_u8[y0:y1, x0:x1].astype(np.float32) / 255.0).copy()
        fg_sub = crop_mask > 0
        above_sub = above_occ_by_id.get(c.id)
        if above_sub is not None and info.get("mode") == "under":
            vis_d_sub = fg_sub & (~above_sub[y0:y1, x0:x1])
            d_vals = depth_combined[y0:y1, x0:x1][vis_d_sub] if int(vis_d_sub.sum()) >= 24 else depth_combined[y0:y1, x0:x1][fg_sub]
        else:
            d_vals = depth_combined[y0:y1, x0:x1][fg_sub]
        depth_med = float(np.median(d_vals))
        area_ratio = float(fg_sub.sum()) / float(max(1, rw * rh))

        accepted_cutouts.append(c)
        crop_alphas_by_id[c.id] = crop_alpha_f
        area_ratios.append(area_ratio)
        depth_meds.append(depth_med)
        registered.append(
            RegisteredCrop(
                id=c.id, cutout=c, cx=round(info["cx"], 2), cy=round(info["cy"], 2),
                scale=round(info["scale"], 4), rotation_deg=round(info["rot_deg"], 2),
                ref_bbox=(x0, y0, x1, y1), match_score=round(float(np.clip(info["score"], 0.0, 1.0)), 4),
                scale_anomaly=False, depth_median=round(depth_med, 4),
                crop_bgr=crop_bgr, crop_mask=crop_mask,
            )
        )

    log_areas = [math.log(max(a, 1e-5)) for a in area_ratios]
    la_min = min(log_areas) if log_areas else -5.0
    la_max = max(log_areas) if log_areas else -1.0
    la_span = max(1e-4, la_max - la_min)
    stickers_meta: List[dict] = []
    for idx_r, r_item in enumerate(registered):
        size_fg_prior = float(np.clip((la_max - log_areas[idx_r]) / la_span, 0.0, 1.0))
        story_depth_proxy = float(np.clip(0.60 * depth_meds[idx_r] + 0.40 * size_fg_prior, 0.0, 1.0))
        if placed.get(r_item.id, {}).get("mode") == "under":
            story_depth_proxy = min(story_depth_proxy, 0.35)
        stickers_meta.append({
            "id": r_item.id, "name": f"贴纸#{r_item.id}",
            "cx_norm": round(r_item.cx / float(max(1, rw)), 4),
            "cy_norm": round(r_item.cy / float(max(1, rh)), 4),
            "bottom_y_norm": round(story_depth_proxy, 4),
            "area_ratio": round(area_ratios[idx_r], 5),
            "depth_median": round(depth_meds[idx_r], 4),
            "scale_anomaly": False,
        })

    overlap_edges: List[dict] = []
    for i in range(len(registered)):
        ri = registered[i]
        ai = crop_alphas_by_id[ri.id]
        for j in range(i + 1, len(registered)):
            rj = registered[j]
            aj = crop_alphas_by_id[rj.id]
            cmp_res = _compare_overlap_order_roi(
                ri.crop_bgr, ai, ri.ref_bbox, rj.crop_bgr, aj, rj.ref_bbox, canvas_base, ref_crop_harm
            )
            if cmp_res is None:
                continue
            win_i, _, _, overlap_px, conf = cmp_res
            overlap_edges.append({
                "pair": [ri.id, rj.id], "winner": ri.id if win_i else rj.id,
                "conf": round(float(conf), 4), "overlap_px": overlap_px,
            })

    layering = solve_layers_fallback(stickers_meta, overlap_edges, scene_title=cfg["title"], num_layers=4) if stickers_meta else None
    layer_stickers = list(layering.stickers) if layering else []
    mfas_broken_edges = list(layering.mfas_broken_edges) if layering else []
    mfas_broken = len(mfas_broken_edges)

    placed_order_rank = {pid: idx_p for idx_p, pid in enumerate([*under_items, *over_items])}
    ds_meta_by_id: Dict[int, Any] = {}
    for sid_m, a_meta in assist_res.anchored.items():
        ds_meta_by_id[sid_m] = a_meta
    for sid_m, u_meta in assist_res.uncertain.items():
        ds_meta_by_id.setdefault(sid_m, u_meta)

    sorted_ro = sorted(layer_stickers, key=lambda s: (0 if placed.get(s.id, {}).get("mode") == "under" else 1, placed_order_rank.get(s.id, s.render_order)))
    n_stk = max(1, len(layer_stickers))
    quantile_layer = {}
    for rk, s in enumerate(sorted(layer_stickers, key=lambda x: (x.layer_id, x.render_order))):
        fr = rk / float(max(1, n_stk - 1))
        quantile_layer[s.id] = 1 if fr < 0.24 else (2 if fr < 0.54 else (3 if fr < 0.80 else 4))

    fused_decisions = [
        ValidatedStickerDecision(
            id=s.id,
            name=ds_meta_by_id[s.id].name if s.id in ds_meta_by_id else f"贴纸#{s.id}",
            layer_id=max(1, min(4, int(ds_meta_by_id[s.id].layer_id))) if s.id in ds_meta_by_id else quantile_layer[s.id],
            render_order=rk,
            material_sfx=ds_meta_by_id[s.id].sfx if s.id in ds_meta_by_id else MaterialSFX.PAPER,
            idle_anim=ds_meta_by_id[s.id].anim if s.id in ds_meta_by_id else IdleAnim.NONE,
            needs_review=s.needs_review,
        )
        for rk, s in enumerate(sorted_ro)
    ]
    layers_1to4 = [
        ValidatedLayerMeta(layer_id=lid, name=lname, highlight_hex=lhex, z_base=float(lid))
        for lid, lname, lhex in FIVE_LAYER_DEFS if lid >= 1
    ]
    guard_overlap_edges = _filter_mfas_broken_overlap_edges(overlap_edges, mfas_broken_edges)
    _, checked_stickers, _, _ = (
        apply_anti_hallucination_guard(fused_decisions, layers_1to4, guard_overlap_edges, conf_threshold=0.45)
        if fused_decisions
        else (None, [], None, None)
    )
    final_sorted = sorted(checked_stickers, key=lambda s: (max(1, min(4, s.layer_id)), s.render_order))
    sticker_layer_by_id = {s.id: max(1, min(4, s.layer_id)) for s in final_sorted}

    reg_by_id = {r.id: r for r in registered}
    accepted_cutouts_harm = _apply_reference_guided_harmonization(accepted_cutouts, registered, ref_crop_harm)
    cutout_by_id = {c.id: c for c in accepted_cutouts_harm}
    prog_canvas = canvas_base.copy()
    for lid in (1, 2, 3, 4):
        for s in final_sorted:
            if sticker_layer_by_id[s.id] != lid:
                continue
            r_item = reg_by_id[s.id]
            cut = cutout_by_id[s.id]
            M_c = _build_similarity_matrix(cut.rgba.shape[1], cut.rgba.shape[0], r_item.cx, r_item.cy, r_item.scale, r_item.rotation_deg)
            _composite_rgba_onto_bgr(prog_canvas, cut.rgba, M_c)
    final_ssim, final_de = _compute_lab_ssim_metrics(prog_canvas, ref_crop_harm, shell_mask)

    final_ro_by_id = {s.id: idx_s + 1 for idx_s, s in enumerate(final_sorted)}
    diag_cutouts_all = [cutout_by_id.get(c.id, c) for c in all_extracted_cutouts]
    _save_diagnostics(
        out_dir / "diagnostics",
        cutouts=diag_cutouts_all,
        ref_crop_bgr=ref_crop_harm,
        depth_norm=depth_combined,
        registered=registered,
        layer_by_id=sticker_layer_by_id,
        render_order_by_id=final_ro_by_id,
        layer0_cutout=l0_cutout,
        fg_diff_mask=fg_diff_mask,
        total_extracted=n_cutouts,
        global_ssim=final_ssim,
    )
    t_de_tot = time.perf_counter() - t_de0
    total_sec = time.perf_counter() - t_start

    return {
        "slug": slug,
        "canvas": [rw, rh],
        "is_grid_sheet": is_grid_sheet,
        "extracted_stickers": n_cutouts,
        "matched_stickers": len(registered),
        "global_ssim": round(final_ssim, 4),
        "mean_lab_de": round(final_de, 2),
        "exterior_fp": exterior_fp_count,
        "deepseek_posts": assist_posts_made,
        "mfas_broken": mfas_broken,
        "elapsed_sec": round(total_sec, 2),
        "timings_sec": {
            "step_ab": round(t_step_ab, 2),
            "encode_cutouts": round(t_encode_cutouts, 3),
            "inv_passes": pass_timings,
            "deepseek_c2": round(t_c2_tot, 2),
            "step_de": round(t_de_tot, 2),
        },
        "inv_pass_stats": pass_stats,
        "round_metrics": round_metrics,
        "diag_reconstructed_path": str(out_dir / "diagnostics" / "diag_reconstructed_on_blank.jpg"),
    }


def main() -> None:
    summary_path = ROOT / "data" / "bundles" / "neural_run_summary.json"
    baseline_rows = json.loads(summary_path.read_text(encoding="utf-8"))
    baseline_by_slug = {row["slug"]: row for row in baseline_rows}

    ModelRegistry.reset_for_tests()
    reg = ModelRegistry(engine_mode=CVEngineMode.GPU, license_mode=LicenseMode.NONPROFIT)

    results: List[Dict[str, Any]] = []
    try:
        for cfg in EXPERIMENT_KITS:
            res = _run_grid_diff_inverse_on_kit(cfg, reg)
            base = baseline_by_slug.get(cfg["slug"], {})
            comp = {
                "slug": cfg["slug"],
                "mainline_v5": {
                    "elapsed_sec": base.get("elapsed_sec"),
                    "matched_stickers": base.get("matched_stickers"),
                    "extracted_stickers": base.get("extracted_stickers"),
                    "global_ssim": base.get("global_ssim"),
                    "mean_lab_de": base.get("mean_lab_de"),
                    "exterior_fp": 0,
                    "mfas_broken": base.get("mfas_broken"),
                },
                "grid_diff_inverse": res,
                "delta": {
                    "speedup_x": round(float(base["elapsed_sec"]) / max(0.01, float(res["elapsed_sec"])), 2) if base else None,
                    "time_saved_sec": round(float(base["elapsed_sec"]) - float(res["elapsed_sec"]), 2) if base else None,
                    "matched_diff": int(res["matched_stickers"]) - int(base.get("matched_stickers", 0)),
                    "ssim_diff": round(float(res["global_ssim"]) - float(base.get("global_ssim", 0.0)), 4),
                    "de_diff": round(float(res["mean_lab_de"]) - float(base.get("mean_lab_de", 0.0)), 2),
                },
            }
            results.append(comp)
            print(
                f"[{cfg['slug']}] Mainline={base.get('matched_stickers')}/{base.get('extracted_stickers')} "
                f"SSIM={base.get('global_ssim')} dE={base.get('mean_lab_de')} t={base.get('elapsed_sec')}s | "
                f"GridDiff={res['matched_stickers']}/{res['extracted_stickers']} "
                f"SSIM={res['global_ssim']} dE={res['mean_lab_de']} extFP={res['exterior_fp']} "
                f"posts={res['deepseek_posts']} t={res['elapsed_sec']}s "
                f"| timings={res['timings_sec']} | passes={res['inv_pass_stats']}"
            )
    finally:
        reg.unload_all()
        ModelRegistry.reset_for_tests()
        gc.collect()

    out_path = ROOT / "data" / "bundles" / "exp_grid_diff_comparison.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved head-to-head comparison to {out_path}")


if __name__ == "__main__":
    main()
