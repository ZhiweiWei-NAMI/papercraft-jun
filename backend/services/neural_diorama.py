# ============================================================================
# PaperCraft Diorama · WJ (AI-Evolved Original Project / 基于 AI 演化的原创项目)
# 欢迎个人学习、技术交流与研究使用；未经授权请勿用于商业用途。详见 NOTICE.md。
# ============================================================================
"""Modular Neural Vision Diorama Pipeline Facade.

Implementation is organized into focused submodules under `backend.services.diorama`:
  - `common`: Shared constants, `NeuralDioramaMetrics`, `NeuralDioramaResult`, NMS helper
  - `models`: GPU model wrappers (BiRefNet, ALIKED+LightGlue, DINOv2, Depth Anything V2)
  - `sheet_cutout`: Blank card isolation, glare repair, and neural sticker cutout extraction
  - `inverse_diff`: Foreground diff, Lab/SSIM metrics, residual blobs, and inverse retrieval
  - `compositing`: Alpha compositing, occlusion-trimmed patch search, pose refinement, harmonization
  - `assembly`: Seed gatherers, `_LiveCanvas`, C0.5 inverse pass, DeepSeek C2 pass, split-retry
  - `orchestrator`: End-to-end `run_neural_diorama_pipeline`
"""

from __future__ import annotations

from backend.services.diorama.assembly import (
    _LiveCanvas,
    _aliked_seeds_in_bounds,
    _gather_blob_ncc_seeds,
    _gather_dino_seeds,
    _gather_masked_ncc_seeds,
    _passes_accept_gate,
    _pose_priority,
    _q_obj,
    _refine_and_pick_best_pose,
    _run_deepseek_c2_pass,
    _run_split_retry_pass,
    _run_stage_c05_inverse_pass,
    _warp_fg_cov,
)
from backend.services.diorama.common import (
    NeuralDioramaMetrics,
    NeuralDioramaResult,
    _IMAGENET_MEAN,
    _IMAGENET_STD,
    _PAPER_PAD_BGR,
    _ROUND_CFGS,
    _is_fast_mode,
    _nms_seeds,
)
from backend.services.diorama.compositing import (
    _apply_reference_guided_harmonization,
    _compare_overlap_order_roi,
    _composite_into_buffers,
    _composite_rgba_onto_bgr,
    _eval_composite_pose,
    _infer_material_and_anim,
    _masked_ncc,
    _occlusion_trimmed_patch_search,
    _precompute_occ_search_ref,
    _refine_pose_on_canvas,
    _save_diagnostics,
    _save_jpeg_under_500kb,
)
from backend.services.diorama.inverse_diff import (
    _build_roi_sim_cache,
    _check_export_mask_gate,
    _compute_fg_diff_mask,
    _compute_lab_fg_hist,
    _compute_lab_ssim_metrics,
    _compute_local_sim,
    _compute_local_sim_maps,
    _compute_normalized_edge_map,
    _compute_residual_mask,
    _encode_dinov2_lab_batch,
    _estimate_global_scale,
    _extract_residual_blobs,
    _filter_mfas_broken_overlap_edges,
    _grid_diff_edge_align_and_blobs,
    _letterbox_masked_crop,
    _score_inverse_blob_similarity,
    _sheet_scale_range,
    _should_early_break_round,
    _ssim_7x7,
)
from backend.services.diorama.models import (
    _aliked_lightglue_match,
    _compute_dinov2_conv_kernels,
    _compute_neural_depth_map,
    _extract_dinov2_patch_map,
    _match_keypoints_to_poses_with_inliers,
    _run_birefnet_single,
    _run_birefnet_tiled,
)
from backend.services.diorama.orchestrator import run_neural_diorama_pipeline
from backend.services.diorama.sheet_cutout import (
    _compute_specular_bridge_mask,
    _deskew_sheet_border,
    _deskew_sheet_border_with_transform,
    _extract_stickers_neural_with_probs,
    _is_divider_or_glare_artifact,
    _isolate_and_align_blank_card,
    _punch_out_pet_hollow_shadows,
    _repair_blank_card_glare_and_exterior_mask,
    _shift_scan_half_lab,
    _split_unplaced_cutout_candidates,
    _split_weak_neck_component,
    _valid_ink_seeds,
)

__all__ = [
    "NeuralDioramaMetrics",
    "NeuralDioramaResult",
    "run_neural_diorama_pipeline",
]
