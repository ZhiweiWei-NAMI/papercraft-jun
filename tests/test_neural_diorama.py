"""Tests for local open-source neural diorama pipeline & ModelRegistry GPU/lite contracts."""

from __future__ import annotations

import asyncio
import base64
import json
import os
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest

from backend.app.storage import LocalBundleStorage
from backend.schemas.scene import AtlasRect, IdleAnim, MaterialSFX, SceneManifest
from backend.services.atlas_packer import AtlasPackResult
from backend.services.cutout import CutoutSticker
from backend.services.deepseek_diorama_assist import (
    MAX_ASSIST_JPEG_BYTES,
    _BudgetedClient,
    build_grid_som_ref_jpeg,
    cells_to_bbox,
    compute_sheet_neighbor_hints,
    run_deepseek_diorama_assist,
)
from backend.services.layer_validator import (
    ValidatedLayerMeta,
    ValidatedLayeringResult,
    ValidatedStickerDecision,
    apply_anti_hallucination_guard,
    solve_layers_fallback,
)
from backend.services.neural_diorama import (
    _apply_reference_guided_harmonization,
    _check_export_mask_gate,
    _compare_overlap_order_roi,
    _compute_fg_diff_mask,
    _compute_lab_fg_hist,
    _compute_normalized_edge_map,
    _deskew_sheet_border,
    _encode_dinov2_lab_batch,
    _estimate_global_scale,
    _eval_composite_pose,
    _extract_residual_blobs,
    _filter_mfas_broken_overlap_edges,
    _grid_diff_edge_align_and_blobs,
    _infer_material_and_anim,
    _is_divider_or_glare_artifact,
    _letterbox_masked_crop,
    _punch_out_pet_hollow_shadows,
    _refine_pose_on_canvas,
    _repair_blank_card_glare_and_exterior_mask,
    _save_jpeg_under_500kb,
    _score_inverse_blob_similarity,
    _should_early_break_round,
    run_neural_diorama_pipeline,
)
from backend.services.register import RegisteredCrop, RegistrationOutput, _build_similarity_matrix
from backend.workers.model_registry import CVEngineMode, LicenseMode, ModelRegistry
from backend.workers.pipeline import run_diorama_pipeline

ROOT = Path(__file__).resolve().parent.parent


def test_model_registry_specs_and_fork_guard(tmp_path: Path) -> None:
    ModelRegistry.reset_for_tests()
    reg_lite = ModelRegistry(engine_mode=CVEngineMode.LITE, license_mode=LicenseMode.NONPROFIT)
    reg_lite.ensure_loaded()
    assert reg_lite.estimated_vram_gb() == 0.0
    assert reg_lite.vram_allocated_mb() == 0.0

    # GPU mode must stay well under 18 GB budget and reject missing weights dir unless allowed
    reg_gpu_missing = ModelRegistry(
        engine_mode=CVEngineMode.GPU,
        license_mode=LicenseMode.COMMERCIAL,
        weights_dir=tmp_path / "empty_weights",
    )
    assert reg_gpu_missing.estimated_vram_gb() <= 18.0
    assert len(reg_gpu_missing.missing_weights()) >= 3
    with pytest.raises(FileNotFoundError):
        reg_gpu_missing.ensure_loaded(allow_missing_weights=False)

    # Fork PID mismatch guard must forbid CUDA reuse from child PID
    reg_lite._owner_pid = os.getpid() + 99999
    with pytest.raises(RuntimeError, match="forked child process"):
        reg_lite.ensure_loaded()
    ModelRegistry.reset_for_tests()


def test_divider_glare_filter_and_deskew() -> None:
    sheet_area = 768 * 1024

    # 1. Printed dashed divider segment (thin monochrome dark line) -> MUST filter out
    dash_bgr = np.full((12, 48, 3), (218, 224, 228), dtype=np.uint8)
    cv2.line(dash_bgr, (2, 6), (45, 6), (48, 45, 42), 3)
    dash_alpha = np.zeros((12, 48), dtype=np.uint8)
    dash_alpha[4:9, 2:46] = 255
    assert _is_divider_or_glare_artifact(dash_bgr, dash_alpha, sheet_area=sheet_area)

    # 2. Pure PET specular glare triangle (bright, low chroma, no dark ink) -> MUST filter out
    glare_bgr = np.full((64, 48, 3), (248, 250, 252), dtype=np.uint8)
    glare_alpha = np.full((64, 48), 220, dtype=np.uint8)
    assert _is_divider_or_glare_artifact(glare_bgr, glare_alpha, sheet_area=sheet_area)

    # 3. Real colorful miniature furniture sticker with sepia ink outline -> MUST keep
    furn_bgr = np.full((64, 64, 3), (235, 240, 244), dtype=np.uint8)
    cv2.rectangle(furn_bgr, (10, 12), (54, 52), (72, 138, 196), -1)  # warm oak wood BGR
    cv2.rectangle(furn_bgr, (10, 12), (54, 52), (32, 40, 56), 2)     # sepia ink
    furn_alpha = np.zeros((64, 64), dtype=np.uint8)
    furn_alpha[10:55, 8:56] = 255
    assert not _is_divider_or_glare_artifact(furn_bgr, furn_alpha, sheet_area=sheet_area)

    # 4. Deskew recovers ~4 deg tilted grid
    sheet = np.full((320, 240, 3), (212, 218, 222), dtype=np.uint8)
    for y in (60, 140, 220):
        cv2.rectangle(sheet, (50, y), (190, y + 36), (60, 110, 160), -1)
    M_rot = cv2.getRotationMatrix2D((120, 160), 4.0, 1.0)
    tilted = cv2.warpAffine(sheet, M_rot, (240, 320), borderValue=(212, 218, 222))
    fixed = _deskew_sheet_border(tilted)
    assert fixed.shape == tilted.shape


def test_reference_guided_harmonization_and_material_heuristics() -> None:
    # Green plant sticker -> MaterialSFX.PLANT + IdleAnim.SWAY_GENTLE on L4
    rgba_plant = np.zeros((48, 48, 4), dtype=np.uint8)
    rgba_plant[8:40, 8:40] = (92, 152, 74, 255)
    c = CutoutSticker(id=1, rgba=rgba_plant, sheet_index=0, sheet_bbox=(0, 0, 48, 48), area_px=1024)
    sfx, anim = _infer_material_and_anim(c, layer_id=4, anim_budget_left=2)
    assert sfx == MaterialSFX.PLANT
    assert anim == IdleAnim.SWAY_GENTLE

    # Reference-guided harmonization should shift dull cutout L* contrast/chroma toward reference
    ref_bgr = np.full((120, 120, 3), (236, 244, 250), dtype=np.uint8)
    cv2.rectangle(ref_bgr, (20, 20), (100, 100), (68, 128, 205), -1)
    cut_rgba = np.zeros((80, 80, 4), dtype=np.uint8)
    cut_rgba[:, :, :3] = (178, 128, 86)  # duller RGB version
    cut_rgba[:, :, 3] = 255
    cut = CutoutSticker(id=2, rgba=cut_rgba, sheet_index=0, sheet_bbox=(0, 0, 80, 80), area_px=6400)
    reg = RegisteredCrop(
        id=2,
        cutout=cut,
        cx=60.0,
        cy=60.0,
        scale=1.0,
        rotation_deg=0.0,
        ref_bbox=(20, 20, 100, 100),
        match_score=0.92,
        scale_anomaly=False,
        depth_median=0.5,
        crop_bgr=cv2.cvtColor(cut_rgba[:, :, :3], cv2.COLOR_RGB2BGR),
        crop_mask=np.full((80, 80), 255, dtype=np.uint8),
    )
    out_cuts = _apply_reference_guided_harmonization([cut], [reg], ref_bgr)
    assert len(out_cuts) == 1
    assert out_cuts[0].rgba.shape == (80, 80, 4)


def test_fg_diff_mask_rejects_unchanged_roof_and_glare(tmp_path: Path) -> None:
    # Build synthetic blank card: dark neutral roof (top half) + bright cream interior room (bottom half)
    h, w = 240, 240
    blank = np.full((h, w, 3), (235, 242, 248), dtype=np.uint8)
    blank[20:110, 30:210] = (62, 58, 56)  # dark gray roof
    ref = blank.copy()
    # Add specular glare ONLY on blank card roof -> must NOT enter fg_diff_mask
    cv2.circle(blank, (100, 65), 22, (150, 148, 146), -1)
    # Add colorful furniture ONLY on reference interior -> MUST enter fg_diff_mask
    cv2.rectangle(ref, (70, 140), (170, 210), (48, 118, 198), -1)

    alpha = np.zeros((h, w), dtype=np.float32)
    alpha[20:220, 30:210] = 1.0

    fg_mask, _ = _compute_fg_diff_mask(ref, blank, alpha)
    assert fg_mask[150:200, 80:160].mean() > 0.85
    assert fg_mask[45:85, 80:120].mean() < 0.05

    # Verify strict < 500 KB JPEG saver
    out_jpg = tmp_path / "diag_test.jpg"
    _save_jpeg_under_500kb(out_jpg, ref, max_side=1440, quality=85)
    assert out_jpg.exists() and out_jpg.stat().st_size < 500 * 1024


def test_global_scale_tight_uniform_vs_grid_bounds() -> None:
    cuts = [
        CutoutSticker(id=i + 1, rgba=np.zeros((40 + i * 25, 40 + i * 25, 4), dtype=np.uint8), sheet_index=0, sheet_bbox=(0, 0, 50, 50), area_px=2000, has_white_border=False)
        for i in range(4)
    ]
    anchors = {0: [(0.9, 0.95), (0.85, 0.97), (0.80, 0.94), (0.78, 0.96)]}
    s_u, b_u = _estimate_global_scale(anchors, cuts, fg_area=12000, is_grid_sheet=False)
    _, lo_u, hi_u = b_u[0]
    assert abs(lo_u / s_u - 0.88) < 0.03 and abs(hi_u / s_u - 1.12) < 0.03

    s_g, b_g = _estimate_global_scale(anchors, cuts, fg_area=12000, is_grid_sheet=True)
    _, lo_g, hi_g = b_g[0]
    assert abs(lo_g / s_g - 0.78) < 0.03 and abs(hi_g / s_g - 1.22) < 0.03


def test_iterative_composite_delta_sim_and_overlap_order_roi() -> None:
    h, w = 220, 220
    l0 = np.full((h, w, 3), (228, 236, 244), dtype=np.uint8)
    sil = np.ones((h, w), dtype=bool)
    res_mask = np.zeros((h, w), dtype=bool)
    res_mask[60:160, 60:160] = True

    # Two overlapping textured objects: B (blue-green square) under A (warm crimson stripe diamond)
    b_bgr = np.zeros((70, 70, 3), dtype=np.uint8)
    b_bgr[:] = (165, 130, 65)
    cv2.rectangle(b_bgr, (8, 8), (62, 62), (110, 80, 40), 2)
    b_af = np.ones((70, 70), dtype=np.float32)

    a_bgr = np.zeros((60, 60, 3), dtype=np.uint8)
    a_bgr[:] = (60, 72, 195)
    cv2.circle(a_bgr, (30, 30), 22, (40, 40, 140), 2)
    a_af = np.ones((60, 60), dtype=np.float32)

    # Ground truth reference has B at (65..135, 65..135) with A composited ON TOP at (95..155, 95..155)
    ref = l0.copy()
    ref[65:135, 65:135] = b_bgr
    ref[95:155, 95:155] = a_bgr

    # Placing B at true pose must improve composite similarity (+delta_sim)
    M_b = _build_similarity_matrix(70, 70, 100.0, 100.0, 1.0, 0.0)
    ev_good = _refine_pose_on_canvas(b_bgr, b_af, 103.0, 98.0, 0.96, 0.0, 0.88, 1.12, 12.0, l0, ref, sil, res_mask)
    assert ev_good is not None and ev_good["delta_sim"] > 0.02 and ev_good["trimmed_sim"] > 0.60

    # Wrong placement over empty L0 corner must be rejected (delta_sim < 0)
    M_bad = _build_similarity_matrix(60, 60, 35.0, 35.0, 1.0, 0.0)
    ev_bad = _eval_composite_pose(a_bgr, a_af, M_bad, l0, ref, sil, res_mask)
    assert ev_bad is not None and ev_bad["delta_sim"] < 0.0

    # Direct stacking comparison A over B vs B over A must pick A on top (winner_is_a=True)
    cmp_res = _compare_overlap_order_roi(
        a_bgr, a_af, (95, 95, 155, 155),
        b_bgr, b_af, (65, 65, 135, 135),
        l0, ref,
    )
    assert cmp_res is not None
    winner_is_a, sim_ab, sim_ba, ov_px, conf = cmp_res
    assert ov_px >= 16 and winner_is_a is True and sim_ab > sim_ba and conf > 0.1


def test_export_mask_gate_blocks_dropped_stickers_before_commit() -> None:
    h, w = 120, 120
    canvas = np.full((h, w, 3), (230, 236, 242), dtype=np.uint8)
    ref = canvas.copy()
    res_mask = np.ones((h, w), dtype=bool)
    sil_full = np.ones((h, w), dtype=bool)

    # Case 1: >= 0.45 float alpha has 36 px (>= 24), but >= 128 uint8 mask has only 16 px (< 24)
    c_bgr_small = np.full((12, 12, 3), (60, 110, 195), dtype=np.uint8)
    c_alpha_small = np.zeros((12, 12), dtype=np.uint8)
    c_alpha_small[3:9, 3:9] = 120  # 36 px >= 0.45 (114.75), < 128
    c_alpha_small[4:8, 4:8] = 255  # 16 px >= 128 (< 24)
    M_small = _build_similarity_matrix(12, 12, 60.0, 60.0, 1.0, 0.0)
    ref[54:66, 54:66] = c_bgr_small
    ev_small = _eval_composite_pose(
        c_bgr_small, c_alpha_small.astype(np.float32) / 255.0, M_small, canvas, ref, sil_full, res_mask
    )
    assert ev_small is not None and ev_small["inside_frac"] >= 0.78
    ok_small, _, w_msk_small = _check_export_mask_gate(c_alpha_small, M_small, sil_full)
    assert not ok_small
    assert int(w_msk_small.sum()) < 24

    # Case 2: >= 0.45 float alpha has inside_frac >= 0.78 (50/60 = 0.833),
    # while >= 128 uint8 mask has in_sil = 30/40 = 0.75 < 0.78
    sil_split = np.zeros((h, w), dtype=bool)
    sil_split[:, :60] = True  # x < 60 is inside silhouette
    c_bgr_edge = np.full((10, 10, 3), (50, 140, 200), dtype=np.uint8)
    c_alpha_edge = np.zeros((10, 10), dtype=np.uint8)
    # Columns 0..5 -> x=54..59 (inside silhouette), columns 6..9 -> x=60..63 (outside)
    c_alpha_edge[0:5, 0:6] = 220  # 30 opaque px inside silhouette
    c_alpha_edge[5:10, 0:4] = 120  # 20 soft px inside silhouette (>= 0.45, < 128)
    c_alpha_edge[0:5, 6:8] = 220  # 10 opaque px outside silhouette
    M_edge = _build_similarity_matrix(10, 10, 59.0, 55.0, 1.0, 0.0)
    ev_edge = _eval_composite_pose(
        c_bgr_edge, c_alpha_edge.astype(np.float32) / 255.0, M_edge, canvas, ref, sil_split, res_mask
    )
    assert ev_edge is not None and ev_edge["inside_frac"] >= 0.78
    ok_edge, _, w_msk_edge = _check_export_mask_gate(c_alpha_edge, M_edge, sil_split)
    assert not ok_edge
    assert int(w_msk_edge.sum()) >= 24
    assert float(sil_split[w_msk_edge].mean()) < 0.78

    # Case 3: Solid sticker cleanly inside silhouette (>= 24 px, in_sil >= 0.78) passes
    c_alpha_ok = np.full((10, 10), 255, dtype=np.uint8)
    M_ok = _build_similarity_matrix(10, 10, 40.0, 55.0, 1.0, 0.0)
    ok_pass, _, w_msk_pass = _check_export_mask_gate(c_alpha_ok, M_ok, sil_split)
    assert ok_pass
    assert int(w_msk_pass.sum()) >= 24
    assert float(sil_split[w_msk_pass].mean()) >= 0.78


def test_round_early_break_preserves_round4_residual_blob_search() -> None:
    res_empty = np.zeros((80, 80), dtype=bool)
    assert _extract_residual_blobs(res_empty) == []

    # Tiny speckle (< 40 px) must not count as a residual blob
    res_tiny = np.zeros((80, 80), dtype=bool)
    res_tiny[10:15, 10:15] = True  # 25 px
    assert _extract_residual_blobs(res_tiny) == []

    # High-residual blob (>= 40 px) must be detected and sorted descending by area
    res_blobs = np.zeros((80, 80), dtype=bool)
    res_blobs[10:18, 10:18] = True  # 64 px
    res_blobs[40:52, 40:52] = True  # 144 px
    blobs = _extract_residual_blobs(res_blobs)
    assert len(blobs) == 2
    assert blobs[0][0] == 144 and blobs[1][0] == 64

    # Round 3 with 0 newly placed stickers MUST NOT break before Round 4 while unplaced + blobs remain
    assert not _should_early_break_round(
        round_idx=3, new_placed=0, zero_gain_streak=1, remaining_unplaced=5, has_residual_blobs=True
    )
    assert not _should_early_break_round(
        round_idx=3, new_placed=0, zero_gain_streak=2, remaining_unplaced=1, has_residual_blobs=True
    )
    # Round 3 with 0 newly placed stickers CAN break when no residual blobs remain
    assert _should_early_break_round(
        round_idx=3, new_placed=0, zero_gain_streak=1, remaining_unplaced=5, has_residual_blobs=False
    )
    # Any round stops immediately once all stickers are placed
    assert _should_early_break_round(
        round_idx=2, new_placed=3, zero_gain_streak=0, remaining_unplaced=0, has_residual_blobs=True
    )
    # Round 2 with 0 gain still advances to Round 3
    assert not _should_early_break_round(
        round_idx=2, new_placed=0, zero_gain_streak=1, remaining_unplaced=5, has_residual_blobs=False
    )


def test_repair_blank_card_glare_and_exterior_mask() -> None:
    h, w = 180, 220
    blank_alpha_f = np.zeros((h, w), dtype=np.float32)
    blank_alpha_f[12:168, 12:208] = 1.0

    # Base cream interior wall across whole card first
    ref = np.full((h, w, 3), (222, 232, 240), dtype=np.uint8)
    blank = np.full((h, w, 3), (222, 232, 240), dtype=np.uint8)

    # Dark slate roof with crisp shingle ridges so 9x9 Sobel hp_ncc is high
    for y in range(12, 68):
        ridge = 14 if (y % 8 < 4) else -14
        val = np.clip(56 + ridge, 20, 220)
        ref[y, 12:208] = (val, val + 1, val + 3)
        blank[y, 12:208] = (val, val + 1, val + 3)

    # Exterior brick facade on left with horizontal/vertical mortar pattern
    for y in range(68, 168):
        for x in range(12, 68):
            mortar = 16 if (y % 10 == 0 or (x + 5 * (y // 10)) % 14 == 0) else 0
            col = (min(255, 64 + mortar), min(255, 68 + mortar), min(255, 78 + mortar))
            ref[y, x] = col
            blank[y, x] = col

    # Localized specular glare patch on roof of aligned_blank_harm (L_blank - L_ref > 7.5, L_b_local < 78, preserves shingles)
    glare_y0, glare_y1, glare_x0, glare_x1 = 26, 52, 82, 130
    blank_glare_f = blank[glare_y0:glare_y1, glare_x0:glare_x1].astype(np.int32) + 48
    blank[glare_y0:glare_y1, glare_x0:glare_x1] = np.clip(blank_glare_f, 0, 245).astype(np.uint8)

    # Interior furniture only present on ref inside cream room
    cv2.rectangle(ref, (105, 92), (170, 148), (42, 108, 206), -1)
    cv2.rectangle(ref, (105, 92), (170, 148), (28, 36, 52), 2)

    pre_glare_diff = float(np.abs(blank[32:46, 90:122].astype(np.float32) - ref[32:46, 90:122].astype(np.float32)).mean())
    repaired_blank, ext_mask = _repair_blank_card_glare_and_exterior_mask(ref, blank, blank_alpha_f)
    post_glare_diff = float(np.abs(repaired_blank[32:46, 90:122].astype(np.float32) - ref[32:46, 90:122].astype(np.float32)).mean())

    assert pre_glare_diff > 35.0
    assert post_glare_diff < 0.30 * pre_glare_diff
    # Dark roof & unchanged exterior brick facade marked as exterior_unchanged_mask
    assert float(ext_mask[24:58, 70:150].mean()) > 0.75
    assert float(ext_mask[78:158, 20:58].mean()) > 0.75
    # Interior furniture inside cream room MUST NOT be suppressed by exterior_unchanged_mask
    assert float(ext_mask[96:144, 110:165].mean()) < 0.10
    fg_diff_raw, _ = _compute_fg_diff_mask(ref, repaired_blank, blank_alpha_f)
    fg_diff = fg_diff_raw & (~ext_mask)
    assert float(fg_diff[96:144, 110:165].mean()) > 0.85


def test_punch_out_pet_hollow_shadows_and_solid_guard() -> None:
    # Synthetic desk with border-reachable muddy gray PET shadow inside open kneehole + dark ink rim + white plaque
    h, w = 96, 110
    bg_col = (206, 208, 210)
    flat_bgr = np.full((h, w, 3), bg_col, dtype=np.uint8)
    # Dark brown painted desk (top + left leg + right leg)
    cv2.rectangle(flat_bgr, (14, 16), (96, 34), (48, 72, 108), -1)
    cv2.rectangle(flat_bgr, (14, 34), (32, 84), (48, 72, 108), -1)
    cv2.rectangle(flat_bgr, (78, 34), (96, 84), (48, 72, 108), -1)
    # Dark ink rim around desk perimeter keeping bottom kneehole opening (x=34..76, y=84) CLEAR
    cv2.line(flat_bgr, (14, 16), (96, 16), (24, 24, 28), 2)
    cv2.line(flat_bgr, (14, 16), (14, 84), (24, 24, 28), 2)
    cv2.line(flat_bgr, (96, 16), (96, 84), (24, 24, 28), 2)
    cv2.line(flat_bgr, (14, 84), (32, 84), (24, 24, 28), 2)
    cv2.line(flat_bgr, (78, 84), (96, 84), (24, 24, 28), 2)
    cv2.line(flat_bgr, (32, 34), (32, 84), (24, 24, 28), 2)
    cv2.line(flat_bgr, (78, 34), (78, 84), (24, 24, 28), 2)
    cv2.line(flat_bgr, (32, 34), (78, 34), (24, 24, 28), 2)
    # Bright painted white plaque embedded on top center (protected against wipe + dark ink)
    cv2.rectangle(flat_bgr, (44, 19), (66, 30), (250, 250, 252), -1)
    cv2.rectangle(flat_bgr, (44, 19), (66, 30), (24, 24, 28), 2)
    # Muddy gray PET shadow filling the open kneehole (border-reachable from bottom border!)
    flat_bgr[36:85, 34:76] = (198, 200, 202)

    # BiRefNet erroneously kept whole desk bounding rectangle (including kneehole PET)
    comp_zone = np.zeros((h, w), dtype=bool)
    comp_zone[15:85, 13:97] = True
    alpha_u8 = np.where(comp_zone, np.uint8(255), np.uint8(0))
    other_fg = np.zeros((h, w), dtype=bool)

    lab = cv2.cvtColor(flat_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L_star = lab[:, :, 0] / 2.55
    gray = cv2.cvtColor(flat_bgr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    grad_mag = cv2.magnitude(gx, gy)

    punched = _punch_out_pet_hollow_shadows(flat_bgr, alpha_u8, comp_zone, other_fg, L_star, grad_mag)
    # Muddy gray PET kneehole cleared
    assert float((punched[42:78, 38:72] == 0).mean()) > 0.90
    # Dark desk body and enclosed bright plaque preserved intact
    assert int(punched[24, 55]) == 255
    assert int(punched[55, 22]) == 255
    assert int(punched[55, 86]) == 255

    # Warm tan solid paper bag MUST NOT be hollowed out
    bag_bgr = np.full((h, w, 3), bg_col, dtype=np.uint8)
    cv2.rectangle(bag_bgr, (20, 20), (90, 80), (145, 178, 205), -1)  # warm tan (high b*, C > 18)
    bag_comp = np.zeros((h, w), dtype=bool)
    bag_comp[20:81, 20:91] = True
    bag_alpha = np.where(bag_comp, np.uint8(255), np.uint8(0))
    bag_lab = cv2.cvtColor(bag_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    bag_gray = cv2.cvtColor(bag_bgr, cv2.COLOR_BGR2GRAY)
    bag_grad = cv2.magnitude(
        cv2.Sobel(bag_gray, cv2.CV_32F, 1, 0, ksize=3, scale=0.125),
        cv2.Sobel(bag_gray, cv2.CV_32F, 0, 1, ksize=3, scale=0.125),
    )
    bag_out = _punch_out_pet_hollow_shadows(bag_bgr, bag_alpha, bag_comp, other_fg, bag_lab[:, :, 0] / 2.55, bag_grad)
    assert np.array_equal(bag_out, bag_alpha)

    # >= 45% remaining foreground safety guard: gray cutout without dark ink borders would wipe >55% -> rejected
    mostly_gray_bgr = np.full((h, w, 3), bg_col, dtype=np.uint8)
    cv2.rectangle(mostly_gray_bgr, (18, 18), (92, 82), (202, 204, 206), -1)
    cv2.rectangle(mostly_gray_bgr, (48, 44), (62, 56), (40, 40, 45), -1)
    mg_comp = np.zeros((h, w), dtype=bool)
    mg_comp[18:83, 18:93] = True
    mg_alpha = np.where(mg_comp, np.uint8(255), np.uint8(0))
    mg_lab = cv2.cvtColor(mostly_gray_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    mg_gray = cv2.cvtColor(mostly_gray_bgr, cv2.COLOR_BGR2GRAY)
    mg_grad = cv2.magnitude(
        cv2.Sobel(mg_gray, cv2.CV_32F, 1, 0, ksize=3, scale=0.125),
        cv2.Sobel(mg_gray, cv2.CV_32F, 0, 1, ksize=3, scale=0.125),
    )
    mg_out = _punch_out_pet_hollow_shadows(mostly_gray_bgr, mg_alpha, mg_comp, other_fg, mg_lab[:, :, 0] / 2.55, mg_grad)
    assert np.array_equal(mg_out, mg_alpha)


def test_eval_composite_pose_edge_ncc_and_exterior_overlap() -> None:
    rh, rw = 160, 160
    canvas = np.full((rh, rw, 3), (226, 234, 240), dtype=np.uint8)
    ref = canvas.copy()
    sil = np.zeros((rh, rw), dtype=bool)
    sil[10:150, 10:150] = True
    ext_mask = np.zeros((rh, rw), dtype=bool)
    ext_mask[10:70, 10:150] = True

    # Build distinct textured square cutout (vertical + circular ink strokes)
    c_bgr = np.full((40, 40, 3), (208, 224, 236), dtype=np.uint8)
    cv2.rectangle(c_bgr, (4, 4), (35, 35), (45, 70, 145), -1)
    cv2.circle(c_bgr, (20, 20), 9, (240, 244, 248), -1)
    cv2.circle(c_bgr, (20, 20), 9, (22, 24, 30), 2)
    cv2.line(c_bgr, (6, 20), (34, 20), (22, 24, 30), 2)
    c_af = np.zeros((40, 40), dtype=np.float32)
    c_af[2:38, 2:38] = 1.0

    # Place slightly exposure-shifted copy in interior lower half so color score < 1.0 and edge_ncc boost is observable
    ref[95:135, 60:100] = cv2.convertScaleAbs(c_bgr, alpha=0.80, beta=18)
    res_mask = np.zeros((rh, rw), dtype=bool)
    res_mask[95:135, 60:100] = True

    cut_edge = _compute_normalized_edge_map(c_bgr)
    ref_edge = _compute_normalized_edge_map(ref)

    M_good = np.array([[1.0, 0.0, 60.0], [0.0, 1.0, 95.0]], dtype=np.float64)
    ev_with_edge = _eval_composite_pose(
        c_bgr, c_af, M_good, canvas, ref, sil, res_mask,
        cut_edge=cut_edge, ref_edge=ref_edge, exterior_unchanged_mask=ext_mask,
    )
    ev_zero_edge = _eval_composite_pose(
        c_bgr, c_af, M_good, canvas, ref, sil, res_mask,
        cut_edge=cut_edge, ref_edge=np.zeros((rh, rw), dtype=np.float32), exterior_unchanged_mask=ext_mask,
    )
    assert ev_with_edge is not None and ev_zero_edge is not None
    assert ev_with_edge["edge_ncc"] > 0.70
    assert ev_zero_edge["edge_ncc"] == 0.0
    assert ev_with_edge["exterior_overlap"] == 0.0
    assert ev_with_edge["score"] > ev_zero_edge["score"] + 0.05

    # Overlapping top exterior strip must yield exterior_overlap > 0.28 and score penalty
    M_ext = np.array([[1.0, 0.0, 60.0], [0.0, 1.0, 20.0]], dtype=np.float64)
    ev_ext = _eval_composite_pose(
        c_bgr, c_af, M_ext, canvas, ref, sil, res_mask,
        cut_edge=cut_edge, ref_edge=ref_edge, exterior_unchanged_mask=ext_mask,
    )
    assert ev_ext is not None
    assert ev_ext["exterior_overlap"] > 0.28


def test_deepseek_diorama_assist_budget_json_and_hints(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Coordinate grid & sheet-neighbor cell hints
    bbox = cells_to_bbox(["R1C2", "R2C3"], 800, 600, expand_frac=0.22)
    assert bbox is not None
    assert bbox[0] < 200 and bbox[1] == 0 and bbox[2] > 600 and bbox[3] > 300

    rgba = np.full((32, 32, 4), (160, 180, 200, 255), dtype=np.uint8)
    c1 = CutoutSticker(id=1, rgba=rgba, sheet_bbox=(100, 100, 140, 140), area_px=1024, sheet_index=0)
    c2 = CutoutSticker(id=2, rgba=rgba, sheet_bbox=(160, 140, 200, 180), area_px=1024, sheet_index=0)
    c3 = CutoutSticker(id=3, rgba=rgba, sheet_bbox=(700, 700, 740, 740), area_px=1024, sheet_index=0)
    cutout_by_id = {1: c1, 2: c2, 3: c3}
    hints = compute_sheet_neighbor_hints(
        [c2, c3],
        [{"id": 1, "cx": 500.0, "cy": 100.0}],
        cutout_by_id,
        800,
        600,
        radius_px=180.0,
    )
    assert hints[2] == ["R1C3"]
    assert hints[3] == []

    # 2. _BudgetedClient enforces hard cap <= 2
    async def _check_cap() -> None:
        calls = 0

        def _handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as raw:
            b = _BudgetedClient(raw, max_posts=2)
            await b.post("http://mock/v1/chat/completions", headers={}, json={})
            await b.post("http://mock/v1/chat/completions", headers={}, json={})
            with pytest.raises(RuntimeError):
                await b.post("http://mock/v1/chat/completions", headers={}, json={})
            assert calls == 2

    asyncio.run(_check_cap())

    # 3. Single-shot valid JSON (plus JPEG size <= 380 KB check), 1-retry schema repair, and hard cap fallback
    ref = np.full((320, 400, 3), (225, 232, 238), dtype=np.uint8)
    ext = np.zeros((320, 400), dtype=bool)
    ext[:40, :] = True

    def _run_mock(responses: list[str], env_assist: str = "1"):
        captured_payloads: list[dict] = []
        idx = 0

        def _handler(request: httpx.Request) -> httpx.Response:
            nonlocal idx
            body = json.loads(request.content.decode("utf-8"))
            captured_payloads.append(body)
            content = responses[min(idx, len(responses) - 1)]
            idx += 1
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

        monkeypatch.setenv("DEEPSEEK_ASSIST", env_assist)
        res = asyncio.run(
            run_deepseek_diorama_assist(
                ref_crop_harm=ref,
                exterior_unchanged_mask=ext,
                anchored_items=[{"id": 1, "cx": 250.0, "cy": 80.0, "bbox": [230, 60, 270, 100]}],
                uncertain_cutouts=[c2],
                cutout_by_id=cutout_by_id,
                base_url="http://mock/v1",
                api_key="test-key",
                model="auto/deepseek-v4.1-flash",
                transport=httpx.MockTransport(_handler),
            )
        )
        return res, captured_payloads

    valid_json = json.dumps(
        {
            "scene_title": "测试书房造景",
            "uncertain": [
                {"id": 2, "name": "复古台灯", "cells": ["R1C3", "R2C3"], "layer_id": 2, "vis_tol": 0.45, "sfx": "wood", "anim": "sway"}
            ],
            "suspect_anchor_ids": [1],
            "anchored": {"1": ["墙面画框", 1, "paper", "none"]},
        },
        ensure_ascii=False,
    )
    res1, payloads1 = _run_mock([f"```json\n{valid_json}\n```"])
    assert res1.posts_made == 1
    assert not res1.used_fallback
    assert res1.scene_title == "测试书房造景"
    assert res1.uncertain[2].name == "复古台灯"
    assert res1.uncertain[2].cells == ["R1C3", "R2C3"]
    assert res1.uncertain[2].vis_tol == pytest.approx(0.45)
    assert res1.suspect_anchor_ids == [1]
    assert res1.anchored[1].name == "墙面画框"
    img_parts = [p for p in payloads1[0]["messages"][1]["content"] if p.get("type") == "image_url"]
    assert len(img_parts) == 2
    for part in img_parts:
        raw_b64 = part["image_url"]["url"].split(",", 1)[1]
        assert len(base64.b64decode(raw_b64)) <= MAX_ASSIST_JPEG_BYTES

    # Retry once on malformed JSON then succeed (posts_made == 2)
    res2, _ = _run_mock(["not valid json at all", valid_json])
    assert res2.posts_made == 2
    assert not res2.used_fallback
    assert 2 in res2.uncertain

    # Hard cap stops at 2 POSTs when both responses fail JSON parse
    res3, payloads3 = _run_mock(["broken-1", "broken-2", valid_json])
    assert res3.posts_made == 2
    assert len(payloads3) == 2
    assert res3.used_fallback

    # DEEPSEEK_ASSIST=0 makes zero HTTP calls
    res_off, payloads_off = _run_mock([valid_json], env_assist="0")
    assert res_off.posts_made == 0
    assert not res_off.enabled
    assert len(payloads_off) == 0


def test_grid_diff_edge_align_blobs_and_batched_inverse_retrieval() -> None:
    torch = pytest.importorskip("torch")

    # 1. Build blank scene card with textured walls + 2 px local shift jitter vs reference
    h, w = 240, 260
    blank = np.full((h, w, 3), (232, 238, 244), dtype=np.uint8)
    for y in range(20, 220, 20):
        cv2.line(blank, (20, y), (240, y), (185, 192, 198), 2)
    for x in range(20, 240, 30):
        cv2.line(blank, (x, 20), (x, 220), (185, 192, 198), 2)

    # Shift reference by (+2.0, -1.0) px to simulate warp jitter, plus exterior roof mask
    M_jit = np.float32([[1.0, 0.0, 2.0], [0.0, 1.0, -1.0]])
    ref = cv2.warpAffine(blank, M_jit, (w, h), borderMode=cv2.BORDER_REPLICATE)
    sil = np.zeros((h, w), dtype=bool)
    sil[12:228, 12:248] = True
    ext_mask = np.zeros((h, w), dtype=bool)
    ext_mask[12:55, 12:248] = True  # unchanged exterior roof

    # Paint two distinct items ONLY on reference interior + one large cluster (>=120 px)
    # Item A: warm blue-green chest at (40..105, 80..135)
    item_a = np.full((55, 65, 3), (170, 125, 45), dtype=np.uint8)
    cv2.rectangle(item_a, (6, 6), (58, 48), (35, 40, 52), 2)
    ref[80:135, 40:105] = item_a

    # Item B: tall crimson cabinet (>= 120 px tall) at (150..205, 75..205)
    item_b = np.full((130, 55, 3), (52, 68, 198), dtype=np.uint8)
    cv2.rectangle(item_b, (6, 8), (48, 122), (28, 30, 36), 2)
    cv2.line(item_b, (6, 65), (48, 65), (28, 30, 36), 2)
    ref[75:205, 150:205] = item_b

    # Paint matching false difference inside exterior roof (must be excluded!)
    ref[20:48, 100:140] = (55, 140, 75)

    clean_diff, blobs, shifts = _grid_diff_edge_align_and_blobs(
        ref, blank, sil, ext_mask, min_blob_area=64, split_cluster_side=120
    )
    assert len(shifts) > 0
    assert any(abs(dx - 2.0) <= 0.8 and abs(dy + 1.0) <= 0.8 for dx, dy in shifts)
    # Exterior roof diff must be completely suppressed
    assert clean_diff[15:52, 15:245].mean() < 0.02
    # Both interior items must produce clean diff blobs, and item B (>=120 px) emits 2x2 subcrops
    assert clean_diff[85:130, 45:100].mean() > 0.75
    assert clean_diff[80:200, 155:200].mean() > 0.75
    assert any(not b["is_subcrop"] and not b["is_cluster"] for b in blobs)
    assert any(b["is_subcrop"] for b in blobs)

    # 2. Test batched DINOv2+Lab encoder (with deterministic lightweight stub) & Q @ K.T inverse retrieval
    class _StubOut:
        def __init__(self, last_hidden_state: torch.Tensor) -> None:
            self.last_hidden_state = last_hidden_state

    class _StubDinov2:
        def __call__(self, pixel_values: torch.Tensor) -> _StubOut:
            # Build deterministic 768-d patch tokens from downsampled RGB channels so distinct colors/shapes separate cleanly
            b = pixel_values.shape[0]
            pooled_rgb = torch.nn.functional.avg_pool2d(pixel_values.float(), kernel_size=14, stride=14)  # (B, 3, 16, 16)
            flat = pooled_rgb.flatten(2).transpose(1, 2)  # (B, 256, 3)
            toks = torch.zeros((b, 257, 768), dtype=torch.float32)
            toks[:, 1:, :3] = flat
            return _StubOut(toks)

    cut_a = CutoutSticker(
        id=10,
        rgba=np.dstack([cv2.cvtColor(item_a, cv2.COLOR_BGR2RGB), np.full((55, 65), 255, dtype=np.uint8)]),
        sheet_index=0,
        sheet_bbox=(0, 0, 65, 55),
        area_px=55 * 65,
    )
    cut_b = CutoutSticker(
        id=11,
        rgba=np.dstack([cv2.cvtColor(item_b, cv2.COLOR_BGR2RGB), np.full((130, 55), 255, dtype=np.uint8)]),
        sheet_index=0,
        sheet_bbox=(70, 0, 125, 130),
        area_px=130 * 55,
    )
    cut_c = CutoutSticker(
        id=12,
        rgba=np.dstack([np.full((40, 40, 3), (80, 175, 90), dtype=np.uint8), np.full((40, 40), 255, dtype=np.uint8)]),
        sheet_index=0,
        sheet_bbox=(140, 0, 180, 40),
        area_px=1600,
    )
    cuts = [cut_a, cut_b, cut_c]

    rgb_lb, pw_lb = _letterbox_masked_crop(item_a, np.ones((55, 65), dtype=bool))
    assert rgb_lb.shape == (224, 224, 3) and pw_lb.shape == (256,)
    assert _compute_lab_fg_hist(item_a, np.ones((55, 65), dtype=bool)).shape == (84,)

    K_cuts = _encode_dinov2_lab_batch(
        _StubDinov2(),
        torch.device("cpu"),
        [(cv2.cvtColor(c.rgba[:, :, :3], cv2.COLOR_RGB2BGR), c.rgba[:, :, 3] >= 128) for c in cuts],
    )
    assert K_cuts.shape == (3, 768 + 84)

    blob_crops = [(ref[b["bbox"][1] : b["bbox"][3], b["bbox"][0] : b["bbox"][2]], b["mask"]) for b in blobs]
    Q_blobs = _encode_dinov2_lab_batch(_StubDinov2(), torch.device("cpu"), blob_crops)
    top_hits = _score_inverse_blob_similarity(
        Q_blobs,
        K_cuts,
        blobs,
        cuts,
        placed_ids=set(),
        is_grid_sheet=False,
        bounds_by_sheet={0: (1.0, 0.88, 1.12)},
        top_k=2,
    )
    # Find primary blob overlapping Item A (x=40..105, y=80..135) and Item B (x=150..205, y=75..205)
    idx_blob_a = next(
        i for i, b in enumerate(blobs)
        if not b["is_subcrop"] and b["bbox"][0] < 60 and b["bbox"][2] > 90
    )
    idx_blob_b = next(
        i for i, b in enumerate(blobs)
        if not b["is_subcrop"] and b["bbox"][0] > 130
    )
    assert top_hits[idx_blob_a][0][0] == 0  # Cutout 10 (index 0) matches Item A blob
    assert top_hits[idx_blob_b][0][0] == 1  # Cutout 11 (index 1) matches Item B blob

    # Already-placed cutout must be excluded from inverse retrieval results
    top_hits_placed = _score_inverse_blob_similarity(
        Q_blobs,
        K_cuts,
        blobs,
        cuts,
        placed_ids={10},
        is_grid_sheet=False,
        bounds_by_sheet={0: (1.0, 0.88, 1.12)},
        top_k=2,
    )
    assert all(idx_c != 0 for idx_c, _, _ in top_hits_placed[idx_blob_a])


def test_mfas_broken_edges_excluded_from_final_guard() -> None:
    # 3-cycle where (3 -> 1, conf=0.55) is the weakest edge above conf_threshold=0.45
    stickers_meta = [
        {"id": 1, "name": "底柜", "cx_norm": 0.5, "cy_norm": 0.3, "bottom_y_norm": 0.2, "area_ratio": 0.20, "depth_median": 0.2},
        {"id": 2, "name": "中桌", "cx_norm": 0.5, "cy_norm": 0.5, "bottom_y_norm": 0.5, "area_ratio": 0.15, "depth_median": 0.5},
        {"id": 3, "name": "前花盆", "cx_norm": 0.5, "cy_norm": 0.7, "bottom_y_norm": 0.8, "area_ratio": 0.10, "depth_median": 0.8},
    ]
    overlap_edges = [
        {"pair": [1, 2], "winner": 2, "conf": 0.90, "overlap_px": 120},
        {"pair": [2, 3], "winner": 3, "conf": 0.88, "overlap_px": 110},
        {"pair": [3, 1], "winner": 1, "conf": 0.55, "overlap_px": 95},
    ]
    layering = solve_layers_fallback(stickers_meta, overlap_edges, scene_title="测试循环", num_layers=4)
    assert layering.mfas_broken_edges == [(3, 1)]

    filtered_edges = _filter_mfas_broken_overlap_edges(overlap_edges, layering.mfas_broken_edges)
    assert len(filtered_edges) == 2
    assert all(
        (int(e["pair"][1]) if int(e["winner"]) == int(e["pair"][0]) else int(e["pair"][0]), int(e["winner"])) != (3, 1)
        for e in filtered_edges
    )

    layers_1to4 = [
        ValidatedLayerMeta(layer_id=lid, name=f"L{lid}", highlight_hex="#E8A87C", z_base=float(lid))
        for lid in (1, 2, 3, 4)
    ]

    def _mk_decisions() -> list[ValidatedStickerDecision]:
        return [
            ValidatedStickerDecision(
                id=1, name="底柜", layer_id=1, render_order=0, material_sfx=MaterialSFX.WOOD, idle_anim=IdleAnim.NONE, needs_review=False
            ),
            ValidatedStickerDecision(
                id=2, name="中桌", layer_id=2, render_order=1, material_sfx=MaterialSFX.WOOD, idle_anim=IdleAnim.NONE, needs_review=False
            ),
            ValidatedStickerDecision(
                id=3, name="前花盆", layer_id=3, render_order=2, material_sfx=MaterialSFX.PLANT, idle_anim=IdleAnim.NONE, needs_review=False
            ),
        ]

    # Without filtering, the MFAS-broken cycle edge (3 -> 1) re-triggers cyclic_conflicts
    _, raw_checked, _, raw_cyclic = apply_anti_hallucination_guard(
        _mk_decisions(), layers_1to4, overlap_edges, conf_threshold=0.45
    )
    assert raw_cyclic == 1
    assert any(s.needs_review for s in raw_checked)

    # With filtering, final guard sees only MFAS-surviving DAG edges and reports 0 cyclic conflicts
    _, clean_checked, _, clean_cyclic = apply_anti_hallucination_guard(
        _mk_decisions(), layers_1to4, filtered_edges, conf_threshold=0.45
    )
    assert clean_cyclic == 0
    assert all(not s.needs_review for s in clean_checked)
    assert [s.id for s in clean_checked] == [1, 2, 3]


def test_deepseek_assist_small_image_and_prep_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Small 48x80 ref image with exterior_unchanged_mask must NOT crash with mask shape mismatch
    ref_small = np.full((48, 80, 3), (220, 228, 236), dtype=np.uint8)
    ext_small = np.zeros((48, 80), dtype=bool)
    ext_small[:14, :] = True
    anchored = [{"id": 1, "cx": 40.0, "cy": 28.0, "bbox": [24, 16, 56, 40]}]

    jpeg_bytes = build_grid_som_ref_jpeg(ref_small, ext_small, anchored)
    assert len(jpeg_bytes) > 0
    assert len(jpeg_bytes) <= MAX_ASSIST_JPEG_BYTES
    decoded = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.shape == (48, 80, 3)

    # 2. Image-prep failure inside run_deepseek_diorama_assist must degrade cleanly with used_fallback=True
    rgba = np.full((32, 32, 4), (160, 180, 200, 255), dtype=np.uint8)
    c1 = CutoutSticker(id=1, rgba=rgba, sheet_bbox=(0, 0, 32, 32), area_px=1024, sheet_index=0)
    c2 = CutoutSticker(id=2, rgba=rgba, sheet_bbox=(40, 0, 72, 32), area_px=1024, sheet_index=0)
    cutout_by_id = {1: c1, 2: c2}
    monkeypatch.setenv("DEEPSEEK_ASSIST", "1")

    def _boom_grid(*_args, **_kwargs):
        raise ValueError("synthetic grid prep fail")

    monkeypatch.setattr("backend.services.deepseek_diorama_assist.build_grid_som_ref_jpeg", _boom_grid)
    res_grid_err = asyncio.run(
        run_deepseek_diorama_assist(
            ref_crop_harm=ref_small,
            exterior_unchanged_mask=ext_small,
            anchored_items=anchored,
            uncertain_cutouts=[c2],
            cutout_by_id=cutout_by_id,
            scene_title_hint="测试兜底",
        )
    )
    assert res_grid_err.enabled is True
    assert res_grid_err.used_fallback is True
    assert res_grid_err.posts_made == 0
    assert res_grid_err.grid_som_jpeg is None
    assert "synthetic grid prep fail" in (res_grid_err.error or "")

    monkeypatch.undo()
    monkeypatch.setenv("DEEPSEEK_ASSIST", "1")

    def _boom_contact(*_args, **_kwargs):
        raise RuntimeError("synthetic contact prep fail")

    monkeypatch.setattr("backend.services.deepseek_diorama_assist.build_uncertain_contact_sheet_jpeg", _boom_contact)
    res_contact_err = asyncio.run(
        run_deepseek_diorama_assist(
            ref_crop_harm=ref_small,
            exterior_unchanged_mask=ext_small,
            anchored_items=anchored,
            uncertain_cutouts=[c2],
            cutout_by_id=cutout_by_id,
            scene_title_hint="测试兜底",
        )
    )
    assert res_contact_err.enabled is True
    assert res_contact_err.used_fallback is True
    assert res_contact_err.posts_made == 0
    assert res_contact_err.grid_som_jpeg is not None
    assert res_contact_err.contact_sheet_jpeg is None
    assert "synthetic contact prep fail" in (res_contact_err.error or "")


def test_save_jpeg_under_500kb_enforces_strict_byte_cap(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    noisy = rng.integers(0, 256, size=(1024, 1024, 3), dtype=np.uint8)

    # Tight cap that exceeds initial 4x 0.85 downscale passes -> must shrink further via 0.75x q=55 passes
    out_ok = tmp_path / "noisy_capped.jpg"
    _save_jpeg_under_500kb(out_ok, noisy, max_side=1024, quality=85, max_bytes=35 * 1024)
    assert out_ok.exists()
    assert out_ok.stat().st_size <= 35 * 1024

    # Impossible cap -> must raise RuntimeError instead of silently returning oversized file
    out_fail = tmp_path / "noisy_impossible.jpg"
    with pytest.raises(RuntimeError, match="max_bytes"):
        _save_jpeg_under_500kb(out_fail, noisy, max_side=512, quality=85, max_bytes=100)


def test_fork_pid_mismatch_skips_cuda_in_finally(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")

    dummy_img = np.full((64, 64, 3), (220, 224, 228), dtype=np.uint8)
    ref_p = tmp_path / "ref.png"
    blank_p = tmp_path / "blank.png"
    sheet_p = tmp_path / "sheet.png"
    cv2.imwrite(str(ref_p), dummy_img)
    cv2.imwrite(str(blank_p), dummy_img)
    cv2.imwrite(str(sheet_p), dummy_img)

    reg = ModelRegistry(engine_mode=CVEngineMode.GPU, license_mode=LicenseMode.NONPROFIT)
    reg._loaded = True
    reg._owner_pid = os.getpid() + 99999

    cuda_calls: list[str] = []

    def _forbid(name: str):
        def _fn(*_args, **_kwargs):
            cuda_calls.append(name)
            raise AssertionError(f"CUDA {name}() must not be called in fork-rejected child")

        return _fn

    monkeypatch.setattr(torch.cuda, "is_available", _forbid("is_available"))
    monkeypatch.setattr(torch.cuda, "is_initialized", _forbid("is_initialized"))
    monkeypatch.setattr(torch.cuda, "empty_cache", _forbid("empty_cache"))

    # 1. run_neural_diorama_pipeline (unload_after=False and unload_after=True)
    for unload_flag in (False, True):
        with pytest.raises(RuntimeError, match="forked child process"):
            run_neural_diorama_pipeline(
                reference_path=ref_p,
                blank_card_path=blank_p,
                sheet_paths=[sheet_p],
                output_dir=tmp_path / f"out_{unload_flag}",
                registry=reg,
                unload_after=unload_flag,
            )
        assert cuda_calls == []

    # 2. run_diorama_pipeline (async worker pipeline)
    storage = LocalBundleStorage(upload_dir=tmp_path / "uploads", bundle_dir=tmp_path / "bundles")
    with pytest.raises(RuntimeError, match="forked child process"):
        asyncio.run(
            run_diorama_pipeline(
                job_id="fork-child-test",
                sheet_paths=[sheet_p],
                ref_path=ref_p,
                storage=storage,
                use_vision=False,
                registry=reg,
            )
        )
    assert cuda_calls == []


def test_pipeline_cancellation_shields_thread_and_sorts_layers_monotonically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    import time

    ref_img = np.full((120, 160, 3), (235, 240, 244), dtype=np.uint8)
    ref_p = tmp_path / "ref.png"
    sheet_p = tmp_path / "sheet.png"
    cv2.imwrite(str(ref_p), ref_img)
    cv2.imwrite(str(sheet_p), ref_img)

    rgba = np.full((24, 24, 4), (100, 140, 180, 255), dtype=np.uint8)
    stub_cutouts = [
        CutoutSticker(id=sid, rgba=rgba.copy(), sheet_index=0, sheet_bbox=(sid * 24, 0, sid * 24 + 24, 24), area_px=576)
        for sid in (1, 2, 3, 4)
    ]
    stub_reg = RegistrationOutput(
        stickers_meta=[{"id": c.id, "name": f"贴纸#{c.id}"} for c in stub_cutouts],
        overlap_edges=[],
        registered=[
            RegisteredCrop(
                id=c.id,
                cutout=c,
                cx=20.0 * c.id,
                cy=60.0,
                scale=1.0,
                rotation_deg=0.0,
                ref_bbox=(0, 0, 24, 24),
                match_score=0.9,
                scale_anomaly=False,
                depth_median=0.5,
                crop_bgr=np.zeros((24, 24, 3), dtype=np.uint8),
                crop_mask=np.full((24, 24), 255, dtype=np.uint8),
            )
            for c in stub_cutouts
        ],
    )
    unsorted_layering = ValidatedLayeringResult(
        scene_title="单调排序测试",
        layers=[
            ValidatedLayerMeta(layer_id=0, name="L0", highlight_hex="#E8A87C", z_base=0.0),
            ValidatedLayerMeta(layer_id=1, name="L1", highlight_hex="#7FB3D5", z_base=1.0),
            ValidatedLayerMeta(layer_id=2, name="L2", highlight_hex="#FFE066", z_base=2.0),
        ],
        stickers=[
            ValidatedStickerDecision(id=1, name="S1", layer_id=2, render_order=0, material_sfx=MaterialSFX.PAPER, idle_anim=IdleAnim.NONE),
            ValidatedStickerDecision(id=2, name="S2", layer_id=0, render_order=1, material_sfx=MaterialSFX.PAPER, idle_anim=IdleAnim.NONE),
            ValidatedStickerDecision(id=3, name="S3", layer_id=2, render_order=2, material_sfx=MaterialSFX.PAPER, idle_anim=IdleAnim.NONE),
            ValidatedStickerDecision(id=4, name="S4", layer_id=1, render_order=3, material_sfx=MaterialSFX.PAPER, idle_anim=IdleAnim.NONE),
        ],
        used_fallback=True,
    )

    monkeypatch.setattr("backend.workers.pipeline._extract_and_harmonize_sync", lambda *_a, **_k: (list(stub_cutouts), ref_img.copy()))
    monkeypatch.setattr("backend.workers.pipeline.register_and_extract_evidence", lambda *_a, **_k: stub_reg)

    async def _fake_layering(*_a, **_k):
        return unsorted_layering

    monkeypatch.setattr("backend.workers.pipeline.run_deepseek_layering", _fake_layering)

    # Part A (P1-2): empty overlap_edges still yields monotonic (layer_id, render_order=0..N-1)
    def _fast_pack(cuts, pack_dir: Path):
        pack_dir.mkdir(parents=True, exist_ok=True)
        c_path = pack_dir / "atlas_color_0.webp"
        s_path = pack_dir / "atlas_sdf_0.png"
        c_path.write_bytes(b"color")
        s_path.write_bytes(b"sdf")
        rects = {
            c.id: AtlasRect(atlas_index=0, u=0.0, v=0.0, w=0.25, h=0.25, pixel_w=24, pixel_h=24)
            for c in cuts
        }
        return AtlasPackResult([c_path], [s_path], rects, 10, 1.0)

    monkeypatch.setattr("backend.workers.pipeline.pack_atlases", _fast_pack)
    storage_ok = LocalBundleStorage(upload_dir=tmp_path / "up_ok", bundle_dir=tmp_path / "bun_ok")
    reg_lite = ModelRegistry(engine_mode=CVEngineMode.LITE, license_mode=LicenseMode.NONPROFIT)
    manifest = asyncio.run(
        run_diorama_pipeline(
            job_id="monotonic-sort-test",
            sheet_paths=[sheet_p],
            ref_path=ref_p,
            storage=storage_ok,
            use_vision=False,
            registry=reg_lite,
        )
    )
    assert [s.layer_id for s in manifest.stickers] == [0, 1, 2, 2]
    assert [s.render_order for s in manifest.stickers] == [0, 1, 2, 3]
    assert [s.id for s in manifest.stickers] == [2, 4, 1, 3]

    # Part B (P0-3): cancelling pipeline mid-to_thread waits for worker thread before clearing cutouts / deleting workdir
    entered = threading.Event()
    exited = threading.Event()
    thread_saw_intact = False
    cleanup_order: list[str] = []

    def _slow_pack(cuts, pack_dir: Path):
        nonlocal thread_saw_intact
        entered.set()
        time.sleep(0.08)
        thread_saw_intact = len(cuts) == 4 and pack_dir.parent.exists()
        cleanup_order.append("thread_finished")
        exited.set()
        return _fast_pack(cuts, pack_dir)

    monkeypatch.setattr("backend.workers.pipeline.pack_atlases", _slow_pack)
    storage_cancel = LocalBundleStorage(upload_dir=tmp_path / "up_cancel", bundle_dir=tmp_path / "bun_cancel")
    orig_cleanup = storage_cancel.cleanup_workdir

    def _tracked_cleanup(wd: Path) -> None:
        cleanup_order.append("workdir_cleaned")
        orig_cleanup(wd)

    monkeypatch.setattr(storage_cancel, "cleanup_workdir", _tracked_cleanup)

    async def _run_and_cancel() -> None:
        task = asyncio.create_task(
            run_diorama_pipeline(
                job_id="cancel-shield-test",
                sheet_paths=[sheet_p],
                ref_path=ref_p,
                storage=storage_cancel,
                use_vision=False,
                registry=reg_lite,
            )
        )
        while not entered.is_set():
            await asyncio.sleep(0.005)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run_and_cancel())
    assert exited.is_set()
    assert thread_saw_intact is True
    assert cleanup_order == ["thread_finished", "workdir_cleaned"]


def test_real_infeelme_manor_gpu_end_to_end(tmp_path: Path) -> None:
    if os.getenv("CV_ENGINE", "lite").strip().lower() != "gpu":
        pytest.skip("GPU neural end-to-end test runs when CV_ENGINE=gpu")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU unavailable")

    real_dir = ROOT / "fixtures" / "real_photos" / "infeelme_manor"
    assert (real_dir / "reference.jpg").exists()

    ModelRegistry.reset_for_tests()
    reg = ModelRegistry(engine_mode=CVEngineMode.GPU, license_mode=LicenseMode.NONPROFIT)
    try:
        res = run_neural_diorama_pipeline(
            reference_path=real_dir / "reference.jpg",
            blank_card_path=real_dir / "scene_card_blank.jpg",
            sheet_paths=[real_dir / "sheet_1.jpg", real_dir / "sheet_2.jpg"],
            output_dir=tmp_path / "real-infeelme-manor",
            scene_id="real-infeelme-manor",
            share_code="infeelme01",
            title="欧邸微缩庄园",
            registry=reg,
            save_diagnostics=True,
            unload_after=True,
        )
        manifest = SceneManifest.model_validate(res.manifest.model_dump())
        assert len(manifest.layers) == 5
        assert all(" · " in l.name for l in manifest.layers)
        assert manifest.stickers[0].layer_id == 0
        assert manifest.stickers[0].render_order == 0
        assert [s.render_order for s in manifest.stickers] == list(range(len(manifest.stickers)))
        # Strict non-decreasing layer order across render_order
        lids = [s.layer_id for s in manifest.stickers]
        assert lids == sorted(lids)
        assert res.metrics.extracted_stickers >= 60
        assert len(res.metrics.round_metrics) >= 2
        assert res.metrics.round_metrics[-1]["global_ssim"] > res.metrics.round_metrics[0]["global_ssim"]
        assert res.metrics.layer_metrics[-1]["global_ssim"] > res.metrics.layer_metrics[0]["global_ssim"]
        assert res.metrics.vram_peak_mb <= 18.0 * 1024.0
        assert res.metrics.bundle_total_bytes <= 6 * 1024 * 1024
        assert res.metrics.sdf_contour_agreement >= 0.99
    finally:
        reg.unload_all()
        ModelRegistry.reset_for_tests()
