# ============================================================================
# PaperCraft Diorama · WJ (AI-Evolved Original Project / 基于 AI 演化的原创项目)
# 欢迎个人学习、技术交流与研究使用；未经授权请勿用于商业用途。详见 NOTICE.md。
# ============================================================================
"""Main end-to-end GPU neural diorama orchestrator."""

from __future__ import annotations

import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from uuid import uuid4

import cv2
import numpy as np

from backend.schemas.scene import IdleAnim, LayerMeta, MaterialSFX, SceneManifest, StickerNode, Transform2D
from backend.services.atlas_packer import AtlasPackResult, pack_atlases
from backend.services.cutout import CutoutSticker
from backend.services.cv_utils import (
    alpha_blend_bgr,
    bbox_iou,
    bgr_to_lab_star,
    build_similarity_matrix,
    decode_image_with_exif,
    extract_similarity_params,
    morph_mask,
)
from backend.services.deepseek_diorama_assist import DeepSeekDioramaAssistResult, is_deepseek_assist_enabled
from backend.services.diorama.assembly import (
    _LiveCanvas,
    _aliked_seeds_in_bounds,
    _gather_blob_ncc_seeds,
    _gather_dino_seeds,
    _gather_masked_ncc_seeds,
    _passes_accept_gate,
    _pose_priority,
    _refine_and_pick_best_pose,
    _run_deepseek_c2_pass,
    _run_split_retry_pass,
    _run_stage_c05_inverse_pass,
    _warp_fg_cov,
)
from backend.services.diorama.common import (
    NeuralDioramaMetrics,
    NeuralDioramaResult,
    _PAPER_PAD_BGR,
    _ROUND_CFGS,
    _is_fast_mode,
    _nms_seeds,
)
from backend.services.diorama.compositing import (
    _apply_reference_guided_harmonization,
    _compare_overlap_order_roi,
    _composite_rgba_onto_bgr,
    _infer_material_and_anim,
    _occlusion_trimmed_patch_search,
    _precompute_occ_search_ref,
    _save_diagnostics,
)
from backend.services.diorama.inverse_diff import (
    _check_export_mask_gate,
    _compute_fg_diff_mask,
    _compute_lab_ssim_metrics,
    _compute_normalized_edge_map,
    _compute_residual_mask,
    _estimate_global_scale,
    _extract_residual_blobs,
    _filter_mfas_broken_overlap_edges,
    _sheet_scale_range,
    _should_early_break_round,
)
from backend.services.diorama.models import (
    _compute_dinov2_conv_kernels,
    _compute_neural_depth_map,
    _extract_dinov2_patch_map,
    _match_keypoints_to_poses_with_inliers,
)
from backend.services.diorama.sheet_cutout import (
    _extract_stickers_neural_with_probs,
    _isolate_and_align_blank_card,
    _repair_blank_card_glare_and_exterior_mask,
)
from backend.services.harmonize import decontaminate_cutout_edges, harmonize_scene_lighting
from backend.services.layer_validator import (
    DEFAULT_HIGHLIGHT_PALETTE,
    ValidatedLayerMeta,
    ValidatedStickerDecision,
    apply_anti_hallucination_guard,
    solve_layers_fallback,
    stratify_layers_balanced_no_overlap,
)
from backend.services.register import RegisteredCrop
from backend.workers.model_registry import CVEngineMode, ModelRegistry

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
