# ============================================================================
# PaperCraft Diorama · WJ (AI-Evolved Original Project / 基于 AI 演化的原创项目)
# 欢迎个人学习、技术交流与研究使用；未经授权请勿用于商业用途。详见 NOTICE.md。
# ============================================================================
"""Multi-stage seed gathering, live canvas state, C0.5 inverse pass, DeepSeek C2 pass, and split-retry."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.services.cutout import CutoutSticker
from backend.services.cv_utils import (
    bgr_to_lab_star,
    build_similarity_matrix,
    extract_similarity_params,
    morph_mask,
    resize_max_side,
    transformed_bbox,
    warp_rotated_template,
)
from backend.services.deepseek_diorama_assist import DeepSeekDioramaAssistResult, cells_to_bbox, run_deepseek_diorama_assist_sync
from backend.services.diorama.common import _ROUND_CFGS, _nms_seeds
from backend.services.diorama.compositing import (
    _composite_into_buffers,
    _composite_rgba_onto_bgr,
    _eval_composite_pose,
    _occlusion_trimmed_patch_search,
    _refine_pose_on_canvas,
)
from backend.services.diorama.inverse_diff import (
    _check_export_mask_gate,
    _compute_lab_ssim_metrics,
    _compute_normalized_edge_map,
    _compute_residual_mask,
    _encode_dinov2_lab_batch,
    _extract_residual_blobs,
    _grid_diff_edge_align_and_blobs,
    _score_inverse_blob_similarity,
    _sheet_scale_range,
)
from backend.services.diorama.models import _compute_dinov2_conv_kernels
from backend.services.diorama.sheet_cutout import _split_unplaced_cutout_candidates
from backend.services.register import RegisteredCrop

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
