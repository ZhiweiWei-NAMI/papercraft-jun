# ============================================================================
# PaperCraft Diorama · WJ (AI-Evolved Original Project / 基于 AI 演化的原创项目)
# 欢迎个人学习、技术交流与研究使用；未经授权请勿用于商业用途。详见 NOTICE.md。
# ============================================================================
"""Canvas compositing, occlusion-trimmed patch search, pose refinement, harmonization, and diagnostics."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.schemas.scene import IdleAnim, MaterialSFX
from backend.services.cutout import CutoutSticker
from backend.services.cv_utils import (
    alpha_blend_bgr,
    bbox_iou,
    bgr_to_lab_star,
    build_similarity_matrix,
    encode_jpeg_under_bytes,
    lab_delta_e,
    lab_star_to_bgr,
    morph_mask,
    resize_max_side,
    transformed_bbox,
    warp_rotated_template,
)
from backend.services.diorama.common import _nms_seeds
from backend.services.diorama.inverse_diff import (
    _build_roi_sim_cache,
    _compute_local_sim,
    _compute_normalized_edge_map,
    _ssim_7x7,
)
from backend.services.register import RegisteredCrop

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
