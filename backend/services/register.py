"""Cross-image 4-DoF registration, Hungarian assignment & photometric overlap evidence."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from backend.services.cutout import CutoutSticker
from backend.services.cv_utils import build_similarity_matrix, extract_similarity_params, sobel_mag, warp_rotated_template
from backend.workers.model_registry import CVEngineMode, ModelRegistry

_build_similarity_matrix = build_similarity_matrix
_extract_similarity_params = extract_similarity_params


@dataclass
class RegisteredCrop:
    """Memory-lean warped sticker inside its tight ref_bbox."""

    id: int
    cutout: CutoutSticker
    cx: float
    cy: float
    scale: float
    rotation_deg: float
    ref_bbox: Tuple[int, int, int, int]
    match_score: float
    scale_anomaly: bool
    depth_median: float
    crop_bgr: np.ndarray
    crop_mask: np.ndarray


@dataclass
class RegistrationOutput:
    stickers_meta: List[dict]
    overlap_edges: List[dict]
    registered: List[RegisteredCrop]


def _sift_candidates(
    cutout_bgr: np.ndarray, cutout_mask: np.ndarray, sift: cv2.SIFT,
    ref_kp: Sequence[cv2.KeyPoint], ref_desc: Optional[np.ndarray], ref_shape: Tuple[int, int],
) -> List[Tuple[np.ndarray, float]]:
    """Find Top-K 4-DoF similarity hypotheses via SIFT + MAGSAC + Hough clustering fallback."""
    if ref_desc is None or len(ref_kp) < 4:
        return []
    kp_src, desc_src = sift.detectAndCompute(cv2.cvtColor(cutout_bgr, cv2.COLOR_BGR2GRAY), cutout_mask)
    if desc_src is None or len(kp_src) < 4:
        return []
    good = [p[0] for p in cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_src, ref_desc, k=2) if len(p) == 2 and p[0].distance < 0.85 * p[1].distance]
    if len(good) < 4:
        return []

    src_pts = np.float32([kp_src[m.queryIdx].pt for m in good])
    dst_pts = np.float32([ref_kp[m.trainIdx].pt for m in good])
    hyps: List[Tuple[np.ndarray, float]] = []
    avail = np.ones(len(good), dtype=bool)
    sh, sw = cutout_bgr.shape[:2]
    rh, rw = ref_shape

    for _ in range(3):
        if int(avail.sum()) < 4:
            break
        try:
            M, inl = cv2.estimateAffinePartial2D(src_pts[avail], dst_pts[avail], method=cv2.USAC_MAGSAC, ransacReprojThreshold=4.5, maxIters=1500, confidence=0.99)
        except cv2.error:
            M, inl = cv2.estimateAffinePartial2D(src_pts[avail], dst_pts[avail], method=cv2.RANSAC, ransacReprojThreshold=4.5, maxIters=2000, confidence=0.99)
        if M is None or inl is None or (n_inl := int((im := inl.ravel().astype(bool)).sum())) < 4:
            break
        cx, cy, scale, rot_deg = extract_similarity_params(M, sw, sh)
        if 0.60 <= scale <= 1.80 and -50 <= cx <= rw + 50 and -50 <= cy <= rh + 50 and (abs(rot_deg) <= 65.0 or n_inl >= 8):
            hyps.append((M, min(1.0, n_inl / max(8.0, float(len(kp_src)) * 0.45))))
        avail[np.where(avail)[0][im]] = False

    if not hyps:
        votes: List[Tuple[float, float, float, float, int]] = []
        scx, scy = sw * 0.5, sh * 0.5
        for idx_m, m in enumerate(good):
            ks, kr = kp_src[m.queryIdx], ref_kp[m.trainIdx]
            if ks.size <= 1e-3 or not (0.65 <= (sc := kr.size / ks.size) <= 1.75):
                continue
            d_ang = ((kr.angle - ks.angle + 180.0) % 360.0) - 180.0
            rad, dx, dy = math.radians(d_ang), ks.pt[0] - scx, ks.pt[1] - scy
            rx, ry = kr.pt[0] - sc * (dx * math.cos(rad) - dy * math.sin(rad)), kr.pt[1] - sc * (dx * math.sin(rad) + dy * math.cos(rad))
            if -50 <= rx <= rw + 50 and -50 <= ry <= rh + 50:
                votes.append((rx, ry, sc, d_ang, idx_m))

        clusters, used_v = [], set()
        for i_v, (rx, ry, sc, ang, _) in enumerate(votes):
            if i_v in used_v:
                continue
            cl = [v for v in votes if abs(v[0] - rx) <= 24.0 and abs(v[1] - ry) <= 24.0 and abs(v[2] - sc) <= 0.18 and abs(((v[3] - ang + 180.0) % 360.0) - 180.0) <= 15.0]
            if len(cl) >= 3:
                used_v.update(v[4] for v in cl)
                clusters.append(cl)
        for cl in sorted(clusters, key=lambda c: -len(c))[:3]:
            score = min(1.0, len(cl) / 10.0)
            if len(cl) >= 4:
                M_fit, _ = cv2.estimateAffinePartial2D(np.float32([kp_src[good[v[4]].queryIdx].pt for v in cl]), np.float32([ref_kp[good[v[4]].trainIdx].pt for v in cl]), method=cv2.LMEDS)
                if M_fit is not None and 0.60 <= extract_similarity_params(M_fit, sw, sh)[2] <= 1.80:
                    hyps.append((M_fit, score))
                    continue
            hyps.append((build_similarity_matrix(sw, sh, *(float(np.median([v[k] for v in cl])) for k in range(4))), score))
    return hyps


def _template_candidates(
    cutout_bgr: np.ndarray, cutout_mask: np.ndarray, ref_bgr: np.ndarray,
    ref_lab: Optional[np.ndarray] = None, ref_small: Optional[np.ndarray] = None,
) -> List[Tuple[np.ndarray, float]]:
    """Fast coarse-to-fine masked search + occlusion-robust Lab vis_frac 4-DoF refinement."""
    sh, sw = cutout_bgr.shape[:2]
    rh, rw = ref_bgr.shape[:2]
    if ref_lab is None:
        ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ds = 0.25
    if ref_small is None:
        ref_small = cv2.resize(ref_bgr, (max(32, int(rw * ds)), max(32, int(rh * ds))), interpolation=cv2.INTER_AREA)
    ds_x, ds_y = ref_small.shape[1] / float(max(1, rw)), ref_small.shape[0] / float(max(1, rh))

    best_hits: List[Tuple[float, float, float, float, float]] = []
    for scale in (0.88, 1.04, 1.22):
        for rot in (-22.0, -11.0, 0.0, 11.0, 22.0):
            warped = warp_rotated_template(cutout_bgr, cutout_mask, scale * ds, rot, ref_small.shape[1] - 2, ref_small.shape[0] - 2, min_px=16, min_dim=4, min_rot_side=10)
            if warped is None:
                continue
            t_bgr, t_msk, off_x, off_y, _ = warped
            res_cc = cv2.matchTemplate(ref_small, t_bgr, cv2.TM_CCOEFF_NORMED, mask=t_msk)
            _, max_v, _, max_loc = cv2.minMaxLoc(np.where(np.isfinite(res_cc) & (np.abs(res_cc) <= 1.001), res_cc, -1.0))
            best_hits.append((float(max_v), (max_loc[0] + off_x) / ds_x, (max_loc[1] + off_y) / ds_y, scale, rot))
            res_sq = cv2.matchTemplate(ref_small, t_bgr, cv2.TM_SQDIFF_NORMED, mask=t_msk)
            min_sq, _, min_loc, _ = cv2.minMaxLoc(np.where(np.isfinite(res_sq) & (res_sq >= 0.0) & (res_sq <= 10.0), res_sq, 10.0))
            best_hits.append((float(1.0 - min_sq), (min_loc[0] + off_x) / ds_x, (min_loc[1] + off_y) / ds_y, scale, rot))

    best_hits.sort(key=lambda x: -x[0])
    c_lab = cv2.cvtColor(cutout_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsw, hsh = max(8, sw // 2), max(8, sh // 2)
    c_lab_h, c_msk_h = cv2.resize(c_lab, (hsw, hsh), interpolation=cv2.INTER_AREA), cv2.resize(cutout_mask, (hsw, hsh), interpolation=cv2.INTER_NEAREST)

    def _eval_roi(roi_lab: np.ndarray, rx0: int, ry0: int, cx: float, cy: float, sc: float, rot: float, half: bool = False) -> float:
        r_h, r_w = roi_lab.shape[:2]
        rsc, cl, cm, cw, ch = (0.5, c_lab_h, c_msk_h, hsw, hsh) if half else (1.0, c_lab, cutout_mask, sw, sh)
        M = build_similarity_matrix(cw, ch, (cx - rx0) * rsc, (cy - ry0) * rsc, sc, rot)
        w_lab = cv2.warpAffine(cl, M, (r_w, r_h), flags=cv2.INTER_LINEAR)
        w_msk = cv2.warpAffine(cm, M, (r_w, r_h), flags=cv2.INTER_NEAREST) >= 128
        if int(w_msk.sum()) < 12:
            return -1.0
        diff = np.linalg.norm(roi_lab[w_msk] - w_lab[w_msk], axis=1)
        return float((diff < 18.0).mean()) - float(np.minimum(diff, 45.0).mean()) / 200.0

    coarse_ranked, centers = [], []
    for _, cx0, cy0, sc0, rot0 in best_hits:
        if any(math.hypot(cx0 - ox, cy0 - oy) < 45.0 for ox, oy in centers):
            continue
        centers.append((cx0, cy0))
        pad_r = int(round(max(sw, sh) * 0.85)) + 32
        rx0, ry0, rx1, ry1 = max(0, int(cx0) - pad_r), max(0, int(cy0) - pad_r), min(rw, int(cx0) + pad_r), min(rh, int(cy0) + pad_r)
        roi_lab = ref_lab[ry0:ry1, rx0:rx1]
        roi_h = cv2.resize(roi_lab, (max(16, roi_lab.shape[1] // 2), max(16, roi_lab.shape[0] // 2)), interpolation=cv2.INTER_AREA)
        best_s, best_p = max(
            ((_eval_roi(roi_h, rx0, ry0, cx0, cy0, sc, float(rot), True), (cx0, cy0, sc, float(rot)))
             for sc in (max(0.70, sc0 - 0.12), sc0, min(1.50, sc0 + 0.12)) for rot in range(-24, 25, 6)),
            key=lambda t: t[0],
        )
        bcx, bcy, bsc, brot = best_p
        for dx, dy in ((-4.0, 0.0), (4.0, 0.0), (0.0, -4.0), (0.0, 4.0)):
            if (sv := _eval_roi(roi_h, rx0, ry0, bcx + dx, bcy + dy, bsc, brot, True)) > best_s:
                best_s, best_p = sv, (bcx + dx, bcy + dy, bsc, brot)
        coarse_ranked.append((best_s, *best_p, rx0, ry0, roi_lab))
        if len(coarse_ranked) >= 5:
            break

    kept: List[Tuple[np.ndarray, float]] = []
    for _, bcx, bcy, bsc, brot, rx0, ry0, roi_lab in sorted(coarse_ranked, key=lambda x: -x[0])[:3]:
        best_s = _eval_roi(roi_lab, rx0, ry0, bcx, bcy, bsc, brot)
        for s_xy, s_sc, s_rot in ((4.0, 0.06, 3.0), (2.0, 0.03, 1.5), (0.8, 0.015, 0.8), (0.3, 0.006, 0.3)):
            for dx in (-s_xy, 0.0, s_xy):
                for dy in (-s_xy, 0.0, s_xy):
                    if (dx or dy) and (sv := _eval_roi(roi_lab, rx0, ry0, bcx + dx, bcy + dy, bsc, brot)) > best_s:
                        best_s, bcx, bcy = sv, bcx + dx, bcy + dy
            for dsc in (-s_sc, s_sc):
                if (sv := _eval_roi(roi_lab, rx0, ry0, bcx, bcy, bsc + dsc, brot)) > best_s:
                    best_s, bsc = sv, bsc + dsc
            for drot in (-s_rot, s_rot):
                if (sv := _eval_roi(roi_lab, rx0, ry0, bcx, bcy, bsc, brot + drot)) > best_s:
                    best_s, brot = sv, brot + drot
        kept.append((build_similarity_matrix(sw, sh, bcx, bcy, bsc, brot), float(np.clip(best_s, 0.0, 1.0))))
    return kept


def _score_candidate_photometric(
    cutout_bgr: np.ndarray, cutout_mask: np.ndarray, M: np.ndarray, ref_lab: np.ndarray, ref_gray: np.ndarray
) -> Tuple[float, float]:
    """Return (match_cost, visible_inlier_fraction) of placing cutout into ref via M."""
    rh, rw = ref_gray.shape[:2]
    w_bgr = cv2.warpAffine(cutout_bgr, M, (rw, rh), flags=cv2.INTER_LINEAR)
    fg = cv2.warpAffine(cutout_mask, M, (rw, rh), flags=cv2.INTER_NEAREST) >= 128
    if int(fg.sum()) < 32:
        return 10.0, 0.0
    diff = np.linalg.norm(ref_lab[fg] - cv2.cvtColor(w_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)[fg], axis=1)
    vis_frac = float((diff < 18.0).mean())
    return (float(np.percentile(diff, 20)) / 100.0) - 0.65 * vis_frac, vis_frac


def _compute_ssim_masked(patch_a: np.ndarray, patch_b: np.ndarray, mask: np.ndarray) -> float:
    m = mask > 0
    if int(m.sum()) < 16:
        return 0.0
    va, vb = patch_a.astype(np.float64)[m], patch_b.astype(np.float64)[m]
    mu_a, mu_b = float(va.mean()), float(vb.mean())
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * float(((va - mu_a) * (vb - mu_b)).mean()) + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (float(va.var()) + float(vb.var()) + c2)
    return float(np.clip(num / max(1e-8, den), -1.0, 1.0))


def _compute_photometric_error(
    crop_i: RegisteredCrop, ref_lab: np.ndarray, ref_gray: np.ndarray, ref_grad: np.ndarray,
    inter_mask_full: np.ndarray, bx0: int, by0: int, bx1: int, by1: int,
) -> float:
    """Compute E(k | Omega_ij) = 0.50 * Lab + 0.35 * (1 - SSIM) + 0.15 * E_edge."""
    ix0, iy0, ix1, iy1 = crop_i.ref_bbox
    ox0, oy0, ox1, oy1 = max(bx0, ix0), max(by0, iy0), min(bx1, ix1), min(by1, iy1)
    if ox1 <= ox0 or oy1 <= oy0 or not (sub_inter := inter_mask_full[oy0 - by0 : oy1 - by0, ox0 - bx0 : ox1 - bx0]).any():
        return 1e6
    tpl_bgr = crop_i.crop_bgr[oy0 - iy0 : oy1 - iy0, ox0 - ix0 : ox1 - ix0]
    tpl_lab = cv2.cvtColor(tpl_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    tpl_gray = cv2.cvtColor(tpl_bgr, cv2.COLOR_BGR2GRAY)
    lab_err = float(np.linalg.norm(ref_lab[oy0:oy1, ox0:ox1][sub_inter] - tpl_lab[sub_inter], axis=1).mean()) / 100.0
    ssim_err = 1.0 - max(0.0, _compute_ssim_masked(ref_gray[oy0:oy1, ox0:ox1], tpl_gray, sub_inter))
    edge_err = float(np.abs(ref_grad[oy0:oy1, ox0:ox1][sub_inter] - sobel_mag(tpl_gray)[sub_inter]).mean()) / 255.0
    return 0.50 * lab_err + 0.35 * ssim_err + 0.15 * edge_err


def register_and_extract_evidence(
    cutouts: Sequence[CutoutSticker], ref_bgr: np.ndarray, *, registry: Optional[ModelRegistry] = None, overlap_px_threshold: int = 64
) -> RegistrationOutput:
    """Register cutouts onto reference photo via 4-DoF similarity + Hungarian assignment + overlap evidence."""
    reg = registry or ModelRegistry.instance()
    reg.ensure_loaded()
    if reg.engine_mode == CVEngineMode.GPU:
        for key in ("dinov2", "aliked_lg", "depth"):
            _ = reg.get_model(key)
    if not (n := len(cutouts)):
        return RegistrationOutput(stickers_meta=[], overlap_edges=[], registered=[])

    rh, rw = ref_bgr.shape[:2]
    ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_grad = sobel_mag(ref_gray)
    sift = cv2.SIFT_create(nfeatures=0, contrastThreshold=0.010, edgeThreshold=20)
    ref_kp, ref_desc = sift.detectAndCompute(ref_gray, None)
    ref_small = cv2.resize(ref_bgr, (max(32, int(rw * 0.25)), max(32, int(rh * 0.25))), interpolation=cv2.INTER_AREA)

    cut_inputs = [(cv2.cvtColor(c.rgba[:, :, :3], cv2.COLOR_RGB2BGR), (c.rgba[:, :, 3] >= 128).astype(np.uint8) * 255) for c in cutouts]
    all_cands: List[List[Tuple[np.ndarray, float, float]]] = []
    explained, pass1_vis, ran_tpl = np.zeros((rh, rw), dtype=np.uint8), [], [False] * n

    def _score_hyps(cb: np.ndarray, cm: np.ndarray, hyps: Sequence[Tuple[np.ndarray, float]]) -> Tuple[List[Tuple[np.ndarray, float, float]], float]:
        out, bv = [], 0.0
        for M, f_sc in hyps:
            p_cost, vf = _score_candidate_photometric(cb, cm, M, ref_lab, ref_gray)
            out.append((M, max(f_sc, vf), p_cost - 0.15 * f_sc))
            bv = max(bv, vf)
        return out, bv

    for i, (cb, cm) in enumerate(cut_inputs):
        hyps = _sift_candidates(cb, cm, sift, ref_kp, ref_desc, (rh, rw))
        if not hyps:
            ran_tpl[i] = True
            hyps = _template_candidates(cb, cm, ref_bgr, ref_lab, ref_small)
        scored, bv = _score_hyps(cb, cm, hyps)
        if not scored:
            scored.append((build_similarity_matrix(cb.shape[1], cb.shape[0], rw * 0.5, rh * 0.5, 1.0, 0.0), 0.0, 5.0))
        scored.sort(key=lambda x: x[2])
        all_cands.append(scored)
        pass1_vis.append(bv)
        if bv >= 0.65:
            explained[cv2.warpAffine(cm, scored[0][0], (rw, rh), flags=cv2.INTER_NEAREST) >= 128] = 255

    if ref_desc is not None and len(ref_kp) > 0 and explained.any():
        keep_idx = [k for k, kp in enumerate(ref_kp) if explained[min(rh - 1, max(0, int(kp.pt[1]))), min(rw - 1, max(0, int(kp.pt[0])))] == 0]
        if len(keep_idx) >= 8:
            res_kp, res_desc = [ref_kp[k] for k in keep_idx], ref_desc[keep_idx]
            for i, (cb, cm) in enumerate(cut_inputs):
                if pass1_vis[i] >= 0.45:
                    continue
                sc2, bv2 = _score_hyps(cb, cm, _sift_candidates(cb, cm, sift, res_kp, res_desc, (rh, rw)))
                all_cands[i].extend(sc2)
                pass1_vis[i] = max(pass1_vis[i], bv2)
                if pass1_vis[i] < 0.28 and not ran_tpl[i]:
                    ran_tpl[i] = True
                    all_cands[i].extend(_score_hyps(cb, cm, _template_candidates(cb, cm, ref_bgr, ref_lab, ref_small))[0])
                all_cands[i].sort(key=lambda x: x[2])

    slots: List[Tuple[float, float]] = []
    pose_lookup: Dict[Tuple[int, int], Tuple[np.ndarray, float]] = {}
    slot_entries: List[List[Tuple[int, float, np.ndarray, float]]] = []
    for i, c in enumerate(cutouts):
        sh, sw = c.rgba.shape[:2]
        entries = []
        for M, feat_sc, cost in all_cands[i]:
            cx, cy, _, _ = extract_similarity_params(M, sw, sh)
            s_idx = next((idx for idx, (sx, sy) in enumerate(slots) if math.hypot(cx - sx, cy - sy) < 22.0), None)
            if s_idx is None:
                s_idx = len(slots)
                slots.append((cx, cy))
            entries.append((s_idx, cost, M, feat_sc))
        slot_entries.append(entries)

    cost_mat = np.full((n, max(n, len(slots))), 1e4, dtype=np.float64)
    for i, entries in enumerate(slot_entries):
        for s_idx, cost, M, feat_sc in entries:
            if cost < cost_mat[i, s_idx]:
                cost_mat[i, s_idx], pose_lookup[(i, s_idx)] = cost, (M, feat_sc)

    chosen = []
    for i, s_idx in zip(*linear_sum_assignment(cost_mat)):
        sh, sw = cutouts[i].rgba.shape[:2]
        M, sc_v = pose_lookup.get((i, s_idx), (all_cands[i][0][0], all_cands[i][0][1]))
        chosen.append((M, *extract_similarity_params(M, sw, sh), sc_v))

    scales = [p[3] for p in chosen if 0.35 <= p[3] <= 2.8]
    med_scale = float(np.median(scales)) if scales else 1.0
    registered, stickers_meta = [], []
    for i, (c, (cb, cm)) in enumerate(zip(cutouts, cut_inputs)):
        M, cx, cy, scale, rot_deg, score = chosen[i]
        scale_anom = abs(scale - med_scale) > 0.15 * max(1e-4, med_scale)
        w_bgr, w_msk = cv2.warpAffine(cb, M, (rw, rh), flags=cv2.INTER_LINEAR), cv2.warpAffine(cm, M, (rw, rh), flags=cv2.INTER_NEAREST)
        ys, xs = np.where(w_msk > 0)
        x0, y0, x1, y1 = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) > 0 else (max(0, int(cx) - 8), max(0, int(cy) - 8), min(rw, int(cx) + 8), min(rh, int(cy) + 8))
        crop_bgr, crop_mask = w_bgr[y0:y1, x0:x1].copy(), w_msk[y0:y1, x0:x1].copy()
        area_ratio, bot_y = float((crop_mask > 0).sum()) / float(max(1, rw * rh)), float(y1) / float(max(1, rh))
        depth_med = float(np.clip(0.65 * bot_y + 0.35 * (float(cy) / float(max(1, rh))), 0.0, 1.0))
        registered.append(RegisteredCrop(c.id, c, round(cx, 2), round(cy, 2), round(scale, 4), round(rot_deg, 2), (x0, y0, x1, y1), round(score, 4), scale_anom, round(depth_med, 4), crop_bgr, crop_mask))
        stickers_meta.append({"id": c.id, "cx_norm": round(cx / max(1, rw), 4), "cy_norm": round(cy / max(1, rh), 4), "bottom_y_norm": round(bot_y, 4), "area_ratio": round(area_ratio, 5), "depth_median": round(depth_med, 4), "scale_anomaly": scale_anom})

    overlap_edges: List[dict] = []
    for i, ri in enumerate(registered):
        ix0, iy0, ix1, iy1 = ri.ref_bbox
        for rj in registered[i + 1 :]:
            jx0, jy0, jx1, jy1 = rj.ref_bbox
            bx0, by0, bx1, by1 = max(ix0, jx0), max(iy0, jy0), min(ix1, jx1), min(iy1, jy1)
            if bx1 <= bx0 or by1 <= by0:
                continue
            inter = (ri.crop_mask[by0 - iy0 : by1 - iy0, bx0 - ix0 : bx1 - ix0] > 0) & (rj.crop_mask[by0 - jy0 : by1 - jy0, bx0 - jx0 : bx1 - jx0] > 0)
            if (ov_px := int(inter.sum())) <= overlap_px_threshold:
                continue
            err_i = _compute_photometric_error(ri, ref_lab, ref_gray, ref_grad, inter, bx0, by0, bx1, by1)
            err_j = _compute_photometric_error(rj, ref_lab, ref_gray, ref_grad, inter, bx0, by0, bx1, by1)
            conf = math.tanh(abs(err_i - err_j) / 0.08) * min(1.0, float(ov_px) / 400.0)
            overlap_edges.append({"pair": [ri.id, rj.id], "winner": ri.id if err_i <= err_j else rj.id, "conf": round(float(conf), 4), "overlap_px": ov_px, "err_i": round(err_i, 4), "err_j": round(err_j, 4)})
    return RegistrationOutput(stickers_meta=stickers_meta, overlap_edges=overlap_edges, registered=registered)
