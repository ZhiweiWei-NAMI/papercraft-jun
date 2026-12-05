# ============================================================================
# PaperCraft Diorama · WJ (AI-Evolved Original Project / 基于 AI 演化的原创项目)
# 欢迎个人学习、技术交流与研究使用；未经授权请勿用于商业用途。详见 NOTICE.md。
# ============================================================================
"""Core GPU vision model wrappers (BiRefNet, ALIKED+LightGlue, DINOv2, Depth Anything V2)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.services.cutout import CutoutSticker
from backend.services.cv_utils import alpha_blend_bgr, extract_similarity_params, resize_max_side
from backend.services.diorama.common import _IMAGENET_MEAN, _IMAGENET_STD, _PAPER_PAD_BGR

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
