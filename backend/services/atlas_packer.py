"""MaxRects RGBA + half-resolution R8 SDF atlas packer (<= 6 MB bundle)."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from backend.schemas.scene import AtlasRect
from backend.services.cutout import CutoutSticker
from backend.services.cv_utils import signed_dist_from_alpha
from backend.services.harmonize import bleed_rgba_margins, unsharp_mask_luma

MAX_ATLAS_DIM = 4096
DEFAULT_PADDING = 4
DEFAULT_SDF_SPREAD_FULL_PX = 32.0


@dataclass
class PackedAtlasItem:
    sticker_id: int
    atlas_rect: AtlasRect


@dataclass
class AtlasPackResult:
    color_atlas_paths: List[Path]
    sdf_atlas_paths: List[Path]
    atlas_rects: Dict[int, AtlasRect]
    total_bytes: int
    sdf_contour_agreement: float


class _MaxRectsBin:
    """MaxRects Best-Short-Side-Fit (BSSF) 2D bin packer."""

    def __init__(self, width: int, height: int) -> None:
        self.free_rects: List[Tuple[int, int, int, int]] = [(0, 0, width, height)]

    def insert(self, rw: int, rh: int) -> Optional[Tuple[int, int]]:
        best_score, best_pos = (10**9, 10**9), None
        for fx, fy, fw, fh in self.free_rects:
            if fw >= rw and fh >= rh and (sc := tuple(sorted((fw - rw, fh - rh)))) < best_score:
                best_score, best_pos = sc, (fx, fy)
        if best_pos is None:
            return None
        ux, uy = best_pos
        new_free: List[Tuple[int, int, int, int]] = []
        for fx, fy, fw, fh in self.free_rects:
            if not (ux < fx + fw and ux + rw > fx and uy < fy + fh and uy + rh > fy):
                new_free.append((fx, fy, fw, fh))
                continue
            for rect in ((fx, fy, ux - fx, fh), (ux + rw, fy, fx + fw - (ux + rw), fh), (fx, fy, fw, uy - fy), (fx, uy + rh, fw, fy + fh - (uy + rh))):
                if rect[2] > 0 and rect[3] > 0:
                    new_free.append(rect)
        self.free_rects = [
            a for i, a in enumerate(new_free)
            if not any(i != j and a[0] >= b[0] and a[1] >= b[1] and a[0] + a[2] <= b[0] + b[2] and a[1] + a[3] <= b[1] + b[3] for j, b in enumerate(new_free))
        ]
        return best_pos


def _choose_atlas_size(items: Sequence[Tuple[int, int, int]]) -> int:
    total_area = sum((w + DEFAULT_PADDING * 2) * (h + DEFAULT_PADDING * 2) for _, w, h in items)
    ordered = sorted(items, key=lambda it: -max(it[1], it[2]))
    for dim in (1024, 2048, 4096):
        if dim * dim >= total_area * 1.25:
            packer = _MaxRectsBin(dim, dim)
            if all(packer.insert(w + DEFAULT_PADDING * 2, h + DEFAULT_PADDING * 2) is not None for _, w, h in ordered):
                return dim
    return MAX_ATLAS_DIM


def _compute_slot_sdf_full(alpha_slot: np.ndarray, spread_px: float = DEFAULT_SDF_SPREAD_FULL_PX) -> np.ndarray:
    """Compute float32 normalized SDF in [0, 1] at FULL color resolution with 0.5 exact contour."""
    return (0.5 + np.clip(signed_dist_from_alpha(alpha_slot) / spread_px, -1.0, 1.0) * 0.5).astype(np.float32)


def pack_atlases(
    cutouts: Sequence[CutoutSticker], output_dir: Path, *, padding: int = DEFAULT_PADDING, webp_quality: int = 90
) -> AtlasPackResult:
    """Pack RGBA cutouts into 1-2 color atlases (WebP + optional KTX2) & 1/2-res R8 SDF PNG."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if not cutouts:
        return AtlasPackResult([], [], {}, 0, 1.0)

    items = [(c.id, c.rgba.shape[1], c.rgba.shape[0]) for c in cutouts]
    cutout_by_id = {c.id: c for c in cutouts}
    atlas_dim = _choose_atlas_size(items)
    bins: List[_MaxRectsBin] = [_MaxRectsBin(atlas_dim, atlas_dim)]
    placements: List[Tuple[int, int, int, int]] = []

    for sid, sw, sh in sorted(items, key=lambda it: (-max(it[1], it[2]), -it[1] * it[2])):
        pw, ph = sw + padding * 2, sh + padding * 2
        if pw > atlas_dim or ph > atlas_dim:
            raise ValueError(f"Sticker {sid} ({sw}x{sh}) exceeds max atlas dim {atlas_dim}")
        placed_pos = next(((bi, p[0], p[1]) for bi, b in enumerate(bins) if (p := b.insert(pw, ph)) is not None), None)
        if placed_pos is None:
            new_bin = _MaxRectsBin(atlas_dim, atlas_dim)
            if (p := new_bin.insert(pw, ph)) is None:
                raise RuntimeError(f"Failed to pack sticker {sid} into fresh {atlas_dim}x{atlas_dim} bin")
            placed_pos = (len(bins), p[0], p[1])
            bins.append(new_bin)
        placements.append((sid, *placed_pos))

    color_canvases = [np.zeros((atlas_dim, atlas_dim, 4), dtype=np.uint8) for _ in bins]
    sdf_canvases = [np.zeros((atlas_dim, atlas_dim), dtype=np.float32) for _ in bins]
    atlas_rects: Dict[int, AtlasRect] = {}
    for sid, b_idx, px, py in placements:
        c = cutout_by_id[sid]
        sh, sw = c.rgba.shape[:2]
        slot = np.zeros((sh + padding * 2, sw + padding * 2, 4), dtype=np.uint8)
        slot[padding : padding + sh, padding : padding + sw] = c.rgba
        slot = bleed_rgba_margins(slot, radius=max(4, padding))
        sl = (slice(py, py + sh + padding * 2), slice(px, px + sw + padding * 2))
        color_canvases[b_idx][sl] = slot
        sdf_canvases[b_idx][sl] = _compute_slot_sdf_full(slot[:, :, 3])
        atlas_rects[sid] = AtlasRect(atlas_index=b_idx, u=(px + padding) / float(atlas_dim), v=(py + padding) / float(atlas_dim), w=sw / float(atlas_dim), h=sh / float(atlas_dim), pixel_w=sw, pixel_h=sh)

    color_paths, sdf_paths, agreements = [], [], []
    toktx_bin, half_dim = shutil.which("toktx"), atlas_dim // 2
    for b_idx in range(len(bins)):
        rgba = unsharp_mask_luma(color_canvases[b_idx])
        webp_path = output_dir / f"color_atlas_{b_idx}.webp"
        Image.fromarray(rgba, mode="RGBA").save(webp_path, format="WEBP", quality=webp_quality, method=4, exact=True)
        if toktx_bin:
            png_tmp, ktx2_path = output_dir / f"_tmp_color_{b_idx}.png", output_dir / f"color_atlas_{b_idx}.ktx2"
            Image.fromarray(rgba, mode="RGBA").save(png_tmp, format="PNG")
            subprocess.run([toktx_bin, "--t2", "--encode", "uastc", "--zcmp", "10", str(ktx2_path), str(png_tmp)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            png_tmp.unlink(missing_ok=True)
        color_paths.append(webp_path)
        sdf_u8 = np.clip(np.round(cv2.resize(sdf_canvases[b_idx], (half_dim, half_dim), interpolation=cv2.INTER_LINEAR) * 255.0), 0, 255).astype(np.uint8)
        sdf_path = output_dir / f"sdf_atlas_{b_idx}.png"
        cv2.imwrite(str(sdf_path), sdf_u8)
        sdf_paths.append(sdf_path)
        alpha_half = cv2.resize(rgba[:, :, 3].astype(np.float32) / 255.0, (half_dim, half_dim), interpolation=cv2.INTER_LINEAR)
        agreements.append(float(np.mean((alpha_half >= 0.5) == (sdf_u8 >= 128))))

    return AtlasPackResult(color_paths, sdf_paths, atlas_rects, sum(p.stat().st_size for p in color_paths + sdf_paths), min(agreements) if agreements else 1.0)
