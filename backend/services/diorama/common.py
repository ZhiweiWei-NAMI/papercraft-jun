# ============================================================================
# PaperCraft Diorama · WJ (AI-Evolved Original Project / 基于 AI 演化的原创项目)
# 欢迎个人学习、技术交流与研究使用；未经授权请勿用于商业用途。详见 NOTICE.md。
# ============================================================================
"""Shared constants, metrics dataclasses, and geometry helpers for the neural diorama package."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from backend.schemas.scene import SceneManifest
from backend.services.atlas_packer import AtlasPackResult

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


def _nms_seeds(seeds: Sequence[Tuple[float, float, float, float, float]], *, dist_px: float = 18.0, scale_tol: Optional[float] = None, max_k: int = 8) -> List[Tuple[float, float, float, float, float]]:
    out: List[Tuple[float, float, float, float, float]] = []
    for s in sorted(seeds, key=lambda x: -x[0]):
        if not any(math.hypot(s[1] - u[1], s[2] - u[2]) < dist_px and (scale_tol is None or abs(s[3] - u[3]) <= scale_tol) for u in out):
            out.append(s)
            if len(out) >= max_k:
                break
    return out
