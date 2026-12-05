#!/usr/bin/env python3
"""Run local zero-LLM GPU neural diorama reconstruction on real photos and simulated kits."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.services.neural_diorama import NeuralDioramaResult, _save_jpeg_under_500kb, run_neural_diorama_pipeline
from backend.workers.model_registry import CVEngineMode, LicenseMode, ModelRegistry

DEFAULT_KITS: List[Dict[str, Any]] = [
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
    {
        "slug": "sim-paris-patisserie",
        "title": "巴黎转角甜品花房",
        "dir": ROOT / "fixtures" / "real_sim" / "kit_02_paris_patisserie",
        "reference": ["reference.jpg", "reference.png"],
        "blank": ["scene_card_blank.jpg", "scene_card_blank.png"],
        "sheets": [["sheet_1.jpg", "sheet_1.png"]],
    },
    {
        "slug": "sim-attic-atelier",
        "title": "阁楼画室与星象书房",
        "dir": ROOT / "fixtures" / "real_sim" / "kit_03_attic_atelier",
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


def _export_atlas_jpeg_preview(webp_path: Path, dst_jpg: Path) -> None:
    """Render RGBA atlas over warm studio #E8DECA background as <500 KB JPEG preview."""
    rgba = np.array(Image.open(webp_path).convert("RGBA"))
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
    bg = np.array([232.0, 222.0, 202.0], dtype=np.float32)[None, None, :]
    comp_rgb = np.clip(np.round(bg * (1.0 - a) + rgba[:, :, :3].astype(np.float32) * a), 0, 255).astype(np.uint8)
    _save_jpeg_under_500kb(dst_jpg, cv2.cvtColor(comp_rgb, cv2.COLOR_RGB2BGR), max_side=1400, quality=85)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-LLM local GPU diorama pipeline on real kits")
    parser.add_argument(
        "--kits",
        nargs="*",
        default=None,
        help="Optional subset of kit slugs (default: all available kits)",
    )
    parser.add_argument("--bundles-root", default=str(ROOT / "data" / "bundles"))
    parser.add_argument("--screenshots-dir", default=None, help="Optional dir to copy <1MB JPEG diagnostic images")
    parser.add_argument("--license-mode", default=os.getenv("LICENSE_MODE", "nonprofit"))
    args = parser.parse_args()

    bundles_root = Path(args.bundles_root).resolve()
    bundles_root.mkdir(parents=True, exist_ok=True)
    ss_dir = Path(args.screenshots_dir).resolve() if args.screenshots_dir else None
    if ss_dir is not None:
        ss_dir.mkdir(parents=True, exist_ok=True)

    lic = LicenseMode.COMMERCIAL if args.license_mode.strip().lower() == "commercial" else LicenseMode.NONPROFIT
    ModelRegistry.reset_for_tests()
    reg = ModelRegistry(engine_mode=CVEngineMode.GPU, license_mode=lic)

    summary_rows: List[Dict[str, Any]] = []
    try:
        for cfg in DEFAULT_KITS:
            slug = cfg["slug"]
            if args.kits and slug not in args.kits:
                continue
            kit_dir: Path = cfg["dir"]
            ref_path = _pick_existing(kit_dir, cfg["reference"])
            blank_path = _pick_existing(kit_dir, cfg["blank"])
            sheet_paths = [p for cands in cfg["sheets"] if (p := _pick_existing(kit_dir, cands)) is not None]
            if ref_path is None or blank_path is None or len(sheet_paths) != len(cfg["sheets"]):
                print(f"[SKIP] {slug}: missing input files in {kit_dir}")
                continue

            out_dir = bundles_root / slug
            res: NeuralDioramaResult = run_neural_diorama_pipeline(
                reference_path=ref_path,
                blank_card_path=blank_path,
                sheet_paths=sheet_paths,
                output_dir=out_dir,
                scene_id=slug,
                share_code=slug.replace("-", "")[:10],
                title=cfg["title"],
                public_bundle_prefix="/bundles",
                registry=reg,
                save_diagnostics=True,
                unload_after=False,
            )
            m = res.metrics
            print(
                f"[{slug}] canvas={m.canvas_w}x{m.canvas_h} | extracted={m.extracted_stickers} "
                f"| matched={m.matched_stickers}/{m.extracted_stickers} (mean={m.mean_match_score:.3f}, fg_cov={m.mean_fg_diff_coverage:.3f}, "
                f"s_global={m.s_global:.3f}, ssim={m.global_ssim:.4f}, dE={m.mean_lab_de:.2f}) "
                f"| layers={m.layer_counts} | edges={m.overlap_edges_count} (mfas_broken={m.mfas_broken_edges}) "
                f"| bundle={m.bundle_total_bytes / (1024*1024):.2f}MB (sdf={m.sdf_contour_agreement:.4f}) "
                f"| vram_peak={m.vram_peak_mb:.1f}MB | time={m.elapsed_sec:.2f}s"
            )
            for rm in m.round_metrics:
                print(
                    f"  [round {rm['round']}] placed={rm['matched_total']} (+{rm['new_placed']}) "
                    f"| ssim={rm['global_ssim']:.4f} | mean_dE={rm['mean_lab_de']:.2f}"
                )
            for lm in m.layer_metrics:
                print(
                    f"  [layer<=L{lm['up_to_layer']}] cum={lm['cumulative_stickers']} "
                    f"| ssim={lm['global_ssim']:.4f} | mean_dE={lm['mean_lab_de']:.2f}"
                )
            if ss_dir is not None:
                for key in ("reconstructed", "registration", "exploded", "depth", "cutouts"):
                    src = res.diagnostics.get(key)
                    if src and src.exists():
                        shutil.copy2(src, ss_dir / f"{slug}_{key}.jpg")
                for idx_a, p in enumerate(res.pack_result.color_atlas_paths):
                    if p.exists():
                        _export_atlas_jpeg_preview(p, ss_dir / f"{slug}_atlas_{idx_a}.jpg")

            summary_rows.append(
                {
                    "slug": slug,
                    "title": cfg["title"],
                    "canvas": [m.canvas_w, m.canvas_h],
                    "models_loaded": m.models_loaded,
                    "vram_allocated_mb": m.vram_allocated_mb,
                    "vram_peak_mb": m.vram_peak_mb,
                    "extracted_stickers": m.extracted_stickers,
                    "matched_stickers": m.matched_stickers,
                    "s_global": m.s_global,
                    "global_ssim": m.global_ssim,
                    "mean_lab_de": m.mean_lab_de,
                    "mean_match_score": m.mean_match_score,
                    "mean_fg_diff_coverage": m.mean_fg_diff_coverage,
                    "layer_counts": m.layer_counts,
                    "overlap_edges": m.overlap_edges_count,
                    "mfas_broken": m.mfas_broken_edges,
                    "bundle_mb": round(m.bundle_total_bytes / (1024 * 1024), 3),
                    "sdf_agree": m.sdf_contour_agreement,
                    "elapsed_sec": m.elapsed_sec,
                    "round_metrics": m.round_metrics,
                    "layer_metrics": m.layer_metrics,
                    "manifest_path": str(out_dir / "manifest.json"),
                }
            )
    finally:
        reg.unload_all()
        ModelRegistry.reset_for_tests()

    (bundles_root / "neural_run_summary.json").write_text(
        json.dumps(summary_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
