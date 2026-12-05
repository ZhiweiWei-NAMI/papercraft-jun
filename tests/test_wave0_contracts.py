"""Wave 0 contract tests: Schema validation, mock bundle RGBA+SDF integrity, golden fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from backend.schemas.scene import SceneManifest

ROOT = Path(__file__).resolve().parent.parent


def test_mock_manifest_schema_and_atlases() -> None:
    manifest_path = ROOT / "frontend" / "public" / "mock" / "manifest.json"
    assert manifest_path.exists(), "Mock manifest.json missing"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = SceneManifest.model_validate(data)

    assert len(manifest.layers) == 5
    assert len(manifest.stickers) == 16
    assert [s.render_order for s in manifest.stickers] == list(range(16))

    webp_path = ROOT / "frontend" / "public" / "mock" / "color_atlas_0.webp"
    png_path = ROOT / "frontend" / "public" / "mock" / "color_atlas_0.png"
    sdf_path = ROOT / "frontend" / "public" / "mock" / "sdf_atlas_0.png"
    assert webp_path.exists() and png_path.exists() and sdf_path.exists()

    color = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
    assert color is not None and color.shape == (2048, 2048, 4)

    sdf = cv2.imread(str(sdf_path), cv2.IMREAD_UNCHANGED)
    assert sdf is not None and sdf.shape == (1024, 1024)
    assert sdf.dtype == np.uint8
    # Contour sits at 128/255 (~0.5); verify both inside (>128), outside (<128), and contour band exist
    assert int(sdf.min()) < 100
    assert int(sdf.max()) > 155
    assert int(((sdf >= 122) & (sdf <= 134)).sum()) > 1000


def test_golden_fixtures_integrity() -> None:
    fixtures_dir = ROOT / "fixtures" / "golden_scenes"
    index_path = fixtures_dir / "index.json"
    assert index_path.exists()
    index = json.loads(index_path.read_text(encoding="utf-8"))
    scenes = index["scenes"]
    assert len(scenes) == 5

    total_bytes = sum(p.stat().st_size for p in fixtures_dir.rglob("*") if p.is_file())
    assert total_bytes < 30 * 1024 * 1024, f"Golden fixtures too large: {total_bytes} bytes"

    for s in scenes:
        gt = json.loads((fixtures_dir / s["slug"] / "ground_truth.json").read_text(encoding="utf-8"))
        assert 15 <= len(gt["stickers"]) <= 30
        assert len(gt["overlap_edges"]) > 0
