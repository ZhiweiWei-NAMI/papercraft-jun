#!/usr/bin/env python3
"""Generate 5 synthetic golden test scenes (15-30 stickers each) with ground-truth
BBoxes, 4-DoF transforms, occlusion overlap graph, and layer IDs into
fixtures/golden_scenes/ while keeping total disk size < 30 MB.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_ROOT = ROOT / "fixtures" / "golden_scenes"

SCENES_CONFIG = [
    {"slug": "scene_01_coffee_16", "title": "咖啡角工坊", "n_stickers": 16, "n_layers": 5, "seed": 101},
    {"slug": "scene_02_bakery_20", "title": "街角面包屋", "n_stickers": 20, "n_layers": 5, "seed": 202},
    {"slug": "scene_03_bookshop_24", "title": "旧书花房", "n_stickers": 24, "n_layers": 6, "seed": 303},
    {"slug": "scene_04_station_28", "title": "森林车站", "n_stickers": 28, "n_layers": 6, "seed": 404},
    {"slug": "scene_05_kitchen_30", "title": "深夜食堂", "n_stickers": 30, "n_layers": 6, "seed": 505},
]

SHEET_W, SHEET_H = 1600, 1200
REF_W, REF_H = 1280, 960


def _draw_sticker_patch(rng: np.random.Generator, size: int, shape_kind: int) -> Tuple[np.ndarray, np.ndarray]:
    """Create a synthetic crisp textured sticker (BGRA) with rich local features for keypoint matching."""
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    mask = np.zeros((size, size), dtype=np.uint8)
    c = size // 2
    r = int(size * 0.38)

    if shape_kind == 0:
        cv2.circle(mask, (c, c), r, 255, -1)
    elif shape_kind == 1:
        cv2.rectangle(mask, (c - r, c - int(r * 0.78)), (c + r, c + int(r * 0.78)), 255, -1)
    elif shape_kind == 2:
        pts = np.array([
            [c, c - r],
            [c + r, c + int(r * 0.7)],
            [c - r, c + int(r * 0.7)],
        ], dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
    else:
        cv2.ellipse(mask, (c, c), (r, int(r * 0.72)), 0, 0, 360, 255, -1)

    base_bgr = rng.integers(60, 235, size=(3,), dtype=np.int32)
    accent_bgr = rng.integers(40, 245, size=(3,), dtype=np.int32)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[:, :] = base_bgr.astype(np.uint8)

    # Rich internal stripes/dots/edges for SIFT/ALIKED/SSIM registration & occlusion contrast
    for k in range(6):
        p1 = tuple(int(v) for v in rng.integers(size // 5, size * 4 // 5, size=2))
        p2 = tuple(int(v) for v in rng.integers(size // 5, size * 4 // 5, size=2))
        col = tuple(int(v) for v in np.clip(accent_bgr + rng.integers(-40, 40, size=3), 20, 250))
        cv2.line(canvas, p1, p2, col, thickness=int(rng.integers(3, 8)))
    for k in range(5):
        center = tuple(int(v) for v in rng.integers(size // 4, size * 3 // 4, size=2))
        rad = int(rng.integers(6, max(8, size // 8)))
        col = tuple(int(v) for v in rng.integers(30, 245, size=3))
        cv2.circle(canvas, center, rad, col, -1)

    # Thick dark ink border around sticker contour
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, contours, -1, (48, 36, 32), thickness=4)

    rgba[:, :, :3] = canvas
    rgba[:, :, 3] = mask
    return rgba, mask


def _composite_rgba(dst_bgr: np.ndarray, src_rgba: np.ndarray, cx: float, cy: float, scale: float, rot_deg: float) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Warp src_rgba into dst_bgr via 4-DoF similarity transform and return binary mask + tight BBox."""
    h_s, w_s = src_rgba.shape[:2]
    h_d, w_d = dst_bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w_s / 2.0, h_s / 2.0), -rot_deg, scale)
    M[0, 2] += cx - w_s / 2.0
    M[1, 2] += cy - h_s / 2.0

    warped = cv2.warpAffine(src_rgba, M, (w_d, h_d), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    alpha = warped[:, :, 3:4].astype(np.float32) / 255.0
    dst_bgr[:] = np.round(dst_bgr.astype(np.float32) * (1.0 - alpha) + warped[:, :, :3].astype(np.float32) * alpha).astype(np.uint8)

    bin_mask = (warped[:, :, 3] >= 128).astype(np.uint8)
    ys, xs = np.where(bin_mask > 0)
    if len(xs) == 0:
        return bin_mask, (0, 0, 0, 0)
    return bin_mask, (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def generate_scene(cfg: dict) -> dict:
    rng = np.random.default_rng(cfg["seed"])
    scene_dir = OUT_ROOT / cfg["slug"]
    scene_dir.mkdir(parents=True, exist_ok=True)

    n = cfg["n_stickers"]
    n_layers = cfg["n_layers"]

    # Sheet background (clean off-white sticker sheet)
    sheet_img = np.full((SHEET_H, SHEET_W, 3), 248, dtype=np.uint8)
    # Reference diorama background (warm cream paper)
    ref_img = np.full((REF_H, REF_W, 3), 236, dtype=np.uint8)

    cols = math.ceil(math.sqrt(n * (SHEET_W / SHEET_H)))
    rows = math.ceil(n / cols)
    cell_w = SHEET_W // cols
    cell_h = SHEET_H // rows

    stickers_gt: List[dict] = []
    ref_masks: Dict[int, np.ndarray] = {}

    for i in range(n):
        sid = i + 1
        layer_id = min(n_layers - 1, (i * n_layers) // n)
        render_order = i
        patch_size = int(rng.integers(140, 210))
        rgba, _ = _draw_sticker_patch(rng, patch_size, i % 4)

        # Place neatly on sheet grid with small jitter
        r_idx = i // cols
        c_idx = i % cols
        sx = c_idx * cell_w + cell_w // 2 + int(rng.integers(-12, 13))
        sy = r_idx * cell_h + cell_h // 2 + int(rng.integers(-12, 13))

        # Paste onto sheet (scale=1.0, rot=0.0)
        x0 = max(0, sx - patch_size // 2)
        y0 = max(0, sy - patch_size // 2)
        x1 = min(SHEET_W, x0 + patch_size)
        y1 = min(SHEET_H, y0 + patch_size)
        pw, ph = x1 - x0, y1 - y0
        crop = rgba[:ph, :pw]
        a = crop[:, :, 3:4].astype(np.float32) / 255.0
        sheet_roi = sheet_img[y0:y1, x0:x1].astype(np.float32)
        sheet_img[y0:y1, x0:x1] = np.round(sheet_roi * (1.0 - a) + crop[:, :, :3].astype(np.float32) * a).astype(np.uint8)

        # Find tight sheet bbox
        ys, xs = np.where(crop[:, :, 3] >= 128)
        sheet_bbox = [int(x0 + xs.min()), int(y0 + ys.min()), int(x0 + xs.max() + 1), int(y0 + ys.max() + 1)]

        # Place on reference diorama with intentional overlap across consecutive layers
        cx = float(rng.uniform(220, REF_W - 220))
        cy = float(180 + (layer_id / max(1, n_layers - 1)) * (REF_H - 360) + rng.uniform(-70, 70))
        scale = float(rng.uniform(0.85, 1.35))
        rot_deg = float(rng.uniform(-22.0, 22.0))

        # Encourage controlled pairwise overlaps with previous sticker ~45% of the time
        if i > 0 and rng.random() < 0.45:
            prev = stickers_gt[int(rng.integers(max(0, i - 3), i))]
            cx = float(np.clip(prev["transform"]["cx"] + rng.uniform(-65, 65), 140, REF_W - 140))
            cy = float(np.clip(prev["transform"]["cy"] + rng.uniform(-55, 55), 140, REF_H - 140))

        ref_mask, ref_bbox = _composite_rgba(ref_img, rgba, cx, cy, scale, rot_deg)
        ref_masks[sid] = ref_mask

        stickers_gt.append(
            {
                "id": sid,
                "layer_id": layer_id,
                "render_order": render_order,
                "sheet_bbox": sheet_bbox,
                "ref_bbox": list(ref_bbox),
                "transform": {
                    "cx": round(cx, 2),
                    "cy": round(cy, 2),
                    "scale": round(scale, 4),
                    "rotation_deg": round(rot_deg, 2),
                },
            }
        )

    # Ground-truth pairwise overlap DAG edges (render_order winner > loser)
    overlap_edges: List[dict] = []
    for a_idx in range(n):
        for b_idx in range(a_idx + 1, n):
            sa = stickers_gt[a_idx]
            sb = stickers_gt[b_idx]
            inter = int(np.logical_and(ref_masks[sa["id"]] > 0, ref_masks[sb["id"]] > 0).sum())
            if inter > 64:
                winner, loser = (sb["id"], sa["id"]) if sb["render_order"] > sa["render_order"] else (sa["id"], sb["id"])
                overlap_edges.append({
                    "pair": [sa["id"], sb["id"]],
                    "winner": winner,
                    "loser": loser,
                    "overlap_px": inter,
                })

    sheet_path = scene_dir / "sheet_0.webp"
    ref_path = scene_dir / "reference.webp"
    gt_path = scene_dir / "ground_truth.json"

    cv2.imwrite(str(sheet_path), sheet_img, [cv2.IMWRITE_WEBP_QUALITY, 90])
    cv2.imwrite(str(ref_path), ref_img, [cv2.IMWRITE_WEBP_QUALITY, 90])

    gt = {
        "scene_id": cfg["slug"],
        "title": cfg["title"],
        "sheet_size": [SHEET_W, SHEET_H],
        "reference_size": [REF_W, REF_H],
        "n_layers": n_layers,
        "stickers": stickers_gt,
        "overlap_edges": overlap_edges,
    }
    gt_path.write_text(json.dumps(gt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    total_kb = (sheet_path.stat().st_size + ref_path.stat().st_size + gt_path.stat().st_size) / 1024
    return {
        "slug": cfg["slug"],
        "stickers": n,
        "overlap_edges": len(overlap_edges),
        "size_kb": round(total_kb, 1),
    }


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summaries = [generate_scene(cfg) for cfg in SCENES_CONFIG]
    index_path = OUT_ROOT / "index.json"
    index_path.write_text(json.dumps({"scenes": summaries}, indent=2) + "\n", encoding="utf-8")
    total_kb = sum(s["size_kb"] for s in summaries)
    print(f"Generated {len(summaries)} golden scenes in {OUT_ROOT} (total {total_kb / 1024:.2f} MB):")
    for s in summaries:
        print(f"  - {s['slug']}: {s['stickers']} stickers, {s['overlap_edges']} overlap edges, {s['size_kb']} KB")


if __name__ == "__main__":
    main()
