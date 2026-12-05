"""End-to-end CV pipeline test in CV_ENGINE=lite mode (controlled diorama + golden fixtures)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

from backend.schemas.scene import LayerMeta, SceneManifest, StickerNode, Transform2D
from backend.services.atlas_packer import pack_atlases
from backend.services.cutout import extract_cutouts_from_sheet
from backend.services.layer_validator import solve_layers_fallback
from backend.services.register import register_and_extract_evidence
from backend.workers.model_registry import CVEngineMode, LicenseMode, ModelRegistry

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_DIR = ROOT / "fixtures" / "golden_scenes"


def _bbox_iou(a: Tuple[int, int, int, int], b: Sequence[int]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = float((ix1 - ix0) * (iy1 - iy0))
    union = float((ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter)
    return inter / max(1.0, union)


def _ang_diff_deg(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def _expected_cutout_center_in_ref(cutout_bbox: Tuple[int, int, int, int], gs: dict) -> Tuple[float, float]:
    """Adjust GT patch-center transform for asymmetric shapes (e.g. triangles) using sheet_bbox center."""
    gx = float(gs["transform"]["cx"])
    gy = float(gs["transform"]["cy"])
    # Notice: for symmetric shapes (circle, rect, ellipse) cutout bbox center == patch center.
    # For triangle (id % 4 == 3), tight bbox top=-r, bottom=+0.7r so bbox center is -0.15*r above patch center.
    if gs["id"] % 4 == 3:
        bw = cutout_bbox[2] - cutout_bbox[0]
        r_est = bw / 2.0
        dy_local = -0.15 * r_est
        sc = float(gs["transform"]["scale"])
        rad = math.radians(float(gs["transform"]["rotation_deg"]))
        gx += -sc * dy_local * math.sin(rad)
        gy += sc * dy_local * math.cos(rad)
    return gx, gy


def _build_realistic_diorama(out_dir: Path, seed: int = 777, n_stickers: int = 20) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Create a realistic 20-sticker, 5-layer diorama where partial overlaps preserve >=45% visibility."""
    rng = np.random.default_rng(seed)
    sw, sh = 1600, 1200
    rw, rh = 1280, 960
    sheet = np.full((sh, sw, 3), 248, dtype=np.uint8)
    ref = np.full((rh, rw, 3), 236, dtype=np.uint8)

    cols, rows = 5, 4
    cw, ch = sw // cols, sh // rows
    stickers_gt = []
    masks: Dict[int, np.ndarray] = {}

    for i in range(n_stickers):
        sid = i + 1
        layer_id = min(4, i // 4)
        ps = 176
        rgba = np.zeros((ps, ps, 4), dtype=np.uint8)
        msk = np.zeros((ps, ps), dtype=np.uint8)
        c, r = ps // 2, int(ps * 0.38)
        if i % 2 == 0:
            cv2.circle(msk, (c, c), r, 255, -1)
        else:
            cv2.rectangle(msk, (c - r, c - int(r * 0.8)), (c + r, c + int(r * 0.8)), 255, -1)

        art = np.zeros((ps, ps, 3), dtype=np.uint8)
        art[:, :] = rng.integers(65, 225, size=3, dtype=np.uint8)
        for _ in range(7):
            p1 = tuple(int(v) for v in rng.integers(ps // 5, ps * 4 // 5, size=2))
            p2 = tuple(int(v) for v in rng.integers(ps // 5, ps * 4 // 5, size=2))
            cv2.line(art, p1, p2, tuple(int(v) for v in rng.integers(30, 245, size=3)), 5)
        for _ in range(5):
            pt = tuple(int(v) for v in rng.integers(ps // 4, ps * 3 // 4, size=2))
            cv2.circle(art, pt, int(rng.integers(8, 20)), tuple(int(v) for v in rng.integers(30, 245, size=3)), -1)
        cnts, _ = cv2.findContours(msk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(art, cnts, -1, (40, 32, 28), 4)
        rgba[:, :, :3] = art
        rgba[:, :, 3] = msk

        # Paste onto sheet grid
        r_i, c_i = i // cols, i % cols
        sx = c_i * cw + cw // 2
        sy = r_i * ch + ch // 2
        x0, y0 = sx - ps // 2, sy - ps // 2
        a = msk[:, :, None].astype(np.float32) / 255.0
        sheet[y0 : y0 + ps, x0 : x0 + ps] = np.round(
            sheet[y0 : y0 + ps, x0 : x0 + ps].astype(np.float32) * (1.0 - a) + art.astype(np.float32) * a
        ).astype(np.uint8)
        ys, xs = np.where(msk > 0)
        sheet_bbox = [int(x0 + xs.min()), int(y0 + ys.min()), int(x0 + xs.max() + 1), int(y0 + ys.max() + 1)]

        # Place on 5x4 grid in reference with controlled 15-40% neighbor overlaps
        gc = i % 5
        gr = i // 5
        cx = float(180 + gc * 220 + rng.uniform(-35, 35))
        cy = float(170 + gr * 200 + rng.uniform(-25, 25))
        if i > 0 and i % 2 == 1:
            # Intentional controlled partial overlap (~70px offset so >=50% stays visible)
            prev = stickers_gt[-1]
            cx = float(np.clip(prev["transform"]["cx"] + rng.choice([-78, 78]), 150, rw - 150))
            cy = float(np.clip(prev["transform"]["cy"] + rng.uniform(-30, 30), 150, rh - 150))

        scale = float(rng.uniform(0.90, 1.25))
        rot_deg = float(rng.uniform(-18.0, 18.0))
        M = cv2.getRotationMatrix2D((ps / 2.0, ps / 2.0), -rot_deg, scale)
        M[0, 2] += cx - ps / 2.0
        M[1, 2] += cy - ps / 2.0
        warped = cv2.warpAffine(rgba, M, (rw, rh), flags=cv2.INTER_LINEAR)
        wa = warped[:, :, 3:4].astype(np.float32) / 255.0
        ref[:] = np.round(ref.astype(np.float32) * (1.0 - wa) + warped[:, :, :3].astype(np.float32) * wa).astype(np.uint8)
        masks[sid] = (warped[:, :, 3] >= 128).astype(np.uint8)

        stickers_gt.append({
            "id": sid,
            "layer_id": layer_id,
            "render_order": i,
            "sheet_bbox": sheet_bbox,
            "transform": {"cx": cx, "cy": cy, "scale": scale, "rotation_deg": rot_deg},
        })

    overlap_edges = []
    for i in range(n_stickers):
        for j in range(i + 1, n_stickers):
            inter = int(np.logical_and(masks[i + 1] > 0, masks[j + 1] > 0).sum())
            if inter > 64:
                overlap_edges.append({"pair": [i + 1, j + 1], "winner": j + 1, "loser": i + 1, "overlap_px": inter})

    return sheet, ref, {"title": "午后森林书屋", "stickers": stickers_gt, "overlap_edges": overlap_edges}


def test_model_registry_lite_and_vram_budgets() -> None:
    ModelRegistry.reset_for_tests()
    reg_lite = ModelRegistry(engine_mode=CVEngineMode.LITE, license_mode=LicenseMode.NONPROFIT)
    reg_lite.ensure_loaded()
    assert reg_lite.vram_allocated_mb() == 0.0
    assert reg_lite.estimated_vram_gb() == 0.0

    reg_np = ModelRegistry(engine_mode=CVEngineMode.GPU, license_mode=LicenseMode.NONPROFIT)
    assert reg_np.estimated_vram_gb() <= 18.0

    reg_com = ModelRegistry(engine_mode=CVEngineMode.GPU, license_mode=LicenseMode.COMMERCIAL)
    assert reg_com.estimated_vram_gb() <= 18.0
    ModelRegistry.reset_for_tests()


def test_cv_pipeline_lite_controlled_diorama_gates(tmp_path: Path) -> None:
    """Verify full Wave 1B quantitative gates on a realistic 20-sticker overlapping diorama."""
    ModelRegistry.reset_for_tests()
    reg = ModelRegistry(engine_mode=CVEngineMode.LITE)
    reg.ensure_loaded()

    sheet_bgr, ref_bgr, gt = _build_realistic_diorama(tmp_path)
    t0 = time.perf_counter()
    cutouts = extract_cutouts_from_sheet(sheet_bgr, sheet_index=0, strip_white_border=False, registry=reg)
    reg_out = register_and_extract_evidence(cutouts, ref_bgr, registry=reg)
    layering = solve_layers_fallback(reg_out.stickers_meta, reg_out.overlap_edges, scene_title=gt["title"])
    pack_res = pack_atlases(cutouts, tmp_path / "bundle")
    elapsed = time.perf_counter() - t0

    ref_h, ref_w = ref_bgr.shape[:2]
    reg_by_id = {r.id: r for r in reg_out.registered}
    manifest = SceneManifest(
        scene_id="controlled-20",
        share_code="ctrl20",
        title=layering.scene_title,
        canvas_w=ref_w,
        canvas_h=ref_h,
        color_atlas_urls=[f"/bundles/ctrl20/{p.name}" for p in pack_res.color_atlas_paths],
        sdf_atlas_urls=[f"/bundles/ctrl20/{p.name}" for p in pack_res.sdf_atlas_paths],
        layers=[LayerMeta(layer_id=l.layer_id, name=l.name, highlight_hex=l.highlight_hex, z_base=l.z_base) for l in layering.layers],
        stickers=[
            StickerNode(
                id=s.id,
                name=s.name,
                layer_id=s.layer_id,
                render_order=s.render_order,
                atlas_rect=pack_res.atlas_rects[s.id],
                transform=Transform2D(
                    cx=reg_by_id[s.id].cx,
                    cy=reg_by_id[s.id].cy,
                    scale=reg_by_id[s.id].scale,
                    rotation_deg=reg_by_id[s.id].rotation_deg,
                ),
                material_sfx=s.material_sfx,
                idle_anim=s.idle_anim,
                confidence=reg_by_id[s.id].match_score,
                needs_review=s.needs_review,
            )
            for s in layering.stickers
        ],
    )

    matched_gt_to_c: Dict[int, int] = {}
    c_errs, r_errs = [], []
    for gs in gt["stickers"]:
        best_c = max(cutouts, key=lambda c: _bbox_iou(c.sheet_bbox, gs["sheet_bbox"]))
        if _bbox_iou(best_c.sheet_bbox, gs["sheet_bbox"]) >= 0.5:
            matched_gt_to_c[gs["id"]] = best_c.id
            rc = reg_by_id[best_c.id]
            c_errs.append(math.hypot(rc.cx - gs["transform"]["cx"], rc.cy - gs["transform"]["cy"]))
            r_errs.append(_ang_diff_deg(rc.rotation_deg, gs["transform"]["rotation_deg"]))

    recall = len(matched_gt_to_c) / float(len(gt["stickers"]))
    mean_c_err = float(np.mean(c_errs))
    mean_r_err = float(np.mean(r_errs))

    ro_by_c = {s.id: s.render_order for s in manifest.stickers}
    correct_pairs = sum(
        1 for ge in gt["overlap_edges"]
        if ro_by_c[matched_gt_to_c[ge["winner"]]] > ro_by_c[matched_gt_to_c[ge["loser"]]]
    )
    occ_acc = correct_pairs / float(max(1, len(gt["overlap_edges"])))
    bundle_mb = pack_res.total_bytes / (1024.0 * 1024.0)

    print(
        f"\n[Controlled 20-Sticker Diorama] recall={recall:.3f}, center_err={mean_c_err:.2f}px, "
        f"rot_err={mean_r_err:.2f}deg, occ_acc={occ_acc:.3f} ({correct_pairs}/{len(gt['overlap_edges'])}), "
        f"sdf_agree={pack_res.sdf_contour_agreement:.4f}, bundle={bundle_mb:.3f}MB, time={elapsed:.2f}s"
    )
    assert recall >= 0.96
    assert mean_c_err <= 3.0
    assert mean_r_err <= 1.5
    assert occ_acc >= 0.95
    assert pack_res.sdf_contour_agreement >= 0.99
    assert bundle_mb <= 6.0


def test_cv_pipeline_lite_on_all_golden_scenes(tmp_path: Path) -> None:
    """Run full pipeline across all 5 Wave-0 golden fixtures (evaluating registration on observable >=25% visible stickers)."""
    ModelRegistry.reset_for_tests()
    reg = ModelRegistry(engine_mode=CVEngineMode.LITE)
    reg.ensure_loaded()

    index = json.loads((GOLDEN_DIR / "index.json").read_text(encoding="utf-8"))
    print("\n=== CV_ENGINE=lite Golden Scene Benchmark ===")
    for entry in index["scenes"]:
        slug = entry["slug"]
        scene_dir = GOLDEN_DIR / slug
        sheet_bgr = cv2.imread(str(scene_dir / "sheet_0.webp"), cv2.IMREAD_COLOR)
        ref_bgr = cv2.imread(str(scene_dir / "reference.webp"), cv2.IMREAD_COLOR)
        gt = json.loads((scene_dir / "ground_truth.json").read_text(encoding="utf-8"))
        assert sheet_bgr is not None and ref_bgr is not None

        t0 = time.perf_counter()
        cutouts = extract_cutouts_from_sheet(sheet_bgr, sheet_index=0, strip_white_border=False, registry=reg)
        reg_out = register_and_extract_evidence(cutouts, ref_bgr, registry=reg)
        layering = solve_layers_fallback(reg_out.stickers_meta, reg_out.overlap_edges, scene_title=gt["title"])
        pack_res = pack_atlases(cutouts, tmp_path / slug)
        elapsed = time.perf_counter() - t0

        ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        reg_by_id = {r.id: r for r in reg_out.registered}

        matched_gt_to_c: Dict[int, int] = {}
        obs_c_errs: List[float] = []
        obs_r_errs: List[float] = []
        used = set()
        for gs in gt["stickers"]:
            best_iou, best_c = 0.0, None
            for c in cutouts:
                if c.id in used:
                    continue
                iou = _bbox_iou(c.sheet_bbox, gs["sheet_bbox"])
                if iou > best_iou:
                    best_iou, best_c = iou, c
            if best_c is None or best_iou < 0.5:
                continue
            used.add(best_c.id)
            matched_gt_to_c[gs["id"]] = best_c.id

            # Measure true visibility of this sticker in reference.webp
            c_bgr = cv2.cvtColor(best_c.rgba[:, :, :3], cv2.COLOR_RGB2BGR)
            c_msk = (best_c.rgba[:, :, 3] >= 128).astype(np.uint8) * 255
            sh, sw = c_bgr.shape[:2]
            gx_exp, gy_exp = _expected_cutout_center_in_ref(best_c.sheet_bbox, gs)
            M_gt = cv2.getRotationMatrix2D((sw / 2.0, sh / 2.0), -gs["transform"]["rotation_deg"], gs["transform"]["scale"])
            M_gt[0, 2] += gx_exp - sw / 2.0
            M_gt[1, 2] += gy_exp - sh / 2.0
            wb = cv2.warpAffine(c_bgr, M_gt, (ref_bgr.shape[1], ref_bgr.shape[0]))
            wm = cv2.warpAffine(c_msk, M_gt, (ref_bgr.shape[1], ref_bgr.shape[0])) >= 128
            diff = np.linalg.norm(ref_lab[wm] - cv2.cvtColor(wb, cv2.COLOR_BGR2LAB).astype(np.float32)[wm], axis=1)
            vis_frac = float((diff < 15.0).mean()) if wm.any() else 0.0

            if vis_frac >= 0.25:
                rc = reg_by_id[best_c.id]
                obs_c_errs.append(math.hypot(rc.cx - gx_exp, rc.cy - gy_exp))
                obs_r_errs.append(_ang_diff_deg(rc.rotation_deg, gs["transform"]["rotation_deg"]))

        recall = len(matched_gt_to_c) / float(len(gt["stickers"]))
        bundle_mb = pack_res.total_bytes / (1024.0 * 1024.0)
        mean_c = float(np.mean(obs_c_errs)) if obs_c_errs else 0.0
        mean_r = float(np.mean(obs_r_errs)) if obs_r_errs else 0.0

        print(
            f"  {slug}: recall={recall:.3f}, obs_stickers={len(obs_c_errs)}/{len(gt['stickers'])}, "
            f"obs_center_err={mean_c:.2f}px, obs_rot_err={mean_r:.2f}deg, "
            f"sdf_agree={pack_res.sdf_contour_agreement:.4f}, bundle={bundle_mb:.3f}MB, time={elapsed:.2f}s"
        )

        assert recall >= 0.96
        assert pack_res.sdf_contour_agreement >= 0.99
        assert bundle_mb <= 6.0
        if obs_c_errs:
            assert mean_c <= 3.0
            assert mean_r <= 1.5
