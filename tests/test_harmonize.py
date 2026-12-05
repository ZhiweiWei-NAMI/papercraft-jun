"""Unit tests for studio lighting harmonization, illumination flattening, RGBA margin bleed, and ImageGen upstream formats."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest
from PIL import Image

from backend.services.atlas_packer import pack_atlases
from backend.services.cutout import CutoutSticker
from backend.services.harmonize import (
    TARGET_PAPER_A_STAR,
    TARGET_PAPER_B_STAR,
    TARGET_PAPER_L_STAR,
    bleed_rgba_margins,
    ciede2000,
    decontaminate_cutout_edges,
    flatten_sheet_illumination,
    harmonize_scene_lighting,
    harmonize_sheet_to_cardstock,
    tame_pet_specular,
    unsharp_mask_luma,
)
from backend.services.imagegen import _call_upstream_imagegen


def test_flatten_sheet_illumination_reduces_gradient_variance_and_preserves_ink() -> None:
    h, w = 800, 1000
    # Realistic desk-lamp shadow gradient from top-left (1.0) to bottom-right (0.72)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    illum = 1.0 - 0.16 * (xx / w) - 0.12 * (yy / h)

    base = np.full((h, w, 3), (242, 246, 248), dtype=np.float32)
    # Draw colorful saturated stickers + one large dark navy sticker (>160px wide) to verify foreground exclusion
    sticker_masks = []
    for cx, cy, col_bgr in (
        (220, 220, (50, 75, 220)),   # vermilion
        (720, 240, (70, 155, 75)),   # sage green
        (280, 580, (195, 115, 55)),  # cobalt blue
        (760, 590, (55, 175, 225)),  # ochre yellow
    ):
        cv2.circle(base, (cx, cy), 68, col_bgr, -1)
        cv2.circle(base, (cx, cy), 68, (36, 30, 28), 5)
        m = np.zeros((h, w), dtype=bool)
        yy_c, xx_c = np.ogrid[:h, :w]
        m[(xx_c - cx) ** 2 + (yy_c - cy) ** 2 <= 50 ** 2] = True
        sticker_masks.append(m)

    # Large dark sticker in center that must NOT get falsely brightened by illumination estimation
    cv2.rectangle(base, (410, 310), (590, 490), (52, 42, 38), -1)
    dark_core = np.zeros((h, w), dtype=bool)
    dark_core[340:460, 440:560] = True

    uneven_bgr = np.clip(np.round(base * illum[:, :, None]), 0, 255).astype(np.uint8)
    paper_mask = np.ones((h, w), dtype=bool)
    paper_mask[300:500, 400:600] = False
    for cx, cy in ((220, 220), (720, 240), (280, 580), (760, 590)):
        yy_c, xx_c = np.ogrid[:h, :w]
        paper_mask[(xx_c - cx) ** 2 + (yy_c - cy) ** 2 <= 82 ** 2] = False

    gray_before = cv2.cvtColor(uneven_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    var_before = float(np.var(gray_before[paper_mask]))

    flat_bgr = flatten_sheet_illumination(uneven_bgr)
    gray_after = cv2.cvtColor(flat_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    var_after = float(np.var(gray_after[paper_mask]))

    assert var_before > 180.0
    assert var_after <= var_before * 0.30, f"Expected >=70% variance drop: before={var_before:.1f}, after={var_after:.1f}"
    # Large dark sticker stays dark (not blown up toward 1.30x)
    assert float(gray_after[dark_core].mean()) <= float(gray_before[dark_core].mean()) * 1.25

    # Ink saturation on shadowed stickers stays strong (or improves as shadow is lifted)
    hsv_before = cv2.cvtColor(uneven_bgr, cv2.COLOR_BGR2HSV)
    hsv_after = cv2.cvtColor(flat_bgr, cv2.COLOR_BGR2HSV)
    for m in sticker_masks:
        sat_before = float(np.median(hsv_before[:, :, 1][m]))
        sat_after = float(np.median(hsv_after[:, :, 1][m]))
        assert sat_after >= sat_before * 0.90


def test_harmonize_scene_lighting_reduces_color_cast_toward_cardstock() -> None:
    h, w = 640, 800
    # Olive-khaki underexposed reference photo matching infeelme_manor cast (L*~81, a*~-1, b*~+12)
    ref_bgr = np.full((h, w, 3), (176, 203, 210), dtype=np.uint8)
    cv2.circle(ref_bgr, (260, 320), 110, (70, 95, 200), -1)
    cv2.rectangle(ref_bgr, (450, 210), (650, 420), (95, 165, 115), -1)

    # Cutouts with matching olive-khaki cast + neutral cream die-cut highlight rim
    rgb1 = np.zeros((160, 160, 3), dtype=np.uint8)
    alpha1 = np.zeros((160, 160), dtype=np.uint8)
    cv2.circle(rgb1, (80, 80), 68, (210, 203, 176), -1)  # RGB of olive-khaki paper rim
    cv2.circle(rgb1, (80, 80), 48, (200, 95, 70), -1)
    cv2.circle(alpha1, (80, 80), 68, 255, -1)
    rgba1 = np.dstack([rgb1, alpha1])
    cutouts = [
        CutoutSticker(id=1, rgba=rgba1, sheet_index=0, sheet_bbox=(0, 0, 160, 160), area_px=14500),
    ]

    # Measure paper color cast distance to studio cardstock #FAF6EE (L*=96.8, a*=0.0, b*=+4.3)
    ref_lab_before = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_l0 = float(np.median(ref_lab_before[10:80, 10:80, 0])) / 2.55
    bg_a0 = float(np.median(ref_lab_before[10:80, 10:80, 1])) - 128.0
    bg_b0 = float(np.median(ref_lab_before[10:80, 10:80, 2])) - 128.0
    cast_before = ciede2000((bg_l0, bg_a0, bg_b0), (TARGET_PAPER_L_STAR, TARGET_PAPER_A_STAR, TARGET_PAPER_B_STAR))

    harm_ref, harm_cuts = harmonize_scene_lighting(ref_bgr, cutouts)
    ref_lab_after = cv2.cvtColor(harm_ref, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_l1 = float(np.median(ref_lab_after[10:80, 10:80, 0])) / 2.55
    bg_a1 = float(np.median(ref_lab_after[10:80, 10:80, 1])) - 128.0
    bg_b1 = float(np.median(ref_lab_after[10:80, 10:80, 2])) - 128.0
    cast_after = ciede2000((bg_l1, bg_a1, bg_b1), (TARGET_PAPER_L_STAR, TARGET_PAPER_A_STAR, TARGET_PAPER_B_STAR))

    assert cast_before > 10.0
    assert cast_after <= 3.0, f"Paper ΔE00 to #FAF6EE exceeded 3.0: {cast_before:.2f} -> {cast_after:.2f}"
    assert 93.0 <= bg_l1 <= 99.0  # properly exposed without hard clipping

    # Cutout white rim converges to same studio warmth/brightness as harmonized reference
    cut_bgr = cv2.cvtColor(harm_cuts[0].rgba[:, :, :3], cv2.COLOR_RGB2BGR)
    cut_lab = cv2.cvtColor(cut_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    rim_mask = (harm_cuts[0].rgba[:, :, 3] >= 200) & ((cut_lab[:, :, 0] / 2.55) >= 82.0)
    assert rim_mask.any()
    cut_b1 = float(np.median(cut_lab[:, :, 2][rim_mask])) - 128.0
    assert abs(cut_b1 - bg_b1) <= 3.0

    # Also verify standalone sheet white-balance helper & scarce-neutral-highlight fallback
    harm_sheet = harmonize_sheet_to_cardstock(ref_bgr)
    sh_lab = cv2.cvtColor(harm_sheet, cv2.COLOR_BGR2LAB).astype(np.float32)
    assert abs((float(np.median(sh_lab[10:80, 10:80, 2])) - 128.0) - TARGET_PAPER_B_STAR) <= 3.0

    # Saturated mid-chroma scene (C*~38 < 62 cap) with zero neutral highlights must fall back cleanly to #FAF6EE (no reverse cast shift)
    saturated_yellow = np.full((200, 200, 3), (140, 215, 230), dtype=np.uint8)
    harm_sat = harmonize_sheet_to_cardstock(saturated_yellow)
    sat_b0 = float(cv2.cvtColor(saturated_yellow, cv2.COLOR_BGR2LAB)[100, 100, 2]) - 128.0
    sat_b1 = float(cv2.cvtColor(harm_sat, cv2.COLOR_BGR2LAB)[100, 100, 2]) - 128.0
    assert sat_b1 >= sat_b0 * 0.90


def test_real_infeelme_manor_passes_aesthetic_color_spec_gates() -> None:
    """Verify §1 acceptance gates directly on the real infeelme_manor photos."""
    real_dir = Path("fixtures/real_photos/infeelme_manor")
    if not real_dir.exists():
        pytest.skip("infeelme_manor real photos not present")

    def _grid_spread_l_star(bgr: np.ndarray) -> float:
        L = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32) / 2.55
        gh, gw = L.shape
        vals = [
            float(np.percentile(L[r * gh // 4 : (r + 1) * gh // 4, c * gw // 3 : (c + 1) * gw // 3], 85.0))
            for r in range(4)
            for c in range(3)
        ]
        return max(vals) - min(vals)

    blank_bgr = cv2.imread(str(real_dir / "scene_card_blank.jpg"))
    sheet_bgr = cv2.imread(str(real_dir / "sheet_1.jpg"))
    ref_bgr = cv2.imread(str(real_dir / "reference.jpg"))
    assert blank_bgr is not None and sheet_bgr is not None and ref_bgr is not None

    # §1.1 grid spread <= 2.5 on blank scene card
    blank_flat = flatten_sheet_illumination(blank_bgr)
    assert _grid_spread_l_star(blank_flat) <= 2.5

    # §1.2–1.5 paper ΔE00 <= 3.0, ink L* in [13, 21] & b* >= +5, highlight clip <= 0.3%
    for img in (blank_flat, flatten_sheet_illumination(sheet_bgr), flatten_sheet_illumination(ref_bgr)):
        harm = harmonize_sheet_to_cardstock(img)
        lab = cv2.cvtColor(harm, cv2.COLOR_BGR2LAB).astype(np.float32)
        L_s = lab[:, :, 0] / 2.55
        a_s = lab[:, :, 1] - 128.0
        b_s = lab[:, :, 2] - 128.0
        paper_m = (L_s >= np.percentile(L_s, 80.0)) & (np.hypot(a_s, b_s) <= 18.0)
        de00 = ciede2000(
            (float(np.median(L_s[paper_m])), float(np.median(a_s[paper_m])), float(np.median(b_s[paper_m]))),
            (TARGET_PAPER_L_STAR, TARGET_PAPER_A_STAR, TARGET_PAPER_B_STAR),
        )
        assert de00 <= 3.0
        ink_m = L_s < 25.0
        if ink_m.any():
            assert 13.0 <= float(np.median(L_s[ink_m])) <= 21.0
            assert float(np.median(b_s[ink_m])) >= 5.0
        assert float((L_s > 98.8).mean()) <= 0.003

    # §1.6 + §1.7 edge decontamination & USM overshoot <= 2 L*
    crop = sheet_bgr[200:360, 200:360]
    rgba = np.zeros((160, 160, 4), dtype=np.uint8)
    rgba[:, :, :3] = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    yy, xx = np.ogrid[:160, :160]
    rgba[:, :, 3] = np.where((xx - 80) ** 2 + (yy - 80) ** 2 <= 60 ** 2, 255, 0).astype(np.uint8)
    decon = decontaminate_cutout_edges(rgba, erode_px=0.5)
    assert decon.shape == rgba.shape

    sharp = unsharp_mask_luma(rgba)
    L0 = cv2.cvtColor(cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32) / 2.55
    L1 = cv2.cvtColor(cv2.cvtColor(sharp[:, :, :3], cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32) / 2.55
    k3 = np.ones((3, 3), dtype=np.uint8)
    overshoot = np.maximum(0.0, np.maximum(L1 - cv2.dilate(L0, k3), cv2.erode(L0, k3) - L1))
    assert float(overshoot.max()) <= 2.0


def test_bleed_rgba_margins_and_atlas_packer_eliminate_black_fringe(tmp_path: Path) -> None:
    size = 96
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    yy, xx = np.ogrid[:size, :size]
    circle = (xx - 48) ** 2 + (yy - 48) ** 2 <= 28 ** 2
    rgba[circle, 0] = 216
    rgba[circle, 1] = 74
    rgba[circle, 2] = 52
    rgba[circle, 3] = 255

    bled = bleed_rgba_margins(rgba, radius=4)
    # Alpha and opaque foreground RGB must stay identical
    assert np.array_equal(bled[:, :, 3], rgba[:, :, 3])
    assert np.array_equal(bled[circle], rgba[circle])

    # 1..3 px outside circle (alpha == 0) must carry bled red instead of black (0, 0, 0)
    dist = np.sqrt((xx - 48) ** 2 + (yy - 48) ** 2)
    outer_ring = (dist > 28.0) & (dist <= 31.0)
    assert outer_ring.any()
    assert (bled[:, :, 3][outer_ring] == 0).all()
    assert float(bled[:, :, 0][outer_ring].mean()) >= 180.0
    assert float(bled[:, :, 2][outer_ring].mean()) <= 75.0

    # Verify atlas_packer integrates bleed_rgba_margins into padded atlas slots
    cutout = CutoutSticker(id=1, rgba=rgba, sheet_index=0, sheet_bbox=(0, 0, size, size), area_px=int(circle.sum()))
    pack_res = pack_atlases([cutout], tmp_path / "bundle", padding=4)
    assert pack_res.sdf_contour_agreement >= 0.99
    atlas_webp = tmp_path / "bundle" / "color_atlas_0.webp"
    assert atlas_webp.exists()
    atlas_rgba = np.array(Image.open(atlas_webp).convert("RGBA"))
    rect = pack_res.atlas_rects[1]
    dim = atlas_rgba.shape[0]
    x0 = int(round(rect.u * dim))
    y0 = int(round(rect.v * dim))
    # Just outside the circle inside the padded sticker box should have bled red RGB, alpha=0
    sample = atlas_rgba[y0 + 48, x0 + 18]  # distance 30 from center (radius 28 -> 2px outside)
    assert sample[3] == 0
    assert sample[0] >= 160


@pytest.mark.asyncio
async def test_imagegen_upstream_supports_b64_and_chat_multimodal(monkeypatch: pytest.MonkeyPatch) -> None:
    buf = io.BytesIO()
    Image.new("RGBA", (32, 32), (210, 80, 60, 255)).save(buf, format="PNG")
    b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

    # Case 1: /images/generations rejects background=transparent with 400 -> strips & returns b64_json
    seen_urls = []

    async def fake_post_images(self, url, *, headers=None, json=None, **kwargs):
        seen_urls.append((url, dict(json or {})))
        req = httpx.Request("POST", url)
        if "background" in (json or {}):
            return httpx.Response(400, text="unsupported background param", request=req)
        return httpx.Response(200, json={"data": [{"b64_json": b64_png}]}, request=req)

    monkeypatch.setenv("IMAGEGEN_API_KEY", "fake-key")
    monkeypatch.setenv("IMAGEGEN_MODEL", "gpt-image-1")
    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post_images)
    out1 = await _call_upstream_imagegen("test sticker", transparent_bg=True)
    assert out1 == buf.getvalue()
    assert len(seen_urls) == 2
    assert "background" not in seen_urls[1][1]

    # Case 2: chat-multimodal model (gemini-3.1-flash-image) extracts data URL from /chat/completions
    async def fake_post_chat(self, url, *, headers=None, json=None, **kwargs):
        req = httpx.Request("POST", url)
        assert url.endswith("/chat/completions")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": f"![img](data:image/png;base64,{b64_png})"}}]},
            request=req,
        )

    monkeypatch.setenv("IMAGEGEN_MODEL", "antigravity/gemini-3.1-flash-image")
    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post_chat)
    out2 = await _call_upstream_imagegen("test sheet", transparent_bg=False)
    assert out2 == buf.getvalue()


def test_harmonize_sol_p1_regressions() -> None:
    # 1. harmonize_scene_lighting fallback uses #FAF6EE (not un-harmonized ref_white) and skips tame_pet_specular on reference
    ref_bgr = np.full((240, 240, 3), (170, 198, 206), dtype=np.uint8)
    # Small bright printed window highlight on matte reference card
    cv2.rectangle(ref_bgr, (112, 112), (122, 122), (242, 242, 242), -1)
    # Already-harmonized dark/colored cutout with ZERO neutral highlight pixels -> must NOT inherit ref's dark exposure boost
    cut_rgba = np.zeros((100, 100, 4), dtype=np.uint8)
    cut_rgba[15:85, 15:85, :3] = (140, 95, 70)
    cut_rgba[15:85, 15:85, 3] = 255
    cutout = CutoutSticker(id=1, rgba=cut_rgba, sheet_index=0, sheet_bbox=(0, 0, 100, 100), area_px=4900)
    harm_ref, harm_cuts = harmonize_scene_lighting(ref_bgr, [cutout])
    # Reference printed highlight stays bright (not suppressed by PET specular taming)
    win_l = float(cv2.cvtColor(harm_ref[114:120, 114:120], cv2.COLOR_BGR2LAB)[:, :, 0].mean()) / 2.55
    assert win_l >= 93.0
    # Cutout L* stays near original (~47) instead of being boosted by ref_white exposure gain (~1.22x -> ~58)
    c_l0 = float(cv2.cvtColor(cut_rgba[30:70, 30:70, :3], cv2.COLOR_RGB2LAB)[:, :, 0].mean()) / 2.55
    c_l1 = float(cv2.cvtColor(harm_cuts[0].rgba[30:70, 30:70, :3], cv2.COLOR_RGB2LAB)[:, :, 0].mean()) / 2.55
    assert abs(c_l1 - c_l0) <= 5.0

    # 2. tame_pet_specular recovers neighbor hue/chroma when specular glare washes chroma to C* <= 1.5
    patch = np.full((120, 120, 3), (75, 135, 220), dtype=np.uint8)  # warm terracotta BGR
    cv2.circle(patch, (60, 60), 4, (248, 248, 248), -1)  # pure white washed-out glare spot (C* == 0)
    tamed, spec_mask = tame_pet_specular(patch)
    assert spec_mask[60, 60]
    tamed_lab = cv2.cvtColor(tamed, cv2.COLOR_BGR2LAB).astype(np.float32)
    c_glare_after = float(np.hypot(tamed_lab[60, 60, 1] - 128.0, tamed_lab[60, 60, 2] - 128.0))
    assert c_glare_after >= 12.0, f"Expected neighbor chroma recovery in washed glare spot, got C*={c_glare_after:.2f}"

    # 3. decontaminate_cutout_edges preserves soft interior/edge alpha (never promotes semi-transparent pixels to 255)
    soft = np.zeros((100, 100, 4), dtype=np.uint8)
    soft[10:90, 10:90, :3] = (180, 120, 90)
    soft[10:90, 10:90, 3] = 255
    soft[35:65, 35:65, 3] = 160  # soft interior translucency (e.g., glass / steam)
    decon = decontaminate_cutout_edges(soft, erode_px=0.5)
    assert int(decon[50, 50, 3]) <= 160
    assert (decon[:, :, 3] <= soft[:, :, 3]).all()

    # 4. flatten_sheet_illumination excludes large mid-gray sticker (L* ~ 50) from background illumination model
    sheet = np.full((600, 600, 3), (242, 242, 242), dtype=np.uint8)
    sheet[200:400, 200:400] = (124, 124, 124)  # large neutral mid-gray sticker (L* ~ 52)
    flat = flatten_sheet_illumination(sheet)
    gray_mid_before = float(sheet[250:350, 250:350, 0].mean())
    gray_mid_after = float(flat[250:350, 250:350, 0].mean())
    assert abs(gray_mid_after - gray_mid_before) <= 6.0
