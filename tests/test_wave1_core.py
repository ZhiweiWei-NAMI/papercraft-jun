"""Wave 1A tests: QC 4-checks, 3-stage layer validator (MFAS ILP + Depth-LP <50ms), and live Magpie DeepSeek."""

from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path
from typing import List

import cv2
import httpx
import numpy as np
import pytest
from PIL import Image

from backend.schemas.scene import IdleAnim, MaterialSFX
from backend.services.deepseek_layering import draw_som_image, run_deepseek_layering
from backend.services.layer_validator import (
    LayerValidationError,
    solve_exact_weighted_mfas,
    solve_layers_fallback,
    validate_or_fallback,
)
from backend.services.qc import MAX_UPLOAD_BYTES, run_upload_qc

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_DIR = ROOT / "fixtures" / "golden_scenes"


def _make_clean_sheet_image(w: int = 2400, h: int = 3200) -> np.ndarray:
    """Create a sharp 2400x3200 photo: dark walnut table border + crisp white sheet (~72% area) with colorful stickers."""
    img = np.full((h, w, 3), (42, 36, 32), dtype=np.uint8)
    # Paper occupies ~72% area centered with generous margins (>=150 px)
    x0, y0 = int(w * 0.08), int(h * 0.075)
    x1, y1 = int(w * 0.92), int(h * 0.925)
    cv2.rectangle(img, (x0, y0), (x1, y1), (242, 238, 230), -1)

    rng = np.random.default_rng(7)
    for row in range(3):
        for col in range(3):
            cx = x0 + int((col + 0.5) * (x1 - x0) / 3)
            cy = y0 + int((row + 0.5) * (y1 - y0) / 3)
            color = tuple(int(c) for c in rng.integers(40, 210, size=3))
            cv2.circle(img, (cx, cy), 170, color, -1)
            cv2.circle(img, (cx, cy), 170, (25, 22, 20), 8)
            cv2.line(img, (cx - 100, cy - 40), (cx + 100, cy + 40), (235, 220, 120), 12)
            cv2.rectangle(img, (cx - 60, cy + 20), (cx + 60, cy + 90), (60, 150, 200), -1)
    return img


def _encode_jpg(bgr: np.ndarray, quality: int = 92) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return buf.tobytes()


def test_qc_passes_clean_sheet_and_runs_fast() -> None:
    clean = _make_clean_sheet_image()
    raw = _encode_jpg(clean)
    t0 = time.perf_counter()
    report = run_upload_qc(raw)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert report.passed, f"Expected QC pass, got reasons={report.reasons}"
    assert report.quad_valid
    assert report.width == 2400 and report.height == 3200
    assert elapsed_ms < 400.0  # typically ~30-90ms


def test_qc_rejects_low_res_blur_glare_and_bad_quad() -> None:
    # 1. Low resolution (< 640 short side)
    small = cv2.resize(_make_clean_sheet_image(), (480, 640), interpolation=cv2.INTER_AREA)
    r_small = run_upload_qc(_encode_jpg(small))
    assert not r_small.passed
    assert any("640" in msg for msg in r_small.reasons)

    # 2. Blurry photo
    blurry = cv2.GaussianBlur(_make_clean_sheet_image(), (51, 51), sigmaX=12.0)
    r_blur = run_upload_qc(_encode_jpg(blurry))
    assert not r_blur.passed
    assert any("清晰度" in msg for msg in r_blur.reasons)

    # 3. Flash glare over colorful sticker foreground
    glare_img = _make_clean_sheet_image()
    # Add large white specular blobs right on top of the sticker grid
    cv2.circle(glare_img, (1200, 1600), 650, (255, 255, 255), -1)
    r_glare = run_upload_qc(_encode_jpg(glare_img))
    assert not r_glare.passed
    assert r_glare.glare_ratio >= 0.08
    assert any("反光" in msg for msg in r_glare.reasons)

    # 4. Full-frame / transparent-PET sheet filling 95%–100% of frame MUST PASS (bigger sheet = better!)
    full_pet = np.full((2400, 2000, 3), (242, 238, 230), dtype=np.uint8)
    for gy in (500, 1200, 1900):
        for gx in (500, 1000, 1500):
            cv2.rectangle(full_pet, (gx - 160, gy - 160), (gx + 160, gy + 160), (180, 95, 72), -1)
            cv2.rectangle(full_pet, (gx - 160, gy - 160), (gx + 160, gy + 160), (35, 30, 28), 8)
    r_pet = run_upload_qc(_encode_jpg(full_pet))
    assert r_pet.quad_valid, f"Full-frame PET sheet should pass quad check, got reasons={r_pet.reasons}"
    assert r_pet.passed, f"Full-frame PET sheet should pass QC, got reasons={r_pet.reasons}"

    # 5. Nearly blank white image with no foreground content MUST FAIL
    blank = np.full((2400, 2000, 3), (246, 245, 242), dtype=np.uint8)
    r_blank = run_upload_qc(_encode_jpg(blank))
    assert not r_blank.passed
    assert not r_blank.quad_valid


def test_qc_exif_transpose() -> None:
    # 3000x2100 rotated with EXIF Orientation=6 (90 deg CW -> 2100x3000)
    img = _make_clean_sheet_image(w=2100, h=3000)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).rotate(90, expand=True)
    exif = pil.getexif()
    exif[274] = 6  # Orientation = Rotate 90 CW
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", exif=exif.tobytes(), quality=92)
    report = run_upload_qc(buf.getvalue())
    assert report.width == 2100 and report.height == 3000


def test_qc_handles_malformed_exif_invalid_bytes_and_oversized_before_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Corrupt / non-image bytes return failed QC report cleanly (no UnidentifiedImageError)
    r_bad = run_upload_qc(b"not-a-valid-image-payload")
    assert not r_bad.passed
    assert r_bad.width == 0 and r_bad.height == 0
    assert r_bad.reasons

    # 2. >15 MB payload rejected BEFORE Image.open is ever invoked
    def _fail_open(*_args, **_kwargs):
        raise AssertionError("Image.open must not be called on >15 MB upload")

    monkeypatch.setattr("backend.services.qc.Image.open", _fail_open)
    oversized = b"\x00" * (MAX_UPLOAD_BYTES + 1)
    r_big = run_upload_qc(oversized)
    assert not r_big.passed
    assert any("15 MB" in msg for msg in r_big.reasons)
    monkeypatch.undo()

    # 3. Valid RGBA PNG with truncated/malformed EXIF header falls back to raw decoded image (no SyntaxError)
    clean_bgr = _make_clean_sheet_image()
    rgba = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGBA)
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG", exif=b"Exif\x00\x00MM\x00\x2a")
    r_exif = run_upload_qc(buf.getvalue())
    assert r_exif.passed, f"Malformed EXIF PNG should still pass QC, got reasons={r_exif.reasons}"
    assert r_exif.width == 2400 and r_exif.height == 3200


def test_qc_white_paper_no_false_glare_and_89_8_pct_quad_valid() -> None:
    # 1. Pure white (255,255,255) paper sheet with colorful stickers must NOT trigger false glare
    w, h = 2400, 3200
    white_sheet = np.full((h, w, 3), (42, 36, 32), dtype=np.uint8)
    # Sheet occupies ~89.8% of image area (0.9476 * 0.9476 = 0.8979), margins > 60 px
    margin_x = int(round(w * (1.0 - 0.9476) / 2.0))
    margin_y = int(round(h * (1.0 - 0.9476) / 2.0))
    x0, y0 = margin_x, margin_y
    x1, y1 = w - margin_x, h - margin_y
    cv2.rectangle(white_sheet, (x0, y0), (x1, y1), (255, 255, 255), -1)

    rng = np.random.default_rng(11)
    for row in range(3):
        for col in range(3):
            cx = x0 + int((col + 0.5) * (x1 - x0) / 3)
            cy = y0 + int((row + 0.5) * (y1 - y0) / 3)
            color = tuple(int(c) for c in rng.integers(40, 200, size=3))
            cv2.circle(white_sheet, (cx, cy), 170, color, -1)
            cv2.circle(white_sheet, (cx, cy), 170, (25, 22, 20), 8)
            cv2.line(white_sheet, (cx - 100, cy - 40), (cx + 100, cy + 40), (235, 220, 120), 12)

    r_white = run_upload_qc(_encode_jpg(white_sheet))
    assert r_white.quad_valid, f"89.8% sheet should have valid quad, got reasons={r_white.reasons}"
    assert r_white.glare_ratio < 0.05, f"Diffuse white paper falsely flagged glare={r_white.glare_ratio}"
    assert r_white.passed, f"Expected pure-white 89.8% sheet to pass QC, got reasons={r_white.reasons}"

    # 2. Specular glare hotspot embedded inside stickers on pure white paper MUST still be detected
    glare_on_white = white_sheet.copy()
    for row in range(3):
        for col in range(3):
            cx = x0 + int((col + 0.5) * (x1 - x0) / 3)
            cy = y0 + int((row + 0.5) * (y1 - y0) / 3)
            cv2.circle(glare_on_white, (cx, cy), 95, (255, 255, 255), -1)
    r_hot = run_upload_qc(_encode_jpg(glare_on_white))
    assert not r_hot.passed
    assert r_hot.glare_ratio >= 0.05
    assert any("反光" in msg for msg in r_hot.reasons)


def test_validator_enforces_layer_id_when_render_order_already_agrees_and_mfas_greedy_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meta = [
        {"id": 1, "cx_norm": 0.4, "cy_norm": 0.4, "bottom_y_norm": 0.4, "area_ratio": 0.2, "depth_median": 0.2},
        {"id": 2, "cx_norm": 0.5, "cy_norm": 0.5, "bottom_y_norm": 0.6, "area_ratio": 0.1, "depth_median": 0.6},
        {"id": 3, "cx_norm": 0.6, "cy_norm": 0.6, "bottom_y_norm": 0.7, "area_ratio": 0.05, "depth_median": 0.8},
    ]
    # render_order already satisfies 1 < 2 < 3, but LLM placed winner #2 on lower layer_id (0) than loser #1 (2)
    llm_layer_inverted = {
        "scene_title": "层序校验",
        "layers": [
            {"layer_id": 0, "name": "底景"},
            {"layer_id": 1, "name": "中景"},
            {"layer_id": 2, "name": "前景"},
        ],
        "stickers": [
            {"id": 1, "name": "木桌", "layer_id": 2, "render_order": 0, "material_sfx": "wood", "idle_anim": "none"},
            {"id": 2, "name": "茶杯", "layer_id": 0, "render_order": 1, "material_sfx": "ceramic", "idle_anim": "none"},
            {"id": 3, "name": "茶匙", "layer_id": 1, "render_order": 2, "material_sfx": "metal", "idle_anim": "none"},
        ],
    }
    edges = [
        {"pair": [1, 2], "winner": 2, "conf": 0.92, "overlap_px": 300},
        {"pair": [2, 3], "winner": 3, "conf": 0.90, "overlap_px": 200},
    ]
    res = validate_or_fallback(llm_layer_inverted, meta, edges)
    by_id = {s.id: s for s in res.stickers}
    assert by_id[1].render_order < by_id[2].render_order < by_id[3].render_order
    assert by_id[2].layer_id >= by_id[1].layer_id
    assert by_id[3].layer_id >= by_id[2].layer_id
    assert max(s.layer_id for s in res.stickers) <= 2

    # Inject milp failure -> solve_exact_weighted_mfas must fall back to greedy cycle-breaking (no RuntimeError)
    class _FakeFailRes:
        success = False
        x = None
        message = "simulated solver failure"

    monkeypatch.setattr("backend.services.layer_validator.milp", lambda *a, **kw: _FakeFailRes())
    dag, broken = solve_exact_weighted_mfas(
        [1, 2, 3],
        [(1, 2, 0.9), (2, 3, 0.9), (3, 1, 0.25)],
    )
    assert broken == [(3, 1)]
    assert dag.number_of_edges() == 2


@pytest.mark.asyncio
async def test_deepseek_hard_caps_upstream_posts_at_two(monkeypatch: pytest.MonkeyPatch) -> None:
    meta = [
        {"id": 1, "cx_norm": 0.4, "cy_norm": 0.4, "bottom_y_norm": 0.4, "area_ratio": 0.25, "depth_median": 0.1},
        {"id": 2, "cx_norm": 0.5, "cy_norm": 0.5, "bottom_y_norm": 0.6, "area_ratio": 0.10, "depth_median": 0.7},
    ]
    edges = [{"pair": [1, 2], "winner": 2, "conf": 0.90, "overlap_px": 250}]

    # Scenario A: 1st POST gets 400 (response_format + vision), 2nd POST returns bad schema -> MUST NOT make 3rd POST
    seen_posts: List[dict] = []

    async def fake_post_a(self, url, *, headers=None, json=None, **kwargs):
        seen_posts.append(dict(json or {}))
        req = httpx.Request("POST", url)
        if len(seen_posts) == 1:
            return httpx.Response(400, text="unsupported response_format and image_url", request=req)
        # 2nd POST succeeds HTTP 200 but returns invalid schema (missing sticker #2)
        bad_body = {
            "choices": [
                {
                    "message": {
                        "content": '{"scene_title":"x","layers":[],"stickers":[{"id":1,"name":"a","layer_id":0,"render_order":0}]}'
                    }
                }
            ]
        }
        return httpx.Response(200, json=bad_body, request=req)

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post_a)
    res_a = await run_deepseek_layering(
        meta,
        edges,
        som_jpeg_bytes=b"\xff\xd8\xff\xd9",
        vision_enabled=True,
    )
    assert len(seen_posts) == 2
    assert "response_format" in seen_posts[0]
    assert "response_format" not in seen_posts[1]
    assert isinstance(seen_posts[1]["messages"][1]["content"], str)  # downgraded to text-only
    assert res_a.used_fallback

    # Scenario B: Every POST returns 400 response_format -> MUST stop at 2 POSTs and fall back
    seen_posts_b: List[dict] = []

    async def fake_post_b(self, url, *, headers=None, json=None, **kwargs):
        seen_posts_b.append(dict(json or {}))
        req = httpx.Request("POST", url)
        return httpx.Response(400, text="unsupported response_format", request=req)

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post_b)
    res_b = await run_deepseek_layering(
        meta,
        edges,
        som_jpeg_bytes=b"\xff\xd8\xff\xd9",
        vision_enabled=True,
    )
    assert len(seen_posts_b) == 2
    assert res_b.used_fallback


def test_validator_stage1_and_stage2_anti_hallucination() -> None:
    meta = [
        {"id": 1, "cx_norm": 0.5, "cy_norm": 0.5, "bottom_y_norm": 0.5, "area_ratio": 0.2, "depth_median": 0.2},
        {"id": 2, "cx_norm": 0.5, "cy_norm": 0.5, "bottom_y_norm": 0.6, "area_ratio": 0.1, "depth_median": 0.6},
        {"id": 3, "cx_norm": 0.5, "cy_norm": 0.5, "bottom_y_norm": 0.7, "area_ratio": 0.05, "depth_median": 0.8},
    ]
    # Stage 1 rejects missing ID
    with pytest.raises(LayerValidationError):
        validate_or_fallback(
            {"scene_title": "test", "layers": [], "stickers": [{"id": 1, "name": "a", "layer_id": 0, "render_order": 0}]},
            meta,
            [],
        )

    # Stage 2 fixes non-cyclic inversion where conf >= 0.85 says 2 covers 1, but LLM had 1 > 2
    llm_inverted = {
        "scene_title": "咖啡角",
        "layers": [{"layer_id": 0, "name": "底景"}, {"layer_id": 1, "name": "前景"}],
        "stickers": [
            {"id": 1, "name": "底垫", "layer_id": 1, "render_order": 2, "material_sfx": "bad_enum", "idle_anim": "bad_anim"},
            {"id": 2, "name": "咖啡杯", "layer_id": 0, "render_order": 0, "material_sfx": "ceramic", "idle_anim": "steam_rise"},
            {"id": 3, "name": "小勺", "layer_id": 1, "render_order": 1, "material_sfx": "metal", "idle_anim": "none"},
        ],
    }
    edges = [{"pair": [1, 2], "winner": 2, "conf": 0.91, "overlap_px": 400}]
    res = validate_or_fallback(llm_inverted, meta, edges)
    by_id = {s.id: s for s in res.stickers}
    assert res.corrected_edges == 1
    assert res.cyclic_conflicts == 0
    assert by_id[2].render_order > by_id[1].render_order
    assert by_id[2].layer_id >= by_id[1].layer_id
    assert by_id[1].material_sfx == MaterialSFX.PAPER
    assert by_id[1].idle_anim == IdleAnim.NONE

    # Stage 2 detects true cycle among conf >= 0.85 edges and sets needs_review=True
    cyclic_edges = [
        {"pair": [1, 2], "winner": 2, "conf": 0.95, "overlap_px": 200},
        {"pair": [2, 3], "winner": 3, "conf": 0.93, "overlap_px": 200},
        {"pair": [3, 1], "winner": 1, "conf": 0.90, "overlap_px": 200},
    ]
    res_cyc = validate_or_fallback(llm_inverted, meta, cyclic_edges)
    assert res_cyc.cyclic_conflicts >= 1
    assert any(s.needs_review for s in res_cyc.stickers)


def test_mfas_ilp_and_depth_lp_on_all_golden_scenes() -> None:
    index = json.loads((GOLDEN_DIR / "index.json").read_text(encoding="utf-8"))
    assert len(index["scenes"]) == 5

    # Explicit cyclic graph MFAS check: 1->2 (0.9), 2->3 (0.9), 3->1 (0.3) -> must break 3->1
    cyc_meta = [
        {"id": 1, "cx_norm": 0.3, "cy_norm": 0.3, "bottom_y_norm": 0.3, "area_ratio": 0.2, "depth_median": 0.2},
        {"id": 2, "cx_norm": 0.5, "cy_norm": 0.5, "bottom_y_norm": 0.5, "area_ratio": 0.1, "depth_median": 0.5},
        {"id": 3, "cx_norm": 0.7, "cy_norm": 0.7, "bottom_y_norm": 0.7, "area_ratio": 0.05, "depth_median": 0.8},
    ]
    cyc_edges = [
        {"pair": [1, 2], "winner": 2, "conf": 0.90, "overlap_px": 300},
        {"pair": [2, 3], "winner": 3, "conf": 0.90, "overlap_px": 300},
        {"pair": [3, 1], "winner": 1, "conf": 0.30, "overlap_px": 100},
    ]
    cyc_res = solve_layers_fallback(cyc_meta, cyc_edges)
    assert cyc_res.mfas_broken_edges == [(3, 1)]
    ro = {s.id: s.render_order for s in cyc_res.stickers}
    assert ro[1] < ro[2] < ro[3]

    # Benchmark all 5 golden scenes
    for entry in index["scenes"]:
        gt = json.loads((GOLDEN_DIR / entry["slug"] / "ground_truth.json").read_text(encoding="utf-8"))
        ref_w, ref_h = gt["reference_size"]
        meta = []
        for s in gt["stickers"]:
            x0, y0, x1, y1 = s["ref_bbox"]
            area = max(1, (x1 - x0) * (y1 - y0)) / float(ref_w * ref_h)
            meta.append({
                "id": s["id"],
                "cx_norm": s["transform"]["cx"] / ref_w,
                "cy_norm": s["transform"]["cy"] / ref_h,
                "bottom_y_norm": y1 / ref_h,
                "area_ratio": area,
                "depth_median": s["layer_id"] / max(1, gt["n_layers"] - 1),
            })
        edges = [
            {"pair": e["pair"], "winner": e["winner"], "conf": 0.92, "overlap_px": e["overlap_px"]}
            for e in gt["overlap_edges"]
        ]

        t0 = time.perf_counter()
        res = solve_layers_fallback(meta, edges, scene_title=gt["title"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert elapsed_ms < 50.0, f"{entry['slug']} fallback took {elapsed_ms:.2f}ms >= 50ms"
        assert sorted(s.id for s in res.stickers) == sorted(s["id"] for s in gt["stickers"])
        assert sorted(s.render_order for s in res.stickers) == list(range(len(meta)))

        ro_map = {s.id: s.render_order for s in res.stickers}
        for e in gt["overlap_edges"]:
            assert ro_map[e["winner"]] > ro_map[e["loser"]]


@pytest.mark.asyncio
async def test_deepseek_retry_and_fallback_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    meta = [
        {"id": 1, "cx_norm": 0.4, "cy_norm": 0.4, "bottom_y_norm": 0.4, "area_ratio": 0.25, "depth_median": 0.1},
        {"id": 2, "cx_norm": 0.5, "cy_norm": 0.5, "bottom_y_norm": 0.6, "area_ratio": 0.10, "depth_median": 0.7},
    ]
    edges = [{"pair": [1, 2], "winner": 2, "conf": 0.90, "overlap_px": 250}]

    calls: List[int] = []

    async def fake_call(client, base_url, api_key, model, messages, reasoning_effort=None):
        calls.append(len(messages))
        if len(calls) == 1:
            # Missing ID 2 -> triggers 1 retry
            return json.dumps({"scene_title": "x", "layers": [], "stickers": [{"id": 1, "name": "墙", "layer_id": 0, "render_order": 0}]})
        return json.dumps({
            "scene_title": "测试小屋",
            "layers": [{"layer_id": 0, "name": "底景"}, {"layer_id": 1, "name": "中景"}],
            "stickers": [
                {"id": 1, "name": "木墙", "layer_id": 0, "render_order": 0, "material_sfx": "wood", "idle_anim": "none"},
                {"id": 2, "name": "绿植", "layer_id": 1, "render_order": 1, "material_sfx": "plant", "idle_anim": "sway_gentle"},
            ],
        })

    monkeypatch.setattr("backend.services.deepseek_layering._call_chat_completion", fake_call)
    res = await run_deepseek_layering(meta, edges)
    assert len(calls) == 2
    assert not res.used_fallback
    assert res.scene_title == "测试小屋"

    # Also verify SoM drawing helper produces valid <=1536px JPEG
    som_bytes = draw_som_image(
        np.full((1800, 2400, 3), 235, dtype=np.uint8),
        [{"id": 1, "cx": 800, "cy": 700, "bbox": [600, 500, 1000, 900]}],
    )
    arr = cv2.imdecode(np.frombuffer(som_bytes, np.uint8), cv2.IMREAD_COLOR)
    assert arr is not None and max(arr.shape[:2]) <= 1536


@pytest.mark.asyncio
async def test_live_magpie_deepseek_layering() -> None:
    live_base = os.getenv("DEEPSEEK_BASE_URL", "").strip().rstrip("/")
    live_model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip()
    if not live_base:
        pytest.skip("DEEPSEEK_BASE_URL not configured for live integration test")
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            r = await client.get(f"{live_base}/models")
            r.raise_for_status()
    except Exception:
        pytest.skip(f"Configured DeepSeek gateway {live_base} is unreachable")

    gt = json.loads((GOLDEN_DIR / "scene_01_coffee_16" / "ground_truth.json").read_text(encoding="utf-8"))
    ref_w, ref_h = gt["reference_size"]
    meta = []
    for s in gt["stickers"]:
        x0, y0, x1, y1 = s["ref_bbox"]
        meta.append({
            "id": s["id"],
            "cx_norm": s["transform"]["cx"] / ref_w,
            "cy_norm": s["transform"]["cy"] / ref_h,
            "bottom_y_norm": y1 / ref_h,
            "area_ratio": max(1, (x1 - x0) * (y1 - y0)) / float(ref_w * ref_h),
            "depth_median": s["layer_id"] / max(1, gt["n_layers"] - 1),
        })
    edges = [
        {"pair": e["pair"], "winner": e["winner"], "conf": 0.90, "overlap_px": e["overlap_px"]}
        for e in gt["overlap_edges"]
    ]

    t0 = time.perf_counter()
    res = await run_deepseek_layering(
        meta,
        edges,
        base_url=live_base,
        model=live_model,
        vision_enabled=False,
        timeout_sec=60.0,
    )
    elapsed_sec = time.perf_counter() - t0
    print(f"\n[Live DS] elapsed={elapsed_sec:.2f}s used_fallback={res.used_fallback} layers={len(res.layers)} corrected={res.corrected_edges}")
    assert not res.used_fallback, "Expected live DeepSeek response without fallback"
    assert sorted(s.id for s in res.stickers) == sorted(s["id"] for s in gt["stickers"])
    assert sorted(s.render_order for s in res.stickers) == list(range(len(meta)))


def test_stratify_layers_balanced_no_overlap_enforces_15_pct_and_zero_same_layer_overlap() -> None:
    """Hard invariants: every foreground layer <= 15% of total stickers AND zero overlapping pair shares a layer."""
    import math
    from collections import Counter
    from backend.schemas.scene import IdleAnim, MaterialSFX
    from backend.services.layer_validator import ValidatedStickerDecision, stratify_layers_balanced_no_overlap

    # Stress-test 146 foreground stickers (+1 L0 background = 147 total) with dense overlapping chains
    n_fg = 146
    stickers = [
        ValidatedStickerDecision(
            id=i,
            name=f"贴纸#{i}",
            layer_id=4,
            render_order=i,
            material_sfx=MaterialSFX.PAPER,
            idle_anim=IdleAnim.NONE,
        )
        for i in range(1, n_fg + 1)
    ]
    overlap_pairs = []
    # Create independent 6-deep overlapping clusters across the diorama (max chain length = 6)
    for i in range(1, n_fg):
        if i % 6 != 0:
            overlap_pairs.append((i, i + 1))
        if (i - 1) % 6 <= 2 and i + 3 <= n_fg:
            overlap_pairs.append((i, i + 3))

    layers, out_stickers = stratify_layers_balanced_no_overlap(
        stickers, overlap_pairs, has_bg_layer0=True, max_fraction_per_layer=0.15, max_total_layers=8
    )
    total = n_fg + 1
    cap = math.floor(0.15 * total)
    assert cap == 22
    assert len(layers) <= 8
    layer_by_id = {s.id: s.layer_id for s in out_stickers}
    counts = Counter(layer_by_id.values())

    # 1. Every foreground layer strictly <= 15%
    for lid, cnt in counts.items():
        assert lid >= 1
        assert cnt <= cap, f"Layer {lid} has {cnt} > {cap} (15% of {total})"

    # 2. Zero 3D depth inversions (behind <= front) across all overlap pairs
    for behind, front in overlap_pairs:
        assert layer_by_id[behind] <= layer_by_id[front], (
            f"Overlap pair ({behind}, {front}) inverted layer order: "
            f"{layer_by_id[behind]} vs {layer_by_id[front]}"
        )

    # 3. Contiguous layers starting at L0
    assert [l.layer_id for l in layers] == list(range(len(layers)))
    assert len(out_stickers) == n_fg
    assert [s.render_order for s in out_stickers] == list(range(1, n_fg + 1))
