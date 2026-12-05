"""End-to-end closed-loop FastAPI + SQLite WAL + SSE + CV + ImageGen quota integration tests."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.schemas.scene import (
    HealthResponse,
    JobCreateResponse,
    JobProgressEvent,
    JobStage,
    JobStatus,
    JobStatusResponse,
    SceneListResponse,
    SceneManifest,
    SheetGenerateResponse,
    StickerRepairResponse,
    UploadFileResponse,
)


def _encode_jpg(bgr: np.ndarray, quality: int = 92) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return buf.tobytes()


def _make_qc_passing_sheet_and_ref() -> tuple[bytes, bytes, int]:
    """Build a sharp 2400x3200 framed sheet photo + matching 2400x3200 reference photo that pass all 4 QC gates."""
    w, h = 2400, 3200
    sheet = np.full((h, w, 3), (40, 34, 30), dtype=np.uint8)
    ref = np.full((h, w, 3), (40, 34, 30), dtype=np.uint8)

    # Paper occupies ~72% area centered with >150 px dark walnut border
    x0, y0 = int(w * 0.08), int(h * 0.075)
    x1, y1 = int(w * 0.92), int(h * 0.925)
    cv2.rectangle(sheet, (x0, y0), (x1, y1), (244, 240, 232), -1)
    cv2.rectangle(ref, (x0, y0), (x1, y1), (238, 234, 224), -1)

    rng = np.random.default_rng(42)
    n_stickers = 9
    ps = 340
    placed_patches: List[tuple[np.ndarray, np.ndarray]] = []

    for idx in range(n_stickers):
        msk = np.zeros((ps, ps), dtype=np.uint8)
        c = ps // 2
        r = int(ps * 0.40)
        if idx % 2 == 0:
            cv2.circle(msk, (c, c), r, 255, -1)
        else:
            cv2.rectangle(msk, (c - r, c - int(r * 0.8)), (c + r, c + int(r * 0.8)), 255, -1)

        art = np.zeros((ps, ps, 3), dtype=np.uint8)
        art[:, :] = rng.integers(55, 205, size=3, dtype=np.uint8)
        for _ in range(10):
            p1 = tuple(int(v) for v in rng.integers(ps // 6, ps * 5 // 6, size=2))
            p2 = tuple(int(v) for v in rng.integers(ps // 6, ps * 5 // 6, size=2))
            cv2.line(art, p1, p2, tuple(int(v) for v in rng.integers(20, 240, size=3)), 10)
        for _ in range(6):
            pt = tuple(int(v) for v in rng.integers(ps // 4, ps * 3 // 4, size=2))
            cv2.circle(art, pt, int(rng.integers(14, 30)), tuple(int(v) for v in rng.integers(20, 240, size=3)), -1)
        cv2.rectangle(art, (c - 75, c + 15), (c + 75, c + 95), (50, 140, 200), -1)
        cnts, _ = cv2.findContours(msk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(art, cnts, -1, (22, 18, 16), 8)
        placed_patches.append((art, msk))

        # Place on 3x3 grid inside sheet paper
        row, col = divmod(idx, 3)
        sx = x0 + int((col + 0.5) * (x1 - x0) / 3)
        sy = y0 + int((row + 0.5) * (y1 - y0) / 3)
        px0, py0 = sx - ps // 2, sy - ps // 2
        a = msk[:, :, None].astype(np.float32) / 255.0
        sheet[py0 : py0 + ps, px0 : px0 + ps] = np.round(
            sheet[py0 : py0 + ps, px0 : px0 + ps].astype(np.float32) * (1.0 - a) + art.astype(np.float32) * a
        ).astype(np.uint8)

    # Place stickers onto reference diorama with controlled partial overlap
    ref_positions = [
        (x0 + 420, y0 + 520, 1.0, 0.0),
        (x0 + 620, y0 + 560, 1.0, 6.0),
        (x0 + 1050, y0 + 540, 1.05, -5.0),
        (x0 + 1480, y0 + 600, 0.96, 4.0),
        (x0 + 520, y0 + 1220, 1.0, -7.0),
        (x0 + 960, y0 + 1260, 1.08, 3.0),
        (x0 + 1460, y0 + 1320, 0.98, -4.0),
        (x0 + 680, y0 + 1950, 1.02, 5.0),
        (x0 + 1280, y0 + 2020, 1.04, -3.0),
    ]
    for (art, msk), (cx, cy, sc, rot) in zip(placed_patches, ref_positions):
        rgba = np.dstack([art, msk])
        M = cv2.getRotationMatrix2D((ps / 2.0, ps / 2.0), -rot, sc)
        M[0, 2] += cx - ps / 2.0
        M[1, 2] += cy - ps / 2.0
        warped = cv2.warpAffine(rgba, M, (w, h), flags=cv2.INTER_LINEAR)
        wa = warped[:, :, 3:4].astype(np.float32) / 255.0
        ref[:] = np.round(ref.astype(np.float32) * (1.0 - wa) + warped[:, :, :3].astype(np.float32) * wa).astype(np.uint8)

    return _encode_jpg(sheet), _encode_jpg(ref), n_stickers


@pytest.fixture
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "test.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file}")
    monkeypatch.setenv("UPLOAD_STORAGE_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("BUNDLE_STORAGE_DIR", str(tmp_path / "bundles"))
    monkeypatch.setenv("PUBLIC_BUNDLE_BASE_URL", "/bundles")
    monkeypatch.setenv("CV_ENGINE", "lite")
    monkeypatch.setenv("IMAGEGEN_DAILY_QUOTA_PER_USER", "5")
    monkeypatch.setenv("IMAGEGEN_API_KEY", "")
    # Point DeepSeek to an unreachable closed port so closed-loop tests run fast & offline via MFAS/LP fallback
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "http://127.0.0.1:9/v1")

    app = create_app()
    with TestClient(app) as client:
        yield client


def test_health_and_seeded_mock_scene(isolated_client: TestClient) -> None:
    r_health = isolated_client.get("/health")
    assert r_health.status_code == 200
    health = HealthResponse.model_validate(r_health.json())
    assert health.status == "ok"
    assert health.cv_engine == "lite"

    r_list = isolated_client.get("/api/v1/scenes")
    assert r_list.status_code == 200
    scenes = SceneListResponse.model_validate(r_list.json())
    assert scenes.total >= 1
    seeded = scenes.scenes[0]
    assert seeded.scene_id == "mock-afternoon-coffee"

    r_get = isolated_client.get(f"/api/v1/scenes/{seeded.scene_id}")
    assert r_get.status_code == 200
    manifest = SceneManifest.model_validate(r_get.json())
    assert manifest.share_code == seeded.share_code
    for url in manifest.color_atlas_urls + manifest.sdf_atlas_urls:
        r_asset = isolated_client.get(url)
        assert r_asset.status_code == 200
        assert len(r_asset.content) > 0


def test_full_upload_qc_sse_pipeline_scene_patch_and_share(isolated_client: TestClient) -> None:
    # 1. Create job
    r_job = isolated_client.post("/api/v1/jobs")
    assert r_job.status_code == 200
    job_created = JobCreateResponse.model_validate(r_job.json())
    job_id = job_created.job_id

    # 2. QC reject bad (low-res) image
    tiny_bgr = np.full((600, 800, 3), 240, dtype=np.uint8)
    bad_jpg = _encode_jpg(tiny_bgr)
    r_bad = isolated_client.post(
        f"/api/v1/jobs/{job_id}/upload",
        data={"role": "sheet"},
        files={"file": ("tiny.jpg", io.BytesIO(bad_jpg), "image/jpeg")},
    )
    assert r_bad.status_code == 200
    bad_up = UploadFileResponse.model_validate(r_bad.json())
    assert not bad_up.quality.passed
    assert len(bad_up.quality.reasons) >= 1

    # Cannot start job before valid sheet + reference uploaded
    r_early = isolated_client.post(f"/api/v1/jobs/{job_id}/start", json={"title": "不应启动", "use_vision": False})
    assert r_early.status_code == 400

    # 3. QC pass clean sheet + reference
    sheet_jpg, ref_jpg, expected_n = _make_qc_passing_sheet_and_ref()
    r_sheet = isolated_client.post(
        f"/api/v1/jobs/{job_id}/upload",
        data={"role": "sheet"},
        files={"file": ("sheet_0.jpg", io.BytesIO(sheet_jpg), "image/jpeg")},
    )
    assert r_sheet.status_code == 200
    up_sheet = UploadFileResponse.model_validate(r_sheet.json())
    assert up_sheet.quality.passed, f"Expected sheet QC pass, got {up_sheet.quality.reasons}"

    r_ref = isolated_client.post(
        f"/api/v1/jobs/{job_id}/upload",
        data={"role": "reference"},
        files={"file": ("reference.jpg", io.BytesIO(ref_jpg), "image/jpeg")},
    )
    assert r_ref.status_code == 200
    up_ref = UploadFileResponse.model_validate(r_ref.json())
    assert up_ref.quality.passed, f"Expected reference QC pass, got {up_ref.quality.reasons}"

    # 4. Start job
    r_start = isolated_client.post(
        f"/api/v1/jobs/{job_id}/start",
        json={"title": "闭环测试造景", "use_vision": False},
    )
    assert r_start.status_code == 200
    started = JobStatusResponse.model_validate(r_start.json())
    assert started.status == JobStatus.RUNNING
    assert started.sheet_count == 1
    assert started.has_reference is True

    # 5. Stream SSE /events until completed
    events: List[JobProgressEvent] = []
    with isolated_client.stream("GET", f"/api/v1/jobs/{job_id}/events") as stream_resp:
        assert stream_resp.status_code == 200
        for line in stream_resp.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            payload = line[len("data:") :].strip()
            ev = JobProgressEvent.model_validate_json(payload)
            events.append(ev)
            if ev.status in {JobStatus.COMPLETED, JobStatus.FAILED} or ev.stage in {JobStage.DONE, JobStage.ERROR}:
                break

    assert events, "Expected at least one SSE event"
    final_ev = events[-1]
    assert final_ev.status == JobStatus.COMPLETED, f"Job failed: {final_ev}"
    assert final_ev.stage == JobStage.DONE
    assert final_ev.scene_id and final_ev.share_code

    # 6. Verify scenes list, scene detail, share endpoint, and atlas URLs return 200
    scene_id = final_ev.scene_id
    share_code = final_ev.share_code

    r_scenes = isolated_client.get("/api/v1/scenes")
    assert r_scenes.status_code == 200
    listed = SceneListResponse.model_validate(r_scenes.json())
    assert any(s.scene_id == scene_id for s in listed.scenes)

    r_scene = isolated_client.get(f"/api/v1/scenes/{scene_id}")
    assert r_scene.status_code == 200
    manifest = SceneManifest.model_validate(r_scene.json())
    assert manifest.title == "闭环测试造景"
    assert len(manifest.stickers) == expected_n
    assert sorted(s.render_order for s in manifest.stickers) == list(range(expected_n))
    assert manifest.revision == 1

    r_share = isolated_client.get(f"/api/v1/share/{share_code}")
    assert r_share.status_code == 200
    shared_manifest = SceneManifest.model_validate(r_share.json())
    assert shared_manifest.scene_id == scene_id

    for url in manifest.color_atlas_urls + manifest.sdf_atlas_urls:
        r_atlas = isolated_client.get(url)
        assert r_atlas.status_code == 200
        assert len(r_atlas.content) > 100

    # 7. PATCH optimistic lock: update layer_id/render_order, verify revision increments & persists, 409 on stale revision
    first_sticker = manifest.stickers[0]
    new_layer = min(9, first_sticker.layer_id + 1) if manifest.layers else first_sticker.layer_id
    new_ro = len(manifest.stickers) - 1
    r_patch = isolated_client.patch(
        f"/api/v1/scenes/{scene_id}",
        json={
            "expected_revision": 1,
            "stickers": [{"id": first_sticker.id, "layer_id": new_layer, "render_order": new_ro}],
        },
    )
    assert r_patch.status_code == 200
    patched = SceneManifest.model_validate(r_patch.json())
    assert patched.revision == 2
    patched_sticker = next(s for s in patched.stickers if s.id == first_sticker.id)
    assert patched_sticker.layer_id == new_layer
    assert patched_sticker.render_order == new_ro

    # Verify persistence across subsequent GET
    r_reget = isolated_client.get(f"/api/v1/scenes/{scene_id}")
    assert r_reget.status_code == 200
    persisted = SceneManifest.model_validate(r_reget.json())
    assert persisted.revision == 2
    assert next(s for s in persisted.stickers if s.id == first_sticker.id).layer_id == new_layer

    # Stale expected_revision=1 must return HTTP 409 Conflict
    r_conflict = isolated_client.patch(
        f"/api/v1/scenes/{scene_id}",
        json={
            "expected_revision": 1,
            "stickers": [{"id": first_sticker.id, "layer_id": 0}],
        },
    )
    assert r_conflict.status_code == 409

    # Late SSE subscriber on an already-completed job receives terminal snapshot and closes cleanly
    late_events: List[JobProgressEvent] = []
    with isolated_client.stream("GET", f"/api/v1/jobs/{job_id}/events") as late_stream:
        assert late_stream.status_code == 200
        for line in late_stream.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            late_events.append(JobProgressEvent.model_validate_json(line[len("data:") :].strip()))
    assert len(late_events) == 1
    assert late_events[0].status == JobStatus.COMPLETED
    assert late_events[0].stage == JobStage.DONE
    assert late_events[0].scene_id == scene_id

    # Missing resources return 404 cleanly
    assert isolated_client.get("/api/v1/jobs/job-missing").status_code == 404
    assert isolated_client.get("/api/v1/scenes/scene-missing").status_code == 404
    assert isolated_client.get("/api/v1/share/missingcode").status_code == 404
    assert isolated_client.get("/bundles/missing/atlas.png").status_code == 404
    assert (
        isolated_client.post(
            "/api/v1/stickers/9999/repair",
            json={"scene_id": scene_id, "user_id": "carol"},
        ).status_code
        == 404
    )

    # Max 4 sheets per job enforcement
    r_j2 = isolated_client.post("/api/v1/jobs")
    j2_id = r_j2.json()["job_id"]
    for idx in range(4):
        resp = isolated_client.post(
            f"/api/v1/jobs/{j2_id}/upload",
            data={"role": "sheet"},
            files={"file": (f"s{idx}.jpg", io.BytesIO(sheet_jpg), "image/jpeg")},
        )
        assert resp.status_code == 200 and resp.json()["quality"]["passed"]
    r_5th = isolated_client.post(
        f"/api/v1/jobs/{j2_id}/upload",
        data={"role": "sheet"},
        files={"file": ("s4.jpg", io.BytesIO(sheet_jpg), "image/jpeg")},
    )
    assert r_5th.status_code == 400

    # Retake contract: failed sheet/reference are ignored on start, and re-uploading reference supersedes prior reference
    r_j3 = isolated_client.post("/api/v1/jobs")
    j3_id = r_j3.json()["job_id"]
    assert isolated_client.post(
        f"/api/v1/jobs/{j3_id}/upload",
        data={"role": "sheet"},
        files={"file": ("bad_sheet.jpg", io.BytesIO(bad_jpg), "image/jpeg")},
    ).json()["quality"]["passed"] is False
    assert isolated_client.post(
        f"/api/v1/jobs/{j3_id}/upload",
        data={"role": "sheet"},
        files={"file": ("good_sheet.jpg", io.BytesIO(sheet_jpg), "image/jpeg")},
    ).json()["quality"]["passed"] is True
    assert isolated_client.post(
        f"/api/v1/jobs/{j3_id}/upload",
        data={"role": "reference"},
        files={"file": ("good_ref1.jpg", io.BytesIO(ref_jpg), "image/jpeg")},
    ).json()["quality"]["passed"] is True
    assert isolated_client.get(f"/api/v1/jobs/{j3_id}").json()["status"] == "qc_passed"

    # Superseding reference with a failed retake resets readiness and blocks /start
    assert isolated_client.post(
        f"/api/v1/jobs/{j3_id}/upload",
        data={"role": "reference"},
        files={"file": ("bad_ref_retake.jpg", io.BytesIO(bad_jpg), "image/jpeg")},
    ).json()["quality"]["passed"] is False
    j3_after_bad_retake = isolated_client.get(f"/api/v1/jobs/{j3_id}").json()
    assert j3_after_bad_retake["has_reference"] is False
    assert j3_after_bad_retake["status"] == "pending"
    assert isolated_client.post(f"/api/v1/jobs/{j3_id}/start", json={"use_vision": False}).status_code == 400

    # Uploading a valid reference retake restores readiness
    assert isolated_client.post(
        f"/api/v1/jobs/{j3_id}/upload",
        data={"role": "reference"},
        files={"file": ("good_ref2.jpg", io.BytesIO(ref_jpg), "image/jpeg")},
    ).json()["quality"]["passed"] is True
    j3_ready = isolated_client.get(f"/api/v1/jobs/{j3_id}").json()
    assert j3_ready["sheet_count"] == 1
    assert j3_ready["has_reference"] is True
    assert j3_ready["status"] == "qc_passed"


def test_imagegen_daily_quota_enforced_before_upstream(
    isolated_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Enable fake upstream URL + key to prove HTTP 429 fires BEFORE any upstream HTTP call
    monkeypatch.setenv("IMAGEGEN_API_KEY", "test-fake-key")
    upstream_calls = 0

    async def fake_upstream(prompt: str, *, size: str = "1024x1024", transparent_bg: bool = False) -> bytes:
        nonlocal upstream_calls
        upstream_calls += 1
        # Minimal 1x1 PNG
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGBA", (64, 64), (200, 100, 80, 255)).save(buf, format="PNG")
        return buf.getvalue()

    monkeypatch.setattr("backend.services.imagegen._call_upstream_imagegen", fake_upstream)

    # Mix repair_sticker and generate_sheet across the same user_id up to daily quota=5
    for idx in range(3):
        r = isolated_client.post(
            "/api/v1/sheets/generate",
            json={"theme": f"forest-{idx}", "grid_size": 4, "user_id": "alice"},
        )
        assert r.status_code == 200
        body = SheetGenerateResponse.model_validate(r.json())
        assert body.quota_remaining == 5 - (idx + 1)
        assert isolated_client.get(body.sheet_image_url).status_code == 200

    for idx in range(2):
        r = isolated_client.post(
            "/api/v1/stickers/1/repair",
            json={"scene_id": "mock-afternoon-coffee", "prompt_hint": "fix glare", "user_id": "alice"},
        )
        assert r.status_code == 200
        body = StickerRepairResponse.model_validate(r.json())
        assert body.quota_remaining == 2 - (idx + 1)
        assert isolated_client.get(body.repaired_image_url).status_code == 200

    assert upstream_calls == 5

    # 6th call for "alice" MUST return HTTP 429 BEFORE calling upstream
    r_exceeded_sheet = isolated_client.post(
        "/api/v1/sheets/generate",
        json={"theme": "overflow", "grid_size": 3, "user_id": "alice"},
    )
    assert r_exceeded_sheet.status_code == 429

    r_exceeded_repair = isolated_client.post(
        "/api/v1/stickers/1/repair",
        json={"scene_id": "mock-afternoon-coffee", "user_id": "alice"},
    )
    assert r_exceeded_repair.status_code == 429
    assert upstream_calls == 5, "Upstream ImageGen must NOT be called once quota is exceeded"

    # Different user still has full independent quota
    r_bob = isolated_client.post(
        "/api/v1/sheets/generate",
        json={"theme": "bakery", "grid_size": 3, "user_id": "bob"},
    )
    assert r_bob.status_code == 200
    assert r_bob.json()["quota_remaining"] == 4
    assert upstream_calls == 6


def test_patch_scene_validation_and_retake_file_cleanup(
    isolated_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene_id = "mock-afternoon-coffee"
    manifest = SceneManifest.model_validate(isolated_client.get(f"/api/v1/scenes/{scene_id}").json())
    n_stickers = len(manifest.stickers)
    assert n_stickers >= 3
    valid_layers = {l.layer_id for l in manifest.layers}
    missing_layer = next(i for i in range(10) if i not in valid_layers)

    # 1. Invalid layer_id (exists in schema 0..9, absent from manifest.layers) -> HTTP 400
    r_bad_layer = isolated_client.patch(
        f"/api/v1/scenes/{scene_id}",
        json={
            "expected_revision": manifest.revision,
            "stickers": [{"id": manifest.stickers[0].id, "layer_id": missing_layer}],
        },
    )
    assert r_bad_layer.status_code == 400

    # 2. Non-finite floats (NaN / Infinity in transform or layer z_base) -> HTTP 400 (never persisted as null)
    r_nan_transform = isolated_client.patch(
        f"/api/v1/scenes/{scene_id}",
        content=(
            f'{{"expected_revision": {manifest.revision}, "stickers": [{{"id": {manifest.stickers[0].id}, '
            f'"transform": {{"cx": NaN, "cy": 100.0, "scale": 1.0, "rotation_deg": 0.0}}}}]}}'
        ),
        headers={"Content-Type": "application/json"},
    )
    assert r_nan_transform.status_code == 400

    r_inf_layer = isolated_client.patch(
        f"/api/v1/scenes/{scene_id}",
        content=f'{{"expected_revision": {manifest.revision}, "layers": [{{"layer_id": 0, "z_base": Infinity}}]}}',
        headers={"Content-Type": "application/json"},
    )
    assert r_inf_layer.status_code == 400

    # Scene must remain cleanly readable at unchanged revision
    after_reject = SceneManifest.model_validate(isolated_client.get(f"/api/v1/scenes/{scene_id}").json())
    assert after_reject.revision == manifest.revision

    # 3. Duplicate render_order values in PATCH are normalized to strictly contiguous 0..N-1
    r_dup = isolated_client.patch(
        f"/api/v1/scenes/{scene_id}",
        json={
            "expected_revision": manifest.revision,
            "stickers": [
                {"id": manifest.stickers[0].id, "render_order": 2},
                {"id": manifest.stickers[1].id, "render_order": 2},
                {"id": manifest.stickers[2].id, "render_order": 2},
            ],
        },
    )
    assert r_dup.status_code == 200
    normalized = SceneManifest.model_validate(r_dup.json())
    assert normalized.revision == manifest.revision + 1
    assert sorted(s.render_order for s in normalized.stickers) == list(range(n_stickers))

    # 4. Superseded reference file is unlinked from disk on retake
    sheet_jpg, ref_jpg, _ = _make_qc_passing_sheet_and_ref()
    j_id = isolated_client.post("/api/v1/jobs").json()["job_id"]
    r_ref1 = isolated_client.post(
        f"/api/v1/jobs/{j_id}/upload",
        data={"role": "reference"},
        files={"file": ("ref1.jpg", io.BytesIO(ref_jpg), "image/jpeg")},
    )
    assert r_ref1.status_code == 200 and r_ref1.json()["quality"]["passed"]
    job_upload_dir = tmp_path / "uploads" / j_id
    files_after_first = list(job_upload_dir.glob("*"))
    assert len(files_after_first) == 1
    first_ref_path = files_after_first[0]

    r_ref2 = isolated_client.post(
        f"/api/v1/jobs/{j_id}/upload",
        data={"role": "reference"},
        files={"file": ("ref2.jpg", io.BytesIO(ref_jpg), "image/jpeg")},
    )
    assert r_ref2.status_code == 200 and r_ref2.json()["quality"]["passed"]
    assert not first_ref_path.exists(), "Superseded reference file must be unlinked from disk"
    files_after_second = list(job_upload_dir.glob("*"))
    assert len(files_after_second) == 1

    # Also verify sheet upload is rejected once job enters RUNNING/COMPLETED and use_vision=False skips draw_som_image
    def _forbid_som(*_args, **_kwargs):
        raise AssertionError("draw_som_image must not be called when use_vision=False")

    monkeypatch.setattr("backend.workers.pipeline.draw_som_image", _forbid_som)
    assert isolated_client.post(
        f"/api/v1/jobs/{j_id}/upload",
        data={"role": "sheet"},
        files={"file": ("s1.jpg", io.BytesIO(sheet_jpg), "image/jpeg")},
    ).status_code == 200
    assert isolated_client.post(f"/api/v1/jobs/{j_id}/start", json={"use_vision": False}).status_code == 200
    assert (
        isolated_client.post(
            f"/api/v1/jobs/{j_id}/upload",
            data={"role": "sheet"},
            files={"file": ("late.jpg", io.BytesIO(sheet_jpg), "image/jpeg")},
        ).status_code
        == 409
    )
    with isolated_client.stream("GET", f"/api/v1/jobs/{j_id}/events") as stream_resp:
        assert stream_resp.status_code == 200
        for line in stream_resp.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            ev = JobProgressEvent.model_validate_json(line[len("data:") :].strip())
            if ev.status in {JobStatus.COMPLETED, JobStatus.FAILED}:
                assert ev.status == JobStatus.COMPLETED
                break


def test_blank_card_delete_file_and_sheet_object_zoom_segment(
    isolated_client: TestClient, tmp_path: Path
) -> None:
    """Verify 3-category uploads (sheet/reference/blank_card), DELETE file, auto object detect, & point zoom."""
    sheet_jpg, ref_jpg, expected_count = _make_qc_passing_sheet_and_ref()
    j_id = isolated_client.post("/api/v1/jobs").json()["job_id"]

    # 1. Upload sheet + reference + blank_card
    r_sheet = isolated_client.post(
        f"/api/v1/jobs/{j_id}/upload",
        data={"role": "sheet"},
        files={"file": ("sheet_a.jpg", io.BytesIO(sheet_jpg), "image/jpeg")},
    )
    assert r_sheet.status_code == 200 and r_sheet.json()["quality"]["passed"]
    sheet_fid = r_sheet.json()["file_id"]

    r_ref = isolated_client.post(
        f"/api/v1/jobs/{j_id}/upload",
        data={"role": "reference"},
        files={"file": ("ref.jpg", io.BytesIO(ref_jpg), "image/jpeg")},
    )
    assert r_ref.status_code == 200 and r_ref.json()["quality"]["passed"]

    r_blank = isolated_client.post(
        f"/api/v1/jobs/{j_id}/upload",
        data={"role": "blank_card"},
        files={"file": ("blank.jpg", io.BytesIO(ref_jpg), "image/jpeg")},
    )
    assert r_blank.status_code == 200 and r_blank.json()["quality"]["passed"]
    blank_fid = r_blank.json()["file_id"]

    status = isolated_client.get(f"/api/v1/jobs/{j_id}").json()
    assert status["sheet_count"] == 1
    assert status["has_reference"] is True
    assert status["has_blank_card"] is True

    # 2. Auto-detect sticker objects on sheet
    r_objs = isolated_client.get(f"/api/v1/jobs/{j_id}/files/{sheet_fid}/objects")
    assert r_objs.status_code == 200
    objs_data = r_objs.json()
    assert len(objs_data["objects"]) >= expected_count - 1
    first_obj = objs_data["objects"][0]
    assert len(first_obj["bbox_norm"]) == 4
    assert len(first_obj["polygon_norm"]) >= 3

    # 3. Delete one auto object and recover it via click-to-zoom point segmentation
    cx = 0.5 * (first_obj["bbox_norm"][0] + first_obj["bbox_norm"][2])
    cy = 0.5 * (first_obj["bbox_norm"][1] + first_obj["bbox_norm"][3])
    r_del_obj = isolated_client.delete(
        f"/api/v1/jobs/{j_id}/files/{sheet_fid}/objects/{first_obj['object_id']}"
    )
    assert r_del_obj.status_code == 200
    assert len(r_del_obj.json()["objects"]) == len(objs_data["objects"]) - 1

    r_pt = isolated_client.post(
        f"/api/v1/jobs/{j_id}/files/{sheet_fid}/objects/point",
        json={"x": cx, "y": cy, "zoom_radius": 0.14},
    )
    assert r_pt.status_code == 200
    pt_data = r_pt.json()
    assert pt_data["found"] is True
    assert pt_data["added_object"]["source"] == "manual_zoom"
    assert len(pt_data["objects"]) == len(objs_data["objects"])

    # 4. DELETE blank_card and DELETE sheet (must unlink disk image + .segments.json sidecar!)
    r_del_blank = isolated_client.delete(f"/api/v1/jobs/{j_id}/files/{blank_fid}")
    assert r_del_blank.status_code == 200
    assert r_del_blank.json()["has_blank_card"] is False

    r_del_sheet = isolated_client.delete(f"/api/v1/jobs/{j_id}/files/{sheet_fid}")
    assert r_del_sheet.status_code == 200
    assert r_del_sheet.json()["sheet_count"] == 0
    assert r_del_sheet.json()["status"] == JobStatus.PENDING.value
    # Remaining upload files on disk should only be ref.jpg (no leftover sheet or sidecar)
    remaining_files = list((tmp_path / "uploads" / j_id).glob("*"))
    assert len(remaining_files) == 1 and remaining_files[0].name.endswith("ref.jpg")
