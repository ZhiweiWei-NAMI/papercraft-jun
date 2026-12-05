# ============================================================================
# PaperCraft Diorama · WJ (AI-Evolved Original Project / 基于 AI 演化的原创项目)
# 欢迎个人学习、技术交流与研究使用；未经授权请勿用于商业用途。详见 NOTICE.md。
# ============================================================================
"""FastAPI application gateway for PaperCraft Diorama closed-loop MVP."""

from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Optional
from uuid import uuid4

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from backend.app.db import Database, JobConflictError, JobValidationError, NotFoundError, QuotaExceededError, RevisionConflictError
from backend.app.storage import LocalBundleStorage, create_storage
from backend.schemas.scene import (
    DeleteFileResponse, HealthResponse, JobCreateResponse, JobProgressEvent, JobStartRequest, JobStatus,
    JobStatusResponse, PointSegmentRequest, PointSegmentResponse, SceneListResponse, SceneManifest,
    ScenePatchRequest, SheetGenerateRequest, SheetGenerateResponse, SheetObjectsResponse,
    StickerRepairRequest, StickerRepairResponse, UploadFileResponse, UploadRole,
)
from backend.services.imagegen import generate_sheet as generate_sheet_service, repair_sticker as repair_sticker_service
from backend.services.qc import MAX_UPLOAD_BYTES, run_upload_qc_and_autocrop
from backend.services.sheet_preview import delete_sheet_object, detect_sheet_objects, prob_sidecar_path, segment_sheet_point, segments_sidecar_path
from backend.workers.model_registry import CVEngineMode, ModelRegistry
from backend.workers.tasks import TaskRunner

APP_VERSION = "0.1.0"
MAX_SHEETS_PER_JOB = 4
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if "PYTEST_CURRENT_TEST" not in os.environ and (ROOT_DIR / ".env").is_file():
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT_DIR / ".env", override=False)
    except ImportError:
        pass
MOCK_DIR = ROOT_DIR / "frontend" / "public" / "mock"
logger = logging.getLogger(__name__)


async def _seed_mock_scene_if_empty(db: Database, storage: LocalBundleStorage) -> None:
    if not (manifest_file := MOCK_DIR / "manifest.json").exists():
        return
    manifest = SceneManifest.model_validate(json.loads(manifest_file.read_text(encoding="utf-8")))
    if url_map := await asyncio.to_thread(storage.seed_mock_bundle, manifest.scene_id, MOCK_DIR):
        manifest.color_atlas_urls = [url_map.get(Path(u).name, u) for u in manifest.color_atlas_urls]
        manifest.sdf_atlas_urls = [url_map.get(Path(u).name, u) for u in manifest.sdf_atlas_urls]
    await db.seed_scene_if_empty(manifest, thumbnail_url=manifest.color_atlas_urls[0] if manifest.color_atlas_urls else None)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    storage, db = create_storage(), Database()
    await db.connect()
    await _seed_mock_scene_if_empty(db, storage)
    runner = TaskRunner(db=db, storage=storage)
    await runner.start()
    app.state.storage, app.state.db, app.state.runner = storage, db, runner

    prewarm_task: Optional[asyncio.Task[None]] = None
    reg = ModelRegistry.instance()
    if reg.engine_mode == CVEngineMode.GPU:
        async def _prewarm() -> None:
            try:
                await asyncio.to_thread(reg.load_neural_modules)
            except Exception as exc:
                logger.warning("GPU model prewarm skipped: %s", exc)
        prewarm_task = asyncio.create_task(_prewarm(), name="papercraft-gpu-prewarm")
    try:
        yield
    finally:
        if prewarm_task is not None and not prewarm_task.done():
            prewarm_task.cancel()
        await runner.stop()
        await db.close()
        if ModelRegistry._instance is not None:
            ModelRegistry.reset_for_tests()


def _unlink_upload_paths(base_dir: Path, paths: list[str], *, exclude: str = "") -> None:
    base, excl = base_dir.resolve(), Path(exclude).resolve() if exclude else None
    for raw in paths:
        if not raw:
            continue
        try:
            target = Path(raw).resolve()
        except OSError as exc:
            logger.warning("Skipping invalid upload path %r: %s", raw, exc)
            continue
        if excl is not None and target == excl:
            continue
        for cand in (target, segments_sidecar_path(target), prob_sidecar_path(target)):
            try:
                resolved = cand.resolve()
                if resolved.is_relative_to(base):
                    resolved.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("Failed to unlink upload artifact %s: %s", cand, exc)


async def _resolve_sheet_image_path(db: Database, job_id: str, file_id: str, *, action: str) -> Path:
    frec = await db.get_job_file(job_id, file_id)
    if frec["role"] != UploadRole.SHEET.value:
        raise HTTPException(status_code=400, detail=f"仅支持对素材页（sheet）执行{action}")
    if not frec["passed"] or not frec["storage_path"]:
        raise HTTPException(status_code=400, detail=f"该素材页未通过质检，无法执行{action}")
    if not (img_path := Path(frec["storage_path"])).is_file():
        raise HTTPException(status_code=404, detail="素材页图片文件不存在，请重新上传")
    return img_path


def create_app() -> FastAPI:
    app = FastAPI(title="PaperCraft Diorama API", version=APP_VERSION, lifespan=lifespan)
    for exc_cls, code in ((NotFoundError, 404), (JobConflictError, 409), (RevisionConflictError, 409), (JobValidationError, 400), (QuotaExceededError, 429)):
        async def _handler(_req: Request, exc: Exception, _code: int = code) -> JSONResponse:
            return JSONResponse(status_code=_code, content={"detail": str(exc)})
        app.add_exception_handler(exc_cls, _handler)

    cors_env = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173")
    app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in cors_env.split(",") if o.strip()], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
    bundle_prefix = f"/{os.getenv('PUBLIC_BUNDLE_BASE_URL', '/bundles').strip('/') or 'bundles'}"

    @app.get(f"{bundle_prefix}/{{asset_path:path}}", include_in_schema=False)
    async def serve_bundle_asset(asset_path: str, request: Request) -> FileResponse:
        base_dir = request.app.state.storage.bundle_dir.resolve()
        target = (base_dir / asset_path).resolve()
        if not target.is_relative_to(base_dir) or not target.is_file():
            raise HTTPException(status_code=404, detail="Bundle asset not found")
        media = "application/octet-stream" if target.suffix.lower() == ".ktx2" else (mimetypes.guess_type(str(target))[0] or "application/octet-stream")
        return FileResponse(path=target, media_type=media, headers={"Cache-Control": "public, max-age=31536000, immutable"})

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(status="ok", cv_engine=os.getenv("CV_ENGINE", "lite"), deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"), version=APP_VERSION)

    @app.post("/api/v1/jobs", response_model=JobCreateResponse)
    async def create_job(request: Request) -> JobCreateResponse:
        return await request.app.state.db.create_job(f"job-{uuid4().hex[:12]}")

    @app.post("/api/v1/jobs/{job_id}/upload", response_model=UploadFileResponse)
    async def upload_file(request: Request, job_id: str, role: UploadRole = Form(...), file: UploadFile = File(...), auto_crop: bool = Form(True)) -> UploadFileResponse:
        db, storage = request.app.state.db, request.app.state.storage
        job = await db.get_job(job_id)
        if job.status not in {JobStatus.PENDING, JobStatus.QC_PASSED}:
            raise HTTPException(status_code=409, detail=f"Job '{job_id}' cannot accept uploads in state {job.status.value}")
        if role == UploadRole.SHEET and job.sheet_count >= MAX_SHEETS_PER_JOB:
            raise HTTPException(status_code=400, detail=f"最多仅支持上传 {MAX_SHEETS_PER_JOB} 张素材页")

        raw_bytes, filename = await file.read(MAX_UPLOAD_BYTES + 1), file.filename or "upload.jpg"
        quality, processed_bytes = await asyncio.to_thread(run_upload_qc_and_autocrop, raw_bytes, auto_crop=auto_crop)
        if quality.auto_cropped and not filename.lower().endswith((".jpg", ".jpeg")):
            filename = f"{Path(filename).stem}_autocrop.jpg"

        file_id = f"file-{uuid4().hex[:12]}"
        storage_path = str(await asyncio.to_thread(storage.save_upload, job_id, file_id, filename, processed_bytes)) if quality.passed else ""
        try:
            superseded = await db.add_job_file(file_id=file_id, job_id=job_id, role=role, filename=filename, storage_path=storage_path, quality=quality, max_sheets=MAX_SHEETS_PER_JOB)
        except Exception:
            if storage_path:
                await asyncio.to_thread(_unlink_upload_paths, storage.upload_dir, [storage_path])
            raise
        if superseded:
            await asyncio.to_thread(_unlink_upload_paths, storage.upload_dir, superseded, exclude=storage_path)
        return UploadFileResponse(file_id=file_id, job_id=job_id, role=role, filename=filename, quality=quality, preview_url=f"/api/v1/jobs/{job_id}/files/{file_id}/image" if quality.passed and storage_path else None)

    @app.get("/api/v1/jobs/{job_id}/files/{file_id}/image", include_in_schema=False)
    async def get_job_file_image(request: Request, job_id: str, file_id: str) -> FileResponse:
        frec = await request.app.state.db.get_job_file(job_id, file_id)
        if not frec["storage_path"]:
            raise HTTPException(status_code=404, detail="Uploaded file not found")
        target = Path(frec["storage_path"]).resolve()
        if not target.is_relative_to(request.app.state.storage.upload_dir.resolve()) or not target.is_file():
            raise HTTPException(status_code=404, detail="Uploaded file not found")
        return FileResponse(path=target, media_type=mimetypes.guess_type(str(target))[0] or "image/jpeg", headers={"Cache-Control": "private, max-age=3600"})

    @app.delete("/api/v1/jobs/{job_id}/files/{file_id}", response_model=DeleteFileResponse)
    async def delete_job_file(request: Request, job_id: str, file_id: str) -> DeleteFileResponse:
        removed_path, updated_job = await request.app.state.db.delete_job_file(job_id, file_id)
        if removed_path:
            await asyncio.to_thread(_unlink_upload_paths, request.app.state.storage.upload_dir, [removed_path])
        return DeleteFileResponse(deleted_file_id=file_id, job_id=job_id, status=updated_job.status, sheet_count=updated_job.sheet_count, has_reference=updated_job.has_reference, has_blank_card=updated_job.has_blank_card)

    @app.get("/api/v1/jobs/{job_id}/files/{file_id}/objects", response_model=SheetObjectsResponse)
    async def get_sheet_objects(request: Request, job_id: str, file_id: str, refresh: bool = False) -> SheetObjectsResponse:
        img_path = await _resolve_sheet_image_path(request.app.state.db, job_id, file_id, action="素材对象框选")
        return await asyncio.to_thread(detect_sheet_objects, job_id=job_id, file_id=file_id, image_path=img_path, registry=ModelRegistry.instance(), force_refresh=refresh)

    @app.post("/api/v1/jobs/{job_id}/files/{file_id}/objects/point", response_model=PointSegmentResponse)
    async def segment_sheet_object_at_point(request: Request, job_id: str, file_id: str, body: PointSegmentRequest = Body(...)) -> PointSegmentResponse:
        img_path = await _resolve_sheet_image_path(request.app.state.db, job_id, file_id, action="局部放大识别")
        return await asyncio.to_thread(segment_sheet_point, job_id=job_id, file_id=file_id, image_path=img_path, nx=body.x, ny=body.y, zoom_radius=body.zoom_radius, registry=ModelRegistry.instance())

    @app.delete("/api/v1/jobs/{job_id}/files/{file_id}/objects/{object_id}", response_model=SheetObjectsResponse)
    async def remove_sheet_object(request: Request, job_id: str, file_id: str, object_id: str) -> SheetObjectsResponse:
        frec = await request.app.state.db.get_job_file(job_id, file_id)
        if not frec["storage_path"] or not Path(frec["storage_path"]).is_file():
            raise HTTPException(status_code=404, detail="素材页图片文件不存在")
        if (updated := await asyncio.to_thread(delete_sheet_object, job_id=job_id, file_id=file_id, image_path=Path(frec["storage_path"]), object_id=object_id)) is None:
            raise HTTPException(status_code=404, detail=f"未找到素材对象 '{object_id}'")
        return updated

    @app.post("/api/v1/jobs/{job_id}/start", response_model=JobStatusResponse)
    async def start_job(request: Request, job_id: str, body: JobStartRequest = Body(...)) -> JobStatusResponse:
        updated = await request.app.state.db.try_start_job(job_id, title=body.title, use_vision=body.use_vision)
        await request.app.state.runner.enqueue(job_id)
        return updated

    @app.get("/api/v1/jobs/{job_id}", response_model=JobStatusResponse)
    async def get_job(request: Request, job_id: str) -> JobStatusResponse:
        return await request.app.state.db.get_job(job_id)

    @app.get("/api/v1/jobs/{job_id}/events", response_model=JobProgressEvent)
    async def stream_job_events(request: Request, job_id: str) -> StreamingResponse:
        await request.app.state.db.get_job(job_id)
        async def _sse() -> AsyncIterator[str]:
            yield f": {' ' * 2048}\n\n"
            async for event in request.app.state.runner.subscribe(job_id):
                if await request.is_disconnected():
                    break
                yield ": keepalive\n\n" if event is None else f"data: {event.model_dump_json()}\n\n"
        return StreamingResponse(_sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache, no-transform", "Connection": "keep-alive", "Content-Encoding": "identity", "X-Accel-Buffering": "no"})

    @app.get("/api/v1/scenes", response_model=SceneListResponse)
    async def list_scenes(request: Request, limit: int = 20, offset: int = 0) -> SceneListResponse:
        return await request.app.state.db.list_scenes(limit=max(1, min(100, limit)), offset=max(0, offset))

    @app.get("/api/v1/scenes/{scene_id}", response_model=SceneManifest)
    async def get_scene(request: Request, scene_id: str) -> SceneManifest:
        return await request.app.state.db.get_scene(scene_id)

    @app.get("/api/v1/share/{share_code}", response_model=SceneManifest)
    async def get_shared_scene(request: Request, share_code: str) -> SceneManifest:
        return await request.app.state.db.get_scene_by_share_code(share_code)

    @app.patch("/api/v1/scenes/{scene_id}", response_model=SceneManifest)
    async def patch_scene(request: Request, scene_id: str, body: ScenePatchRequest) -> SceneManifest:
        return await request.app.state.db.patch_scene(scene_id, body)

    @app.post("/api/v1/stickers/{sticker_id}/repair", response_model=StickerRepairResponse)
    async def repair_sticker(request: Request, sticker_id: int, body: StickerRepairRequest) -> StickerRepairResponse:
        return await repair_sticker_service(sticker_id, body, db=request.app.state.db, storage=request.app.state.storage)

    @app.post("/api/v1/sheets/generate", response_model=SheetGenerateResponse)
    async def generate_sheet(request: Request, body: SheetGenerateRequest) -> SheetGenerateResponse:
        return await generate_sheet_service(body, db=request.app.state.db, storage=request.app.state.storage)

    egg_html = Path(__file__).resolve().parent.parent / "static" / "egg.html"

    @app.get("/egg", include_in_schema=False)
    @app.get("/egg.html", include_in_schema=False)
    @app.get("/api/v1/egg", include_in_schema=False)
    async def get_easter_egg() -> FileResponse:
        if not egg_html.is_file():
            raise HTTPException(status_code=404, detail="Easter egg not found")
        return FileResponse(str(egg_html), media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-store, no-cache, must-revalidate"})

    return app


app = create_app()
