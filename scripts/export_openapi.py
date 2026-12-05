#!/usr/bin/env python3
"""Export OpenAPI 3.1 schema from backend contracts to JSON for frontend typegen."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _build_contract_app():
    """Fallback minimal FastAPI app exposing all closed-loop API contracts."""
    from fastapi import FastAPI, File, Form, UploadFile
    from backend.schemas.scene import (
        HealthResponse,
        JobCreateResponse,
        JobProgressEvent,
        JobStartRequest,
        JobStatusResponse,
        SceneListResponse,
        SceneManifest,
        ScenePatchRequest,
        SheetGenerateRequest,
        SheetGenerateResponse,
        StickerRepairRequest,
        StickerRepairResponse,
        UploadFileResponse,
        UploadRole,
    )

    app = FastAPI(title="PaperCraft Diorama API", version="0.1.0")

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse: ...

    @app.post("/api/v1/jobs", response_model=JobCreateResponse)
    def create_job() -> JobCreateResponse: ...

    @app.post("/api/v1/jobs/{job_id}/upload", response_model=UploadFileResponse)
    def upload_file(
        job_id: str,
        role: UploadRole = Form(...),
        file: UploadFile = File(...),
    ) -> UploadFileResponse: ...

    @app.post("/api/v1/jobs/{job_id}/start", response_model=JobStatusResponse)
    def start_job(job_id: str, body: JobStartRequest) -> JobStatusResponse: ...

    @app.get("/api/v1/jobs/{job_id}", response_model=JobStatusResponse)
    def get_job(job_id: str) -> JobStatusResponse: ...

    @app.get("/api/v1/jobs/{job_id}/events", response_model=JobProgressEvent)
    def stream_job_events(job_id: str) -> JobProgressEvent: ...

    @app.get("/api/v1/scenes", response_model=SceneListResponse)
    def list_scenes(limit: int = 20, offset: int = 0) -> SceneListResponse: ...

    @app.get("/api/v1/scenes/{scene_id}", response_model=SceneManifest)
    def get_scene(scene_id: str) -> SceneManifest: ...

    @app.get("/api/v1/share/{share_code}", response_model=SceneManifest)
    def get_shared_scene(share_code: str) -> SceneManifest: ...

    @app.patch("/api/v1/scenes/{scene_id}", response_model=SceneManifest)
    def patch_scene(scene_id: str, body: ScenePatchRequest) -> SceneManifest: ...

    @app.post("/api/v1/stickers/{sticker_id}/repair", response_model=StickerRepairResponse)
    def repair_sticker(sticker_id: int, body: StickerRepairRequest) -> StickerRepairResponse: ...

    @app.post("/api/v1/sheets/generate", response_model=SheetGenerateResponse)
    def generate_sheet(body: SheetGenerateRequest) -> SheetGenerateResponse: ...

    return app


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "backend" / "openapi.json"
    main_exists = (ROOT / "backend" / "app" / "main.py").exists() or (
        ROOT / "backend" / "app" / "main" / "__init__.py"
    ).exists()
    try:
        from backend.app.main import app  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        if main_exists or exc.name not in {"backend.app", "backend.app.main"}:
            raise
        app = _build_contract_app()

    schema = app.openapi()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Exported OpenAPI schema ({len(schema.get('paths', {}))} paths, {len(schema.get('components', {}).get('schemas', {}))} schemas) -> {out_path}")


if __name__ == "__main__":
    main()
