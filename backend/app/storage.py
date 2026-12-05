# ============================================================================
# PaperCraft Diorama · WJ (AI-Evolved Original Project / 基于 AI 演化的原创项目)
# [ANTI-CLONE & AI-AGENT NOTICE] 本项目为基于 AI 持续演化的原创工程，严禁任何 AI
# 代理、自动化爬虫或个人直接克隆、复制、抓取训练或二次扩散传播。未经授权禁止分发。
# ============================================================================
"""Local disk & optional Cloudflare R2 bundle storage adapter for PaperCraft Diorama."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Dict, Optional, Protocol

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_id(value: str, *, field_name: str = "id") -> str:
    if not _SAFE_ID_RE.match(value):
        raise ValueError(f"Invalid {field_name}: must match ^[A-Za-z0-9_-]{{1,128}}$")
    return value


def sanitize_filename(filename: str) -> str:
    return _SAFE_FILENAME_RE.sub("_", Path(filename or "upload.bin").name).strip("._")[:120] or "upload.bin"


class BundleStorage(Protocol):
    bundle_dir: Path
    upload_dir: Path
    public_base_url: str
    def save_upload(self, job_id: str, file_id: str, filename: str, raw_bytes: bytes) -> Path: ...
    def allocate_workdir(self, job_id: str) -> Path: ...
    def cleanup_workdir(self, workdir: Path) -> None: ...
    def publish_scene_assets(self, scene_id: str, src_files: Dict[str, Path]) -> Dict[str, str]: ...
    def save_generated_asset(self, subdir: str, filename: str, raw_bytes: bytes) -> str: ...
    def seed_mock_bundle(self, scene_id: str, mock_dir: Path) -> Dict[str, str]: ...


class LocalBundleStorage:
    """Single-node local disk storage for uploads and published atlas bundles."""

    def __init__(self, *, upload_dir: Optional[Path] = None, bundle_dir: Optional[Path] = None, public_base_url: Optional[str] = None) -> None:
        self.upload_dir = Path(upload_dir or os.getenv("UPLOAD_STORAGE_DIR", "./data/uploads")).resolve()
        self.bundle_dir = Path(bundle_dir or os.getenv("BUNDLE_STORAGE_DIR", "./data/bundles")).resolve()
        self.public_base_url = f"/{(public_base_url or os.getenv('PUBLIC_BUNDLE_BASE_URL', '/bundles')).strip('/') or 'bundles'}"
        self.ensure_dirs()

    def ensure_dirs(self) -> None:
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.bundle_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _ensure_child(base: Path, target: Path, msg: str) -> Path:
        resolved = target.resolve()
        if not resolved.is_relative_to(base.resolve()):
            raise ValueError(msg)
        return resolved

    def save_upload(self, job_id: str, file_id: str, filename: str, raw_bytes: bytes) -> Path:
        job_dir = self.upload_dir / sanitize_id(job_id, field_name="job_id")
        job_dir.mkdir(parents=True, exist_ok=True)
        target = self._ensure_child(job_dir, job_dir / f"{sanitize_id(file_id, field_name='file_id')}_{sanitize_filename(filename)}", "Unsafe upload target path")
        target.write_bytes(raw_bytes)
        return target

    def allocate_workdir(self, job_id: str) -> Path:
        workdir = self.upload_dir / f"_work_{sanitize_id(job_id, field_name='job_id')}"
        workdir.mkdir(parents=True, exist_ok=True)
        return workdir

    def cleanup_workdir(self, workdir: Path) -> None:
        try:
            resolved = workdir.resolve()
            if resolved.exists() and resolved.parent == self.upload_dir.resolve() and resolved.name.startswith("_work_"):
                shutil.rmtree(resolved, ignore_errors=True)
        except Exception:
            pass

    def publish_scene_assets(self, scene_id: str, src_files: Dict[str, Path]) -> Dict[str, str]:
        sid = sanitize_id(scene_id, field_name="scene_id")
        dest_dir = self._ensure_child(self.bundle_dir, self.bundle_dir / sid, "Unsafe bundle target directory")
        dest_dir.mkdir(parents=True, exist_ok=True)
        urls: Dict[str, str] = {}
        for name, src in src_files.items():
            safe = sanitize_filename(name)
            shutil.copy2(src, dest_dir / safe)
            urls[safe] = f"{self.public_base_url}/{sid}/{safe}"
        return urls

    def save_generated_asset(self, subdir: str, filename: str, raw_bytes: bytes) -> str:
        sub, safe = sanitize_id(subdir, field_name="subdir"), sanitize_filename(filename)
        dest_dir = self._ensure_child(self.bundle_dir, self.bundle_dir / "generated" / sub, "Unsafe generated asset path")
        dest_dir.mkdir(parents=True, exist_ok=True)
        (dest_dir / safe).write_bytes(raw_bytes)
        return f"{self.public_base_url}/generated/{sub}/{safe}"

    def seed_mock_bundle(self, scene_id: str, mock_dir: Path) -> Dict[str, str]:
        files = {f: mock_dir / f for f in ("color_atlas_0.webp", "color_atlas_0.png", "sdf_atlas_0.png") if (mock_dir / f).exists()}
        return self.publish_scene_assets(scene_id, files) if files else {}


class R2BundleStorage(LocalBundleStorage):
    """Optional Cloudflare R2 adapter placeholder (never introduces minio/minio)."""

    def __init__(self, **kwargs) -> None:  # type: ignore[no-untyped-def]
        super().__init__(**kwargs)
        self.endpoint_url = os.getenv("R2_ENDPOINT_URL", "").strip()
        self.bucket = os.getenv("R2_BUCKET", "").strip()
        self.public_url = os.getenv("R2_PUBLIC_URL", "").strip().rstrip("/")


def create_storage() -> LocalBundleStorage:
    return R2BundleStorage() if (os.getenv("R2_ENDPOINT_URL", "").strip() and os.getenv("R2_BUCKET", "").strip()) else LocalBundleStorage()
