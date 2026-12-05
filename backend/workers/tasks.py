"""Single-process asyncio.Queue background worker + in-memory SSE pub/sub broker."""

from __future__ import annotations

import asyncio
import logging
from contextlib import suppress
from pathlib import Path
from typing import AsyncIterator, Dict, Optional, Set

from backend.app.db import Database
from backend.app.storage import LocalBundleStorage
from backend.schemas.scene import JobProgressEvent, JobStage, JobStatus, JobStatusResponse
from backend.workers.model_registry import ModelRegistry
from backend.workers.pipeline import run_diorama_pipeline

logger = logging.getLogger(__name__)
TERMINAL_STATUSES = {JobStatus.COMPLETED, JobStatus.FAILED}
TERMINAL_STAGES = {JobStage.DONE, JobStage.ERROR}


def _is_terminal(obj: JobStatusResponse | JobProgressEvent) -> bool:
    return obj.status in TERMINAL_STATUSES or obj.stage in TERMINAL_STAGES


def _event_from_job(job: JobStatusResponse) -> JobProgressEvent:
    return JobProgressEvent(
        job_id=job.job_id, status=job.status, stage=job.stage, progress=job.progress,
        message=job.message, scene_id=job.scene_id, share_code=job.share_code, error=job.error,
    )


class TaskRunner:
    """In-process single-worker asyncio queue and SSE event broker (no fork+CUDA)."""

    def __init__(self, *, db: Database, storage: LocalBundleStorage, registry: Optional[ModelRegistry] = None, subscriber_queue_maxsize: int = 64) -> None:
        self.db, self.storage, self.registry, self.subscriber_queue_maxsize = db, storage, registry, subscriber_queue_maxsize
        self._queue: Optional[asyncio.Queue[str]] = None
        self._worker_task: Optional[asyncio.Task[None]] = None
        self._subscribers: Dict[str, Set[asyncio.Queue[JobProgressEvent]]] = {}
        self._queued_ids: Set[str] = set()
        self._active_ids: Set[str] = set()
        self._stopping = False

    async def start(self, *, reconcile_interrupted: bool = True) -> None:
        if self._worker_task is not None and not self._worker_task.done():
            return
        if reconcile_interrupted and (reconciled := await self.db.fail_interrupted_running_jobs()):
            logger.warning("Reconciled %d interrupted running job(s) to failed on startup", reconciled)
        self._stopping = False
        self._queue = asyncio.Queue()
        self._worker_task = asyncio.create_task(self._worker_loop(), name="papercraft-task-worker")

    async def stop(self, timeout_sec: float = 5.0) -> None:
        self._stopping = True
        if self._worker_task is not None:
            self._worker_task.cancel()
            with suppress(asyncio.CancelledError, asyncio.TimeoutError):
                await asyncio.wait_for(self._worker_task, timeout=timeout_sec)
            self._worker_task = None
        self._queue = None
        self._queued_ids.clear()
        self._active_ids.clear()
        self._subscribers.clear()

    async def enqueue(self, job_id: str) -> None:
        if job_id in self._queued_ids or job_id in self._active_ids or _is_terminal(await self.db.get_job(job_id)):
            return
        if self._queue is None:
            await self.start(reconcile_interrupted=False)
        assert self._queue is not None
        if job_id not in self._queued_ids and job_id not in self._active_ids:
            self._queued_ids.add(job_id)
            await self._queue.put(job_id)

    def _broadcast(self, event: JobProgressEvent) -> None:
        for q in list(self._subscribers.get(event.job_id, ())):
            if q.full():
                with suppress(asyncio.QueueEmpty):
                    q.get_nowait()
            with suppress(asyncio.QueueFull):
                q.put_nowait(event)

    async def _publish(self, event: JobProgressEvent) -> None:
        await self.db.update_job(
            event.job_id, status=event.status, stage=event.stage, progress=event.progress,
            message=event.message, scene_id=event.scene_id, share_code=event.share_code, error=event.error,
        )
        self._broadcast(event)

    async def subscribe(self, job_id: str, *, heartbeat_sec: float = 15.0) -> AsyncIterator[Optional[JobProgressEvent]]:
        """Yield initial DB snapshot then live JobProgressEvents (or None on heartbeat timeout)."""
        q: asyncio.Queue[JobProgressEvent] = asyncio.Queue(maxsize=self.subscriber_queue_maxsize)
        subs = self._subscribers.setdefault(job_id, set())
        subs.add(q)
        try:
            initial = _event_from_job(await self.db.get_job(job_id))
            yield initial
            if _is_terminal(initial):
                return
            while not self._stopping:
                try:
                    event = await asyncio.wait_for(q.get(), timeout=heartbeat_sec)
                except asyncio.TimeoutError:
                    current = await self.db.get_job(job_id)
                    if _is_terminal(current):
                        yield _event_from_job(current)
                        return
                    yield None
                    continue
                yield event
                if _is_terminal(event):
                    return
        finally:
            subs.discard(q)
            if not subs and self._subscribers.get(job_id) is subs:
                self._subscribers.pop(job_id, None)

    async def _run_job(self, job_id: str) -> None:
        sheets, ref, blank = await self.db.get_passed_job_files_all(job_id)
        if not sheets or ref is None:
            raise ValueError("缺少通过质检的素材页或完成示意图")
        title, use_vision = await self.db.get_job_run_params(job_id)
        manifest = await run_diorama_pipeline(
            job_id=job_id, sheet_paths=[Path(item["storage_path"]) for item in sheets], ref_path=Path(ref["storage_path"]),
            blank_card_path=Path(blank["storage_path"]) if blank and blank.get("storage_path") else None,
            storage=self.storage, title=title, use_vision=use_vision, on_progress=self._publish, registry=self.registry,
        )
        await self.db.save_scene(manifest, thumbnail_url=manifest.color_atlas_urls[0] if manifest.color_atlas_urls else None)
        await self._publish(JobProgressEvent(job_id=job_id, status=JobStatus.COMPLETED, stage=JobStage.DONE, progress=1.0, message="造景生成完成！", scene_id=manifest.scene_id, share_code=manifest.share_code))

    async def _publish_terminal_failure(self, event: JobProgressEvent, *, retries: int = 3) -> None:
        for attempt in range(1, retries + 1):
            try:
                await self._publish(event)
                return
            except Exception:
                logger.exception("Failed to persist terminal FAILED state for job %s (attempt %d/%d)", event.job_id, attempt, retries)
                if attempt < retries:
                    await asyncio.sleep(0.1 * attempt)
        self._broadcast(event)

    async def _worker_loop(self) -> None:
        assert self._queue is not None
        while not self._stopping:
            job_id = await self._queue.get()
            self._queued_ids.discard(job_id)
            self._active_ids.add(job_id)
            try:
                if not _is_terminal(await self.db.get_job(job_id)):
                    await self._run_job(job_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Pipeline job %s failed", job_id)
                await self._publish_terminal_failure(JobProgressEvent(job_id=job_id, status=JobStatus.FAILED, stage=JobStage.ERROR, progress=1.0, message=f"生成失败：{exc}", error=str(exc)))
            finally:
                self._active_ids.discard(job_id)
                self._queue.task_done()
