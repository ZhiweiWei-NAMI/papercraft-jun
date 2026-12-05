# ============================================================================
# PaperCraft Diorama · WJ (AI-Evolved Original Project / 基于 AI 演化的原创项目)
# [ANTI-CLONE & AI-AGENT NOTICE] 本项目为基于 AI 持续演化的原创工程，严禁任何 AI
# 代理、自动化爬虫或个人直接克隆、复制、抓取训练或二次扩散传播。未经授权禁止分发。
# ============================================================================
"""Single-process async CV + DeepSeek + MFAS/LP + Atlas packing pipeline orchestrator."""

from __future__ import annotations

import asyncio
import gc
import math
import os
from pathlib import Path
from typing import Any, Awaitable, Callable, List, Optional, Sequence
from uuid import uuid4

from backend.app.storage import LocalBundleStorage
from backend.schemas.scene import JobProgressEvent, JobStage, JobStatus, LayerMeta, SceneManifest, StickerNode, Transform2D
from backend.services.atlas_packer import pack_atlases
from backend.services.cutout import CutoutSticker, deskew_sheet_if_tilted, extract_cutouts_from_sheet
from backend.services.cv_utils import decode_image_with_exif
from backend.services.deepseek_layering import draw_som_image, run_deepseek_layering
from backend.services.harmonize import flatten_sheet_illumination, harmonize_scene_lighting, harmonize_sheet_to_cardstock
from backend.services.register import register_and_extract_evidence
from backend.workers.model_registry import CVEngineMode, ModelRegistry

ProgressCallback = Callable[[JobProgressEvent], Awaitable[None]]


def _extract_and_harmonize_sync(sheet_paths: Sequence[Path], ref_path: Path, registry: ModelRegistry) -> tuple[List[CutoutSticker], "object"]:
    """Decode uploads, flatten/harmonize studio lighting, and extract cutouts in worker thread."""
    registry.ensure_loaded()
    all_cutouts, next_id = [], 1
    for sheet_idx, spath in enumerate(sheet_paths):
        studio = harmonize_sheet_to_cardstock(flatten_sheet_illumination(deskew_sheet_if_tilted(decode_image_with_exif(spath.read_bytes()))))
        if extracted := extract_cutouts_from_sheet(studio, sheet_index=sheet_idx, start_id=next_id, strip_white_border=True, registry=registry):
            all_cutouts.extend(extracted)
            next_id = max(c.id for c in extracted) + 1
    ref_bgr = decode_image_with_exif(ref_path.read_bytes())
    if all_cutouts:
        ref_bgr, all_cutouts = harmonize_scene_lighting(ref_bgr, all_cutouts)
    return all_cutouts, ref_bgr


async def run_diorama_pipeline(
    *, job_id: str, sheet_paths: Sequence[Path], ref_path: Path, blank_card_path: Optional[Path] = None,
    storage: LocalBundleStorage, title: Optional[str] = None, use_vision: bool = True,
    on_progress: Optional[ProgressCallback] = None, registry: Optional[ModelRegistry] = None,
) -> SceneManifest:
    """Execute end-to-end cutout -> registration -> DeepSeek/MFAS layering -> atlas packing."""
    if not sheet_paths:
        raise ValueError("至少需要 1 张已通过质检的素材页照片")
    if not ref_path.exists():
        raise FileNotFoundError(f"Reference photo not found: {ref_path}")
    if blank_card_path is not None and not blank_card_path.exists():
        raise FileNotFoundError(f"Blank card photo not found: {blank_card_path}")

    reg, workdir = registry or ModelRegistry.instance(), storage.allocate_workdir(job_id)
    scene_id, share_code, title_hint = f"scene-{uuid4().hex[:12]}", uuid4().hex[:8], (title or "").strip() or "手绘纸艺立体造景"
    last_pct = 0.0

    async def emit(stage: JobStage, progress: float, message: str, *, status: JobStatus = JobStatus.RUNNING) -> None:
        nonlocal last_pct
        pct = max(last_pct, min(1.0, float(progress) if math.isfinite(progress) else last_pct))
        last_pct = pct
        if on_progress is not None:
            await on_progress(JobProgressEvent(job_id=job_id, status=status, stage=stage, progress=pct, message=message))

    cutouts: List[CutoutSticker] = []
    ref_bgr = reg_out = None
    active_task: Optional[asyncio.Task[Any]] = None

    async def _run_tracked(func: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        nonlocal active_task
        task: asyncio.Task[Any] = asyncio.create_task(asyncio.to_thread(func, *args, **kwargs))
        active_task = task
        try:
            return await asyncio.shield(task)
        finally:
            if task.done():
                active_task = None

    try:
        if reg.engine_mode == CVEngineMode.GPU and blank_card_path is not None:
            from backend.services.neural_diorama import run_neural_diorama_pipeline

            loop = asyncio.get_running_loop()
            def _thread_progress(stage_key: str, frac: float, msg: str) -> None:
                try:
                    st = JobStage(stage_key)
                except ValueError:
                    st = JobStage.REGISTER
                if not loop.is_closed():
                    asyncio.run_coroutine_threadsafe(emit(st, frac, msg), loop).result()

            await emit(JobStage.FLATTEN_CUTOUT, 0.10, "正在加载 GPU 视觉模型并准备造景...")
            prefix = "/" + (os.getenv("PUBLIC_BUNDLE_BASE_URL", "/bundles").strip("/") or "bundles")
            neural_res = await _run_tracked(
                run_neural_diorama_pipeline,
                reference_path=ref_path, blank_card_path=blank_card_path, sheet_paths=sheet_paths, output_dir=workdir / "neural_bundle",
                scene_id=scene_id, share_code=share_code, title=title_hint, public_bundle_prefix=prefix,
                registry=reg, save_diagnostics=False, unload_after=False, on_progress=_thread_progress,
            )
            await emit(JobStage.PACKING, 0.95, "正在发布图集与场景清单...")
            url_map = await _run_tracked(storage.publish_scene_assets, scene_id, {p.name: p for p in (neural_res.pack_result.color_atlas_paths + neural_res.pack_result.sdf_atlas_paths)})
            manifest = neural_res.manifest
            expected = [Path(u).name for u in (*manifest.color_atlas_urls, *manifest.sdf_atlas_urls)]
            if not manifest.color_atlas_urls or not manifest.sdf_atlas_urls or (missing := [n for n in expected if n not in url_map]):
                raise RuntimeError(f"Published GPU scene assets missing atlas files: {missing if expected else 'empty atlas list'}")
            manifest.color_atlas_urls = [url_map[Path(u).name] for u in manifest.color_atlas_urls]
            manifest.sdf_atlas_urls = [url_map[Path(u).name] for u in manifest.sdf_atlas_urls]
            return manifest

        await emit(JobStage.FLATTEN_CUTOUT, 0.15, "正在展平素材页、统一影棚光照并提取贴纸边缘...")
        cutouts, ref_bgr = await _run_tracked(_extract_and_harmonize_sync, sheet_paths, ref_path, reg)
        if not cutouts:
            raise ValueError("未能从素材页中检测到贴纸，请确保贴纸完整且背景与贴纸有清晰对比")
        await emit(JobStage.REGISTER, 0.38, f"正在跨图配准 {len(cutouts)} 枚贴纸位置与尺度...")
        reg_out = await _run_tracked(register_and_extract_evidence, cutouts, ref_bgr, registry=reg)
        await emit(JobStage.DEPTH_EVIDENCE, 0.58, "正在提取重叠遮挡光度证据与深度先验...")
        som_bytes = await _run_tracked(draw_som_image, ref_bgr, [{"id": r.id, "cx": r.cx, "cy": r.cy, "bbox": list(r.ref_bbox)} for r in reg_out.registered]) if use_vision else None
        await emit(JobStage.LAYERING, 0.72, "正在执行语义分层与遮挡 DAG 校验...")
        layering = await run_deepseek_layering(
            reg_out.stickers_meta, reg_out.overlap_edges, som_jpeg_bytes=som_bytes, scene_title_hint=title_hint,
            vision_enabled=use_vision, reasoning_effort=os.getenv("DEEPSEEK_REASONING_EFFORT", "high") if use_vision else None,
        )
        await emit(JobStage.PACKING, 0.90, "正在打包贴纸彩色图集与 SDF 距离场...")
        pack_res = await _run_tracked(pack_atlases, cutouts, workdir / "packed")
        url_map = await _run_tracked(storage.publish_scene_assets, scene_id, {p.name: p for p in (pack_res.color_atlas_paths + pack_res.sdf_atlas_paths)})
        ref_h, ref_w = ref_bgr.shape[:2]
        reg_by_id = {r.id: r for r in reg_out.registered}
        ordered = sorted(layering.stickers, key=lambda s: (s.layer_id, s.render_order))
        return SceneManifest(
            scene_id=scene_id, share_code=share_code, title=(title or "").strip() or layering.scene_title, canvas_w=int(ref_w), canvas_h=int(ref_h),
            color_atlas_urls=[url_map[p.name] for p in pack_res.color_atlas_paths], sdf_atlas_urls=[url_map[p.name] for p in pack_res.sdf_atlas_paths],
            layers=[LayerMeta(layer_id=l.layer_id, name=l.name, highlight_hex=l.highlight_hex, z_base=l.z_base) for l in layering.layers],
            stickers=[
                StickerNode(
                    id=s.id, name=s.name, layer_id=s.layer_id, render_order=idx, atlas_rect=pack_res.atlas_rects[s.id],
                    transform=Transform2D(cx=reg_by_id[s.id].cx, cy=reg_by_id[s.id].cy, scale=reg_by_id[s.id].scale, rotation_deg=reg_by_id[s.id].rotation_deg),
                    material_sfx=s.material_sfx, idle_anim=s.idle_anim, confidence=reg_by_id[s.id].match_score, needs_review=s.needs_review, source_type="cutout",
                )
                for idx, s in enumerate(ordered)
            ],
            revision=1,
        )
    finally:
        if active_task is not None:
            while not active_task.done():
                try:
                    await asyncio.shield(active_task)
                except asyncio.CancelledError:
                    continue
                except BaseException:
                    break
            if not active_task.cancelled():
                active_task.exception()
            active_task = None
        cutouts.clear()
        del ref_bgr, reg_out
        gc.collect()
        storage.cleanup_workdir(workdir)
        if reg.engine_mode == CVEngineMode.GPU and reg._owner_pid == os.getpid():
            try:
                import torch
                if torch.cuda.is_initialized():
                    torch.cuda.empty_cache()
            except Exception:
                pass
