# ============================================================================
# PaperCraft Diorama · WJ (AI-Evolved Original Project / 基于 AI 演化的原创项目)
# 欢迎个人学习、技术交流与研究使用；未经授权请勿用于商业用途。详见 NOTICE.md。
# ============================================================================
"""DeepSeek single-shot spatial layering client (Magpie OpenAI-compatible + 1 retry + MFAS fallback)."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import httpx
import numpy as np

from backend.services.cv_utils import draw_som_badge, resize_max_side
from backend.services.deepseek_diorama_assist import _BudgetedClient
from backend.services.layer_validator import LayerValidationError, ValidatedLayeringResult, solve_layers_fallback, validate_or_fallback

PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "layering_system.txt"
SOM_PALETTE = [(217, 79, 51), (45, 90, 76), (212, 148, 36), (52, 108, 176), (142, 68, 173), (22, 160, 133)]
MAX_UPSTREAM_POSTS = 2


def load_system_prompt() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8")


def draw_som_image(ref_bgr: np.ndarray, stickers_som: Sequence[dict], max_side: int = 1536) -> bytes:
    """Render Set-of-Mark (SoM) image (<=1536px long side) with thin contours + #1..#N badges."""
    canvas, scale = resize_max_side(ref_bgr, max_side)
    canvas = canvas.copy()
    for idx, s in enumerate(stickers_som):
        col = SOM_PALETTE[idx % len(SOM_PALETTE)]
        if isinstance(s.get("mask"), np.ndarray):
            m_u8 = (s["mask"] > 0).astype(np.uint8) * 255
            m_s = cv2.resize(m_u8, (canvas.shape[1], canvas.shape[0]), interpolation=cv2.INTER_NEAREST) if scale < 1.0 else m_u8
            cv2.drawContours(canvas, cv2.findContours(m_s, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, col, thickness=2)
        elif "bbox" in s:
            x0, y0, x1, y1 = (int(round(v * scale)) for v in s["bbox"])
            cv2.rectangle(canvas, (x0, y0), (x1, y1), col, thickness=2)
        draw_som_badge(canvas, int(round(float(s["cx"]) * scale)), int(round(float(s["cy"]) * scale)), f"#{int(s['id'])}", col, font_scale=0.55, thickness=2, pad=4, border_thickness=2)
    ok, encoded = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise RuntimeError("Failed to encode SoM JPEG")
    return encoded.tobytes()


def build_pre_evidence_payload(stickers_meta: Sequence[dict], overlap_edges: Sequence[dict]) -> Dict[str, Any]:
    """Build clean PreEvidencePayload JSON matching PROJECT_PLAN.md §3.3."""
    return {
        "stickers_meta": [
            {
                "id": int(m["id"]), "cx_norm": round(float(m["cx_norm"]), 4), "cy_norm": round(float(m["cy_norm"]), 4),
                "bottom_y_norm": round(float(m.get("bottom_y_norm", m["cy_norm"])), 4),
                "area_ratio": round(float(m.get("area_ratio", 0.05)), 5), "depth_median": round(float(m.get("depth_median", 0.5)), 4),
            }
            for m in stickers_meta
        ],
        "overlap_edges": [
            {"pair": [int(e["pair"][0]), int(e["pair"][1])], "winner": int(e["winner"]), "conf": round(float(e["conf"]), 4), "overlap_px": int(e.get("overlap_px", 0))}
            for e in overlap_edges
        ],
    }


async def _call_chat_completion(
    client: Any, base_url: str, api_key: str, model: str, messages: List[Dict[str, Any]], reasoning_effort: Optional[str] = None
) -> str:
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {api_key}"} if api_key else {})}
    payload: Dict[str, Any] = {"model": model, "messages": messages, "temperature": 0.1, "response_format": {"type": "json_object"}, **({"reasoning_effort": reasoning_effort} if reasoning_effort else {})}
    resp = await client.post(f"{base_url.rstrip('/')}/chat/completions", headers=headers, json=payload)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


async def run_deepseek_layering(
    stickers_meta: Sequence[dict], overlap_edges: Sequence[dict], *, som_jpeg_bytes: Optional[bytes] = None,
    scene_title_hint: str = "手绘纸艺立体造景", base_url: Optional[str] = None, api_key: Optional[str] = None,
    model: Optional[str] = None, vision_enabled: Optional[bool] = None, reasoning_effort: Optional[str] = None, timeout_sec: float = 60.0,
) -> ValidatedLayeringResult:
    """Call DeepSeek with a strict hard cap of <= 2 total upstream POSTs, then validate or fall back to MFAS+LP."""
    if not stickers_meta:
        return solve_layers_fallback(stickers_meta, overlap_edges, scene_title=scene_title_hint)

    ds_flag = os.getenv("DEEPSEEK_ENABLED", "1").strip().lower()
    if ds_flag in {"0", "false", "no", "off"}:
        return solve_layers_fallback(stickers_meta, overlap_edges, scene_title=scene_title_hint)
    if ds_flag == "auto":
        eff_key = (api_key if api_key is not None else os.getenv("DEEPSEEK_API_KEY", "")).strip()
        eff_url = (base_url or os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")).strip().rstrip("/")
        if not eff_key and eff_url == "https://api.deepseek.com/v1":
            return solve_layers_fallback(stickers_meta, overlap_edges, scene_title=scene_title_hint)

    url = base_url or os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    key = api_key if api_key is not None else os.getenv("DEEPSEEK_API_KEY", "")
    mdl = model or os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    eff = (reasoning_effort if reasoning_effort is not None else os.getenv("DEEPSEEK_REASONING_EFFORT", "low").strip()) or None
    if vision_enabled is None:
        vision_enabled = os.getenv("DEEPSEEK_VISION_ENABLED", "false").strip().lower() in {"1", "true", "yes"}

    ev_text = "请基于以下结构化预证据 JSON 完成场景分层、render_order 排序与交互打标，严格输出纯 JSON（不要使用 Markdown 代码块）：\n" + json.dumps(build_pre_evidence_payload(stickers_meta, overlap_edges), ensure_ascii=False)
    use_img = bool(vision_enabled and som_jpeg_bytes)
    user_content: Any = [{"type": "text", "text": ev_text}, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64.b64encode(som_jpeg_bytes).decode('ascii')}"}}] if use_img and som_jpeg_bytes is not None else ev_text
    messages: List[Dict[str, Any]] = [{"role": "system", "content": load_system_prompt()}, {"role": "user", "content": user_content}]

    try:
        async with httpx.AsyncClient(timeout=timeout_sec) as raw_client:
            client = _BudgetedClient(raw_client, max_posts=MAX_UPSTREAM_POSTS)
            attempts = 1
            try:
                raw_reply = await _call_chat_completion(client, url, key, mdl, messages, eff)
            except httpx.HTTPStatusError as exc:
                st = exc.response.status_code
                can_fmt, can_vis = (st == 400 and "response_format" in exc.response.text), (use_img and 400 <= st < 500)
                if attempts < MAX_UPSTREAM_POSTS and (can_fmt or can_vis):
                    if can_fmt:
                        client.strip_response_format = True
                    if can_vis:
                        messages[1] = {"role": "user", "content": ev_text}
                    attempts += 1
                    raw_reply = await _call_chat_completion(client, url, key, mdl, messages, eff)
                else:
                    raise
            try:
                return validate_or_fallback(raw_reply, stickers_meta, overlap_edges, scene_title=scene_title_hint)
            except LayerValidationError as err:
                if attempts >= MAX_UPSTREAM_POSTS:
                    raise
                retry_msgs = messages + [
                    {"role": "assistant", "content": raw_reply},
                    {"role": "user", "content": f"上一次输出未通过校验：{err}。请修复后重新输出完整纯 JSON（确保 id 覆盖 1..{len(stickers_meta)} 且无遗漏重复，render_order 为 0..{len(stickers_meta) - 1}）。"},
                ]
                return validate_or_fallback(await _call_chat_completion(client, url, key, mdl, retry_msgs, eff), stickers_meta, overlap_edges, scene_title=scene_title_hint)
    except Exception:
        return solve_layers_fallback(stickers_meta, overlap_edges, scene_title=scene_title_hint)
