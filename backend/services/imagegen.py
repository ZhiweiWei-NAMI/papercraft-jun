"""GPT ImageGen repair & sticker-sheet generation service with strict per-user daily quota."""

from __future__ import annotations

import asyncio
import base64
import io
import os
import re
from pathlib import Path
from typing import Any, Optional, Tuple
from uuid import uuid4

import httpx
from PIL import Image, ImageDraw

from backend.app.db import Database, NotFoundError, utc_today_str
from backend.app.storage import LocalBundleStorage
from backend.schemas.scene import SheetGenerateRequest, SheetGenerateResponse, StickerRepairRequest, StickerRepairResponse

PROMPT_SHEET_PATH = Path(__file__).resolve().parent.parent / "prompts" / "imagegen_sheet.txt"
_DATA_URL_RE = re.compile(r"data:image/[a-zA-Z0-9.+-]+;base64,([A-Za-z0-9+/=\s]+)")


def _daily_quota_limit() -> int:
    try:
        return max(1, int(os.getenv("IMAGEGEN_DAILY_QUOTA_PER_USER", "5")))
    except ValueError:
        return 5


def load_sheet_prompt_template() -> str:
    return PROMPT_SHEET_PATH.read_text(encoding="utf-8").strip() if PROMPT_SHEET_PATH.exists() else "isometric 2.5D cozy miniature sticker sheet, isolated items arranged neatly in a {grid_size} grid on pure solid #FFFFFF background, theme: {theme}"


def _pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _render_mock_repaired_sticker_png(sticker_id: int, prompt_hint: Optional[str]) -> bytes:
    """Deterministic cozy papercraft placeholder PNG when IMAGEGEN_API_KEY is unset."""
    s = 384
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    pal = [(217, 79, 51, 255), (78, 125, 91, 255), (212, 148, 36, 255), (79, 134, 179, 255)]
    draw.rounded_rectangle([32, 32, s - 32, s - 32], radius=48, fill=(252, 249, 242, 255), outline=(58, 43, 36, 255), width=6)
    draw.rounded_rectangle([64, 64, s - 64, s - 64], radius=36, fill=pal[sticker_id % len(pal)], outline=(58, 43, 36, 255), width=5)
    draw.ellipse([128, 128, s - 128, s - 128], fill=(250, 245, 232, 240))
    return _pil_to_png_bytes(img)


def _render_mock_sheet_png(grid_size: int, theme: str) -> bytes:
    """Deterministic white-background grid sheet PNG compatible with cutout extraction."""
    cell = 320
    img = Image.new("RGB", (grid_size * cell, grid_size * cell), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    pal = [(217, 79, 51), (68, 118, 92), (214, 152, 42), (76, 128, 174), (162, 92, 138), (188, 118, 72)]
    off = sum(ord(ch) for ch in theme) % len(pal)
    for r in range(grid_size):
        for c in range(grid_size):
            idx, cx, cy, rad = r * grid_size + c, c * cell + cell // 2, r * cell + cell // 2, 92
            col = pal[(idx + off) % len(pal)]
            if idx % 2 == 0:
                draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=col, outline=(48, 36, 32), width=6)
            else:
                draw.rounded_rectangle([cx - rad, cy - int(rad * 0.8), cx + rad, cy + int(rad * 0.8)], radius=22, fill=col, outline=(48, 36, 32), width=6)
            draw.line([cx - 48, cy - 20, cx + 48, cy + 20], fill=(250, 244, 224), width=8)
    return _pil_to_png_bytes(img)


def _extract_image_bytes_from_chat(body: dict[str, Any]) -> Optional[bytes]:
    """Extract base64 image bytes from OpenAI/Gemini multimodal chat completion payloads."""
    msg = ((body.get("choices") or [{}])[0].get("message") or {})
    for item in (msg.get("images") or []):
        if isinstance(item, dict):
            url = (item.get("image_url") or {}).get("url") or item.get("url") or ""
            if m := _DATA_URL_RE.search(url):
                return base64.b64decode(m.group(1))
            if item.get("b64_json"):
                return base64.b64decode(item["b64_json"])
    content = msg.get("content")
    if isinstance(content, str):
        return base64.b64decode(m.group(1)) if (m := _DATA_URL_RE.search(content)) else None
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict):
                for text in ((part.get("image_url") or {}).get("url") or part.get("url") or "", str(part.get("text") or "")):
                    if text and (m := _DATA_URL_RE.search(text)):
                        return base64.b64decode(m.group(1))
    return None


async def _call_upstream_imagegen(prompt: str, *, size: str = "1024x1024", transparent_bg: bool = False) -> bytes:
    base_url = os.getenv("IMAGEGEN_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    api_key, model = os.getenv("IMAGEGEN_API_KEY", "").strip(), os.getenv("IMAGEGEN_MODEL", "gpt-image-1").strip()
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {api_key}"} if api_key else {})}
    payload: dict[str, Any] = {"model": model, "prompt": prompt, "n": 1, "size": size, **({"background": "transparent"} if transparent_bg else {})}

    async with httpx.AsyncClient(timeout=120.0) as client:
        use_chat = "gemini" in model.lower() and "image" in model.lower()
        if not use_chat:
            resp = await client.post(f"{base_url}/images/generations", headers=headers, json=payload)
            if resp.status_code == 400 and "background" in payload:
                resp = await client.post(f"{base_url}/images/generations", headers=headers, json={k: v for k, v in payload.items() if k != "background"})
            if resp.status_code in {404, 405, 501}:
                use_chat = True
            else:
                resp.raise_for_status()
                item = resp.json()["data"][0]
                if item.get("b64_json"):
                    return base64.b64decode(item["b64_json"])
                if item.get("url"):
                    img_resp = await client.get(item["url"])
                    img_resp.raise_for_status()
                    return img_resp.content
                raise RuntimeError("Upstream ImageGen response contained neither b64_json nor url")

        chat_resp = await client.post(f"{base_url}/chat/completions", headers=headers, json={"model": model, "messages": [{"role": "user", "content": prompt}]})
        chat_resp.raise_for_status()
        if (raw_bytes := _extract_image_bytes_from_chat(chat_resp.json())) is None:
            raise RuntimeError("Upstream chat ImageGen response contained no embedded image")
        return raw_bytes


async def _run_with_quota(db: Database, user_id: str, prompt: str, *, transparent_bg: bool, mock_fn: Any) -> Tuple[bytes, int]:
    quota_date = utc_today_str()
    remaining = await db.consume_imagegen_quota(user_id, daily_limit=_daily_quota_limit(), quota_date=quota_date)
    try:
        raw = await _call_upstream_imagegen(prompt, size="1024x1024", transparent_bg=transparent_bg) if os.getenv("IMAGEGEN_API_KEY", "").strip() else mock_fn()
    except BaseException:
        await asyncio.shield(db.refund_imagegen_quota(user_id, quota_date=quota_date))
        raise
    return raw, remaining


async def repair_sticker(sticker_id: int, req: StickerRepairRequest, *, db: Database, storage: LocalBundleStorage) -> StickerRepairResponse:
    """Repair an occluded/glared sticker cutout, enforcing daily quota BEFORE upstream calls."""
    manifest = await db.get_scene(req.scene_id)
    if (target := next((s for s in manifest.stickers if s.id == sticker_id), None)) is None:
        raise NotFoundError(f"Sticker #{sticker_id} not found in scene '{req.scene_id}'")
    hint = f", details: {req.prompt_hint}" if req.prompt_hint else ""
    prompt = f"Repair and restore a single hand-painted 2.5D papercraft sticker '{target.name}' with clean thick ink outline on transparent background{hint}"
    png_bytes, remaining = await _run_with_quota(db, req.user_id, prompt, transparent_bg=True, mock_fn=lambda: _render_mock_repaired_sticker_png(sticker_id, req.prompt_hint))
    url = storage.save_generated_asset("repairs", f"repair_{req.scene_id}_{sticker_id}_{uuid4().hex[:8]}.png", png_bytes)
    return StickerRepairResponse(sticker_id=sticker_id, scene_id=req.scene_id, repaired_image_url=url, quota_remaining=remaining)


async def generate_sheet(req: SheetGenerateRequest, *, db: Database, storage: LocalBundleStorage) -> SheetGenerateResponse:
    """Generate a grid sticker sheet on pure white background, enforcing daily quota BEFORE upstream calls."""
    prompt = load_sheet_prompt_template().format(grid_size=f"{req.grid_size}x{req.grid_size}", theme=req.theme.strip())
    png_bytes, remaining = await _run_with_quota(db, req.user_id, prompt, transparent_bg=False, mock_fn=lambda: _render_mock_sheet_png(req.grid_size, req.theme))
    sheet_id = f"sheet-{uuid4().hex[:12]}"
    return SheetGenerateResponse(sheet_id=sheet_id, sheet_image_url=storage.save_generated_asset("sheets", f"{sheet_id}.png", png_bytes), grid_size=req.grid_size, quota_remaining=remaining)
