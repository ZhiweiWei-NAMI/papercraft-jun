# ============================================================================
# PaperCraft Diorama · WJ (AI-Evolved Original Project / 基于 AI 演化的原创项目)
# 欢迎个人学习、技术交流与研究使用；未经授权请勿用于商业用途。详见 NOTICE.md。
# ============================================================================
"""Single-shot DeepSeek Multimodal Thinking Coarse-Grid & Vis-Tol Backstop for diorama assembly."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import httpx
import numpy as np

from backend.schemas.scene import IdleAnim, MaterialSFX
from backend.services.cutout import CutoutSticker
from backend.services.cv_utils import alpha_blend_bgr, draw_som_badge, encode_jpeg_under_bytes, resize_max_side
from backend.services.layer_validator import _coerce_anim, _coerce_sfx, _strip_json_fences

MAX_UPSTREAM_POSTS = 2
MAX_ASSIST_JPEG_BYTES = 380 * 1024
DEFAULT_TIMEOUT_SEC = 125.0
_CELL_RE = re.compile(r"^R([1-4])C([1-4])$")
SOM_PALETTE_BGR: List[Tuple[int, int, int]] = [(51, 79, 217), (76, 90, 45), (36, 148, 212), (176, 108, 52), (173, 68, 142), (133, 160, 22)]

ASSIST_SYSTEM_PROMPT = """你是 2.5D 微缩立体书贴纸空间定位与语义分层专家。
你将收到：
1) 【图像1】带 4x4 网格 (R1C1..R4C4，从上到下 R1..R4，从左到右 C1..C4) 的完整参考效果图。
   - 红色斜线遮罩标注的是【建筑外立面/屋顶壳体禁区】，属于底层空白卡片已印刷部分，绝不可放置室内贴纸。
   - 已有 #id 标签框代表第一阶段高置信度已锚定贴纸。
2) 【图像2（若有）】最多 64 枚尚未确定位置的贴纸切片拼版（编号 #id）。
3) 文本 JSON 提示：包含每枚待定位贴纸的尺寸，以及同物理贴纸页 ±180px 邻近已锚定贴纸所在网格提示 `sheet_neighbor_cells`；以及已锚定贴纸当前网格坐标。

请快速精准对比图像1与图像2，完成以下任务并直接输出纯 JSON（严禁任何 Markdown 代码块或多余解释；按 id 顺序用极简要点思考，每项不超过15字、总思考控制在500字以内，直接给出网格与语义 JSON）：
1. `scene_title`: 简洁优雅的中文造景标题（4-14字）。
2. `suspect_anchor_ids`: 检查图像1中已锚定的 #id，若明显落在了红色外立面禁区或明显贴错物体，将其 id 列入此数组；若无则输出 `[]`。
3. `uncertain`: 为图像2中的每枚待定位贴纸输出：
   - `id`: 整数贴纸编号
   - `name`: 精准中文短名（2-8字，如“复古爪足浴缸”、“铜框壁画”）
   - `cells`: 该贴纸在图像1中所属的 1-4 个网格单元（如 `["R1C2", "R1C3"]`）；若确认属于多余废料/重复印刷碎片且不在室内场景中，输出 `[]`
   - `layer_id`: 1..4 整数层级（1=贴墙挂画/窗帘/地板，2=靠墙大件家具/橱柜，3=中景桌椅/陈设，4=前景绿植/小摆件）
   - `vis_tol`: 0.25..0.90 浮点数，表示该贴纸在参考图中未被遮挡的可见比例估计（完全可见取 0.70..0.90，半遮挡取 0.40..0.65，重度遮挡取 0.25..0.40）
   - `sfx`: 仅限 `"paper" | "wood" | "ceramic" | "plant" | "fabric" | "glass" | "pet_cute" | "metal"`
   - `anim`: 仅限 `"none" | "sway_gentle" | "steam_rise" | "warm_glow" | "bob_soft"`（克制使用，仅 ~15% 绿植/灯火/热饮设非 none）
4. `anchored`: 为每个已锚定贴纸 id 提供 `{"<id>": ["中文短名", layer_id, "sfx", "anim"]}`。

输出纯 JSON 模板：
{
  "scene_title": "温馨欧式三层微缩庄园",
  "suspect_anchor_ids": [],
  "uncertain": [
    {"id": 42, "name": "复古浴缸", "cells": ["R1C2", "R1C3"], "layer_id": 2, "vis_tol": 0.65, "sfx": "ceramic", "anim": "none"}
  ],
  "anchored": {
    "8": ["复古书桌", 2, "wood", "none"]
  }
}"""


@dataclass
class UncertainAssistItem:
    id: int
    name: str
    cells: List[str]
    layer_id: int
    vis_tol: float
    sfx: MaterialSFX
    anim: IdleAnim


@dataclass
class AnchoredAssistMeta:
    id: int
    name: str
    layer_id: int
    sfx: MaterialSFX
    anim: IdleAnim


@dataclass
class DeepSeekDioramaAssistResult:
    enabled: bool = True
    used_fallback: bool = False
    posts_made: int = 0
    scene_title: Optional[str] = None
    uncertain: Dict[int, UncertainAssistItem] = field(default_factory=dict)
    suspect_anchor_ids: List[int] = field(default_factory=list)
    anchored: Dict[int, AnchoredAssistMeta] = field(default_factory=dict)
    grid_som_jpeg: Optional[bytes] = None
    contact_sheet_jpeg: Optional[bytes] = None
    raw_reply: Optional[str] = None
    error: Optional[str] = None


class _BudgetedClient:
    """Thin AsyncClient proxy enforcing a hard per-scene upstream POST cap."""

    def __init__(self, client: httpx.AsyncClient, max_posts: int = MAX_UPSTREAM_POSTS) -> None:
        self._client, self.max_posts, self.posts_made = client, max_posts, 0
        self.strip_response_format = self.strip_reasoning_effort = False

    async def post(self, url: str, *, headers: Dict[str, str], json: Dict[str, Any]) -> httpx.Response:
        if self.posts_made >= self.max_posts:
            raise RuntimeError(f"Exceeded hard cap of {self.max_posts} upstream POST attempts")
        self.posts_made += 1
        payload = dict(json)
        if self.strip_response_format:
            payload.pop("response_format", None)
        if self.strip_reasoning_effort:
            payload.pop("reasoning_effort", None)
        return await self._client.post(url, headers=headers, json=payload)


def is_deepseek_assist_enabled(*, api_key: Optional[str] = None, base_url: Optional[str] = None) -> bool:
    val = os.getenv("DEEPSEEK_ASSIST", "1").strip().lower()
    if val in {"0", "false", "no", "off"}:
        return False
    if val == "auto":
        eff_key = (api_key if api_key is not None else os.getenv("DEEPSEEK_API_KEY", "")).strip()
        eff_url = (base_url or os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")).strip().rstrip("/")
        return bool(eff_key) or eff_url != "https://api.deepseek.com/v1"
    return True


def coord_to_grid_cell(cx: float, cy: float, canvas_w: int, canvas_h: int) -> str:
    return f"R{max(1, min(4, int(math.floor(float(cy) / max(1, canvas_h) * 4.0)) + 1))}C{max(1, min(4, int(math.floor(float(cx) / max(1, canvas_w) * 4.0)) + 1))}"


def parse_grid_cell(label: Any) -> Optional[Tuple[int, int]]:
    m = _CELL_RE.match(label.strip().upper()) if isinstance(label, str) else None
    return (int(m.group(1)), int(m.group(2))) if m else None


def cells_to_bbox(cells: Sequence[str], canvas_w: int, canvas_h: int, *, expand_frac: float = 0.22) -> Optional[Tuple[int, int, int, int]]:
    """Map DeepSeek grid cells (R1C1..R4C4) to an expanded pixel bounding ROI (x0, y0, x1, y1)."""
    parsed = [p for c in cells if (p := parse_grid_cell(c)) is not None]
    if not parsed:
        return None
    cw, ch = float(canvas_w) / 4.0, float(canvas_h) / 4.0
    px, py = expand_frac * cw, expand_frac * ch
    x0, y0 = max(0, int(math.floor((min(c for _, c in parsed) - 1) * cw - px))), max(0, int(math.floor((min(r for r, _ in parsed) - 1) * ch - py)))
    x1, y1 = min(canvas_w, int(math.ceil(max(c for _, c in parsed) * cw + px))), min(canvas_h, int(math.ceil(max(r for r, _ in parsed) * ch + py)))
    return (x0, y0, x1, y1) if (x1 > x0 + 8 and y1 > y0 + 8) else None


def compute_sheet_neighbor_hints(
    uncertain_cutouts: Sequence[CutoutSticker], anchored_items: Sequence[dict], cutout_by_id: Dict[int, CutoutSticker],
    canvas_w: int, canvas_h: int, *, radius_px: float = 180.0,
) -> Dict[int, List[str]]:
    """Compute median 4x4 grid cell hints from anchored stickers within +-180 px on the same sheet."""
    by_sheet: Dict[int, List[Tuple[float, float, int, int]]] = {}
    for a in anchored_items:
        if (cut := cutout_by_id.get(int(a["id"]))) is not None and (rc := parse_grid_cell(coord_to_grid_cell(float(a["cx"]), float(a["cy"]), canvas_w, canvas_h))) is not None:
            sx0, sy0, sx1, sy1 = cut.sheet_bbox
            by_sheet.setdefault(cut.sheet_index, []).append((0.5 * (sx0 + sx1), 0.5 * (sy0 + sy1), rc[0], rc[1]))

    hints: Dict[int, List[str]] = {}
    for u in uncertain_cutouts:
        ux, uy = 0.5 * (u.sheet_bbox[0] + u.sheet_bbox[2]), 0.5 * (u.sheet_bbox[1] + u.sheet_bbox[3])
        nearby = [(r, c) for ax, ay, r, c in by_sheet.get(u.sheet_index, []) if abs(ax - ux) <= radius_px and abs(ay - uy) <= radius_px]
        if not nearby:
            hints[u.id] = []
            continue
        mr, mc = float(np.median([r for r, _ in nearby])), float(np.median([c for _, c in nearby]))
        rs = sorted({max(1, min(4, int(math.floor(mr + 1e-6)))), max(1, min(4, int(math.ceil(mr - 1e-6))))})
        cs = sorted({max(1, min(4, int(math.floor(mc + 1e-6)))), max(1, min(4, int(math.ceil(mc - 1e-6))))})
        hints[u.id] = [f"R{rr}C{cc}" for rr in rs for cc in cs][:4]
    return hints


def build_grid_som_ref_jpeg(
    ref_crop_harm: np.ndarray, exterior_unchanged_mask: Optional[np.ndarray], anchored_items: Sequence[dict], *, max_side: int = 960
) -> bytes:
    """Render Image 1 (< 380 KB): ref_crop_harm with 4x4 R1C1..R4C4 grid, red-hatch exterior shell, and #id badges."""
    rh, rw = ref_crop_harm.shape[:2]
    canvas, _ = resize_max_side(ref_crop_harm, max_side)
    canvas = canvas.copy()
    ch, cw = canvas.shape[:2]
    sx, sy = float(cw) / max(1, rw), float(ch) / max(1, rh)

    if exterior_unchanged_mask is not None and exterior_unchanged_mask.any():
        ext_s = cv2.resize(exterior_unchanged_mask.astype(np.uint8) * 255, (cw, ch), interpolation=cv2.INTER_NEAREST) > 127
        if ext_s.any():
            yy, xx = np.mgrid[0:ch, 0:cw]
            hatch = ((yy + xx) % 10) < 2
            out_f, red = canvas.astype(np.float32), np.array([45.0, 45.0, 225.0], dtype=np.float32)
            out_f[ext_s & (~hatch)] = out_f[ext_s & (~hatch)] * 0.86 + red * 0.14
            out_f[ext_s & hatch] = out_f[ext_s & hatch] * 0.65 + red * 0.35
            canvas = np.clip(np.round(out_f), 0, 255).astype(np.uint8)

    for k in range(1, 4):
        cv2.line(canvas, (int(round(cw * k / 4.0)), 0), (int(round(cw * k / 4.0)), ch - 1), (42, 165, 225), 2, cv2.LINE_AA)
        cv2.line(canvas, (0, int(round(ch * k / 4.0))), (cw - 1, int(round(ch * k / 4.0))), (42, 165, 225), 2, cv2.LINE_AA)
    for r in range(1, 5):
        for c in range(1, 5):
            lbl, lx, ly = f"R{r}C{c}", int(round((c - 1) * cw / 4.0)) + 6, int(round((r - 1) * ch / 4.0)) + 20
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
            cv2.rectangle(canvas, (lx - 3, ly - th - 3), (lx + tw + 4, ly + 4), (35, 32, 28), -1)
            cv2.putText(canvas, lbl, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (140, 230, 255), 2, cv2.LINE_AA)

    px, py = min(12, cw // 2), min(12, ch // 2)
    for idx, item in enumerate(anchored_items):
        col = SOM_PALETTE_BGR[idx % len(SOM_PALETTE_BGR)]
        if (bbox := item.get("bbox")) and len(bbox) == 4:
            cv2.rectangle(canvas, (int(round(float(bbox[0]) * sx)), int(round(float(bbox[1]) * sy))), (int(round(float(bbox[2]) * sx)), int(round(float(bbox[3]) * sy))), col, 2)
        draw_som_badge(canvas, max(px, min(cw - px, int(round(float(item["cx"]) * sx)))), max(py, min(ch - py, int(round(float(item["cy"]) * sy)))), f"#{int(item['id'])}", col)
    return encode_jpeg_under_bytes(canvas, max_side=max_side, quality=86, max_bytes=MAX_ASSIST_JPEG_BYTES)


def build_uncertain_contact_sheet_jpeg(uncertain_cutouts: Sequence[CutoutSticker], *, max_items: int = 64) -> Optional[bytes]:
    """Render Image 2 (< 380 KB): crisp #id cells on #FAF6EE cardstock for up to 64 uncertain stickers."""
    if not (items := list(uncertain_cutouts)[:max_items]):
        return None
    cell, hdr_h, pad = (192 if len(items) <= 40 else 160), 22, 8
    cols = min(8, max(4, int(math.ceil(math.sqrt(len(items))))))
    sheet = np.full((max(1, (len(items) + cols - 1) // cols) * cell, cols * cell, 3), (238, 246, 250), dtype=np.uint8)
    for idx, c in enumerate(items):
        r, col = divmod(idx, cols)
        x0, y0 = col * cell, r * cell
        cv2.rectangle(sheet, (x0, y0), (x0 + cell - 1, y0 + cell - 1), (205, 214, 220), 1)
        sh_c, sw_c = c.rgba.shape[:2]
        sc = min(max(8, cell - 2 * pad) / max(1, sw_c), max(8, cell - hdr_h - pad) / max(1, sh_c))
        nw, nh = max(4, int(round(sw_c * sc))), max(4, int(round(sh_c * sc)))
        rs = cv2.resize(c.rgba, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR)
        ox, oy = x0 + (cell - nw) // 2, y0 + hdr_h + (cell - hdr_h - nh) // 2
        sheet[oy : oy + nh, ox : ox + nw] = alpha_blend_bgr(sheet[oy : oy + nh, ox : ox + nw], cv2.cvtColor(rs[:, :, :3], cv2.COLOR_RGB2BGR), rs[:, :, 3].astype(np.float32) / 255.0)
        cv2.putText(sheet, f"#{c.id}", (x0 + 5, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (40, 32, 26), 2, cv2.LINE_AA)
    return encode_jpeg_under_bytes(sheet, max_side=1536, quality=86, max_bytes=MAX_ASSIST_JPEG_BYTES)


def _parse_int_id(val: Any) -> Optional[int]:
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float) and val.is_integer():
        return int(val)
    return int(s) if isinstance(val, str) and (s := val.strip().lstrip("#")).isdigit() else None


def _clamp_layer(val: Any) -> int:
    try:
        return max(1, min(4, int(round(float(val)))))
    except (TypeError, ValueError):
        return 2


def _parse_assist_payload(
    raw_text: str, *, uncertain_ids: set[int], anchored_ids: set[int], scene_title_hint: str
) -> Tuple[Optional[str], Dict[int, UncertainAssistItem], List[int], Dict[int, AnchoredAssistMeta]]:
    cleaned = _strip_json_fences(raw_text)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        s, e = cleaned.find("{"), cleaned.rfind("}")
        if s >= 0 and e > s:
            data = json.loads(cleaned[s : e + 1])
        else:
            raise
    if not isinstance(data, dict):
        raise ValueError("Root JSON must be an object")

    raw_title = data.get("scene_title")
    scene_title = raw_title.strip()[:48] if isinstance(raw_title, str) and raw_title.strip() else scene_title_hint
    suspect_ids: List[int] = []
    for entry in (data.get("suspect_anchor_ids") if isinstance(data.get("suspect_anchor_ids"), list) else []):
        if (sid := _parse_int_id(entry)) is not None and sid in anchored_ids and sid not in suspect_ids:
            suspect_ids.append(sid)

    uncertain_map: Dict[int, UncertainAssistItem] = {}
    for item in (data.get("uncertain") if isinstance(data.get("uncertain"), list) else []):
        if not isinstance(item, dict) or (sid := _parse_int_id(item.get("id"))) is None or sid not in uncertain_ids:
            continue
        cells = list(dict.fromkeys(cu for cv_v in (item.get("cells") if isinstance(item.get("cells"), list) else []) if isinstance(cv_v, str) and _CELL_RE.match(cu := cv_v.strip().upper())))[:6]
        try:
            vt = float(item.get("vis_tol", 0.55))
            vis_tol = max(0.25, min(0.90, vt if math.isfinite(vt) else 0.55))
        except (TypeError, ValueError):
            vis_tol = 0.55
        name = str(item.get("name") or f"贴纸#{sid}").strip()[:24] or f"贴纸#{sid}"
        uncertain_map[sid] = UncertainAssistItem(sid, name, cells, _clamp_layer(item.get("layer_id", 2)), vis_tol, _coerce_sfx(item.get("sfx")), _coerce_anim(item.get("anim")))

    anchored_map: Dict[int, AnchoredAssistMeta] = {}
    if isinstance(raw_anc := data.get("anchored"), dict):
        for k, val in raw_anc.items():
            if (sid := _parse_int_id(k)) is None or sid not in anchored_ids:
                continue
            if isinstance(val, list) and val:
                name, lid, sfx, anim = str(val[0] or f"贴纸#{sid}").strip()[:24] or f"贴纸#{sid}", _clamp_layer(val[1] if len(val) >= 2 else 2), _coerce_sfx(val[2] if len(val) >= 3 else "paper"), _coerce_anim(val[3] if len(val) >= 4 else "none")
            elif isinstance(val, dict):
                name, lid, sfx, anim = str(val.get("name") or f"贴纸#{sid}").strip()[:24] or f"贴纸#{sid}", _clamp_layer(val.get("layer_id", 2)), _coerce_sfx(val.get("sfx")), _coerce_anim(val.get("anim"))
            else:
                continue
            anchored_map[sid] = AnchoredAssistMeta(sid, name, lid, sfx, anim)
    return scene_title, uncertain_map, suspect_ids, anchored_map


async def _call_assist_chat_completion(
    client: _BudgetedClient, base_url: str, api_key: str, model: str, messages: List[Dict[str, Any]], reasoning_effort: Optional[str]
) -> str:
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {api_key}"} if api_key else {})}
    payload: Dict[str, Any] = {"model": model, "messages": messages, "temperature": 0.1, "response_format": {"type": "json_object"}, **({"reasoning_effort": reasoning_effort} if reasoning_effort else {})}
    resp = await client.post(f"{base_url.rstrip('/')}/chat/completions", headers=headers, json=payload)
    resp.raise_for_status()
    return str(resp.json()["choices"][0]["message"]["content"])


async def run_deepseek_diorama_assist(
    *, ref_crop_harm: np.ndarray, exterior_unchanged_mask: Optional[np.ndarray], anchored_items: Sequence[dict],
    uncertain_cutouts: Sequence[CutoutSticker], cutout_by_id: Dict[int, CutoutSticker], scene_title_hint: str = "手绘纸艺立体造景",
    base_url: Optional[str] = None, api_key: Optional[str] = None, model: Optional[str] = None,
    reasoning_effort: Optional[str] = None, timeout_sec: float = DEFAULT_TIMEOUT_SEC, transport: Optional[httpx.AsyncBaseTransport] = None,
) -> DeepSeekDioramaAssistResult:
    """Single-shot multimodal DeepSeek Thinking assist (<= 2 total upstream POSTs)."""
    if not is_deepseek_assist_enabled(api_key=api_key, base_url=base_url):
        return DeepSeekDioramaAssistResult(enabled=False, used_fallback=True, scene_title=scene_title_hint)
    rh, rw = ref_crop_harm.shape[:2]
    uncertain_slice = list(uncertain_cutouts)[:64]
    uncertain_ids, anchored_ids = {int(c.id) for c in uncertain_slice}, {int(a["id"]) for a in anchored_items}
    if not uncertain_ids and not anchored_ids:
        return DeepSeekDioramaAssistResult(enabled=True, used_fallback=True, scene_title=scene_title_hint)

    grid_jpeg = contact_jpeg = None
    budget_client: Optional[_BudgetedClient] = None
    try:
        grid_jpeg = build_grid_som_ref_jpeg(ref_crop_harm, exterior_unchanged_mask, anchored_items)
        contact_jpeg = build_uncertain_contact_sheet_jpeg(uncertain_slice, max_items=64)
        hints = compute_sheet_neighbor_hints(uncertain_slice, anchored_items, cutout_by_id, rw, rh)
        prompt_payload = {
            "scene_title_hint": scene_title_hint, "grid_spec": "4x4 (R1..R4 top-to-bottom, C1..C4 left-to-right)",
            "anchored": [{"id": int(a["id"]), "cell": coord_to_grid_cell(float(a["cx"]), float(a["cy"]), rw, rh)} for a in anchored_items],
            "uncertain": [{"id": int(c.id), "w": int(c.rgba.shape[1]), "h": int(c.rgba.shape[0]), "sheet_neighbor_cells": hints.get(c.id, [])} for c in uncertain_slice],
        }
        user_text = (
            "请结合图像1（带 4x4 网格与红线外立面禁区的参考图）"
            + ("与图像2（待定位贴纸切片拼版）" if contact_jpeg is not None else "（当前无待定位贴纸，仅需检查已锚定贴纸名称/层级与可疑外墙错位）")
            + "，严格返回纯 JSON：\n" + json.dumps(prompt_payload, ensure_ascii=False)
        )
        imgs = [grid_jpeg, *([contact_jpeg] if contact_jpeg is not None else [])]
        user_content: List[Dict[str, Any]] = [{"type": "text", "text": user_text}] + [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64.b64encode(b).decode('ascii')}"}} for b in imgs
        ]
        messages = [{"role": "system", "content": ASSIST_SYSTEM_PROMPT}, {"role": "user", "content": user_content}]
        url = base_url or os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
        key = api_key if api_key is not None else os.getenv("DEEPSEEK_API_KEY", "")
        mdl = model or os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
        eff = (reasoning_effort if reasoning_effort is not None else os.getenv("DEEPSEEK_REASONING_EFFORT", "high").strip()) or None

        async with httpx.AsyncClient(timeout=timeout_sec, **({"transport": transport} if transport is not None else {})) as raw_client:
            budget_client = _BudgetedClient(raw_client, max_posts=MAX_UPSTREAM_POSTS)
            try:
                raw_reply = await _call_assist_chat_completion(budget_client, url, key, mdl, messages, eff)
            except httpx.HTTPStatusError as exc:
                if budget_client.posts_made < MAX_UPSTREAM_POSTS and exc.response.status_code == 400:
                    budget_client.strip_response_format = ("response_format" in exc.response.text) or ("reasoning_effort" not in exc.response.text)
                    budget_client.strip_reasoning_effort = "reasoning_effort" in exc.response.text
                    raw_reply = await _call_assist_chat_completion(budget_client, url, key, mdl, messages, eff)
                else:
                    raise
            try:
                parsed = _parse_assist_payload(raw_reply, uncertain_ids=uncertain_ids, anchored_ids=anchored_ids, scene_title_hint=scene_title_hint)
            except (json.JSONDecodeError, ValueError) as parse_err:
                if budget_client.posts_made >= MAX_UPSTREAM_POSTS:
                    raise
                retry_msgs = messages + [
                    {"role": "assistant", "content": raw_reply},
                    {"role": "user", "content": f"上一次输出 JSON 解析失败：{parse_err}。请立即修复格式，仅输出合法纯 JSON 对象，不要附加任何解释或 Markdown 代码块。"},
                ]
                raw_reply = await _call_assist_chat_completion(budget_client, url, key, mdl, retry_msgs, eff)
                parsed = _parse_assist_payload(raw_reply, uncertain_ids=uncertain_ids, anchored_ids=anchored_ids, scene_title_hint=scene_title_hint)

            title_out, u_map, susp, a_map = parsed
            return DeepSeekDioramaAssistResult(True, False, budget_client.posts_made, title_out, u_map, susp, a_map, grid_jpeg, contact_jpeg, raw_reply)
    except Exception as exc:
        return DeepSeekDioramaAssistResult(True, True, budget_client.posts_made if budget_client else 0, scene_title_hint, grid_som_jpeg=grid_jpeg, contact_sheet_jpeg=contact_jpeg, error=str(exc))


def run_deepseek_diorama_assist_sync(**kwargs: Any) -> DeepSeekDioramaAssistResult:
    """Synchronous wrapper safe whether called inside or outside an active event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(run_deepseek_diorama_assist(**kwargs))
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(run_deepseek_diorama_assist(**kwargs))).result()
