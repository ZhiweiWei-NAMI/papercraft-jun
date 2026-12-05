# AGENTS.md — PaperCraft Diorama Engineering Guardrails

## 0. Execution Philosophy & Resource Safety (CRITICAL)
- **Close the End-to-End Loop First**: Build a working, verifiable single-node end-to-end loop (SQLite/JSON or lightweight local DB + local static bundle storage + FastAPI + async background queue + OpenAI-compatible DeepSeek + Three.js 2.5D frontend) BEFORE adding distributed DB/R2/high-concurrency infrastructure. Never stall on 10M-concurrency DB engineering before the core loop runs cleanly.
- **Hardware & Disk Guardrails**:
  - Pin GPU work to a single RTX 3090 (`CUDA_VISIBLE_DEVICES=0`, 24 GB VRAM). FP16/BF16 model footprint MUST stay ≤ 18 GB; clear temporary tensors with `torch.inference_mode()`.
  - Keep model weights under `./weights/` (≤ 18 GB total), stream-clean intermediate image caches, and never commit weights or large binaries to git.
  - RAM limit awareness: keep worker memory lean; avoid multi-process CUDA forks.
- **OpenAI-Compatible DeepSeek Channel**:
  - Configure via environment variables `DEEPSEEK_BASE_URL`, `DEEPSEEK_API_KEY`, `DEEPSEEK_MODEL`. Never hardcode or print real API keys.

## 1. Architecture & Type Contract
- Single source of truth: `backend/schemas/scene.py`. After ANY schema edit, ALWAYS run `make gen-types` to regenerate `frontend/src/api/schema.d.ts`. NEVER hand-write duplicate TypeScript API interfaces.
- NEVER build real 3D mesh reconstruction or server-side video streaming. All scenes are 2.5D layered paper-craft cutouts rendered in browser Three.js.
- Call DeepSeek API AT MOST ONCE per scene (plus 1 retry on JSON/ID error), strictly followed by `layer_validator.py` (with Exact Weighted MFAS ILP + Depth-Prior L1 LP fallback).

## 2. Backend Linux GPU & Storage Rules
- NEVER initialize PyTorch CUDA inside a `fork` subprocess. Use a single-process async worker with a `ModelRegistry` singleton preloading weights under `torch.inference_mode()` and `torch.bfloat16`/`float16`.
- Default non-profit stack: `UVDoc`, `YOLO11-L/X + SAHI`, `SAM 2.1-L`, `BRIA RMBG-2.0`, `PyMatting`, `DINOv2`, `ALIKED + LightGlue`, `RoMa`, `Depth Anything V2 Large`. Support `LICENSE_MODE=commercial` swap (`RF-DETR-L`, `BiRefNet`, `Depth Anything V2 Small`).
- NEVER introduce `minio/minio` (archived) or `SuperPoint` (non-commercial weights). Use local disk static directory for MVP/dev and optional S3/R2 adapter behind an interface.
- All GPT ImageGen endpoints MUST enforce per-user daily quota (`IMAGEGEN_DAILY_QUOTA_PER_USER=5`, return HTTP 429 on exceed) before calling upstream API.

## 3. Frontend Three.js & Nintendo UX Rules
- Coordinate conversion ONLY inside `frontend/src/utils/sceneTransform.ts`. NEVER scatter `-y` flips across components.
- NEVER use `THREE.OutlinePass` for 2D layer highlighting. MUST use custom fragment shader reading 2K R8 SDF atlas with `fwidth(sdf)` for constant 2.5px screen-space outlines.
- NEVER use `cameraControls.fitToBox()` for click-focus. MUST compute bounding sphere distance along current view vector and call `controls.normalizeRotations().setLookAt(..., true)`.
- Always set `texture.colorSpace = THREE.SRGBColorSpace` for color atlases.
- `<Canvas>` MUST use `frameloop="demand"` and call `invalidate()` only during spring transitions, idle animations, or user interaction.
- Sticker click picking MUST check cached 1/4-res CPU Alpha bitmap (`alpha > 0.2`) sorted by `render_order` descending.
- Audio via `Howler.js`: unlock AudioContext on first user gesture, enforce 120ms cooldown on zoom SFX, provide global mute toggle.

## 4. Swarm Role Boundaries
- `astra-arch` (`codex/gpt-6.2-astra`, read-only): Architecture design ONLY → concise `.txt` core code blueprints in `docs/arch/`. Never edit repo code.
- `sol-reviewer` (`codex/gpt-6.2-sol`, read-only): Verification & single-doc debug ONLY → report P0/P1 runtime/closed-loop defects with `file:line`. Never edit repo code.
- `hydrogen-dev`: Primary first-pass implementation.
- `neon-fixer`: Secondary surgical implementation on Coordinator-filtered P0/P1 defects ONLY.
- `opus-design`: Frontend aesthetic direction, design tokens, and interactive visual skeleton + dynamic effects foundation (de-GPT-ified PaperCraft style).
- `sonnet-fe`: Frontend full feature implementation and Playwright verification on Opus's skeleton.
