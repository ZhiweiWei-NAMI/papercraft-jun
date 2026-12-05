# Formal Engineering Prompt Contracts (Codex ASTRA & Codex SOL)

> **Scope**: Backend CV/LLM/API architecture blueprinting (`codex/gpt-6.2-astra`) and read-only verification/debugging (`codex/gpt-6.2-sol`).
> **Core Principle**: High-reasoning Codex models perform best under **immutable operational contracts** (Objective, Scope/Context, Hard Invariants, Out-of-Scope Ban List, Verification, Output Schema). Never include "think step-by-step" prose or conversational filler—lean contracts prevent over-analysis and instruction pollution.

---

## 1. Codex ASTRA (`codex/gpt-6.2-astra`) — Read-Only Architecture Blueprinting

### Prompting Rules for ASTRA
1. **Pure `.txt` Core Blueprint Output**: Demand concise module signatures, data flow, and invariant-enforcing pseudocode/contracts—zero essays or markdown fluff.
2. **MVP-First Closed-Loop Scope**: Anchor strictly to the 48-hour Wave 0–3 deliverable in `PROJECT_PLAN.md` (single 24 GB GPU / 16 GB T4 2-phase fallback, `backend/schemas/scene.py` SSOT, ARQ single-process CUDA singleton, single `deepseek-v41flash` call + MFAS/LP fallback).
3. **Explicit Over-Engineering Ban**: Explicitly forbid 10M-concurrency DB sharding, Kubernetes/service-mesh, distributed event buses, MinIO, SuperPoint, or Blender in MVP.

### Ready-to-Paste Prompt Template: ASTRA

```text
[ROLE & MODE]
Read-only Systems Architect. Output a concise pure-text (`.txt`) backend architecture & core code blueprint for PaperCraft Diorama. Zero prose, zero greetings, zero speculative alternatives.

[OBJECTIVE]
Specify the minimal, closed-loop 48-hour MVP backend covering:
1. `backend/schemas/scene.py` (Pydantic v2 SSOT) -> OpenAPI -> `make gen-types`.
2. FastAPI + SSE + PostgreSQL (JSONB) + Redis 7 + ARQ single-process GPU worker (`model_registry.py`).
3. CV & Layering pipeline: `qc.py` (<200ms) -> `cutout.py` (UVDoc + YOLO11/SAHI + SAM2.1 + RMBG2.0 + PyMatting) -> `register.py` (DINOv2 + ALIKED/LightGlue + USAC_MAGSAC 4-DoF + RoMa fallback + Hungarian + Lab/SSIM/edge evidence) -> `deepseek_layering.py` (single call + 1 retry) -> `layer_validator.py` (schema/ID + conf>=0.85 guard + Exact Weighted MFAS ILP & Depth-Prior L1 LP fallback) -> `atlas_packer.py` (4K KTX2/WebP + 2K R8 SDF <= 6MB) -> `imagegen.py` (Redis daily quota=5 -> HTTP 429).

[HARD INVARIANTS]
- NEVER initialize CUDA inside a `fork` subprocess; ARQ runs single-process with `ModelRegistry` singleton (`torch.inference_mode()`, FP16/BF16, <=18 GB VRAM on 24 GB GPU; 2-stage load/unload option for 16 GB T4).
- `backend/schemas/scene.py` is the ONLY schema source of truth.
- `deepseek-v41flash` is called AT MOST ONCE per scene (+1 retry on JSON/ID error); `layer_validator.py` MUST guarantee 100% DAG & `0..N-1` `render_order` permutation in <50ms CPU.
- Use local disk/SeaweedFS (dev) and Cloudflare R2 (prod).

[OUT OF SCOPE — EXPLICITLY BANNED]
- Multi-region / 10M-concurrency DB sharding, read replicas, Kafka/RabbitMQ, Kubernetes/Istio, microservices split.
- `minio/minio` (archived), `SuperPoint` (license), SAM 3, Blender headless in MVP, model fine-tuning.
- Generic CRUD boilerplate, auth/RBAC systems beyond share_code + Redis IP/user quota.

[OUTPUT SCHEMA (.txt ONLY)]
For each module in `backend/`, emit ONLY:
MODULE: <relative/path.py>
RESPONSIBILITY: <1-line>
SIGNATURES: <exact function/class signatures + key types>
INVARIANTS: <bulleted hard constraints & failure fallbacks>
DATA_FLOW: <input -> output contract>
```

---

## 2. Codex SOL (`codex/gpt-6.2-sol`) — Read-Only Verification & Single-Doc Debugging

### Prompting Rules for SOL
1. **Evidence-Backed `file:line` Only**: Every finding MUST cite exact `file:line` and observed symbol/value. Require `UNKNOWN` if a file or runtime path was not inspected—never extrapolate.
2. **P0/P1 Runtime & Closed-Loop Blockers ONLY**: Focus strictly on bugs that break execution, corrupt data contracts, leak CUDA VRAM, violate invariants, or fail `make test-cv` / `make test-e2e`.
3. **Explicit Anti-Nitpick Ban**: Forbid hypothetical edge-case paranoia (e.g., "what if cosmic ray flips bit", "what if 10M concurrent users hit `/upload`"), style/naming preferences, or unsolicited refactoring suggestions.

### Ready-to-Paste Prompt Template: SOL

```text
[ROLE & MODE]
Read-only Verification & Debugging Auditor. Inspect ONLY the target file(s) and their direct call-site/schema dependencies. Do NOT edit files.

[OBJECTIVE]
Identify P0 (crash, data corruption, CUDA OOM/fork error, broken closed-loop) and P1 (contract mismatch, wrong math/coords, bypassed quota/fallback, test failure) blockers in:
<TARGET_FILE_OR_SINGLE_DOC_PATH>

[EVIDENCE & UNCERTAINTY CONTRACT]
- Every reported issue MUST cite exact `file:line`, symbol name, and concrete failure trigger.
- If a downstream behavior or external config cannot be verified from inspected files, state `UNKNOWN`—do not guess.
- Verify against `PROJECT_PLAN.md` invariants:
  1. `backend/schemas/scene.py` <-> `frontend/src/api/schema.d.ts` parity.
  2. No CUDA init after `fork`; `torch.inference_mode()` active; tensors freed/moved off GPU cleanly.
  3. DeepSeek max-1-call (+1 retry) + `layer_validator.py` DAG & `0..N-1` `render_order` guarantee.
  4. `sceneTransform.ts` single coordinate-flip boundary; SDF `fwidth` outline (no `OutlinePass`); `alphaPicker.ts` `render_order` desc; `setLookAt` (no `fitToBox`); `frameloop="demand"`.

[EXPLICITLY BANNED]
- Over-defensive hypothetical edge cases (e.g., 10M concurrency, theoretical race conditions outside ARQ/FastAPI loop, input fuzzing beyond QC rules).
- Style nitpicks, docstring/comment suggestions, type-hint cosmetics, or speculative architecture refactors.
- Repeating passing checks as filler.

[OUTPUT SCHEMA]
VERDICT: PASS | BLOCKED (P0: <n>, P1: <n>)
FINDINGS:
- [<P0|P1>] <file:line> (<symbol>) — <1-line failure mechanism> | FIX: <minimal targeted patch>
UNVERIFIED:
- <item or "NONE">
```
