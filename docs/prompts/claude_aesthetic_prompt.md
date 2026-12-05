# Aesthetic & Motion Prompting Guide (Claude Opus 5.5 & Sonnet 5.5)

> **Scope**: Frontend design system, editorial craft UI, and Three.js 2.5D PaperCraft Diorama implementation.
> **Reference Policy**: `docs/design-references/01..05*.jpg` are **functional & layout references ONLY**—never copy their generic AI visual skin.

---

## 1. Anti-AI-Slop Principles for Claude Frontend

High-craft frontends require breaking Claude's default "on-distribution" SaaS habits:
1. **Convicted Palette over Pastel Soup**: Replace evenly-distributed warm-beige + teal gradients with a **dominant tactile ground** (unbleached washi/cutting-mat neutral), **deep sumi-ink typography**, and **one sharp vermilion/editorial accent**.
2. **Typographic Tension**: Pair an expressive editorial serif / woodblock display face (headings, scene titles) with a crisp grotesk (body) and **tabular monospace** (`font-variant-numeric: tabular-nums`) for layer indices (`01..05`), zoom (`100%`), and sticker counts. Never use uniform rounded sans everywhere.
3. **Physical Paper Materiality**: Use lightweight procedural SVG `<feTurbulence>` paper grain overlays (`opacity: 0.03–0.05`, `pointer-events: none`), crisp `1.5px–2px` ink borders, and **hard offset paper-cut shadows** (`3px 3px 0 #1E1D1B` or layered cardstock elevation) instead of blurry SaaS box-shadows.
4. **Purposeful Spring Orchestration**: Replace static or jittery hover effects with **Paper Mario-style rigid-plane spring physics**—CSS `linear()` overshoot curves for UI cards/drawers and staggered `45ms` second-order springs in Three.js.
5. **Asymmetric Editorial Rhythm**: Break uniform 4-column card grids with featured hero specimens, varied aspect ratios, and intentional negative space.

---

## 2. Diagnosis of `docs/design-references/01..05*.jpg` & Concrete Upgrades

| Screen (`docs/design-references/`) | Keep (Functional Layout) | Diagnose (Generic GPT/AI Slop) | Concrete Craft Upgrade |
| :--- | :--- | :--- | :--- |
| `01_desktop_editor_3d_layers.jpg` | Top nav, sub-header (`返回`/title/save/publish), left 2D/3D viewport + bottom floating dock, right layer list + bottom `FocusCard` (`上移一层/下移一层`). | Monotone `#FAF3E6` beige + `#1F6E5D` teal pills everywhere; blurry SaaS shadows; layer items look like generic list rows; viewport floats on blank cream. | Ground 3D stage on a subtle **drafting/cutting-mat grid**; style layer rows as **physical cardstock index tabs** with monospace `01..05`; use crisp ink borders + hard offset shadows; replace pill toggles with segmented **mechanical press-tabs**. |
| `02_mobile_upload_sheet.jpg` | 3-step stepper, viewfinder brackets, live QC status pill, `1/4` thumbnail strip, `重拍`/`从相册选择`, primary CTA. | Yellow 3-line sparkle doodles (`✨`) on headings; symmetric corner washi-tape triangles; heavy bevelled pill buttons. | Remove sparkle doodles & fake corner tape; style viewfinder like an **analog camera / lightbox frame**; use high-contrast tactile bottom sheet with spring snap. |
| `03_mobile_share_2d.jpg` | No-login header, interactive 2D/3D canvas + `平面/分层` toggle, bottom `图层` drawer, sticky `分享` + `用同款素材拼贴`. | Identical beige/teal palette; generic pill badges (`公开作品`). | Give canvas a **Japanese Zine specimen mat**; style `公开作品` as an **embossed ink stamp**; add tactile drawer handle + spring detent. |
| `04_desktop_upload_wizard.jpg` | 3-step header, 2-column dropzone (`素材页 2/4` vs `完成示意图 1/1`), 3-item QC tip bar, bottom action bar. | Sparkle doodles next to every tip icon; identical rounded cards and corner tape. | Style dropzones as **numbered kraft-paper specimen trays** with dashed die-cut registration marks; crisp monochrome line icons for QC tips. |
| `05_desktop_discover_home.jpg` | Hero banner + CTAs, category filter chips, diorama gallery cards (thumb, title, author, likes). | Cookie-cutter 4-col symmetric grid; generic pill filters; flat hero banner. | **Asymmetric editorial magazine grid** (1 featured large specimen + staggered cards); square-cut/die-cut **tabbed filter strip**; subtle paper-grain hero with layered cutout parallax. |

### Upgraded Design System Tokens (Target Baseline)
- **Surfaces**: `--paper-base: #F6F1E7` (Washi), `--paper-card: #FFFDF8`, `--kraft-tray: #EBE3D3`, `--mat-grid: rgba(30, 29, 27, 0.05)`
- **Ink & Accents**: `--ink-primary: #1E1D1B` (Sumi), `--ink-muted: #6B655E`, `--accent-vermilion: #D94F33` (Primary CTA / active stamp), `--accent-sage: #2D5A4C` (Secondary / QC pass)
- **Borders & Elevation**: `1.5px solid #1E1D1B`, hard offset shadow `3px 3px 0px #1E1D1B` (active press translates `(2px, 2px)` with `1px 1px 0px`).
- **Motion**: CSS `--spring-snap: linear(0, 0.006, 0.025 2.1%, 0.101 4.7%, 0.443 11.2%, 0.732 16.8%, 0.945 22.5%, 1.037 25.8%, 1.095 29.5%, 1.116 33.5%, 1.077 42.4%, 1.015 53.5%, 0.995 62.4%, 1)` (`420ms`–`550ms`).
- **Audio Cues**: Pair UI state transitions with `Howler.js` (`soundManager.ts`): pentatonic marimba (`C5-D5-E5-G5-A5`) on 3D layer expand/collapse, pitch-scaled woodblock on layer select, `120ms` zoom cooldown, persistent mute button.

---

## 3. Ready-to-Paste Prompt: Claude Opus 5.5 (Design Tokens + Visual Skeleton + Motion)

> **Usage**: Paste into Claude Opus 5.5 first. Maximizes architectural & aesthetic leverage per token (no full page boilerplate).

```markdown
You are a Principal Design Engineer specializing in Japanese Zine editorial craft and Nintendo Paper Mario tactile 2.5D interfaces.

<task>
Output ONLY the compact, production-ready design system and visual/motion skeleton for **PaperCraft Diorama** (`frontend/src/`). Maximize signal per token—no prose explanations, no generic SaaS boilerplate.
</task>

<anti_slop_rules>
- BANNED: beige-cream + teal pill-button soup, `rounded-full` on every control, blurry SaaS drop-shadows, yellow sparkle doodles (`✨`), uniform rounded sans typography, symmetric 4-col card grids.
- REQUIRED:
  1. **Palette**: Washi `#F6F1E7`, Cardstock `#FFFDF8`, Kraft `#EBE3D3`, Sumi Ink `#1E1D1B`, Vermilion `#D94F33` primary accent, Sage `#2D5A4C` secondary/pass.
  2. **Typography**: Editorial serif display (`Newsreader` / `Noto Serif SC`), crisp grotesk body, tabular monospace (`JetBrains Mono`) for layer indices `01..09`, zoom `%`, counts.
  3. **Tactile Surfaces**: Procedural SVG `<feTurbulence>` paper grain overlay (`opacity: 0.035`), `1.5px solid #1E1D1B` ink borders, hard offset shadows (`3px 3px 0 #1E1D1B`) with physical press-down active state.
  4. **Motion**: CSS `linear()` spring-overshoot curves for drawers/cards/tabs + staggered reveal delays.
</anti_slop_rules>

<deliverables_exact>
1. `tailwind.config.ts` / CSS variables (`index.css`): complete tokens, SVG `#paper-grain` filter, `--spring-snap` easing, `.paper-card` & `.press-btn` utilities.
2. `frontend/src/components/ui/CraftPrimitives.tsx`: 4 reusable primitives (`PaperCard`, `InkButton`, `LayerIndexTab`, `StampBadge`) with tactile hover/active spring physics.
3. `frontend/src/styles/layoutSkeletons.md`: concise wireframe-to-craft CSS Grid specs for the 5 views (`DiscoverHome`, `UploadWizard`, `MobileUpload`, `Editor3D`, `MobileShare`), preserving functional layout while enforcing asymmetric editorial hierarchy.
</deliverables_exact>
```

---

## 4. Ready-to-Paste Handoff Prompt: Claude Sonnet 5.5 (Three.js 2.5D Engine + Pages)

> **Usage**: Paste into Claude Sonnet 5.5 after Opus outputs the design tokens & `CraftPrimitives.tsx`.

```markdown
Implement the **PaperCraft Diorama** frontend (`frontend/src/**`, excluding `schema.d.ts`) using the Opus design tokens/primitives and the strict Three.js architecture below.

<stack_and_inputs>
- React 19 + TypeScript + Tailwind CSS + Zustand + Three.js + `@react-three/fiber` + `@react-three/drei` + `yomotsu/camera-controls` + `Howler.js`.
- Consume types ONLY from `frontend/src/api/schema.d.ts` (generated from `backend/schemas/scene.py`). Never duplicate API interfaces.
- Consume styling from `index.css` and `CraftPrimitives.tsx` (`PaperCard`, `InkButton`, `LayerIndexTab`, `StampBadge`). Preserve all tactile ink borders, paper grain, and spring physics.
</stack_and_inputs>

<non_negotiable_threejs_rules>
1. **Single Transform Boundary**: Convert 2D top-left canvas coords `(cx, cy)` to Three.js center Y-up ONLY inside `frontend/src/utils/sceneTransform.ts`. Never scatter `-y` flips in components.
2. **Demand Rendering & Budget**: `<Canvas frameloop="demand" dpr={[1, 2]}>`. Call `invalidate()` only during spring transitions, `idle_anim`, or user input. Merge/batch per layer (`Draw Calls <= 20`, `VRAM <= 50 MB` for 100 stickers).
3. **Custom Paper Shader (`shaders/stickerShader.ts`)**:
   - Force `texture.colorSpace = THREE.SRGBColorSpace` on color atlases.
   - Read 2K R8 SDF atlas with `fwidth(sdf)` for constant **2.5px screen-space** breathing highlight outlines (50%–500% zoom). **NEVER use `THREE.OutlinePass`**.
   - Toggle 1.5px die-cut white border via SDF threshold; render soft foam-tape drop shadow offset behind layers in 3D mode (never `ExtrudeGeometry`).
4. **4-State Zustand Machine (`store/useSceneStore.ts`)**:
   - `2D_FLAT`: `OrthographicCamera`, `0.001 * render_order` Z-step, `depthWrite: false`, pan only.
   - `3D_EXPLODED`: ~700ms Dolly-Zoom (`PerspectiveCamera` narrow `FOV 6°` aligned via `d = H / (2 * tan(FOV/2))` with dynamic `near` so `far/near < 10000`, easing to `FOV 35° / polar 42° / azim -35°`), `45ms` staggered bottom-up second-order springs (~8% overshoot), frosted layer ruler planes, spacing slider.
   - `2D_LAYER_FOCUS`: Lock back to 2D ortho; dim non-selected layers (`opacity: 0.28`), pop target layer + SDF 2.5px outline.
   - `STICKER_FOCUS`: `dollyToCursor = true`. On click, query cached 1/4-res CPU Alpha bitmap (`alphaPicker.ts`, `alpha > 0.2`, `render_order` desc), trigger Squash & Stretch micro-bounce, compute `d = (r / sin(theta_eff / 2)) * 1.3` along current view vector `v`, call `controls.normalizeRotations().setLookAt(C + v*d, C, true)`. **NEVER use `fitToBox()`**.
5. **Nintendo Audio (`audio/soundManager.ts`)**: Unlock `AudioContext` on first gesture; pentatonic marimba (`C5-D5-E5-G5-A5`) on 3D expand/collapse; pitch-scaled woodblock per `layer_id`; `material_sfx` on sticker tap; `120ms` wheel-zoom cooldown; global mute toggle.
</non_negotiable_threejs_rules>

<pages_to_implement>
Build `DioramaCanvas`, `LayerSidebar`, `FocusCard` (with `上移一层`/`下移一层` PATCH persistence), `UploadWizard` (desktop & mobile responsive), `DiscoverHome` (asymmetric editorial grid), and no-login `SharePage`.
Verify with `make test-e2e` (4-state Playwright screenshots + zero WebGL console errors).
</pages_to_implement>
```
