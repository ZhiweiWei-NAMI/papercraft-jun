# Opus → Sonnet Frontend Handoff (`opus-design` → `sonnet-fe`)

> Status: **style system + motion skeleton landed**; `npx tsc --noEmit` + `npm run build` green.
> The diorama currently renders with **CSS-3D DOM** (`DioramaStageSkeleton`) on the real mock bundle. Your job is to swap the renderer for **R3F + custom SDF shader** while keeping the tokens, primitives, state machine and choreography timings.

## 1. File map

| File | Owner after handoff | What it is |
| :--- | :--- | :--- |
| `frontend/index.html` | keep | Google Fonts (Newsreader / Noto Serif SC / IBM Plex Sans / Noto Sans SC / JetBrains Mono), global SVG defs `#paper-grain` (fixed overlay, opacity .035, `pointer-events:none`) and `#sdf-diecut` (thresholds SDF ≥ 0.40 → cardstock halo). |
| `frontend/src/index.css` | extend, don't restyle | `@theme` tokens (Tailwind utilities `bg-washi text-ink border-ink font-display font-mono shadow-cut`), raw CSS vars, all component classes in `@layer components`, keyframes (`sticker-squash`, `ring-breathe`, `idle-*`), reduced-motion guard. |
| `frontend/src/components/ui/CraftPrimitives.tsx` | reuse | `PaperCard`, `InkButton`, `StampBadge`, `SegmentedPressSwitch`, `KraftSlider`, `InkToggle`, `LayerIndexTab`. |
| `frontend/src/store/useSceneStore.ts` | extend | 4-state Zustand machine + UI state (see §3). |
| `frontend/src/utils/sceneTransform.ts` | extend | **Only** place allowed to flip Y / V / rotation sign. |
| `frontend/src/utils/sdfHull.ts` | delete when WebGL lands | SDF → convex-hull `clip-path` hit shapes for the DOM skeleton. Replace with `alphaPicker.ts`. |
| `frontend/src/components/DioramaStageSkeleton.tsx` | **replace** with `DioramaCanvas` (R3F) | CSS-3D reference implementation of all 4 states; keep it as the motion spec until parity. |
| `frontend/src/components/StickerThumb.tsx` | reuse | `AtlasCrop`, `StickerFan` (layer-tab thumbnails), `SceneComposite` (flat 2D cover). |
| `frontend/src/components/EditorSkeleton.tsx` | evolve into `EditorPage` | Sub-header, cutting-mat stage frame + rulers + dock, `LayerSidebar` (index tabs), `FocusCard` (上移/下移一层 — local only). |
| `frontend/src/components/DiscoverSkeleton.tsx` | evolve into `DiscoverHome` | Zine-cover hero (live hero diorama w/ pointer parallax), die-cut filter strip, asymmetric 12-col specimen grid. |
| `frontend/src/App.tsx` | evolve | Masthead (hanko logo, index-tab nav, search, mute, 新建造景) + tab switch `editor / discover / upload`. |

## 2. Tokens & primitives contract (do not drift)

- **Palette**: Washi `#F6F1E7` (ground) · Cardstock `#FFFDF8` · Kraft `#EBE3D3` · Sumi `#1E1D1B` · Muted `#6B655E` · **Vermilion `#D94F33` = the only primary accent** · Sage `#2D5A4C` = secondary / QC pass / saved · mat grid `rgba(30,29,27,.055)`. No teal, no pastel gradients, no sparkle doodles, no blurry box-shadows on UI.
- **Edges**: `1.5px solid #1E1D1B`; elevation = `3px 3px 0 #1E1D1B`; press = `translate(2px,2px)` + `1px 1px 0`. The **only** soft shadow allowed is the foam-tape stand-off under stickers in 3D.
- **Type**: display `var(--font-display)` (serif, 800); body `var(--font-body)`; numbers (layer `01..05`, zoom `%`, counts, revision, state readout) **always** `.tabular` / `.t-mono`.
- **Motion vars**: `--spring-snap` (ζ≈0.63, ~8% overshoot, 640 ms) for layer expansion / camera / drawers; `--spring-float` (ζ≈0.55, ~12%) for hover pops; `--ease-press` 110 ms for presses; `--stagger-step: 45ms`; `--dim-opacity: .28`; `--dur-dolly: 700ms`.
- **Primitive APIs**: `InkButton {variant: paper|primary|sage|ink|ghost, size: sm|md|lg|icon, icon}`; `StampBadge {tone: vermilion|sage|ink, mono, tilt}`; `SegmentedPressSwitch<T> {options, value, onChange, showIndex, size}`; `KraftSlider {label,min,max,step,value,onChange,format,disabled}`; `LayerIndexTab {index, name, meta, swatchHex, thumbnail, selected, hidden, onSelect, onToggleVisibility, onHover}`; `PaperCard {tone: card|kraft|washi, flat, lift, as}`.

## 3. State machine (`useSceneStore`)

`mode: '2D_FLAT' | '3D_EXPLODED' | '2D_LAYER_FOCUS' | 'STICKER_FOCUS'`, `focusOrigin: '2D'|'3D'` (camera family STICKER_FOCUS keeps), `selectedLayerId`, `selectedStickerId`, `hoveredStickerId`, `hiddenLayerIds`, `bounceNonce`, `layerSpacing` (30–220, default 140 world px per `z_base`), `showDieCut`, `muted`, `activeTab`, `zoom` (0.5–5), `orbit {azimDeg, elevDeg}`.
Actions: `loadManifest(url)`, `enter3D`, `exitTo2D`, `focusLayer(id)` (toggle; always locks to 2D), `focusSticker(id)` (bumps `bounceNonce`), `clearFocus` (returns to origin family), `toggleLayerVisibility`, `setLayerSpacing`, `toggleDieCut`, `toggleMuted`, `setZoom`, `setOrbit`, `resetView`, `moveStickerLayer(id, ±1)` (**local only**). Selector `is3DMode(state)`. Keys: `Esc` clear, `2`/`3` mode.

## 4. Coordinate contract (`sceneTransform.ts`)

Canvas: top-left, y-down, px; `rotation_deg` clockwise-positive; `AtlasRect.v` from atlas **top**. World (Three): canvas centre, y-up, 1 unit = 1 canvas px. Use `canvasToWorld`, `worldToCanvas`, `rotationToWorld` (= −deg·π/180), `stickerToWorld(s, size, zBase, spacing, exploded)` (z = `z_base·spacing + render_order·0.001`), `atlasRectToThreeUV` (flipY ⇒ `offset.y = 1 − v − h`), `dollyDistanceForFov(H, fov)`, `stickerFocusDistance(r, θ_eff)`. SDF atlas: 1024² R8, 128/255 = contour, inside > 128, spread 20 px @1024 (40 px @ color-atlas res); same normalised `AtlasRect` as the 2048² color atlas.

## 5. Motion spec proven in the skeleton (match these in WebGL)

| Beat | Skeleton implementation | R3F target |
| :--- | :--- | :--- |
| 2D→3D dolly | viewport `perspective` 12000→2000 px + camera tilt, 700 ms `--spring-snap` | Ortho → Persp FOV 6° at `d = H/(2tan(FOV/2))`, ease to FOV 35° / polar 42° / azim −35°, dynamic `near` (`far/near < 1e4`) |
| Layer expansion | per-layer `translateZ(z_base·spacing)`, delay `i·45ms` bottom-up; collapse top-down | second-order springs per layer (ζ≈0.63, ~8%), `invalidate()` while any spring is live |
| Ruler plates | dashed acetate plate + `L0x · 名` cardstock tab per layer, fades in with same stagger | frosted planes, `depthWrite:false` |
| Layer focus | non-selected `opacity .28 + saturate(.55)`, target `translateZ(+40) scale(1.012)`, SDF ring in `highlight_hex`, breathing 1.6 s | shader uniforms `uDim`, `uOutlineColor`, **2.5 px `fwidth(sdf)` ring** (skeleton ring width varies with scale — fix in shader) |
| Sticker focus | `sticker-squash` 460 ms keyframes; camera translates sticker to centre, scale ≈ `0.45·min(vw,vh)/(size·1.3)` | squash uniform + `controls.normalizeRotations().setLookAt(C+v·d, C, true)`, `d=(r/sin(θ_eff/2))·1.3`; never `fitToBox` |
| Hover | lift `translateY(-1.2%) scale(1.035)` on `--spring-float` | same on hovered mesh |
| Die-cut 白边 | `#sdf-diecut` SVG threshold on SDF crop (≥0.40) | SDF threshold in fragment shader, 1.5 px |
| Idle | `idle--sway_gentle / bob_soft / steam_rise / warm_glow` CSS loops | vertex-shader / tiny particles |

## 6. What `sonnet-fe` builds next (priority order)

1. **`DioramaCanvas` (R3F)** — `<Canvas frameloop="demand" dpr={[1,2]}>`, per-layer batched meshes (≤ 20 draw calls), `shaders/stickerShader.ts` (sRGB color atlas, R8 SDF `fwidth` 2.5 px ring, die-cut toggle, dim, squash, foam shadow offset plane). Drop-in replacement for `<DioramaStageSkeleton variant="editor|hero" />` reading the same store.
2. **Camera** — `camera-controls` Dolly-Zoom transition + `setLookAt` focus, `dollyToCursor = true`, 360° orbit in 3D only.
3. **`utils/alphaPicker.ts`** — 1/4-res CPU alpha bitmap cache; hit = first `alpha > 0.2` by `render_order` desc. Delete `sdfHull.ts`.
4. **`audio/soundManager.ts`** — Howler; unlock on first gesture; C5-D5-E5-G5-A5 marimba up/down on expand/collapse; woodblock pitched by `layer_id`; `material_sfx` on tap; 120 ms wheel cooldown; obey `muted`.
5. **Persistence** — `FocusCard` 上移/下移 → `PATCH /api/v1/scenes/{scene_id}` with `expected_revision`; optimistic update + rollback on 409. Types only from `src/api/schema.d.ts`.
6. **`UploadWizard`** (desktop + mobile, numbered kraft specimen trays, analog viewfinder, SSE progress), **`SharePage`** (no-login, embossed `公开作品` stamp, tactile drawer with spring detent). Replace `UploadPlaceholder` in `App.tsx`.
7. **Playwright 4-state E2E** (`make test-e2e`): screenshot each `data-mode` (`viewport[data-mode]` attribute already exposed), assert zero WebGL console errors.

## 7. Known skeleton limitations (intentional)

- SDF ring/halo width scales with sticker scale (no `fwidth` in CSS) — fixed by the shader.
- Hit shapes are convex hulls; concave gaps (e.g. under the stool) still hit — fixed by `alphaPicker`.
- CSS orbit defaults (`azim +30°, elev −14°`) are a CSS-convention visual match, **not** the camera-controls spec values.
- Discover cards other than No.001 are collages of the single mock atlas (placeholder until `GET /api/v1/scenes`).
