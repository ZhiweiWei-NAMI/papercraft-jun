# PaperCraft Aesthetic & Color Spec — anchored on `fixtures/real_photos/infeelme_manor`

Owner: `opus-design`. Consumers: `harmonize.py` (§1), `stickerShader.ts` / `DioramaCanvas.tsx` / `stageTextures.ts` (§2), `asset-forge` (§3).
All Lab values are CIE L\*a\*b\* (D65, L 0–100). OpenCV 8-bit Lab: `L8 = 2.55·L*`, `a8 = a* + 128`, `b8 = b* + 128`.

## 0. Measured facts (4 phone photos, 768×1024) — read before tuning

| Region | Measured L\* / a\* / b\* | Target after harmonize |
|---|---|---|
| Desk / exposed paper white | L 71–86, a −1.5…+2.4, b **+7…+16** | paper L 96.8, a 0.0, b +4.3 (`#FAF6EE`) |
| Printed card paper (`reference`, `scene_card_blank`) | L 79–83, a −1…+1.6, b +7…+10 | `#FAF6EE` ±ΔE00 3 |
| Sepia line ink (pixels L\*<30) | L 18–22, a **+4…+8**, b **+7…+14** | L 13–20, a +4…+8, b +6…+12 (never neutral black) |
| Illumination (85th-pct L\*, 4×3 grid) | spread 2.8 (`reference`) … **9.2** (`scene_card_blank`, dark top band) | spread ≤ 2.5 |
| PET specular (`sheet_1`) | 0.25 % px with any channel ≥250 | ≤ 0.05 % inside sticker alpha |
| Global chroma | C\* P90 16–19, P99 38–52 | foreground C\* P90 ×1.10–1.20, P99 ≤ 62 |

Negative findings that change the plan:
1. The cast is **olive-khaki (b\* +9…+16, a\* slightly green)**, not blue-cool. Neutralization must pull **b\* down ~8–11 and a\* up ~1**; it must not "warm" anything.
2. Exposure is **~12–15 L\* under** (paper reads L 82, should be 96.8). Most "muted contrast" comes from this, not from a weak midtone curve.
3. Sticker sheets are **clear PET**: the area between stickers *is the desk* (ΔL\* ≤ 1 vs desk outside the sheet). White-paper keying cannot segment them. Matting relies on RMBG/SAM, and edges need desk-color decontamination (§1.6).
4. The blank card is a **die-cut house silhouette** (stepped Dutch gables) with a ~1.5 mm cream margin, plus a hinged plain beige back flap. It is not a rectangle. The current `makeBaseSheetTexture` rectangle (3 px ink stroke + hard 8 px ink offset) is the "white slab" defect.
5. Current mock assets (flat-vector cat café) do not match the target craft (fine sepia pen + watercolor). The shader polish below helps, but only §3 assets close that gap.

## 1. CV harmonization targets (`backend/services/harmonize.py`), in this order

**1.1 Illumination flatten (before WB).** Background model = morphological close (ellipse, 2.5 % of short side) on L at ≤320 px, Gaussian σ = short/10 (keep). Gain = `target/bg`, clamp **[0.85, 1.30]** (now 0.78–2.25: too wide, it amplifies JPEG noise in the dark top band). Feather to 1.0 outside the sheet mask (keep). Acceptance: 4×3 grid 85th-pct L\* spread ≤ 2.5.

**1.2 White-point anchor.** Neutral-highlight sample = `L ≥ P80 & C* ≤ 18` (now ≤28, which lets honey-wood floors at C\*≈45 into the sample on dense sheets); minimum 0.5 % of pixels, else P85. Map the sample median to **L 96.8 / a 0.0 / b +4.3**.
- `strength` per axis: **a\* 0.90, b\* 0.80** (keeps a hint of paper warmth). Shift clip **±16** (now ±28).
- Shift weight by luminance: `w = 0.20 + 0.80·smoothstep(25, 70, L*)`. This keeps sepia ink warm. Replace `chroma_w = clip((L8−18)/42, .25, 1)`: in L\* units that ramp ends at L\* 23, so ink currently takes the full cast shift.
- Exposure gain: `96.8 / L*_white`, clamp **[0.95, 1.30]** (now 0.94–1.24; 1.24 cannot lift L 79 to 96.8).

**1.3 L\* tone curve.** Monotone PCHIP through (input→output, applied after the gain): `(0,7) (16,13) (35,32.5) (55,55) (75,77) (88,90) (96.8,96.8) (115,98.6)`.
- Black point is **L\* 7**, not 0 (ink is fine and warm; crushing it reads as photocopy). Ink core lands around L\* 13–15.
- Mild S-curve around pivot 55 (+2 L\* at 75, −3 at 35).
- **Highlight shoulder:** everything above paper (PET gloss) compresses into 96.8–98.6, so there is no hard clip at 252. Replace the current hard `clip(…, 0, 252)`.
- Local contrast: CLAHE clip **1.0** (now 1.2), tile 8×8, blend **0.15** (now 0.20). Skip CLAHE inside the specular mask.

**1.4 PET specular tamer (sticker sheets only).** Glare mask = `(L_in − L_bgmodel) > +5 & C* < 8 & alpha > 0.5`, dilated by 2 px and feathered σ = 1.5. Inside it, set `L = L_bg + 0.30·(L_in − L_bg)` and restore `C* ← max(C*, local 7×7 median C*)`. Never apply it to dark pixels (L\* < 40), so ink lines are untouched.

**1.5 Chroma.** Hue-preserving vibrance in LCh: `C' = C·(1 + 0.18·(1 − C/45))` for C ∈ [6, 45], otherwise ×1.0; hard cap C\* 62. Paper/near-white (`L > 92 & C < 10`): `C' = 0.6·C` (clean, not bleached). Ink (`L < 25`): ×1.0.

**1.6 Edge decontamination (cutouts).** `pymatting.estimate_foreground_ml` on RMBG alpha, then erode alpha 0.5 px with a 1-px smoothstep feather. Acceptance: in a 2-px rim band, the mean b\* deviation from the interior is ≤ 3 (no khaki desk fringe).

**1.7 Unsharp mask, last step, at final atlas resolution (never before a downscale).** L channel only. σ = 0.8 px × (long_edge/1024), amount **0.45**, threshold 2 L\*. **Overshoot clamp:** clamp the result to `[min3×3 − 1.5, max3×3 + 1.5]`, so there are no white halos beside sepia lines. Acceptance: Laplacian variance ×1.25–1.60, edge overshoot ≤ 2 L\*. Fine pinstripes on the card walls must not moiré: if the downscale ratio is > 2, apply a 0.5 px pre-blur.

**1.8 Layer 0 blank scene card.**
- Cut out the silhouette with SAM 2.1 (box = card bbox). Keep the card's own cream die-cut margin, and crop the beige back flap at the fold crease (the vertical boundary where print ends).
- Harmonize with the same §1.1–1.7 constants as the stickers, so card white = sticker white = `#FAF6EE`.
- Interior "blank" walls (printed off-white, L 79) land at L 92–94. That keeps them visibly ~3–4 L\* below the margin and preserves the printed pinstripes.
- Export RGBA plus an SDF, like any sticker. The renderer must never draw a rectangle under it (§2.2).

**Acceptance gate (add to `tests/test_harmonize.py`):** paper ΔE00 to `#FAF6EE` ≤ 3.0 · grid spread ≤ 2.5 · ink L\* ∈ [13, 21] with b\* ≥ +5 · foreground px with L\* > 98.8 ≤ 0.3 % · overshoot ≤ 2 L\* · rim b\* deviation ≤ 3.

## 2. WebGL presentation (`stickerShader.ts`, `DioramaCanvas.tsx`, `stageTextures.ts`)

**2.1 Stage / cutting mat (canvas area only; UI chrome unchanged).**
- Ground: radial gradient from `#E8DECA` (L 88.6, center, out to r = 55 %) to `#D5C6A9` (L 80.3, corners), smoothstep. The vignette is ΔL\* 8.
- Card on ground is ΔL\* 8.2 (now ~6.6 with `#EFE9DC` against `#FFFDF8`, and no edge read).
- Grid ink is `#3B2A1F` (not neutral `#1E1D1B`): minor 20 px α **0.040**, major 100 px α **0.075**, vermilion diagonal α **0.05** (now 0.055 / 0.11 / 0.09).
- In `3D_EXPLODED`, fade the grid to 60 % so the plates are not competing with it.

**2.2 Base card (replaces `makeBaseSheetTexture`).**
- Render the Layer-0 RGBA silhouette. Remove the 3 px `INK` stroke and the hard 8 px ink offset; keep hard-offset shadows for UI chrome only.
- Cardstock edge: 1.5 css px band `#E4D9C3` on the bottom/right (light from top-left), 1 px hairline `rgba(59,42,31,0.30)`.
- Contact shadow: two umber layers, `rgba(74,52,38,0.18)` at offset (0, 6) css px with 16 px blur, plus `rgba(74,52,38,0.28)` at (0, 1.5) with 2 px blur.
- Fallback when there is no Layer-0 asset: a rounded rect (r = 10 px) with the same edge and shadow. Never a hard slab.

**2.3 Ruler plates (`makeRulerTexture`), legible with 5 layers × 40–100 stickers.**
- Fill: `rgba(250,246,238, 0.10 → 0.02)` (now 0.20 → 0.05).
- Edge: **solid, no dash**, 2 canvas-px `rgba(59,42,31,0.26)` (now dashed 3 px at 0.62). Add four corner L-brackets (18 px legs, 2.5 px, α 0.55) for registration.
- Hover/focused plate: edge α 0.55, fill α 0.16 → 0.05.
- Tab: scale **0.72** (24 → 17 px font, `RULER_TAB_H × 0.72`). Non-focused plates show only `L0n` (kicker hidden). Tab fill `#FAF6EE`, stroke 2 px `#3B2A1F`.
- Plate opacity: `rulerMat.opacity = rv · clamp(rt.opacity, 0.25, 0.85)` (now `opacity + 0.2`, which keeps dimmed plates loud).

**2.4 Foam-tape shadow (3D only, shadow quad branch).**
- Color: `vec3(0.290, 0.204, 0.149)` = `#4A3426` sepia-umber (now cold `#1E1D1B`-ish 0.118/0.114/0.106).
- Alpha: `smoothstep(0.14, 0.58, sdf) · 0.24 · uShadowAmt · uOpacity` (wider, softer penumbra; peak 0.24, now 0.30).
- `uShadowOffset`: `(6, −10) · (1 + 0.15·layerIndex)` world px at 140 px layer gap (now a flat (9, −13)), so back layers cast slightly longer shadows.

**2.5 Focus ring & dimming.**
- Ring = **1 css px `#FAF6EE` separator + 2.5 css px color** (when `uDiecut = 0`, draw the separator in `[0, 1]` and start the ring at 1 px).
- Sticker focus: vermilion `#D94F33` (brand; L 52, C 69).
- Layer focus: one fixed **cobalt `#2457D6`** (L 41, C 76; hue absent from the kit palette) instead of per-layer `uLayerColor`. Yellow layer swatches vanish against honey-oak floors.
- Breath: `0.82 + 0.18·sin(t·TAU/2.2)` (now 0.72 ± 0.28 at 1.6 s; calmer on dense scenes).
- Non-selected layers ("vellum" look; avoids muddy stacked transparency):
  - `DIM_SATURATION` **0.30** (now 0.55), then `col = mix(col, #FAF6EE, 0.55)` (new `DIM_PAPER_MIX`).
  - `DIM_OPACITY` **0.50** (now 0.28).
  - Selected ink stays L\* ~15; dimmed ink reads L\* ~75.
- Die-cut halo color is `#FAF6EE` (now `#FFFDF8`) so stickers never glow whiter than the card; 1.75 css px (now 1.5).
- 3D depth cue: back layers mix `min(0.20, 0.05·depthRank)` toward ground `#E8DECA`.
- Renderer: `NoToneMapping`, `toneMapped:false`, `outputColorSpace = SRGBColorSpace`; color atlases `SRGBColorSpace`.

## 3. `gpt-image-2.6` style bible (`asset-forge`)

**Craft:** dense architectural dollhouse cutaway, hand-inked fine sepia pen + flat watercolor/gouache wash, faint paper grain. Charming and orderly, not cute-chibi. The kit shows no faces on objects.

**Line:** warm sepia-umber `#3B2A1F`, uniform 1.0–1.5 px at 1024 px (≈0.15 mm print); interior detail lines 0.6–1 px. Closed contours on every object, no sketchy overshoot, no black.

**Palette (from `reference.jpg`):**
- Paper `#FAF6EE`
- Roof umber-charcoal `#4A4146`
- Facade dusty cornflower `#9DB3D6`
- Window cream `#F1E3B8`
- Honey oak `#D9A45B`
- Walnut `#6B4433`
- Brick base `#6E4A3A`
- Sage leaf `#7FA45A`
- Terracotta `#C8673F`
- Mustard gingham `#E9B949`
- Dusty rose `#E7A1A8`
- Burgundy velvet `#8E2F33`
- Lavender flower `#9C8BC9`
- Washes stay mid-chroma (C\* 20–45); only small accents (flowers, cushions) reach C\* 55.

**Light & form:** soft daylight from upper-left. Shading is one darker flat wash plus fine hatching. No cast drop shadows (the engine adds foam-tape shadows) and no glow/bloom.

**Framing & perspective (identical for card and sheets):**
- Frontal elevation with a mild top-down oblique (~15–20°), so floors read as slabs and the furniture tops are visible.
- Same vanishing logic and scale: 1 floor height ≈ 28 % of card height.
- Furniture scaled to fit those floors.

**Blank card prompt (Layer 0):** "die-cut paper diorama scene card, 3-story European townhouse cutaway, stepped Dutch gable roof with birds, exterior facade on left, EMPTY interior rooms: off-white pinstriped walls, honey-oak plank floors, a few built-in rugs/window outlines only, fine sepia pen and watercolor, flat even lighting, isolated on pure white, narrow cream die-cut margin around the silhouette, no furniture, no text."

**Sticker sheet prompt:** "sticker sheet of [N=40–60] isolated furniture/decor items for the same townhouse: [item list], identical fine sepia pen + watercolor style and palette, same mild top-down oblique, each item separated by ≥24 px of pure white, no overlap, no shadows, no text, no borders, 2048×2048."

**Negative:** thick outlines > 2 px, pure black, neon/saturated primaries, gradients/glow, 3D render/plastic look, chibi faces, photo texture, drop shadows, watermark, text.

**Consistency rule:** one seed family and one style preamble per scene. Card first, then sheets, with the card image passed as the style reference. Run every output through §1 before atlas packing.
