#!/usr/bin/env python3
"""Procedurally generate the 'Afternoon Coffee Corner' (午后咖啡角) 5-layer,
16-sticker mock SceneManifest + 2048x2048 RGBA color atlas (.webp & .png)
+ 1024x1024 R8 SDF distance-field atlas (.png).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Callable, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.schemas.scene import (
    AtlasRect,
    IdleAnim,
    LayerMeta,
    MaterialSFX,
    SceneManifest,
    StickerNode,
    Transform2D,
)

OUT_DIR = ROOT / "frontend" / "public" / "mock"
ATLAS_SIZE = 2048
SDF_SIZE = 1024
GRID_COLS = 4
CELL_SIZE = ATLAS_SIZE // GRID_COLS  # 512x512 per sticker cell
SDF_CELL = SDF_SIZE // GRID_COLS     # 256x256 per sticker SDF cell
SDF_SPREAD_PX = 20.0                 # SDF spread in 1024px space

CANVAS_W = 1200
CANVAS_H = 900

INK = (58, 43, 36, 255)
WHITE_BORDER = (252, 249, 242, 255)


def _new_cell(size: int = 512) -> Tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    return img, ImageDraw.Draw(img)


def _add_diecut_outline(fg: Image.Image, outline_px: int = 10) -> Image.Image:
    """Add crisp hand-drawn dark ink edge + subtle paper die-cut margin."""
    arr = np.array(fg)
    alpha = arr[:, :, 3]
    # Add subtle paper-grain modulation inside opaque regions
    rng = np.random.default_rng(42)
    grain = rng.normal(0.0, 4.5, size=alpha.shape)
    for c in range(3):
        ch = arr[:, :, c].astype(np.float32) + grain
        arr[:, :, c] = np.clip(ch, 0, 255).astype(np.uint8)
    textured = Image.fromarray(arr, mode="RGBA")

    # Outer soft white paper backing border
    alpha_img = textured.split()[3]
    dilated = alpha_img.filter(ImageFilter.MaxFilter(outline_px * 2 + 1))
    backing = Image.new("RGBA", fg.size, WHITE_BORDER)
    backing.putalpha(dilated)

    # Dark craft ink rim between paper border and artwork
    ink_dilated = alpha_img.filter(ImageFilter.MaxFilter(5))
    ink_layer = Image.new("RGBA", fg.size, INK)
    ink_layer.putalpha(ink_dilated)

    out = Image.alpha_composite(backing, ink_layer)
    out = Image.alpha_composite(out, textured)
    return out


# ---------------------------------------------------------------------------
# 16 Procedural Sticker Illustrations (512x512 canvas each, drawn at 2x or clean vector)
# ---------------------------------------------------------------------------

def draw_floor() -> Image.Image:
    img, d = _new_cell()
    # Isometric warm oak checkered floor plank diamond/parallelogram
    poly = [(48, 280), (256, 175), (464, 280), (256, 395)]
    d.polygon(poly, fill=(224, 186, 140, 255))
    # Wood plank lines
    for t in range(-5, 6):
        dx = t * 24
        d.line([(256 + dx - 110, 280 + dx * 0.5 - 50), (256 + dx + 110, 280 + dx * 0.5 + 50)],
               fill=(188, 145, 98, 200), width=4)
    # Cozy woven rug inset
    rug = [(150, 285), (256, 232), (362, 285), (256, 342)]
    d.polygon(rug, fill=(214, 122, 102, 255))
    d.polygon([(172, 285), (256, 244), (340, 285), (256, 328)], fill=(242, 219, 186, 255))
    return _add_diecut_outline(img, 8)


def draw_wall() -> Image.Image:
    img, d = _new_cell()
    d.rounded_rectangle([54, 70, 458, 430], radius=22, fill=(244, 231, 206, 255))
    # Wainscoting lower wood paneling
    d.rounded_rectangle([54, 280, 458, 430], radius=16, fill=(196, 144, 100, 255))
    for x in range(78, 445, 42):
        d.rectangle([x, 298, x + 26, 412], fill=(176, 124, 82, 255))
    # Subtle vertical wallpaper stripes
    for x in range(74, 445, 36):
        d.line([(x, 82), (x, 276)], fill=(232, 214, 184, 255), width=6)
    d.rectangle([54, 274, 458, 286], fill=(154, 106, 68, 255))
    return _add_diecut_outline(img, 8)


def draw_window() -> Image.Image:
    img, d = _new_cell()
    # Arched cafe window with warm afternoon sunbeams
    d.rounded_rectangle([108, 150, 404, 430], radius=12, fill=(134, 88, 56, 255))
    d.chord([108, 54, 404, 250], 180, 360, fill=(134, 88, 56, 255))
    # Glass panes
    d.rounded_rectangle([130, 165, 382, 408], radius=8, fill=(172, 216, 232, 255))
    d.chord([130, 74, 382, 250], 180, 360, fill=(172, 216, 232, 255))
    # Warm sun glare diagonal bands
    d.polygon([(155, 130), (225, 100), (350, 390), (275, 405)], fill=(255, 246, 208, 145))
    d.polygon([(250, 105), (295, 115), (378, 300), (345, 325)], fill=(255, 248, 220, 125))
    # Mullions
    d.rectangle([250, 74, 262, 408], fill=(134, 88, 56, 255))
    d.rectangle([130, 268, 382, 280], fill=(134, 88, 56, 255))
    # Sill
    d.rounded_rectangle([90, 412, 422, 444], radius=8, fill=(166, 114, 74, 255))
    return _add_diecut_outline(img, 8)


def draw_poster() -> Image.Image:
    img, d = _new_cell()
    d.rounded_rectangle([118, 86, 394, 420], radius=14, fill=(140, 92, 58, 255))
    d.rounded_rectangle([138, 106, 374, 400], radius=6, fill=(249, 240, 218, 255))
    # Coffee cup emblem inside poster
    d.ellipse([186, 150, 326, 290], fill=(224, 156, 106, 255))
    d.rounded_rectangle([206, 195, 306, 262], radius=16, fill=(255, 252, 246, 255))
    d.arc([296, 204, 324, 246], -90, 90, fill=(255, 252, 246, 255), width=8)
    # Poster caption bars
    d.rounded_rectangle([176, 316, 336, 336], radius=6, fill=(96, 68, 52, 255))
    d.rounded_rectangle([204, 352, 308, 368], radius=5, fill=(192, 112, 82, 255))
    return _add_diecut_outline(img, 8)


def draw_shelf() -> Image.Image:
    img, d = _new_cell()
    # Wooden shelf board & brackets
    d.rounded_rectangle([68, 290, 444, 328], radius=8, fill=(178, 120, 76, 255))
    d.polygon([(108, 328), (138, 328), (108, 378)], fill=(120, 78, 48, 255))
    d.polygon([(404, 328), (374, 328), (404, 378)], fill=(120, 78, 48, 255))
    # Jars and coffee canisters on shelf
    d.rounded_rectangle([104, 178, 176, 290], radius=12, fill=(118, 178, 168, 255))
    d.rounded_rectangle([100, 162, 180, 184], radius=6, fill=(214, 168, 108, 255))
    d.rounded_rectangle([196, 198, 262, 290], radius=12, fill=(230, 158, 104, 255))
    d.rounded_rectangle([192, 182, 266, 202], radius=6, fill=(138, 92, 58, 255))
    # Stacked small mugs
    d.rounded_rectangle([288, 232, 344, 290], radius=10, fill=(246, 238, 224, 255))
    d.rounded_rectangle([354, 212, 412, 290], radius=10, fill=(214, 114, 96, 255))
    return _add_diecut_outline(img, 8)


def draw_wall_lamp() -> Image.Image:
    img, d = _new_cell()
    # Soft warm ambient halo
    d.ellipse([142, 186, 370, 414], fill=(255, 228, 146, 120))
    # Brass mount & curved arm
    d.ellipse([224, 92, 288, 156], fill=(212, 166, 86, 255))
    d.line([(256, 124), (256, 200)], fill=(184, 136, 62, 255), width=14)
    # Pleated warm shade
    d.polygon([(176, 276), (212, 186), (300, 186), (336, 276)], fill=(252, 214, 128, 255))
    # Glowing bulb
    d.ellipse([230, 262, 282, 310], fill=(255, 248, 204, 255))
    return _add_diecut_outline(img, 8)


def draw_counter() -> Image.Image:
    img, d = _new_cell()
    # Walnut cafe counter with cream tile front
    d.rounded_rectangle([54, 178, 458, 418], radius=14, fill=(144, 94, 58, 255))
    # Front tile inset
    d.rounded_rectangle([78, 224, 434, 396], radius=8, fill=(242, 232, 212, 255))
    for x in range(114, 430, 44):
        d.line([(x, 224), (x, 396)], fill=(208, 192, 168, 255), width=3)
    for y in range(268, 396, 44):
        d.line([(78, y), (434, y)], fill=(208, 192, 168, 255), width=3)
    # Thick oak countertop slab
    d.rounded_rectangle([42, 154, 470, 198], radius=12, fill=(198, 142, 90, 255))
    return _add_diecut_outline(img, 8)


def draw_espresso_machine() -> Image.Image:
    img, d = _new_cell()
    # Retro sky-blue espresso machine
    d.rounded_rectangle([108, 124, 404, 386], radius=24, fill=(104, 166, 198, 255))
    # Chrome top tray & cup warmer
    d.rounded_rectangle([126, 98, 386, 138], radius=10, fill=(224, 230, 236, 255))
    # Recess bay
    d.rounded_rectangle([138, 224, 374, 360], radius=12, fill=(74, 92, 108, 255))
    # Drip tray
    d.rounded_rectangle([118, 356, 394, 396], radius=10, fill=(214, 220, 226, 255))
    # Pressure gauge + knobs
    d.ellipse([224, 146, 288, 210], fill=(252, 248, 238, 255))
    d.line([(256, 178), (274, 162)], fill=(208, 86, 72, 255), width=5)
    d.ellipse([150, 158, 186, 194], fill=(224, 176, 104, 255))
    d.ellipse([326, 158, 362, 194], fill=(224, 176, 104, 255))
    # Portafilter handle
    d.rounded_rectangle([226, 224, 286, 260], radius=8, fill=(204, 210, 216, 255))
    d.rounded_rectangle([282, 234, 362, 252], radius=8, fill=(112, 72, 46, 255))
    return _add_diecut_outline(img, 8)


def draw_barstool() -> Image.Image:
    img, d = _new_cell()
    # Wooden legs
    d.line([(194, 240), (156, 434)], fill=(154, 104, 66, 255), width=18)
    d.line([(318, 240), (356, 434)], fill=(154, 104, 66, 255), width=18)
    d.line([(256, 240), (256, 418)], fill=(124, 82, 50, 255), width=16)
    # Footrest ring
    d.rounded_rectangle([168, 344, 344, 364], radius=8, fill=(182, 134, 86, 255))
    # Velvet seat cushion
    d.rounded_rectangle([152, 192, 360, 246], radius=24, fill=(214, 128, 108, 255))
    d.rounded_rectangle([170, 176, 342, 206], radius=16, fill=(232, 152, 132, 255))
    return _add_diecut_outline(img, 8)


def draw_round_table() -> Image.Image:
    img, d = _new_cell()
    # Pedestal stand
    d.rectangle([240, 220, 272, 408], fill=(150, 100, 64, 255))
    d.ellipse([162, 384, 350, 434], fill=(134, 88, 56, 255))
    # Round oak tabletop
    d.ellipse([88, 146, 424, 248], fill=(182, 128, 82, 255))
    d.ellipse([96, 136, 416, 230], fill=(224, 174, 120, 255))
    return _add_diecut_outline(img, 8)


def draw_latte_cup() -> Image.Image:
    img, d = _new_cell()
    # Steam wisps
    d.arc([204, 86, 250, 164], 100, 280, fill=(246, 242, 234, 220), width=10)
    d.arc([262, 74, 308, 156], 100, 280, fill=(246, 242, 234, 220), width=10)
    # Saucer
    d.ellipse([112, 326, 400, 404], fill=(244, 238, 226, 255))
    # Handle
    d.arc([326, 212, 396, 298], -90, 90, fill=(244, 238, 226, 255), width=20)
    # Cup body
    d.chord([146, 166, 366, 366], 0, 180, fill=(248, 244, 234, 255))
    d.rectangle([146, 212, 366, 272], fill=(248, 244, 234, 255))
    # Latte surface + heart foam
    d.ellipse([146, 182, 366, 246], fill=(164, 104, 62, 255))
    d.ellipse([224, 196, 258, 228], fill=(252, 246, 236, 255))
    d.ellipse([254, 196, 288, 228], fill=(252, 246, 236, 255))
    d.polygon([(226, 214), (286, 214), (256, 242)], fill=(252, 246, 236, 255))
    return _add_diecut_outline(img, 8)


def draw_croissant_plate() -> Image.Image:
    img, d = _new_cell()
    # Ceramic rimmed plate
    d.ellipse([96, 218, 416, 390], fill=(244, 240, 230, 255))
    d.ellipse([126, 236, 386, 372], fill=(228, 234, 226, 255))
    # Golden croissant segments
    d.ellipse([144, 230, 244, 318], fill=(222, 152, 74, 255))
    d.ellipse([268, 230, 368, 318], fill=(222, 152, 74, 255))
    d.ellipse([180, 206, 332, 306], fill=(238, 174, 92, 255))
    d.ellipse([214, 194, 298, 294], fill=(246, 192, 112, 255))
    return _add_diecut_outline(img, 8)


def draw_kettle() -> Image.Image:
    img, d = _new_cell()
    # Gooseneck copper pour-over kettle
    # Spout
    d.line([(180, 312), (108, 208), (132, 186)], fill=(208, 126, 78, 255), width=20)
    # Handle
    d.arc([314, 196, 404, 332], -90, 90, fill=(92, 62, 46, 255), width=18)
    # Kettle body
    d.polygon([(168, 356), (196, 196), (316, 196), (344, 356)], fill=(216, 134, 84, 255))
    # Lid + knob
    d.ellipse([194, 176, 318, 216], fill=(234, 158, 108, 255))
    d.ellipse([240, 148, 272, 182], fill=(92, 62, 46, 255))
    return _add_diecut_outline(img, 8)


def draw_cat_barista() -> Image.Image:
    img, d = _new_cell()
    # Tail
    d.arc([302, 274, 412, 386], -40, 140, fill=(236, 156, 82, 255), width=26)
    # Body + cream apron
    d.ellipse([166, 236, 346, 418], fill=(236, 156, 82, 255))
    d.rounded_rectangle([198, 276, 314, 406], radius=16, fill=(104, 156, 136, 255))
    d.rounded_rectangle([224, 312, 288, 356], radius=8, fill=(248, 242, 230, 255))
    # Head + ears
    d.polygon([(174, 174), (194, 96), (234, 146)], fill=(236, 156, 82, 255))
    d.polygon([(338, 174), (318, 96), (278, 146)], fill=(236, 156, 82, 255))
    d.ellipse([168, 132, 344, 272], fill=(244, 170, 96, 255))
    # Eyes, nose, blush
    d.ellipse([210, 188, 226, 206], fill=INK)
    d.ellipse([286, 188, 302, 206], fill=INK)
    d.ellipse([192, 208, 214, 224], fill=(242, 138, 132, 255))
    d.ellipse([298, 208, 320, 224], fill=(242, 138, 132, 255))
    d.polygon([(248, 204), (264, 204), (256, 214)], fill=(224, 108, 108, 255))
    return _add_diecut_outline(img, 8)


def draw_monstera() -> Image.Image:
    img, d = _new_cell()
    # Stems
    d.line([(256, 290), (188, 180)], fill=(78, 138, 88, 255), width=12)
    d.line([(256, 290), (260, 142)], fill=(78, 138, 88, 255), width=12)
    d.line([(256, 290), (336, 192)], fill=(78, 138, 88, 255), width=12)
    # Monstera leaves
    d.ellipse([116, 120, 240, 236], fill=(92, 166, 102, 255))
    d.ellipse([204, 82, 324, 206], fill=(108, 184, 116, 255))
    d.ellipse([282, 136, 396, 248], fill=(82, 152, 92, 255))
    # Ceramic pot
    d.polygon([(188, 296), (324, 296), (302, 418), (210, 418)], fill=(214, 130, 96, 255))
    d.rounded_rectangle([176, 276, 336, 308], radius=10, fill=(228, 148, 114, 255))
    return _add_diecut_outline(img, 8)


def draw_menu_board() -> Image.Image:
    img, d = _new_cell()
    # A-frame chalkboard stand
    d.polygon([(136, 418), (186, 114), (326, 114), (376, 418)], fill=(156, 106, 68, 255))
    d.polygon([(164, 370), (200, 138), (312, 138), (348, 370)], fill=(58, 72, 68, 255))
    # Chalk art lines
    d.rounded_rectangle([212, 168, 300, 186], radius=4, fill=(246, 234, 186, 255))
    d.rounded_rectangle([204, 210, 308, 224], radius=4, fill=(244, 242, 234, 220))
    d.rounded_rectangle([212, 242, 300, 256], radius=4, fill=(244, 242, 234, 220))
    d.rounded_rectangle([218, 274, 294, 288], radius=4, fill=(242, 182, 146, 230))
    return _add_diecut_outline(img, 8)


STICKER_SPECS: List[dict] = [
    {"id": 1, "name": "暖木格子地板", "layer_id": 0, "render_order": 0, "cx": 600, "cy": 725, "scale": 1.95, "rot": 0.0, "sfx": MaterialSFX.WOOD, "anim": IdleAnim.NONE, "draw": draw_floor},
    {"id": 2, "name": "焦糖木纹墙板", "layer_id": 0, "render_order": 1, "cx": 600, "cy": 355, "scale": 1.85, "rot": 0.0, "sfx": MaterialSFX.WOOD, "anim": IdleAnim.NONE, "draw": draw_wall},
    {"id": 3, "name": "复古拱形格子窗", "layer_id": 0, "render_order": 2, "cx": 420, "cy": 295, "scale": 0.72, "rot": -1.0, "sfx": MaterialSFX.GLASS, "anim": IdleAnim.NONE, "draw": draw_window},
    {"id": 4, "name": "手绘咖啡风味挂画", "layer_id": 1, "render_order": 3, "cx": 760, "cy": 250, "scale": 0.44, "rot": 1.5, "sfx": MaterialSFX.PAPER, "anim": IdleAnim.NONE, "draw": draw_poster},
    {"id": 5, "name": "橡木壁挂咖啡架", "layer_id": 1, "render_order": 4, "cx": 785, "cy": 410, "scale": 0.62, "rot": 0.0, "sfx": MaterialSFX.WOOD, "anim": IdleAnim.NONE, "draw": draw_shelf},
    {"id": 6, "name": "暖光黄铜壁灯", "layer_id": 1, "render_order": 5, "cx": 255, "cy": 270, "scale": 0.48, "rot": 0.0, "sfx": MaterialSFX.GLASS, "anim": IdleAnim.WARM_GLOW, "draw": draw_wall_lamp},
    {"id": 7, "name": "胡桃木吧台柜", "layer_id": 2, "render_order": 6, "cx": 520, "cy": 585, "scale": 1.05, "rot": 0.0, "sfx": MaterialSFX.WOOD, "anim": IdleAnim.NONE, "draw": draw_counter},
    {"id": 8, "name": "复古蓝意式咖啡机", "layer_id": 2, "render_order": 7, "cx": 425, "cy": 445, "scale": 0.48, "rot": 0.0, "sfx": MaterialSFX.METAL, "anim": IdleAnim.NONE, "draw": draw_espresso_machine},
    {"id": 9, "name": "丝绒高脚吧台凳", "layer_id": 2, "render_order": 8, "cx": 335, "cy": 670, "scale": 0.46, "rot": -2.0, "sfx": MaterialSFX.FABRIC, "anim": IdleAnim.NONE, "draw": draw_barstool},
    {"id": 10, "name": "原木手冲小圆桌", "layer_id": 2, "render_order": 9, "cx": 845, "cy": 645, "scale": 0.66, "rot": 0.0, "sfx": MaterialSFX.WOOD, "anim": IdleAnim.NONE, "draw": draw_round_table},
    {"id": 11, "name": "拉花陶瓷拿铁杯", "layer_id": 3, "render_order": 10, "cx": 805, "cy": 560, "scale": 0.25, "rot": 0.0, "sfx": MaterialSFX.CERAMIC, "anim": IdleAnim.STEAM_RISE, "draw": draw_latte_cup},
    {"id": 12, "name": "焦糖可颂瓷盘", "layer_id": 3, "render_order": 11, "cx": 900, "cy": 585, "scale": 0.26, "rot": 3.0, "sfx": MaterialSFX.CERAMIC, "anim": IdleAnim.NONE, "draw": draw_croissant_plate},
    {"id": 13, "name": "铜质手冲细口壶", "layer_id": 3, "render_order": 12, "cx": 605, "cy": 470, "scale": 0.30, "rot": -2.0, "sfx": MaterialSFX.METAL, "anim": IdleAnim.NONE, "draw": draw_kettle},
    {"id": 14, "name": "围裙橘猫咖啡师", "layer_id": 3, "render_order": 13, "cx": 640, "cy": 610, "scale": 0.48, "rot": 1.0, "sfx": MaterialSFX.PET_CUTE, "anim": IdleAnim.BOB_SOFT, "draw": draw_cat_barista},
    {"id": 15, "name": "龟背竹陶瓷花盆", "layer_id": 4, "render_order": 14, "cx": 195, "cy": 660, "scale": 0.56, "rot": -1.5, "sfx": MaterialSFX.PLANT, "anim": IdleAnim.SWAY_GENTLE, "draw": draw_monstera},
    {"id": 16, "name": "今日特调黑板立牌", "layer_id": 4, "render_order": 15, "cx": 995, "cy": 690, "scale": 0.50, "rot": 2.5, "sfx": MaterialSFX.WOOD, "anim": IdleAnim.NONE, "draw": draw_menu_board},
]

LAYERS: List[LayerMeta] = [
    LayerMeta(layer_id=0, name="底景 · 暖木墙面与格子地板", highlight_hex="#E8A87C", z_base=0.0),
    LayerMeta(layer_id=1, name="贴墙 · 挂画与黄铜壁灯", highlight_hex="#7FB3D5", z_base=1.0),
    LayerMeta(layer_id=2, name="中景 · 吧台与咖啡机", highlight_hex="#FFE066", z_base=2.0),
    LayerMeta(layer_id=3, name="器物 · 甜点与橘猫店长", highlight_hex="#F4A261", z_base=3.0),
    LayerMeta(layer_id=4, name="前景 · 龟背竹与特调立牌", highlight_hex="#8FD19E", z_base=4.0),
]


def _compute_cell_sdf(alpha_512: np.ndarray) -> np.ndarray:
    """Compute signed Euclidean distance at full 512x512 color-atlas resolution,
    normalize smoothly with zero-contour at 0.5, then linearly downsample to
    256x256 before uint8 quantization so the 0.5 SDF contour tracks the full-res
    color alpha contour cleanly.
    """
    inside = (alpha_512 >= 128).astype(np.uint8) * 255
    outside = (alpha_512 < 128).astype(np.uint8) * 255

    dist_in = cv2.distanceTransform(inside, cv2.DIST_L2, 5)
    dist_out = cv2.distanceTransform(outside, cv2.DIST_L2, 5)

    # Shift by 0.5 px so the mid-edge between inside/outside pixels sits at 0.0
    signed_dist = np.where(inside > 0, dist_in - 0.5, -(dist_out - 0.5))
    max_dist = SDF_SPREAD_PX * (CELL_SIZE / SDF_CELL)
    sdf_norm_full = (0.5 + np.clip(signed_dist / max_dist, -1.0, 1.0) * 0.5).astype(np.float32)

    sdf_norm_low = cv2.resize(sdf_norm_full, (SDF_CELL, SDF_CELL), interpolation=cv2.INTER_LINEAR)
    sdf_u8 = np.clip(np.round(sdf_norm_low * 255.0), 0, 255).astype(np.uint8)
    return sdf_u8


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    color_atlas = Image.new("RGBA", (ATLAS_SIZE, ATLAS_SIZE), (0, 0, 0, 0))
    sdf_atlas = np.zeros((SDF_SIZE, SDF_SIZE), dtype=np.uint8)

    sticker_nodes: List[StickerNode] = []

    for idx, spec in enumerate(STICKER_SPECS):
        row = idx // GRID_COLS
        col = idx % GRID_COLS
        cell_x = col * CELL_SIZE
        cell_y = row * CELL_SIZE

        cell_img = spec["draw"]()
        color_atlas.paste(cell_img, (cell_x, cell_y))

        alpha_512 = np.array(cell_img)[:, :, 3]
        cell_sdf = _compute_cell_sdf(alpha_512)
        sdf_x = col * SDF_CELL
        sdf_y = row * SDF_CELL
        sdf_atlas[sdf_y : sdf_y + SDF_CELL, sdf_x : sdf_x + SDF_CELL] = cell_sdf

        # Tighter pixel bbox metadata while UV rect maps to the padded 512x512 cell
        sticker_nodes.append(
            StickerNode(
                id=spec["id"],
                name=spec["name"],
                layer_id=spec["layer_id"],
                render_order=spec["render_order"],
                atlas_rect=AtlasRect(
                    atlas_index=0,
                    u=cell_x / ATLAS_SIZE,
                    v=cell_y / ATLAS_SIZE,
                    w=CELL_SIZE / ATLAS_SIZE,
                    h=CELL_SIZE / ATLAS_SIZE,
                    pixel_w=CELL_SIZE,
                    pixel_h=CELL_SIZE,
                ),
                transform=Transform2D(
                    cx=float(spec["cx"]),
                    cy=float(spec["cy"]),
                    scale=float(spec["scale"]),
                    rotation_deg=float(spec["rot"]),
                ),
                material_sfx=spec["sfx"],
                idle_anim=spec["anim"],
                confidence=0.98,
                needs_review=False,
                source_type="cutout",
            )
        )

    webp_path = OUT_DIR / "color_atlas_0.webp"
    png_path = OUT_DIR / "color_atlas_0.png"
    sdf_path = OUT_DIR / "sdf_atlas_0.png"
    manifest_path = OUT_DIR / "manifest.json"

    color_atlas.save(webp_path, format="WEBP", quality=92, method=4)
    color_atlas.save(png_path, format="PNG", optimize=True)
    cv2.imwrite(str(sdf_path), sdf_atlas)

    manifest = SceneManifest(
        scene_id="mock-afternoon-coffee",
        share_code="coffee01",
        title="午后咖啡角 · Afternoon Coffee Corner",
        canvas_w=CANVAS_W,
        canvas_h=CANVAS_H,
        color_atlas_urls=["/mock/color_atlas_0.webp"],
        sdf_atlas_urls=["/mock/sdf_atlas_0.png"],
        layers=LAYERS,
        stickers=sticker_nodes,
        revision=1,
    )
    manifest_path.write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(
        f"Generated mock bundle -> {OUT_DIR}\n"
        f"  manifest: {manifest_path.stat().st_size / 1024:.1f} KB ({len(sticker_nodes)} stickers, {len(LAYERS)} layers)\n"
        f"  color_atlas_0.webp: {webp_path.stat().st_size / 1024:.1f} KB ({ATLAS_SIZE}x{ATLAS_SIZE})\n"
        f"  color_atlas_0.png:  {png_path.stat().st_size / 1024:.1f} KB ({ATLAS_SIZE}x{ATLAS_SIZE})\n"
        f"  sdf_atlas_0.png:    {sdf_path.stat().st_size / 1024:.1f} KB ({SDF_SIZE}x{SDF_SIZE}, "
        f"min={int(sdf_atlas.min())}, max={int(sdf_atlas.max())}, contour_band_px={int(((sdf_atlas >= 120) & (sdf_atlas <= 136)).sum())})"
    )


if __name__ == "__main__":
    main()
