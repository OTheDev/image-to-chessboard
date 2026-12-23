from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from imagetochessboard.assets import BOARDS, PIECE_SETS, load_board, load_piece
from imagetochessboard.labels import BLACK_KING, CLASSES, EMPTY, WHITE_KING

Color = tuple[int, int, int]

COMMON_COLORS: tuple[tuple[Color, Color], ...] = (
    ((240, 217, 181), (181, 136, 99)),
    ((235, 236, 208), (115, 149, 82)),
    ((222, 227, 230), (140, 162, 173)),
    ((234, 233, 210), (75, 115, 153)),
    ((255, 255, 221), (134, 166, 102)),
    ((220, 220, 220), (171, 171, 171)),
    ((236, 236, 236), (193, 193, 142)),
)
FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Trebuchet MS.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Verdana.ttf",
    "/System/Library/Fonts/Supplemental/Georgia.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)


@lru_cache(maxsize=1)
def available_fonts() -> tuple[str | None, ...]:
    return (None, *(path for path in FONT_CANDIDATES if Path(path).exists()))


@lru_cache(maxsize=512)
def font(
    path: str | None, size: int
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return (
        ImageFont.truetype(path, size)
        if path
        else ImageFont.load_default(size)
    )


@lru_cache(maxsize=4096)
def _sprite(
    piece_set: str, symbol: str, size: int
) -> tuple[np.ndarray, np.ndarray]:
    rgba = load_piece(piece_set, symbol).astype(np.float32) / 255
    premultiplied = np.dstack([rgba[..., :3] * rgba[..., 3:], rgba[..., 3]])
    how = cv2.INTER_AREA if size < rgba.shape[0] else cv2.INTER_LINEAR
    resized = cv2.resize(premultiplied, (size, size), interpolation=how)
    return resized[..., :3] * 255, resized[..., 3:]


def _restroke(
    rgb: np.ndarray, alpha: np.ndarray, white: bool, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    size = rgb.shape[0]
    ink = np.full(
        3,
        rng.uniform(0, 50) if white else rng.uniform(200, 255),
        dtype=np.float32,
    )
    line = max(1.0, size * rng.uniform(0.012, 0.035))
    solid = (alpha[..., 0] > 0.5).astype(np.uint8)
    solid[[0, -1]] = solid[:, [0, -1]] = 0
    if rng.random() < 0.5:
        depth = cv2.distanceTransform(solid, cv2.DIST_L2, 5)[..., None]
        stroke = size * rng.uniform(0.09, 0.14)
        tone = rng.uniform(225, 255) if white else rng.uniform(0, 60)
        rgb = np.repeat(alpha * np.float32(tone), 3, axis=2)
        keep = np.clip(stroke + 0.5 - depth, 0, 1)
        if white or rng.random() < 0.3:
            inner = np.clip(depth - (stroke - line) + 0.5, 0, 1)
            edge = np.maximum(inner, np.clip(line + 0.5 - depth, 0, 1))
            rgb = rgb * (1 - edge) + ink * alpha * edge
        return rgb * keep, alpha * keep
    outside = cv2.distanceTransform(1 - solid, cv2.DIST_L2, 5)[..., None]
    halo = np.clip(line + 0.5 - outside, 0, 1)
    return rgb + ink * halo * (1 - alpha), alpha + halo * (1 - alpha)


def _distort(
    rgb: np.ndarray, alpha: np.ndarray, symbol: str, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    size = rgb.shape[0]
    shape_rng = np.random.default_rng((seed, ord(symbol.upper())))
    linear = np.eye(2) + shape_rng.uniform(-0.09, 0.09, (2, 2))
    bend = shape_rng.normal(0, 0.03, (4, 4, 2)).astype(np.float32)
    axis = (np.arange(size, dtype=np.float32) + 0.5) / size - 0.5
    points = np.stack(np.meshgrid(axis, axis), -1) @ linear.astype(np.float32)
    points += cv2.resize(bend, (size, size), interpolation=cv2.INTER_CUBIC)
    source = ((points + 0.5) * size - 0.5).astype(np.float32)
    sprite = cv2.remap(np.dstack([rgb, alpha]), source, None, cv2.INTER_LINEAR)
    rgb, alpha = sprite[..., :3], sprite[..., 3:]
    if shape_rng.random() < 0.1:
        rgb, alpha = _restroke(rgb, alpha, symbol.isupper(), shape_rng)
    color_rng = np.random.default_rng((seed, symbol.isupper()))
    if symbol.isupper():
        return rgb * color_rng.uniform(0.82, 1, 3).astype(np.float32), alpha
    lift = color_rng.uniform(0, 0.28) * color_rng.uniform(0.7, 1, 3).astype(
        np.float32
    )
    return rgb * (1 - lift) + 255 * alpha * lift, alpha


@dataclass(frozen=True)
class BoardStyle:
    piece_set: str
    texture: str | None
    light: Color
    dark: Color
    piece_scale: float
    shadow: float
    coordinates: str
    ranks_right: bool
    files_left: bool
    label_scale: float
    label_capitals: bool
    label_inset: float
    font: str | None
    highlight: Color
    highlight_alpha: float
    artwork_seed: int | None = None


def as_color(values: np.ndarray) -> Color:
    red, green, blue = (int(value) for value in values)
    return red, green, blue


def _random_colors(rng: np.random.Generator) -> tuple[Color, Color]:
    hue = rng.integers(0, 180)
    light = (hue, rng.integers(0, 90), rng.integers(200, 256))
    dark = (
        (hue + rng.integers(-12, 13)) % 180,
        rng.integers(20, 170),
        rng.integers(80, 185),
    )
    rgb = cv2.cvtColor(
        np.array([[light, dark]], dtype=np.uint8), cv2.COLOR_HSV2RGB
    )[0]
    return as_color(rgb[0]), as_color(rgb[1])


def sample_style(
    rng: np.random.Generator, split: str, augment: bool = False
) -> BoardStyle:
    sets, boards = PIECE_SETS[split], BOARDS[split]
    if rng.random() < 0.5:
        light, dark = COMMON_COLORS[rng.integers(len(COMMON_COLORS))]
    else:
        light, dark = _random_colors(rng)
    fonts = available_fonts()
    highlights = (
        (155, 199, 0),
        (255, 255, 51),
        (20, 85, 200),
        (255, 170, 0),
        (80, 200, 220),
    )
    return BoardStyle(
        piece_set=sets[rng.integers(len(sets))],
        texture=boards[rng.integers(len(boards))]
        if rng.random() < 0.4
        else None,
        light=light,
        dark=dark,
        piece_scale=float(rng.uniform(0.82, 1.0)),
        shadow=float(rng.uniform(0.2, 0.6)) if rng.random() < 0.2 else 0.0,
        coordinates=str(
            rng.choice(["inside", "outside", "none"], p=[0.55, 0.25, 0.2])
        ),
        ranks_right=bool(rng.random() < 0.4),
        files_left=bool(rng.random() < 0.4),
        label_scale=float(rng.uniform(0.07, 0.27)),
        label_inset=float(rng.uniform(0, 0.25)) if rng.random() < 0.3 else 0.0,
        label_capitals=bool(rng.random() < 0.2),
        artwork_seed=int(rng.integers(2**31))
        if augment and rng.random() < 0.6
        else None,
        font=fonts[rng.integers(len(fonts))],
        highlight=highlights[rng.integers(len(highlights))],
        highlight_alpha=float(rng.uniform(0.25, 0.65)),
    )


def _tint(
    canvas: np.ndarray,
    row: int,
    col: int,
    sq: int,
    color: Color,
    alpha: float | np.ndarray,
) -> None:
    cell = canvas[row * sq : (row + 1) * sq, col * sq : (col + 1) * sq]
    cell += (np.array(color, dtype=np.float32) - cell) * alpha


def _paste(
    canvas: np.ndarray, top: int, left: int, rgb: np.ndarray, alpha: np.ndarray
) -> None:
    size, height, width = rgb.shape[0], *canvas.shape[:2]
    y0, x0 = max(top, 0), max(left, 0)
    y1, x1 = min(top + size, height), min(left + size, width)
    window = np.s_[y0 - top : y1 - top, x0 - left : x1 - left]
    region = canvas[y0:y1, x0:x1]
    region *= 1 - alpha[window]
    region += rgb[window]


def _squares(style: BoardStyle, sq: int) -> np.ndarray:
    side = 8 * sq
    if style.texture:
        texture = cv2.resize(
            load_board(style.texture),
            (side, side),
            interpolation=cv2.INTER_AREA,
        )
        return texture.astype(np.float32)
    parity = np.add.outer(np.arange(8), np.arange(8)) % 2
    colors = np.array([style.light, style.dark], dtype=np.float32)[parity]
    board = np.repeat(np.repeat(colors, sq, axis=0), sq, axis=1)
    if style.artwork_seed is not None:
        rng = np.random.default_rng((style.artwork_seed, 2))
        if rng.random() < 0.08:
            row, col = np.mgrid[0:side, 0:side]
            period = max(3, sq * rng.uniform(0.07, 0.2))
            lines = ((row + col) % period) < period * rng.uniform(0.2, 0.5)
            dark = np.kron(parity, np.ones((sq, sq), dtype=np.int64)) > 0
            board[:] = rng.uniform(225, 255)
            board[dark & lines] = rng.uniform(0, 110)
    return board


def _draw_markers(
    canvas: np.ndarray,
    grid: np.ndarray,
    sq: int,
    style: BoardStyle,
    rng: np.random.Generator,
) -> np.ndarray:
    last_move = np.zeros((8, 8), dtype=bool)
    occupied, empty = np.argwhere(grid != EMPTY), np.argwhere(grid == EMPTY)
    if rng.random() < 0.6:
        for row, col in (
            empty[rng.integers(len(empty))],
            occupied[rng.integers(len(occupied))],
        ):
            _tint(canvas, row, col, sq, style.highlight, style.highlight_alpha)
            last_move[row, col] = True
    axis = (np.arange(sq) + 0.5) / sq - 0.5
    radius = np.hypot(*np.meshgrid(axis, axis))[..., None].astype(np.float32)
    if rng.random() < 0.1:
        king = WHITE_KING if rng.random() < 0.5 else BLACK_KING
        row, col = np.argwhere(grid == king)[0]
        _tint(
            canvas,
            row,
            col,
            sq,
            (235, 20, 10),
            np.clip(1.3 - 2.2 * radius, 0, 1),
        )
    if rng.random() < 0.15:
        color = (20, 85, 30) if rng.random() < 0.5 else (30, 30, 30)
        for row, col in rng.permutation(empty)[: rng.integers(1, 9)]:
            _tint(canvas, row, col, sq, color, 0.4 * (radius < 0.16))
        for row, col in rng.permutation(occupied)[: rng.integers(0, 3)]:
            _tint(
                canvas,
                row,
                col,
                sq,
                color,
                0.4 * ((radius > 0.42) & (radius < 0.5)),
            )
    return last_move


def label_texts(white_bottom: bool, style: BoardStyle) -> tuple[str, str]:
    files, ranks = (
        ("abcdefgh", "87654321") if white_bottom else ("hgfedcba", "12345678")
    )
    return (files.upper() if style.label_capitals else files), ranks


def _draw_coordinates(
    image: Image.Image, sq: int, style: BoardStyle, white_bottom: bool
) -> None:
    draw = ImageDraw.Draw(image)
    face = font(style.font, max(7, round(sq * style.label_scale)))
    files, ranks = label_texts(white_bottom, style)
    pad = max(1, sq // 25)
    inset = pad + round(sq * style.label_inset)
    for i in range(8):
        ink = style.light if i % 2 == 0 else style.dark
        if style.files_left:
            draw.text(
                (i * sq + inset, 8 * sq - pad),
                files[i],
                ink,
                face,
                anchor="ld",
            )
        else:
            draw.text(
                ((i + 1) * sq - inset, 8 * sq - pad),
                files[i],
                ink,
                face,
                anchor="rd",
            )
        ink = style.dark if i % 2 == 0 else style.light
        if style.ranks_right:
            ink = style.light if i % 2 == 0 else style.dark
            draw.text(
                (8 * sq - pad, i * sq + inset),
                ranks[i],
                ink,
                face,
                anchor="rt",
            )
        else:
            draw.text((pad, i * sq + inset), ranks[i], ink, face, anchor="lt")


def _draw_arrow(
    image: Image.Image, sq: int, rng: np.random.Generator
) -> Image.Image:
    start, end = rng.choice(64, 2, replace=False)
    a = np.array([start % 8 + 0.5, start // 8 + 0.5]) * sq
    b = np.array([end % 8 + 0.5, end // 8 + 0.5]) * sq
    along = (b - a) / np.linalg.norm(b - a)
    across = np.array([-along[1], along[0]])
    neck, half = b - along * sq * 0.4, sq * rng.uniform(0.06, 0.12)
    color = [(21, 120, 27), (255, 170, 0), (0, 48, 136), (200, 40, 40)][
        rng.integers(4)
    ]
    overlay = Image.new("RGBA", image.size)
    draw = ImageDraw.Draw(overlay)
    shape = [
        a + across * half,
        neck + across * half,
        neck + across * half * 2.6,
        b,
    ]
    shape += [
        neck - across * half * 2.6,
        neck - across * half,
        a - across * half,
    ]
    draw.polygon(
        [tuple(p) for p in shape], fill=(*color, int(rng.integers(110, 210)))
    )
    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


def render_board(
    grid: np.ndarray,
    white_bottom: bool,
    sq: int,
    style: BoardStyle,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    last_move = np.zeros((8, 8), dtype=bool)
    canvas = _squares(style, sq)
    if rng is not None:
        last_move = _draw_markers(canvas, grid, sq, style, rng)
    size = max(4, round(sq * style.piece_scale))
    inset = (sq - size) // 2
    sprites = {}
    for index in np.unique(grid[grid != EMPTY]):
        sprites[index] = _sprite(style.piece_set, CLASSES[index], size)
        if style.artwork_seed is not None:
            sprites[index] = _distort(
                *sprites[index], CLASSES[index], style.artwork_seed
            )
    for row, col in np.argwhere(grid != EMPTY):
        rgb, alpha = sprites[grid[row, col]]
        top, left = row * sq + inset, col * sq + inset
        if style.shadow:
            offset = max(1, sq // 20)
            _paste(
                canvas,
                top + offset,
                left + offset,
                rgb * 0,
                alpha * style.shadow,
            )
        _paste(canvas, top, left, rgb, alpha)
    image = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    if style.coordinates == "inside":
        _draw_coordinates(image, sq, style, white_bottom)
    if rng is not None and rng.random() < 0.2:
        for _ in range(rng.integers(1, 4)):
            image = _draw_arrow(image, sq, rng)
    return np.asarray(image), last_move
