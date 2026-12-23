from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw

from imagetochessboard.geometry import rect
from imagetochessboard.render.board import (
    BoardStyle,
    Color,
    as_color,
    font,
    label_texts,
    render_board,
)

CAPTURE_ZOOM = (0.6, 1.3)
CAPTURE_QUALITY = (35, 96)
LAYOUTS = {"desktop": (1.3, 1.9), "tablet": (0.72, 1.35), "phone": (0.45, 0.6)}
NAMES = (
    "magnus hikaru alireza judit anand polgar fabi ding wei_yi nona keres tal "
    "petros"
).split()
NEAR_NAMES = (
    "Blake Blanka WhiteKnight99 blackjack Walter_W whit3 Bishop Blitzer "
    "Whitney"
).split()
WORDS = (
    "Play Puzzles Learn Watch Community Tools News Analysis Share Resign Draw "
    "Rematch"
).split()
SANS = (
    "e4 e5 Nf3 Nc6 Bb5 a6 O-O Nxe4 d4 Qe2 exd5 Rfe1+ c5 Bg5 h6 Kh1 Qxd8 Rd1 "
    "f4 g6 Nd7"
).split()


def _theme(rng: np.random.Generator) -> tuple[Color, Color, Color]:
    base = (
        rng.integers(12, 60) if rng.random() < 0.6 else rng.integers(205, 256)
    )
    background = np.clip(base + rng.integers(-8, 9, 3), 0, 255)
    panel = np.clip(
        background + rng.integers(6, 24) * (1 if base < 128 else -1), 0, 255
    )
    text = 255 - background + rng.integers(-30, 1)
    return (
        as_color(np.clip(background, 0, 255)),
        as_color(np.clip(panel, 0, 255)),
        as_color(np.clip(text, 0, 255)),
    )


class _Page:
    def __init__(
        self,
        width: int,
        height: int,
        style: BoardStyle,
        rng: np.random.Generator,
    ):
        self.background, self.panel, self.ink = _theme(rng)
        self.image = Image.new("RGB", (width, height), self.background)
        self.draw = ImageDraw.Draw(self.image)
        self.rng, self.face = rng, style.font

    def text(
        self, x: float, y: float, text: str, size: float, anchor: str = "lm"
    ) -> None:
        self.draw.text(
            (x, y),
            text,
            self.ink,
            font(self.face, max(7, round(size))),
            anchor=anchor,
        )

    def nav_bar(self, height: int) -> None:
        self.draw.rectangle((0, 0, self.image.width, height), fill=self.panel)
        x = height * 0.5
        for word in self.rng.permutation(WORDS)[: self.rng.integers(3, 8)]:
            self.text(x, height / 2, word, height * 0.38)
            x += height * (0.8 + 0.22 * len(word))

    def player(
        self, x: float, y: float, width: float, height: float, name: str
    ) -> tuple[float, float]:
        rng, left = self.rng, x + height * 0.1
        if rng.random() < 0.5:
            shade = {"white": 235, "black": 60}.get(
                name.lower(), int(rng.integers(40, 230))
            )
            side = height * rng.uniform(0.7, 0.95)
            box = (
                left,
                y + (height - side) / 2,
                left + side,
                y + (height + side) / 2,
            )
            self.draw.rectangle(box, fill=(shade,) * 3)
            inner = (shade - 45 if shade > 128 else shade + 45,) * 3
            cx, cy = left + side / 2, box[1]
            self.draw.ellipse(
                (
                    cx - side / 5,
                    cy + side * 0.2,
                    cx + side / 5,
                    cy + side * 0.6,
                ),
                fill=inner,
            )
            self.draw.rectangle(
                (cx - side / 3, cy + side * 0.7, cx + side / 3, box[3]),
                fill=inner,
            )
            left += side + height * 0.15
        size, stacked = height * rng.uniform(0.28, 0.55), rng.random() < 0.4
        middle = y + height * (0.28 if stacked else 0.5)
        face = font(self.face, max(7, round(size)))
        self.text(left, middle, name, size)
        centre = (left + face.getlength(name) / 2, middle)
        right = left + face.getlength(name) + size * 0.6
        if rng.random() < 0.6:
            rating = str(rng.integers(400, 2900))
            rating = f"({rating})" if rng.random() < 0.5 else rating
            self.text(right, middle, rating, size)
            right += face.getlength(rating) + size * 0.6
        cx, cy = (left, y + height * 0.75) if stacked else (right, middle)
        r, tone = height * 0.09, (int(rng.integers(20, 240)),) * 3
        for _ in range(rng.integers(0, 14)):
            self.draw.ellipse((cx, cy - r, cx + 1.4 * r, cy + r), fill=tone)
            cx += r * (1.7 if rng.random() < 0.8 else 3)
        if rng.random() < 0.6:
            box = (
                x + width - height * 2.4,
                y + height * 0.1,
                x + width,
                y + height * 0.9,
            )
            self.draw.rectangle(box, fill=self.panel)
            clock = f"{rng.integers(0, 60)}:{rng.integers(0, 60):02d}"
            self.text(
                box[2] - height * 0.2,
                y + height / 2,
                clock,
                height * 0.6,
                "rm",
            )
        return centre

    def side_panel(
        self, x0: float, y0: float, x1: float, y1: float, sq: int
    ) -> None:
        if x1 - x0 < 2 * sq or y1 - y0 < sq:
            return
        self.draw.rounded_rectangle((x0, y0, x1, y1), sq // 8, fill=self.panel)
        line, y = max(11, sq * 0.42), y0 + sq * 0.4
        for number in range(1, int(self.rng.integers(3, 30))):
            if y > y1 - line:
                break
            self.text(x0 + line * 0.5, y, f"{number}.", line * 0.6)
            for column in (0.25, 0.6):
                san = str(self.rng.choice(SANS))
                self.text(x0 + (x1 - x0) * column, y, san, line * 0.6)
            y += line

    def split_panel(
        self, x0: float, y0: float, x1: float, y1: float, sq: int
    ) -> None:
        if x1 - x0 < 0.6 * sq:
            return
        rng = self.rng
        dark, light = int(rng.integers(10, 90)), int(rng.integers(190, 256))
        header, body = (dark, light) if rng.random() < 0.6 else (light, dark)
        split = y0 + (y1 - y0) * rng.uniform(0.05, 0.6)
        self.draw.rectangle((x0, y0, x1, y1), fill=(body,) * 3)
        self.draw.rectangle((x0, y0, x1, split), fill=(header,) * 3)
        words = "  ".join(rng.permutation(WORDS)[:2])
        for y, shade in (((y0 + split) / 2, header), ((split + y1) / 2, body)):
            face = font(self.face, max(7, round(0.3 * sq)))
            ink = (235 if shade < 128 else 30,) * 3
            self.draw.text(((x0 + x1) / 2, y), words, ink, face, anchor="mm")

    def mini_board(self, x: float, y: float, side: int) -> None:
        parity = np.add.outer(np.arange(8), np.arange(8)) % 2
        colors = np.array([[225, 215, 195], [140, 120, 100]], dtype=np.uint8)[
            parity
        ]
        self.image.paste(
            Image.fromarray(colors).resize((side, side), 0), (int(x), int(y))
        )

    def eval_bar(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        white_bottom: bool,
    ) -> int:
        rng = self.rng
        share = (
            0.0
            if rng.random() < 0.12
            else float(np.clip(rng.normal(0.5, 0.25), 0.04, 0.96))
        )
        light = tuple(
            int(v) for v in rng.integers(215, 256) - rng.integers(0, 12, 3)
        )
        dark = tuple(
            int(v) for v in rng.integers(20, 105) + rng.integers(0, 10, 3)
        )
        above, below = (dark, light) if white_bottom else (light, dark)
        if share == 0:
            above = below = light if rng.random() < 0.5 else dark
        split = y + height * share
        self.draw.rectangle((x, y, x + width, y + height), fill=below)
        if share:
            self.draw.rectangle((x, y, x + width, split), fill=above)
        if rng.random() < 0.5:
            score = f"{rng.uniform(0, 9):.1f}"
            at_top = rng.random() < 0.5
            ink = 255 - sum(above if at_top else below) // 3
            self.draw.text(
                (x + width / 2, y + (0.02 if at_top else 0.98) * height),
                score,
                (ink,) * 3,
                font(self.face, max(7, round(width * 0.45))),
                anchor="mm",
            )
        if rng.random() < 0.3:
            for k in range(1, 8):
                line = (x, y + k * height / 8, x + width, y + k * height / 8)
                self.draw.line(line, fill=(128, 128, 128))
        return 0 if share == 0 else 1 if white_bottom else 2

    def outside_coordinates(
        self,
        x: float,
        y: float,
        sq: int,
        white_bottom: bool,
        style: BoardStyle,
    ) -> None:
        files, ranks = label_texts(white_bottom, style)
        ranks_x = x + (8.2 if style.ranks_right else -0.2) * sq
        for i in range(8):
            self.text(
                x + (i + 0.5) * sq,
                y + 8.22 * sq,
                files[i],
                sq * max(style.label_scale, 0.14),
                "mm",
            )
            self.text(
                ranks_x,
                y + (i + 0.5) * sq,
                ranks[i],
                sq * max(style.label_scale, 0.14),
                "mm",
            )


def _layout(
    rng: np.random.Generator, sq: int
) -> tuple[int, int, int, int, str]:
    side = 8 * sq
    kind = str(
        rng.choice(
            ["crop", "desktop", "tablet", "phone"], p=[0.25, 0.45, 0.15, 0.15]
        )
    )
    if kind == "crop":
        left, top, right, bottom = (
            rng.uniform(0, 0.12, 4) * side * (rng.random() < 0.8)
        ).astype(int)
        return side + left + right, side + top + bottom, left, top, kind
    low, high = LAYOUTS[kind]
    aspect = rng.uniform(low, high)
    height = side / rng.uniform(0.55, 0.92)
    width = height * aspect
    if width < side * 1.01:
        width = side * rng.uniform(1.0, 1.08)
        height = width / aspect
    width, height = int(width), int(height)
    x = int(
        (width - side) * (rng.uniform(0.1, 0.6) if kind == "desktop" else 0.5)
    )
    y = int((height - side) * rng.uniform(0.3, 0.7))
    return width, height, x, y, kind


def corner_glyphs(
    white_bottom: bool, ranks_column: int | None, files: bool
) -> np.ndarray:
    glyphs = np.zeros((2, 2, 2), dtype=np.int64)
    if ranks_column is not None:
        glyphs[:, ranks_column, 0] = (2, 1) if white_bottom else (1, 2)
    if files:
        glyphs[1, :, 1] = (1, 2) if white_bottom else (2, 1)
    return glyphs


@dataclass(frozen=True)
class Margins:
    labels: np.ndarray
    spots: np.ndarray


def _players(
    page: "_Page", x: int, y: int, sq: int, white_bottom: bool, below: float
) -> tuple[tuple[int, int], list[tuple[float, float]]]:
    rng = page.rng
    colours = ("Black", "White") if white_bottom else ("White", "Black")
    if named := rng.random() < 0.45:
        changes: list[Callable[[str], str]] = [str, str.upper, str.lower]
        change = changes[rng.choice(len(changes), p=[0.8, 0.1, 0.1])]
        names = [change(name) for name in colours]
    else:
        names = [
            str(rng.choice(NEAR_NAMES if rng.random() < 0.25 else NAMES))
            for _ in colours
        ]
    height = sq * rng.uniform(0.4, 0.75)
    gap = sq * rng.uniform(0.02, 0.2)
    spots = [
        page.player(x, y - gap - height, 8 * sq, height, names[0]),
        page.player(x, y + 8 * sq + max(gap, below), 8 * sq, height, names[1]),
    ]
    labels = ((2, 1) if white_bottom else (1, 2)) if named else (0, 0)
    return labels, spots


def render_page(
    grid: np.ndarray,
    white_bottom: bool,
    sq: int,
    style: BoardStyle,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Margins]:
    side = 8 * sq
    width, height, x, y, kind = _layout(rng, sq)
    page = _Page(width, height, style, rng)
    if kind != "crop":
        if y > 1.1 * sq:
            page.nav_bar(int(rng.uniform(0.4, 0.7) * sq))
        right = (x + side + 0.5 * sq, y, width - 0.3 * sq, y + side)
        page.side_panel(*right, sq)
        page.side_panel(
            0.3 * sq, y, x - 0.7 * sq, y + side * rng.uniform(0.3, 1), sq
        )
        if rng.random() < 0.3:
            gap = rng.uniform(0.05, 0.5) * sq
            page.split_panel(x + side + gap, y, width - 0.1 * sq, y + side, sq)
            page.split_panel(0.1 * sq, y, x - gap, y + side, sq)
        if rng.random() < 0.15 and right[2] - right[0] > 2.5 * sq:
            page.mini_board(
                right[0] + 0.2 * sq,
                y + 5 * sq,
                int(rng.uniform(1.5, 2.3) * sq),
            )
    outside = style.coordinates == "outside"
    labels, spots = np.zeros(4, dtype=np.int64), np.zeros((4, 2))
    if rng.random() < 0.4:
        bar, gap = rng.uniform(0.12, 0.3) * sq, rng.uniform(0.02, 0.2) * sq
        on_right = bool(rng.random() < 0.35)
        left = x + side + gap if on_right else x - gap - bar
        if (
            left > 0
            and left + bar < width
            and not (outside and style.ranks_right == on_right)
        ):
            labels[2 + on_right] = page.eval_bar(
                left, y, bar, side, white_bottom
            )
            spots[2 + on_right] = left + bar / 2, y + side / 2
    if rng.random() < (0.5 if kind == "crop" else 0.85):
        labels[:2], spots[:2] = _players(
            page, x, y, sq, white_bottom, 0.45 * sq * outside
        )
        labels[:2] *= (spots[:2, 1] > 0) & (spots[:2, 1] < height)
    else:
        for row in (
            y - rng.uniform(0.3, 1) * sq,
            y + (8 + rng.uniform(0.5, 1)) * sq,
        ):
            if rng.random() < 0.5:
                words = "   ".join(rng.permutation(WORDS)[:6])
                page.text(
                    x + rng.uniform(-1, 1) * sq,
                    row,
                    words,
                    rng.uniform(0.12, 0.3) * sq,
                )
    margins = Margins(labels, (spots - (x, y)) / sq)
    if style.coordinates == "outside":
        page.outside_coordinates(x, y, sq, white_bottom, style)

    canvas = np.array(page.image)
    board, last_move = render_board(grid, white_bottom, sq, style, rng)
    canvas[y : y + side, x : x + side] = board

    if style.coordinates == "outside":
        margin = width - x - side if style.ranks_right else x
        ranks, files = margin > 0.3 * sq, height - y - side > 0.36 * sq
    else:
        ranks = files = style.coordinates == "inside"
    ranks_column = int(style.ranks_right) if ranks else None
    glyphs = corner_glyphs(white_bottom, ranks_column, files)
    return canvas, rect(x, y, x + side, y + side), glyphs, last_move, margins


def screen_capture(
    image: np.ndarray, quad: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    if rng.random() < 0.5:
        image, quad = _zoomed(image, quad, rng.uniform(*CAPTURE_ZOOM))
    if rng.random() < 0.5:
        image = recompress(image, int(rng.integers(*CAPTURE_QUALITY)))
    return image, quad


def _zoomed(
    image: np.ndarray, quad: np.ndarray, zoom: float
) -> tuple[np.ndarray, np.ndarray]:
    resized = cv2.resize(
        image,
        None,
        fx=zoom,
        fy=zoom,
        interpolation=cv2.INTER_AREA if zoom < 1 else cv2.INTER_LINEAR,
    )
    growth = np.divide(resized.shape[1::-1], image.shape[1::-1])
    return resized, quad * growth


def recompress(image: np.ndarray, quality: int) -> np.ndarray:
    _, data = cv2.imencode(
        ".jpg", image[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    decoded = cv2.imdecode(data, cv2.IMREAD_COLOR)
    assert decoded is not None
    return decoded[..., ::-1]
