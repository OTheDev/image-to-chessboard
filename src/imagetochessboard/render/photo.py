from functools import cache

import cv2
import numpy as np

from imagetochessboard.geometry import (
    camera_homography,
    is_convex,
    project,
    rect,
    square_size,
)
from imagetochessboard.render.page import recompress

_GAMMA_LUT = ((np.arange(256) / 255) ** 2.2).astype(np.float32)
_TONE_LUT = (255 * np.linspace(0, 1, 4096) ** (1 / 2.2)).astype(np.uint8)
MAX_LONG_SIDE = 820
MIN_SQUARE_PX = 22
ASPECTS = (4 / 3, 3 / 4, 16 / 9, 9 / 16, 1.0)
MIN_VISIBLE_MARGIN = 0.01


def _add_bezel(
    screen: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, int]:
    height, width = screen.shape[:2]
    pad = int(rng.uniform(0.01, 0.05) * max(height, width))
    shade = (
        int(rng.integers(5, 45))
        if rng.random() < 0.8
        else int(rng.integers(140, 215))
    )
    framed = cv2.copyMakeBorder(
        screen,
        pad,
        pad,
        pad,
        pad,
        cv2.BORDER_CONSTANT,
        value=(shade, shade, shade),
    )
    return framed, pad


def _pose(
    size: tuple[int, int],
    board: np.ndarray,
    out: tuple[int, int],
    rng: np.random.Generator,
) -> np.ndarray:
    width, height = size
    frame = np.array(out, dtype=np.float64)
    for attempt in range(50):
        calm = 1 - attempt / 50
        angles = rng.normal(0, np.radians([14, 11, 4])) * calm
        yaw, pitch, roll = np.clip(
            angles, *np.radians([[-38, -32, -14], [38, 32, 14]])
        )
        h = camera_homography(
            width, height, yaw, pitch, roll, rng.uniform(0.9, 2.5)
        )
        target = (
            board
            if rng.random() < 0.6 or calm < 0.5
            else rect(0, 0, width, height)
        )
        points = project(h, target)
        low, high = points.min(0), points.max(0)
        fill = rng.uniform(0.55, 1.0) if calm > 0.5 else 0.6
        scale = fill * (frame / (high - low)).min()
        slack = frame - scale * (high - low)
        offset = (
            slack * (0.5 + rng.uniform(-0.45, 0.45, 2) * calm) - scale * low
        )
        fit: np.ndarray = np.array(
            [[scale, 0, offset[0]], [0, scale, offset[1]], [0, 0, 1]]
        )
        pose: np.ndarray = fit @ h
        corners = project(pose, board) / frame
        inside = (
            corners.min() > MIN_VISIBLE_MARGIN
            and corners.max() < 1 - MIN_VISIBLE_MARGIN
        )
        if (
            inside
            and is_convex(corners)
            and square_size(corners * frame) >= MIN_SQUARE_PX
        ):
            return pose
    raise RuntimeError("no camera pose keeps the board in frame")


def _smooth_field(
    shape: tuple[int, int], rng: np.random.Generator, cells: int
) -> np.ndarray:
    coarse = rng.random((cells, cells), dtype=np.float32)
    return cv2.resize(coarse, shape[::-1], interpolation=cv2.INTER_CUBIC).clip(
        0, 1
    )


def _background(
    shape: tuple[int, int], rng: np.random.Generator
) -> np.ndarray:
    height, width = shape
    small: np.ndarray = np.empty((48, 48, 3), dtype=np.float32)
    small[:] = rng.uniform(0.01, 0.5, 3) * rng.uniform(0.3, 1)
    for _ in range(rng.integers(2, 9)):
        x, y = rng.integers(0, 48, 2)
        w, h = rng.integers(4, 36, 2)
        small[y : y + h, x : x + w] = rng.uniform(0, 0.7) * rng.uniform(
            0.5, 1, 3
        )
    small = cv2.GaussianBlur(small, (0, 0), rng.uniform(0.3, 3))
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)


def _subpixel_grid(
    h: np.ndarray, shape: tuple[int, int], rng: np.random.Generator
) -> np.ndarray:
    height, width = shape
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    inverse = np.linalg.inv(h).astype(np.float32)
    x, y, w = (
        inverse[i, 0] * xs + inverse[i, 1] * ys + inverse[i, 2]
        for i in range(3)
    )
    pitch = 1 / rng.uniform(0.7, 2.2)
    tau = np.float32(2 * np.pi / pitch)
    u, v = tau * x / w, tau * y / w
    column, row = rng.uniform(0.02, 0.22), rng.uniform(0.0, 0.12)
    rows = 1 + row * np.cos(v)
    phases = np.float32(2 * np.pi / 3) * np.arange(3, dtype=np.float32)
    return np.dstack(
        [(1 + column * np.cos(u + phase)) * rows for phase in phases]
    )


def _glare(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    height, width = shape
    small: np.ndarray = np.zeros((64, 64, 3), dtype=np.float32)
    for _ in range(rng.integers(1, 3)):
        centre = tuple(int(v) for v in rng.integers(0, 64, 2))
        axes = tuple(int(v) for v in rng.integers(2, 14, 2))
        tint = rng.uniform(0.75, 1, 3) * rng.uniform(0.1, 0.55)
        cv2.ellipse(
            small, centre, axes, rng.uniform(0, 180), 0, 360, tint.tolist(), -1
        )
    small = cv2.GaussianBlur(small, (0, 0), rng.uniform(1.5, 7))
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)


@cache
def _noise_tile() -> np.ndarray:
    side = MAX_LONG_SIDE + 128
    return np.random.default_rng(0).standard_normal(
        (side, side, 3), dtype=np.float32
    )


def _noise(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    tile = _noise_tile()
    top, left = (
        rng.integers(0, tile.shape[i] - shape[i] + 1) for i in range(2)
    )
    return tile[top : top + shape[0], left : left + shape[1]]


def _lens_blur(
    image: np.ndarray, square_px: float, rng: np.random.Generator
) -> np.ndarray:
    sigma = rng.uniform(0, 0.035) * square_px
    if sigma > 0.3:
        image = cv2.GaussianBlur(image, (0, 0), sigma)
    if rng.random() < 0.2:
        length = max(2, int(rng.uniform(0.03, 0.12) * square_px))
        kernel = np.zeros((length, length), dtype=np.float32)
        direction = rng.uniform(0, np.pi)
        half = (length - 1) / 2
        dx, dy = half * np.cos(direction), half * np.sin(direction)
        start, end = (
            (round(half - dx), round(half - dy)),
            (round(half + dx), round(half + dy)),
        )
        cv2.line(kernel, start, end, 1.0)
        image = cv2.filter2D(image, -1, kernel / kernel.sum())
    return image


def simulate_photo(
    screen: np.ndarray, quad: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    screen, pad = _add_bezel(screen, rng)
    board = quad + pad
    long_side = int(rng.integers(480, MAX_LONG_SIDE))
    aspect = ASPECTS[rng.integers(len(ASPECTS))]
    width = long_side if aspect >= 1 else int(long_side * aspect)
    height = int(long_side / aspect) if aspect >= 1 else long_side
    shape = (height, width)
    h = _pose((screen.shape[1], screen.shape[0]), board, (width, height), rng)
    corners = project(h, board)

    view = np.asarray(
        cv2.warpPerspective(screen, h, (width, height), flags=cv2.INTER_AREA),
        dtype=np.uint8,
    )
    screen_mask = np.full(screen.shape[:2], 255, dtype=np.uint8)
    mask = (
        cv2.warpPerspective(screen_mask, h, (width, height))[..., None].astype(
            np.float32
        )
        / 255
    )
    light = _GAMMA_LUT[view]
    if rng.random() < 0.75:
        light *= _subpixel_grid(h, shape, rng)
    light *= (1 - rng.uniform(0, 0.45) * _smooth_field(shape, rng, 3))[
        ..., None
    ]
    light += rng.uniform(0, 0.07)
    if rng.random() < 0.35:
        light += _glare(shape, rng)
    light = light * mask + _background(shape, rng) * (1 - mask)

    light = _lens_blur(light, square_size(corners), rng)

    white_balance = np.exp(rng.normal(0, 0.08, 3))
    exposure = np.exp(rng.normal(0.05, 0.22))
    light *= (exposure * white_balance).astype(np.float32)
    shot, read = rng.uniform(0, 0.004), rng.uniform(0, 0.012)
    light += _noise(shape, rng) * np.sqrt(
        shot * np.maximum(light, 0) + read**2, dtype=np.float32
    )
    photo = _TONE_LUT[(light.clip(0, 1) * 4095).astype(np.int16)]
    return recompress(photo, int(rng.integers(45, 96))), corners
