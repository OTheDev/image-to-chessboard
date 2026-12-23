import numpy as np

from imagetochessboard.geometry import (
    expand,
    homography,
    letterbox,
    rect,
    warp,
)

LOC_SIZE = 256
SQUARE_PX = 32
READ_CELLS = 10
READ_SIZE = READ_CELLS * SQUARE_PX
PATCH_SIZE = 128
PATCH_OUTSIDE = 0.4
NAME_VIEW = (80, 320)
BAR_VIEW = (256, 32)
ZOOM_MARGIN = 0.15


def full_view(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h = letterbox(image.shape[1], image.shape[0], LOC_SIZE)
    return warp(image, h, (LOC_SIZE, LOC_SIZE)), h


def zoom_view(
    image: np.ndarray, quad: np.ndarray, margin: float = ZOOM_MARGIN
) -> tuple[np.ndarray, np.ndarray]:
    h = homography(expand(quad, margin), rect(0, 0, LOC_SIZE, LOC_SIZE))
    return warp(image, h, (LOC_SIZE, LOC_SIZE)), h


def reader_view(image: np.ndarray, quad: np.ndarray) -> np.ndarray:
    h = homography(
        quad, rect(SQUARE_PX, SQUARE_PX, 9 * SQUARE_PX, 9 * SQUARE_PX)
    )
    return warp(image, h, (READ_SIZE, READ_SIZE))


def coordinate_view(image: np.ndarray, quad: np.ndarray) -> np.ndarray:
    px = PATCH_SIZE / (1 + PATCH_OUTSIDE)
    patches = np.empty((2, 2, PATCH_SIZE, PATCH_SIZE, 3), dtype=np.uint8)
    for row, col in np.ndindex(2, 2):
        left, top = (-px * (7 if i else -PATCH_OUTSIDE) for i in (col, row))
        h = homography(quad, rect(left, top, left + 8 * px, top + 8 * px))
        patches[row, col] = warp(image, h, (PATCH_SIZE, PATCH_SIZE))
    return patches


def _region(
    image: np.ndarray,
    quad: np.ndarray,
    box: tuple[float, float, float, float],
    size: tuple[int, int],
) -> np.ndarray:
    height, width = size
    left, top, right, bottom = box
    sx, sy = width / (right - left), height / (bottom - top)
    target = rect(-left * sx, -top * sy, (8 - left) * sx, (8 - top) * sy)
    return warp(image, homography(quad, target), (width, height))


def margin_views(
    image: np.ndarray, quad: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    names = [
        _region(image, quad, (-0.2, y, 4.8, y + 1.25), NAME_VIEW)
        for y in (-1.25, 8)
    ]
    bars = [
        _region(image, quad, (x, 0, x + 0.7, 8), BAR_VIEW)
        for x in (-0.65, 7.95)
    ]
    return np.stack(names), np.stack(bars)
