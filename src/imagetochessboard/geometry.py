import cv2
import numpy as np

REDUCE_BELOW = 0.6
OVERSAMPLE = 1.2
_HALF = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]])
_HALF_INV = np.array([[1, 0, -0.5], [0, 1, -0.5], [0, 0, 1]])


def rect(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    rows, rhs = [], []
    for (x, y), (u, v) in zip(src, dst, strict=True):
        rows += [
            [x, y, 1, 0, 0, 0, -u * x, -u * y],
            [0, 0, 0, x, y, 1, -v * x, -v * y],
        ]
        rhs += [u, v]
    return np.append(
        np.linalg.solve(np.array(rows), np.array(rhs)), 1.0
    ).reshape(3, 3)


def project(h: np.ndarray, points: np.ndarray) -> np.ndarray:
    p = np.c_[points, np.ones(len(points))] @ h.T
    projected: np.ndarray = p[:, :2] / p[:, 2:]
    return projected


def _reduced(
    image: np.ndarray, h: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    size = np.array(image.shape[1::-1])
    outline = project(h, rect(0, 0, *size)).astype(np.float32)
    zoom = np.sqrt(abs(cv2.contourArea(outline)) / size.prod())
    if zoom >= REDUCE_BELOW:
        return image, h
    width, height = (max(1, round(n * zoom * OVERSAMPLE)) for n in size)
    small = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return small, h @ np.diag([*(size / (width, height)), 1.0])


def warp(
    image: np.ndarray, h: np.ndarray, size: tuple[int, int]
) -> np.ndarray:
    image, h = _reduced(image, h)
    return cv2.warpPerspective(
        image, _HALF_INV @ h @ _HALF, size, flags=cv2.INTER_LINEAR
    )


def letterbox(width: int, height: int, size: int) -> np.ndarray:
    s = size / max(width, height)
    return np.array(
        [
            [s, 0, (size - s * width) / 2],
            [0, s, (size - s * height) / 2],
            [0, 0, 1],
        ]
    )


def expand(quad: np.ndarray, margin: float) -> np.ndarray:
    unit = rect(0, 0, 1, 1)
    return project(
        homography(unit, quad), rect(-margin, -margin, 1 + margin, 1 + margin)
    )


def is_convex(quad: np.ndarray) -> bool:
    a = np.roll(quad, -1, axis=0) - quad
    b = np.roll(a, -1, axis=0)
    return bool(np.all(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] > 0))


def square_size(quad: np.ndarray) -> float:
    return float(np.sqrt(abs(cv2.contourArea(quad.astype(np.float32))))) / 8


def camera_homography(
    width: float,
    height: float,
    yaw: float,
    pitch: float,
    roll: float,
    distance: float,
) -> np.ndarray:
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    rotation = (
        np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
        @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    )
    diagonal = float(np.hypot(width, height))
    centre = np.array([[1, 0, -width / 2], [0, 1, -height / 2], [0, 0, 1]])
    extrinsic = np.c_[
        rotation[:, 0], rotation[:, 1], [0, 0, distance * diagonal]
    ]
    h: np.ndarray = np.diag([diagonal, diagonal, 1.0]) @ extrinsic @ centre
    return h
