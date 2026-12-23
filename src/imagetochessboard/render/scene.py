from dataclasses import dataclass

import numpy as np

from imagetochessboard.geometry import homography, project, rect
from imagetochessboard.labels import (
    BLACK_PAWN,
    EMPTY,
    orient,
    placement_to_grid,
)
from imagetochessboard.render.board import sample_style
from imagetochessboard.render.page import render_page, screen_capture
from imagetochessboard.render.photo import simulate_photo

DOMAINS = ("screenshot", "photo")


@dataclass(frozen=True)
class Scene:
    image: np.ndarray
    quad: np.ndarray
    grid: np.ndarray
    white_bottom: bool
    glyphs: np.ndarray
    last_move: np.ndarray
    margins: np.ndarray

    @property
    def has_coordinates(self) -> bool:
        return bool(self.glyphs.any())

    @property
    def white_to_move(self) -> bool | None:
        moved = self.grid[self.last_move & (self.grid != EMPTY)]
        return bool(moved[0] >= BLACK_PAWN) if len(moved) else None


def render_scene(
    placement: str,
    domain: str,
    style_split: str,
    rng: np.random.Generator,
    decoupled: bool = False,
    augment: bool = False,
) -> Scene:
    white_bottom = bool(rng.random() < 0.5)
    pieces_white_bottom = (
        bool(rng.random() < 0.5) if decoupled else white_bottom
    )
    grid = orient(placement_to_grid(placement), pieces_white_bottom)
    style = sample_style(rng, style_split, augment)
    sq = int(rng.integers(32, 120 if domain == "screenshot" else 84))
    image, quad, glyphs, last_move, margins = render_page(
        grid, white_bottom, sq, style, rng
    )
    transform = {"screenshot": screen_capture, "photo": simulate_photo}[domain]
    image, quad = transform(image, quad, rng)
    spots = project(homography(rect(0, 0, 8, 8), quad), margins.spots)
    visible = ((spots > 0) & (spots < image.shape[1::-1])).all(1)
    return Scene(
        image,
        quad,
        grid,
        white_bottom,
        glyphs,
        last_move,
        margins.labels * visible,
    )
