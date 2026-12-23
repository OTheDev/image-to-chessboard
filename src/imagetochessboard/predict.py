from dataclasses import dataclass
from pathlib import Path
from typing import IO

import chess
import numpy as np
import torch
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

from imagetochessboard.decode import decode, white_to_move_probability
from imagetochessboard.geometry import is_convex, project
from imagetochessboard.labels import (
    castling_guess,
    grid_to_placement,
    legal_turns,
    orient,
)
from imagetochessboard.models import (
    BoardModel,
    coordinate_log_odds,
    margin_log_odds,
    soft_argmax,
)
from imagetochessboard.views import (
    LOC_SIZE,
    coordinate_view,
    full_view,
    margin_views,
    reader_view,
    zoom_view,
)

register_heif_opener()
PACKAGED_WEIGHTS = Path(__file__).parent / "weights" / "model.pt"


def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_image(source: str | Path | IO[bytes]) -> np.ndarray:
    return np.asarray(
        ImageOps.exif_transpose(Image.open(source)).convert("RGB")
    )


def export(checkpoint: Path, target: Path = PACKAGED_WEIGHTS) -> None:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state["model"] = {
        name: tensor.half() if tensor.is_floating_point() else tensor
        for name, tensor in state["model"].items()
    }
    target.parent.mkdir(exist_ok=True)
    torch.save(state, target)


@dataclass(frozen=True)
class Reading:
    quad: np.ndarray
    log_probs: np.ndarray
    grid: np.ndarray
    white_probability: float
    white_to_move: float

    @property
    def white_bottom(self) -> bool:
        return self.white_probability >= 0.5

    @property
    def placement(self) -> str:
        return grid_to_placement(orient(self.grid, self.white_bottom))

    @property
    def turn(self) -> str:
        guess = "w" if self.white_to_move >= 0.5 else "b"
        possible = legal_turns(self.placement)
        return guess if guess in possible or not possible else possible

    @property
    def fen(self) -> str:
        castling = castling_guess(
            chess.Board(f"{self.placement} {self.turn} - - 0 1")
        )
        return f"{self.placement} {self.turn} {castling} - 0 1"

    @property
    def square_confidence(self) -> np.ndarray:
        return np.exp(
            np.take_along_axis(self.log_probs, self.grid[..., None], -1)[
                ..., 0
            ]
        )

    @property
    def confidence(self) -> float:
        return float(np.prod(self.square_confidence))


class BoardReader:
    def __init__(
        self,
        model: BoardModel,
        temperature: float = 1.0,
        device: torch.device | None = None,
    ):
        self.device = device or default_device()
        self.model = model.to(self.device).eval()
        self.temperature = temperature

    @classmethod
    def load(cls, path: Path = PACKAGED_WEIGHTS) -> "BoardReader":
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = BoardModel()
        model.load_state_dict(state["model"])
        return cls(model, state["temperature"])

    def _tensor(self, images: list[np.ndarray]) -> torch.Tensor:
        return torch.from_numpy(np.stack(images)).to(self.device)

    def _corners(
        self, views: list[tuple[np.ndarray, np.ndarray]]
    ) -> list[np.ndarray]:
        corners = soft_argmax(
            self.model.localizer(self._tensor([view for view, _ in views]))
        )
        points = corners.cpu().numpy().astype(np.float64) * LOC_SIZE
        return [
            project(np.linalg.inv(h), p)
            for p, (_, h) in zip(points, views, strict=True)
        ]

    @torch.inference_mode()
    def locate(self, images: list[np.ndarray]) -> list[np.ndarray]:
        coarse = self._corners([full_view(image) for image in images])
        for i, image in enumerate(images):
            if not is_convex(coarse[i]):
                height, width = image.shape[:2]
                coarse[i] = np.array(
                    [[0, 0], [width, 0], [width, height], [0, height]],
                    dtype=np.float64,
                )
        zoomed = [
            zoom_view(im, quad)
            for im, quad in zip(images, coarse, strict=True)
        ]
        refined = self._corners(zoomed)
        return [
            r if is_convex(r) else c
            for r, c in zip(refined, coarse, strict=True)
        ]

    @torch.inference_mode()
    def read(self, images: list[np.ndarray]) -> list[Reading]:
        quads = self.locate(images)
        boards = [
            reader_view(im, quad)
            for im, quad in zip(images, quads, strict=True)
        ]
        patches = [
            coordinate_view(im, quad)
            for im, quad in zip(images, quads, strict=True)
        ]
        strips = [
            margin_views(im, quad)
            for im, quad in zip(images, quads, strict=True)
        ]
        names, bars = (
            self._tensor(list(views)) for views in zip(*strips, strict=True)
        )
        pieces, last_move = self.model.reader(self._tensor(boards))
        log_probs = (pieces / self.temperature).log_softmax(-1).cpu().numpy()
        grids = [decode(lp) for lp in log_probs]
        piece_odds = self.model.side(self._tensor(grids))
        coordinate_odds = coordinate_log_odds(
            self.model.coordinates(self._tensor(patches))
        )
        margin_odds = margin_log_odds(self.model.margins(names, bars))
        orientation = piece_odds + coordinate_odds + margin_odds
        white, last_move = (
            orientation.sigmoid().cpu().numpy(),
            last_move.cpu().numpy(),
        )
        return [
            Reading(
                quad, lp, grid, float(w), white_to_move_probability(move, grid)
            )
            for quad, lp, grid, w, move in zip(
                quads, log_probs, grids, white, last_move, strict=True
            )
        ]
