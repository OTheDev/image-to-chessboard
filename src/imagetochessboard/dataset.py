from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from imagetochessboard import positions
from imagetochessboard.geometry import is_convex, project, square_size
from imagetochessboard.render.scene import Scene, render_scene
from imagetochessboard.views import (
    LOC_SIZE,
    coordinate_view,
    full_view,
    margin_views,
    reader_view,
    zoom_view,
)

PHOTO_FRACTION = 0.65
DECOUPLED_FRACTION = 0.5


def jitter(
    quad: np.ndarray, sigma: float, rng: np.random.Generator
) -> np.ndarray:
    noisy = quad + rng.normal(0, sigma * 8 * square_size(quad), (4, 2))
    return noisy if is_convex(noisy) else quad


class SceneSource:
    def __init__(
        self,
        split: str,
        length: int,
        domain: str | None = None,
        style: str | None = None,
        seed: int = 0,
    ):
        self.positions = positions.load(split)
        self.length, self.domain, self.style = length, domain, style or split
        self.augment = False
        self.photo_fraction = PHOTO_FRACTION
        self.entropy = (seed, positions.SPLITS.index(split))

    def __len__(self) -> int:
        return self.length

    def rng(self, index: int) -> np.random.Generator:
        return np.random.default_rng((*self.entropy, index))

    def scene(
        self, rng: np.random.Generator, decoupled: bool = False
    ) -> Scene:
        placement = self.positions[rng.integers(len(self.positions))]
        domain = self.domain or (
            "photo" if rng.random() < self.photo_fraction else "screenshot"
        )
        return render_scene(
            placement, domain, self.style, rng, decoupled, augment=self.augment
        )


class SceneDataset(SceneSource, Dataset[Scene]):
    def __getitem__(self, index: int) -> Scene:
        return self.scene(self.rng(index))


class TrainingDataset(SceneSource, Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        split: str,
        length: int,
        seed: int = 0,
        photo_fraction: float = PHOTO_FRACTION,
    ):
        super().__init__(split, length, seed=seed)
        self.photo_fraction = photo_fraction
        self.augment = split == "train"

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        rng = self.rng(index)
        decoupled = bool(self.augment and rng.random() < DECOUPLED_FRACTION)
        scene = self.scene(rng, decoupled)
        if rng.random() < 0.5:
            view, h = full_view(scene.image)
        else:
            rough = jitter(scene.quad, rng.uniform(0, 0.05), rng)
            view, h = zoom_view(scene.image, rough, rng.uniform(0.08, 0.25))
        corners = project(h, scene.quad) / LOC_SIZE
        quad = jitter(scene.quad, rng.uniform(0, 0.012), rng)
        names, bars = margin_views(scene.image, quad)
        return {
            "names": torch.from_numpy(names),
            "bars": torch.from_numpy(bars),
            "margins": torch.from_numpy(scene.margins),
            "view": torch.from_numpy(view),
            "corners": torch.from_numpy(corners.astype(np.float32)),
            "board": torch.from_numpy(reader_view(scene.image, quad)),
            "corner_patches": torch.from_numpy(
                coordinate_view(scene.image, quad)
            ),
            "grid": torch.from_numpy(scene.grid.copy()),
            "white_bottom": torch.tensor(float(scene.white_bottom)),
            "decoupled": torch.tensor(decoupled),
            "last_move": torch.from_numpy(scene.last_move.astype(np.float32)),
            "glyphs": torch.from_numpy(scene.glyphs),
        }


def _init_worker(_: int) -> None:
    cv2.setNumThreads(1)


def loader[T](
    dataset: Dataset[T], batch_size: int, workers: int, **kwargs: Any
) -> DataLoader[T]:
    return DataLoader(
        dataset,
        batch_size,
        num_workers=workers,
        worker_init_fn=_init_worker,
        **kwargs,
    )
