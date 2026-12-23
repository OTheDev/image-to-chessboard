import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from imagetochessboard import positions
from imagetochessboard.labels import EMPTY, NUM_CLASSES, placement_to_grid

SYNTHETIC_FRACTION = 0.1
MISREAD_RATE = 0.01


class SideModel(nn.Module):
    def __init__(self, width: int = 192):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(64 * NUM_CLASSES, width),
            nn.ReLU(),
            nn.Linear(width, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, grids: Tensor) -> Tensor:
        flat = F.one_hot(grids.flatten(1), NUM_CLASSES).float()
        upright: Tensor = self.score(flat.flatten(1))
        turned: Tensor = self.score(flat.flip(1).flatten(1))
        return (upright - turned).squeeze(1)


def grids_from(split: str, source: str) -> Tensor:
    return torch.from_numpy(
        np.stack([placement_to_grid(p) for p in positions.load(split, source)])
    )


def _with_misreads(grids: Tensor) -> Tensor:
    noise = torch.randint(0, NUM_CLASSES, grids.shape)
    noise[torch.rand(grids.shape) < 0.5] = EMPTY
    return torch.where(torch.rand(grids.shape) < MISREAD_RATE, noise, grids)


def train_side_model(
    steps: int = 3000, batch_size: int = 512, seed: int = 0
) -> SideModel:
    torch.manual_seed(seed)
    games, synthetic = (
        grids_from("train", "game"),
        grids_from("train", "synthetic"),
    )
    from_synthetic = int(batch_size * SYNTHETIC_FRACTION)
    model = SideModel()
    optimizer = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, 4e-3, total_steps=steps
    )
    for _ in range(steps):
        batch = torch.cat(
            [
                games[
                    torch.randint(len(games), (batch_size - from_synthetic,))
                ],
                synthetic[torch.randint(len(synthetic), (from_synthetic,))],
            ]
        )
        loss = F.softplus(-model(_with_misreads(batch))).mean()
        optimizer.zero_grad()
        torch.autograd.backward(loss)
        optimizer.step()
        schedule.step()
    return model.eval()
