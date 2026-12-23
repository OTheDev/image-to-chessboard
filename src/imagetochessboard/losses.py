import torch
from torch import Tensor
from torch.nn import functional as F

from imagetochessboard.models import pixel_centres, soft_argmax

HEATMAP_SIGMA = 1.5
COORDINATE_WEIGHT = 20.0


def gaussian_targets(corners: Tensor, size: int) -> Tensor:
    grid = pixel_centres(size, corners.device)
    scale = 2 * (HEATMAP_SIGMA / size) ** 2
    gx = -((grid - corners[..., 0:1]) ** 2) / scale
    gy = -((grid - corners[..., 1:2]) ** 2) / scale
    return (gy[..., :, None] + gx[..., None, :]).flatten(2).softmax(-1)


def localizer_loss(heatmaps: Tensor, corners: Tensor) -> Tensor:
    corners = corners.clamp(0, 1)
    divergence = F.kl_div(
        heatmaps.flatten(2).log_softmax(-1),
        gaussian_targets(corners, heatmaps.shape[-1]),
        reduction="none",
    )
    distance = F.l1_loss(soft_argmax(heatmaps), corners)
    return divergence.sum(-1).mean() + COORDINATE_WEIGHT * distance


def piece_loss(pieces: Tensor, grid: Tensor) -> Tensor:
    return F.cross_entropy(pieces.flatten(0, 2), grid.flatten())


def last_move_loss(logits: Tensor, last_move: Tensor) -> Tensor:
    return F.binary_cross_entropy_with_logits(logits, last_move)


def glyph_loss(logits: Tensor, glyphs: Tensor, use: Tensor) -> Tensor:
    loss = F.cross_entropy(
        logits.flatten(0, 3), glyphs.flatten(), reduction="none"
    )
    per_scene = loss.view(len(logits), -1).mean(1)
    return (per_scene * use).sum() / use.sum().clamp_min(1)


def margin_loss(logits: Tensor, margins: Tensor) -> Tensor:
    return F.cross_entropy(logits.flatten(0, 1), margins.flatten())


def fit_temperature(logits: Tensor, labels: Tensor) -> float:
    candidates: list[float] = torch.logspace(-1, 1, 81).tolist()
    losses = [F.cross_entropy(logits / t, labels).item() for t in candidates]
    return candidates[losses.index(min(losses))]
