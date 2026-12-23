from itertools import pairwise

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from imagetochessboard.labels import NUM_CLASSES
from imagetochessboard.side import SideModel
from imagetochessboard.views import BAR_VIEW, NAME_VIEW, PATCH_SIZE


def to_input(images: Tensor) -> Tensor:
    return images.permute(0, 3, 1, 2).float().contiguous() / 127.5 - 1


class Residual(nn.Module):
    def __init__(self, inputs: int, outputs: int, stride: int = 1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False),
            nn.BatchNorm2d(outputs),
            nn.ReLU(inplace=True),
            nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False),
            nn.BatchNorm2d(outputs),
        )
        self.shortcut = (
            nn.Identity()
            if inputs == outputs and stride == 1
            else nn.Sequential(
                nn.Conv2d(inputs, outputs, 1, stride, bias=False),
                nn.BatchNorm2d(outputs),
            )
        )

    def forward(self, x: Tensor) -> Tensor:
        return F.relu(self.body(x) + self.shortcut(x))


def _stem(width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(3, width, 5, 2, 2, bias=False),
        nn.BatchNorm2d(width),
        nn.ReLU(inplace=True),
    )


class Localizer(nn.Module):
    def __init__(
        self, widths: tuple[int, ...] = (24, 40, 80, 128, 192), neck: int = 48
    ):
        super().__init__()
        self.stem = _stem(widths[0])
        self.stages = nn.ModuleList(
            nn.Sequential(Residual(a, b, stride=2), Residual(b, b))
            for a, b in pairwise(widths)
        )
        self.laterals = nn.ModuleList(
            nn.Conv2d(w, neck, 1) for w in widths[1:]
        )
        self.smooth = nn.ModuleList(Residual(neck, neck) for _ in widths[2:])
        self.head = nn.Conv2d(neck, 4, 1)

    def forward(self, images: Tensor) -> Tensor:
        x, skips = self.stem(to_input(images)), []
        for stage, lateral in zip(self.stages, self.laterals, strict=True):
            x = stage(x)
            skips.append(lateral(x))
        x = skips.pop()
        for smooth in reversed(self.smooth):
            x = smooth(skips.pop() + F.interpolate(x, scale_factor=2))
        heatmaps: Tensor = self.head(x)
        return heatmaps


def pixel_centres(size: int, device: torch.device) -> Tensor:
    return (
        torch.arange(size, device=device, dtype=torch.float32) + 0.5
    ) / size


def _expected_position(mass: Tensor) -> Tensor:
    return (mass * pixel_centres(mass.shape[-1], mass.device)).sum(-1)


def soft_argmax(heatmaps: Tensor) -> Tensor:
    mass = heatmaps.flatten(-2).softmax(-1).view(heatmaps.shape)
    columns, rows = mass.sum(-2), mass.sum(-1)
    return torch.stack(
        [_expected_position(columns), _expected_position(rows)], -1
    )


class Context(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.project = nn.Conv2d(width, width, 1)
        nn.init.zeros_(self.project.weight)
        if self.project.bias is not None:
            nn.init.zeros_(self.project.bias)

    def forward(self, x: Tensor) -> Tensor:
        context: Tensor = self.project(x.mean((2, 3), keepdim=True))
        return x + context


class Reader(nn.Module):
    def __init__(self, widths: tuple[int, ...] = (24, 48, 96, 160, 256)):
        super().__init__()
        stages = [
            nn.Sequential(Residual(a, b, stride=2), Residual(b, b))
            for a, b in pairwise(widths)
        ]
        self.backbone = nn.Sequential(
            _stem(widths[0]), *stages[:-1], Context(widths[-2]), stages[-1]
        )
        self.pieces = nn.Conv2d(widths[-1], NUM_CLASSES, 1)
        self.last_move = nn.Conv2d(widths[-1], 1, 1)

    def forward(self, boards: Tensor) -> tuple[Tensor, Tensor]:
        features = self.backbone(to_input(boards))
        pieces = self.pieces(features)[:, :, 1:-1, 1:-1]
        last_move = self.last_move(features)[:, 0, 1:-1, 1:-1]
        return pieces.permute(0, 2, 3, 1), last_move


def _strip_classifier(
    size: tuple[int, int], widths: tuple[int, ...], outputs: int
) -> nn.Module:
    stride = 2 ** len(widths)
    cells = (size[0] // stride) * (size[1] // stride)
    return nn.Sequential(
        _stem(widths[0]),
        *(Residual(a, b, stride=2) for a, b in pairwise(widths)),
        nn.Conv2d(widths[-1], 32, 1),
        nn.ReLU(inplace=True),
        nn.Flatten(),
        nn.Linear(32 * cells, 128),
        nn.ReLU(inplace=True),
        nn.Linear(128, outputs),
    )


class CoordinateReader(nn.Module):
    def __init__(self, widths: tuple[int, ...] = (24, 48, 96, 128)):
        super().__init__()
        self.body = _strip_classifier((PATCH_SIZE, PATCH_SIZE), widths, 6)

    def forward(self, patches: Tensor) -> Tensor:
        logits: Tensor = self.body(to_input(patches.flatten(0, 2)))
        return logits.view(-1, 2, 2, 2, 3)


class MarginReader(nn.Module):
    def __init__(self, widths: tuple[int, ...] = (24, 48, 96, 128)):
        super().__init__()
        self.names = _strip_classifier(NAME_VIEW, widths, 3)
        self.bars = _strip_classifier(
            BAR_VIEW, tuple(w // 2 for w in widths), 3
        )

    def forward(self, names: Tensor, bars: Tensor) -> Tensor:
        logits = [
            network(to_input(strips.flatten(0, 1))).view(-1, 2, 3)
            for network, strips in ((self.names, names), (self.bars, bars))
        ]
        return torch.cat(logits, 1)


def _evidence(logits: Tensor) -> Tensor:
    nothing, first, second = logits.softmax(-1).unbind(-1)
    odds = (first + nothing / 2).clamp_min(1e-4).log()
    return odds - (second + nothing / 2).clamp_min(1e-4).log()


def margin_log_odds(logits: Tensor) -> Tensor:
    above, below, left, right = _evidence(logits).unbind(-1)
    return below - above + left + right


def coordinate_log_odds(glyph_logits: Tensor) -> Tensor:
    odds = _evidence(glyph_logits)
    ranks, files = odds[..., 0], odds[..., 1]
    return (ranks[:, 1] - ranks[:, 0]).sum(-1) + (
        files[:, :, 0] - files[:, :, 1]
    ).sum(-1)


class BoardModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.localizer = Localizer()
        self.reader = Reader()
        self.coordinates = CoordinateReader()
        self.margins = MarginReader()
        self.side = SideModel()
