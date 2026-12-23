import numpy as np
import pytest
import torch
from torch.nn import functional as F

from imagetochessboard.losses import (
    fit_temperature,
    gaussian_targets,
    localizer_loss,
    piece_loss,
)
from imagetochessboard.models import (
    BoardModel,
    CoordinateReader,
    Localizer,
    MarginReader,
    Reader,
    coordinate_log_odds,
    margin_log_odds,
    soft_argmax,
)
from imagetochessboard.predict import BoardReader
from imagetochessboard.render.page import corner_glyphs
from imagetochessboard.side import SideModel
from imagetochessboard.views import (
    BAR_VIEW,
    LOC_SIZE,
    NAME_VIEW,
    PATCH_SIZE,
    READ_SIZE,
)


def test_shapes() -> None:
    images = torch.randint(
        0, 256, (2, LOC_SIZE, LOC_SIZE, 3), dtype=torch.uint8
    )
    assert Localizer()(images).shape == (2, 4, LOC_SIZE // 4, LOC_SIZE // 4)
    boards = torch.randint(
        0, 256, (2, READ_SIZE, READ_SIZE, 3), dtype=torch.uint8
    )
    pieces, last_move = Reader()(boards)
    assert pieces.shape == (2, 8, 8, 13)
    assert last_move.shape == (2, 8, 8)
    patches = torch.randint(
        0, 256, (2, 2, 2, PATCH_SIZE, PATCH_SIZE, 3), dtype=torch.uint8
    )
    assert CoordinateReader()(patches).shape == (2, 2, 2, 2, 3)


def test_margin_reader_shape() -> None:
    names, bars = (
        torch.randint(0, 256, (2, 2, *size, 3), dtype=torch.uint8)
        for size in (NAME_VIEW, BAR_VIEW)
    )
    assert MarginReader()(names, bars).shape == (2, 4, 3)


def test_soft_argmax_recovers_subcell_corners() -> None:
    corners = 0.2 + 0.6 * torch.rand(3, 4, 2)
    heatmaps = (
        gaussian_targets(corners, 64).clamp_min(1e-30).log().view(3, 4, 64, 64)
    )
    torch.testing.assert_close(
        soft_argmax(heatmaps), corners, atol=1e-4, rtol=0
    )
    assert localizer_loss(heatmaps, corners).item() < 1e-2


@pytest.mark.parametrize("ranks_column", [0, 1, None])
@pytest.mark.parametrize("white_bottom", [True, False])
def test_glyphs_decide_the_side_and_their_absence_says_nothing(
    white_bottom: bool, ranks_column: int | None
) -> None:
    files = ranks_column is not None
    glyphs = torch.from_numpy(corner_glyphs(white_bottom, ranks_column, files))
    log_odds = coordinate_log_odds(
        20.0 * F.one_hot(glyphs, 3)[None].float()
    ).item()
    if ranks_column is None:
        assert log_odds == pytest.approx(0, abs=1e-5)
    else:
        assert (log_odds > 5) if white_bottom else (log_odds < -5)


@pytest.mark.parametrize(
    ("margins", "white_bottom"),
    [
        ((2, 1, 0, 0), True),
        ((1, 2, 0, 0), False),
        ((0, 0, 1, 0), True),
        ((0, 0, 0, 2), False),
    ],
)
def test_margins_decide_the_side(
    margins: tuple[int, ...], white_bottom: bool
) -> None:
    logits = 20.0 * F.one_hot(torch.tensor(margins), 3)[None].float()
    assert (margin_log_odds(logits).item() > 5) == white_bottom
    assert abs(margin_log_odds(logits).item()) > 5
    assert (
        margin_log_odds(
            20.0 * F.one_hot(torch.zeros(1, 4).long(), 3).float()
        ).item()
        == 0
    )


def test_side_model_is_exactly_antisymmetric() -> None:
    grids = torch.randint(0, 13, (5, 8, 8))
    model = SideModel()
    torch.testing.assert_close(model(grids), -model(grids.flip(1, 2)))


def test_fit_temperature_recovers_overconfidence() -> None:
    torch.manual_seed(0)
    logits = torch.randn(20000, 13)
    labels = torch.multinomial(logits.softmax(-1), 1)[:, 0]
    assert abs(fit_temperature(3 * logits, labels) - 3) < 0.25


def test_reader_can_overfit_one_batch() -> None:
    torch.manual_seed(0)
    boards = torch.randint(
        0, 256, (2, READ_SIZE, READ_SIZE, 3), dtype=torch.uint8
    )
    grid = torch.randint(0, 13, (2, 8, 8))
    model = Reader(widths=(8, 16, 32, 48, 64))
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)
    for _ in range(40):
        loss = piece_loss(model(boards)[0], grid)
        optimizer.zero_grad()
        torch.autograd.backward(loss)
        optimizer.step()
    assert loss.item() < 0.1


def test_untrained_pipeline_always_returns_a_wellformed_reading() -> None:
    reader = BoardReader(BoardModel(), device=torch.device("cpu"))
    images = [
        np.random.default_rng(i).integers(0, 256, (300, 500, 3), np.uint8)
        for i in (0, 1)
    ]
    for reading in reader.read(images):
        assert (
            reading.placement.count("K") == reading.placement.count("k") == 1
        )
        assert 0 <= reading.confidence <= 1
