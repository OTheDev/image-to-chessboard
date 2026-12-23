import numpy as np
import pytest
import torch

from imagetochessboard import DATA
from imagetochessboard.assets import PIECE_SETS
from imagetochessboard.dataset import TrainingDataset
from imagetochessboard.geometry import homography, rect, warp
from imagetochessboard.labels import (
    EMPTY,
    WHITE_KING,
    orient,
    placement_to_grid,
)
from imagetochessboard.render.board import (
    BoardStyle,
    _restroke,
    _sprite,
    render_board,
)
from imagetochessboard.render.scene import DOMAINS, render_scene

pytestmark = pytest.mark.skipif(
    not (DATA / "positions").exists(),
    reason="run `imagetochessboard prepare` first",
)
PLACEMENT = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1"
STYLE = BoardStyle(
    piece_set="cburnett",
    texture=None,
    light=(240, 217, 181),
    dark=(181, 136, 99),
    piece_scale=1.0,
    shadow=0.0,
    coordinates="none",
    ranks_right=False,
    files_left=False,
    label_scale=0.2,
    label_capitals=False,
    label_inset=0.0,
    font=None,
    highlight=(0, 0, 0),
    highlight_alpha=0.0,
)


@pytest.mark.parametrize("white_bottom", [True, False])
def test_pieces_are_drawn_where_the_grid_says(white_bottom: bool) -> None:
    grid = orient(placement_to_grid(PLACEMENT), white_bottom)
    drawn = render_board(grid, white_bottom, 40, STYLE)[0].astype(int)
    blank = render_board(np.zeros_like(grid), white_bottom, 40, STYLE)[
        0
    ].astype(int)
    changed = (
        np.abs(drawn - blank).sum(-1).reshape(8, 40, 8, 40).max((1, 3)) > 0
    )
    np.testing.assert_array_equal(changed, grid != EMPTY)


@pytest.mark.parametrize("domain", DOMAINS)
def test_rectifying_with_the_label_quad_recovers_the_board(
    domain: str,
) -> None:
    agreements = []
    for seed in range(30):
        scene = render_scene(
            "8/8/8/8/8/8/8/K6k", domain, "train", np.random.default_rng(seed)
        )
        board = warp(
            scene.image,
            homography(scene.quad, rect(0, 0, 256, 256)),
            (256, 256),
        )
        level = (
            board.mean(-1)
            .reshape(8, 32, 8, 32)[:, 10:22, :, 10:22]
            .mean((1, 3))
        )
        inner = level[1:7, 1:7]
        light = np.add.outer(np.arange(6), np.arange(6)) % 2 == 0
        agreements.append(inner[light].mean() > inner[~light].mean())
    assert np.mean(agreements) > 0.9


def test_samples_are_deterministic_and_distinct() -> None:
    data = TrainingDataset("train", 4, seed=3)
    first, again, other = data[0], data[0], data[1]
    assert all(torch.equal(first[key], again[key]) for key in first)
    assert not torch.equal(first["board"], other["board"])


def test_decoupled_scenes_carry_no_orientation_signal_in_the_pieces() -> None:
    def white_king_below(decoupled: bool) -> float:
        outcomes = []
        for seed in range(80):
            rng = np.random.default_rng(seed)
            scene = render_scene(
                PLACEMENT, "screenshot", "train", rng, decoupled
            )
            row = np.argwhere(scene.grid == WHITE_KING)[0, 0]
            outcomes.append((row == 7) == scene.white_bottom)
        return float(np.mean(outcomes))

    assert white_king_below(decoupled=False) == 1.0
    assert 0.3 < white_king_below(decoupled=True) < 0.7


def test_margins_agree_with_the_orientation() -> None:
    seen = set()
    for seed in range(150):
        scene = render_scene(
            PLACEMENT, "screenshot", "train", np.random.default_rng(seed), True
        )
        above, below, *bars = scene.margins
        seen |= {("name", int(below)), *(("bar", int(bar)) for bar in bars)}
        expected = 1 if scene.white_bottom else 2
        assert below in (0, expected)
        assert above in (0, 3 - expected)
        assert all(bar in (0, expected) for bar in bars)
    assert seen == {
        (kind, label) for kind in ("name", "bar") for label in range(3)
    }


def test_restroked_artwork_never_swaps_the_colours() -> None:
    for name in PIECE_SETS["train"]:
        for seed in range(6):
            tone = {}
            for symbol in "Kk":
                rgb, alpha = _sprite(name, symbol, 48)
                rng = np.random.default_rng(seed)
                rgb, new = _restroke(
                    rgb.copy(), alpha.copy(), symbol == "K", rng
                )
                if new.sum() >= alpha.sum():
                    break
                tone[symbol] = np.quantile(
                    rgb[new[..., 0] > 0.9].mean(-1), [0.25, 0.75]
                ).mean()
            assert len(tone) < 2 or tone["K"] > tone["k"] + 40, (
                name,
                seed,
                tone,
            )
