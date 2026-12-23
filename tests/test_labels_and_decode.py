from itertools import product

import chess
import numpy as np
import pytest

from imagetochessboard.decode import decode, white_to_move_probability
from imagetochessboard.labels import (
    BLACK_KING,
    WHITE_KING,
    WHITE_PAWN,
    castling_guess,
    grid_to_placement,
    is_legal,
    orient,
    placement_to_grid,
)

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"


@pytest.mark.parametrize(
    "placement", [START, "8/8/4k3/8/2p5/8/B2K4/8", "4k3/8/8/8/8/8/8/R3K2R"]
)
def test_placement_round_trip(placement: str) -> None:
    assert grid_to_placement(placement_to_grid(placement)) == placement


def test_grid_agrees_with_python_chess() -> None:
    grid, board = placement_to_grid(START), chess.Board()
    for row, col in product(range(8), repeat=2):
        piece = board.piece_at(chess.square(col, 7 - row))
        assert ".PNBRQKpnbrqk"[grid[row, col]] == (
            piece.symbol() if piece else "."
        )


def test_orient_is_a_half_turn() -> None:
    grid = placement_to_grid(START)
    flipped = orient(grid, white_bottom=False)
    assert flipped[0, 0] == grid[7, 7] and flipped[0, 3] == WHITE_KING
    np.testing.assert_array_equal(orient(flipped, white_bottom=False), grid)


def test_bad_placement_is_rejected() -> None:
    with pytest.raises(ValueError):
        placement_to_grid("8/8/8")


def test_legality_and_castling() -> None:
    assert (
        is_legal(START)
        and not is_legal("8/8/8/8/8/8/8/K7")
        and not is_legal("kK6/8/8/8/8/8/8/8")
    )
    assert castling_guess(chess.Board()) == "KQkq"
    assert castling_guess(chess.Board("4k3/8/8/8/8/8/8/4K2R w - - 0 1")) == "K"


def test_decode_matches_brute_force_over_king_squares() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        logits = rng.normal(size=(8, 8, 13)) * 3
        log_probs = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
        flat = log_probs.reshape(64, 13).copy()
        flat[np.ix_(np.r_[0:8, 56:64], [WHITE_PAWN, 7])] = -np.inf
        others = np.delete(flat, [WHITE_KING, BLACK_KING], axis=1).max(1)
        optimum = max(
            others.sum()
            - others[i]
            - others[j]
            + flat[i, WHITE_KING]
            + flat[j, BLACK_KING]
            for i, j in product(range(64), repeat=2)
            if i != j
        )
        grid = decode(log_probs)
        achieved = np.take_along_axis(log_probs, grid[..., None], -1).sum()
        assert achieved == pytest.approx(optimum)
        assert (grid == WHITE_KING).sum() == (grid == BLACK_KING).sum() == 1


def test_side_to_move_is_opposite_the_highlighted_piece() -> None:
    grid = placement_to_grid("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR")
    logits = np.full((8, 8), -20.0)
    assert white_to_move_probability(logits, grid) == pytest.approx(
        0.5, abs=1e-3
    )
    logits[6, 4] = logits[4, 4] = 10
    assert white_to_move_probability(logits, grid) < 0.01
