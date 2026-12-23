import numpy as np

from imagetochessboard.labels import (
    BLACK_KING,
    BLACK_PAWN,
    EMPTY,
    WHITE_KING,
    WHITE_PAWN,
)


def decode(log_probs: np.ndarray) -> np.ndarray:
    scores = log_probs.reshape(64, -1).copy()
    outer = np.r_[0:8, 56:64]
    scores[np.ix_(outer, [WHITE_PAWN, BLACK_PAWN])] = -np.inf
    kings = scores[:, [WHITE_KING, BLACK_KING]]
    scores[:, [WHITE_KING, BLACK_KING]] = -np.inf
    best = scores.argmax(1)
    gains = kings - scores.max(1, keepdims=True)
    joint = gains[:, 0, None] + gains[None, :, 1]
    np.fill_diagonal(joint, -np.inf)
    white, black = np.unravel_index(joint.argmax(), joint.shape)
    best[white], best[black] = WHITE_KING, BLACK_KING
    return best.reshape(8, 8)


def white_to_move_probability(
    last_move_logits: np.ndarray, grid: np.ndarray
) -> float:
    odds = np.exp(np.clip(last_move_logits, -30, 30))
    by_white = odds[(grid != EMPTY) & (grid < BLACK_PAWN)].sum()
    by_black = odds[grid >= BLACK_PAWN].sum()
    return float((by_black + 0.5) / (by_white + by_black + 1))
