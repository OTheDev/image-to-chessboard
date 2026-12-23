import chess
import numpy as np

CLASSES = ".PNBRQKpnbrqk"
NUM_CLASSES = len(CLASSES)
EMPTY = 0
WHITE_PAWN, WHITE_KING = CLASSES.index("P"), CLASSES.index("K")
BLACK_PAWN, BLACK_KING = CLASSES.index("p"), CLASSES.index("k")
_INDEX = {symbol: i for i, symbol in enumerate(CLASSES)}


def placement_to_grid(placement: str) -> np.ndarray:
    rows = placement.split()[0].split("/")
    grid = [
        [
            i
            for ch in row
            for i in ([EMPTY] * int(ch) if ch.isdigit() else [_INDEX[ch]])
        ]
        for row in rows
    ]
    if len(grid) != 8 or any(len(row) != 8 for row in grid):
        raise ValueError(f"not a piece placement: {placement!r}")
    return np.array(grid, dtype=np.int64)


def grid_to_placement(grid: np.ndarray) -> str:
    rows = []
    for row in grid:
        text, run = "", 0
        for index in row:
            if index == EMPTY:
                run += 1
                continue
            text += (str(run) if run else "") + CLASSES[index]
            run = 0
        rows.append(text + (str(run) if run else ""))
    return "/".join(rows)


def orient(grid: np.ndarray, white_bottom: bool) -> np.ndarray:
    return grid if white_bottom else grid[::-1, ::-1]


def castling_guess(board: chess.Board) -> str:
    rights = ""
    for color, symbols in ((chess.WHITE, "KQ"), (chess.BLACK, "kq")):
        rank = 0 if color == chess.WHITE else 7
        if board.king(color) != chess.square(4, rank):
            continue
        for file, symbol in zip((7, 0), symbols, strict=True):
            if board.piece_at(chess.square(file, rank)) == chess.Piece(
                chess.ROOK, color
            ):
                rights += symbol
    return rights or "-"


def legal_turns(placement: str) -> str:
    return "".join(
        t for t in "wb" if chess.Board(f"{placement} {t} - - 0 1").is_valid()
    )


def is_legal(placement: str) -> bool:
    return bool(legal_turns(placement))
