import io

import chess
import chess.svg
import resvg_py
from PIL import Image


def draw(fen: str, white_bottom: bool = True, size: int = 480) -> Image.Image:
    svg = chess.svg.board(
        chess.Board(fen),
        orientation=chess.WHITE if white_bottom else chess.BLACK,
        size=size,
    )
    png = bytes(resvg_py.svg_to_bytes(svg_string=svg))
    return Image.open(io.BytesIO(png)).convert("RGB")
