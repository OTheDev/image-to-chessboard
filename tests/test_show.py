import chess

from imagetochessboard.show import draw


def test_drawing_follows_the_position_and_the_orientation() -> None:
    white = draw(chess.STARTING_FEN)
    assert white.size == (480, 480)
    turned = draw(chess.STARTING_FEN, white_bottom=False)
    other = draw("8/8/8/8/8/8/8/K6k w - - 0 1")
    assert white.tobytes() != turned.tobytes()
    assert white.tobytes() != other.tobytes()
