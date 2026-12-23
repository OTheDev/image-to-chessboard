import random

from imagetochessboard.assets import BOARDS, PIECE_SETS
from imagetochessboard.labels import is_legal
from imagetochessboard.positions import random_position, split_of


def test_random_positions_are_legal() -> None:
    rng = random.Random(1)
    assert all(is_legal(random_position(rng)) for _ in range(200))


def test_split_is_deterministic_and_balanced() -> None:
    counts = {"train": 0, "val": 0, "test": 0}
    for i in range(5000):
        assert split_of(str(i)) == split_of(str(i))
        counts[split_of(str(i))] += 1
    assert 0.88 < counts["train"] / 5000 < 0.92


def test_style_splits_do_not_overlap() -> None:
    for table in (PIECE_SETS, BOARDS):
        names = [name for split in table.values() for name in split]
        assert len(names) == len(set(names))
