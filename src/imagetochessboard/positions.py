import hashlib
import io
import random
from collections.abc import Iterator
from urllib.request import urlretrieve

import chess
import chess.pgn
import zstandard
from tqdm import tqdm

from imagetochessboard import DATA

DUMP_URL = (
    "https://database.lichess.org/standard/"
    "lichess_db_standard_rated_2013-01.pgn.zst"
)
SPLITS = ("train", "val", "test")
PLIES_PER_GAME = 6


def split_of(key: str) -> str:
    bucket = (
        int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big") % 100
    )
    return "train" if bucket < 90 else "val" if bucket < 95 else "test"


def game_positions(
    num_games: int, rng: random.Random
) -> Iterator[tuple[str, str]]:
    dump = DATA / "raw" / DUMP_URL.rsplit("/", 1)[1]
    if not dump.exists():
        dump.parent.mkdir(parents=True, exist_ok=True)
        partial = dump.with_suffix(".part")
        urlretrieve(DUMP_URL, partial)
        partial.rename(dump)
    with dump.open("rb") as raw:
        text = io.TextIOWrapper(
            zstandard.ZstdDecompressor().stream_reader(raw), "utf-8"
        )
        for _ in tqdm(range(num_games), desc="games"):
            game = chess.pgn.read_game(text)
            if game is None:
                return
            board, seen = game.board(), []
            for move in game.mainline_moves():
                board.push(move)
                seen.append(board.board_fen())
            for placement in rng.sample(seen, min(PLIES_PER_GAME, len(seen))):
                yield game.headers["Site"], placement


def random_position(rng: random.Random) -> str:
    limits = {"p": 8, "n": 2, "b": 2, "r": 2, "q": 1}
    while True:
        density = rng.random()
        pieces = ["K", "k"]
        for symbol, limit in limits.items():
            for cased in (symbol.upper(), symbol):
                pieces += [cased] * sum(
                    rng.random() < density for _ in range(limit)
                )
        board = chess.Board(None)
        pieces.sort(key=lambda s: s.lower() != "p")
        for symbol in pieces:
            low, high = (8, 55) if symbol.lower() == "p" else (0, 63)
            square = rng.randint(low, high)
            while board.piece_at(square):
                square = rng.randint(low, high)
            board.set_piece_at(square, chess.Piece.from_symbol(symbol))
        for board.turn in rng.sample([chess.WHITE, chess.BLACK], 2):
            if board.is_valid():
                return board.board_fen()


def build(num_games: int, num_synthetic: int, seed: int = 0) -> dict[str, int]:
    rng = random.Random(seed)
    splits: dict[str, list[tuple[str, str]]] = {name: [] for name in SPLITS}
    seen: set[str] = set()

    def add(key: str, placement: str, source: str) -> None:
        if placement not in seen:
            seen.add(placement)
            splits[split_of(key)].append((placement, source))

    for game_id, placement in game_positions(num_games, rng):
        add(game_id, placement, "game")
    for _ in tqdm(range(num_synthetic), desc="synthetic"):
        placement = random_position(rng)
        add(placement, placement, "synthetic")

    out = DATA / "positions"
    out.mkdir(parents=True, exist_ok=True)
    for name, placements in splits.items():
        rng.shuffle(placements)
        (out / f"{name}.txt").write_text(
            "".join(f"{p} {source}\n" for p, source in placements)
        )
    return {name: len(placements) for name, placements in splits.items()}


def load(split: str, source: str | None = None) -> list[str]:
    path = DATA / "positions" / f"{split}.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing; run `imagetochessboard prepare` first"
        )
    rows = [line.split() for line in path.read_text().splitlines()]
    return [
        placement for placement, origin in rows if source in (None, origin)
    ]
