import io
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from urllib.request import urlopen

import numpy as np
import resvg_py
from PIL import Image
from tqdm import tqdm

from imagetochessboard import DATA

LILA_COMMIT = "223de427ffbb8149f31ff91f90f9978897fce391"
RAW = (
    f"https://raw.githubusercontent.com/lichess-org/lila/{LILA_COMMIT}/public"
)
PIECE_PX = 128
PIECE_CODES = tuple(color + kind for color in "wb" for kind in "PNBRQK")

PIECE_SETS = {
    "train": (
        "alpha anarcandy caliente california cardinal cburnett chess7 "
        "chessboart companion cooke dubrovny fantasy firi fresca governor "
        "horsey icpieces kosal leipzig maestro merida monarchy mpchess "
        "papercut pirouetti pixel reillycraig rhosgfx riohacha "
        "shahi-ivory-brown spatial totoy xkcd"
    ).split(),
    "val": "celtic gioco minimal-warmth".split(),
    "test": "chessnut staunty tatiana".split(),
}
WEBP_SETS = {"monarchy"}
BOARDS = {
    "train": (
        "blue-marble.jpg blue.png blue2.jpg brown.png canvas2.jpg "
        "green-plastic.png green.png grey.jpg horsey.jpg ic.png leather.jpg "
        "maple.jpg marble.jpg olive.jpg pink-pyramid.png purple.png wood.jpg "
        "wood2.jpg wood3.jpg"
    ).split(),
    "val": "blue3.jpg wood4.jpg".split(),
    "test": "maple2.jpg metal.jpg purple-diag.png".split(),
}


def _get(url: str) -> bytes:
    with urlopen(url, timeout=60) as response:
        data: bytes = response.read()
    return data


def _fetch_piece(name: str, code: str) -> None:
    path = DATA / "pieces" / name / f"{code}.png"
    if path.exists():
        return
    extension = "webp" if name in WEBP_SETS else "svg"
    raw = _get(f"{RAW}/piece/{name}/{code}.{extension}")
    if extension == "svg":
        raw = bytes(
            resvg_py.svg_to_bytes(
                svg_string=raw.decode(), width=PIECE_PX, dpi=96
            )
        )
    image = Image.open(io.BytesIO(raw)).convert("RGBA")
    if image.size != (PIECE_PX, PIECE_PX):
        image.thumbnail((PIECE_PX, PIECE_PX), Image.Resampling.LANCZOS)
        square = Image.new("RGBA", (PIECE_PX, PIECE_PX))
        square.paste(
            image,
            ((PIECE_PX - image.width) // 2, (PIECE_PX - image.height) // 2),
        )
        image = square
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def _fetch_board(name: str) -> None:
    path = DATA / "boards" / f"{name.rsplit('.', 1)[0]}.png"
    if path.exists():
        return
    raw = _get(f"{RAW}/images/board/{name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.open(io.BytesIO(raw)).convert("RGB").resize((512, 512)).save(path)


def download() -> None:
    jobs: list[tuple[Callable[..., None], tuple[str, ...]]] = [
        (_fetch_board, (b,)) for boards in BOARDS.values() for b in boards
    ]
    jobs += [
        (_fetch_piece, (s, c))
        for sets in PIECE_SETS.values()
        for s in sets
        for c in PIECE_CODES
    ]
    with ThreadPoolExecutor(16) as pool:
        futures = [pool.submit(fn, *args) for fn, args in jobs]
        for future in tqdm(futures, desc="assets"):
            future.result()


@cache
def load_piece(name: str, symbol: str) -> np.ndarray:
    code = ("w" if symbol.isupper() else "b") + symbol.upper()
    return np.asarray(Image.open(DATA / "pieces" / name / f"{code}.png"))


@cache
def load_board(name: str) -> np.ndarray:
    return np.asarray(
        Image.open(DATA / "boards" / f"{name.rsplit('.', 1)[0]}.png")
    )
