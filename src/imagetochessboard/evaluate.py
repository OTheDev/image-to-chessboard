import csv
import json
import math
from collections.abc import Iterable
from itertools import batched
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from imagetochessboard import DATA, positions
from imagetochessboard.dataset import SceneDataset, loader
from imagetochessboard.geometry import square_size
from imagetochessboard.labels import (
    grid_to_placement,
    orient,
    placement_to_grid,
)
from imagetochessboard.predict import BoardReader, Reading, load_image
from imagetochessboard.render.scene import DOMAINS, Scene

BATCH = 32
EVAL_SEED = 1
Report = dict[str, Any]


def wilson(
    successes: int, trials: int, z: float = 1.96
) -> tuple[float, float]:
    p = successes / trials
    centre = p + z**2 / (2 * trials)
    half = z * math.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2))
    scale = 1 + z**2 / trials
    return max(0.0, (centre - half) / scale), min(1.0, (centre + half) / scale)


def expected_calibration_error(
    confidence: np.ndarray, correct: np.ndarray, bins: int = 15
) -> float:
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    gaps = np.bincount(
        index, correct.astype(float) - confidence, minlength=bins
    )
    return float(np.abs(gaps).sum() / len(confidence))


def proportion(outcomes: Iterable[bool]) -> Report:
    values = np.asarray(list(outcomes))
    low, high = wilson(int(values.sum()), len(values))
    return {
        "value": float(values.mean()),
        "low": low,
        "high": high,
        "n": len(values),
    }


def summarise(pairs: list[tuple[Scene, Reading]]) -> Report:
    grids = np.stack([scene.grid for scene, _ in pairs])
    decoded = np.stack([reading.grid for _, reading in pairs])
    argmax = np.stack([reading.log_probs.argmax(-1) for _, reading in pairs])
    correct = decoded == grids
    boards = correct.all((1, 2))
    sides = np.array([r.white_bottom == s.white_bottom for s, r in pairs])
    labelled = np.array([s.has_coordinates for s, _ in pairs])
    square_confidence = np.stack([r.square_confidence for _, r in pairs])
    sure = np.array([r.confidence for _, r in pairs]) > 0.9
    corner_errors = [
        np.linalg.norm(r.quad - s.quad, axis=1).max() / square_size(s.quad)
        for s, r in pairs
    ]
    report = {
        "fen_accuracy": proportion(boards & sides),
        "board_accuracy": proportion(boards),
        "board_accuracy_without_rules": proportion(
            (argmax == grids).all((1, 2))
        ),
        "square_accuracy": float(correct.mean()),
        "orientation_accuracy": proportion(sides),
        "corner_error_squares": {
            "median": float(np.median(corner_errors)),
            "p99": float(np.quantile(corner_errors, 0.99)),
        },
        "square_ece": expected_calibration_error(
            square_confidence.ravel(), correct.ravel()
        ),
        "confident_fraction": float(sure.mean()),
    }
    turns = [
        (r.white_to_move >= 0.5) == s.white_to_move
        for s, r in pairs
        if s.white_to_move is not None
    ]
    if turns:
        report["turn_accuracy_when_highlighted"] = proportion(turns)
    synthetic = set(positions.load("test", "synthetic"))
    from_games = np.array(
        [
            grid_to_placement(orient(s.grid, s.white_bottom)) not in synthetic
            for s, _ in pairs
        ]
    )
    if from_games.any():
        report["fen_accuracy_on_games"] = proportion(
            (boards & sides)[from_games]
        )
    if (from_games & ~labelled).any():
        unaided = sides[from_games & ~labelled]
        report["orientation_accuracy_on_games_without_coordinates"] = (
            proportion(unaided)
        )
    if labelled.any():
        report["orientation_accuracy_with_coordinates"] = proportion(
            sides[labelled]
        )
    if not labelled.all():
        report["orientation_accuracy_without_coordinates"] = proportion(
            sides[~labelled]
        )
    if sure.any():
        report["board_accuracy_when_confident"] = proportion(boards[sure])
    return report


def run(
    reader: BoardReader, scenes: Iterable[Scene]
) -> list[tuple[Scene, Reading]]:
    pairs: list[tuple[Scene, Reading]] = []
    for chunk in batched(scenes, BATCH):
        pairs += zip(
            chunk, reader.read([scene.image for scene in chunk]), strict=True
        )
    return pairs


def folder_reports(reader: BoardReader, folder: Path) -> dict[str, Report]:
    index = folder / "labels.csv"
    if not index.exists():
        return {}
    with index.open() as handle:
        rows = list(csv.DictReader(handle))
    groups: dict[str, list[Report]] = {}
    for row in rows:
        reading = reader.read([load_image(folder / row["file"])])[0]
        truth = placement_to_grid(row["placement"])
        found = orient(reading.grid, reading.white_bottom)
        exact = np.array_equal(found, truth)
        result = {
            "file": row["file"],
            "exact": exact,
            "board": exact or np.array_equal(found[::-1, ::-1], truth),
            "truth": row["placement"],
            "predicted": reading.placement,
            "turn": reading.turn == row["turn"] if row.get("turn") else None,
        }
        groups.setdefault(row.get("group") or "all", []).append(result)
    reports: dict[str, Report] = {}
    for name, results in groups.items():
        report = reports[f"{folder.name}, {name}"] = {
            "fen_accuracy": proportion(r["exact"] for r in results),
            "board_accuracy": proportion(r["board"] for r in results),
            "misses": [r for r in results if not r["exact"]],
        }
        turns = [r["turn"] for r in results if r["turn"] is not None]
        if turns:
            report["turn_accuracy"] = proportion(turns)
    return reports


def _percent(p: Report) -> str:
    return (
        f"{100 * p['value']:.1f} [{100 * p['low']:.1f}, {100 * p['high']:.1f}]"
    )


def to_markdown(report: Report) -> str:
    lines = [
        "| Condition | n | Exact position % | Board % | Squares % "
        "| Orientation % | Turn % (if highlighted) | Corner p99 (sq) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in report.items():
        cells = [
            name,
            str(r["fen_accuracy"]["n"]),
            _percent(r["fen_accuracy"]),
        ]
        cells.append(_percent(r["board_accuracy"]))
        if "square_accuracy" in r:
            cells += [
                f"{100 * r['square_accuracy']:.3f}",
                _percent(r["orientation_accuracy"]),
            ]
            cells.append(_percent(r["turn_accuracy_when_highlighted"]))
            cells.append(f"{r['corner_error_squares']['p99']:.3f}")
        else:
            turn = r.get("turn_accuracy")
            cells += ["-", "-", _percent(turn) if turn else "-", "-"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def save(report: Report, run_dir: Path) -> None:
    (run_dir / "report.json").write_text(
        json.dumps(report, indent=2, default=bool)
    )
    (run_dir / "report.md").write_text(to_markdown(report))


def evaluate(run_dir: Path, scenes: int, workers: int = 6) -> None:
    reader = BoardReader.load(run_dir / "model.pt")
    report: Report = {}
    for style, label in (("train", "seen styles"), ("test", "unseen styles")):
        for domain in DOMAINS:
            data = SceneDataset(
                "test", scenes, domain=domain, style=style, seed=EVAL_SEED
            )
            stream = (
                s
                for batch in loader(data, BATCH, workers, collate_fn=list)
                for s in batch
            )
            name = f"{domain}, {label}"
            report[name] = summarise(
                run(reader, tqdm(stream, total=scenes, desc=name))
            )
            save(report, run_dir)
    report |= folder_reports(reader, DATA / "real")
    save(report, run_dir)
    print(to_markdown(report))
