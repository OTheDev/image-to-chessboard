import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm

from imagetochessboard.dataset import PHOTO_FRACTION, TrainingDataset, loader
from imagetochessboard.labels import NUM_CLASSES
from imagetochessboard.losses import (
    fit_temperature,
    glyph_loss,
    last_move_loss,
    localizer_loss,
    margin_loss,
    piece_loss,
)
from imagetochessboard.models import (
    BoardModel,
    coordinate_log_odds,
    margin_log_odds,
    soft_argmax,
)
from imagetochessboard.predict import default_device
from imagetochessboard.side import train_side_model

FINAL_RATE = 0.01


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 10_000
    batch_size: int = 48
    learning_rate: float = 2e-3
    weight_decay: float = 0.02
    warmup_steps: int = 300
    ema_decay: float = 0.998
    clip_norm: float = 1.0
    val_scenes: int = 768
    val_every: int = 500
    workers: int = 6
    seed: int = 0
    photo_fraction: float = PHOTO_FRACTION


class Ema:
    def __init__(self, model: BoardModel, decay: float):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        decay = min(self.decay, (1 + step) / (10 + step))
        for ours, theirs in zip(
            self.model.parameters(), model.parameters(), strict=True
        ):
            ours.lerp_(theirs, 1 - decay)
        for kept, current in zip(
            self.model.buffers(), model.buffers(), strict=True
        ):
            kept.copy_(current)


def optimizer_for(
    model: nn.Module, config: TrainConfig
) -> torch.optim.Optimizer:
    trainable = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in trainable if p.ndim > 1]
    rest = [p for p in trainable if p.ndim <= 1]
    groups = [
        {"params": decay, "weight_decay": config.weight_decay},
        {"params": rest, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=config.learning_rate)


def schedule(step: int, config: TrainConfig) -> float:
    warmup = config.warmup_steps
    if step < warmup:
        return (step + 1) / warmup
    done = (step - warmup) / max(1, config.steps - warmup)
    fade = math.cos(math.pi / 2 * done) ** 2
    return FINAL_RATE + (1 - FINAL_RATE) * fade


def compute_losses(
    model: BoardModel, batch: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    pieces, last_move = model.reader(batch["board"])
    glyphs = model.coordinates(batch["corner_patches"])
    margins = model.margins(batch["names"], batch["bars"])
    return {
        "corners": localizer_loss(
            model.localizer(batch["view"]), batch["corners"]
        ),
        "pieces": piece_loss(pieces, batch["grid"]),
        "last_move": last_move_loss(last_move, batch["last_move"]),
        "glyphs": glyph_loss(glyphs, batch["glyphs"], batch["decoupled"]),
        "margins": margin_loss(margins, batch["margins"]),
    }


@torch.inference_mode()
def validate(
    model: BoardModel,
    batches: list[dict[str, torch.Tensor]],
    device: torch.device,
) -> tuple[dict[str, float], float]:
    logit_parts: list[torch.Tensor] = []
    label_parts: list[torch.Tensor] = []
    odds_parts: list[torch.Tensor] = []
    white_parts: list[torch.Tensor] = []
    labelled_parts: list[torch.Tensor] = []
    error_parts: list[torch.Tensor] = []
    move_parts: list[torch.Tensor] = []
    margin_logit_parts: list[torch.Tensor] = []
    margin_parts: list[torch.Tensor] = []
    for batch in batches:
        batch = {k: v.to(device) for k, v in batch.items()}
        points = soft_argmax(model.localizer(batch["view"]))
        error_parts.append(
            (points - batch["corners"]).norm(dim=-1).flatten().cpu()
        )
        pieces, last_move = model.reader(batch["board"])
        move_parts.append(
            ((last_move > 0) == (batch["last_move"] > 0.5))
            .flatten(1)
            .all(1)
            .cpu()
        )
        logit_parts.append(pieces.cpu())
        label_parts.append(batch["grid"].cpu())
        coordinate_odds = coordinate_log_odds(
            model.coordinates(batch["corner_patches"])
        )
        margin = model.margins(batch["names"], batch["bars"])
        margin_logit_parts.append(margin.cpu())
        margin_parts.append(batch["margins"].cpu())
        odds = (
            model.side(pieces.argmax(-1))
            + coordinate_odds
            + margin_log_odds(margin)
        )
        odds_parts.append(odds.cpu())
        white_parts.append(batch["white_bottom"].cpu() > 0.5)
        labelled_parts.append(batch["glyphs"].flatten(1).any(1).cpu())
    logits = torch.cat(logit_parts)
    labels = torch.cat(label_parts)
    log_odds = torch.cat(odds_parts)
    white = torch.cat(white_parts)
    labelled = torch.cat(labelled_parts)
    errors = torch.cat(error_parts)
    moves = torch.cat(move_parts)
    margin_logits = torch.cat(margin_logit_parts)
    margins = torch.cat(margin_parts)
    read = margin_logits.argmax(-1) == margins
    correct = logits.argmax(-1) == labels
    side = ((log_odds > 0) == white).float()
    flat_logits, flat_labels = (
        logits.reshape(-1, NUM_CLASSES),
        labels.flatten(),
    )
    metrics = {
        "square_accuracy": correct.float().mean().item(),
        "board_accuracy": correct.flatten(1).all(1).float().mean().item(),
        "orientation_accuracy": side.mean().item(),
        "orientation_accuracy_with_coordinates": side[labelled].mean().item(),
        "orientation_accuracy_without_coordinates": side[~labelled]
        .mean()
        .item(),
        "orientation_nll": nn.functional.binary_cross_entropy_with_logits(
            log_odds[labelled], white[labelled].float()
        ).item(),
        "name_accuracy_when_shown": read[:, :2][margins[:, :2] > 0]
        .float()
        .mean()
        .item(),
        "bar_accuracy_when_shown": read[:, 2:][margins[:, 2:] > 0]
        .float()
        .mean()
        .item(),
        "margin_accuracy_when_absent": read[margins == 0]
        .float()
        .mean()
        .item(),
        "margin_nll": margin_loss(margin_logits, margins).item(),
        "last_move_accuracy": moves.float().mean().item(),
        "corner_error": errors.mean().item(),
        "square_nll": nn.functional.cross_entropy(
            flat_logits, flat_labels
        ).item(),
    }
    return metrics, fit_temperature(flat_logits, flat_labels)


def train(config: TrainConfig, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(config), indent=2))
    torch.manual_seed(config.seed)
    device = default_device()

    model = BoardModel()
    model.side = train_side_model(seed=config.seed).requires_grad_(False)
    model.to(device)
    ema = Ema(model, config.ema_decay)
    optimizer = optimizer_for(model, config)
    data = TrainingDataset(
        "train",
        config.steps * config.batch_size,
        config.seed,
        config.photo_fraction,
    )
    batches = loader(
        data, config.batch_size, config.workers, prefetch_factor=4
    )
    held_out = TrainingDataset(
        "val", config.val_scenes, config.seed, config.photo_fraction
    )
    val_batches = list(
        tqdm(loader(held_out, 64, config.workers), desc="render val")
    )

    start = time.time()
    with (out / "log.jsonl").open("w") as log:
        for step, batch in enumerate(
            tqdm(batches, desc="train", mininterval=10)
        ):
            batch = {
                k: v.to(device, non_blocking=True) for k, v in batch.items()
            }
            losses = compute_losses(model, batch)
            total = sum(losses.values(), torch.zeros((), device=device))
            torch.autograd.backward(total)
            for network in (
                model.localizer,
                model.reader,
                model.coordinates,
                model.margins,
            ):
                nn.utils.clip_grad_norm_(
                    network.parameters(), config.clip_norm
                )
            for group in optimizer.param_groups:
                group["lr"] = config.learning_rate * schedule(step, config)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            ema.update(model, step)

            done = step + 1
            if done % 50 and done != config.steps:
                continue
            record = {"step": done, "seconds": round(time.time() - start, 1)}
            record |= {
                f"loss_{name}": loss.item() for name, loss in losses.items()
            }
            if done % config.val_every == 0 or done == config.steps:
                metrics, temperature = validate(ema.model, val_batches, device)
                record |= metrics | {"temperature": temperature}
                tqdm.write(json.dumps(record))
                state = {
                    "model": ema.model.state_dict(),
                    "temperature": temperature,
                }
                torch.save(state, out / "model.pt")
            log.write(json.dumps(record) + "\n")
            log.flush()
