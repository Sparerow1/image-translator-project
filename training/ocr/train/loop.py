"""Train the OCR network. One run lives in its own folder::

    <run>/config.json     the settings
    <run>/metrics.jsonl   one line per log step and per validation
    <run>/last.pt         latest checkpoint; the run resumes from it
    <run>/best.pt         checkpoint with the fewest wrong characters on the validation books

AdamW, linear warm-up then cosine decay, bf16 on the GPU. The validation blocks come from
books the network never trains on.
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from training.detection.train.loop import lr_factor

from ..dataset.packs import PackSet
from ..model.network import OcrConfig, OcrNetwork
from ..model.reading import read_blocks
from ..model.vocab import PAD, UNKNOWN, Vocab
from .data import AugmentConfig, BlockBatches, BlockDataset, collate, cut
from .score import score_readings

logger = logging.getLogger(__name__)

INPUT_VERSION = 2
"""Raise this when pictures reach the network in another way (white is 0 and columns count from
the right since 2): older checkpoints would load but misread."""


@dataclass
class TrainConfig:
    """Settings of a run."""

    run_dir: str
    real: list[str]
    """Pack folders with real blocks."""
    drawn: list[str]
    """Pack folders with drawn blocks."""
    val: str
    """Pack folder with blocks of the validation books."""
    vocab: str
    """Every character the network can write."""
    steps: int = 40_000
    batch_size: int = 128
    lr: float = 4e-4
    weight_decay: float = 0.05
    warmup_steps: int = 1000
    real_share: float = 0.5
    label_smoothing: float = 0.05
    hide_prob: float = 0.1
    """Share of the letters written so far that is hidden from the network in training, so it
    must look at the picture instead of guessing from the sentence."""
    round_steps: int = 2000
    """Steps between two validations."""
    val_blocks: int = 4000
    workers: int = 8
    log_every: int = 50
    seed: int = 13
    pretrained: bool = True
    device: str = "cuda"
    network: dict = field(default_factory=dict)
    """Changes to :class:`~training.ocr.model.network.OcrConfig`'s defaults."""
    augment: AugmentConfig = field(default_factory=AugmentConfig)


def open_device(name: str) -> torch.device:
    """The device to train on; says which GPU it is.

    Raises:
        RuntimeError: if a GPU is asked for and there is no NVIDIA GPU. Training would
            otherwise crawl on the CPU unnoticed.
    """
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("No NVIDIA GPU found; pass --device cpu to train without one")
        logger.info("Training on %s", torch.cuda.get_device_name(device))
    return device


def _groups(model: OcrNetwork, weight_decay: float) -> list[dict]:
    """No weight decay for biases, norms and embeddings."""
    decay, keep = [], []
    for name, weight in model.named_parameters():
        plain = weight.ndim < 2 or name.startswith(("letters", "places"))
        (keep if plain else decay).append(weight)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": keep, "weight_decay": 0.0}]


def hide_letters(tokens: torch.Tensor, share: float) -> torch.Tensor:
    """Replace a random ``share`` of the letters by the unknown token."""
    hidden = torch.rand(tokens.shape, device=tokens.device) < share
    return tokens.masked_fill(hidden & (tokens > UNKNOWN), UNKNOWN)


def usable(packs: PackSet, vocab: Vocab, longest: int) -> np.ndarray:
    """Which blocks can be learned: every character known, and not too long to write."""
    return np.array([vocab.covers(text) and 0 < len(text) < longest for text in packs.texts],
                    dtype=bool)


def _load_state(path: Path, device: torch.device | str) -> dict:
    state = torch.load(path, map_location=device, weights_only=True)
    found = state.get("input_version", 1)
    if found != INPUT_VERSION:
        raise ValueError(f"{path} has input version {found}, this code needs {INPUT_VERSION}")
    return state


def load_model(path: Path, device: torch.device | str = "cpu") -> tuple[OcrNetwork, Vocab]:
    """The network of a checkpoint, ready to read, and its characters.

    Raises:
        ValueError: if the checkpoint expects its pictures prepared in another way.
    """
    state = _load_state(path, device)
    model = OcrNetwork(OcrConfig(**state["network"]))
    model.load_state_dict(state["model"])
    return model.to(device).eval(), Vocab(state["vocab"])


def validation_blocks(packs: PackSet, limit: int | None) -> list[int]:
    """At most ``limit`` blocks, spread evenly over the books."""
    count = len(packs)
    if limit is None or limit >= count:
        return list(range(count))
    return [i * count // limit for i in range(limit)]


def validate(model: OcrNetwork, vocab: Vocab, packs: PackSet, blocks: list[int],
             batch: int = 64) -> dict[str, float]:
    """Read validation blocks and score them (:func:`~.score.score_readings`)."""
    readings = []
    for start in range(0, len(blocks), 1024):
        images = [cut(packs.image(i), packs.boxes[i]) for i in blocks[start:start + 1024]]
        readings += read_blocks(model, vocab, images, batch=batch)
    return score_readings([r.text for r in readings], [packs.texts[i] for i in blocks])


def _log(run: Path, entry: dict) -> None:
    with (run / "metrics.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry) + "\n")


def train(config: TrainConfig) -> dict[str, float]:
    """Train, or go on with the run in ``run_dir``. Returns the last validation scores.

    Raises:
        ValueError: if the run in ``run_dir`` has another network, vocabulary, length or
            input version.
        FloatingPointError: if the loss or gradient is no longer a number.
    """
    device = open_device(config.device)
    run = Path(config.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    vocab = Vocab(config.vocab)
    network = OcrConfig(vocab=len(vocab), **config.network)
    folders = [Path(p) for p in (*config.real, *config.drawn)]
    for folder in (*folders, Path(config.val)):
        if not any(folder.glob("[0-9]*.jsonl")):
            raise ValueError(f"No packs in {folder}")
    real_count = len(PackSet([Path(p) for p in config.real])) if config.real else 0
    packs = PackSet(folders)
    good = usable(packs, vocab, network.max_length)
    indices = np.flatnonzero(good)
    real, drawn = indices[indices < real_count], indices[indices >= real_count]
    logger.info("%d real and %d drawn blocks; %d left out (unknown characters or too long)",
                len(real), len(drawn), len(packs) - len(indices))
    val_packs = PackSet([Path(config.val)])
    val_blocks = validation_blocks(val_packs, config.val_blocks)

    torch.manual_seed(config.seed)
    last = run / "last.pt"
    model = OcrNetwork(network, pretrained=config.pretrained and not last.is_file()).to(device)
    if device.type == "cuda":
        model.backbone.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(_groups(model, config.weight_decay), lr=config.lr,
                                  betas=(0.9, 0.98))
    step, best = 0, math.inf
    if last.is_file():
        state = _load_state(last, device)
        if (state["network"], state["vocab"], state["steps"]) != (
                asdict(network), vocab.chars, config.steps):
            raise ValueError(f"{last} has another network, vocabulary or number of steps")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, best = state["step"], state["best"]
        logger.info("Resumed at step %d", step)
    (run / "config.json").write_text(json.dumps(asdict(config), indent=2, ensure_ascii=False),
                                     encoding="utf-8")
    batches = BlockBatches(packs, real, drawn, batch=config.batch_size,
                           real_share=config.real_share, seed=config.seed, start=step,
                           steps=config.steps)
    loader = DataLoader(BlockDataset(packs, vocab, config.augment), batch_sampler=batches,
                        num_workers=config.workers, collate_fn=collate,
                        pin_memory=device.type == "cuda",
                        prefetch_factor=4 if config.workers else None)

    def save(name: str) -> None:
        partial = run / f"{name}.tmp"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "input_version": INPUT_VERSION, "network": asdict(network),
                    "vocab": vocab.chars, "step": step,
                    "steps": config.steps, "best": best}, partial)
        partial.replace(run / f"{name}.pt")

    summary: dict[str, float] = {}
    model.train()
    started, finite = time.time(), torch.ones((), dtype=torch.bool, device=device)
    for pictures, sizes, before, after in loader:
        # Dropout and hidden letters depend on the step only, so a resumed run repeats them.
        torch.manual_seed(config.seed * 1_000_003 + step)
        rate = config.lr * lr_factor(step, config.steps, config.warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = rate
        pictures = pictures.to(device, non_blocking=True)
        if device.type == "cuda":
            pictures = pictures.to(memory_format=torch.channels_last)
        sizes, before, after = (t.to(device, non_blocking=True) for t in (sizes, before, after))
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            scores = model(pictures, sizes, hide_letters(before, config.hide_prob))
        loss = F.cross_entropy(scores.float().flatten(0, 1), after.flatten(), ignore_index=PAD,
                               label_smoothing=config.label_smoothing)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        # Read from the GPU only when logging: waiting for it every step costs speed.
        finite &= torch.isfinite(loss.detach()) & torch.isfinite(norm)
        optimizer.step()
        step += 1
        ends_round = step % config.round_steps == 0 or step == config.steps
        if step % config.log_every == 0 or ends_round:
            if not finite:
                raise FloatingPointError(f"The loss or its gradient broke before step {step}")
        if step % config.log_every == 0:
            entry = {"step": step, "loss": round(loss.item(), 4), "lr": rate,
                     "blocks_per_s": round(config.batch_size * config.log_every
                                           / max(1e-6, time.time() - started), 1)}
            _log(run, entry)
            logger.info("%s", entry)
            started = time.time()
        if ends_round:
            save("last")  # First, so that a crash while scoring loses nothing.
            summary = validate(model, vocab, val_packs, val_blocks)
            _log(run, {"step": step, "validation": summary})
            logger.info("step %d validation %s", step, summary)
            if summary["cer"] < best:
                best = summary["cer"]
                save("best")
                save("last")
            started = time.time()
    return summary
