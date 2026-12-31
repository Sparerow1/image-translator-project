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

from training.detection.train.benchmark import GpuMonitor
from training.detection.train.loop import lr_factor

from ..dataset.packs import PackSet
from ..model.network import OcrConfig, OcrNetwork
from ..model.reading import as_input, read_blocks
from ..model.vocab import UNKNOWN, Vocab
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
    """Blocks per batch on average (:class:`~.data.BlockBatches`). It decides how much GPU memory
    training takes: ``benchmark`` finds the largest that fits."""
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


class Trainer:
    """The network, its optimizer and one training step.

    No ``torch.compile``: every batch has another shape, and on an RTX 4090 compiling had not
    finished after 8 minutes.
    """

    def __init__(self, config: TrainConfig, network: OcrConfig, device: torch.device,
                 pretrained: bool) -> None:
        self.config, self.device = config, device
        self.model = OcrNetwork(network, pretrained=pretrained).to(device)
        on_gpu = device.type == "cuda"
        if on_gpu:
            self.model.backbone.to(memory_format=torch.channels_last)
        self.optimizer = torch.optim.AdamW(_groups(self.model, config.weight_decay),
                                           lr=config.lr, betas=(0.9, 0.98), fused=on_gpu)

    def step(self, batch: tuple[torch.Tensor, ...], step: int, rate: float
             ) -> tuple[torch.Tensor, torch.Tensor]:
        """Learn from one :func:`~.data.collate` batch.

        Returns:
            The loss and the gradient's size, still on the GPU: reading one waits for it.
        """
        # Dropout and hidden letters depend on the step only, so a resumed run repeats them.
        torch.manual_seed(self.config.seed * 1_000_003 + step)
        for group in self.optimizer.param_groups:
            group["lr"] = rate
        pictures = as_input(batch[0], self.device)
        sizes, before, wanted, after = (t.to(self.device, non_blocking=True) for t in batch[1:])
        with torch.autocast(self.device.type, torch.bfloat16, enabled=self.device.type == "cuda"):
            scores = self.model(pictures, sizes, hide_letters(before, self.config.hide_prob),
                                wanted)
        loss = F.cross_entropy(scores.float(), after, label_smoothing=self.config.label_smoothing)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        return loss.detach(), norm


def training_blocks(config: TrainConfig, vocab: Vocab, longest: int
                    ) -> tuple[PackSet, np.ndarray, np.ndarray]:
    """All packs, and which of their blocks are real and which are drawn (usable ones only).

    Raises:
        ValueError: if a folder has no packs.
    """
    folders = [Path(p) for p in (*config.real, *config.drawn)]
    for folder in (*folders, Path(config.val)):
        if not any(folder.glob("[0-9]*.jsonl")):
            raise ValueError(f"No packs in {folder}")
    real_count = len(PackSet([Path(p) for p in config.real])) if config.real else 0
    packs = PackSet(folders)
    indices = np.flatnonzero(usable(packs, vocab, longest))
    real, drawn = indices[indices < real_count], indices[indices >= real_count]
    logger.info("%d real and %d drawn blocks; %d left out (unknown characters or too long)",
                len(real), len(drawn), len(packs) - len(indices))
    return packs, real, drawn


def make_loader(config: TrainConfig, blocks: tuple[PackSet, np.ndarray, np.ndarray],
                vocab: Vocab, start: int) -> DataLoader:
    """The batches of steps ``start`` to ``config.steps``, prepared by worker processes."""
    packs, real, drawn = blocks
    batches = BlockBatches(packs, real, drawn, batch=config.batch_size,
                           real_share=config.real_share, seed=config.seed, start=start,
                           steps=config.steps)
    return DataLoader(BlockDataset(packs, vocab, config.augment), batch_sampler=batches,
                      num_workers=config.workers, collate_fn=collate,
                      pin_memory=torch.device(config.device).type == "cuda",
                      prefetch_factor=4 if config.workers else None)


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
    blocks = training_blocks(config, vocab, network.max_length)
    val_packs = PackSet([Path(config.val)])
    val_blocks = validation_blocks(val_packs, config.val_blocks)

    torch.manual_seed(config.seed)
    last = run / "last.pt"
    trainer = Trainer(config, network, device, config.pretrained and not last.is_file())
    model, optimizer = trainer.model, trainer.optimizer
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
    loader = make_loader(config, blocks, vocab, step)

    def save(name: str) -> None:
        partial = run / f"{name}.tmp"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "input_version": INPUT_VERSION, "network": asdict(network),
                    "vocab": vocab.chars, "step": step,
                    "steps": config.steps, "best": best}, partial)
        partial.replace(run / f"{name}.pt")

    summary: dict[str, float] = {}
    model.train()
    started, finite, done = time.monotonic(), torch.ones((), dtype=torch.bool, device=device), 0
    with GpuMonitor() as monitor:
        for batch in loader:
            loss, norm = trainer.step(
                batch, step, config.lr * lr_factor(step, config.steps, config.warmup_steps))
            # Read from the GPU only when logging: waiting for it every step costs speed.
            finite &= torch.isfinite(loss) & torch.isfinite(norm)
            done += len(batch[0])
            step += 1
            ends_round = step % config.round_steps == 0 or step == config.steps
            if step % config.log_every == 0 or ends_round:
                if not finite:
                    raise FloatingPointError(f"The loss or its gradient broke before step {step}")
            if step % config.log_every == 0:
                now = time.monotonic()
                entry = {"step": step, "loss": round(loss.item(), 4),
                         "lr": optimizer.param_groups[0]["lr"],
                         "blocks_per_s": round(done / max(1e-6, now - started), 1),
                         **monitor.summary(started, now)}
                _log(run, entry)
                logger.info("%s", entry)
                started, done = time.monotonic(), 0
            if ends_round:
                save("last")  # First, so that a crash while scoring loses nothing.
                summary = validate(model, vocab, val_packs, val_blocks)
                _log(run, {"step": step, "validation": summary})
                logger.info("step %d validation %s", step, summary)
                if summary["cer"] < best:
                    best = summary["cer"]
                    save("best")
                    save("last")
                started, done = time.monotonic(), 0
    return summary
