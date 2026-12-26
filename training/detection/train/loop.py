"""Train the text detector (D10).

Designed for a rented GPU (RunPod) but runs anywhere, including CPU for
tests. One run lives in its own folder::

    <run>/config.json      the settings of the run
    <run>/metrics.jsonl    one line per log step and per validation
    <run>/last.pt          latest checkpoint (resumed automatically)
    <run>/best.pt          checkpoint with the best validation score
    <run>/rounds/round-NN.pt   the weights after every epoch (no optimiser state)

Optimiser AdamW, linear warm-up then cosine decay, bf16 autocast on CUDA.
Validation (:mod:`training.detection.evaluate.validation`) scores the pages of the
validation books; ``best.pt`` follows the score named by ``select_by``.

A new run can start from another run's weights (``init_from``: weights
only, with a fresh optimiser and schedule) and can use page hints
(:mod:`training.detection.train.hints`): ignore regions for unlabelled text and hard pages shown
``hard_repeat`` times per epoch.
"""

from __future__ import annotations

import json
import logging
import math
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..evaluate.validation import validate_detector
from ..model.inference import predict
from ..model.losses import LossConfig, detector_loss
from ..model.network import DetectorConfig, TextDetector
from .data import (
    AugmentConfig,
    PageDataset,
    collate,
    training_records,
    with_hard_pages,
    worker_init,
)
from .hints import PageHint, read_hints

logger = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    """Settings of a training run (saved to ``config.json``)."""

    data_dir: str
    run_dir: str
    epochs: int = 30
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_steps: int = 500
    workers: int = 8
    pretrained: bool = True
    synthetic: bool = True
    limit_train: int | None = None
    """Use only this many training pages (smoke runs)."""
    val_pages: int | None = None
    """Real validation pages scored after each epoch, spread evenly over the
    books (``None`` = all). The hard pages are always all scored."""
    val_hints: str | None = None
    """Page hints of the validation books: unlabelled text isn't held against a round."""
    val_workers: int = 1
    """Processes that score validation pages."""
    max_stray: float | None = None
    """Most erased art pixels per real page for a round to count as good
    (``erase_score``); ``None`` = CTD's level."""
    log_every: int = 50
    seed: int = 109
    init_from: str | None = None
    """Checkpoint whose weights start a new run (ignored when resuming)."""
    hints: str | None = None
    """Page hints file (:mod:`training.detection.train.hints`); ``None`` = no ignore regions."""
    hard_repeat: int = 1
    """How many times per epoch a page the hints mark hard is shown."""
    skip_unlabelled_ends: bool = False
    """Leave out cover, contents and publisher pages without labels."""
    select_by: str = "erase_score"
    """Validation key that picks ``best.pt``: ``erase_score``, ``score`` or ``score_v2``."""
    compile: bool = False
    """Run the network through ``torch.compile`` (slow first steps, then faster)."""
    fused: bool = False
    """AdamW's single-kernel update (same maths)."""
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    model: DetectorConfig = field(default_factory=DetectorConfig)
    loss: LossConfig = field(default_factory=LossConfig)


def lr_factor(step: int, total: int, warmup: int) -> float:
    """Multiplier of the base learning rate: linear warm-up, then cosine to 1%."""
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress))


SELECT_KEYS = ("erase_score", "score", "score_v2")


def init_weights(model: TextDetector, path: Path, device: torch.device | str) -> None:
    """Load the weights of checkpoint ``path`` into ``model`` (no optimiser state).

    Raises:
        ValueError: if the checkpoint's network settings differ from ``model``'s.
    """
    state = torch.load(path, map_location=device, weights_only=False)
    if DetectorConfig(**state["model_config"]) != model.config:
        raise ValueError(f"{path} has network settings {state['model_config']}, "
                         f"this run has {asdict(model.config)}")
    model.load_state_dict(state["model"])


def save_checkpoint(path: Path, model: TextDetector, optimizer: torch.optim.Optimizer,
                    epoch: int, step: int, best: float, config: TrainConfig) -> None:
    """Write a checkpoint atomically (a ``.tmp`` file renamed into place)."""
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch, "step": step, "best": best,
                "model_config": asdict(model.config), "train_config": asdict(config)}, tmp)
    tmp.replace(path)


def save_round(run: Path, model: TextDetector, epoch: int, step: int,
               config: TrainConfig) -> Path:
    """Keep the weights after ``epoch`` (0-based) as ``rounds/round-NN.pt`` (1-based)."""
    path = run / "rounds" / f"round-{epoch + 1:02d}.pt"
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "epoch": epoch, "step": step,
                "model_config": asdict(model.config), "train_config": asdict(config)}, tmp)
    tmp.replace(path)
    return path


def load_model(path: Path, device: torch.device | str = "cpu") -> TextDetector:
    """A :class:`TextDetector` with the weights of checkpoint ``path``, in eval mode."""
    state = torch.load(path, map_location=device, weights_only=False)
    model = TextDetector(DetectorConfig(**state["model_config"]))
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def make_loader(config: TrainConfig, items: list, hints: dict[str, PageHint]) -> DataLoader:
    """Shuffled batches of random crops of ``items`` (:func:`training_records`)."""
    dataset = PageDataset(items, config.augment, seed=config.seed, loss_config=config.loss,
                          hints=hints)
    return DataLoader(dataset, batch_size=config.batch_size, shuffle=True,
                      num_workers=config.workers, collate_fn=collate, drop_last=True,
                      worker_init_fn=worker_init,
                      pin_memory=torch.device(config.device).type == "cuda",
                      persistent_workers=config.workers > 0)


class Trainer:
    """The network, its optimiser and one training step.

    Shared by :func:`train` and the speed benchmark, so that the benchmark
    times the real step.

    Attributes:
        model: The network. With ``config.compile`` the compiled version shares
            its weights, so checkpoints and validation always use this one.
        optimizer: AdamW.
    """

    def __init__(self, config: TrainConfig) -> None:
        self.config = config
        self.device = torch.device(config.device)
        on_gpu = self.device.type == "cuda"
        model = TextDetector(config.model, pretrained=config.pretrained).to(self.device)
        if on_gpu:
            # NHWC is several times faster for convolutions on recent GPUs.
            model = model.to(memory_format=torch.channels_last)
            torch.backends.cudnn.benchmark = True
        self.model = model
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr,
                                           weight_decay=config.weight_decay,
                                           fused=True if config.fused else None)
        self._forward: Callable = torch.compile(model) if config.compile else model
        self._use_bf16 = on_gpu

    def step(self, batch: tuple, lr: float) -> dict[str, torch.Tensor]:
        """Learn from one :func:`~training.detection.train.data.collate` batch.

        Returns:
            The losses and ``grad_norm`` (before clipping), still on the device:
            reading one waits for the GPU.
        """
        images, masks, boxes, targets = batch
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        images = images.to(self.device, non_blocking=True, memory_format=torch.channels_last)
        masks = masks.to(self.device, non_blocking=True)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self._use_bf16):
            out = self._forward(images)
        losses = detector_loss(out, boxes, masks, self.config.loss, targets)
        self.optimizer.zero_grad(set_to_none=True)
        losses["total"].backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
        self.optimizer.step()
        return {name: loss.detach() for name, loss in losses.items()} | {"grad_norm": grad_norm}


def _log(run: Path, entry: dict) -> None:
    with (run / "metrics.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def validate(model: TextDetector, config: TrainConfig) -> dict:
    """Score the model on the validation books (:func:`validate_detector`)."""
    long_side = config.augment.long_side
    return validate_detector(
        lambda g: predict(model, g, long_side=long_side, device=config.device),
        Path(config.data_dir), pages=config.val_pages,
        hints=read_hints(Path(config.val_hints)) if config.val_hints else None,
        max_stray=config.max_stray, workers=config.val_workers)


def raise_open_file_limit(target: int = 65536) -> None:
    """Raise this process's open-file limit towards ``target`` (Linux/macOS).

    DataLoader workers pass batches as file descriptors; with many workers
    the common default of 1024 runs out ("received 0 items of ancdata").
    """
    try:
        import resource
    except ImportError:  # Windows: no such limit
        return
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    wanted = target if hard == resource.RLIM_INFINITY else min(target, hard)
    if soft != resource.RLIM_INFINITY and soft < wanted:
        resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))


def _check_same_selection(last: Path, config: TrainConfig) -> None:
    """Refuse to resume another network, or when the saved best score isn't
    comparable with new ones."""
    state = torch.load(last, map_location="cpu", weights_only=False)
    if "model_config" in state and DetectorConfig(**state["model_config"]) != config.model:
        raise ValueError(f"{last} has network settings {state['model_config']}, this run has "
                         f"{asdict(config.model)}: use another run folder")
    saved = state["train_config"]
    before = {"select_by": saved.get("select_by", "score")}   # det-v1 had no choice
    # Runs older than a setting don't have it: nothing to compare.
    before |= {key: saved[key] for key in ("val_pages", "max_stray") if key in saved}
    if "val_hints" in saved:
        before["val_hints"] = bool(saved["val_hints"])   # the file may have moved
    for key, old in before.items():
        new = bool(config.val_hints) if key == "val_hints" else getattr(config, key)
        if old != new:
            raise ValueError(f"{last} picked its best round with {key}={old!r}, not {new!r}: "
                             f"resume with the same {key}")


def _check_finite(finite: torch.Tensor, step: int) -> None:
    """Stop the run if any loss or gradient since the round began was NaN or infinite."""
    if not bool(finite):
        raise FloatingPointError(f"Loss or gradient is not finite at or before step {step}")


def train(config: TrainConfig) -> dict:
    """Run (or resume) training; returns the last validation scores.

    Raises:
        ValueError: if there are no training pages, or the run being resumed
            has another network or picked its best round another way.
        FloatingPointError: if the loss or gradient stops being finite (checked every
            ``log_every`` steps and before a round is saved).
        OSError: if a hints file can't be read.
    """
    if config.select_by not in SELECT_KEYS:
        raise ValueError(f"select_by must be one of {SELECT_KEYS}, got {config.select_by!r}")
    if config.val_hints:
        read_hints(Path(config.val_hints))   # a bad file fails now, not after an epoch
    raise_open_file_limit()
    run = Path(config.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    last = run / "last.pt"
    if last.is_file():   # before config.json is overwritten
        _check_same_selection(last, config)
    (run / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    items = training_records(Path(config.data_dir), synthetic=config.synthetic,
                             skip_unlabelled_ends=config.skip_unlabelled_ends)
    if config.limit_train is not None:
        items = random.Random(config.seed).sample(items, min(config.limit_train, len(items)))
    if not items:
        raise ValueError(f"No training pages under {config.data_dir}")
    hints = read_hints(Path(config.hints)) if config.hints else {}
    if hints:
        items = with_hard_pages(items, hints, config.hard_repeat)
        logger.info("Hints for %d pages; %d training items with hard pages repeated",
                    len(hints), len(items))
    loader = make_loader(config, items, hints)
    if len(loader) == 0:
        raise ValueError(f"{len(items)} pages is fewer than one batch of {config.batch_size}")
    trainer = Trainer(config)
    model, optimizer = trainer.model, trainer.optimizer
    start_epoch, step, best = 0, 0, -math.inf
    if last.is_file():
        state = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        for group in state["optimizer"]["param_groups"]:
            group["fused"] = True if config.fused else None   # this run's choice, not the old one
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, step, best = state["epoch"] + 1, state["step"], state["best"]
        logger.info("Resumed from %s at epoch %d", last, start_epoch)
        # A fresh seed, so the resumed epochs don't replay epoch 0's order and crops.
        torch.manual_seed(config.seed * 1_000_003 + start_epoch)
    elif config.init_from:
        init_weights(model, Path(config.init_from), device)
        logger.info("Started from the weights of %s", config.init_from)
    total = config.epochs * len(loader)
    summary: dict = {}
    for epoch in range(start_epoch, config.epochs):
        model.train()
        started = time.time()
        # Kept on the GPU: reading the loss every step would make the CPU wait each time.
        finite = torch.ones((), dtype=torch.bool, device=device)
        for batch in loader:
            losses = trainer.step(batch, config.lr * lr_factor(step, total, config.warmup_steps))
            # A finite loss can still have a NaN gradient, which ruins the weights.
            finite &= torch.isfinite(losses["total"]) & torch.isfinite(losses["grad_norm"])
            step += 1
            if step % config.log_every == 0:
                _check_finite(finite, step)
                entry = {"step": step, "epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
                         **{k: round(float(v), 5) for k, v in losses.items()},
                         "pages_per_s": round(config.batch_size * config.log_every
                                              / max(1e-6, time.time() - started), 2)}
                started = time.time()
                _log(run, entry)
                logger.info("step %d %s", step, entry)
        _check_finite(finite, step)   # never save a broken round
        # Saved before validation, so a crash while scoring can't lose the round.
        save_round(run, model, epoch, step, config)
        summary = {"epoch": epoch, "round": epoch + 1, "step": step, **validate(model, config)}
        _log(run, {"validation": summary})
        logger.info("epoch %d validation %s", epoch, summary)
        if summary[config.select_by] > best:
            best = summary[config.select_by]
            save_checkpoint(run / "best.pt", model, optimizer, epoch, step, best, config)
        save_checkpoint(last, model, optimizer, epoch, step, best, config)
    return summary
