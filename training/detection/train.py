"""Train the text detector (D10).

Designed for a rented GPU (RunPod) but runs anywhere, including CPU for
tests. One run lives in its own folder::

    <run>/config.json      the settings of the run
    <run>/metrics.jsonl    one line per log step and per validation
    <run>/last.pt          latest checkpoint (resumed automatically)
    <run>/best.pt          checkpoint with the best validation score

Optimiser AdamW, linear warm-up then cosine decay, bf16 autocast on CUDA.
Validation scores a fixed spread of validation pages with
:mod:`.evaluate`; ``best.pt`` follows its combined box/mask score.
"""

from __future__ import annotations

import json
import logging
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import AugmentConfig, PageDataset, collate, training_records, worker_init
from .evaluate import evaluate_pages, scores_as_dict, split_records
from .inference import predict
from .losses import LossConfig, detector_loss
from .model import DetectorConfig, TextDetector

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
    val_pages: int = 300
    """Validation pages scored after each epoch (a fixed spread over books)."""
    log_every: int = 50
    seed: int = 109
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


def save_checkpoint(path: Path, model: TextDetector, optimizer: torch.optim.Optimizer,
                    epoch: int, step: int, best: float, config: TrainConfig) -> None:
    """Write a checkpoint atomically (a ``.tmp`` file renamed into place)."""
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch, "step": step, "best": best,
                "model_config": asdict(model.config), "train_config": asdict(config)}, tmp)
    tmp.replace(path)


def load_model(path: Path, device: torch.device | str = "cpu") -> TextDetector:
    """A :class:`TextDetector` with the weights of checkpoint ``path``, in eval mode."""
    state = torch.load(path, map_location=device, weights_only=False)
    model = TextDetector(DetectorConfig(**state["model_config"]))
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def _log(run: Path, entry: dict) -> None:
    with (run / "metrics.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def validate(model: TextDetector, config: TrainConfig) -> dict:
    """Score ``config.val_pages`` validation pages."""
    base, records = split_records(Path(config.data_dir), "val", config.val_pages)
    long_side = config.augment.long_side
    scores = evaluate_pages(lambda g: predict(model, g, long_side=long_side,
                                              device=config.device), base, records)
    return scores_as_dict(scores)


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


def train(config: TrainConfig) -> dict:
    """Run (or resume) training; returns the last validation scores.

    Raises:
        ValueError: if there are no training pages.
    """
    raise_open_file_limit()
    run = Path(config.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    items = training_records(Path(config.data_dir), synthetic=config.synthetic)
    if config.limit_train is not None:
        items = random.Random(config.seed).sample(items, min(config.limit_train, len(items)))
    if not items:
        raise ValueError(f"No training pages under {config.data_dir}")
    dataset = PageDataset(items, config.augment, seed=config.seed, loss_config=config.loss)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True,
                        num_workers=config.workers, collate_fn=collate, drop_last=True,
                        worker_init_fn=worker_init,
                        pin_memory=device.type == "cuda",
                        persistent_workers=config.workers > 0)
    if len(loader) == 0:
        raise ValueError(f"{len(items)} pages is fewer than one batch of {config.batch_size}")
    model = TextDetector(config.model, pretrained=config.pretrained).to(device)
    if device.type == "cuda":
        # NHWC is several times faster for convolutions on recent GPUs.
        model = model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr,
                                  weight_decay=config.weight_decay)
    start_epoch, step, best = 0, 0, -1.0
    last = run / "last.pt"
    if last.is_file():
        state = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, step, best = state["epoch"] + 1, state["step"], state["best"]
        logger.info("Resumed from %s at epoch %d", last, start_epoch)
        # A fresh seed, so the resumed epochs don't replay epoch 0's order and crops.
        torch.manual_seed(config.seed * 1_000_003 + start_epoch)
    total = config.epochs * len(loader)
    use_bf16 = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    summary: dict = {}
    for epoch in range(start_epoch, config.epochs):
        model.train()
        started = time.time()
        for images, masks, boxes, targets in loader:
            for group in optimizer.param_groups:
                group["lr"] = config.lr * lr_factor(step, total, config.warmup_steps)
            images = images.to(device, non_blocking=True,
                               memory_format=torch.channels_last)
            masks = masks.to(device, non_blocking=True)
            targets = targets.to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(images)
            losses = detector_loss(out, boxes, masks, config.loss, targets)
            if not math.isfinite(float(losses["total"].detach())):
                raise FloatingPointError(f"Loss is not finite at step {step}: {losses}")
            optimizer.zero_grad(set_to_none=True)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            step += 1
            if step % config.log_every == 0:
                entry = {"step": step, "epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
                         **{k: round(float(v.detach()), 5) for k, v in losses.items()},
                         "pages_per_s": round(config.batch_size * config.log_every
                                              / max(1e-6, time.time() - started), 2)}
                started = time.time()
                _log(run, entry)
                logger.info("step %d %s", step, entry)
        summary = {"epoch": epoch, "step": step, **validate(model, config)}
        _log(run, {"validation": summary})
        logger.info("epoch %d validation %s", epoch, summary)
        if summary["score"] > best:
            best = summary["score"]
            save_checkpoint(run / "best.pt", model, optimizer, epoch, step, best, config)
        save_checkpoint(last, model, optimizer, epoch, step, best, config)
    return summary
