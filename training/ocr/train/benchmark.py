"""How fast does this GPU train the OCR network, and how full is it, at each batch size?

Runs the real training step on real blocks; the weights are random and thrown away. Compare
setups by blocks per second. Power shows how busy the GPU is, but a batch that needs almost all
memory can draw as much and learn no faster.
"""

from __future__ import annotations

import gc
import itertools
import time
from collections.abc import Iterator, Sequence
from dataclasses import replace

import torch

from training.detection.train.benchmark import GpuMonitor

from ..model.network import OcrConfig
from ..model.vocab import Vocab
from .loop import TrainConfig, Trainer, make_loader, open_device, training_blocks

KEPT_BATCHES = 32
"""Batches repeated without ``from_loader``. Their sizes differ a lot, so the timing always
covers all of them, as often each."""
WARMUP_STEPS = 10
_SYNC_STEPS = 4


def _time(config: TrainConfig, blocks: tuple, vocab: Vocab, device: torch.device,
          seconds: float, from_loader: bool) -> dict:
    network = OcrConfig(vocab=len(vocab), **config.network)
    trainer = Trainer(config, network, device, pretrained=False)
    loader = make_loader(config, blocks, vocab, 0)
    kept = [] if from_loader else list(itertools.islice(loader, KEPT_BATCHES))
    batches = iter(loader) if from_loader else itertools.cycle(kept)
    # Every kept batch comes up in warm-up, so the memory is claimed before the timing.
    warmup = max(WARMUP_STEPS, len(kept))
    for step in range(warmup):
        trainer.step(next(batches), step, 0.0)[0].item()
    rounds = len(kept) or _SYNC_STEPS
    done, steps, started = 0, 0, time.monotonic()
    with GpuMonitor() as monitor:
        while (now := time.monotonic()) - started < seconds or not steps:
            for _ in range(rounds):
                batch = next(batches)
                loss, _ = trainer.step(batch, warmup + steps, 0.0)
                done, steps = done + len(batch[0]), steps + 1
                if steps % _SYNC_STEPS == 0:
                    loss.item()  # Waits for the GPU, so it never runs far ahead of the clock.
            loss.item()
        used = monitor.summary(started, now)
    return {"blocks_per_s": round(done / (now - started), 1),
            "steps_per_s": round(steps / (now - started), 2), **used}


def measure(config: TrainConfig, batch_sizes: Sequence[int], seconds: float = 20.0,
            from_loader: bool = False) -> Iterator[dict]:
    """Time training at each batch size.

    Args:
        config: Data, device and speed settings; its batch size is ignored.
        seconds: Length of the timed part, after a warm-up.
        from_loader: Load new blocks all the time, as training does. Otherwise a few batches
            repeat, which shows what the GPU alone can do.

    Yields:
        ``batch_size``, ``blocks_per_s``, ``steps_per_s``, ``power_w`` (mean) and
        ``gpu_memory_gb`` (most), or ``error`` if the batch doesn't fit in the GPU's memory.
    """
    device = open_device(config.device)
    vocab = Vocab(config.vocab)
    blocks = training_blocks(config, vocab, OcrConfig(vocab=1, **config.network).max_length)
    for size in batch_sizes:
        result = {"batch_size": size, "from_loader": from_loader}
        try:
            result |= _time(replace(config, batch_size=size), blocks, vocab, device, seconds,
                            from_loader)
        except torch.cuda.OutOfMemoryError:
            result["error"] = "does not fit in the GPU's memory"
        yield result
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
