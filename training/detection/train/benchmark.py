"""How fast can this GPU train? Times the real training step in several setups (D10).

Every measurement runs in fresh processes, one per model, on real training
crops. Two or more models in one measurement train **side by side** on the
same GPU, each timed while the others are training too. Compare setups by pages
per second; GPU power only shows how much room may be left.

By default each process repeats a few batches kept in memory, which shows
what the GPU can do. ``from_loader`` reads new pages all the time, as
training does, which shows whether the CPU keeps up.

Nothing is saved except the results: the weights are random and thrown away.
"""

from __future__ import annotations

import itertools
import logging
import multiprocessing as mp
import os
import subprocess
import threading
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from multiprocessing.connection import Connection, wait
from multiprocessing.sharedctypes import RawArray, RawValue
from pathlib import Path

import torch

from .data import training_records, with_hard_pages
from .hints import read_hints
from .loop import TrainConfig, Trainer, make_loader, raise_open_file_limit

logger = logging.getLogger(__name__)

VARIANTS: dict[str, dict[str, bool]] = {
    "plain": {"compile": False, "fused": False},
    "fused": {"compile": False, "fused": True},
    "compile": {"compile": True, "fused": False},
    "fast": {"compile": True, "fused": True},
}
"""Speed settings by name, as :class:`TrainConfig` fields."""

KEPT_BATCHES = 4
PREFETCH = 2
"""Batches each DataLoader worker reads ahead (PyTorch's default)."""
_QUEUED_STEPS = 2


@dataclass(frozen=True)
class Setup:
    """One measurement: these backbones, side by side if there are several."""

    backbones: tuple[str, ...]
    batch_size: int
    variant: str


@dataclass
class ModelSpeed:
    """What one training process measured."""

    backbone: str
    pages_per_s: float = 0.0
    memory_gb: float = 0.0
    """Most GPU memory PyTorch held for this process."""
    error: str | None = None
    started: float | None = None
    """Start and end of the timed part (``time.monotonic``)."""
    ended: float | None = None


def plan(backbones: list[str], batch_sizes: list[int], variants: list[str],
         together: bool) -> list[Setup]:
    """The setups to measure: each backbone alone, then (``together``) all at once."""
    groups = [(name,) for name in backbones]
    if together:
        groups.append(tuple(backbones))
    return [Setup(group, size, variant) for group in groups for size in batch_sizes
            for variant in variants]


def _batches(config: TrainConfig, from_loader: bool) -> Iterator[tuple]:
    """Endless batches: new ones, or :data:`KEPT_BATCHES` repeated."""
    items = training_records(Path(config.data_dir), synthetic=config.synthetic,
                             skip_unlabelled_ends=config.skip_unlabelled_ends)
    hints = read_hints(Path(config.hints)) if config.hints else {}
    loader = make_loader(config, with_hard_pages(items, hints, config.hard_repeat), hints)
    if len(loader) == 0:
        raise ValueError(f"{len(items)} training pages under {config.data_dir}: fewer than "
                         f"one batch of {config.batch_size}")
    if from_loader:
        while True:
            yield from loader
    else:
        yield from itertools.cycle(list(itertools.islice(loader, KEPT_BATCHES)))


class Together:
    """Lets models in separate processes be timed over the same period.

    Nobody ever blocks: a model that is ready, or has been timed, keeps
    training until the others are too. So each is timed with the others at
    work, page buffers don't fill up during a wait, and one that dies can't
    leave the rest hanging. Plain shared memory, no locks to die holding.
    """

    def __init__(self, count: int) -> None:
        self._ready = RawArray("b", count)
        self._timed = RawArray("b", count)
        self._failed = RawValue("b", 0)

    def ready(self, index: int) -> None:
        """Model ``index`` has warmed up."""
        self._ready[index] = 1

    def timed(self, index: int) -> None:
        """Model ``index`` has its measurement."""
        self._timed[index] = 1

    def fail(self) -> None:
        """One model can't go on: the others stop at their next step."""
        self._failed.value = 1

    @property
    def failed(self) -> bool:
        """Whether a model has failed."""
        return bool(self._failed.value)

    @property
    def all_ready(self) -> bool:
        """Whether every model has warmed up."""
        return all(self._ready)

    @property
    def all_timed(self) -> bool:
        """Whether every model has its measurement."""
        return all(self._timed)


class PartnerFailedError(RuntimeError):
    """Another model of the same setup failed, so this measurement is void."""


def _time_steps(config: TrainConfig, seconds: float, warmup: int, from_loader: bool,
                together: Together, index: int) -> ModelSpeed:
    """Warm up, then time ``seconds`` of training while every other model trains too."""
    on_gpu = torch.device(config.device).type == "cuda"
    trainer = Trainer(config)
    batches = _batches(config, from_loader)
    queued: list = []

    def step() -> None:
        if together.failed:
            raise PartnerFailedError
        trainer.step(next(batches), 0.0)
        if on_gpu:
            # Stay a little ahead of the GPU, not many steps ahead.
            queued.append(torch.cuda.current_stream().record_event())
            if len(queued) > _QUEUED_STEPS:
                queued.pop(0).synchronize()

    def now() -> float:
        if on_gpu:
            torch.cuda.synchronize()
        return time.monotonic()   # the same clock in every process

    for _ in range(warmup):
        step()
    if from_loader:
        # Throw away the pages read ahead while the network was compiled: they would
        # count as speed that the CPU can't keep up.
        for _ in range(PREFETCH * config.workers):
            next(batches)
    together.ready(index)
    while not together.all_ready:
        step()
    started, steps = now(), 0
    while time.monotonic() - started < seconds:
        step()
        steps += 1
    ended = now()
    together.timed(index)
    while not together.all_timed:
        step()
    memory = torch.cuda.max_memory_reserved() / 1e9 if on_gpu else 0.0
    return ModelSpeed(config.model.backbone,
                      round(steps * config.batch_size / (ended - started), 1),
                      round(memory, 1), started=started, ended=ended)


def _child(config: TrainConfig, seconds: float, warmup: int, from_loader: bool,
           together: Together, index: int, results: Connection) -> None:
    """One training process: sends a :class:`ModelSpeed`, also when it fails."""
    raise_open_file_limit()
    name = config.model.backbone
    try:
        speed = _time_steps(config, seconds, warmup, from_loader, together, index)
    except PartnerFailedError:
        speed = ModelSpeed(name, error="stopped: another model in this setup failed")
    except torch.cuda.OutOfMemoryError:
        together.fail()
        speed = ModelSpeed(name, error="out of GPU memory")
    except Exception as error:   # one bad setup must not end the whole benchmark
        logger.exception("%s failed", name)
        together.fail()
        speed = ModelSpeed(name, error=f"{type(error).__name__}: {str(error)[:300]}")
    results.send(speed)


class GpuMonitor:
    """Samples GPU power and memory with ``nvidia-smi`` while a block runs.

    Reads the GPU that training uses (the first one in ``CUDA_VISIBLE_DEVICES``,
    if set). Without ``nvidia-smi``, or where it doesn't report a
    number, the averages are ``None``.
    """

    QUERY = "power.draw,memory.used"

    def __init__(self) -> None:
        self._samples: list[tuple[float, str]] = []
        self._process: subprocess.Popen | None = None
        self._reader: threading.Thread | None = None

    def __enter__(self) -> GpuMonitor:
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip() or "0"
        try:
            self._process = subprocess.Popen(
                ["nvidia-smi", "-i", gpu, f"--query-gpu={self.QUERY}",
                 "--format=csv,noheader,nounits", "-lms", "500"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            return self
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        return self

    def _read(self) -> None:
        for line in self._process.stdout:
            self._samples.append((time.monotonic(), line))

    def __exit__(self, *_exc: object) -> None:
        if self._process is not None:
            self._process.terminate()
            self._process.wait()
            self._reader.join()
            self._process.stdout.close()

    def summary(self, start: float, end: float) -> dict[str, float | None]:
        """Mean power and most memory between two ``time.monotonic`` moments."""
        rows = [line.split(",") for when, line in self._samples if start <= when <= end]
        power, memory = ([_number(row[i]) for row in rows if len(row) == 2] for i in (0, 1))
        power = [value for value in power if value is not None]
        memory = [value for value in memory if value is not None]
        return {"power_w": round(sum(power) / len(power)) if power else None,
                "gpu_memory_gb": round(max(memory) * 2**20 / 1e9, 1) if memory else None}


def _number(text: str) -> float | None:
    """``nvidia-smi`` value, or ``None`` for texts like ``[N/A]``."""
    try:
        return float(text)
    except ValueError:
        return None


def config_for(setup: Setup, backbone: str, base: TrainConfig) -> TrainConfig:
    """``base`` with the backbone, batch size and speed settings of ``setup``."""
    return replace(base, batch_size=setup.batch_size, pretrained=False,
                   model=replace(base.model, backbone=backbone), **VARIANTS[setup.variant])


def measure(setup: Setup, base: TrainConfig, *, seconds: float = 20.0, warmup: int = 20,
            from_loader: bool = False) -> dict:
    """Time one :class:`Setup`; settings it doesn't name come from ``base``.

    Returns:
        The setup, each model's :class:`ModelSpeed`, the total pages per second
        (``None`` if any model failed) and the GPU's power and memory while
        all the models were being timed.
    """
    context = mp.get_context("spawn")
    together = Together(len(setup.backbones))
    processes, pipes = [], []
    with GpuMonitor() as monitor:
        for index, name in enumerate(setup.backbones):
            ours, theirs = context.Pipe(duplex=False)
            process = context.Process(target=_child, args=(
                config_for(setup, name, base), seconds, warmup, from_loader, together, index,
                theirs))
            process.start()
            theirs.close()   # so a process that dies closes the pipe
            processes.append(process)
            pipes.append(ours)
        speeds = _collect(setup, pipes, together)
        for process in processes:
            process.join()
    failed = any(speed.error for speed in speeds)
    gpu = {"power_w": None, "gpu_memory_gb": None} if failed else monitor.summary(
        max(speed.started for speed in speeds), min(speed.ended for speed in speeds))
    return {**asdict(setup), "from_loader": from_loader,
            "total_pages_per_s": None if failed else
            round(sum(speed.pages_per_s for speed in speeds), 1),
            **gpu, "models": [asdict(speed) for speed in speeds]}


def _collect(setup: Setup, pipes: list[Connection], together: Together) -> list[ModelSpeed]:
    """Each process's result, in order; one that died without a word counts as failed."""
    speeds: dict[int, ModelSpeed] = {}
    while len(speeds) < len(pipes):
        waiting = [pipe for i, pipe in enumerate(pipes) if i not in speeds]
        for pipe in wait(waiting):
            index = pipes.index(pipe)
            try:
                speeds[index] = pipe.recv()
            except EOFError:
                together.fail()   # or the others would train on, waiting for it
                speeds[index] = ModelSpeed(setup.backbones[index],
                                           error="the process was killed (out of RAM?)")
    return [speeds[i] for i in range(len(pipes))]


def format_row(result: dict) -> str:
    """One line for people: setup, speed, memory, power."""
    name = " + ".join(result["backbones"])
    head = f"{name:<30} batch {result['batch_size']:>4}  {result['variant']:<8}"
    errors = [f"{m['backbone']}: {m['error']}" for m in result["models"] if m["error"]]
    if errors:
        return f"{head} failed ({'; '.join(errors)})"
    each = " + ".join(f"{m['pages_per_s']:g}" for m in result["models"])
    memory = sum(m["memory_gb"] for m in result["models"])
    power = f"{result['power_w']} W" if result["power_w"] is not None else "power unknown"
    return (f"{head} {result['total_pages_per_s']:>7g} pages/s"
            f"{f' ({each})' if len(result['models']) > 1 else ''}  {memory:.1f} GB  {power}")
