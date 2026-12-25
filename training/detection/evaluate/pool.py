"""Score pages in worker processes while the detector predicts in this one (D10)."""

from __future__ import annotations

import logging
import multiprocessing
import os
import threading
from collections.abc import Callable, Iterable, Iterator
from typing import Any

logger = logging.getLogger(__name__)

THREAD_LIMITS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
"""Set to 1 for the workers: one thread per CPU in each would swamp the machine."""

WAITING_PER_WORKER = 8
"""Pages predicted ahead per worker; each holds a page-sized mask in memory."""


def score_in_pool(score: Callable[[Any], Any], items: Iterable[Any], *, workers: int,
                  initializer: Callable[..., None], initargs: tuple = ()) -> Iterator[Any]:
    """Yield ``score(item)`` for every item, in order.

    ``items`` may be a generator that runs the detector: it is read only a
    little ahead of the scoring, so predicted masks don't pile up in memory.

    Args:
        score: Module-level function run on each item.
        items: What to score.
        workers: Spawned processes; 1 or less scores in this process.
        initializer: Called with ``initargs`` in every worker (or here) first.
        initargs: Its arguments.
    """
    if workers <= 1:
        initializer(*initargs)
        for item in items:
            yield score(item)
        return
    slots = threading.Semaphore(workers * WAITING_PER_WORKER)
    stopped = threading.Event()

    def throttled() -> Iterator[Any]:
        for item in items:
            slots.acquire()
            if stopped.is_set():
                return
            yield item

    saved = {name: os.environ.get(name) for name in THREAD_LIMITS}
    for name in THREAD_LIMITS:
        os.environ.setdefault(name, "1")
    try:
        with multiprocessing.get_context("spawn").Pool(workers, initializer, initargs) as pool:
            try:
                for n, result in enumerate(pool.imap(score, throttled()), 1):
                    slots.release()
                    yield result
                    if n % 500 == 0:
                        logger.info("Scored %d pages", n)
            finally:
                # Wake the feeding thread, or closing the pool waits for it forever.
                stopped.set()
                slots.release()
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
