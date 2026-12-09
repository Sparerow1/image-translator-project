"""Threaded pipeline worker.

Runs the (Qt-free) :class:`PipelineOrchestrator` off the GUI thread and emits
Qt signals for progress, per-region previews, completion, and failure
(``pyside6-ui`` "never block the GUI thread"). Supports a review pause: the
worker stops after translation, the UI lets the user edit regions, then
:meth:`resume` continues restore -> typeset -> export.
"""

from __future__ import annotations

import logging

from PySide6.QtCore import QObject, Signal, Slot

from ..errors import ImageTranslatorError
from ..pipeline.orchestrator import JobState, PipelineOrchestrator

logger = logging.getLogger(__name__)


class PipelineWorker(QObject):
    """Drives a pipeline run for one job on a worker thread."""

    progress = Signal(int, str)        # percent, stage/message
    region_ready = Signal(object)      # a TranslatedRegion
    review_ready = Signal(object)      # JobState (paused for review)
    finished = Signal(object)          # JobResult
    failed = Signal(str)               # user-facing message

    def __init__(self, orchestrator: PipelineOrchestrator, state: JobState, *,
                 review: bool) -> None:
        super().__init__()
        self._orchestrator = orchestrator
        self._state = state
        self._review = review
        self._cancelled = False

    def cancel(self) -> None:
        """Request cancellation; the run stops at the next stage boundary."""
        self._cancelled = True

    @Slot()
    def run(self) -> None:
        """Run pre-review stages, then pause for review or continue."""
        try:
            for result in self._orchestrator.run_pre_review(self._state):
                if self._cancelled:
                    return
                self.progress.emit(result.percent, result.message or result.stage)
                if result.region is not None:
                    self.region_ready.emit(result.region)
            if self._review:
                self.review_ready.emit(self._state)
                return
            self._run_post()
        except ImageTranslatorError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # pragma: no cover - defensive UI guard
            logger.exception("Unexpected pipeline failure")
            self.failed.emit(f"Unexpected error: {exc}")

    @Slot()
    def resume(self) -> None:
        """Continue restore -> typeset -> export after review edits."""
        try:
            self._run_post()
        except ImageTranslatorError as exc:
            self.failed.emit(str(exc))

    def _run_post(self) -> None:
        for result in self._orchestrator.resume_post_review(self._state):
            if self._cancelled:
                return
            self.progress.emit(result.percent, result.message or result.stage)
        self.finished.emit(self._state.result)
