"""MainWindow: composes JobQueue, ImageCanvas, ReviewPanel, and Settings.

Phase 1 skeleton (content-type toggle that locks the source language, model
registry-driven settings, keyring) plus Phase 4 review editor. Pipeline work
runs on a :class:`PipelineWorker` thread; the window only wires signals
(``pyside6-ui``).
"""

from __future__ import annotations

import logging
import shutil
import uuid
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from ..config import AppConfig
from ..errors import ProviderUnavailableError
from ..models.enums import SOURCE_LANG, RegionKind, TargetLang
from ..models.job import JobResult, TranslationJob
from ..models.translation import GlossaryEntry
from ..pipeline.orchestrator import JobState, PipelineOrchestrator
from ..rag.workspace import SeriesWorkspace
from ..services.pipeline_service import PipelineService
from .glossary_dialog import GlossaryBanner, GlossaryDialog
from .image_canvas import ImageCanvas
from .job_queue import JobQueue
from .review_panel import ReviewPanel
from .settings_dialog import SettingsDialog
from .worker import PipelineWorker

logger = logging.getLogger(__name__)

OrchestratorFactory = Callable[[TranslationJob], PipelineOrchestrator]

# Errors a glossary workspace call can raise (see glossary_dialog).
_WORKSPACE_ERRORS = (ProviderUnavailableError, RuntimeError, OSError, ValueError)


class MainWindow(QMainWindow):
    """Top-level application window."""

    resume_requested = Signal()

    def __init__(self, *, config: AppConfig | None = None,
                 service: PipelineService | None = None,
                 orchestrator_factory: OrchestratorFactory | None = None) -> None:
        super().__init__()
        self.setWindowTitle("Image Translator")
        self.setMinimumSize(900, 600)
        self._config = config or AppConfig.load()
        self._service = service or PipelineService(self._config)
        self._orchestrator_factory = orchestrator_factory

        self._pages: list[Path] = []
        self._output_dir: Path | None = None
        self._state: JobState | None = None
        self._result: JobResult | None = None
        self.last_job_finished = False
        self.last_error: str | None = None

        self._thread: QThread | None = None
        self._worker: PipelineWorker | None = None
        # The running/last job and its glossary workspace (None without RAG).
        self._job: TranslationJob | None = None
        self._job_workspace: SeriesWorkspace | None = None

        self._build_ui()

    # --- UI construction --------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        outer = QVBoxLayout(central)
        outer.addLayout(self._build_controls())
        self.glossary_banner = GlossaryBanner()
        self.glossary_banner.approve_all_requested.connect(self.approve_job_glossary)
        self.glossary_banner.review_requested.connect(
            lambda: self.open_glossary(self._job.series_slug if self._job else None))
        outer.addWidget(self.glossary_banner)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.job_queue = JobQueue()
        self.job_queue.page_activated.connect(self._on_page_activated)
        splitter.addWidget(self.job_queue)

        self.canvas = ImageCanvas()
        self.canvas.region_selected.connect(self._on_canvas_region_selected)
        splitter.addWidget(self.canvas)

        self.review_panel = ReviewPanel()
        self.review_panel.region_picked.connect(self.canvas.select_region)
        self.review_panel.applied.connect(self._on_review_applied)
        self.review_panel.sfx_toggled.connect(self._on_sfx_toggled)
        splitter.addWidget(self.review_panel)
        splitter.setStretchFactor(1, 1)
        outer.addWidget(splitter, 1)

        self.setCentralWidget(central)
        self._progress = QProgressBar()
        status = QStatusBar()
        status.addPermanentWidget(self._progress)
        self.setStatusBar(status)

    def _build_controls(self) -> QHBoxLayout:
        row = QHBoxLayout()
        # Source is fixed (Japanese manga); shown for orientation, not editable.
        self.source_label = QLabel(f"source: {SOURCE_LANG.value.upper()}")
        row.addWidget(self.source_label)

        self.target_combo = QComboBox()
        self.target_combo.addItems([TargetLang.ZH.value, TargetLang.EN.value])
        self.target_combo.setCurrentText(self._config.target_lang.value)
        row.addWidget(QLabel("→"))
        row.addWidget(self.target_combo)

        self.series_edit = QLineEdit("default")
        self.series_edit.setPlaceholderText("Series name")
        row.addWidget(QLabel("Series"))
        row.addWidget(self.series_edit)

        self.import_btn = QPushButton("Import…")
        self.import_btn.clicked.connect(self._on_import)
        row.addWidget(self.import_btn)
        self.translate_btn = QPushButton("Translate")
        self.translate_btn.clicked.connect(lambda: self.start_translation())
        row.addWidget(self.translate_btn)
        self.continue_btn = QPushButton("Continue (after review)")
        self.continue_btn.clicked.connect(self._on_continue)
        self.continue_btn.setEnabled(False)
        row.addWidget(self.continue_btn)
        self.settings_btn = QPushButton("Settings…")
        self.settings_btn.clicked.connect(self._open_settings)
        row.addWidget(self.settings_btn)
        row.addStretch(1)
        return row

    # --- public API (also used by tests) ----------------------------------
    def set_target_lang(self, target_lang: str) -> None:
        self.target_combo.setCurrentText(TargetLang(target_lang).value)

    def set_output_dir(self, path: Path) -> None:
        self._output_dir = Path(path)

    def open_image(self, path: Path) -> None:
        """Import a single image as the current job."""
        self.open_images([Path(path)])

    def open_images(self, paths: list[Path]) -> None:
        """Import up to 10 images as the current job."""
        self._pages = [Path(p) for p in paths][:10]
        self.job_queue.set_pages(self._pages)
        if self._pages:
            self.canvas.load_image(self._pages[0])

    def start_translation(self, *, target_lang: str | None = None) -> None:
        """Build a job from the UI state and run the pipeline on a thread."""
        if not self._pages:
            QMessageBox.warning(self, "No images", "Import at least one image first.")
            return
        if target_lang is not None:
            self.set_target_lang(target_lang)
        self.last_job_finished = False
        self.last_error = None
        self.glossary_banner.set_count(0)
        job = self._build_job()
        try:
            orchestrator = self._make_orchestrator(job)
        except Exception as exc:  # provider/registry wiring failure
            self._on_failed(str(exc))
            return
        self._job = job
        self._job_workspace = orchestrator.workspace
        self._state = orchestrator.create_state(job, self._config.models)
        self._start_worker(orchestrator, self._state, review=job.review_enabled)

    def export_current(self, path: Path) -> Path:
        """Copy the finished output for the first page to ``path``."""
        if self._result is None or not self._result.output_paths:
            raise RuntimeError("No completed job to export")
        source = self._result.output_paths[0]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, path)
        return path

    # --- job wiring -------------------------------------------------------
    def _build_job(self) -> TranslationJob:
        return TranslationJob(
            job_id=uuid.uuid4().hex[:8],
            target_lang=TargetLang(self.target_combo.currentText()),
            image_paths=list(self._pages),
            series_slug=self.series_edit.text().strip() or "default",
            translate_sfx=self._config.translate_sfx,
            output_dir=self._output_dir,
            review_enabled=self._config.review_before_render,
        )

    def _make_orchestrator(self, job: TranslationJob) -> PipelineOrchestrator:
        if self._orchestrator_factory is not None:
            return self._orchestrator_factory(job)
        return self._service.create_orchestrator(job)

    def _start_worker(self, orchestrator: PipelineOrchestrator, state: JobState, *,
                      review: bool) -> None:
        self._set_busy(True)
        self._thread = QThread(self)
        self._worker = PipelineWorker(orchestrator, state, review=review)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.region_ready.connect(self._on_region_ready)
        self._worker.review_ready.connect(self._on_review_ready)
        self._worker.finished.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self.resume_requested.connect(self._worker.resume)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.start()

    # --- slots ------------------------------------------------------------
    def _on_progress(self, percent: int, message: str) -> None:
        self._progress.setValue(percent)
        self.statusBar().showMessage(message)

    def _on_region_ready(self, region) -> None:
        self.canvas.add_region(region.region)

    def _on_review_ready(self, state: JobState) -> None:
        self._state = state
        self.continue_btn.setEnabled(True)
        self._set_busy(False)
        if state.pages:
            self.review_panel.set_regions(state.pages[0].translated)
            self.canvas.set_regions(state.pages[0].regions)
        self.statusBar().showMessage("Review the translations, then Continue.")
        self._update_glossary_banner()

    def _on_continue(self) -> None:
        self.continue_btn.setEnabled(False)
        self._set_busy(True)
        self.resume_requested.emit()

    def _on_finished(self, result: JobResult) -> None:
        self._result = result
        self.last_job_finished = True
        self._set_busy(False)
        self._progress.setValue(100)
        self.statusBar().showMessage(
            f"Done — {result.total_regions} regions, "
            f"{result.flagged_regions} flagged, "
            f"{len(result.output_paths)} exported.")
        self._update_glossary_banner()

    def _on_failed(self, message: str) -> None:
        self.last_error = message
        self._set_busy(False)
        QMessageBox.critical(self, "Translation failed", message)

    def _on_page_activated(self, path: Path) -> None:
        self.canvas.load_image(path)

    def _on_canvas_region_selected(self, region_id: int) -> None:
        self.review_panel.select(region_id)

    def _on_review_applied(self, region_id: int, ocr_text: str, translation: str
                           ) -> None:
        if self._state is None:
            return
        for page in self._state.pages:
            for i, tr in enumerate(page.translated):
                if tr.region_id == region_id:
                    from dataclasses import replace

                    from ..models.regions import OCRResult, TranslationResult
                    page.translated[i] = replace(
                        tr, ocr=OCRResult(text=ocr_text, confidence=tr.ocr.confidence),
                        translation=TranslationResult(text=translation),
                        needs_review=False)
                    return

    def _on_sfx_toggled(self, region_id: int, is_sfx: bool) -> None:
        kind = RegionKind.SFX if is_sfx else RegionKind.DIALOGUE
        self.canvas.set_region_kind(region_id, kind)
        if self._state is None:
            return
        for page in self._state.pages:
            for i, region in enumerate(page.regions):
                if region.id == region_id:
                    page.regions[i] = region.with_kind(kind)

    # --- helpers ----------------------------------------------------------
    def _on_import(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, "Import images", "", "Images (*.png *.jpg *.jpeg)")
        if files:
            self.open_images([Path(f) for f in files])

    # --- glossary ---------------------------------------------------------
    def job_pending_glossary(self) -> list[GlossaryEntry]:
        """Pending glossary entries first proposed by the current/last job."""
        if self._job is None or self._job_workspace is None:
            return []
        prefix = f"job:{self._job.job_id} "
        try:
            pending = self._job_workspace.pending(self._job.target_lang)
        except _WORKSPACE_ERRORS:
            logger.debug("Glossary queue unavailable", exc_info=True)
            return []
        return [e for e in pending if e.first_seen.startswith(prefix)]

    def approve_job_glossary(self) -> int:
        """Approve this job's pending entries that clash with nothing.

        Clashing entries stay queued for the glossary window. Returns how many
        were approved.
        """
        if self._job is None or self._job_workspace is None:
            return 0
        target = self._job.target_lang
        approved = 0
        try:
            for entry in self.job_pending_glossary():
                if self._job_workspace.conflicting_entry(entry, target) is None:
                    self._job_workspace.approve(entry, target)
                    approved += 1
        except _WORKSPACE_ERRORS as exc:
            self._update_glossary_banner()
            self.statusBar().showMessage(f"Glossary unavailable: {exc}")
            return approved
        self._update_glossary_banner()
        left = len(self.job_pending_glossary())
        suffix = f"; {left} clash with existing entries — use Review…" if left else ""
        self.statusBar().showMessage(f"Approved {approved} glossary entries{suffix}.")
        return approved

    def open_glossary(self, series: str | None = None, parent=None) -> GlossaryDialog:
        """Open the Series Glossary window (modal) on ``series``.

        Defaults to the series typed in the main window. Returns the dialog
        after it closes (tests patch ``exec``).
        """
        current = series or self.series_edit.text().strip() or "default"
        try:
            names = self._service.list_series()
        except OSError:
            names = []
        target = (self._job.target_lang if self._job and self._job.series_slug == current
                  else TargetLang(self.target_combo.currentText()))
        dialog = GlossaryDialog(open_workspace=self._workspace_for, series=names,
                                current_series=current, target_lang=target,
                                parent=parent or self)
        dialog.changed.connect(self._update_glossary_banner)
        dialog.exec()
        return dialog

    def _workspace_for(self, series: str) -> SeriesWorkspace:
        """The job's workspace for its own series, else the service's."""
        if (self._job is not None and self._job_workspace is not None
                and self._job.series_slug == series):
            return self._job_workspace
        return self._service.create_workspace(series)

    def _update_glossary_banner(self) -> None:
        self.glossary_banner.set_count(len(self.job_pending_glossary()))

    def _open_settings(self) -> None:
        dialog = SettingsDialog(self._config, self._service.registry,
                                self._service.compute, self,
                                open_glossary=lambda parent: self.open_glossary(
                                    parent=parent))
        if dialog.exec():
            self._config = dialog.updated_config()
            self._config.save()
            # The service builds providers from its own config; keep it in step
            # so provider/download changes apply to the next job.
            self._service.config = self._config

    def _set_busy(self, busy: bool) -> None:
        self.translate_btn.setEnabled(not busy)
        self.import_btn.setEnabled(not busy)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        if self._thread is not None and self._thread.isRunning():
            if self._worker is not None:
                self._worker.cancel()
            self._thread.quit()
            self._thread.wait(2000)
        super().closeEvent(event)
