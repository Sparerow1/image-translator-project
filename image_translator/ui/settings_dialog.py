"""SettingsDialog: per-stage models, providers + API keys, review/SFX defaults.

Model dropdowns are populated from :class:`ModelRegistry.available` for the
current compute backend — never a static list. API keys are written to the OS
keyring and never shown in plaintext after entry (``pyside6-ui`` Settings).
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..compute.backend import ComputeBackend
from ..config import AppConfig
from ..errors import ProviderUnavailableError
from ..keyring_store import env_var_for, has_api_key, set_api_key
from ..models.enums import Stage
from ..registry.registry import ModelRegistry

logger = logging.getLogger(__name__)


class SettingsDialog(QDialog):
    """Edits the persisted :class:`AppConfig` and stores API keys via keyring."""

    def __init__(self, config: AppConfig, registry: ModelRegistry,
                 compute: ComputeBackend, parent=None, *,
                 open_glossary: Callable[[QWidget], object] | None = None) -> None:
        """Build the dialog.

        Args:
            config: Settings to edit (a copy is returned by
                :meth:`updated_config`).
            registry: Source of the per-stage model dropdowns.
            compute: Current compute backend (filters the models).
            parent: Parent widget.
            open_glossary: Opens the Series Glossary window, given this dialog
                as parent. The button is left out when None.
        """
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self._config = config
        self._registry = registry
        self._compute = compute

        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)

        # --- Models ---
        self._detector = QComboBox()   # shows names, stores model ids
        for model_id in registry.available(Stage.DETECTION, compute):
            self._detector.addItem(registry.entry(Stage.DETECTION, model_id).label, model_id)
        self._detector.setCurrentIndex(
            max(0, self._detector.findData(config.models.detector)))
        self._detector.setToolTip(
            "CTD: the default. Inksight 4: our own detector, better at keeping "
            "neighbouring bubbles apart; listed only when its weights file is "
            "installed. Basic: built-in, "
            "needs no download, less accurate.")
        form.addRow("Detector", self._detector)
        self._ocr = QComboBox()
        for model_id in registry.available(Stage.OCR, compute):
            self._ocr.addItem(registry.entry(Stage.OCR, model_id).label, model_id)
        self._ocr.setCurrentIndex(max(0, self._ocr.findData(config.models.ocr)))
        self._shown_ocr = self._ocr.currentData()
        self._ocr.setToolTip(
            "Inksight OCR: our own model and the default, with about half as many "
            "errors; listed only when its weights file is installed. MangaOCR: used "
            "when it isn't.")
        form.addRow("OCR", self._ocr)
        self._restorer = self._combo(
            registry.available(Stage.RESTORATION, compute), config.models.restorer)
        form.addRow("Restorer", self._restorer)

        # --- Provider ---
        self._provider = self._combo(
            ["auto", "sakura", "ollama", "transformers", "claude", "openai"],
            config.providers.provider)
        form.addRow("Translation provider", self._provider)
        self._page_review = self._combo(["auto", "on", "off"],
                                        config.providers.page_review)
        self._page_review.setToolTip(
            "After translating a page, ask the model to review it once and "
            "retry the bubbles it flags (one or two extra calls per page). "
            "auto = on for Claude/OpenAI, off for local models.")
        form.addRow("Translation review pass", self._page_review)
        self._glossary_btn = QPushButton("Series Glossary…")
        self._glossary_btn.setToolTip(
            "Review suggested names and terms, and edit each series' glossary.")
        if open_glossary is not None:
            self._glossary_btn.clicked.connect(lambda: open_glossary(self))
            form.addRow("Glossary", self._glossary_btn)

        # --- API keys (keyring; reference only) ---
        self._claude_key = QLineEdit()
        self._claude_key.setEchoMode(QLineEdit.EchoMode.Password)
        self._claude_key.setPlaceholderText(
            "•••• stored" if has_api_key("claude") else "Enter Claude API key")
        form.addRow("Claude API key", self._with_save(self._claude_key, "claude"))
        self._openai_key = QLineEdit()
        self._openai_key.setEchoMode(QLineEdit.EchoMode.Password)
        self._openai_key.setPlaceholderText(
            "•••• stored" if has_api_key("openai") else "Enter OpenAI API key")
        form.addRow("OpenAI API key", self._with_save(self._openai_key, "openai"))

        # --- Toggles ---
        self._gpu = QCheckBox("Prefer GPU (CUDA/ROCm) when available")
        self._gpu.setChecked(config.compute_prefer_gpu)
        layout.addWidget(self._gpu)
        self._review = QCheckBox("Review before render")
        self._review.setChecked(config.review_before_render)
        layout.addWidget(self._review)
        self._sfx = QCheckBox("Translate SFX by default")
        self._sfx.setChecked(config.translate_sfx)
        layout.addWidget(self._sfx)
        self._downloads = QCheckBox(
            "Download models on first use (CTD 95 MB, LaMa 206 MB)")
        self._downloads.setToolTip(
            "Model weights download once from their original source and are "
            "checksum-verified. Sources and licenses: THIRD_PARTY_MODELS.md. "
            "When off, the app uses its Basic detector and a simpler built-in "
            "text remover instead.")
        self._downloads.setChecked(config.allow_model_downloads)
        layout.addWidget(self._downloads)

        layout.addWidget(QLabel(f"Compute backend: {compute.name}"))
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @staticmethod
    def _combo(options: list[str], current: str) -> QComboBox:
        combo = QComboBox()
        combo.addItems(options)
        if current in options:
            combo.setCurrentText(current)
        elif options:
            combo.setCurrentIndex(0)
        return combo

    def _with_save(self, edit: QLineEdit, provider: str):
        from PySide6.QtWidgets import QHBoxLayout, QWidget

        container = QWidget()
        row = QHBoxLayout(container)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(edit)
        save = QPushButton("Save")
        save.clicked.connect(lambda: self._save_key(provider, edit))
        row.addWidget(save)
        return container

    def _save_key(self, provider: str, edit: QLineEdit) -> None:
        value = edit.text().strip()
        if not value:
            return
        try:
            where = set_api_key(provider, value)
        except ProviderUnavailableError as exc:
            QMessageBox.warning(self, "Could not store API key", str(exc))
            return
        edit.clear()
        if where == "session":
            env_var = env_var_for(provider) or "the provider's API-key variable"
            edit.setPlaceholderText("•••• set for this session")
            QMessageBox.information(
                self, "API key set for this session",
                "No OS keyring backend was found, so the key is kept in memory "
                "for this session only and is not saved to disk. Translation "
                "will work now.\n\nTo persist it across launches, set the "
                f"{env_var} environment variable before starting the app, or "
                "install a keyring backend.")
        else:
            edit.setPlaceholderText("•••• stored")

    def updated_config(self) -> AppConfig:
        """Return a new :class:`AppConfig` reflecting the dialog's selections."""
        cfg = self._config.model_copy(deep=True)
        cfg.models.detector = self._detector.currentData()
        # Left alone, the saved choice stays, even while its weights are missing.
        known = (Stage.OCR, cfg.models.ocr) in self._registry
        if self._ocr.currentData() != self._shown_ocr or not known:
            cfg.models.ocr = self._ocr.currentData()
        cfg.models.restorer = self._restorer.currentText()
        cfg.providers.provider = self._provider.currentText()
        cfg.providers.page_review = self._page_review.currentText()
        cfg.compute_prefer_gpu = self._gpu.isChecked()
        cfg.review_before_render = self._review.isChecked()
        cfg.translate_sfx = self._sfx.isChecked()
        cfg.allow_model_downloads = self._downloads.isChecked()
        return cfg
