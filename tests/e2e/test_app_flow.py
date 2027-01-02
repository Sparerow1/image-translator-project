"""End-to-end UI flow tests (pytest-qt, offscreen, fake providers).

Drives the user-visible flow: import -> translate (Japanese source is fixed)
-> export. Asserts on outcomes (file written, regions present),
not pixel-perfect rendering (``python-testing`` e2e guidance).
"""

from __future__ import annotations

import pytest

from image_translator.compute import CPUBackend
from image_translator.config import AppConfig, ModelSelection
from image_translator.pipeline.orchestrator import PipelineOrchestrator
from image_translator.providers.translation.fake import FakeTranslationProvider
from image_translator.services.pipeline_service import PipelineService
from image_translator.translation.orchestrator import TranslationOrchestrator

pytestmark = pytest.mark.e2e


@pytest.fixture
def window(qtbot, fake_registry):
    from image_translator.ui.main_window import MainWindow

    registry, _ = fake_registry
    config = AppConfig(models=ModelSelection(
        detector="fake", ocr="fake", restorer="fake"))
    service = PipelineService(config, registry=registry, compute=CPUBackend())

    def factory(job):
        return PipelineOrchestrator(
            registry=registry, compute=CPUBackend(),
            translation=TranslationOrchestrator(FakeTranslationProvider(target_tag="en")),
            workspace=None)

    win = MainWindow(config=config, service=service, orchestrator_factory=factory)
    qtbot.addWidget(win)
    return win


def test_source_language_is_fixed_to_japanese(window):
    assert "JA" in window.source_label.text()
    # No content-type switch: the manga/manhwa toggle was removed.
    assert not hasattr(window, "content_combo")


def test_full_translation_flow(qtbot, window, make_image, tmp_path):
    window.set_output_dir(tmp_path)
    window.open_image(make_image())
    window.start_translation(target_lang="en")

    qtbot.waitUntil(lambda: window.last_job_finished, timeout=15_000)

    assert window.last_error is None
    assert window.canvas.region_count() > 0

    output = tmp_path / "exported.png"
    window.export_current(output)
    assert output.exists()


def test_chinese_job_without_cjk_font_tells_the_user(qtbot, window, make_image,
                                                     tmp_path):
    # The autouse ``font_dirs`` fixture leaves no CJK font installed.
    window.set_output_dir(tmp_path)
    window.open_image(make_image())
    window.start_translation(target_lang="zh")

    qtbot.waitUntil(lambda: window.last_job_finished, timeout=15_000)

    assert window.last_error is None
    message = window.statusBar().currentMessage()
    assert message.startswith("Done")
    assert "font" in message


def test_chinese_job_with_cjk_font_finishes_without_font_notice(
        qtbot, window, make_image, tmp_path, font_dirs, make_font):
    installed, _ = font_dirs
    make_font(installed / "msyh.ttc")
    window.set_output_dir(tmp_path)
    window.open_image(make_image())
    window.start_translation(target_lang="zh")

    qtbot.waitUntil(lambda: window.last_job_finished, timeout=15_000)

    assert window.last_error is None
    assert "font" not in window.statusBar().currentMessage()
    assert list(tmp_path.glob("*_translated.png"))


def test_settings_dialog_opens_without_keyring_backend(qtbot, monkeypatch):
    """Regression: opening Settings crashed when no OS keyring backend exists."""
    from image_translator import keyring_store
    from image_translator.compute import CPUBackend
    from image_translator.config import AppConfig
    from image_translator.registry.builtin import build_default_registry
    from image_translator.ui.settings_dialog import SettingsDialog

    class _Errors:
        class KeyringError(Exception):
            pass

        class NoKeyringError(KeyringError):
            pass

    class _NoBackend:
        errors = _Errors

        def get_password(self, *a):
            raise self.errors.NoKeyringError("no backend")

        def set_password(self, *a):
            raise self.errors.NoKeyringError("no backend")

        def delete_password(self, *a):
            raise self.errors.NoKeyringError("no backend")

    backend = _NoBackend()
    monkeypatch.setattr(keyring_store, "_keyring_module", lambda: backend)
    monkeypatch.setattr(keyring_store, "_keyring_required", lambda: backend)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    dialog = SettingsDialog(AppConfig(), build_default_registry(), CPUBackend())
    qtbot.addWidget(dialog)  # construction must not raise


def test_save_key_without_keyring_uses_session_env(qtbot, monkeypatch):
    """Saving a key with no keyring backend stores it for the session (no error)."""
    import os

    from PySide6.QtWidgets import QLineEdit, QMessageBox

    from image_translator import keyring_store
    from image_translator.compute import CPUBackend
    from image_translator.config import AppConfig
    from image_translator.keyring_store import get_api_key
    from image_translator.registry.builtin import build_default_registry
    from image_translator.ui.settings_dialog import SettingsDialog

    class _Errors:
        class KeyringError(Exception):
            pass

        class NoKeyringError(KeyringError):
            pass

    class _NoBackend:
        errors = _Errors

        def get_password(self, *a):
            raise self.errors.NoKeyringError("no backend")

        def set_password(self, *a):
            raise self.errors.NoKeyringError("no backend")

    backend = _NoBackend()
    monkeypatch.setattr(keyring_store, "_keyring_module", lambda: backend)
    monkeypatch.setattr(os, "environ", dict(os.environ))  # isolated, auto-restored
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "information",
                        staticmethod(lambda *a, **k: shown.append("information")))
    monkeypatch.setattr(QMessageBox, "warning",
                        staticmethod(lambda *a, **k: shown.append("warning")))

    dialog = SettingsDialog(AppConfig(), build_default_registry(), CPUBackend())
    qtbot.addWidget(dialog)
    edit = QLineEdit()
    edit.setText("sk-ant-session")
    dialog._save_key("claude", edit)

    assert shown == ["information"]            # not the dead-end warning
    assert get_api_key("claude") == "sk-ant-session"  # usable this session


def test_review_pause_then_continue(qtbot, window, make_image, tmp_path):
    window._config.review_before_render = True
    window.set_output_dir(tmp_path)
    window.open_image(make_image())
    window.start_translation(target_lang="en")

    # Pipeline pauses for review: Continue becomes enabled, panel is populated.
    qtbot.waitUntil(lambda: window.continue_btn.isEnabled(), timeout=15_000)
    assert window.review_panel._list.count() > 0

    window._on_continue()
    qtbot.waitUntil(lambda: window.last_job_finished, timeout=15_000)
    assert window.last_error is None


def test_settings_download_toggle_reflects_and_updates_config(qtbot, fake_keyring):
    from image_translator.registry.builtin import build_default_registry
    from image_translator.ui.settings_dialog import SettingsDialog

    dialog = SettingsDialog(AppConfig(allow_model_downloads=True),
                            build_default_registry(), CPUBackend())
    qtbot.addWidget(dialog)
    assert dialog._downloads.isChecked()
    assert "THIRD_PARTY_MODELS.md" in dialog._downloads.toolTip()

    dialog._downloads.setChecked(False)
    assert dialog.updated_config().allow_model_downloads is False


def test_saved_settings_reach_the_pipeline_service(window, monkeypatch, tmp_path,
                                                  fake_keyring):
    """Regression: Settings changes only applied to the service after a restart."""
    from image_translator import config as config_module
    from image_translator.ui import settings_dialog

    monkeypatch.setattr(config_module, "config_dir", lambda: tmp_path)

    def _accept_with_downloads_off(self):
        self._downloads.setChecked(False)
        self._provider.setCurrentText("claude")
        self._page_review.setCurrentText("off")
        return 1

    monkeypatch.setattr(settings_dialog.SettingsDialog, "exec",
                        _accept_with_downloads_off)
    window._open_settings()

    assert window._service.config.allow_model_downloads is False
    assert window._service.config.providers.provider == "claude"
    assert window._service.config.providers.page_review == "off"
    assert (tmp_path / "config.json").exists()


def test_clearing_a_translation_in_review_keeps_original_text(qtbot, window,
                                                              make_image, tmp_path):
    """A region with no translation is not erased (no empty bubble in the export)."""
    from PIL import Image

    window._config.review_before_render = True
    out_dir = tmp_path / "out"
    window.set_output_dir(out_dir)
    source = make_image(color=(120, 120, 120))   # FakeRestorer erases to white
    window.open_image(source)
    window.start_translation(target_lang="en")
    qtbot.waitUntil(lambda: window.continue_btn.isEnabled(), timeout=15_000)

    first, second = window._state.pages[0].translated
    window._on_review_applied(first.region_id, first.ocr.text, "")   # user clears it
    window._on_continue()
    qtbot.waitUntil(lambda: window.last_job_finished, timeout=15_000)
    assert window.last_error is None

    (output,) = out_dir.glob("*_translated*")
    exported = Image.open(output).convert("RGB")
    kept, erased = first.region.bbox, second.region.bbox
    assert exported.getpixel((int(kept.x) + 3, int(kept.y) + 3)) == (120, 120, 120)
    assert exported.getpixel((int(erased.x) + 3, int(erased.y) + 3)) != (120, 120, 120)


def test_choosing_det_v4_in_settings_is_used_by_the_next_job(qtbot, window, monkeypatch,
                                                             make_image, tmp_path,
                                                             fake_keyring):
    from image_translator import config as config_module
    from image_translator.models.enums import Stage
    from image_translator.providers.detection import FakeDetector
    from image_translator.ui import settings_dialog

    made = []
    window._service.registry.register(
        Stage.DETECTION, "det_v4",
        lambda c: made.append(FakeDetector(region_count=1)) or made[-1],
        label="Inksight 4", installed=lambda: True)
    monkeypatch.setattr(config_module, "config_dir", lambda: tmp_path)
    monkeypatch.setattr(settings_dialog.SettingsDialog, "exec",
                        lambda self: self._detector.setCurrentText("Inksight 4") or 1)
    window._open_settings()
    assert window._config.models.detector == "det_v4"
    assert config_module.AppConfig.load(tmp_path / "config.json").models.detector == "det_v4"

    window.set_output_dir(tmp_path / "out")
    window.open_image(make_image())
    window.start_translation(target_lang="en")
    qtbot.waitUntil(lambda: window.last_job_finished, timeout=15_000)
    assert window.last_error is None
    assert len(made) == 1 and len(window._state.pages[0].regions) == 1


def test_settings_lists_det_v4_only_when_installed_and_keeps_ctd_default(
        qtbot, fake_keyring, monkeypatch):
    from image_translator.providers.detection import DetV4Detector
    from image_translator.registry.builtin import build_default_registry
    from image_translator.ui.settings_dialog import SettingsDialog

    for installed in (True, False):
        monkeypatch.setattr(DetV4Detector, "is_installed", lambda value=installed: value)
        dialog = SettingsDialog(AppConfig(), build_default_registry(), CPUBackend())
        qtbot.addWidget(dialog)
        options = [dialog._detector.itemText(i) for i in range(dialog._detector.count())]
        assert options == (["CTD", "Inksight 4", "Basic"] if installed
                           else ["CTD", "Basic"])
        assert dialog._detector.currentText() == "CTD"
        assert dialog.updated_config().models.detector == "ctd"   # the id is saved


def test_settings_shows_the_saved_detector(qtbot, fake_keyring, monkeypatch):
    from image_translator.config import ModelSelection
    from image_translator.providers.detection import DetV4Detector
    from image_translator.registry.builtin import build_default_registry
    from image_translator.ui.settings_dialog import SettingsDialog

    config = AppConfig(models=ModelSelection(detector="det_v4"))
    # Weights gone since it was saved: the dialog shows the default instead.
    for installed, shown in ((True, "Inksight 4"), (False, "CTD")):
        monkeypatch.setattr(DetV4Detector, "is_installed", lambda value=installed: value)
        dialog = SettingsDialog(config, build_default_registry(), CPUBackend())
        qtbot.addWidget(dialog)
        assert dialog._detector.currentText() == shown


def test_settings_offers_inksight_ocr_first_and_keeps_the_default_without_it(
        qtbot, fake_keyring, monkeypatch):
    from image_translator.providers.ocr import InksightOCRProvider
    from image_translator.registry.builtin import build_default_registry
    from image_translator.ui.settings_dialog import SettingsDialog

    for installed, names in ((True, ["Inksight OCR", "MangaOCR"]), (False, ["MangaOCR"])):
        monkeypatch.setattr(InksightOCRProvider, "is_installed", lambda value=installed: value)
        dialog = SettingsDialog(AppConfig(), build_default_registry(), CPUBackend())
        qtbot.addWidget(dialog)
        assert [dialog._ocr.itemText(i) for i in range(dialog._ocr.count())] == names
        assert dialog._ocr.currentText() == names[0]
        # Saving other settings while the weights are missing must not switch to MangaOCR.
        assert dialog.updated_config().models.ocr == "inksight_ocr"


def test_choosing_manga_ocr_in_settings_is_saved_as_its_id(qtbot, fake_keyring, monkeypatch):
    from image_translator.providers.ocr import InksightOCRProvider
    from image_translator.registry.builtin import build_default_registry
    from image_translator.ui.settings_dialog import SettingsDialog

    monkeypatch.setattr(InksightOCRProvider, "is_installed", lambda: True)
    dialog = SettingsDialog(AppConfig(), build_default_registry(), CPUBackend())
    qtbot.addWidget(dialog)
    dialog._ocr.setCurrentText("MangaOCR")
    config = dialog.updated_config()
    assert config.models.ocr == "manga_ocr"
    again = SettingsDialog(config, build_default_registry(), CPUBackend())
    qtbot.addWidget(again)
    assert again._ocr.currentText() == "MangaOCR"
    again._ocr.setCurrentText("Inksight OCR")
    assert again.updated_config().models.ocr == "inksight_ocr"


def test_settings_replaces_an_unknown_ocr_model_with_the_one_shown(
        qtbot, fake_keyring, monkeypatch):
    from image_translator.providers.ocr import InksightOCRProvider
    from image_translator.registry.builtin import build_default_registry
    from image_translator.ui.settings_dialog import SettingsDialog

    monkeypatch.setattr(InksightOCRProvider, "is_installed", lambda: False)
    config = AppConfig(models=ModelSelection(ocr="no_such_model"))
    dialog = SettingsDialog(config, build_default_registry(), CPUBackend())
    qtbot.addWidget(dialog)
    assert dialog.updated_config().models.ocr == "manga_ocr"


def test_settings_offers_big_lama_as_default_restorer(qtbot, fake_keyring):
    from image_translator.registry.builtin import build_default_registry
    from image_translator.ui.settings_dialog import SettingsDialog

    dialog = SettingsDialog(AppConfig(), build_default_registry(), CPUBackend())
    qtbot.addWidget(dialog)
    options = [dialog._restorer.itemText(i) for i in range(dialog._restorer.count())]
    assert options == ["lama_manga", "opencv_inpaint"]
    assert dialog._restorer.currentText() == "lama_manga"
    assert "LaMa" in dialog._downloads.text()


def test_page_review_flag_shows_in_review_panel_and_export_completes(
        qtbot, fake_registry, make_image, tmp_path):
    """Page-level translation with the review pass, driven through the UI."""
    import json

    from image_translator.translation.page import PAGE_REVIEW_TASK
    from image_translator.ui.main_window import MainWindow

    def responder(system, user, json_mode):
        if user.startswith(PAGE_REVIEW_TASK):
            return json.dumps({"pass": False, "confidence": 0.4, "issues": [
                {"region_id": 1, "type": "naturalness", "detail": "stiff"}]})
        bubbles = json.loads(user.strip().splitlines()[-1])["regions"]
        return json.dumps({"regions": [
            {"id": b["id"], "translation": f"EN {b['text']}", "confidence": 0.9}
            for b in bubbles]}, ensure_ascii=False)

    provider = FakeTranslationProvider(responder=responder)
    registry, _ = fake_registry
    config = AppConfig(models=ModelSelection(detector="fake", ocr="fake", restorer="fake"),
                       review_before_render=True)
    service = PipelineService(config, registry=registry, compute=CPUBackend())

    def factory(job):
        return PipelineOrchestrator(
            registry=registry, compute=CPUBackend(),
            translation=TranslationOrchestrator(provider, page_review=True),
            workspace=None)

    window = MainWindow(config=config, service=service, orchestrator_factory=factory)
    qtbot.addWidget(window)
    window.set_output_dir(tmp_path)
    window.open_image(make_image())
    window.start_translation(target_lang="en")

    qtbot.waitUntil(lambda: window.continue_btn.isEnabled(), timeout=15_000)
    labels = [window.review_panel._list.item(i).text()
              for i in range(window.review_panel._list.count())]
    assert labels == ["#0: EN こんにちは", "⚠ #1: EN 世界"]
    assert len(provider.calls) == 4  # translate, review, retry, re-review

    window._on_continue()
    qtbot.waitUntil(lambda: window.last_job_finished, timeout=15_000)
    assert window.last_error is None
    assert list(tmp_path.glob("*_translated.png"))


def test_settings_page_review_choice_reflects_and_updates_config(qtbot, fake_keyring):
    from image_translator.registry.builtin import build_default_registry
    from image_translator.ui.settings_dialog import SettingsDialog

    config = AppConfig()
    config.providers.page_review = "off"
    dialog = SettingsDialog(config, build_default_registry(), CPUBackend())
    qtbot.addWidget(dialog)
    assert dialog._page_review.currentText() == "off"
    assert "Claude/OpenAI" in dialog._page_review.toolTip()

    dialog._page_review.setCurrentText("on")
    assert dialog.updated_config().providers.page_review == "on"



@pytest.fixture
def paused_review(qtbot, window, make_image, tmp_path, monkeypatch):
    """A three-page job paused for review; the OCR was unsure of box 1 on pages 2 and 3."""
    from image_translator.models.regions import OCRResult
    from image_translator.providers.ocr import FakeOCRProvider

    sizes = [(200, 300), (210, 300), (220, 300)]   # tells the pages apart

    def recognize(self, crop):
        unsure = crop.region_id == 1 and crop.image.width > 172
        return OCRResult(text="テスト", confidence=0.62 if unsure else 0.96)

    monkeypatch.setattr(FakeOCRProvider, "recognize", recognize)
    window._config.review_before_render = True
    window.set_output_dir(tmp_path / "out")
    window.open_images([make_image(f"p{i}.png", size) for i, size in enumerate(sizes, 1)])
    window.start_translation(target_lang="en")
    qtbot.waitUntil(lambda: window.continue_btn.isEnabled(), timeout=15_000)
    return window


def _rows(widget) -> list[str]:
    return [widget.item(i).text() for i in range(widget.count())]


def test_review_marks_unsure_readings_on_every_page_and_says_why(paused_review):
    window, panel = paused_review, paused_review.review_panel
    assert _rows(window.job_queue) == ["p1.png", "⚠ p2.png (1 to check)",
                                       "⚠ p3.png (1 to check)"]
    assert "2 texts to check" in window.statusBar().currentMessage()
    assert not any(row.startswith("⚠") for row in _rows(panel._list))

    window.job_queue.setCurrentRow(2)
    assert window.canvas.sceneRect().width() == 220 and window.canvas.region_count() == 2
    assert [row.startswith("⚠") for row in _rows(panel._list)] == [False, True]
    panel.select(1)
    assert "Unsure reading: 62% sure of the Japanese text" in panel._status.text()
    panel.select(0)
    assert "flagged" not in panel._status.text()


def test_review_edits_apply_to_the_page_shown_and_stay(qtbot, paused_review, tmp_path):
    window, panel = paused_review, paused_review.review_panel
    window.job_queue.setCurrentRow(1)
    panel.select(1)
    panel._ocr_edit.setPlainText("直した")
    panel._translation_edit.setPlainText("FIXED")
    panel._apply_btn.click()
    panel._sfx_box.click()

    pages = window._state.pages
    assert [page.translated[1].translation.text for page in pages] == [
        "[en] テスト", "FIXED", "[en] テスト"]
    assert [page.regions[1].kind.value for page in pages] == ["dialogue", "sfx", "dialogue"]
    assert "flagged" not in panel._status.text()
    assert _rows(window.job_queue)[1:] == ["p2.png", "⚠ p3.png (1 to check)"]

    window.job_queue.setCurrentRow(0)   # look elsewhere and come back
    assert not panel._sfx_box.isChecked()
    window.job_queue.setCurrentRow(1)
    panel.select(1)
    assert panel._ocr_edit.toPlainText() == "直した"
    assert panel._translation_edit.toPlainText() == "FIXED"
    assert panel._sfx_box.isChecked()

    window._on_continue()
    assert panel._list.count() == 0   # too late for edits
    qtbot.waitUntil(lambda: window.last_job_finished, timeout=15_000)
    assert window.last_error is None
    assert len(list((tmp_path / "out").glob("*_translated*"))) == 3


def test_opening_other_pages_ends_the_review_display(paused_review, make_image):
    window = paused_review
    window.open_images([make_image("new.png")])
    assert _rows(window.job_queue) == ["new.png"]
    assert window.review_panel._list.count() == 0
    window._on_review_applied(0, "x", "x")   # nothing to apply it to
    assert window._state.pages[0].translated[0].translation.text == "[en] テスト"


def test_clicking_texts_up_and_down_the_review_list_opens_each_one(qtbot, window, make_image,
                                                                  tmp_path, fake_registry):
    from image_translator.models.enums import Stage
    from image_translator.providers.detection import FakeDetector

    registry, _ = fake_registry
    registry.register(Stage.DETECTION, "four", lambda c: FakeDetector(region_count=4))
    window._config.models.detector = "four"
    window._config.review_before_render = True
    window.set_output_dir(tmp_path)
    window.open_image(make_image())
    window.start_translation(target_lang="en")
    qtbot.waitUntil(lambda: window.continue_btn.isEnabled(), timeout=15_000)
    panel = window.review_panel
    for row in (3, 1, 2, 0):
        panel._list.setCurrentRow(row)
        assert panel.current_region_id() == row
        assert [i for i, item in window.canvas._items.items() if item.isSelected()] == [row]


def test_translating_again_during_review_drops_the_paused_job(qtbot, paused_review, tmp_path):
    window = paused_review
    old_thread, old_state = window._thread, window._state
    window.start_translation(target_lang="en")
    assert not window.continue_btn.isEnabled() and old_thread.isFinished()
    assert _rows(window.job_queue) == ["p1.png", "p2.png", "p3.png"]
    qtbot.waitUntil(lambda: window.continue_btn.isEnabled(), timeout=15_000)
    assert window._state is not old_state
    window._on_continue()
    qtbot.waitUntil(lambda: window.last_job_finished, timeout=15_000)
    assert old_state.result is None   # the dropped job never went on
    assert window._state.result is window._result
