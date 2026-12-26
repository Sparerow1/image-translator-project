"""E2E tests for the glossary review UI (roadmap step 7).

Drives the Series Glossary window, the review banner and the Settings button
with pytest-qt against real ``SeriesWorkspace`` stores in a temp folder
(offline embeddings). Only the LLM is faked.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from PySide6.QtWidgets import QMessageBox

from image_translator.compute import CPUBackend
from image_translator.config import AppConfig, ModelSelection
from image_translator.errors import ProviderUnavailableError
from image_translator.models.enums import TargetLang
from image_translator.models.translation import EntryType, GlossaryEntry
from image_translator.pipeline.orchestrator import PipelineOrchestrator
from image_translator.providers.translation.fake import FakeTranslationProvider
from image_translator.rag.workspace import DeterministicEmbeddingFunction, SeriesWorkspace
from image_translator.services.pipeline_service import PipelineService
from image_translator.translation.orchestrator import TranslationOrchestrator
from image_translator.translation.page import PAGE_TRANSLATE_TASK
from image_translator.ui import glossary_dialog
from image_translator.ui.glossary_dialog import GlossaryBanner, GlossaryDialog, _page_label

pytestmark = pytest.mark.e2e

EN = TargetLang.EN


def _entry(source, target, confidence=0.6, first_seen=""):
    return GlossaryEntry(source_text=source, target_text=target,
                         entry_type=EntryType.CHARACTER, confidence=confidence,
                         first_seen=first_seen)


@pytest.fixture
def workspaces(tmp_path):
    cache: dict[str, SeriesWorkspace] = {}

    def open_workspace(slug: str) -> SeriesWorkspace:
        if slug not in cache:
            cache[slug] = SeriesWorkspace(
                slug, embedding_function=DeterministicEmbeddingFunction(),
                root=tmp_path / "ws")
        return cache[slug]

    return open_workspace


def _dialog(qtbot, open_workspace, series="demo", names=("demo",)):
    dialog = GlossaryDialog(open_workspace=open_workspace, series=list(names),
                            current_series=series, target_lang=EN)
    qtbot.addWidget(dialog)
    return dialog


def _pending_cells(dialog):
    table = dialog.pending_table
    return [[table.item(r, c).text() for c in range(table.columnCount())]
            for r in range(table.rowCount())]


def _accept_editor_with(monkeypatch, *, source=None, target=None):
    def _exec(editor):
        if source is not None:
            editor.source_edit.setText(source)
        if target is not None:
            editor.target_edit.setText(target)
        return 1

    monkeypatch.setattr(glossary_dialog.GlossaryEntryDialog, "exec", _exec)


# --- glossary window -----------------------------------------------------------
def test_pending_tab_lists_entries_and_marks_clashes(qtbot, workspaces):
    ws = workspaces("demo")
    ws.add_entry(_entry("田中", "Tanaka", 1.0), EN)
    ws.propose(_entry("田中", "Tanaka-san", 0.9, "job:a page:2"), EN)
    ws.propose(_entry("佐藤", "Sato", 0.6, "job:a page:0"), EN)

    dialog = _dialog(qtbot, workspaces)

    assert _pending_cells(dialog) == [
        ["田中", "Tanaka-san", "character", "0.90", "page 3",
         "⚠ clashes with: Tanaka"],
        ["佐藤", "Sato", "character", "0.60", "page 1", ""]]
    assert dialog.entries_table.rowCount() == 1
    assert dialog.status_label.text() == "2 pending, 1 in the glossary."


def test_approve_reject_and_approve_all_new(qtbot, workspaces):
    ws = workspaces("demo")
    ws.add_entry(_entry("田中", "Tanaka", 1.0), EN)
    for entry in (_entry("田中", "Tanaka-san", 0.9), _entry("佐藤", "Sato"),
                  _entry("鈴木", "Suzuki"), _entry("山田", "Yamada")):
        ws.propose(entry, EN)
    dialog = _dialog(qtbot, workspaces)
    changes = []
    dialog.changed.connect(lambda: changes.append(1))

    dialog.pending_table.selectRow(1)  # 佐藤
    dialog.reject_btn.click()
    assert [e.source_text for e in dialog.pending_entries()] == ["田中", "鈴木", "山田"]

    dialog.pending_table.selectRow(1)  # 鈴木
    dialog.approve_btn.click()
    assert ws.lookup_exact("鈴木", EN).target_text == "Suzuki"

    assert dialog.approve_all_new() == 1  # 山田; the 田中 clash is left alone
    assert [e.target_text for e in dialog.pending_entries()] == ["Tanaka-san"]
    assert ws.lookup_exact("田中", EN).target_text == "Tanaka"
    assert len(changes) == 3


def test_approving_a_clash_replaces_the_entry(qtbot, workspaces):
    ws = workspaces("demo")
    ws.add_entry(_entry("田中", "Tanaka", 1.0), EN)
    ws.propose(_entry("田中", "Tanaka-san", 0.9), EN)
    dialog = _dialog(qtbot, workspaces)

    dialog.approve_btn.click()

    assert [(e.source_text, e.target_text) for e in dialog.glossary_entries()] == [
        ("田中", "Tanaka-san")]
    assert dialog.pending_entries() == []
    assert not dialog.approve_btn.isEnabled()


def test_edit_and_approve(qtbot, workspaces, monkeypatch):
    workspaces("demo").propose(_entry("佐藤", "Sato"), EN)
    dialog = _dialog(qtbot, workspaces)
    _accept_editor_with(monkeypatch, target="Satō")

    dialog.edit_approve_btn.click()

    entry = workspaces("demo").lookup_exact("佐藤", EN)
    assert (entry.target_text, entry.confidence) == ("Satō", 1.0)
    assert dialog.pending_entries() == []


def test_add_edit_and_delete_glossary_entries(qtbot, workspaces, monkeypatch):
    dialog = _dialog(qtbot, workspaces)
    dialog.tabs.setCurrentIndex(1)

    _accept_editor_with(monkeypatch, source="ボッチ", target="Bocchi")
    dialog.add_btn.click()
    assert [(e.source_text, e.target_text) for e in dialog.glossary_entries()] == [
        ("ボッチ", "Bocchi")]

    _accept_editor_with(monkeypatch, target="Bocchi-chan")
    dialog.edit_btn.click()
    assert [e.target_text for e in dialog.glossary_entries()] == ["Bocchi-chan"]

    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *a, **k: QMessageBox.StandardButton.No))
    dialog.delete_btn.click()
    assert len(dialog.glossary_entries()) == 1  # declined

    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))
    dialog.delete_btn.click()
    assert dialog.glossary_entries() == []
    assert workspaces("demo").entries(EN) == []


def test_editor_requires_both_texts(qtbot, monkeypatch):
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning",
                        staticmethod(lambda *a, **k: warnings.append(1)))
    editor = glossary_dialog.GlossaryEntryDialog(_entry("", ""))
    qtbot.addWidget(editor)
    editor.source_edit.setText("田中")
    editor._accept_if_valid()
    assert warnings == [1] and editor.result() == 0
    editor.target_edit.setText("  Tanaka ")
    editor._accept_if_valid()
    assert editor.result() == 1
    assert editor.entry().target_text == "Tanaka"


def test_switching_series_and_language_reloads(qtbot, workspaces):
    workspaces("demo").propose(_entry("佐藤", "Sato"), EN)
    workspaces("other").propose(_entry("鈴木", "Suzuki"), EN)
    workspaces("other").propose(_entry("鈴木", "铃木"), TargetLang.ZH)
    dialog = _dialog(qtbot, workspaces, names=("demo", "other"))

    dialog.series_combo.setCurrentText("other")
    assert [e.target_text for e in dialog.pending_entries()] == ["Suzuki"]
    dialog.lang_combo.setCurrentText("zh")
    assert [e.target_text for e in dialog.pending_entries()] == ["铃木"]


def test_unavailable_workspace_shows_a_message_instead_of_crashing(qtbot):
    def broken(slug):
        raise ProviderUnavailableError("RAG requires chromadb.")

    dialog = _dialog(qtbot, broken)
    assert "chromadb" in dialog.status_label.text()
    assert dialog.pending_table.rowCount() == 0
    assert not dialog.approve_btn.isEnabled()


def test_banner_count_and_page_label(qtbot):
    banner = GlossaryBanner()
    qtbot.addWidget(banner)
    banner.show()
    banner.set_count(1)
    assert banner.isVisible() and "1 new glossary entry " in banner.label.text()
    # No emoji: many Linux systems have no font for it and draw a square.
    assert banner.label.text().isascii()
    banner.set_count(3)
    assert "3 new glossary entries" in banner.label.text()
    banner.set_count(0)
    assert not banner.isVisible()
    assert _page_label("job:ab page:0") == "page 1"
    assert _page_label("manual") == "manual"


# --- main window: banner after a job, Settings button --------------------------
def _glossary_responder(system, user, json_mode):
    """Page replies that suggest two mid-confidence entries (and SFX-free)."""
    if not user.startswith(PAGE_TRANSLATE_TASK):
        return json.dumps({"pass": True, "issues": [], "confidence": 0.9})
    bubbles = json.loads(user.strip().splitlines()[-1])["regions"]
    return json.dumps({
        "regions": [{"id": b["id"], "translation": f"EN {b['text']}"} for b in bubbles],
        "glossary": [
            {"source_text": "田中", "target_text": "Tanaka",
             "entry_type": "character", "confidence": 0.6},
            {"source_text": "世界", "target_text": "World",
             "entry_type": "setting", "confidence": 0.7}]}, ensure_ascii=False)


@pytest.fixture
def glossary_window(qtbot, fake_registry, tmp_path):
    from image_translator.ui.main_window import MainWindow

    registry, _ = fake_registry

    def _make(*, review: bool):
        config = AppConfig(models=ModelSelection(detector="fake", ocr="fake",
                                                 restorer="fake"),
                           review_before_render=review)
        service = PipelineService(config, registry=registry, compute=CPUBackend(),
                                  workspace_root=tmp_path / "ws",
                                  embedding_function=DeterministicEmbeddingFunction())
        # An existing entry the job's 世界 → World suggestion clashes with.
        service.create_workspace("demo").add_entry(
            _entry("世界", "Earth", 1.0), EN)

        def factory(job):
            return PipelineOrchestrator(
                registry=registry, compute=CPUBackend(),
                translation=TranslationOrchestrator(
                    FakeTranslationProvider(responder=_glossary_responder)),
                workspace=service.create_workspace(job.series_slug))

        window = MainWindow(config=config, service=service, orchestrator_factory=factory)
        qtbot.addWidget(window)
        window.series_edit.setText("demo")
        window.set_output_dir(tmp_path / "out")
        return window, service

    return _make


def test_banner_after_review_pause_approves_new_entries(qtbot, glossary_window,
                                                        make_image):
    window, service = glossary_window(review=True)
    window.open_image(make_image())
    window.start_translation(target_lang="en")
    qtbot.waitUntil(lambda: window.continue_btn.isEnabled(), timeout=15_000)

    assert not window.glossary_banner.isHidden()
    assert "2 new glossary entries" in window.glossary_banner.label.text()

    window.glossary_banner.approve_all_btn.click()

    ws = service.create_workspace("demo")
    assert ws.lookup_exact("田中", EN).target_text == "Tanaka"
    assert ws.lookup_exact("世界", EN).target_text == "Earth"  # clash not approved
    assert "1 new glossary entry " in window.glossary_banner.label.text()
    assert "clash" in window.statusBar().currentMessage()

    window._on_continue()
    qtbot.waitUntil(lambda: window.last_job_finished, timeout=15_000)
    assert window.last_error is None
    assert not window.glossary_banner.isHidden()  # the clash still needs a decision


def test_banner_after_job_without_review_opens_the_glossary(qtbot, glossary_window,
                                                            make_image, monkeypatch):
    window, _ = glossary_window(review=False)
    window.open_image(make_image())
    window.start_translation(target_lang="en")
    qtbot.waitUntil(lambda: window.last_job_finished, timeout=15_000)
    assert not window.glossary_banner.isHidden()

    opened = []

    def _exec(dialog):
        opened.append((dialog.series, dialog.target_lang,
                       sorted(e.source_text for e in dialog.pending_entries())))
        dialog.approve_all_new()
        dialog.pending_table.selectRow(0)
        dialog.reject_selected()  # the remaining clash
        return 0

    monkeypatch.setattr(GlossaryDialog, "exec", _exec)
    window.glossary_banner.review_btn.click()

    assert opened == [("demo", EN, ["世界", "田中"])]
    assert window.glossary_banner.isHidden()  # updated via `changed`


def test_new_job_hides_the_old_banner(qtbot, glossary_window, make_image):
    window, service = glossary_window(review=False)
    window.open_image(make_image())
    window.start_translation(target_lang="en")
    qtbot.waitUntil(lambda: window.last_job_finished, timeout=15_000)
    assert not window.glossary_banner.isHidden()

    # Same suggestions again: already queued by the first job, so this job
    # adds nothing new of its own and the banner stays hidden.
    window.start_translation(target_lang="en")
    assert window.glossary_banner.isHidden()
    qtbot.waitUntil(lambda: window.last_job_finished, timeout=15_000)
    assert window.glossary_banner.isHidden()
    assert len(service.create_workspace("demo").pending(EN)) == 2


def test_settings_button_opens_the_glossary_window(qtbot, glossary_window, monkeypatch):
    from image_translator.ui import settings_dialog

    window, _ = glossary_window(review=False)
    window.series_edit.setText("demo")
    opened = []
    monkeypatch.setattr(GlossaryDialog, "exec",
                        lambda dialog: opened.append(
                            (dialog.series, [e.target_text for e in dialog.glossary_entries()]))
                        or 0)

    def _click_glossary(self):
        self._glossary_btn.click()
        return 0

    monkeypatch.setattr(settings_dialog.SettingsDialog, "exec", _click_glossary)
    window._open_settings()

    assert opened == [("demo", ["Earth"])]


def test_settings_without_glossary_callback_has_no_button(qtbot, fake_keyring):
    from image_translator.registry.builtin import build_default_registry
    from image_translator.ui.settings_dialog import SettingsDialog

    dialog = SettingsDialog(AppConfig(), build_default_registry(), CPUBackend())
    qtbot.addWidget(dialog)
    assert dialog._glossary_btn.parent() is None  # never added to the form


def test_edited_entry_keeps_its_id(qtbot):
    entry = _entry("田中", "Tanaka")
    editor = glossary_dialog.GlossaryEntryDialog(entry)
    qtbot.addWidget(editor)
    editor.type_combo.setCurrentText("nickname")
    edited = editor.entry()
    assert edited == replace(entry, entry_type=EntryType.NICKNAME, confidence=1.0)


@pytest.mark.parametrize(("answer", "expected"), [
    (QMessageBox.StandardButton.No, [("佐藤", "Sato"), ("鈴木", "Suzuki")]),
    (QMessageBox.StandardButton.Yes, [("佐藤", "Suzuki")]),
])
def test_editing_into_an_existing_source_asks_first(qtbot, workspaces, monkeypatch,
                                                    answer, expected):
    ws = workspaces("demo")
    ws.add_entry(_entry("佐藤", "Sato", 1.0), EN)
    ws.add_entry(_entry("鈴木", "Suzuki", 1.0), EN)
    dialog = _dialog(qtbot, workspaces)
    dialog.entries_table.selectRow(1)  # 鈴木
    _accept_editor_with(monkeypatch, source="佐藤")
    asked = []
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *a, **k: asked.append(a[2]) or answer))

    dialog.edit_btn.click()

    assert asked and "Sato" in asked[0]
    assert [(e.source_text, e.target_text) for e in dialog.glossary_entries()] == expected


@pytest.mark.parametrize(("answer", "expected"), [
    (QMessageBox.StandardButton.No, "Tanaka"),
    (QMessageBox.StandardButton.Yes, "Tanaka-kun"),
])
def test_adding_an_existing_source_asks_before_replacing(qtbot, workspaces, monkeypatch,
                                                         answer, expected):
    workspaces("demo").add_entry(_entry("田中", "Tanaka", 1.0), EN)
    dialog = _dialog(qtbot, workspaces)
    _accept_editor_with(monkeypatch, source="田中", target="Tanaka-kun")
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: answer))

    dialog.add_btn.click()

    assert [(e.source_text, e.target_text) for e in dialog.glossary_entries()] == [
        ("田中", expected)]


def test_editing_without_a_clash_does_not_ask(qtbot, workspaces, monkeypatch):
    workspaces("demo").add_entry(_entry("田中", "Tanaka", 1.0), EN)
    dialog = _dialog(qtbot, workspaces)
    _accept_editor_with(monkeypatch, target="Tanaka-kun")
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *a, **k: pytest.fail("asked needlessly")))
    dialog.edit_btn.click()
    assert [e.target_text for e in dialog.glossary_entries()] == ["Tanaka-kun"]
