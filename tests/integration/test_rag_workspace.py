"""Integration tests for the ChromaDB-backed series workspace (offline)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from image_translator.models.enums import TargetLang
from image_translator.models.translation import EntryType, GlossaryEntry
from image_translator.rag.workspace import (
    DeterministicEmbeddingFunction,
    SeriesWorkspace,
    WriteOutcome,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def workspace(tmp_path):
    # A PersistentClient under a unique tmp_path isolates each test; chromadb's
    # EphemeralClient shares global in-process state and would leak entries.
    return SeriesWorkspace(
        "demo", embedding_function=DeterministicEmbeddingFunction(), root=tmp_path)


def _entry(source, target, confidence):
    return GlossaryEntry(source_text=source, target_text=target,
                         entry_type=EntryType.CHARACTER, confidence=confidence)


def test_high_confidence_auto_writes_and_is_found(workspace):
    outcome = workspace.propose(_entry("田中", "Tanaka", 0.9), TargetLang.EN)
    assert outcome is WriteOutcome.AUTO_WRITTEN
    hits = workspace.lookup("田中", TargetLang.EN)
    assert hits and hits[0].entry.target_text == "Tanaka"


def test_mid_confidence_queues_for_review(workspace):
    outcome = workspace.propose(_entry("佐藤", "Sato", 0.6), TargetLang.EN)
    assert outcome is WriteOutcome.QUEUED
    pending = workspace.pending(TargetLang.EN)
    assert [e.source_text for e in pending] == ["佐藤"]
    assert workspace.lookup("佐藤", TargetLang.EN) == []  # not canonical yet


def test_low_confidence_discarded(workspace):
    assert workspace.propose(_entry("x", "y", 0.2), TargetLang.EN) is \
        WriteOutcome.DISCARDED


def test_conflict_never_overwrites(workspace):
    workspace.propose(_entry("田中", "Tanaka", 0.95), TargetLang.EN)
    outcome = workspace.propose(_entry("田中", "Other", 0.99), TargetLang.EN)
    assert outcome is WriteOutcome.CONFLICT_QUEUED
    assert workspace.lookup_exact("田中", TargetLang.EN).target_text == "Tanaka"


def test_separate_glossaries_per_target_language(workspace):
    workspace.propose(_entry("田中", "Tanaka", 0.9), TargetLang.EN)
    workspace.propose(_entry("田中", "田中-zh", 0.9), TargetLang.ZH)
    assert workspace.lookup_exact("田中", TargetLang.EN).target_text == "Tanaka"
    assert workspace.lookup_exact("田中", TargetLang.ZH).target_text == "田中-zh"


def test_approve_moves_pending_to_canonical(workspace):
    workspace.propose(_entry("佐藤", "Sato", 0.6), TargetLang.EN)
    pending = workspace.pending(TargetLang.EN)[0]
    workspace.approve(pending, TargetLang.EN)
    assert workspace.lookup_exact("佐藤", TargetLang.EN).target_text == "Sato"
    assert workspace.pending(TargetLang.EN) == []


# --- glossary management (roadmap step 7) -------------------------------------
def test_same_pending_pair_is_queued_once(workspace):
    # Regression: the same name was queued again on every page it appeared on.
    first = replace(_entry("佐藤", "Sato", 0.6), first_seen="job:a page:0")
    workspace.propose(first, TargetLang.EN)
    workspace.propose(replace(_entry("佐藤", "Sato", 0.7), first_seen="job:a page:4"),
                      TargetLang.EN)
    workspace.propose(_entry("佐藤", "Satou", 0.6), TargetLang.EN)  # different pair
    pending = workspace.pending(TargetLang.EN)
    assert [(e.source_text, e.target_text) for e in pending] == [
        ("佐藤", "Sato"), ("佐藤", "Satou")]
    assert pending[0].first_seen == "job:a page:0"


def test_approving_a_conflict_replaces_the_canonical_entry(workspace):
    # Regression: approving a clash added a second entry with the same source.
    workspace.propose(replace(_entry("田中", "Tanaka", 0.95), aliases=("タナカ",)),
                      TargetLang.EN)
    original = workspace.lookup_exact("田中", TargetLang.EN)
    assert workspace.propose(_entry("田中", "Tanaka-san", 0.9), TargetLang.EN) is \
        WriteOutcome.CONFLICT_QUEUED
    pending = workspace.pending(TargetLang.EN)[0]
    assert workspace.conflicting_entry(pending, TargetLang.EN) == original

    written = workspace.approve(pending, TargetLang.EN)

    entries = workspace.entries(TargetLang.EN)
    assert [(e.source_text, e.target_text) for e in entries] == [("田中", "Tanaka-san")]
    assert written.canonical_id == original.canonical_id  # entity link kept
    assert entries[0].aliases == ("タナカ",)
    assert workspace.pending(TargetLang.EN) == []
    assert workspace.conflicting_entry(pending, TargetLang.EN) is None


def test_approve_accepts_an_edited_copy(workspace):
    workspace.propose(_entry("佐藤", "Sato", 0.6), TargetLang.EN)
    pending = workspace.pending(TargetLang.EN)[0]
    workspace.approve(replace(pending, target_text="Satō", entry_type=EntryType.NICKNAME),
                      TargetLang.EN)
    entry = workspace.lookup_exact("佐藤", TargetLang.EN)
    assert (entry.target_text, entry.entry_type) == ("Satō", EntryType.NICKNAME)
    assert workspace.pending(TargetLang.EN) == []


def test_reject_drops_only_that_pending_entry(workspace):
    workspace.propose(_entry("佐藤", "Sato", 0.6), TargetLang.EN)
    workspace.propose(_entry("鈴木", "Suzuki", 0.6), TargetLang.EN)
    sato, suzuki = workspace.pending(TargetLang.EN)
    workspace.reject(sato, TargetLang.EN)
    assert workspace.pending(TargetLang.EN) == [suzuki]
    assert workspace.lookup_exact("佐藤", TargetLang.EN) is None


def test_entries_lists_edits_and_deletes_canonical_entries(workspace):
    assert workspace.entries(TargetLang.EN) == []
    workspace.add_entry(_entry("鈴木", "Suzuki", 1.0), TargetLang.EN)
    workspace.add_entry(_entry("田中", "Tanaka", 1.0), TargetLang.EN)
    workspace.add_entry(_entry("田中", "x", 1.0), TargetLang.ZH)  # other language
    tanaka = workspace.lookup_exact("田中", TargetLang.EN)

    workspace.add_entry(replace(tanaka, target_text="Tanaka-kun"), TargetLang.EN)
    assert [(e.source_text, e.target_text) for e in workspace.entries(TargetLang.EN)] == [
        ("田中", "Tanaka-kun"), ("鈴木", "Suzuki")]

    workspace.delete_entry(tanaka.canonical_id, TargetLang.EN)
    workspace.delete_entry("no-such-id", TargetLang.EN)
    assert [e.source_text for e in workspace.entries(TargetLang.EN)] == ["鈴木"]
    assert len(workspace.entries(TargetLang.ZH)) == 1


def test_lookup_exact_finds_source_matches_in_a_large_glossary(workspace):
    for i in range(40):
        workspace.add_entry(_entry(f"名前{i}", f"Name{i}", 1.0), TargetLang.EN)
    assert workspace.lookup_exact("名前17", TargetLang.EN).target_text == "Name17"


def test_list_series_returns_workspace_folders(tmp_path):
    from image_translator.rag.workspace import list_series

    assert list_series(tmp_path / "absent") == []
    for slug in ("one-piece", "bocchi"):
        SeriesWorkspace(slug, embedding_function=DeterministicEmbeddingFunction(),
                        root=tmp_path)
    (tmp_path / "stray.txt").write_text("x")
    assert list_series(tmp_path) == ["bocchi", "one-piece"]


def test_approving_a_conflict_leaves_one_entry_for_the_source(workspace):
    # Regression (old API only): approve used to add a second canonical entry.
    workspace.propose(_entry("田中", "Tanaka", 0.95), TargetLang.EN)
    workspace.propose(_entry("田中", "Tanaka-san", 0.9), TargetLang.EN)
    workspace.approve(workspace.pending(TargetLang.EN)[0], TargetLang.EN)
    hits = [h.entry for h in workspace.lookup("田中", TargetLang.EN, n_results=5)
            if h.entry.source_text == "田中"]
    assert [e.target_text for e in hits] == ["Tanaka-san"]


def test_save_entry_replaces_another_entry_with_the_same_source(workspace):
    workspace.add_entry(_entry("佐藤", "Sato", 1.0), TargetLang.EN)
    workspace.add_entry(_entry("鈴木", "Suzuki", 1.0), TargetLang.EN)
    suzuki = workspace.lookup_exact("鈴木", TargetLang.EN)

    workspace.save_entry(replace(suzuki, source_text="佐藤"), TargetLang.EN)

    assert [(e.source_text, e.target_text) for e in workspace.entries(TargetLang.EN)] == [
        ("佐藤", "Suzuki")]
    assert workspace.entries_with_source("佐藤", TargetLang.EN)[0].canonical_id == \
        suzuki.canonical_id


def test_concurrent_queue_writes_lose_nothing(workspace):
    # The pipeline thread queues suggestions while the GUI approves/rejects.
    import threading

    for i in range(10):
        workspace.propose(_entry(f"既存{i}", f"Old{i}", 0.6), TargetLang.EN)
    to_reject = workspace.pending(TargetLang.EN)

    def propose_many():
        for i in range(25):
            workspace.propose(_entry(f"新{i}", f"New{i}", 0.6), TargetLang.EN)

    def reject_all():
        for entry in to_reject:
            workspace.reject(entry, TargetLang.EN)

    threads = [threading.Thread(target=propose_many), threading.Thread(target=reject_all)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(e.target_text for e in workspace.pending(TargetLang.EN)) == sorted(
        f"New{i}" for i in range(25))


def test_usage_reporting_to_chroma_is_off(tmp_path, monkeypatch):
    import chromadb

    from image_translator.rag.workspace import DeterministicEmbeddingFunction, SeriesWorkspace

    monkeypatch.delenv("ANONYMIZED_TELEMETRY", raising=False)
    used = {}
    monkeypatch.setattr(chromadb, "PersistentClient", lambda **options: used.update(options))
    SeriesWorkspace("demo", root=tmp_path, embedding_function=DeterministicEmbeddingFunction())
    assert used["settings"].anonymized_telemetry is False
