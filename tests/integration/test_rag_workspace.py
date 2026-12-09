"""Integration tests for the ChromaDB-backed series workspace (offline)."""

from __future__ import annotations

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
