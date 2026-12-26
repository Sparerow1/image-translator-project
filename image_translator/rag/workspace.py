"""Per-series RAG workspace backed by ChromaDB.

One workspace per manga series, with **separate glossary collections per
target language** (ZH / EN). Writes are confidence-gated and never auto-
overwrite an existing canonical translation (``PLAN.md`` "RAG — series
workspaces", "Confidence thresholds").

ChromaDB and sentence-transformers are optional (``rag`` extra). The workspace
accepts an injected ``client`` and ``embedding_function`` so tests run fully in
memory and offline; in production it persists under
``~/.cache/image-translator/workspaces/{series_slug}/`` and embeds with
``multilingual-e5-small`` when available.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import threading
from dataclasses import asdict, replace
from enum import Enum
from pathlib import Path
from typing import Any

from ..config import workspaces_dir
from ..errors import ProviderUnavailableError
from ..models.enums import TargetLang
from ..models.translation import EntryType, GlossaryEntry, GlossaryHit

logger = logging.getLogger(__name__)

AUTO_WRITE_THRESHOLD = 0.85
REVIEW_THRESHOLD = 0.50


def _workspace_errors() -> tuple[type[Exception], ...]:
    errors: tuple[type[Exception], ...] = (
        ProviderUnavailableError, RuntimeError, OSError, ValueError)
    try:
        from chromadb.errors import ChromaError
    except ImportError:
        return errors
    return (*errors, ChromaError)


# Errors a workspace call can raise: ChromaDB missing or failing, or an
# unreadable pending-queue file. UI code catches these at slot boundaries.
WORKSPACE_ERRORS = _workspace_errors()


class WriteOutcome(str, Enum):
    """Result of proposing a glossary entry (``PLAN.md`` confidence gates)."""

    AUTO_WRITTEN = "auto_written"
    QUEUED = "queued"
    DISCARDED = "discarded"
    CONFLICT_QUEUED = "conflict_queued"


class DeterministicEmbeddingFunction:
    """Offline, dependency-free embedding for tests and CPU-only fallback.

    Hashes character n-grams into a fixed-dimension vector. Not semantically
    strong, but stable and offline so the RAG plumbing is testable without
    downloading ``multilingual-e5-small``.
    """

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    @staticmethod
    def name() -> str:
        return "deterministic-hash"

    def __call__(self, input: list[str]) -> list[list[float]]:  # noqa: A002 - chroma API
        vectors: list[list[float]] = []
        for text in input:
            vec = [0.0] * self.dim
            tokens = list(text) + [text[i:i + 2] for i in range(len(text) - 1)]
            for token in tokens:
                h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
                vec[h % self.dim] += 1.0
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


def _build_embedding_function():  # noqa: ANN202
    """Return e5 if available, else the deterministic offline fallback."""
    try:
        from chromadb.utils import embedding_functions

        return embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="intfloat/multilingual-e5-small"
        )
    except Exception:  # sentence-transformers/network unavailable
        logger.warning("multilingual-e5-small unavailable; using offline embeddings",
                       exc_info=True)
        return DeterministicEmbeddingFunction()


def _locked(method):  # noqa: ANN001, ANN202 - small internal decorator
    """Run a :class:`SeriesWorkspace` method under the workspace lock."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


class SeriesWorkspace:
    """Glossary store + review queue for one series."""

    def __init__(self, series_slug: str, *, client: Any = None,
                 embedding_function: Any = None, root: Path | None = None) -> None:
        self.series_slug = series_slug
        self._root = (root or workspaces_dir()) / series_slug
        self._ef = embedding_function or _build_embedding_function()
        self._client = client or self._build_client()
        self._collections: dict[str, Any] = {}
        # The pipeline thread (propose) and the GUI (approve/reject/edit) can
        # share one workspace; serialize its read-modify-write operations.
        self._lock = threading.RLock()

    @property
    def uses_offline_embeddings(self) -> bool:
        """Whether the e5 model couldn't be loaded and the simple stand-in is used."""
        return isinstance(self._ef, DeterministicEmbeddingFunction)

    def _build_client(self):  # noqa: ANN202
        try:
            import chromadb
            from chromadb.config import Settings
        except ImportError as exc:
            raise ProviderUnavailableError(
                "RAG requires chromadb. Install 'image-translator[rag]'."
            ) from exc
        self._root.mkdir(parents=True, exist_ok=True)
        # Chroma reports usage to its makers unless told not to.
        return chromadb.PersistentClient(path=str(self._root),
                                         settings=Settings(anonymized_telemetry=False))

    def _collection(self, target_lang: TargetLang):  # noqa: ANN202
        name = f"glossary_{target_lang.value}"
        if name not in self._collections:
            self._collections[name] = self._client.get_or_create_collection(
                name=name, embedding_function=self._ef,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collections[name]

    # --- lookup -----------------------------------------------------------
    @_locked
    def lookup(self, source_text: str, target_lang: TargetLang, *,
               n_results: int = 3, min_score: float = 0.0) -> list[GlossaryHit]:
        """Return canonical glossary hits for ``source_text``.

        If a hit's canonical translation exists, the translator must use it
        (``PLAN.md`` "Query at translate time").
        """
        collection = self._collection(target_lang)
        if collection.count() == 0:
            return []
        result = collection.query(query_texts=[source_text],
                                   n_results=min(n_results, collection.count()))
        hits: list[GlossaryHit] = []
        ids = result["ids"][0]
        distances = result["distances"][0]
        metadatas = result["metadatas"][0]
        for canonical_id, distance, meta in zip(ids, distances, metadatas, strict=False):
            score = 1.0 - float(distance)  # cosine distance -> similarity
            if score < min_score:
                continue
            hits.append(GlossaryHit(entry=_entry_from_meta(meta, canonical_id),
                                    score=score))
        return hits

    @_locked
    def lookup_exact(self, source_text: str, target_lang: TargetLang
                     ) -> GlossaryEntry | None:
        """Return an entry whose ``source_text`` (or alias) matches exactly.

        Matches on ``source_text`` are found by a metadata query, so they are
        found however large the glossary is; aliases are checked among the
        nearest similarity hits.
        """
        matches = self._entries_with_source(source_text, target_lang)
        if matches:
            return matches[0]
        for hit in self.lookup(source_text, target_lang, n_results=5):
            entry = hit.entry
            if source_text == entry.source_text or source_text in entry.aliases:
                return entry
        return None

    # --- writes -----------------------------------------------------------
    @_locked
    def propose(self, entry: GlossaryEntry, target_lang: TargetLang
                ) -> WriteOutcome:
        """Apply the confidence/conflict gate to a proposed glossary entry."""
        existing = self.lookup_exact(entry.source_text, target_lang)
        if existing is not None and existing.target_text != entry.target_text:
            self._queue(entry, target_lang)
            return WriteOutcome.CONFLICT_QUEUED
        if existing is not None and existing.target_text == entry.target_text:
            return WriteOutcome.DISCARDED  # already canonical
        if entry.confidence >= AUTO_WRITE_THRESHOLD:
            self.add_entry(entry, target_lang)
            return WriteOutcome.AUTO_WRITTEN
        if entry.confidence >= REVIEW_THRESHOLD:
            self._queue(entry, target_lang)
            return WriteOutcome.QUEUED
        return WriteOutcome.DISCARDED

    @_locked
    def add_entry(self, entry: GlossaryEntry, target_lang: TargetLang) -> None:
        """Write an entry directly (auto-write, manual add or edit).

        Upserts by ``canonical_id``, so writing an edited copy of an entry
        replaces it.
        """
        collection = self._collection(target_lang)
        collection.upsert(
            ids=[entry.canonical_id],
            documents=[entry.source_text],
            metadatas=[_meta_from_entry(entry)],
        )

    @_locked
    def entries(self, target_lang: TargetLang) -> list[GlossaryEntry]:
        """Return every canonical entry for ``target_lang``, sorted by source."""
        result = self._collection(target_lang).get(include=["metadatas"])
        entries = [_entry_from_meta(meta, canonical_id)
                   for canonical_id, meta in zip(result["ids"], result["metadatas"],
                                                 strict=False)]
        return sorted(entries, key=lambda e: (e.source_text, e.target_text))

    @_locked
    def delete_entry(self, canonical_id: str, target_lang: TargetLang) -> None:
        """Remove a canonical entry; unknown ids are ignored."""
        self._collection(target_lang).delete(ids=[canonical_id])

    @_locked
    def entries_with_source(self, source_text: str, target_lang: TargetLang
                            ) -> list[GlossaryEntry]:
        """Canonical entries whose ``source_text`` is exactly ``source_text``."""
        return self._entries_with_source(source_text, target_lang)

    @_locked
    def save_entry(self, entry: GlossaryEntry, target_lang: TargetLang) -> None:
        """Write an edited entry and drop any *other* entry with its source text.

        Used when the user edits an approved entry: if the new source text
        is already used by another entry, the edit replaces it, so one source
        never has two translations. The UI asks before calling this.
        """
        for other in self._entries_with_source(entry.source_text, target_lang):
            if other.canonical_id != entry.canonical_id:
                self.delete_entry(other.canonical_id, target_lang)
        self.add_entry(entry, target_lang)

    def _entries_with_source(self, source_text: str, target_lang: TargetLang
                             ) -> list[GlossaryEntry]:
        collection = self._collection(target_lang)
        if collection.count() == 0:
            return []
        result = collection.get(where={"source_text": source_text},
                                include=["metadatas"])
        return [_entry_from_meta(meta, canonical_id)
                for canonical_id, meta in zip(result["ids"], result["metadatas"],
                                              strict=False)]

    # --- pending review queue (JSON sidecar) ------------------------------
    def _pending_path(self, target_lang: TargetLang) -> Path:
        self._root.mkdir(parents=True, exist_ok=True)
        return self._root / f"pending_{target_lang.value}.json"

    def _queue(self, entry: GlossaryEntry, target_lang: TargetLang) -> None:
        """Add ``entry`` to the review queue unless the same pair is queued.

        The same name is proposed on every page it appears on; queueing it
        once keeps the queue readable. The first proposal (and its
        ``first_seen``) is kept.
        """
        pending = self.pending(target_lang)
        key = (entry.source_text, entry.target_text)
        if any((e.source_text, e.target_text) == key for e in pending):
            return
        pending.append(entry)
        self._write_pending(pending, target_lang)

    def _write_pending(self, pending: list[GlossaryEntry],
                       target_lang: TargetLang) -> None:
        self._pending_path(target_lang).write_text(
            json.dumps([_serialize_entry(e) for e in pending], ensure_ascii=False,
                       indent=2),
            encoding="utf-8",
        )

    @_locked
    def pending(self, target_lang: TargetLang) -> list[GlossaryEntry]:
        """Return entries queued for glossary review."""
        path = self._pending_path(target_lang)
        if not path.exists():
            return []
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [_deserialize_entry(item) for item in raw]

    @_locked
    def conflicting_entry(self, entry: GlossaryEntry, target_lang: TargetLang
                          ) -> GlossaryEntry | None:
        """The canonical entry a pending ``entry`` clashes with, if any.

        A clash is a canonical entry with the same ``source_text`` but a
        different ``target_text``.
        """
        for existing in self._entries_with_source(entry.source_text, target_lang):
            if existing.target_text != entry.target_text:
                return existing
        return None

    @_locked
    def approve(self, entry: GlossaryEntry, target_lang: TargetLang) -> GlossaryEntry:
        """Approve a pending entry: write it and drop it from the queue.

        ``entry`` may be an edited copy of the queued one (same
        ``canonical_id``). If a canonical entry already has the same source
        text, the approved translation **replaces** it: the old entry's
        ``canonical_id`` and aliases are kept so links to it survive, and any
        other entries with that source text are removed.

        Returns:
            The entry as written.
        """
        existing = self._entries_with_source(entry.source_text, target_lang)
        written = entry
        if existing:
            keep = existing[0]
            written = replace(entry, canonical_id=keep.canonical_id,
                              aliases=keep.aliases or entry.aliases)
            for extra in existing[1:]:
                self.delete_entry(extra.canonical_id, target_lang)
        self.add_entry(written, target_lang)
        self._remove_pending(entry.canonical_id, target_lang)
        return written

    @_locked
    def reject(self, entry: GlossaryEntry, target_lang: TargetLang) -> None:
        """Drop a pending entry without writing it."""
        self._remove_pending(entry.canonical_id, target_lang)

    def _remove_pending(self, canonical_id: str, target_lang: TargetLang) -> None:
        remaining = [e for e in self.pending(target_lang)
                     if e.canonical_id != canonical_id]
        self._write_pending(remaining, target_lang)


def list_series(root: Path | None = None) -> list[str]:
    """Return the series that have a workspace on disk, sorted by name.

    Args:
        root: Workspaces folder; defaults to :func:`workspaces_dir`.
    """
    base = root or workspaces_dir()
    if not base.is_dir():
        return []
    return sorted(child.name for child in base.iterdir() if child.is_dir())


def _meta_from_entry(entry: GlossaryEntry) -> dict[str, Any]:
    return {
        "source_text": entry.source_text,
        "target_text": entry.target_text,
        "entry_type": entry.entry_type.value,
        "aliases": json.dumps(list(entry.aliases), ensure_ascii=False),
        "confidence": entry.confidence,
        "first_seen": entry.first_seen,
    }


def _entry_from_meta(meta: dict[str, Any], canonical_id: str) -> GlossaryEntry:
    return GlossaryEntry(
        source_text=str(meta.get("source_text", "")),
        target_text=str(meta.get("target_text", "")),
        entry_type=EntryType(str(meta.get("entry_type", "character"))),
        canonical_id=canonical_id,
        aliases=tuple(json.loads(meta.get("aliases", "[]"))),
        confidence=float(meta.get("confidence", 1.0)),
        first_seen=str(meta.get("first_seen", "")),
    )


def _serialize_entry(entry: GlossaryEntry) -> dict[str, Any]:
    data = asdict(entry)
    data["entry_type"] = entry.entry_type.value
    data["aliases"] = list(entry.aliases)
    return data


def _deserialize_entry(data: dict[str, Any]) -> GlossaryEntry:
    return GlossaryEntry(
        source_text=data["source_text"],
        target_text=data["target_text"],
        entry_type=EntryType(data.get("entry_type", "character")),
        canonical_id=data["canonical_id"],
        aliases=tuple(data.get("aliases", [])),
        confidence=float(data.get("confidence", 1.0)),
        first_seen=data.get("first_seen", ""),
    )
