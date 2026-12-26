# `image_translator/rag/`

## Overview

`SeriesWorkspace` (`PLAN.md` "RAG — series workspaces") — a per-series
ChromaDB glossary with separate collections per target language and
confidence-gated writes, plus the management operations the Series
Glossary window (roadmap step 7) uses.

## `workspace.py`

### Constants
- `AUTO_WRITE_THRESHOLD = 0.85`, `REVIEW_THRESHOLD = 0.50`.
- `WriteOutcome` — `AUTO_WRITTEN`/`QUEUED`/`DISCARDED`/`CONFLICT_QUEUED`.
- `WORKSPACE_ERRORS` — exceptions a workspace call can raise
  (`ProviderUnavailableError`, `RuntimeError`, `OSError`, `ValueError`, and
  chromadb's `ChromaError` when installed). UI slots catch these.

### `list_series(root=None) -> list[str]`
Series folders under `root` (default `workspaces_dir()`), sorted; `[]` if the
folder doesn't exist.

### `DeterministicEmbeddingFunction`
- Offline hash embedding (fixed dim) used for tests and when
  `sentence-transformers`/`multilingual-e5-small` is unavailable.

### `SeriesWorkspace`
- `__init__(series_slug, *, client=None, embedding_function=None, root=None)`
  — injectable client/embedding for offline tests; otherwise a
  `PersistentClient` under `workspaces/{slug}/` and e5 embeddings.
  Chroma's usage reporting is off.
- `uses_offline_embeddings` — whether e5 couldn't be loaded (the reason is logged).
- **Thread safety:** one `RLock` per instance (`_locked` decorator) guards
  every public read/write, so the pipeline thread (`propose`) and the GUI
  (approve/reject/edit) can share a workspace. It works because both use the
  same instance — `PipelineService.create_workspace` caches one per series.
- `lookup(source_text, target_lang, *, n_results, min_score)` — similarity
  hits from the per-target collection.
- `lookup_exact(source_text, target_lang)` — exact `source_text` match via a
  metadata `where` query (found however large the glossary is), else an
  alias among the nearest hits.
- `entries_with_source(source_text, target_lang)` — all canonical entries with
  exactly that source text.
- `propose(entry, target_lang) -> WriteOutcome` — confidence/conflict gate:
  ≥0.85 auto-write, 0.50–0.84 queue, <0.50 discard, conflict→queue (never
  overwritten automatically).
- `add_entry(entry, target_lang)` — upsert by `canonical_id` (auto-write,
  edits).
- `entries(target_lang)` — every canonical entry, sorted by source text.
- `delete_entry(canonical_id, target_lang)` — remove; unknown ids ignored.
- `save_entry(entry, target_lang)` — write an edited entry and delete any
  *other* entry with its source text (one translation per source).
- `pending(target_lang)` — the JSON-sidecar review queue
  (`pending_{lang}.json`). Queueing skips a (source, target) pair that is
  already queued, keeping the first `first_seen`.
- `conflicting_entry(entry, target_lang)` — the canonical entry with the same
  source but a different translation, or None.
- `approve(entry, target_lang) -> GlossaryEntry` — write a pending entry (or
  an edited copy with the same `canonical_id`) and remove it from the queue.
  If the source text already has a canonical entry, the approved translation
  **replaces** it, keeping the old `canonical_id` and aliases; extra
  duplicates are deleted. Also used for manual adds. Returns what was
  written.
- `reject(entry, target_lang)` — remove a pending entry without writing it.
