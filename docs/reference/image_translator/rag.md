# `image_translator/rag/`

## Overview

`SeriesWorkspace` (`PLAN.md` "RAG — series workspaces") — a per-series
ChromaDB glossary with separate collections per target language and
confidence-gated writes.

## `workspace.py`

### Constants
- `AUTO_WRITE_THRESHOLD = 0.85`, `REVIEW_THRESHOLD = 0.50`.
- `WriteOutcome` — `AUTO_WRITTEN`/`QUEUED`/`DISCARDED`/`CONFLICT_QUEUED`.

### `DeterministicEmbeddingFunction`
- Offline hash embedding (fixed dim) used for tests and when
  `sentence-transformers`/`multilingual-e5-small` is unavailable.

### `SeriesWorkspace`
- `__init__(series_slug, *, client=None, embedding_function=None, root=None)`
  — injectable client/embedding for offline tests; otherwise a
  `PersistentClient` under `workspaces/{slug}/` and e5 embeddings.
- `lookup(source_text, target_lang, *, n_results, min_score)` /
  `lookup_exact(...)` — query the per-target collection.
- `propose(entry, target_lang) -> WriteOutcome` — confidence/conflict gate:
  ≥0.85 auto-write, 0.50–0.84 queue, <0.50 discard, conflict→queue (never
  overwrite an existing canonical target).
- `add_entry(...)` — direct write (auto-write / review approval).
- `pending(target_lang)` / `approve(entry, target_lang)` — JSON-sidecar
  review queue.
