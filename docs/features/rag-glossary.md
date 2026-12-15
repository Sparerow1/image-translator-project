# RAG series glossary

## What it does

Keeps a **per-series** glossary so names, nicknames, settings, and jargon
translate consistently across pages and jobs (`PLAN.md` "RAG — series
workspaces"). Separate glossary collections per target language (e.g.
田中→Tanaka for EN, 田中→田中 for ZH). At translate time the orchestrator
queries the glossary and **must** use a canonical translation if one exists;
new candidates are written back under confidence gates.

## How it's implemented

- `image_translator/rag/workspace.py` — `SeriesWorkspace` (ChromaDB):
  - `lookup()` / `lookup_exact()` — query the per-target collection.
  - `propose()` — apply the confidence/conflict gate:
    **≥ 0.85 → auto-write**, **0.50–0.84 → review queue**,
    **< 0.50 → discard**, **conflict with an existing canonical target →
    always queue (never overwrite)**.
  - `pending()` / `approve()` — JSON-sidecar review queue.
  - Embeddings: `multilingual-e5-small` when `sentence-transformers` is
    present, else a deterministic offline hash embedding fallback.
- Glossary candidates come from the page translation reply itself (its
  `glossary` list, with the model's own confidence; since step 6 there is no
  separate glossary call). `PipelineOrchestrator._update_glossary` calls
  `propose()` after each page, so later pages in a job see earlier entries.
  Each page prompt carries the merged glossary hits of all its bubbles.

See `docs/reference/image_translator/rag.md`.

## Configuration

- Workspaces live under `~/.cache/image-translator/workspaces/{series_slug}/`.
- The series is chosen per job (`TranslationJob.series_slug`, MainWindow
  "Series" field).
- Thresholds: `AUTO_WRITE_THRESHOLD = 0.85`, `REVIEW_THRESHOLD = 0.50`.

## Testing

- `tests/integration/test_rag_workspace.py` — auto-write+lookup,
  mid-confidence queue, low-confidence discard, conflict never overwrites,
  per-target-language separation, approve moves pending→canonical. Runs on a
  real ChromaDB `PersistentClient` (unique tmp path per test) with the
  deterministic embedding.

## Status

Backend complete & tested. A dedicated *Settings → Series Glossary*
management panel and the review-UI "N pending entries" banner are not yet
built (see `docs/PROGRESS.md`).
