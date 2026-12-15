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

## Reviewing the glossary (roadmap step 7)

- **Series Glossary window** (Settings → *Series Glossary…*, or *Review…* on
  the banner): pick a series and EN/ZH.
  - *Pending* tab: source, suggested translation, type, confidence, the page
    it was first seen on, and ⚠ with the current translation when it clashes.
    **Approve**, **Edit & approve…**, **Reject**, **Approve all new**
    (skips clashes).
  - *Glossary* tab: every approved entry; **Add…**, **Edit…**, **Delete**
    (confirmed). Adding or editing into a source text that already has a
    translation asks before replacing it.
  - Approving a clash **replaces** the old translation (user decision, D7).
- **Banner** under the main controls: "N new glossary entries from this job
  need review", shown at the review pause and when the job finishes (also
  with review off), with **Approve all new** (this job's non-clashing
  entries) and **Review…**. Hidden when a new job starts or nothing is left.
- The same suggestion on many pages is queued **once**.

Implemented in `image_translator/ui/glossary_dialog.py` (`GlossaryDialog`,
`GlossaryEntryDialog`, `GlossaryBanner`) and `ui/main_window.py`
(`job_pending_glossary`, `approve_job_glossary`, `open_glossary`). See
`docs/reference/image_translator/rag.md` and
`docs/reference/image_translator/services-ui-and-core.md`.

## Testing

- `tests/integration/test_rag_workspace.py` — auto-write+lookup,
  mid-confidence queue, low-confidence discard, conflict never overwrites,
  per-target-language separation, approve moves pending→canonical; queue
  dedupe, approve-replaces-clash (old and new API), edited approvals, reject,
  list/edit/delete, `save_entry`, exact lookup in a large glossary,
  `list_series`, concurrent queue writes. Runs on a real ChromaDB
  `PersistentClient` (unique tmp path per test) with the deterministic
  embedding.
- `tests/integration/test_page_translation.py` — a suggestion repeated on
  every page is queued once.
- `tests/e2e/test_glossary_ui.py` — the window (clash marking, approve,
  reject, approve all new, edit & approve, add/edit/delete, replace prompts,
  series/language switching, unavailable workspace), the banner after the
  review pause and after a job without review, and the Settings button.

## Status

Complete & tested (2026-12-15). Follow-ups (banner count across jobs,
first-open delay, aliases, remembering rejections) are in
`docs/PROGRESS.md`.
