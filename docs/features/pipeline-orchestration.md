# Pipeline orchestration

## What it does

Runs a job's pages through the full visual-translation pipeline:
**detect → crop → ocr → translate → [review] → restore → typeset → export**
(`PLAN.md` "Core pipeline" / "Architecture"). Progress streams stage-by-stage
so the UI can show a progress bar and per-region previews. When review is
enabled the run **pauses** after translation and resumes after the user edits
regions — review is modelled as a pause point, not a special-cased branch.

## How it's implemented

- `image_translator/pipeline/orchestrator.py` — `PipelineOrchestrator`
  (see `docs/reference/image_translator/pipeline.md`). One method per stage;
  `run()` runs everything, `run_pre_review()` stops after translate,
  `resume_post_review()` finishes restore→typeset→export. Emits
  `StageResult` items.
- `JobState` carries the mutable per-page state (`Page` objects with
  `regions`, `crops`, `translated`) across the review pause.
- Model resolution goes through `ModelRegistry` (never concrete classes);
  the translation provider is resolved per source language by
  `services/pipeline_service.py`.
- The UI driver is `ui/worker.py` `PipelineWorker` (QThread); wiring lives in
  `ui/main_window.py`.

## Configuration

- `AppConfig.models` (`config.py`) selects the per-stage model ids.
- `AppConfig.review_before_render` toggles the review pause.
- `TranslationJob.output_dir` controls where exports are written.

## Testing

- `tests/integration/test_pipeline.py` — full run on a generated image and a
  real JA sample; asserts all stages fire, output written, two translated
  regions produced, furigana excluded from OCR crops.
- `tests/integration/test_review_pause_and_service.py` — pre-review →
  edit a region → resume; asserts edits reach the exported result.
- `tests/e2e/test_app_flow.py` — drives the pipeline through `MainWindow`.

## Status

Complete for the orchestration/flow. Real upstream inference for detection
and restoration is still stubbed (see `docs/PROGRESS.md`).
