# `image_translator/` — services, UI, and core modules

## `services/pipeline_service.py`

- `build_translation_provider(config, target_lang)` — resolves the
  translation provider: `auto` → Sakura for ZH (JA→ZH-only model), Ollama
  (Qwen 2.5 by default) for EN; or a named provider (`sakura`, `ollama`,
  `transformers`, `claude`, `openai`). Unknown names raise `ValueError`.
- `build_translation_orchestrator(config, target_lang)` — provider,
  temperature (local vs cloud) and `page_review=page_review_enabled(config)`.
- `page_review_enabled(config) -> bool` — resolves
  `providers.page_review`: `auto` → on only for `claude`/`openai`; `on`/`off`
  force it.
- `PipelineService(config, *, registry=None, compute=None, workspace_root=None, embedding_function=None)` — shares a
  registry + compute backend. The default registry reads
  `self.config.allow_model_downloads` each time it creates CTD, and
  `MainWindow` reassigns `service.config` when Settings are saved;
  `create_workspace(slug)` (cached: one `SeriesWorkspace` per series, shared
  by jobs and the glossary window), `list_series()` (workspaces on disk),
  `create_orchestrator(job, ...)` returns a fully wired
  `PipelineOrchestrator` (RAG optional — runs without it if unavailable).

## `ui/` (PySide6)

- `main_window.MainWindow(*, config, service, orchestrator_factory=None)` —
  the shell; controls (fixed "source: JA" label, target, series),
  splitter (`JobQueue | ImageCanvas | ReviewPanel`), threaded run with review
  pause/resume, Settings (`_open_settings` saves the new config and assigns
  it to `service.config`, so provider/download changes apply to the next job
  without a restart). When a job finishes, the status bar shows "Done — N
  regions, N flagged, N exported." followed by any `JobResult.notices` (e.g.
  no font for the target language). During the review pause, clicking a page
  shows it with its texts; Apply and the SFX box change only that page.
  Starting a new job drops a paused one (`_end_paused_job`). Public methods used by tests: `open_image`,
  `set_target_lang`, `set_output_dir`,
  `start_translation`, `export_current`; attrs `last_job_finished`,
  `last_error`, `canvas`, `glossary_banner`. Glossary: `job_pending_glossary()`
  (pending entries whose `first_seen` starts with `job:<this job id> `),
  `approve_job_glossary()` (approves those that clash with nothing; returns
  the count), `open_glossary(series=None, parent=None)` (modal
  `GlossaryDialog` on the given/typed series; returns it), `_workspace_for`
  (the job's workspace for its series, else the service's). The banner
  updates at the review pause, on finish and on the dialog's `changed`
  signal, and hides when a job starts.
- `glossary_dialog.GlossaryDialog(*, open_workspace, series, current_series, target_lang, parent=None)`
  — series/language pickers; *Pending* tab (`approve_selected(edited=None)`,
  `reject_selected()`, `approve_all_new() -> int`, Edit & approve) and
  *Glossary* tab (Add/Edit/Delete with replace confirmations via
  `_confirm_replacing`); `refresh()`, `pending_entries()`,
  `glossary_entries()`, `series`, `target_lang`; `changed` signal after any
  write. Workspace errors (`WORKSPACE_ERRORS`) show in `status_label`.
- `glossary_dialog.GlossaryEntryDialog(entry, *, title, parent)` — edit form;
  `entry()` returns the edited copy (same `canonical_id`, confidence 1.0);
  both texts required.
- `glossary_dialog.GlossaryBanner` — `set_count(n)` (hidden at 0);
  `approve_all_requested` / `review_requested` signals.
- `image_canvas.ImageCanvas` / `RegionItem` — page view + selectable,
  drag-movable region overlays; `region_selected`/`region_changed` signals.
  `select_region` selects only that region.
- `fonts` — Japanese and Chinese text in the window:
  - `can_display(text, font)` — whether Qt can draw all of it (no squares).
  - `install_cjk_fonts(app, *, search_dirs=None) -> list[str]` — for each
    language Qt can't draw, loads the font `typeset.fonts.find_font` picks and
    adds it behind the app's own font. Returns the languages still missing.
    Must run before widgets are created.
  - `font_for(lang, base)` — `base` with the loaded fonts, `lang`'s first.
  - `missing_fonts_notice(missing)` — the status-bar message, or None.
- `review_panel.ReviewPanel` — per-region editor; staged edits committed on
  Apply; `applied`/`sfx_toggled`/`region_picked` signals. The status line lists
  why a text is flagged.
- `settings_dialog.SettingsDialog(config, registry, compute, parent=None, *, open_glossary=None)` — a **Series Glossary…** button when `open_glossary` is given; model and
  provider dropdowns (the detector list shows names: CTD, Inksight 4, Basic, and
  saves ids; the OCR list likewise: Inksight OCR, MangaOCR), a **"Translation review pass"** choice (`auto`/`on`/
  `off` → `providers.page_review`), API keys, toggles (GPU, review, SFX,
  **"Download models on first use"**, tooltip pointing to
  `THIRD_PARTY_MODELS.md`);
  `updated_config()` returns the edited copy.
- `job_queue.JobQueue` — page list; `page_activated(row)` signal,
  `set_flagged(counts)` marks pages with texts to check;
  `worker.PipelineWorker` (QThread; `run`/`resume`/`cancel`, signals
  `progress`/`region_ready`/`review_ready`/`finished`/`failed`).

## Core modules

- `config.py` — paths (`config_dir`, `cache_dir`, `models_cache_dir`,
  `workspaces_dir`), `AppConfig`/`ModelSelection`/`ProviderSettings`
  (save/load JSON via `platformdirs`). `ProviderSettings.page_review`
  (`auto`|`on`|`off`, default `auto`; unknown saved values load as `auto`)
  controls the page review pass. `AppConfig.allow_model_downloads`
  (default `True`; older configs load as `True`) controls first-run weight
  downloads. `ModelSelection` has `detector`
  (`ctd`), `ocr` (`inksight_ocr`), `restorer` (`lama_manga`); its
  `_migrate_legacy` before-validator maps pre-rescope configs (`ocr_manga` →
  `ocr`, removed model ids → defaults, including the restorers `lama_mpe`/`aot`/
  `lama_large` → `lama_manga`; Korean/content-type keys are ignored).
  `AppConfig.version` marks the file format: `load` turns a `manga_ocr` in a file without
  it into the new default.
- `errors.py` — domain exceptions (`ModelLoadError`,
  `ProviderUnavailableError`, `RegistryError`, `TranslationError`,
  `PipelineError`, `ConfigError`).
- `keyring_store.py` — `set/get/has/delete_api_key` + `env_var_for(provider)`.
  The OS keyring is the store; reads degrade gracefully and fall back to a
  per-provider env var (`OPENAI_API_KEY`/`ANTHROPIC_API_KEY`) when no keyring
  backend is available, so the app never crashes on headless/WSL boxes.
  `set_api_key` returns `"keyring"` when persisted, or — when no keyring backend
  exists — sets the provider's env var **for the current process only**
  (in-memory, not written to disk) and returns `"session"` so translation works
  this run; it raises `ProviderUnavailableError` only when there is also no
  env-var fallback for the provider. Secrets are never written to a plaintext
  config file or logged.
- `app.py` / `__main__.py` — `run()` (loads the window's Japanese/Chinese fonts,
  then opens it) and the `python -m image_translator`
  entry point. `--self-check [PAGE]` runs `selfcheck.py` instead.
- `selfcheck.py` — `run_self_check(page=None) -> int`: tests libraries, prompts,
  glossary, detector, OCR and window, and with a page the whole pipeline (stand-in
  translation). Prints a line per part; returns 0, or 1 if any failed. A swapped-in
  fallback, a page without read text, or missing weights in the packaged app count as
  failures.
