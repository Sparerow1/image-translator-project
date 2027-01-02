# Image Translator — Project Memory

Open-source (MIT) PySide6 desktop app (Windows + Linux) for visually
translating **Japanese manga** into English or Chinese (Simplified). Pipeline: **detect → crop → OCR → translate (multi-agent + RAG)
→ [review] → restore → typeset → export**.

**Source of truth for product/architecture decisions:** `PLAN.md` (living
plan — check it before assuming a requirement, default, or interface).
**`PLAN.md` is read-only for agents** — never edit it, including its
Session log. Current implementation status and per-file/per-feature
documentation live under `docs/` (see `.claude/rules/documentation.md`).
The app runs on **upstream pre-trained models only**. Korean/manhwa support
and custom model training (former "Track B") were dropped on 2026-12-09 and
archived to `../image-translator-archive/`, which was later deleted (also 2026-12-09). `PLAN.md` still
describes the old scope; `docs/PROGRESS.md` → "PLAN.md drift" lists the
differences.

## Progress tracking (read first, update last)

Two files track this project across sessions. **Read both at the start of
every session**, before suggesting or doing any work:

- **`docs/PROGRESS.md`** — what's done and what's next. Start with its
  "Start here (next session)" section and the "Roadmap" table.
- **`docs/DECISIONS.md`** — what was decided and why (scope, no training,
  MIT licensing rules). Don't re-open a decided item unless the user asks;
  follow the rules each decision sets (e.g. D3: never copy GPL code, never
  bundle model weights).

**Keep them current:** when work finishes, a step is deferred, or the user
makes a decision, update `docs/PROGRESS.md` ("Start here", roadmap status,
a dated session-log entry) and add or update the entry in
`docs/DECISIONS.md` — even when no code changed.

### Next steps (2027-01-02; details in `docs/PROGRESS.md`, "Start here")

Our own OCR model (D13) is in the app as the default, "Inksight OCR"; MangaOCR is the fallback.

1. Publish the Linux package, only if the user OKs it (rebuilt 2027-01-01 with both models;
   rebuild first: it lacks the review and restore changes of 2027-01-02).
2. Optional: look at what the OCR model still misreads (messy handwriting, possibly wrong
   labels).
3. Later, when the user returns to it: the restore stage (dark title badges, page numbers that
   are partly erased).

Update or remove this list when a step is done.

## Workflow (always apply, in order)

0. **Context first** — use `.claude/skills/project-docs` to find the
   relevant `PLAN.md` section(s), `docs/PROGRESS.md`'s latest entries and
   `docs/DECISIONS.md` for this task's area before writing any code. Don't rely on memory of
   earlier decisions in a long session; the live files are the source of
   truth.
1. **`.claude/rules/build-and-test.md`** — after any code change: app must
   build/import cleanly, and unit + integration + end-to-end tests must be
   written/updated and passing before the task is considered done.
2. **`.claude/rules/qa-verification.md`** — once the implementer's own
   build-and-test checklist is green, spawn an independent QA subagent
   (fresh context) to re-run the build and full test suite, audit the new
   tests against `.claude/skills/python-testing`, and confirm scope matches
   `PLAN.md`. Loop fixes through build-and-test until QA passes.
3. **`.claude/rules/documentation.md`** — once (and only once) QA passes:
   update docstrings, `docs/reference/` (per file/method), `docs/features/`
   (per feature), `docs/PROGRESS.md` (done vs. remaining), relevant
   READMEs, and user-facing docs to match what was actually built and
   verified. **Never edit `PLAN.md`.**

Steps 1–3 apply in order, to every task that touches code — features,
fixes, refactors, pipeline stages, providers, UI.

**Git — `.claude/rules/git-workflow.md`** (standing permission, no need to
ask): during steps 1–3, commit each small piece as soon as it looks good.
Keep commits tiny, with a clear message, staging files explicitly. **Push
once, when the run is over** (after docs), and only as a fast-forward. Never
push failing or unverified work. The GitHub repo is public.

## Skills

- **`.claude/skills/project-docs`** — how to find the relevant `PLAN.md`
  sections (read-only), `docs/PROGRESS.md`, `docs/reference/`, and
  `docs/features/` entries for a task without loading whole files; also how
  to brief subagents (incl. the QA subagent) with the right excerpts.
- **`.claude/skills/python-code-quality`** — baseline Python style/typing/
  structure/error-handling for every `.py` file in the project.
- **`.claude/skills/python-backend`** — pipeline/backend architecture:
  `PipelineOrchestrator`, `ModelRegistry`, provider interfaces
  (detection/OCR/translation/restoration), `ComputeBackend`,
  `TranslationOrchestrator` (multi-agent + RAG), `SeriesWorkspace`.
- **`.claude/skills/pyside6-ui`** — PySide6 patterns for `MainWindow`,
  `ImageCanvas`, `JobQueue`, `ReviewPanel`, Settings; QThread/signal
  threading for pipeline work.
- **`.claude/skills/translator-ui-design`** — UX/design decisions for the
  app's screens and workflows (use alongside `pyside6-ui` when building UI).
- **`.claude/skills/python-testing`** — pytest/pytest-qt conventions for
  unit, integration, and e2e tests (implements the build-and-test rule).
- **`.claude/skills/python-desktop-app`** — general cross-framework desktop
  app scaffolding/packaging guidance (pre-existing; defer to the
  project-specific skills above where they overlap).

## Repo layout

```
PLAN.md                  # living product/architecture spec — READ-ONLY for agents
pyproject.toml           # package + extras (app-all, dev, detect, restore, …)
image_translator/        # the app package (Qt-free backend layers + ui/)
tests/                   # unit / integration / e2e — extend per python-testing
samples/ja/              # JA sample pages, local-only/gitignored (detection/OCR/furigana coverage)
docs/
  PROGRESS.md             # done vs. remaining, dated session entries, PLAN.md drift notes
  DECISIONS.md            # decision log (scope, no training, MIT/GPL-safe model licensing)
  reference/              # per-file docs, mirrors source tree
  features/               # per-feature/pipeline-stage docs
.claude/
  rules/                  # build-and-test, qa-verification, documentation
  skills/                 # skills listed above
```

## Working conventions

- **Byproducts go in `mythings/image-translator-runs/`** (`../image-translator-runs/`,
  next to this repo), never in the repo: everything this project's work
  produces that isn't source, tests or docs, such as training runs,
  checkpoints, exported models, metrics, logs, evaluation outputs, galleries
  and reports. Use one subfolder per run or topic (e.g. `det-v4/`), and pass
  that path explicitly to tools whose default output is elsewhere. Exception:
  the Manga109 dataset and the training data built from it stay in
  `~/datasets/manga109-detector/` (`docs/DECISIONS.md` D9: outside OneDrive).
- Training our own text detector (`docs/DECISIONS.md` D10) and OCR model (D13) is
  allowed. Everything else uses upstream pre-trained models.
- The source language is fixed to Japanese (`SOURCE_LANG`); don't re-add a
  content-type toggle, Korean support, or a source-language picker unless the
  user asks.
- API keys: `keyring` only, never plaintext config or logs.
- **Never edit `PLAN.md`.** When a change affects anything in `PLAN.md`'s
  tables (defaults, model registry, settings, scope), record the current
  reality in `docs/PROGRESS.md` and `docs/reference/`/`docs/features/`
  instead (see `.claude/rules/documentation.md`); flag any drift to the
  user rather than rewriting the spec.
