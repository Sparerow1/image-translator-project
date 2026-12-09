# `docs/features/`

Per-feature / per-pipeline-stage documentation, created/updated by
`.claude/rules/documentation.md` for every user-facing feature or pipeline
stage touched by a task.

## Convention

- One file per feature/stage, named `<feature-name>.md`
  (e.g. `detection.md`, `ocr.md`, `translation.md`, `restoration.md`,
  `typesetting.md`, `review-editor.md`, `settings.md`, `job-queue.md`,
  `export.md`, `model-registry.md`).
- A feature doc is the "how does this work end-to-end and how do I verify
  it" page — it links out to `docs/reference/` for implementation detail
  rather than duplicating it.

## Template

```markdown
# <Feature name>

## What it does
User-facing description — what the user sees/does, what the feature
produces. Reference the relevant `PLAN.md` section by name (read-only).

## How it's implemented
- Key files/classes/methods (link to `docs/reference/<path>.md#section`)
- Where it sits in the pipeline (per `PLAN.md` "Architecture")

## Configuration
Settings, model registry entries, providers, defaults that affect this
feature, and where they live (`config.py`, Settings dialog, etc.)

## Testing
Which unit/integration/e2e tests cover this feature (paths + brief
description). Update this list whenever `.claude/rules/build-and-test.md`
adds/changes tests for this feature.

## Status
Current state (not started / partial / complete) — keep in sync with
`docs/PROGRESS.md`'s "Remaining work" table.
```

Keep this in sync with the code in the same task — stale feature docs are
worse than none (see anti-patterns in `.claude/rules/documentation.md`).
