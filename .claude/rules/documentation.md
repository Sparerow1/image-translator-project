# Rule: Document Everything After Tests Pass

Applies to: any task covered by `.claude/rules/build-and-test.md`. This rule
fires **only after** that rule's checklist is fully green AND the
independent QA subagent in `.claude/rules/qa-verification.md` has passed.
Documentation written against failing or unverified code is not
acceptable — it will describe behavior that doesn't exist yet.

## `PLAN.md` is read-only — do not edit it

`PLAN.md` is the user-maintained living plan/spec (architecture, confirmed
requirements, model registry, scope). Agents **reference** it (via
`.claude/skills/project-docs`) but **never modify it** — including its
"Session log" section. Implementation status, session history, and per-file/
per-feature documentation live under `docs/` instead (this rule).

If a completed change appears to make something in `PLAN.md` inaccurate
(a default, table, interface), do **not** edit `PLAN.md` to fix it — note
the discrepancy in `docs/PROGRESS.md`'s "Remaining work / open questions"
and flag it to the user.

## `docs/` layout

```
docs/
├── PROGRESS.md            # single source of truth for done vs. remaining
├── DECISIONS.md           # decision log: what was decided, why, rules it sets
├── reference/             # per-file docs, mirrors source tree
│   └── <path/to/module>.md
└── features/              # per-feature/pipeline-stage docs
    └── <feature-name>.md
```

## Required steps, in order

1. **Code-level docs**
   - Every new/changed public function, class, and module gets or keeps an
     accurate docstring (purpose, args, returns, raises). Match the existing
     style in `image_translator/` (Google-style or NumPy-style —
     follow whatever the file already uses; default to Google-style for new
     files).
   - Inline comments only for *why*, not *what* — remove comments that just
     restate the code.
   - Type hints are documentation too — keep them accurate and complete for
     new/changed signatures.

2. **Reference docs — `docs/reference/`** (per file, per method)
   - For every new or changed source file that has public classes/functions,
     create or update `docs/reference/<path mirroring the source tree>.md`
     (e.g. `src/image_translator/services/pipeline.py` →
     `docs/reference/services/pipeline.md`).
   - Each reference doc covers:
     - **File overview**: what this module is for, where it sits in the
       architecture (per `PLAN.md`'s "Key abstractions").
     - **Per class**: purpose, key attributes/state, lifecycle.
     - **Per public method/function**: signature, purpose, args, returns,
       raises, side effects, and which feature(s) it supports.
   - This is the durable, searchable "what does this file/method do" doc —
     more browsable than digging through source + docstrings.

3. **Feature docs — `docs/features/`** (per feature)
   - For each user-facing feature or pipeline stage touched (detection,
     OCR, translation, restoration, typesetting, review editor, settings,
     job queue, export, etc.), create or update
     `docs/features/<feature-name>.md` describing:
     - What the feature does and how a user interacts with it.
     - Which files/classes/methods implement it — link to the relevant
       `d