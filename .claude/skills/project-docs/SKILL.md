---
name: project-docs
description: Find and reference the right project documentation (PLAN.md sections, docs/PROGRESS.md, docs/reference, docs/features, READMEs) efficiently before starting work, resuming a task, or briefing a subagent — without loading entire files into context. Use at the start of every task, before implementation, and whenever briefing a QA or other subagent.
---

# Project Documentation Reference

`PLAN.md` (~30KB) is the **read-only** living spec — agents reference it but
never edit it (see `.claude/rules/documentation.md`). Current implementation
status, session history, and per-file/per-feature docs live under `docs/`
instead. Reading either in full every task wastes context and risks missing
the part that actually matters. This skill is how to find the right slice
quickly and keep agents — including subagents — aligned.

## Doc map — where things live

| Need | Look in |
|---|---|
| Confirmed product requirements/defaults (languages, formats, model defaults, settings) | `PLAN.md` → "Confirmed requirements", "Track A — App build" (upstream defaults), "Model registry — parameters" |
| Architecture / key abstractions (PipelineOrchestrator, ModelRegistry, providers, SeriesWorkspace) | `PLAN.md` → "Architecture", "Key abstractions" |
| Translation pipeline / multi-agent QA / RAG details | `PLAN.md` → "Translation pipeline", "Skills library", "RAG — series workspaces", "QA subagent output (JSON schema)", "QA / retry policy" |
| What's in/out of scope overall | `PLAN.md` → "MVP scope", "Implementation phases" (its Korean/manhwa and "Track B" parts are obsolete — see `docs/PROGRESS.md` "PLAN.md drift") |
| **What's actually been built so far, and what's left** | `docs/PROGRESS.md` — the live "done vs. remaining" tracker (PLAN.md is the static spec, not the status) |
| What a specific file/class/method does | `docs/reference/<path mirroring source tree>.md` |
| How a feature/pipeline stage works end-to-end, what implements it, how it's tested | `docs/features/<feature-name>.md` |
| What changed recently / open threads / PLAN.md drift | `docs/PROGRESS.md` (dated entries + "Open questions / PLAN.md drift") |
| Why a scope/architecture/licensing choice was made (and the rules it imposes) | `docs/DECISIONS.md` |
| App overview, install/run, default model table | `README.md` |
| Coding/testing/UI conventions | `.claude/skills/*` (python-code-quality, pyside6-ui, python-backend, python-testing, translator-ui-design) |
| Process rules | `.claude/rules/*` (build-and-test, qa-verification, documentation) |

## How to query PLAN.md without reading all of it

1. List headers first: `grep -n "^#" PLAN.md` to get the table of contents
   with line numbers.
2. Read only the section(s) relevant to the task using `Read`'s
   `offset`/`limit`, based on the line numbers from step 1.
3. `PLAN.md`'s "Session log" is **historical** (frozen — agents no longer
   append to it). For current status, read `docs/PROGRESS.md` instead.

## Start-of-task checklist

- [ ] Read `docs/PROGRESS.md`'s latest entries and "Remaining work" to
      understand current implementation status before assuming something
      from `PLAN.md` has (or hasn't) been built.
- [ ] Identify which `PLAN.md` section(s) govern this task's area (table
      above) and skim just those.
- [ ] If touching an existing file/feature, read its
      `docs/reference/<path>.md` / `docs/features/<feature>.md` first
      instead of re-deriving understanding from source alone.
- [ ] Identify which `.claude/skills/*` apply to the area being changed and
      read those `SKILL.md`s.
- [ ] If the task seems to contradict a confirmed requirement/default in
      `PLAN.md`, **do not edit `PLAN.md`** — flag it to the user and/or
      record it in `docs/PROGRESS.md`'s "Open questions / PLAN.md drift".

## Briefing subagents (including the QA subagent)

Don't hand a subagent the whole `PLAN.md`/`CLAUDE.md`/`docs/PROGRESS.md` and
expect it to find the relevant part. Instead:

- Extract the specific `PLAN.md` excerpt(s), the relevant
  `docs/reference/`/`docs/features/` files, and `.claude/skills/*` pointers
  the subagent needs, and include them directly in its prompt.
- State which `docs/PROGRESS.md` entry (if any) describes the change being
  verified/documented, so the QA subagent
  (`.claude/rules/qa-verification.md