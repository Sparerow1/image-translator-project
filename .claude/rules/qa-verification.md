# Rule: Independent QA Subagent Verification

Applies to: any task covered by `.claude/rules/build-and-test.md` — i.e. any
task that adds, changes, or removes code.

The implementing agent's own "tests pass" report is **not sufficient** to
call a task done. At the end of every such workflow, after the implementer's
build-and-test checklist is green, spawn an **independent QA subagent**
(fresh context, via the Agent tool) to re-verify the work before
`.claude/rules/documentation.md` begins.

## When to run

- Once, after the implementing agent believes
  `.claude/rules/build-and-test.md` is fully satisfied, and before any
  documentation step starts.
- Again after any fix the QA subagent requests — loop until it passes.

## Briefing the QA subagent

Give it, self-contained:
- What the task was (the original requirement).
- What changed: list of files touched / diff summary.
- Pointers to `.claude/skills/python-testing` (test conventions) and
  `.claude/rules/build-and-test.md` (the checklist it's verifying).
- The relevant `PLAN.md` excerpt(s) for this change — use
  `.claude/skills/project-docs` to find them; don't make the subagent
  search the whole file.
- Explicit instruction: **re-run things yourself; do not trust the
  implementer's summary.**

## What the QA subagent must do

1. **Re-run the build/import check** from scratch (`python -m
   image_translator` or relevant entry point; PySide6 screens launch
   without raising).
2. **Re-run the full test suite** — `pytest` (unit + integration) and the
   relevant `@pytest.mark.e2e` tests — and report actual pass/fail counts.
3. **Audit new/changed tests** against `.claude/skills/python-testing`
   and the `build-and-test.md` anti-patterns:
   - Does each new test actually exercise the changed behavior, or does it
     mock away the exact thing being fixed?
   - Any new `xfail`/`skip` markers added just to reach green?
   - Bug fixes: is there a regression test that would fail on the old code?
   - Are unit/integration/e2e layers covered as required for the kind of
     change made (pipeline stage, provider, UI flow, pure logic)?
4. **Check scope vs. `PLAN.md`** (read-only reference — do not edit it)
   — does the implementation match the confirmed requirements/defaults/
   interfaces/tables it touches? Flag any drift; this feeds the
   `docs/PROGRESS.md` update ("Remaining work / open questions") in
   `.claude/rules/documentation.md`.
5. **Report** a concrete pass/fail per checklist item, with file/line
   references for anything wrong — no "looks good" without evidence.

## Outcome

- **Pass** → proceed to `.claude/rules/documentation.md`.
- **Fail** → implementing agent fixes the specific issues raised, re-runs
  `.claude/rules/build-and-test.md`, then sends the QA subagent again. Do
  not proceed to documentation, and do not mark the task complete, on a
  failed or skipped QA pass.

## Anti-patterns

| Avoid | Do instead |
|-------|------------|
| Implementer marking the task done based on its own test run | Independent subagent re-runs everything itself |
| QA subagent trusting reported output instead of re-running | Re-run build + full test suite itself |
| Skipping QA for "small"/"obvious" changes | Same rule for every code-touching task |
| Vague verdicts ("tests pass, looks fine") | Per-checklist-item pass/fail with references |
| Looping QA forever without fixing root cause | Fix the flagged issue, then re-run — don't re-prompt QA hoping for a pass |
