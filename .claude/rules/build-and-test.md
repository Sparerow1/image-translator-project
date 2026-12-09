# Rule: Build & Test Before Done

Applies to: any task that adds, changes, or removes code (features, fixes,
refactors, pipeline stages, providers, UI components).

A task is **not complete** until this rule has been satisfied — "I implemented
X" is not a finishing state, "I implemented and verified X" is.

## Required steps, in order

1. **Build / import check**
   - The project must import and run cleanly: `python -m image_translator`
     (or the relevant module/CLI entry point) starts without error.
   - For PySide6 UI changes, the app must launch and the changed screen must
     open without raising.
   - Fix any import errors, type errors (if `mypy`/`pyright` configured), or
     lint errors (`ruff check .`) introduced by the change before moving on.

2. **Unit tests**
   - Every new function/class with non-trivial logic gets unit tests under
     `tests/unit/` (or alongside, following existing layout in
     `tests/`).
   - Every bug fix gets a regression test that fails on the old code and
     passes on the new code.
   - Use fakes/mocks for: model weights, network calls (translation
     providers), filesystem, OS keyring. Tests must run fast and offline.

3. **Integration tests**
   - When a change touches a pipeline boundary (detect → crop → OCR →
     translate → restore → typeset → export), add/update an integration test
     that runs the affected stages together on a small fixture image from
     `samples/ja/`.
   - Provider/registry changes: test that `ModelRegistry` / provider
     selection resolves correctly and falls back as designed (e.g. CPU
     fallback when CUDA/ROCm unavailable).

4. **End-to-end tests**
   - For changes affecting the user-facing workflow (import → process →
     export, settings, review editor), add/update an E2E test that drives the
     flow with `pytest-qt` (or the project's chosen UI test tool) against a
     real small sample image and asserts on the final output (file written,
     region count, translated text present).
   - If a full E2E run is too slow for routine iteration, mark it
     `@pytest.mark.e2e` and ensure it still runs in CI / on request — do not
     delete or permanently skip it.

5. **Run the full suite**
   - Run `pytest` (unit + integration) and the marked `e2e` tests for the
     affected area at minimum; run the whole suite before finishing larger
     changes.
   - All tests must pass. A red test is a blocker, not a note for later.
   - If a pre-existing test was already failing/skipped for unrelated
     reasons, say so explicitly — don't silently leave new failures mixed in
     with old ones.

## What "done" looks like

- [ ] App/module imports and runs
- [ ] New/changed logic has unit tests, all passing
- [ ] Affected pipeline/provider boundaries have integration tests, passing
- [ ] User-facing flows have E2E coverage, passing
- [ ] Full relevant test run is green
- [ ] Failures (if any, pre-existing) are called out by name

Only after every box above is checked does the **QA verification rule**
(`.claude/rules/qa-verification.md`) apply — an independent QA subagent
re-checks this work before `.claude/rules/documentation.md` begins.

## Anti-patterns

| Avoid | Do instead |
|-------|------------|
| "Tests would be nice but I'll skip for now" | Write them — this is the rule, not a suggestion |
| Writing a test that mocks away the exact thing being fixed | Test the real behavior; mock only external deps (models, network, OS) |
| Marking a failing test `xfail` to get to green | Fix the code or the test; `xfail` only for known, tracked issues |
| Running only the one test you wrote | Run the surrounding suite too — check for regressions |
| Treating "it runs once in my session" as proof | Tests must be repeatable and committed, not ad-hoc manual checks |
