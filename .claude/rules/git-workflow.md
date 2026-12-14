# Rule: Commit As You Go, Push When the Run Ends

Applies to: every task that changes files in this repo (code, tests, docs,
rules). The user set this rule on 2026-12-14. It is **standing permission**:
agents commit and push without asking first.

## Commit: small, often, as soon as a piece looks good

- When the agent judges a piece of work is good, **commit it right away**.
  Don't ask first, and don't wait for the whole task. For code, "good"
  means it imports, `ruff check .` is clean, and the tests for that piece
  pass.
- **Keep commits tiny:** one logical change per commit. Examples:
  - a new module plus its unit tests;
  - one bug fix plus its regression test;
  - one doc update;
  - one config or rule change.

  Don't bundle unrelated changes. Split a large task into several commits.
- Stage the files explicitly (`git add <paths>`), not `git add -A`, so each
  commit holds only its own change.
- Never commit model weights (`*.onnx`, `*.pt`, …), sample pages
  (`samples/`), secrets/API keys, or local env files (`docs/DECISIONS.md` D3,
  `CLAUDE.md` "API keys"). Check `git status` before each commit.
- Commit on the current branch (`main` unless the user says otherwise).

## Commit messages: clear and specific

- Subject line: imperative mood, ≤ 72 characters, says **what changed**.
  Prefix it with the area where that helps. Examples:
  - `detection: drop CTD boxes nested inside higher-scored boxes`
  - `weights: map dropped-connection errors to ModelLoadError`
  - `docs: record CTD drift from PLAN.md in PROGRESS`
- Add a short body when the *why* isn't obvious from the subject: a few
  lines or bullets, no essay.
- End with the attribution lines the session's system instructions specify
  (e.g. `Co-Authored-By: …`).

## Push: once, when the run is over

- **Push when the run ends**: after the last commit of the task, once the
  build-and-test, QA and documentation rules have all finished. Don't push
  after each commit.
- Before pushing, `git fetch` and check that the push is a fast-forward.
  If the remote has diverged, **stop and ask the user**. Never force-push and
  never rewrite pushed history.
- The GitHub repo (`Sparerow1/image-translator-project`) is **public**.
  Anything pushed is visible to everyone, so re-check the commits for weights,
  samples or secrets before pushing.
- If a run ends with work that isn't good yet (failing tests, QA not
  passed), leave it uncommitted or committed locally only, and tell the
  user. Don't push broken work.

## Where this fits

The commits happen *during* `.claude/rules/build-and-test.md`,
`.claude/rules/qa-verification.md` and `.claude/rules/documentation.md`.
For example: commit a piece once its tests pass, commit a QA fix once it is
re-verified, and commit the docs once they are written. The single push
comes after all three.
