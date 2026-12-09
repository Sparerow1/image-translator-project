---
name: python-code-quality
description: Write clean, idiomatic, typed, maintainable Python for this project. Use for any Python source file (backend, pipeline, UI, scripts, tests) — code style, typing, structure, error handling, naming, dependencies, and refactoring decisions.
---

# Python Code Quality

Baseline standard for every `.py` file in this repo (`image_translator/`,
future `src/` app package, scripts, tests). Framework-specific guidance lives
in `pyside6-ui`, `python-backend`, and `python-testing` — this skill is the
shared foundation underneath all of them.

## Non-negotiables

- **Python ≥ 3.11**, matching `pyproject.toml`.
- **Type hints on every function signature** (params + return). Use
  `from __future__ import annotations` if needed for forward refs.
- **`pathlib.Path`** for all filesystem paths — never raw strings or
  `os.path` joins for new code.
- **No bare `except:`** and no broad `except Exception:` that swallows
  errors silently — catch specific exceptions, log, and re-raise or handle.
- **f-strings** for formatting; no `%`-formatting or `.format()` in new code.
- **`dataclasses` (or `pydantic` if already used for config/schemas)** for
  structured data — no loose dicts passed around as "objects."
- **Logging via `logging`**, never `print()`, for anything beyond a one-off
  script. Module-level logger: `logger = logging.getLogger(__name__)`.

## Style & tooling

- Formatter: `ruff format` (or `black` if that's what's configured) —
  run before considering a file done.
- Linter: `ruff check .` — fix or explicitly justify any `# noqa`.
- Import order: stdlib → third-party → local, separated by blank lines
  (`ruff`/`isort` enforced).
- Line length: follow the project's configured limit (check
  `pyproject.toml`; default to 100 if unset).
- Naming: `snake_case` for functions/variables/modules, `PascalCase` for
  classes, `UPPER_SNAKE_CASE` for constants. Avoid abbreviations that aren't
  obvious in this domain (`det`, `ocr`, `cfg` are fine; `tmp1`, `x2` are not).

## Structure

- **One responsibility per module.** If a file is doing detection AND
  translation AND UI glue, split it.
- **Pure functions where possible** — easier to unit test (see
  `python-testing`). Push I/O (file, network, model loading) to the edges.
- **No God objects.** `PipelineOrchestrator`, `ModelRegistry`,
  `TranslationOrchestrator`, etc. (per `PLAN.md`) should each own one concern
  and communicate through typed interfaces (`Protocol` / ABC), not by reaching
  into each other's internals.
- **Config and constants** live in a dedicated module (e.g. `config.py`),
  not scattered as magic numbers/strings.
- **Avoid premature abstraction** — don't add a plugin/registry layer for
  something with one implementation; but *do* follow the registry/provider
  patterns already specified in `PLAN.md` for detectors, OCR, restorers, and
  translation providers, since those are explicitly multi-implementation by
  design.

## Error handling

```python
import logging

logger = logging.getLogger(__name__)

def load_model_weights(path: Path) -> ModelWeights:
    if not path.exists():
        raise FileNotFoundError(f"Model weights not found: {path}")
    try:
        return ModelWeights.from_file(path)
    except (OSError, ValueError) as exc:
        logger.exception("Failed to load weights from %s", path)
        raise ModelLoadError(f"Could not load weights: {path}") from exc
```

- Define domain-specific exceptions (`ModelLoadError`, `TranslationError`,
  `ProviderUnavailableError`) rather than letting raw `OSError`/`KeyError`
  bubble to the UI.
- The UI layer (`pyside6-ui`) catches these domain exceptions and turns them
  into user-facing messages — business logic never shows a raw traceback to
  the user.

## Secrets & config

- API keys: **never** hardcode, log, or write to plain JSON. Use `keyring`
  per `PLAN.md`. Settings files store *references* (e.g. provider enabled
  flags), not secret values.
- Don't commit sample outputs, checkpoints, or large binaries outside the
  repo (model weights live in the user cache, `~/.cache/image-translator/`;
  sample pages in gitignored `samples/ja/`).

## Dependencies

- Add new dependencies to `pyproject.toml` (and `requirements.txt`), pinned to a minimum version (`>=`), not
  exact-pinned unless there's a known compatibility issue.
- Prefer the standard library and already-adopted libraries
  (`platformdirs`, `keyring`, `pydantic` if in use) over adding a new
  dependency for something trivial.
- Heavy/optional deps (CUDA/ROCm backends, specific OCR engines) must be
  importable lazily / behind the relevant `ComputeBackend` or provider so the
  app still runs without them installed (CPU fallback per `PLAN.md`).

## Quick checklist before finishing a file

- [ ] Type hints complete; `ruff check` / formatter clean
- [ ] No `print()`, no bare `except`, no magic strings for config
- [ ] Paths via `pathlib`, secrets via `keyring`
- [ ] Module has one clear responsibility
- [ ] Public functions/classes have docstrings (see
  `.claude/rules/documentation.md`)
- [ ] New logic is unit-testable in isolation (see `python-testing`)
