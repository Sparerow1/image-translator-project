# `docs/reference/`

Per-file reference documentation, created/updated by
`.claude/rules/documentation.md` for every new or changed source file with
public classes/functions.

## Convention

- **Mirror the source tree.** A package such as `image_translator/registry/`
  gets a doc at `docs/reference/image_translator/registry.md`.
- One doc per source file (not per class) — group all classes/functions in
  that file under one page.

## Template

```markdown
# `<path/to/module.py>`

## Overview
What this module is for; where it sits in the architecture
(reference `PLAN.md`'s "Key abstractions" by name, e.g. "implements the
`TextDetector` protocol for the default detector").

## Classes

### `ClassName`
- **Purpose:** ...
- **Key attributes/state:** ...
- **Lifecycle:** how it's constructed/used (e.g. via `ModelRegistry`)

#### `method_name(args) -> ReturnType`
- **Purpose:** ...
- **Args:** ...
- **Returns:** ...
- **Raises:** ...
- **Side effects:** ...
- **Feature:** which `docs/features/<feature>.md` this supports

## Functions

### `function_name(args) -> ReturnType`
(same fields as methods above)
```

Keep this in sync with the code in the same task — stale reference docs are
worse than none (see anti-patterns in `.claude/rules/documentation.md`).
