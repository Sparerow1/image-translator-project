---
name: translator-ui-design
description: UI/UX design decisions for the Japanese manga translator desktop app — layout, workflow, image canvas + region overlays, review editor, settings, typeset/font fidelity preview, job queue, theming, and accessibility. Use when designing or evaluating any screen, dialog, or interaction flow, before/alongside implementing it with pyside6-ui.
---

# Translator App UI/UX Design

Design guidance for the app described in `PLAN.md` (Executive summary,
Review UI, High-fidelity typesetting sections). This skill is about *what*
the UI should do and look like; `pyside6-ui` is *how* to build it in Qt.

## Primary workflow (design around this)

```
Import (1–10 images) → pick target language (ZH / EN; source is always Japanese)
  → [optional Review] → Export
```

Design every screen so this happens in as few clicks as possible for the
default (no-review) path, while the full review editor stays one toggle
away for power users. Don't force users through Settings before their first
translation — sensible defaults (upstream model defaults) must work
out of the box.

## Main window layout

- **Left/center**: `ImageCanvas` — dominant area, image at readable zoom,
  with region overlays toggle-able (show/hide all boxes).
- **Right (collapsible dock)**: `ReviewPanel` for the selected region —
  hidden by default unless Review mode is on; toggling Review mode shows it
  without restarting the job.
- **Left or bottom (collapsible dock)**: `JobQueue` — thumbnail strip of
  the 1–10 imported images with per-image status (pending / processing /
  done / error) and progress.
- **Top**: toolbar/menu — Import, target language selector,
  Start, Export, Settings. Keep content-type and target-language controls
  visible at all times (they're the two decisions every job needs).
- **Bottom status bar**: current stage ("Detecting text…", "Translating
  3/12 regions…"), overall progress, compute backend in use (CPU/CUDA/ROCm).

## Region overlays & selection

- Overlay color/style should distinguish: normal text region, furigana
  region (only relevant pre-OCR, can stay hidden from end users), SFX
  region (distinct color + the per-region toggle from `PLAN.md`), and
  low-confidence regions flagged by QA (per "Confidence thresholds" in
  `PLAN.md`) — e.g. a warning-colored outline so users know where to look
  in Review.
- Hover shows OCR text + translation in a tooltip even outside Review mode
  — gives users a quick sanity check without opening the full editor.
- Selecting a region in the canvas opens/focuses it in `ReviewPanel`; the
  reverse (selecting in a region list) highlights it on canvas. One
  selection state, two views.

## Review editor

- Per `PLAN.md`: text edit, drag-resize regions, per-region SFX toggle.
  Add: a visible **confidence badge** per region (from QA subagent output),
  and a way to re-run OCR/translation for just that region after an edit
  (e.g. resizing a region should offer "re-OCR this region").
- Group regions by reading order (manga order: right-to-left,
  top-to-bottom) in any list view — matches how a
  user reads the page, reduces missed regions.
- Glossary suggestions (from `SeriesWorkspace`/RAG) should appear as
  selectable suggestions when editing a translation, not as silent
  auto-replacement — user stays in control of terminology.

## Typeset / font-fidelity preview

- `PLAN.md` requires **high font fidelity** — analyze original style and
  replicate. Surface this to the user: a before/after toggle or side-by-side
  view on `ImageCanvas` so they can see typeset output before export, and
  flag (visually) any region where the typeset text doesn't fit the bubble
  at the detected font size (overflow warning) so users know to edit text
  or adjust manually rather than discovering it only in the exported file.
- Vertical text (Japanese vertical) must render top-to-bottom,
  right-to-left columns in the preview exactly as it will in the export —
  don't approximate with horizontal text in the preview.

## Settings

- Organize by the model-registry stages from `PLAN.md`: Detection, OCR,
  Restoration, Translation — each a dropdown of `ModelRegistry.available()`
  options for the current `ComputeBackend`, with a short description of
  each model (speed/quality tradeoff) rather than just an ID.
- Provider/API key section: clear indication of which providers are
  local (no key needed, shows availability status) vs. cloud (key
  required, entered once via a masked field, stored via `keyring`).
  Never display a stored key in plaintext again — show "configured" /
  "not configured" + a "replace" action.
- Compute backend: show detected backends (CPU always; CUDA/ROCm if
  available) and let the user pick, with CPU fallback explained if their
  selection becomes unavailable.
- SFX default (translate/skip) and Review default (on/off) are simple
  toggles, visible without drilling into advanced settings.

## Job queue & multi-image jobs

- Each of the 1–10 images is its own row/thumbnail with independent
  status — a failure on one image must not block or hide results for the
  others. Per-image error messages (mapped from domain exceptions) shown
  inline, with a retry action.
- Allow per-image override of target language before starting,
  for mixed batches — but default all to the job-level selection to keep
  the common case simple.

## Export

- Export dialog: output folder, filename pattern (e.g. keep original name
  + suffix), format (PNG/JPG per `PLAN.md`), and whether to save a project
  file (optional per `PLAN.md`) for re-opening with regions/edits intact.
- Confirm before overwriting existing files (per
  `.claude/skills/python-desktop-app` error-UX conventions).

## Theming & accessibility

- Support system light/dark theme.
- Sufficient contrast for overlay colors against both light and dark manga
  pages (test against a near-white page and a heavily inked/dark page).
- All primary actions reachable via keyboard (Ctrl+O import, Ctrl+S export,
  Space to toggle Review, arrow keys to move region selection) —
  important for users doing many pages in a session.
- Don't rely on color alone to distinguish region types (SFX,
  low-confidence, furigana) — pair with icon/label for colorblind users.

## Anti-patterns

| Avoid | Do instead |
|-------|------------|
| Requiring Settings configuration before first translation | Ship working upstream defaults; Settings is for customization |
| Hiding processing status until the job completes | Per-stage, per-image progress in status bar + job queue |
| Auto-applying glossary terms silently | Suggest, let user confirm |
| Preview that doesn't match export layout/orientation | Render typeset preview with real orientation/fonts |
| One error dialog blocking the whole batch on one image's failure | Per-image status + inline error + retry |
