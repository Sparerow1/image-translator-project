# `image_translator/models/`

## Overview

Qt-free, dependency-light data models (dataclasses + enums) passed between
pipeline stages. No torch, no PySide6.

## `enums.py`

- `SourceLang` (`JA` only) and the constant `SOURCE_LANG = SourceLang.JA` —
  the fixed source language (the Manga/Manhwa `ContentType` was removed).
- `TargetLang` (`ZH`/`EN`).
- `Stage` (`DETECTION`/`OCR`/`RESTORATION`/`TRANSLATION`) — registry keys.
- `Orientation` (`HORIZONTAL`/`VERTICAL`), `RegionKind` (`DIALOGUE`/`SFX`).

## `geometry.py`

- `BBox` — frozen axis-aligned box. `x2`/`y2`/`area`/`center`; `padded()`
  (clamped), `intersection()`, `iou()`, `contains_center_of()`,
  `to_int_tuple()`. Raises `ValueError` on negative dimensions.

## `regions.py`

- `TextRegion` — detected region (`bbox`, `orientation`, `kind`,
  `confidence`, `furigana_regions`, `polygon`); `with_kind`/`with_bbox`.
- `RegionCrop` — crop fed to OCR (`region_id`, `image`, `is_furigana`).
- `OCRResult`, `TranslationResult`.
- `TranslatedRegion` — region + ocr + translation + `needs_review`/reasons;
  `region_id`, `flagged()`.
- `Page` — per-image accumulator (`regions`, `crops`, `translated`,
  `text_mask`). `text_mask` is the detector's page-sized `uint8` pixel text
  mask (CTD) or `None`; typed `object` to keep `models` free of a numpy
  import.

## `translation.py`

- `GlossaryEntry`/`GlossaryHit`/`EntryType` — glossary schema (`PLAN.md`).
- `PageContext` — translate-time context (siblings, glossary hits, char
  limit); used by the one-bubble plain-text fallback.
- `QAType`, `QAIssue`, `QAResult` — QA JSON schema (the page review's reply);
  `QAResult.from_json(data, *, default_region_id=0)` parses tolerantly
  (weak-LLM safe): an `issues` value that is not a list, and items that are
  not objects or have a bad type, are dropped; confidence is clamped to
  [0, 1] (NaN → 0).

## `job.py`

- `TranslationJob(job_id, target_lang, image_paths, series_slug,
  translate_sfx=False, output_dir=None, review_enabled=False)` — 1–10 images;
  `source_lang` property always returns `SourceLang.JA`; raises `ValueError`
  on an out-of-range image count.
- `JobResult` — outputs, region/flag/pending counts, and `notices`: messages
  for the user after the run (e.g. no font for the target language).
