# Image Translator Project — Living Plan

> Status: **Build app now with upstream models — custom fine-tuning deferred**  
> Last updated: 2026-06-13 (Round 17)

---

## Executive summary

Build an **open-source (MIT) PySide6 desktop app** for Windows and Linux that translates **manga and manhwa** visually.

**Build order (updated):**
1. **Now — Track A:** Build the app using **upstream / pre-trained models** that work for JA and KO without custom fine-tuning.
2. **Later — Track B:** Gather datasets and fine-tune the custom model stack (CRAFT/TextSnake/DBNet, Paddle/MMOCR/BERT, MAT/LaMa/LiteLaMa); swap in via model registry when ready.

Pipeline: **detect → crop → OCR → translate (multi-agent + RAG) → [review] → restore → typeset → export**.

---

## Confirmed requirements

| Area | Decision |
|------|----------|
| Domain | Manga / manhwa visual translation |
| Platform | Desktop — **Windows + Linux** |
| UI stack | **PySide6** (PyQt family; MIT-friendly for OSS) |
| Approach | **From scratch** — not cloning existing tools |
| Import volume | **1–10 images** per job |
| Image formats | **PNG + JPG** import and export |
| Source languages | **Korean, Japanese** |
| Target languages | **Chinese (Simplified) + English** — both v1 |
| Text layout | **Vertical JP + KR manhwa** — required v1 |
| Furigana | **Strip via heuristics** — detect smaller secondary vertical columns, remove furigana, OCR main kanji only |
| SFX | **User toggle** — translate or skip |
| LLM — local | **Sakura AI** (JA), **Qwen 2.5 via Ollama** (KO), **in-process transformers** |
| LLM — cloud | **Claude (Sonnet default)** + **OpenAI official API** in v1; **Gemini / DeepL** as follow-ups; user supplies **API keys** |
| API key storage | **OS keyring** via `keyring` library |
| Review | **Optional** — settings toggle; **full editor** (text edit, drag-resize regions, per-region SFX toggle) |
| Project save | **Optional** — nice-to-have, not MVP-critical |
| Font fidelity | **High** — analyze original style and closely replicate |
| Compute | **CPU + GPU**; **CUDA (NVIDIA) + ROCm (AMD on Linux)**; CPU fallback |
| Distribution | **GitHub releases** with packaged binaries (PyInstaller) |
| License | **MIT** |
| Team | **Solo**, open source |
| Content type | **Manga → Japanese** / **Manhwa → Korean** (user picks type; **source language auto-locked**) |
| Model selection | User picks detector, OCR, restorer per stage; **v1 uses upstream weights** |
| Fine-tuning | **Deferred (Track B)** — gather datasets + train custom models in parallel; not blocking app |

### Sample coverage (confirmed)

| Category | Included |
|----------|----------|
| JA vertical + furigana | ✅ |
| JA vertical plain | ✅ |
| JA horizontal | ✅ |
| JA SFX-heavy | ✅ |
| KO horizontal manhwa | ✅ |
| KO vertical | ✅ |
| KO SFX-heavy | ✅ |

---

## Core pipeline

```
┌─────────────┐
│ Import      │  1–10 PNG/JPG; user picks Manga (→ JA) or Manhwa (→ KO)
└──────┬──────┘
       ▼
┌─────────────┐
│ Detection   │  CTD | Paddle det | CRAFT* → text region coordinates
└──────┬──────┘
       ▼
┌─────────────┐
│ Crop        │  Crop each detected region from source image
└──────┬──────┘
       ▼
┌─────────────┐
│ OCR         │  Upstream recognizers on each crop (+ furigana strip for Manga)
└──────┬──────┘
       ▼
┌─────────────┐
│ Translation │  Multi-agent orchestrator + skills + per-series RAG → ZH or EN
└──────┬──────┘
       ▼
┌─────────────┐
│ Review?     │  Optional edit of regions + OCR + translation
└──────┬──────┘
       ▼
┌─────────────┐
│ Restoration │  LaMa MPE | AOT | LaMa — clear text using det masks
└──────┬──────┘
       ▼
┌─────────────┐
│ Typeset     │  Logic-based high-fidelity render into bubble regions
└──────┬──────┘
       ▼
┌─────────────┐
│ Export      │  PNG/JPG output  [+ optional project save]
└─────────────┘
```

*CRAFT/TextSnake/DBNet available with **general pretrained** weights until Track B fine-tuned checkpoints ship.

---

## Architecture

```
┌────────────────────────────────────────────────────────────────┐
│                     PySide6 Desktop App                         │
│  MainWindow │ ImageCanvas │ JobQueue │ Settings │ ReviewPanel  │
│             │ (region overlays, drag-resize)                     │
└────────────────────────────┬───────────────────────────────────┘
                             │
┌────────────────────────────▼───────────────────────────────────┐
│                  PipelineOrchestrator                           │
│   detect → crop → ocr → translate* → [review] → restore → typeset │
│   *TranslationOrchestrator: skills + RAG + QA subagents          │
└────────────────────────────┬───────────────────────────────────┘
                             │
        ┌────────────────────┼────────────────────┐
        ▼                    ▼                    ▼
┌───────────────┐  ┌─────────────────┐  ┌──────────────────┐
│ ModelRegistry │  │ Provider layer  │  │ TypesetEngine    │
│ det/ocr/restore│  │ TranslationProv │  │ FontAnalyzer     │
│ (user-select) │  │ ComputeBackend  │  │ LayoutEngine     │
└───────────────┘  └────────┬────────┘  │ Vertical|Horiz   │
                            │            └──────────────────┘
              ┌─────────────▼─────────────┐
              │ TranslationOrchestrator    │
              │ Skills │ RAG │ QA subagents │
              └─────────────┬─────────────┘
                            ▼
              ┌─────────────────────────────┐
              │ SeriesWorkspace (ChromaDB)   │
              │ per-series, per-target gloss │
              └─────────────────────────────┘
```

### Key abstractions

| Interface | Implementations |
|-----------|-----------------|
| `TranslationProvider` | **v1:** `SakuraProvider`, `OllamaProvider` (Qwen 2.5), `TransformersProvider`, `ClaudeProvider` (Sonnet default, Haiku optional), `OpenAIProvider` (official API only) · **later:** `GeminiProvider`, `DeepLProvider` |
| `TranslationOrchestrator` | Same-model multi-agent pipeline: translate → context QA → grammar QA → naturalness QA |
| `SeriesWorkspace` | Per-series ChromaDB store; separate glossaries per target language (ZH / EN) |
| `SkillLibrary` | Bundled read-only `skills.md` files loaded per orchestrator pass |
| `ComputeBackend` | `CPUBackend`, `CUDABackend`, `ROCmBackend` |
| `TextDetector` | **v1:** `CTDDetector`, `PaddleDet`, `CraftDetector`* · **Track B:** fine-tuned TextSnake, DBNet |
| `OCRService` | **v1 upstream** (see **Model registry — Track A**) |
| `ImageRestorer` | **v1:** `LaMaMPERestorer`, `AOTRestorer`, `LaMaRestorer` · **Track B:** fine-tuned MAT/LiteLaMa |
| `RegionCropper` | Crop + normalize detected regions for OCR input |
| `TypesetEngine` | `FontAnalyzer` → `StyleProfile` → `VerticalLayout` / `HorizontalLayout` → render |

### Settings (persisted locally)

- **Content type** per job: **Manga** | **Manhwa** — **auto-sets source language** (JA or KO)
- **Per-stage model**: detector, OCR, restorer, translator (BERT post-correct = **Track B only**)
- **Series workspace** per job: user **selects or creates** series name → opens RAG workspace
- Target language: ZH | EN (selects which glossary collection to query/write)
- Translation provider + model variant (local or cloud)
- Claude model: **Sonnet** (default) | Haiku
- OpenAI model: **gpt-4o** (default) | gpt-4o-mini
- API keys: stored in **OS keyring** (not plain config)
- Compute: CPU | GPU (auto-detect CUDA/ROCm)
- Review before render: on | off
- Translate SFX: global default on | off; **per-region override in review UI**
- [Optional] Default export path / naming

### Content type routing (confirmed Round 13)

User picks **one content type per job**. Source language is **derived — not separately selectable** in v1.

| Content type | Source language | OCR pool (v1 upstream) | Default translator |
|--------------|-----------------|------------------------|-------------------|
| **Manga** | **Japanese (JA)** | MangaOCR, PaddleOCR JA rec, MIT 48px | Sakura 14B |
| **Manhwa** | **Korean (KO)** | PaddleOCR KO v5, MIT 48px CTC, MIT 48px | Qwen 2.5 14B |

Target language (**Chinese** or **English**) remains a separate user choice.

---

## Translation pipeline (Rounds 16–17 — confirmed)

Multi-agent orchestration layer on top of any `TranslationProvider`. **Same underlying model** for all passes in v1 (no multi-model orchestrator yet). Runs for **local and cloud** providers equally.

### Workflow (per page)

Unit of work: **all dialogue regions on one page**, ordered by reading order (vertical JP / KR manhwa rules). SFX-skipped regions bypass the orchestrator.

```
For each page (reading order):
  1. Query series RAG (target-specific glossary) for names, nicknames, settings, jargon
  2. Primary translate pass
     - Skills: source grammar (JA|KO) + target grammar (ZH|EN)
     - Skills: context clues + naturalness (target)
     - Inject RAG hits + soft per-bubble char limits from typeset estimate
     - Context scope: current page bubbles + RAG only (v1)
  3. Subagent — context faithfulness check (source ↔ translation)
  4. Subagent — target grammar check
  5. Subagent — naturalness / idiomatic check (ZH or EN)
     (steps 3–5 run sequentially)
  6. On any QA fail → auto-retry primary translate once with QA feedback
  7. Still failing → flag region for Review UI; do not block export
  8. RAG update (incremental — after each page):
     - confidence ≥ 0.85 → auto-write (if no conflict with existing entry)
     - 0.50–0.84 → queue for glossary review
     - < 0.50 → discard unless user accepts in review
     - Later pages in same job immediately see new RAG entries
```

**SFX regions (v1):** If user enables SFX translation → **single short pass** with `naturalness/{target}.md` only; **skip** multi-agent QA chain and character RAG.

**Non-SFX dialogue:** Full orchestrator workflow above.

### Skills library (bundled, read-only v1)

Shipped under `resources/skills/` — loaded as system prompts per orchestrator pass.

| Skill file | Used in pass | Purpose |
|------------|--------------|---------|
| `grammar/ja.md` | Translate (Manga) | Parse honorifics, particles, SOV, furigana-stripped text quirks |
| `grammar/ko.md` | Translate (Manhwa) | Speech levels, connectives, counters |
| `grammar/zh.md` | Translate + grammar QA (ZH target) | 简中语法、量词、时态 |
| `grammar/en.md` | Translate + grammar QA (EN target) | Tense, agreement, register |
| `naturalness/zh.md` | Translate + naturalness QA | 口语/书面、漫画台词风格 |
| `naturalness/en.md` | Translate + naturalness QA | Dialogue register, contractions, SFX-adjacent tone |
| `context_clues.md` | Translate + context QA | Faithfulness, implicit subjects, scene continuity |
| `rules/qa_checklist.md` | All QA subagents | Shared pass/fail rubric (natural? faithful? grammar?) |

User-editable skill overrides: **out of scope v1** (bundled only).

### RAG — series workspaces

| Decision | Choice |
|----------|--------|
| Scope | **One workspace per manga/manhwa series** |
| Storage | **Local ChromaDB** under `~/.cache/image-translator/workspaces/{series_slug}/` |
| Embeddings | **Local multilingual** — `multilingual-e5-small` (or `bge-m3` fallback); fully offline |
| Target glossaries | **Separate collections per target lang** — e.g. 田中→田中 (ZH), 田中→Tanaka (EN) |
| Job linkage | User **picks/creates series** when starting a job |
| Update policy | **Confidence-gated auto-write** (see thresholds below) |
| Mid-job updates | **Incremental after each page** — page 7 sees glossary from page 3 |
| Query at translate time | If RAG has canonical translation → **must use it**; else translate + propose new entry |
| Conflict policy | **Never auto-overwrite** existing canonical entry; conflicts → review queue with badge |

**Glossary entry schema:**

| Field | Purpose |
|-------|---------|
| `canonical_id` | Stable UUID linking name + nicknames to one entity |
| `entry_type` | `character` \| `nickname` \| `setting` \| `jargon` |
| `source_text` | JA/KO form as seen in OCR |
| `target_text` | ZH or EN canonical translation |
| `aliases[]` | Alternate source forms (LLM-proposed → user review if uncertain) |
| `confidence` | 0.0–1.0 from proposing pass |
| `first_seen` | Job + page metadata |

**Alias linking:** LLM proposes `canonical_id` + aliases; uncertain links queued for review (not rule-based v1).

**Honorific / register policy:** Optional **series-level metadata** in workspace — e.g. “keep -san in EN”, “drop suffixes in ZH”. Default: skill-driven (“preserve meaning, localize naturally”).

**Context scope (v1):** current page OCR strings + RAG hits — no raw cross-page dialogue unless promoted to glossary.

### Confidence thresholds (Round 17)

| Score | Action |
|-------|--------|
| **≥ 0.85** | Auto-write to RAG (no existing conflict) |
| **0.50 – 0.84** | Queue for glossary review |
| **< 0.50** | Discard suggestion (user may accept manually in review) |
| **Any conflict** with existing `target_text` for same `canonical_id` | Always → review queue (never auto-overwrite) |

### Glossary review UI

| Surface | Purpose |
|---------|---------|
| **Settings → Series Glossary** | Manage all workspaces; approve/reject/edit pending entries |
| **Review UI inline banner** | “N pending glossary entries from this job” — quick approve/reject |

### QA subagent output (JSON schema)

Each QA pass returns structured JSON; retry injects `issues` into the translate pass.

```json
{
  "pass": false,
  "issues": [
    {
      "region_id": 3,
      "type": "grammar",
      "detail": "Subject-verb agreement",
      "suggested_fix": "..."
    }
  ],
  "confidence": 0.9
}
```

Issue `type` values: `context` \| `grammar` \| `naturalness`.

### QA / retry policy

| Outcome | Behavior |
|---------|----------|
| All QA pass | Proceed to review (if enabled) or restore/typeset |
| QA fail | **One auto-retry** of translate pass with structured JSON feedback |
| QA order | **Sequential:** context → grammar → naturalness |
| Still fail after retry | Mark region `needs_review`; surface in Review UI |
| Typeset length | **Soft char-limit hints** per bubble passed to translator; naturalness QA checks loosely |

### Provider notes

All providers run the **full subagent chain** (Sakura, Qwen/Ollama, Claude, OpenAI). Orchestrator calls the same provider/model repeatedly with different skill prompts — expect **~4–5× token cost/latency vs single-pass**; acceptable for quality-first timeline.

---

## Track A — App build (now) · upstream models

Ship the full desktop pipeline using **pre-trained weights** — no custom fine-tuning required.

### v1 defaults (no fine-tuning)

| Stage | Default | Alternates | JA | KO | Notes |
|-------|---------|------------|----|----|-------|
| **Detection** | **CTD** | Paddle det, CRAFT (pretrained) | ✅ | ✅ | CTD = comic-trained upstream |
| **OCR — Manga** | **MangaOCR** | Paddle JA rec, MIT 48px | ✅ | — | Manga109-s pretrained |
| **OCR — Manhwa** | **Paddle KO v5** | MIT 48px CTC, MIT 48px | — | ✅ | `korean_PP-OCRv5_mobile_rec` |
| **Restoration** | **LaMa MPE** | AOT, LaMa big-lama | ✅ | ✅ | MPE = manga-tuned upstream |
| **Translation** | Sakura / Qwen / Claude / OpenAI | — | ✅ | ✅ | Already domain-tuned or cloud |

### Weight sources (download on first run)

| Model | Source |
|-------|--------|
| CTD | [manga-image-translator releases](https://github.com/zyddnys/manga-image-translator/releases) `comictextdetector.pt` |
| MangaOCR | [kha-white/manga-ocr](https://github.com/kha-white/manga-ocr) |
| PaddleOCR | Paddle model hub (det + rec per language) |
| MIT 48px / CTC | [zyddnys/manga-image-translator](https://huggingface.co/zyddnys/manga-image-translator) |
| LaMa MPE, AOT | manga-image-translator releases |
| LaMa big-lama | [advimman/LaMa](https://github.com/advimman/lama) |
| RAG embeddings | `multilingual-e5-small` (sentence-transformers) — bundled on first run |

### Default profiles (Track A)

**Manga**

```yaml
content_type: manga
detector: ctd
ocr: manga_ocr
restorer: lama_mpe
translator: sakura_14b
furigana_strip.enabled: true
```

**Manhwa**

```yaml
content_type: manhwa
detector: ctd
ocr: paddle_rec_ko
restorer: lama_mpe
translator: qwen2.5_14b
```

---

## Track B — Custom fine-tuning (deferred)

**Not blocking the app.** Run when datasets are gathered (Manga109-v2026, COO, MangaSeg, local fixtures, etc.).

Existing tooling: `training/` + `phase0` CLI (already scaffolded).

### Targets (swap in via model registry when ready)

| Stage | Custom models to fine-tune |
|-------|---------------------------|
| Detection | CRAFT, TextSnake, DBNet ResNet34 |
| OCR | Paddle rec, MMOCR CRNN/SAR, JA/KO BERT rec + post-correct |
| Restoration | MAT, LaMa, LiteLaMa (comic-domain) |

### Eval gates (before promoting Track B weights to default)

| Stage | Gate |
|-------|------|
| Detection | IoU ≥ 0.75 |
| OCR | CER ≤ 15% per language |
| BERT post-correct | ≥ 2 pt CER improvement |
| Restoration | SSIM ≥ 0.85 |

### Training data (when ready)

| Source | Use |
|--------|-----|
| **Manga109-s / v2026** | JA detection, OCR, restoration |
| **COO** | JA SFX |
| **MangaSeg** | Masks for restoration |
| **OpenMantra** | Translation eval |
| **Local fixtures** | Val/test (gitignored) |
| **Synthetic** | Comic text rendering augment |

---

## Model registry — parameters

### OCR availability

| OCR model | Manga (JA) | Manhwa (KO) | Track |
|-----------|------------|-------------|-------|
| **MangaOCR** | ✅ default | ❌ | A — upstream |
| **PaddleOCR rec** | ✅ alt | ✅ default | A — upstream |
| **MIT 48px / 48px CTC** | ✅ alt | ✅ alt | A — comic upstream |
| **MMOCR CRNN/SAR** | ✅ | ✅ | B — fine-tune later |
| **JA/KO BERT rec + correct** | ✅ | ✅ | B — fine-tune later |

### Detection params (Track A defaults)

```yaml
# CTD (default)
detector: ctd
confidence_threshold: 0.4
box_threshold: 0.7
unclip_ratio: 2.3
merge_horizontal_lines: false
device: auto

# Paddle det (fallback)
detector: paddle_det
det_db_thresh: 0.3
det_db_box_thresh: 0.6
limit_side_len: 2048
```

### Crop (logic)

```yaml
crop:
  padding_px: 4
  normalize_height: 48
  preserve_aspect: true
  vertical_rotate: auto
```

### OCR params

```yaml
# MangaOCR (Manga default)
ocr: manga_ocr
furigana_strip:
  enabled: true
  size_ratio_threshold: 0.55
  x_offset_max_px: 40

# Paddle KO (Manhwa default)
ocr: paddle_rec_ko
model_name: korean_PP-OCRv5_mobile_rec
use_textline_orientation: true
drop_score: 0.5
```

### Restoration params (Track A)

```yaml
restorer: lama_mpe          # default
mask_dilate_px: 8
mask_blur_px: 3
inpaint_size: 512
device: auto

# Alternates: aot | lama_large
```

### Translation (unchanged)

```yaml
translator_ja: sakura_14b
translator_ko: qwen2.5_14b
temperature: 0.1
translator_cloud: claude_sonnet
temperature_cloud: 0.2
```

### Typesetting

```yaml
typeset_strategy: auto_match
font_size_range: [8, 48]
min_margin_px: 4
orientation: auto
```

### Model manager UX

- Job setup: **Content type** (Manga → JA | Manhwa → KO) + **Target lang** (ZH | EN)
- Settings → **Models**: Detection | OCR | Restoration | Translation
- Badge: **Upstream** (Track A) | **Custom fine-tuned** (Track B, when available)
- Weights cache: `~/.cache/image-translator/models/`

Track B training params and CRAFT/TextSnake/DBNet/BERT configs: see **`training/README.md`**.

---

## Review UI (v1 — full editor)

When review is enabled, the user gets an interactive canvas before inpaint/typeset:

| Capability | Detail |
|------------|--------|
| **Edit text** | Fix OCR source text and translation per region |
| **Drag-resize regions** | Adjust detection boxes/masks when detector is wrong |
| **Per-region SFX toggle** | Mark individual regions as SFX (skip translation) or dialogue |
| **Font override** | Per-bubble font/style override when auto-match fails |
| **Furigana visibility** | Show which sub-regions were stripped (for manual correction) |

---

## High-fidelity typesetting — design notes

Hardest part of v1. Proposed sub-pipeline:

1. **Crop** text region from detection mask
2. **Analyze** — orientation (vertical/horizontal), dominant color, stroke width, weight, italic/skew, outline/stroke presence
3. **Match** — score against bundled font library; pick best + rendering params (not just font family)
4. **Layout** — fit translated string in bubble:
   - Horizontal: wrap + binary search font size
   - Vertical: column fitting + line spacing for CJK
5. **Render** — Qt/PIL/Cairo with stroke/outline if detected
6. **Composite** onto inpainted bubble region

Review UI includes per-bubble font override and region editing (see **Review UI** section above).

---

## Furigana handling (confirmed)

Before OCR on Japanese vertical text:

1. Detect main text columns vs **smaller secondary vertical columns** (furigana) using layout heuristics (width, x-offset relative to main column, font size ratio)
2. **Strip furigana regions** from OCR input
3. OCR **main kanji/kana only** → avoids duplicated readings in translation output

---

## Implementation phases

| Phase | Deliverable | Exit criteria |
|-------|-------------|---------------|
| **1 — Skeleton** | PySide6 shell, content-type toggle, model registry UI, keyring | App runs; upstream models selectable |
| **2 — Detect + crop + OCR** | CTD + MangaOCR / Paddle KO + cropper | Strings extracted per region |
| **3 — Translate** | Orchestrator + skills + ChromaDB RAG + QA subagents | KO/JA → ZH and EN with consistency |
| **4 — Review UI** | Full editor (text, regions, SFX, font override) | User can fix before render |
| **5 — Restoration + typeset** | LaMa MPE / AOT + logic typeset | Clean bubbles + translated text |
| **6 — Polish** | GPU backends, optional project save, PyInstaller releases | Shippable v1 |
| **B — Fine-tuning** *(parallel, deferred)* | Custom CRAFT/BERT/MAT etc. via `training/` | Eval gates pass; swap into registry |

**Track A (Phases 1–6) starts now.** Track B does not block shipping.

---

## MVP scope

### In v1 (Track A — upstream, no custom fine-tuning)
- **Detection:** CTD default; Paddle det, CRAFT pretrained as alternates
- **OCR:** MangaOCR (Manga) + Paddle KO v5 (Manhwa) + MIT 48px alternates
- **Restoration:** LaMa MPE default; AOT, LaMa large alternates
- **Translation:** Multi-agent orchestrator + bundled skills + per-series ChromaDB RAG
- Sakura + Qwen + Claude + OpenAI (all run full QA chain)
- Content type: **Manga → JA** / **Manhwa → KO**
- Full review UI, CUDA + ROCm + CPU, GitHub releases

### Track B (later, when datasets ready)
- Fine-tuned CRAFT/TextSnake/DBNet, Paddle/MMOCR/BERT, MAT/LaMa/LiteLaMa
- Swap into model registry without app rewrite

### Optional / stretch
- Project save/resume
- Gemini / DeepL cloud providers

### Out of scope
- macOS
- User accounts / cloud sync
- Browser extension
- Automated chapter scraping
- Pixel-perfect font cloning (vs high-fidelity approximation)

---

## Risk register

| Risk | Impact | Mitigation |
|------|--------|------------|
| Multi-agent translation latency/cost | UX / API bills | Page-level batching; one retry max; progress UI per subagent pass |
| RAG wrong auto-write | Consistency drift | Confidence threshold + glossary review panel for flagged entries |
| Local LLM weak structured QA | QA noise | JSON schema outputs; fall back to review flags not infinite loops |
| Upstream OCR/det quality on hard pages | Quality | Review UI; Track B fine-tuning when ready |
| Track B training deferred | Later quality gains | `training/` scaffold ready; swap via registry |
| High-fidelity typeset is hard | Quality | Review UI overrides |

---

## Repository structure (proposed)

```
image-translator-project/
├── training/                  # Track B — fine-tuning (deferred, optional)
│   └── ...                    # phase0 CLI; run when datasets ready
├── resources/
│   ├── fonts/
│   ├── registry/              # model registry YAML (IDs, params, paths)
│   └── skills/                # bundled grammar/context/naturalness skills.md
│       ├── grammar/
│       ├── naturalness/
│       ├── context_clues.md
│       └── rules/
├── src/
│   ├── models/
│   ├── translation/           # orchestrator, subagents, skill loader
│   ├── rag/                   # ChromaDB workspace manager
│   ├── typeset/
│   └── settings/
├── tests/fixtures/            # local samples (gitignored images)
├── scripts/
├── PLAN.md
└── pyproject.toml
```

---

## Test fixtures (optional — manual QA only)

Local samples in `tests/fixtures/` for **your own manual testing** during development. Not used for automated model comparison. Gitignored.

### Fixture policy

| Rule | Detail |
|------|--------|
| Storage | `tests/fixtures/` on developer machine |
| Git | **Images gitignored** — `.gitignore` excludes PNG/JPG under fixtures |
| Repo contents | Folder structure + `README.md` + `.gitkeep` only |
| CI | Tests skip or use mocks when no local samples present |

### Fixture layout

```
tests/fixtures/
├── ja/
│   ├── vertical_furigana/
│   ├── vertical_plain/
│   ├── horizontal/
│   └── sfx/
├── ko/
│   ├── horizontal/
│   ├── vertical/
│   └── sfx/
├── README.md
└── (images local only — not in git)
```

### Sample intake checklist

- [x] Coverage confirmed (all 7 categories above)
- [x] Location: `tests/fixtures/` locally
- [x] **Do not commit samples to GitHub** (gitignored)
- [ ] Copy 4–10 pages per language into subfolders
- [ ] Tag each file locally (see `tests/fixtures/README.md`)

---

## Session log

| Round | Topics resolved |
|-------|-----------------|
| 1 | Product vision, pipeline, desktop, KO/JA → ZH/EN |
| 2 | 1–10 images, dual LLM, optional review, both targets, Win+Linux |
| 3 | PySide, from scratch, vertical required, high font fidelity, optional save |
| 4 | Multi API + user keys, Ollama/Sakura/transformers, SFX toggle, solo OSS, quality timeline |
| 5 | PNG/JPG, CUDA+ROCm, furigana strip heuristics, GitHub releases, MIT |
| 6 | Qwen 2.5 (KO local), keyring, Claude+OpenAI v1, full review UI, no samples yet |
| 7 | Claude Sonnet default (Haiku optional), OpenAI official API only |
| 8 | Samples ready: full KO/JA coverage, 4–10/lang, copy locally, **spikes before UI** |
| 9 | **Samples gitignored** — never commit to GitHub; folder structure only in repo |
| 10 | **Skip spikes** — curated multi-model registry with defaults + params; user picks per stage |
| 11 | Fine-tuned models prioritized (superseded by Round 12) |
| 12 | **New stack:** CRAFT/TextSnake/DBNet, Paddle/MMOCR/BERT OCR, MAT/LaMa/LiteLaMa; crop pipeline; **Phase 0 fine-tune first**; MangaOCR Manga-only; BERT rec + post-correct |
| 13 | **Content type locks source lang:** Manga → JA, Manhwa → KO (not separately selectable) |
| 14 | **Phase 0 scaffold** — `training/` pipeline, `phase0` CLI, data prep, train/eval/export wrappers |
| 15 | **Defer custom fine-tuning** — build app now with upstream JA/KO models (Track A) |
| 16 | **Translation pipeline:** same-model multi-agent orchestrator; bundled skills; per-series ChromaDB RAG; page-batch; QA retry once |
| 17 | **RAG details:** local e5 embeddings; confidence 0.85/0.50 gates; no auto-overwrite; alias linking; JSON QA schema; sequential QA; glossary UI; mid-job RAG; honorific policy; SFX lite pass |

---

## Track B CLI (when ready)

```bash
pip install -e .
phase0 prepare    # after Manga109-s + fixtures gathered
phase0 train-all  # custom fine-tuning
phase0 export     # swap weights into registry
```

See **`training/README.md`** for install extras (`train-mmocr`, `train-paddle`, etc.).

---

## Next steps (Track A — now)

1. **Phase 1** — PySide6 scaffold, content-type toggle, upstream model registry
2. **Phase 2** — Wire CTD + MangaOCR + Paddle KO + cropper
3. **Phases 3–6** — Translate → review → LaMa MPE restore → typeset → polish

Track B (dataset gathering + fine-tuning) runs **in parallel at your pace** — does not block the app.

---
