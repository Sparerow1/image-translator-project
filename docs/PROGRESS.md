# Progress

Live tracker for **what's done vs. what remains**, replacing edits to
`PLAN.md` (which is read-only for agents — see
`.claude/rules/documentation.md`). Every task that passes
`.claude/rules/qa-verification.md` appends a dated entry here and updates
"Remaining work" and "Open questions / PLAN.md drift" below. Why things were
decided lives in `docs/DECISIONS.md`.

## Start here (next session)

*Last updated 2027-01-02 (uncertain readings flagged, faster text removal; before that: Inksight OCR in the app; before that: our OCR model chosen as the default, app work next; before that: full OCR run done, beats MangaOCR; before that: OCR fixes before the full run, B300 batch planning, hard-text scored; before that: OCR network written, trial 1 running on the RTX 3060; library versions capped; before that: OCR synthetic text blocks ready; before that: OCR training labels cleaned; before that: new ResNet-34 and RegNetX trained, Inksight 4 kept; before that: backbone choice and speed benchmark ready; before that: Linux package done; before that: two typeset/flag bugs and squares in the window fixed; before that: round 6 added to the app as Inksight 4; before that: round 6 vs CTD scored on the test set; before that: round 6 confirmed, training evaluation fixed; before that: checkpoints and galleries moved; before that: det-v4 trained, round 6 recommended; before that: D10: hard-case labels trimmed; det-v4 title letters done).*

- **Done (2027-01-02): uncertain OCR readings are flagged for review**, and the review covers
  every page. Details: `docs/features/ocr.md`, `docs/features/ui-and-review-editor.md`.
- **Restore stage: paused (user, 2027-01-02), to be continued later.** Done: plain bubbles are painted over without LaMa; 2.3 s
  instead of 8.5 s per page on the CPU. Open for later: dark title badges (they turn into
  a smeared dark bar), then page numbers (partly erased). No custom model needed.
- **Done (2026-12-27): new ResNet-34 and RegNetX-3.2GF trained and compared.
  Inksight 4 stays the model; both are archived (user).** Results:
  `docs/features/detector-training.md`, "New ResNet-34 and RegNetX".
  - The new ResNet-34 beats RegNetX on the hard-case set; against Inksight 4 it is not
    settled. No work is planned now; if the models are to be improved,
    the user would train RegNetX further (`docs/DECISIONS.md` D10).
  - Archive: `../image-translator-runs/backbones-2026-12-27/` and
    `/workspace/image-translator-backup/2026-12-27-backbones/` on the pod's volume.
  - No second seed was run: the two were not close.
  - Optional, from QA: a time limit in
    `test_a_failing_model_is_reported_and_stops_the_others` (it would hang, not
    fail, if that code broke); test which moments `measure` averages power over.
  - The missing Manga109 labels, which the idea was meant to come after, are
    still open.
- **Done: our own OCR model, from scratch (D13, decided 2026-12-29).** MangaOCR is
  the only model to compare against.
  - **Done:** training labels cleaned, 126,473 blocks to train on
    (`docs/features/ocr-training-data.md`). Text sources chosen (Aozora Bunko, Tatoeba) and
    a tool that draws text blocks from them; first 100,000 blocks in
    `~/datasets/manga109-ocr/synthetic/`.
  - **Done (2026-12-30):** the network and its training (`docs/features/ocr-model-training.md`).
  - **Done (2026-12-30): trial 1** on the user's RTX 3060 (the user wants local runs on that
    card): **3.64 % character errors against MangaOCR's 2.62 %** on all validation blocks, after
    70 minutes and still improving. Not better on MangaOCR's hard blocks. Its confidence picks
    out most of its errors. Details: `docs/features/ocr-model-training.md`.
  - **Done (2026-12-31): the fixes before the full run**, QA-passed: padding no longer changes
    a reading, columns count from the right, white padding; art keeps off page tops and
    bottoms, SlacksideOne's faulty arrows are gone. Trial 1's checkpoints no longer load
    (input version 1).
  - **Done (2026-12-31): hard text scored** with the user's checked answers (239 blocks):
    **MangaOCR 26.6 %, trial 1 25.7 %**. Trial 1 is better on handwriting and the labelled
    blocks, worse on titles and white on dark. Table: `docs/features/ocr-model-training.md`.
  - **Done (2026-12-31): training planned for a B300** (user): batches about equally heavy,
    `--batch-size` is the average; power and memory in every log line; a `benchmark`
    command. On an RTX 4090 the GPU was busy 98 % of the time but drew about 340 of 450 W
    (memory-bound steps), and larger batches were no faster. `torch.compile` didn't
    finish (every batch has another shape), so it isn't offered.
  - **Done (2027-01-01): the full run on a B300. It beats MangaOCR on both targets:** 1.99 %
    character errors against 3.59 % on the 200 test pages, 11.4 % against 26.6 % on the hard
    text. Model, readings and scoring scripts: `../image-translator-runs/ocr-full-1/`; details:
    `docs/features/ocr-model-training.md`, "Full run".
  - **Gallery against MangaOCR** (local only): `../image-translator-runs/gallery-ocr-vs-mangaocr/`.
  - **Pod backed up** to `/workspace/image-translator-backup/2027-01-01-ocr-full-1/` (20 GB,
    checksums verified): checkpoints, the 3 million drawn blocks, real blocks, text, fonts, code,
    scripts and logs. `README.txt` there says how to restore.
  - **Decided (2027-01-01, user): our OCR model is the app's default, ahead of MangaOCR.**
    **Done (2027-01-01), QA-passed: in the app as "Inksight OCR".** The exported file scores
    1.96 % (test pages) and 11.3 % (hard text), and reads a block in 0.11 s on the CPU
    (MangaOCR 0.43 s). MangaOCR is the fallback. Details: `docs/features/ocr.md`.
  - **Done (2027-01-01): Linux package rebuilt** with both models, 723 MB, same library versions
    as in December; passes its self-check. Publishing needs the user's OK.
  - **Next, optional:** look at the blocks it still gets
    wrong (messy handwriting, possibly wrong labels).
  - **4090 pod stopped (2026-12-31).** Its logs, QA scripts and hard-text scores are backed
    up in `/workspace/image-translator-backup/2026-12-31-ocr-tests/`.
  - **Power (user asked for 1,100 W):** code can't raise power; it only keeps the GPU busy.
    The B300 may still draw well under its limit on this network. A batch larger than
    needed for top speed also means fewer, larger updates: the learning rate would need
    retuning.
  - **Tests:** run them on a pod, not on the user's computer (D13). The user starts the pod
    and pastes its SSH line.
- **Limited (2026-12-30): a fresh install broke with the newest libraries.** torch 2.16 has no
  `torch.jit.load` (LaMa eraser), and chromadb 1.5 wants `embed_query` on our embedding
  function (glossary). `pyproject.toml` and `requirements.txt` now keep torch below 2.16 and
  chromadb below 1.1; torch 2.15 and chromadb 1.0.21 pass the eraser, glossary and RAG tests.
  Fixing the code would let the limits go.
- **Done (2026-12-26): Linux package (step 9), QA-passed.** 621 MB, at
  `../image-translator-runs/package/`, Inksight 4 included. How to build it, and what X11
  users must install: `docs/features/release-package.md`.
  - **Rebuilt 2027-01-01 with Inksight OCR (723 MB). Not published; needs the user's OK.**
  - Optional, from QA: three crates with another path form escape the build's Rust check
    (their texts are included); the GPL refusal reads only the start of a licence line; name
    CDDL-1.0 (`inferno`) in the Rust intro. Also: pin the indirect dependencies.
  - Not tested: a real X11 desktop, other Linux distributions, the system keyring.
- **Windows package: later (user, 2026-12-26).** Has to be built on Windows.
- **Checkpoints and galleries moved (2026-12-25)** to
  `../image-translator-runs/` (next to this repo): `det-v1/` to `det-v4/`,
  `det-v4-gallery/`, `gallery-det-v4-pages/`, `gallery-title-styles/`. Where
  this file names a checkpoint or gallery under
  `~/datasets/manga109-detector/` or `runs/`, look there instead. The dataset
  and the other evaluation outputs (`runs/det-v4/scores/`,
  `runs/det-v3/erase/`, ...) did not move.
- **Latest (2026-12-22), D10: hard-case set scored.** On the 61 approved
  hard pages det-v3 leaves 25.6 % of the letter pixels and CTD 32.1 %
  (box recall 0.72 vs 0.60; art erased 4,600 vs 3,137 px/page, mostly one
  page). det-v3's weak spot is partial masks on big lettering, CTD's is
  whole missed blocks. Table: `docs/features/detector-training.md`,
  "Hard-case set results". **Next, in order:**
  1. det-v4 synthetic pages. **Done:** large lettering, page-edge text
     columns, pen-written notes with arrows and hearts (`--lettering-prob`,
     `--side-text-prob`, `--note-prob`), with every letter readable; make them
     with `hints-det-v3.jsonl`. Local gallery:
     `~/datasets/manga109-detector/gallery-det-v4-pages/index.html`.
     **Also done:** title letters with two borders, two tones, a fade or a
     block shadow (local gallery `gallery-title-styles/index.html`).
     **Recipe done (2026-12-23):** printed paragraphs, plain pages, 896 px
     crops, unlabelled end pages left out; `PRESET=det-v4`. Tried locally;
  - **Brush blobs trimmed** in 8 hard-set pages (user's OK); det-v3 and CTD
    re-scored, almost unchanged (25.6 % vs 32.2 % text left);
  2. **Done (2026-12-23):** det-v4 trained and compared. Round 6 leaves 18.7 %
     of the hard-set text (det-v3 25.6 %, CTD 32.2 %) and 0.93 % on val (det-v3
     1.12 %). The user looked at the gallery
     (`runs/det-v4-gallery/index.html`, local only): major improvement over
     det-v3, round 6 looks good, but not clearly better than the other rounds
     everywhere. **The user confirmed round 6 on 2026-12-25.** Its lead over round 8 could be chance (-1 to 5
     points), over round 2 it is not (4 to 13). Against CTD, page by page on
     the hard set: 39 better, 8 worse, 14 same. Offered, not started: a blind
     test (rounds 6, 8 and CTD, unnamed, about 30 pages) and averaging the
     saved rounds into one model;
  - **Done (2026-12-25): training evaluation fixed.** Rounds are judged by text
    left after erasing (`erase_score`) on all val pages plus 600 synthetic hard
    pages; every round is kept. See `docs/features/detector-training.md`, "How a
    round is picked".
  - **Done (2026-12-25): round 6 vs CTD on the 200 test pages.** Round 6 is
    clearly better at boxes (F1 0.944 vs 0.838) and at what OCR reads (4.2 % vs
    21.4 % character error), and faster; text left is a tie; it erases more
    outside labels, mostly from boxes with no letters marked, which the app
    erases whole. Table: `docs/features/detector-training.md`, "Test-set
    results". **Fix checked on val (2026-12-26):**
    dropping boxes with no marked letters cuts wrongly erased px by about
    two thirds for +0.09 points of text left. Gallery of all 200 pages (local
    only): `../image-translator-runs/gallery-test-vs-ctd/index.html`.
  - **Done (2026-12-26): round 6 is in the app as "Inksight 4"** (id `det_v4`,
    Settings → Detector), with that rule built in; CTD stays the default and is
    its fallback. The weights file is in this computer's model cache only.
    **Licence decided (D12):** non-commercial / research use only, in `LICENSE`.
    **Open:** packaging the weights with the app (step 9); big
    brush lettering (needs better training); missing Manga109 labels.
  - **IDEA (user, 2026-12-23): try a newer backbone** than ResNet-34, after the
    evaluation fix and the missing labels. Researched:
    `docs/spikes/2026-12-23-newer-backbone.md`. ConvNeXt-Tiny does not load
    in `cv2.dnn` and is 2-3x slower on CPU; first candidate is RegNetX-3.2GF
    (loads, smaller, about 1.5x slower). Needs a new training run from ImageNet
    weights, next to a ResNet-34 run trained the same way.
  3. only if we return to the partial-mask rule (on hold): make it skip
     dark backgrounds first (it filled the black background of 牡丹).
  See the session log entry "Hard-case set scored".
- **D10 step 1 (2026-12-21): partial-mask erase rule
  measured** (session log "Partial-mask erase rule"). det-v3 + rule
  (ratio 0.2, dark 120) leaves 0.82 % ink vs CTD's 0.83 %, but erases
  3,990 art px/page vs 3,554: no setting beats CTD on both. The rule hardly
  helps CTD. Not in the app. Gallery of all four detectors with and
  without it (local only): `runs/det-v3/gallery-rule/index.html`.
  **On hold (user, 2026-12-22):** not in the app for now; keep the code
  and re-check later whether we need it (D10).
  **Next (plan agreed 2026-12-21):** step 2, settle the test-set flaws
  (suggested: score boxes only on the flawed pages), then step 3, the full
  det-v3 vs CTD comparison on the 200 test pages (boxes, mask, erase, OCR
  error, CPU speed via ONNX + `cv2.dnn`), then step 4: app provider or
  det-v4. The pod was restored from `/workspace` for this run; the user
  was told it can be stopped.
- **Done (2026-12-21):** `training/detection/` is now split into folders
  by function (`dataset/`, `synthetic/`, `testset/`, `model/`, `train/`,
  `evaluate/`). See the session log entry "Reorganizing `training/detection/`".

- **D10 detector (2026-12-21):** det-v3 is trained and is the
  recommended checkpoint: ink left after the app's erase step 0.87 % (det-v2
  1.06 %, CTD 0.83 %), art erased 3,569 px/page (CTD 3,554). Checkpoints in
  `~/datasets/manga109-detector/runs/det-v3/`; gallery (local only)
  `runs/det-v3/gallery/index.html`. The det-v3 pod's `/workspace` holds a backup (code, checkpoints, logs and, by the
  user's request, Manga109 train/val + hints, which the user will remove).
  The older det-v2 pod may still hold data; the user was
  asked to terminate it.

- **Where we are:** roadmap steps 0–7 are done. The full upstream model
  chain is wired:
  - CTD finds the text (step 3).
  - Its pixel mask picks exactly the ink to erase (step 4).
  - The anime-manga **big-LaMa** redraws the art underneath (step 5).
  - Translation sends **one call per page** (JSON), with an optional page
    review pass: on for Claude/OpenAI, off for local models (step 6,
    2026-12-14, D6). That's 1–2 calls per page instead of 5–9 per bubble.
  - Glossary suggestions can be reviewed: a banner after each job and a
    Series Glossary window in Settings (step 7, 2026-12-15, D7).

  OpenCV stays as the fallback for both detection and text removal.
  Typesetting fonts were fixed on 2026-12-15 (D8): Chinese rendered as
  boxes and English looked bold. Both are fixed and verified live.
- **Next step:** the Windows package and the GitHub release (step 9); publishing needs the
  user's OK. Step 6 was checked against **live Claude** on 2026-12-15:
  JSON is reliable (see "Live-model check" below). The two bugs to fix
  before packaging are done (2026-12-26). PyInstaller builds only for the system
  it runs on: WSL gives a Linux package; Windows needs a Windows Python (none
  found on this PC) or a GitHub Actions build. Ollama/Sakura is still untested live (not installed
  on the dev box).
- **Small wins:** cache the LaMa model across
  jobs; download progress bar/cancel. See "Remaining work" for the full
  follow-up lists.
- **Custom models (D9, D10):** the **text detector's data is ready**
  (steps 1–3 done 2026-12-19, see `docs/features/detector-training-data.md`):
  - full Manga109 export in `~/datasets/manga109-detector`, 96% of boxes
    with an auto mask;
  - the synthetic page maker and its 13 OFL fonts;
  - a 200-page test set, all 200 `approved`. The user accepted it as it is
    on 2026-12-20 and moved on to training. Known flaws (broad paint,
    leftover tone) are listed under D10 "Open"; settle them before the
    CTD comparison.
  - Still in approved pages, left as they are by the user's choice: broad
    paint over whole text areas on 5 pages, and painted text that has no
    Manga109 box on 15 pages. Decide before scoring: shrink the paint to
    the ink, or mark unboxed text `IGNORE`.

  **Step 4 (model + training code) is done** and QA-passed
  (`docs/features/detector-training.md`). The first full run `det-v1`
  (30 epochs, ~2 h on the RunPod B300) **finished 2026-12-20**: best =
  epoch 23, val score 0.8461 (box F1 0.957, mask F1 0.735). `best.pt`,
  `metrics.jsonl` and `config.json` are in
  `~/datasets/manga109-detector/runs/det-v1/` (sha256 checked; never
  commit). The pod was left as is (data, `last.pt`, venv) by the user's
  choice; it has no persistent volume.
  **Mask check done (2026-12-20, see session log):** the weak mask score
  is mostly strict grading and label noise, not the model: 1-px-tolerant
  mask F1 is 0.947 on val (strict 0.735), and the app grows the mask by
  6–8 px before erasing anyway. Real gaps are small: whole text blocks
  with no mask (big display titles, thin handwritten notes, decorated
  letters). **CTD on full val done (2026-12-20):** ours wins boxes (F1
  0.954 vs 0.824) and erases half as much art; CTD leaves less ink behind
  (0.8 % vs 1.8 %, ours' misses sit on ~5 % of pages: big titles).
  **det-v2 code done and QA-passed (2026-12-20):** the user asked to focus
  on missed text; the full set of fixes is in (D10 "det-v2", see
  `docs/features/detector-training.md`). **det-v2 run done (2026-12-20)**, see the session log; **next: check it on
  the gallery pages and decide det-v1 vs det-v2.** Former next step: the det-v2 run on a new
  pod: upload code, train/val, `det-v1/best.pt` and
  `~/datasets/manga109-detector/hints-det-v1.jsonl`, then follow
  `training/README.md` ("Fine-tune for missed text"). Then compare det-v2
  with det-v1 and CTD (block recall, leftover ink, false alarms, gallery
  pages incl. `PrismHeart__088_L`). After that: the CTD comparison on the test pages and step 2 (score checkpoints by
  edge-tolerant mask + erase recall), after the user settles the test-set
  flaws (D10 "Open"), which now visibly distort test mask scores. Ask before deleting the Manga109 data on the pod. Still open: how users get the weights (deferred).
- **Open question for the user:** commercial use later? (Manga109 terms).

## Status summary

- **Scope (since 2026-12-09):** **Japanese manga only** → English or Chinese
  (Simplified). Korean/manhwa support and the custom model-training track
  (Track B) were removed at the user's request; the app runs on upstream
  pre-trained models only. `PLAN.md` still describes the old scope — see
  "PLAN.md drift" below.
- **App** (`image_translator/` at the repo root): **implemented and tested**.
  The full pipeline (detect → crop → ocr → translate → [review] → restore →
  typeset → export) runs end-to-end. Verified on `samples/ja/` with real
  MangaOCR (CUDA) and, earlier, with a live Claude key (before step 6).
  Detection uses the real **CTD** model (since 2026-12-13). If CTD is
  unavailable the pipeline falls back to the OpenCV detector. Restoration
  erases only CTD's pixel text mask inside translated regions and redraws it
  with big-LaMa (both since 2026-12-14). Translation is page-level (one
  JSON call per page + optional review, since 2026-12-14). The glossary
  has a review window and banner (since 2026-12-15). **474 tests pass**
  (unit + integration + e2e), `ruff` clean.
- **Archived, then deleted:** training code, datasets, checkpoints,
  training tests/docs, Korean samples/fixtures, the KO grammar skill, and the
  old training virtualenv were moved to `../image-translator-archive/`,
  which was then deleted on 2026-12-09 (23 GB / ~215k files in OneDrive were hanging Windows Explorer). They are no longer available locally.
- **Sample pages**: `samples/ja/` (gitignored; tests skip if absent).
- **Process setup**: `.claude/rules/`, `.claude/skills/`, root `CLAUDE.md`.
- **`docs/`**: this file, `docs/DECISIONS.md` (decision log: scope,
  training, licensing), `docs/reference/` (per-package API docs) and
  `docs/features/` (per pipeline-stage/feature docs).

## What's implemented (per `PLAN.md` Implementation phases)

| Phase | Deliverable | Status |
|-------|-------------|--------|
| 1 — Skeleton | PySide6 shell, fixed JA source + target picker, registry-driven Settings, keyring | **Done** |
| 2 — Detect + crop + OCR | Cropper + furigana strip; MangaOCR wired; CTD wired (`cv2.dnn`, first-run download); OpenCV weightless detector as fallback | **Done** (2026-12-13) |
| 3 — Translate | TranslationOrchestrator (one JSON call per page + optional page review + 1 retry + flag; D6), bundled skills, ChromaDB RAG with confidence gates, providers (Sakura/Ollama/transformers/Claude/OpenAI) | **Done** (live calls need a configured provider/key) |
| 4 — Review UI | ReviewPanel (editable OCR/translation, per-region SFX toggle, confidence/flag surfacing), canvas overlays, resumable review pause, glossary banner + Series Glossary window (D7) | **Done** |
| 5 — Restoration + typeset | Resumable restore→typeset→export; pixel-mask erase; big-LaMa (anime-manga) restorer with OpenCV inpaint fallback; logic typeset (style analysis, H/V layout, render) | **Done** (2026-12-14) |
| 6 — Polish | Compute backends (CPU/CUDA/ROCm + quiet probe), graceful model fallback, config persistence + legacy-config migration, export | **Mostly done** — Linux package built; Windows not |
| B — Fine-tuning | `training/detection/` data tools (export, auto masks, synthetic pages, test set + review tool), detector network + training/scoring/ONNX export | **In progress** (D10): data ready 2026-12-19; training code done 2026-12-20, first full run on RunPod |

## Roadmap

Agreed order of remaining work (2026-12-09). Each code step goes through
build-and-test → independent QA → docs.

| # | Step | Status |
|---|------|--------|
| 0 | Housekeeping: `git init`, fresh venv, update `PLAN.md` | **Done** (user) |
| 1 | Licensing decision | **Done**: stay MIT, GPL-safe integrations only (`docs/DECISIONS.md` D3) |
| 2 | Model spike: download CTD ONNX + anime-manga big-LaMa, verify licenses/URLs/checksums, compare vs OpenCV on `samples/ja/` | **Done** (2026-12-11): GO on both, see `docs/spikes/2026-12-11-model-spike.md` |
| 3 | Wire CTD via `cv2.dnn` + own post-processing; first-run weight download; `THIRD_PARTY_MODELS.md` | **Done** (2026-12-13) |
| 4 | Feed CTD's pixel text mask into restoration (instead of filled boxes) | **Done** (2026-12-14) |
| 5 | Wire anime-manga big-LaMa restorer (OpenCV inpaint stays as fallback) | **Done** (2026-12-14) |
| 6 | Page-level translation (one call per page, JSON out; optional single QA pass) | **Done** (2026-12-14, D6) |
| 7 | Glossary UI: Settings → Series Glossary panel + "N pending entries" banner | **Done** (2026-12-15, D7) |
| 8 | Optional: Nano Banana cloud restorer / SFX redraw provider | Optional |
| 9 | PyInstaller packaging + GitHub release | **Linux package done** (2026-12-26); Windows package and publishing open |

## Remaining work / open questions

- **Review editor and window (found 2027-01-02, not fixed):**
  - Closing the window while a step runs longer than 2 s aborts the app ("QThread: Destroyed
    while thread is still running"): `closeEvent` waits only 2 s.
  - "Treat as SFX" set during the review doesn't change the page.
  - Opening images again during the pause empties the panel; that review can't be reopened.
  - Two pages with the same file name export to the same file.
- **Found while running the suite on a fresh pod (2026-12-21), not fixed:**
  - **chromadb 1.5.x** breaks the glossary/RAG tests: our test embedding
    function lacks `embed_query`. A fresh install today pulls 1.5.9; the
    dev box has 1.0.13 (pinned on the pod for the run). Check the app's
    own embedding function and either support the new API or cap the
    version in `pyproject.toml`.
  - **PyTorch 2.16 has no `torch.jit.load`**: the big-LaMa restorer
    (`providers/restoration.py:182`, TorchScript) can't load on it;
    `test_file_that_is_not_torchscript_is_model_load_error` fails. The dev
    box has torch 2.12. Needs a loader for new torch or a version cap.
  - **OpenCV 5.x** is untested; `pyproject.toml` allows it
    (`opencv-python-headless>=4.8`). The pod setup now caps it below 5.
  - **Local full suite runs out of memory** on this 7.6 GB WSL box:
    `tests/integration/test_training_detector_train.py` grows to ~5.4 GB
    before the det-v3 test (which adds ~3 GB). The full suite was run on
    the pod (495 passed, 1 failed = the torch 2.16 item above, 8 skipped:
    weights/samples absent).

- **From the live-model check (2026-12-15, Claude Sonnet 4.6):**
  - ~~Low-confidence bubbles aren't flagged when review is on~~ (fixed
    2026-12-26, D6).
  - **Review ping-pong:** the retry adopts the reviewer's `suggested_fix`
    word for word, and the re-review then flags that same text. The bubble
    ends up flagged anyway. Harmless, but it's an extra call and an
    unnecessary flag.
  - **Typesetting:** ~~multi-line captions with `\n` overlap~~ (fixed
    2026-12-15: `\n` starts a new layout line). Still open:
    - ~~Line-height overflow~~ (fixed 2026-12-26).
    - **Split narration.** A tall vertical narration line split into 3 CTD
      boxes renders partly untranslated and partly as an unreadable thin
      strip (sample 102).
  - **Fonts follow-ups (from the D8 QA, optional):**
    - The font is chosen for language coverage only. PLAN's style "auto_match"
      (weight, italic) isn't built.
    - A font installed while the app runs is only found after a restart,
      because lookups are cached.
    - If no preferred CJK font exists, the fallback scan of every installed
      font can take a few seconds once per run on a Linux box with many
      fonts.
  - **Quality notes:** drunk-speak `ぽしゃけ` (= お酒) mistranslated as
    "salmon"/"鱼" and missed by the review; `遊くん` → `小遥` in ZH (should be
    遊). OCR noise like `主然` (for 全然) is handled sensibly.
  - Ollama/Sakura (local path, review off) still not checked live.

- **Glossary follow-ups** (from step 7 QA, optional):
  - The banner counts entries *first* queued by this job. A suggestion an
    earlier job already queued doesn't count, even if this job proposed it
    again.
  - Opening a series for the first time builds its workspace on the GUI
    thread; with e5 embeddings that can freeze the window for a few seconds
    (and may download the model regardless of `allow_model_downloads`).
  - Opening the window, or switching series, creates that series' folder
    (it then shows in the series list).
  - Merging duplicates on approve keeps only the first entry's aliases.
  - Rejected suggestions aren't remembered, so they can be queued again by
    later pages.
  - Alias/nickname linking and per-series honorific rules (`PLAN.md`) are
    not built (out of scope by D7).

- **Page-translation follow-ups** (from step 6 QA, optional):
  - Not yet run against a live model. Check JSON reliability on
    Ollama/Sakura (how often the batch split/plain fallback kicks in) and
    whether page context improves quality, on `samples/ja/`.
  - The review's confidence is page-wide: on a failing page, bubbles that
    passed also get the low confidence (not flagged). Ask for per-bubble
    confidence if this matters.
  - A `pass: false` review whose issues have no valid `region_id` flags
    nothing (the page passes silently).
  - If the retry succeeds but the re-review call fails, the new text keeps
    the old issue reasons (still flagged; errs on the safe side).
  - With review off (local default) there is no QA retry at all; only low
    self-confidence (< 0.5) or empty output flags a bubble.
  - Glossary candidates now carry the translator's self-reported confidence
    (formerly a separate extraction call), so auto-writes (≥ 0.85) depend on
    how calibrated the model is.

- **LaMa follow-ups** (from step 5 QA, optional):
  - ~~CPU speed~~ (done 2027-01-02: plain bubbles are painted over).
  - Page numbers can be partly erased (`samples/ja/101.png`, `110.png`).
  - A dark title badge (`samples/ja/102.png`, "score39 試行錯誤") comes out
    as a dark bar (seen in the spike too).
  - The model is reloaded and its 206 MB file re-hashed for every job; cache
    it across jobs. No CPU retry after a CUDA out-of-memory error (the rest
    of the job uses OpenCV).
  - `torch.jit.load` is deprecated in torch 2.12 and `pyproject.toml` has no
    upper bound on torch, so a future release could break loading. Track it
    or pin an upper bound.
  - When a large crop is scaled down, thin mask pixels can drop out of the
    model's mask (low risk with the 8 px growth).
  - IOPaint (the weights host) is archived; if the file disappears, convert
    the Hugging Face checkpoint.
- **CTD follow-ups** (from step 3 QA, optional):
  - Downloads show one "Downloading…" status line; there is no progress bar
    and no cancel. `ensure_weights` already takes a `progress` callback.
  - The `detect` extra in `pyproject.toml` still lists torch/torchvision,
    which CTD no longer needs. Remove it or repurpose it.
  - CTD tags every block `DIALOGUE` (no SFX class) and produces no furigana
    sub-regions. Check on real pages whether furigana gets OCR'd.
  - CTD runs on CPU only (~1.5 s/page; pip OpenCV has no CUDA backend).
- **Pixel-mask follow-ups** (from step 4 QA, optional):
  - `seg_to_page_mask` assumes the `seg` resolution equals the letterbox size
    (true for CTD at 1024). Derive the crop from `seg.shape` if that ever
    changes.
  - One full-page `uint8` mask is kept per page: ~1.8 MB for the samples,
    up to ~24 MB for a 4000×6000 scan (×10 pages). Store per-region crops
    or bit-pack if memory becomes an issue.
  - Known gap (pre-existing): the review editor's SFX toggle only updates
    `page.regions`, not `page.translated`, so after translation it changes
    the canvas only, not what is erased or typeset.
- **Detector improvement plan (D10, planned 2026-12-20; step 1 mask check
  done 2026-12-20, CTD comparison/erase test not yet).**
  Run `det-v1` levelled off: from epoch 9 validation scores stayed at
  0.834–0.846 and in the low-LR end at 0.845–0.846 (box F1 ~0.956, mask F1
  ~0.735); best = epoch 23 (0.8461). Measure first, then retrain only where
  the numbers point.
  1. **Find what is wrong (local, no GPU).** Use `best.pt` from
     `~/datasets/manga109-detector/runs/det-v1/`.
     - Score our model **and CTD** on the 200 approved test pages: box
       P/R/F1 with matching that tolerates merged/split blocks, mask score
       plus a **1-px edge-tolerant** mask score (strokes are 2–4 px, so a
       1-px edge shift cuts the strict score a lot; val masks are imperfect
       auto masks). Settle the test-set mask flaws (D10 "Open") before
       trusting mask numbers; box numbers are unaffected.
     - **Is the mask really weak, or graded too strictly?** By epoch 23 box
       F1 is 0.957 but mask F1 stays ~0.73 and holds the score back. Mask
       precision (~0.70) and recall (~0.76) are off by similar amounts,
       which hints at a thin band of edge disagreement, not missed letters.
       Check: 1-px and 2-px edge-tolerant mask F1 on val and on the test
       pages, and where wrong pixels lie (near strokes vs far away). High
       tolerant score + clean erase → change checkpoint scoring only; else
       do the mask fine-tunes in step 3.
     - **Erase test:** our mask vs CTD's through the app's restore step on a
       few pages; look for leftover ink.
     - **Error review:** sort misses (tiny text? text on art?) and false
       alarms (SFX? art lines? page numbers?).
     - Side-by-side pictures on `samples/ja/` (modern pages never seen).
       Local only, never committed.
  2. **Free wins (no retraining):** tune the score threshold (0.3) and NMS
     IoU (0.5) on val; choose `best.pt` by box F1 + edge-tolerant mask score
     instead of the strict pixel score.
  3. **Short fine-tunes from det-v1** (~8–12 epochs, lower LR, ~25–35 min
     each with the batched loss). `train --init-from <ckpt>` exists since
     2026-12-20 (weights only, fresh optimiser/schedule); the first such
     fine-tune is det-v2 (missed text, see "Start here"). Pick by what step 1 shows:
     - mask misses edges / leaves ink → weight mask loss toward synthetic
       pages (exact masks) over auto masks; a recall-leaning mask loss
       (e.g. Tversky), since erasing cares more about missed ink;
     - thin/small text missed → train and infer at long side 1280–1536;
     - false alarms on SFX/art → hard-example sampling, text-free art pages;
     - weak on modern pages → scan-like noise (screentone, JPEG, resolution),
       more synthetic fonts;
     - always: weight averaging (EMA).
  4. **Bigger changes only if gaps remain:** larger backbone (ResNet-50),
     finer mask head. Never train on the hand-checked test pages (they keep
     the CTD comparison fair).
  - **Practical:** the pod has no persistent volume. Stopping it loses
    the 14 GB of data (re-upload ~30 min; synthetic regenerates in ~3 min).
    For cheaper runs: batch 64 and `torch.compile` on top of the batched
    loss. Next run can be ~12–15 epochs (det-v1 plateaued by ~epoch 9–12).
  - **Then:** a `cv2.dnn` detector provider in the app, CTD kept as
    fallback, only if it matches or beats CTD (D10 promotion rule).
- **Open:** commercial use later? (Manga109 training-data terms restrict
  commercial use; noted in `THIRD_PARTY_MODELS.md`.)
- **OCR:** Inksight OCR falls back to MangaOCR; if both are missing, jobs fail with a clear
  `PipelineError`. Hand-edited settings with `null` in `version` or `models` fail to load
  (found by QA, left as is).
- **Translation provider `auto`** now picks by target language: Sakura for ZH,
  Ollama (Qwen 2.5 default) for EN. Previously Sakura (JA→ZH only) was chosen
  for EN jobs too.
- **Windows package and GitHub release** (Phase 6) not done; the Linux package is.
- **Embeddings**: `multilingual-e5-small` when `sentence-transformers` is
  installed; otherwise a deterministic offline hash embedding (weaker).

### PLAN.md drift

`PLAN.md` is read-only for agents; the user should update it. As of
2026-12-09 these parts no longer match the code (QA-verified list):

- **Scope:** manga + manhwa, Korean as a source language, KR vertical layout,
  KO sample coverage, "KO/JA → ZH and EN" (Executive summary, Confirmed
  requirements, Sample coverage, MVP scope). Now Japanese only.
- **Content-type toggle** and per-content-type profiles ("Content type
  routing", "Default profiles", Settings, Implementation phases). Removed; the
  source is fixed to JA.
- **Track B** ("deferred" fine-tuning, targets, eval gates, training data,
  `training/README.md`, MMOCR/BERT OCR pools, `ModelTrack` CUSTOM badge in
  "Model manager UX"). Dropped and archived.
- **Model registry alternates:** Paddle det / CRAFT detectors, Paddle det as
  the detection fallback, PaddleOCR JA/KO, MIT 48px/CTC, the "OCR — Manhwa"
  row, and Paddle KO params. Removed; the detection/restoration fallback is
  OpenCV. OCR is our own Inksight OCR by default, then MangaOCR (D13).
- **Translation:** Qwen as the KO translator and `translator_ja`/
  `translator_ko` keys. Now `auto` picks Sakura for ZH and Ollama for EN.
- **Skills / RAG wording:** `grammar/ko.md` and JA/KO workspace wording.
- **Track B detector (D10, 2026-12-19):**
  - PLAN.md names CRAFT, TextSnake and DBNet. Instead, the plan is a model
    written from scratch: a ResNet-34-class backbone, a feature pyramid, an
    anchor-free box head and a U-Net mask head.
  - PLAN.md's promotion bar is "IoU ≥ 0.75". The new rule is "match or beat
    CTD on the same held-out pages": box F1, mask quality, OCR error, speed.
  - PLAN.md's training data lists COO and MangaSeg. Neither is used: the
    detector is dialogue-only, and masks come from auto masks, synthetic
    pages and the hand-checked test set.
  - PLAN.md says "Manga109-s / v2026". The full academic-only v2026
    release is used.
  - PLAN.md's "phase0 CLI" doesn't exist. The CLI is
    `python -m training.detection`.
- **`CLAUDE.md` is stale too (not PLAN.md):** it still says "No custom model
  training: use upstream pre-trained models only" and that training was
  archived, which conflicts with D9/D10. The user should update it.
- **Detector choices (2026-12-26):** PLAN.md's model registry does not list our
  own `det_v4` ("Inksight 4").
- **Repository structure:** the `model-fine-tune/` layout is flattened to the
  repo root; samples live in `samples/ja/`.
- **Detection (CTD, 2026-12-13):** PLAN.md names `comictextdetector.pt`; the
  app uses the `comictextdetector.pt.onnx` export from the same release (D3).
  PLAN.md's CTD params (`confidence_threshold: 0.4`, `box_threshold: 0.7`,
  `unclip_ratio: 2.3`, `merge_horizontal_lines: false`, `device: auto`) are
  replaced by `confidence_threshold 0.2` (spike recommendation),
  `nms_threshold 0.35` and `input_size 1024`; `device` has no effect (CTD runs
  on CPU via `cv2.dnn`). The other params belong to the line-map output,
  which isn't used.
- **Restoration (2026-12-14):** the app erases only regions with a non-blank
  translation (the set the typesetter draws), using CTD's pixel mask clipped
  to each box. PLAN.md states neither rule. New CTD parameter
  `mask_threshold: 0.3` is not in PLAN.md.
- **Restorer (2026-12-14, D5):** the default is `lama_manga` (anime-manga
  big-LaMa), not PLAN.md's `lama_mpe`. `lama_mpe`, `aot` and `lama_large`
  were removed, and saved configs selecting them load as `lama_manga`.
  `mask_dilate_px: 8` and `mask_blur_px: 3` match PLAN.md. `inpaint_size` is
  **1024**, not 512: 512 visibly blurred the scaled crops. `crop_margin_px:
  64` is new.
- **Settings:** new `allow_model_downloads` ("Download models on first use",
  default on) is not in PLAN.md's Settings table.
- (Pre-existing) the default Claude model id is pinned as
  `claude-sonnet-4-6` in `image_translator/config.py`; PLAN.md only says
  "Sonnet default".

- **Translation (2026-12-14, D6):** PLAN.md's "Workflow (per page)" steps
  3–5 (three sequential QA subagents: context → grammar → naturalness),
  "QA order: Sequential" and "Provider notes: all providers run the full
  subagent chain … ~4–5× token cost" are replaced by **one optional combined
  page review** (`providers.page_review`: `auto` = on for Claude/OpenAI, off
  for local; new setting not in PLAN.md's Settings table). Glossary
  candidates come from the translate reply, not a separate pass. Claude's
  `max_tokens` is 4096 (was 1024).

- **Glossary review UI (2026-12-15, D7):** *Settings → Series Glossary* is
  a separate window opened from a Settings button (and from the banner), not
  a Settings tab. The banner offers *Approve all new* / *Review…*, not
  per-entry approve/reject, and *Review…* shows the whole series queue.
  Approving a clash replaces the canonical entry; PLAN.md's "never
  auto-overwrite" still holds for automatic writes only.

- **Typesetting fonts (2026-12-15, D8):** PLAN.md's "score against bundled
  font library" isn't how fonts are chosen. No fonts are bundled. The app
  uses an installed font that covers the target language, with
  `resources/fonts/` as an optional override, and doesn't match fonts by
  style. "Render — with stroke/outline if detected" has also changed: the
  halo is drawn only when the restored background would make the text hard
  to read, and always in a contrasting colour.

### Environment note (this dev box)

- PySide6 needs system GL libraries (`libEGL.so.1`, etc.) not installed
  system-wide here; they were fetched as user-local `.deb` extracts and put on
  `LD_LIBRARY_PATH` to run the Qt/e2e tests. CI / packaging should install
  `libegl1 libgl1 libxkbcommon0` (and friends) the normal way.
- The old `model-fine-tune/.venv` was a training environment without PySide6;
  it was removed. Create a fresh venv with `pip install -e .[app-all,dev]`.

## Session log

Entries before 2026-12-09 describe the earlier manga + manhwa scope and the
Track B training work. Paths under `model-fine-tune/training/` referenced in
them were moved to `../image-translator-archive/training/`, which has since been deleted.

### 2027-01-02 — Uncertain readings flagged; faster text removal (D13, D5)

- Readings below 90 % confidence are flagged. The review now shows every page with its flags and
  reasons. Older bugs fixed: only page 1 could be reviewed, the SFX box changed every page, a
  click could open another text, a paused job could go on after a new start.
- Text on flat colours is painted over without LaMa.
- QA passed: 453 tests, none failed or skipped (the heavy detector-training tests were not run).
  Left for later: the "Downloading the LaMa inpainting model" message can show although a job
  ends up not needing it; very soft gradients may be filled flat (none on the samples).

### 2027-01-01 — Inksight OCR in the app (D13)

- Exported to one ONNX file (111 MB) that gives the same readings as PyTorch; provider,
  registry, default, fallback to MangaOCR, Settings, self-check, release recipe, `LICENSE`.
- Older settings with MangaOCR switch to the new default once.
- QA passed: 592 tests, none failed or skipped. Not run: the heavy detector-training tests (that
  code didn't change; they run on a pod). Linux package rebuilt with both models. Two optional findings fixed and re-checked.

### 2027-01-01 — Full OCR run beats MangaOCR (D13)

- B300 pod (36 CPU threads, torch 2.16): 3 million blocks drawn in 12.5 minutes, batch sizes
  measured, batch 512 and learning rate 8e-4 agreed with the user, 40,000 steps in 1 h 34 min.
- Character errors, ours against MangaOCR: test pages 1.99 / 3.59 %, hard text 11.4 / 26.6 %,
  validation 1.03 / 2.62 %. No code changed; the 124 OCR training tests passed on the pod.
- The user made our model the default over MangaOCR. Only recorded so far; the app's code
  still uses MangaOCR.

### 2026-12-31 — OCR fixes, B300 batches, hard text scored (D13)

- The user checked the hard-text answers (241 of 243 cards; one left out; card 8 corrected
  but not ticked, used as corrected). Scored on the RTX 4090 pod (user's choice; the
  hard-set pages were deleted from it afterwards): MangaOCR 26.6 %, trial 1 25.7 %.
  Results: `../image-translator-runs/ocr-hard-text/scores.json` (local only).
- Fixes before the full run (`training/ocr/model/`, `train/loop.py`, `synthetic/`): zeroes
  outside each block inside the ResNet (changed features by up to 0.21 before, 0.0007
  after), columns counted from the right, white padding, `INPUT_VERSION = 2`,
  `PAGE_EDGE`, `_FAULTY` arrows, `DRAWING_VERSION = 2`.
- B300 (user): `balanced_batches`, bytes to the GPU, scores for real letters only, fused
  AdamW, `Trainer`, `benchmark` command, power and memory per log line.
- Drawing workers are spawned, not forked: the full suite hung twice in a pack test.
- Tests on the RTX 4090 pod: 848 unit passed, 1 failed; 137 integration/e2e passed, 15
  skipped (no weights or samples); 24 detector-training passed. The failure,
  `test_training_backbones_benchmark.py::test_the_speed_settings_learn_the_same_thing`,
  fails on the previous commit too with the torch 2.15 a fresh install gets: not fixed.
- QA passed; its test gap (norms that let zero through) was closed. Left open from QA:
  `GpuMonitor` reads the first visible GPU even with `--device cuda:1`; no test for the
  fork hang.

### 2026-12-30 — OCR network and trial 1; library versions limited (D13)

- torch kept below 2.16 and chromadb below 1.1 (user's go-ahead).
- `training/ocr/model/`, `training/ocr/train/`, `crops` and `train` commands. MangaOCR read
  the validation books (2.62 % errors) and their labels were cleaned the same way.
- On the RTX 3060: batch 32 crashed the WSL GPU driver once; batch 24 runs at about 170
  blocks/s. Trial 1 started.
- Independent QA, two rounds: the resume test checked nothing and resuming wasn't exact
  (fixed); batches padded less. Open, for before the full run: padding leaking into readings,
  column order. Trial 1 finished: 3.64 % against MangaOCR's 2.62 %. Tests: 19 training test files, 523 passed in round 1; the changed files pass.

### 2026-12-29 — Drawn text blocks for OCR training (D13)

- User approved Aozora Bunko and Tatoeba as text sources; Wikipedia and CC-100 not used.
- `training/ocr/synthetic/` (new) with the `corpus` and `draw` commands. 100,000 blocks drawn;
  all 3,512 characters occur.
- Independent QA took three rounds. It found wrong labels the unit tests had missed: stray text
  in the art behind the letters, `ー` and `―` lying sideways and arrows turned in columns. All
  fixed and tested. About 2 % of art pieces still hold a little text (accepted).
- Tests: all 18 `test_training_*.py` files, 505 passed. The app's own suite was not run:
  nothing under `image_translator/` changed and no pod was up (D13).

### 2026-12-29 — OCR training labels cleaned (D13)

- User decided: train our own OCR from scratch, compare only with MangaOCR.
- `training/ocr/` (new): `read` and `clean`. MangaOCR read all 126,696 training blocks and
  strongly disagreed with 1.5 %; most of those labels are right, so they stay, marked hard.
- 257 suspicious blocks checked by the agent on the page images: 67 corrected, 52 dropped.
- Tests on an RTX 4090 pod (user's choice): 937 passed, 13 skipped (no weights or samples
  there). Independent QA found two bugs (stale scores on corrected labels, resuming after a
  cut inside a character); both fixed.
- CLAUDE.md now allows training our own detector and OCR, and lists the next steps (user).

### 2026-12-27 — B300 setup measured, both backbones trained (D10)

- Pod data restored from the `/workspace` backup (checksums OK); det-v3 hints and
  fonts uploaded; synthetic pages rebuilt.
- Compared PyTorch builds, batch sizes 32-128 and side-by-side training. Result
  and the settings to reuse: `training/README.md`, "Tested B300 setup". Raw numbers,
  pod scripts and package versions:
  `../image-translator-runs/backbones-2026-12-27/`.
- Both models trained with batch 64, one after the other (43 and 68 min), no
  errors. Compared with Inksight 4 and CTD; two galleries made for the user, who
  keeps Inksight 4 and archives both new models.
- The hard-case and sample pages went to the pod for the gallery (user's request)
  and were deleted from it afterwards, with the Manga109 pages on its own disk. The
  Manga109 backup in `/workspace` is still there.
- Docs only, no code change.

### 2026-12-26 — Selectable backbone, faster steps, speed benchmark (D10)

- `--backbone`, `--compile`, `--fused` and the `benchmark` command. The box targets
  are now pinned, and the CPU no longer waits for the loss on every step.
- Training stops on a NaN gradient too, and refuses to resume another network.
- QA round 1 failed the benchmark only: power included idle time, pages read
  ahead counted as speed, weak tests. Round 2 passed: 901 passed, 0 failed,
  0 skipped. Default ResNet-34 training is bit-identical to the old code.
- Not tested: the B300, batches of 32-128, `--compile` side by side on a GPU, a
  real GPU out-of-memory error.

### 2026-12-26 — Linux release package (step 9)

- New `release/` (build script, recipe, notices) and `--self-check`. The app uses
  weights shipped with it. Chroma's usage reporting is off.
- QA failed it three times, on licences and one test: GPL-only `libjbig`, then missing
  notices for code inside Python, then for libdrm and Rust code. All compiled libraries
  with a source package were then compared with their sources, which also found
  SciPy, NumPy, scikit-learn and hnswlib parts.
- Passed on the fourth round: 868 tests, 0 failed, 0 skipped.

### 2026-12-26 — Pre-packaging bugs and squares fixed

- **Typesetting:** lines were measured shorter than they were drawn. QA's 1,400
  random boxes: 365 had text past an edge before, 0 now (boxes too small
  for the smallest font size left out).
- **Flags:** low self-confidence now flags with review on too (D6).
- **Squares:** Qt had no Japanese or Chinese font in WSL. New `ui/fonts.py` loads
  the font the typesetter finds. The 📖 in the glossary banner was also a square,
  and is gone.
- Independent QA passed.

### 2026-12-26 — LICENSE file added (D12)

- The repo said MIT but had no `LICENSE` file. Added: MIT for code and docs,
  CC BY-NC 4.0 for the Inksight weights. No code changed.

### 2026-12-26 — Inksight 4 in the app (D10)

- New `DetV4Detector`; page decoding moved to `providers/text_net.py`, shared
  with training. On 36 test pages it matches the scored predictions exactly,
  minus the dropped empty boxes.
- Fallback order for it: CTD, then OpenCV. The Detector list shows names (the
  user chose "Inksight 4" and "Basic"); saved settings keep the ids.
- QA passed twice (803 tests, 0 failed, 0 skipped). Its findings were fixed: a
  crash on one-pixel-wide images and tests that could not fail.
- Left as is: the OCR and Restorer lists still show ids.

### 2026-12-26 — Empty-box fix checked, test gallery (D10)

- Dropping round 6's boxes with no marked letters works on the validation pages
  (numbers: `docs/features/detector-training.md`, "Test-set results").
- Gallery of round 6 and CTD on the 200 test pages, with and without the fix.
  No code in the repo changed.

### 2026-12-25 — det-v4 round 6 vs CTD on the test set (D10)

- The user asked for the comparison and accepted the scoring rules for the
  flawed pages. Results and rules: `docs/features/detector-training.md`,
  "Test-set results". No code in the repo changed.
- Round 6 exported to ONNX; `cv2.dnn` matches PyTorch (max difference 0.002).

### 2026-12-25 — Training evaluation fixed (D10)

- The user confirmed det-v4 round 6 and asked to fix the training evaluation.
- Found: `score_v2` ranked det-v4's six saved rounds in the reverse order of the
  hard-case set, and the 300-page sample never reached the last val book
  (`UltraEleven`), so every run before this was validated without it.
- New `evaluate/validation.py`, `evaluate/pool.py`, `validate` command, split
  `val-hard`, `--hints` for `erase-check`; `rounds/` keeps every round. Local data:
  `hints-det-v3-val.jsonl` and `synthetic/val` (600 pages) in the dataset folder.
- First QA round failed on two test gaps (hard pages and hints could be
  disconnected unnoticed); fixed, second round passed: **771 tests**, 0 failed.
- Optional, open: `setup.sh` checks `VAL_HINTS` only after the training pages
  are made. Scoring CTD needs 1.1-1.5 GB per worker: at most 2 on this box.

### 2026-12-25 — Checkpoints and galleries moved

- Moved at the user's request from `~/datasets/manga109-detector/` to
  `../image-translator-runs/`, each run's config, metrics and training log
  with its checkpoints. 6,093 files, sha256 checked before the originals were
  removed. Docs only, no code change. Older entries keep the old paths.
- New rule from the user, in `CLAUDE.md` and D11: all byproducts go there.

### 2026-12-23 — det-v4 trained (D10)

- 10 rounds on the pod, 30 minutes. Table: `docs/features/detector-training.md`,
  "det-v4 results". Recommended: round 6, not `best.pt` (round 2).
- Gallery made on the pod with the hard-case and sample pages (user's OK; those
  copies were deleted from the pod afterwards).
- Backup on `/workspace/image-translator-backup/2026-12-23-det-v4/` (user's
  request): rounds 2, 6-10, code, logs, scores; no manga pages.
- **Open, app bug found on the way:** PyTorch 2.16 has no public
  `torch.jit.load`, which `LaMaMangaRestorer` calls, so the eraser fails there;
  `pyproject.toml` allows it (`torch>=2.0`). Not fixed yet.
- `train` now keeps every round's checkpoint (done 2026-12-25).

### 2026-12-23 — det-v4 recipe ready to train (D10)

- Measured what det-v3 misses: big letters fail by size, not by crop, and
  clear printed text is missed because Manga109 leaves it unlabelled. Numbers and
  the recipe: `docs/features/detector-training-data.md`.
- New: `dataset/ends.py`, `synthetic/paper.py`, `synthetic/recipes.py`,
  `place_paragraph`, `--recipe`, `--skip-unlabelled-ends`, `PRESET=det-v4`.
- A tiny local trial run works end to end.
- First QA round: 728 tests passed, but two gaps in the tests; closed
  (`8f56454`). Second round passed (736 tests collected; the 372 training unit
  tests rerun; no Python source changed since the full run).

### 2026-12-22 — Hard-set blobs trimmed; det-v4 title letters (D10)

- The user agreed to both. **Trim:** 28 brush blobs on 8 hard-set pages (25
  found before, 3 fainter ones beside them) lost the paint on blank paper,
  12,234 px in all; the letters keep theirs. White or outlined letters and circled
  numbers that look alike were left alone. Backup:
  `hardset-backup-2026-12-22-before-trim/`; pictures (local only):
  `trim-before-after/index.html`, both in `~/datasets/manga109-detector/`.
- Re-scored: text left det-v3 25.62 → 25.64 %, CTD 32.08 → 32.15 %; box
  scores unchanged. Conclusions stand.
- **Title letters:** new `synthetic/title_styles.py` with `double_rim`,
  `split`, `gradient` and `shadow`; just over a quarter of large lettering uses
  them. Details: `docs/features/detector-training-data.md`.
- First QA round failed on tests only (the shadow or the second tone could be
  removed unnoticed); fixed (`24d05b7`), second round passed: **701 tests**,
  0 failed, 0 skipped; older settings byte-identical.

### 2026-12-22 — det-v4 pages: readable letters, det-v3 hints (D10)

- The user asked for a gallery of the new pages, then for two fixes: letters
  vanishing in black art (now checked letter by letter, `is_readable`) and
  drawn text on unlabelled titles (new `hints-det-v3.jsonl`). Numbers:
  `docs/features/detector-training-data.md`, "det-v4 additions".
- First QA round failed on a missing side-text regression test; added with
  tests for notes and strips (`904a833`). Second round passed: **632 tests**,
  0 failed, 0 skipped; 90 pages with older settings byte-identical.
- Open: some unlabelled text is still missed by the hints. Merging the
  det-v1 and det-v3 lists is an option; check det-v1's extra regions first.

### 2026-12-22 — det-v4 pages: pen-written notes (D10)

- New `synthetic/handwriting.py` and `--note-prob`; details in
  `docs/features/detector-training-data.md`, "det-v4 additions".
- First QA round failed on the white note box drawn 2 px outside its space;
  it also found that tilting blurred thin strokes out of the mask (54.5 % of
  the ink labelled at worst, now at least 75 %). Fixed (`094062c`), second
  round passed: **625 tests**, 0 failed, 0 skipped; older settings identical.
- Optional, from QA: tests that the tilt is passed on and doesn't clip; make
  `test_notes_keep_off_line_art` check the busy share instead of a position.

### 2026-12-22 — det-v4 pages: large lettering and side columns (D10)

- The user chose to start det-v4 with large lettering and the letter
  columns at the page edge. Measured why det-v3 is weak there and added both
  block kinds (numbers and details:
  `docs/features/detector-training-data.md`, "det-v4 additions").
- First QA round failed on label holes in self-crossing outlined glyphs and
  two untested guarantees; fixed (`5e95d63`), second round passed: **587
  tests**, 0 failed, 0 skipped; older settings byte-identical on 44 pages;
  no overlaps with labels on 300 pages.
- Optional, from QA: check the final text for letters (a few dots-only
  blocks remain); tests for the hole fix on side text, the squat-column
  check and page-edge positions.
- Running the suite locally: run `test_training_detector_train.py` one
  test per process; `test_det_v3_tools_end_to_end` with nothing beside it
  (overlapping it left 591 MB free). Everything takes ~6.5 min.
- Not measured yet: whether this improves the detector. That needs the
  det-v4 run.

### 2026-12-22 — Hard-case set scored (D10)

- `erase-check` also counts every painted letter pixel inside the labelled
  boxes (`text`, `text_left_*`); about 9.5 % of the hard set's letter
  pixels are light and were invisible before. The old numbers are
  unchanged (QA compared old and new code on 400 random pages).
- Scored det-v3 (local GPU) and CTD on all 61 hard pages; results and the
  reading of them are in `docs/features/detector-training.md`, JSON in
  `runs/det-v3/erase/hardset-{det-v3-0.3,ctd}.json`.
- QA passed: 548 tests, 0 failed, 0 skipped, all 43 files. Its two test
  notes were then added (white letters in the hard-set integration test,
  label padding), making 549.
- Local test runs: light files can run three at a time (~85 s together);
  `test_training_detector_train.py` still needs two processes, one after
  the other (~5 min).

### 2026-12-22 — Hard-case set (D10)

- The user reviewed the rule gallery: the detectors (det-v1 to det-v3)
  are weak on handwriting fonts (thin or crooked strokes, e.g.
  `PrismHeart__088_L`: many small handwritten notes and arrows have no
  box), mask outlined/two-tone letters only in part
  (`BurariTessenTorimonocho__056_R`: 7 title characters; the PrismHeart
  title) and box long side-text columns only partly (sample page 130).
  Found while checking: on 牡丹 (black letters, white outline, black
  background) the partial-mask rule filled the whole black background,
  so its 48 % → 0 % there is not a real win; Manga109 has no boxes for
  that kind of text, so val and test-set scores can't see these failures.
- The user chose: build a hard-case test set first (yes to all three
  proposals: whole-letter masks incl. outline, side text counts, the user
  paints ~60 pages). Drafts from Manga109 only plus a box + fill tool (no
  det-v3/CTD output); arrows and hearts belonging to a note are text, SFX
  are not. det-v4 must add handwriting-like synthetic text with thin and
  crooked strokes, and random arrows.
- Built: `build_hard_set`, box editing (`add_box`/`remove_box`/`box_at`),
  fills (`fill_box`: dark, light, outlined = both polarities, local;
  `clear_box`), `automask.polarity_letters`; review tool box mode (`B`,
  drag/click, `1`–`4`, `X`, `Del`); `hardset` command, `review --set`,
  `--split hardset`. QA passed (540 tests); its three minor notes
  (missing pages file traceback, partial writes on a bad image, float box
  corners) fixed with tests and re-checked.
- Pages: ranked 1,886 test-split pages with det-v3 (unboxed text found,
  failed auto masks, tall edge columns; ranking only), picked 41 by eye
  from contact sheets (all 11 books; none in the 200-page test set) plus
  sample pages 101, 102, 103, 105, 107, 109, 112, 113, 116, 117, 119, 121,
  122, 124, 125, 126, 129, 130, 131, 132. 128 Manga109 boxes drafted, 22
  flagged. Local only (Manga109 and the user's samples are never
  committed).
- First use: the user reported the fill didn't work. Cause: click vs
  drag in box mode was measured in page pixels, so zoomed out a click's
  wobble drew a tiny new box (two found in the user's data: 20×7 and
  36×57 px), which got selected, and the fill ran on it silently. Fixed:
  `CLICK_PX` = 6 screen pixels, fills report what they added, and the page
  stays fitted on resize until the user zooms (the first page opened at
  ~8 % zoom). The fills themselves found the letters on the user's boxes
  (e.g. 28,572 px dark on `HarukaRefrain__017_L`'s title).- Those 3 hand-painted pages were sent back (`reopen`) and the user's two
  accidental tiny boxes deleted; backup `review.before-reopen-2026-12-22.json`.
- The user labelled and approved all 61 pages. Label check before scoring
  (paint on paper far from ink; paint outside every box) found a few
  spots, fixed with the user's OK (backup
  `hardset-backup-2026-12-22-before-fixes/`):
  - `HarukaRefrain__017_L`: two leftover strokes at the page edge removed;
  - `ParaisoRoad__103_L`: 「久米宏」 nameplate repainted letter by letter
    (frame left out) and given a box; handwritten note trimmed to the ink
    under the brush (short bits of background hatching under the letters
    remain); 「サン カーン」 removed as SFX (box and paint);
  - `PrismHeart__089_L`: 「ぶぁっはっはっ」 removed as SFX (the user's call);
  - `HealingPlanet__046_L`: brush halo around the big shout letters
    trimmed.
  White letters on dark bands, which looked like "paint on paper" to the
  check, were correct.
- Left for the next session: erase check for all painted letters, then
  det-v3 vs CTD on the hard set (see "Start here").

### 2026-12-21 — Partial-mask erase rule (D10 step 1)

- User's plan for detection: (1) test the partial-mask erase rule, (2)
  settle the test-set flaws, (3) full det-v3 vs CTD comparison on the
  test pages, (4) app provider or det-v4. The user approved step 1 on the
  pod.
- `erase-check` gained `--ctd` (the app's CTD at its settings, one copy
  per worker) and `--partial-ratio` / `--dark-level` (rule settings, all
  scored from one prediction per page). Bug found on the pod: 13 workers
  downloading CTD's weights at once clashed on the same temp file; CTD now
  runs once in the main process first (regression test). QA passed (517
  tests, one file at a time). The app's `build_restoration_mask` is
  unchanged.
- Pod: the container had restarted (empty disk), so val pages, det-v2/v3
  checkpoints and code were restored from the `/workspace` backup
  (checksums OK; det-v1 uploaded) and a fresh venv (torch 2.16 + cu134)
  built: ~10 min instead of a full upload.
- Results (2,384 val pages, box threshold 0.3; table in
  `docs/features/detector-training.md`, JSON in
  `runs/det-v3/erase/rule-*.json`): rule off reproduces every earlier
  number exactly. det-v3 0.87 % / 3,569 → 0.82 % / 3,990 at ratio 0.2,
  dark 120; 0.59 % / 4,725 at 0.8/170. CTD 0.83 % / 3,554 → 0.83 % /
  3,794 at 0.2 (its wide mask already covers the ink). det-v3 box
  threshold 0.35–0.5 with or without the rule: far more ink left (blocks
  missed).
- Gallery (local only, `runs/det-v3/gallery-rule/`, det-v1/v2/v3 and CTD,
  each with and without the rule at 0.2/120, same 80 pages as before):
  fixes `BurariTessenTorimonocho__056_R` (48 % → 0 %), not
  `AkkeraKanjinchou__038_R` (37 %).
- Adopting the rule in the app: put on hold by the user on 2026-12-22;
  the code stays for later.

### 2026-12-21 — Reorganizing `training/detection/` (done, D10)

- User request: group the detection files into folders by what they do.
  New layout:
  - `dataset/`: `manga109`, `splits`, `pages`, `automask`, `export`, `sfx`
  - `synthetic/`: `fonts`, `generate` (was `synthetic.py`)
  - `testset/`: `core` (was `testset.py`), `review_tool`
  - `model/`: `network` (was `model.py`), `losses`, `inference`, `onnx_export`
  - `train/`: `loop` (was `train.py`), `data`, `hints`
  - `evaluate/`: `scores` (was `evaluate.py`), `erase_check`

  Files moved with `git mv`; relative imports, test imports, monkeypatch
  targets and docstring cross-references rewritten. The command line
  (`python -m training.detection …`) is unchanged, and checkpoints still
  load (they store plain dicts, no module paths; det-v1 and det-v3 checked).
- Checked: `ruff check .` clean; the app and every training module
  import; `--help` lists all commands. Tests, run one file at a time
  locally (the pod is stopped; the full suite runs out of memory here):
  25 of 41 files passed (all e2e, all integration files except
  `test_training_detector_train.py`, unit files up to
  `test_page_prompts.py`). The user stopped the run for the night.
- Finished (same day): the remaining 15 unit files and
  `tests/integration/test_training_detector_train.py` pass.
  `test_det_v3_tools_end_to_end` has to run on its own on the 7 GB dev box:
  after the other tests in that file it was OOM-killed (passes alone in
  ~88 s). Independent QA re-ran everything one file at a time: **504
  passed, 0 failed, 0 skipped**. It confirmed the `--help` output of every
  command is byte-identical to before the move, no test or assert was
  dropped, and the monkeypatch targets point at the moved modules.
- Docs: `docs/reference/training/detection.md` (section per new path, layout
  table), `docs/features/detector-training*.md` (file paths).
  `training/README.md` needed no change (CLI only).
- Commits: `dcea453` (move + tests), `1b677e3` (docs), this entry.

### 2026-12-21 — det-v3 run, erase check and gallery (D10)

- New B300 pod (128 CPUs visible, ~13.6 usable; ~377 GB RAM limit; 100 GB
  disk; `/workspace` is an S3-backed geesefs volume where rsync fails on
  chown, so backups there are tar files copied with `cp
  --no-preserve=all`). PyTorch training speed: 2.16+cu132 328 pages/s,
  2.16+cu134 329 (used), 2.17 nightly 336. Train/val data and
  `det-v2/best.pt` uploaded to the local disk (checksums verified); code
  by GitHub clone + bundle.
- Full test suite on the pod: 495 passed, 1 failed (torch 2.16, see
  "Remaining work"), 8 skipped. Two QA rounds made the det-v3 tests
  stricter (literal erase-check counts, non-trivial 1-vs-2-worker
  checks, then a thread-count-dependent assertion removed).
- Hints from det-v2: 1 min 40 s for 16,734 pages; 6,503 pages with
  "don't know" regions (det-v1 hints: 4,778), 13,789 regions (8,439), 460
  hard pages (317). 20,000 det-v3 synthetic pages in ~70 s.
- Training: 10 epochs in ~21 min; `score_v2` 0.942 → dip 0.937 (epoch 3)
  → best 0.948 (epoch 5) → ~0.945. Box recall ~0.987 throughout.
- The first erase check crashed: the training venv lacked the app's
  `platformdirs`/`pydantic`. `setup.sh` now installs them and caps OpenCV
  below 5.
- Erase check, 2,384 val pages (ink left / outside boxes / inside boxes /
  stray px per page): det-v2 0.3: 1.064 / 0.794 / 0.270 / 3,188 (same as
  before); **det-v3 0.3: 0.872 / 0.545 / 0.327 / 3,569**; 0.29: 0.862 /
  3,876; 0.28: 0.838 / 4,458; 0.27: 0.825 / 4,965; 0.25: 0.810 / 6,083;
  det-v3 last epoch 0.3: 0.922 / 3,154. CTD: 0.83 / 3,554.
- Gallery (local, `runs/det-v3/gallery/`, det-v2 vs det-v3 vs CTD, same
  pages as before): det-v3 better on e.g. `PrismHeart__088_L` (ink left
  24 % → 12 %), `TouyouKidan__096_L` (6 % → 0 %); worse on big titles
  where its mask is partial (`BurariTessenTorimonocho__056_R` 0 % → 48 %,
  `AkkeraKanjinchou__038_R` 0 % → 37 %; CTD 100 % on both): det-v2 had no
  mask there, so the app erased the whole box. Per-page gallery averages
  are dominated by these two pages; the val-wide erase check is the
  reliable number.
- Copied locally: `runs/det-v3/` (best.pt sha256 `52f83102…46be9c`,
  last.pt `df428d83…`), metrics and erase JSON. Backed up on the pod's
  `/workspace/image-translator-backup/2026-12-21/` (checksums verified).

### 2026-12-20 — det-v3 code: new letter styles, parallel hints, erase check (D10)

- `synthetic.py`: `screentone`, `crosshatch`, `panel` styles; shouts with
  endings and loose marks; titles with furigana above and frames. All off
  by default; old settings give byte-identical pages (24/24 checked, also
  by QA).
- `hints.py`: `make_hints_parallel` / `hints --workers` (identical file).
- `erase_check.py` + `erase-check`: the app's erase step scored on labelled
  pages, replacing the one-off comparison scripts (same numbers on 60/60
  pages and on the full det-v2 re-run).
- `training/runpod/setup.sh`: `PRESET=det-v2|det-v3`; default torch index
  cu132. README: det-v3 section.

### 2026-12-20 — det-v2 erase check on the full val split (D10)

- User goal: cleaner erase (less ink left after the app's erase step);
  extra boxes are acceptable. Same measure and pages as the det-v1 vs CTD
  run (2,384 val pages; dark labelled ink > 6 px from the app's erase mask
  counts as left).
- Ink left / stray px per page: det-v1 1.84 % / 1,803; **det-v2 1.06 % /
  3,188**; CTD 0.83 % / 3,554. det-v2 box threshold 0.25: 0.94 % / 5,487;
  0.2: 0.64 % / 9,712. Mask threshold 0.3–0.5 changes nothing; growing boxes
  6–12 px before clipping the mask adds stray without less ink; dropping
  boxes with no mask ink leaves more ink (1.54 %), so the app's whole-box
  erase for such boxes is doing real work.
- About 3/4 of det-v2's leftover ink is in blocks with no box at all. The
  largest ones (69 % of that ink): big stylised or handwritten shouts,
  titles and headings, decorated initials, hollow/patterned/screentone-filled
  letters, white on black. Smaller but frequent: furigana beside the box.
- Conclusion: no setting reaches CTD on both numbers; the next gain needs
  training (det-v3) aimed at those misses.

### 2026-12-20 — det-v2 run: finds more text, scores slightly lower (D10)

- New B300 pod. PyTorch per build (training pages/s): image's 2.8 = 27,
  2.14+cu130 = 317, 2.16+cu132 = 328 (used; venv `~/venv216`). Data
  loading with 16 workers ≈ 1,090 pages/s, so the GPU was the limit (~96 %).
  The first upload broke when the pod stopped answering; rsync resumed it.
- Run `det-v2` (README settings): 10 epochs × 37,368 items in ~21 min.
  `best.pt` = epoch 1 (`score_v2` 0.955); epoch 9 = 0.954. det-v1 on the
  same 300 val pages: 0.960. Box P/R 0.910/0.987 (det-v1 0.934/0.983), mask
  P/R 0.647/0.836 (0.707/0.765), blocks found 0.988 (0.975).
- Labelled ink left unmarked on those pages: det-v1 23.5 %, det-v2 16.3 %.
  Marks > 5 px from any labelled text doubled (129k → 257k px). Of the 40
  largest new ones, 39 are real unboxed text (titles, signs, chapter
  headings, a few sound effects) and 1 is art (a window lattice): the
  validation labels miss that text too, so the precision drop is mostly
  the labels' gap, not erased art.
- Gallery (local only, `runs/det-v2/gallery/index.html`), same pages as
  the det-v1 gallery: dark labelled ink marked on the 35 hand-checked test
  pages 69 % → 78 % (det-v2 better on 33, worse on none); 13 val pages
  68 % → 73 %. `PrismHeart__088_L`: 12 % → 61 % (the handwritten paragraph
  and the header are now found). Still missed by both: white text on black
  (`MemorySeijin__033_L` "ピーポー") and the decorated title on
  `PrismHeart__088_L`.
- Checkpoints copied to `~/datasets/manga109-detector/runs/det-v2/`
  (never committed; best.pt sha256 `25aebe20…18c76ab`).

### 2026-12-20 — det-v2: fine-tune code for missed text (D10)

- Why: det-v1's mask skips handwritten notes, titles and decorated letters
  (e.g. `PrismHeart__088_L`: boxes found, mask ≈ 0 although the auto mask
  had the ink). Manga109 leaves such text unboxed on other pages, and the
  labels called it background. In 500 training pages det-v1 alone found 96
  confident unboxed blocks, mostly handwriting.
- Built (user chose the full set): `hints` command + `hints.py` (ignore
  regions and hard pages from det-v1), `sfx.py` (COO sound effects stay
  background), ignore regions in data/targets/loss, hard-page repeat,
  style-weighted fonts + big titles + 2 decorated OFL fonts + hints-aware
  synthetic pages, `mask_pos_weight` / Tversky, `--init-from`,
  `block_recall`, `mask_f1_1px`, `score_v2`, `--select-by`; RunPod setup
  and README steps. Defaults reproduce det-v1.
- QA round 1 failed: one new test never checked a region (it fell outside
  the crop); fixed, plus a resume-ignores-`init_from` test and a setup.sh
  guard against reusing old synthetic pages. QA round 2 passed. Suite:
  474 passed, `ruff` clean.
- Hints for all 16,734 training pages are generated locally with det-v1
  (`~/datasets/manga109-detector/hints-det-v1.jsonl`, 1.6 MB, never
  committed; sha256 `ff089574…7103272`): ignore regions on 4,778 of 16,734
  pages (8,439 regions), 317 hard pages; median ink recall 0.78 on the
  14,914 pages with enough labelled ink.
- The val-comparison pod was a fresh one; the user will start another for
  det-v2 and set it up again.

### 2026-12-20 — det-v1 vs CTD on the full val split (D10 step 1, part)

Ran on a fresh RunPod B300 pod (container capped at ~13.6 CPU cores; only
the val split, `best.pt` and the repo were uploaded). One-off script, not
committed; results in `~/datasets/manga109-detector/runs/det-v1/ctd-compare-val/`.
All 2,384 val pages, auto-mask labels. CTD at the app's defaults
(conf 0.2, NMS 0.35, mask 0.3). "App mask" = the mask the app would erase:
ink inside each model's own boxes, whole box when a box has no ink.

| | Ours (mask 0.5) | CTD |
|---|---|---|
| Boxes P / R / F1, IoU ≥ 0.5 | 0.929 / 0.980 / **0.954** | 0.820 / 0.828 / 0.824 |
| Boxes P / R / F1, ≥ 50 % area covered (fair to merged blocks) | 0.935 / 0.984 / **0.959** | 0.879 / 0.990 / 0.931 |
| Raw mask F1, strict / 1-px | **0.739 / 0.949** | 0.429 / 0.637 |
| App mask F1, strict / 1-px | **0.680** / 0.875 | 0.605 / 0.851 |
| Erase recall (dark boxed ink within 6 px of the app mask) | 0.982 | **0.992** |
| Stray erase (app-mask px > 6 px from any labelled text, outside label boxes) per page | **1,799** | 3,554 |

- **Ours wins on boxes and mask precision**: CTD finds a bit more text
  (recall 0.990) but adds more extra boxes, and its raw mask is fat
  (precision 0.27): it marks the area around letters, not just ink.
- **CTD leaves less ink behind**: ours misses 1.8 % of dark boxed ink,
  CTD 0.8 % (356k vs 161k px). Ours' misses are concentrated: the worst
  5 % of pages hold 86 % of them (big titles, "FIN"-style lettering,
  e.g. `UchuKigekiM774__061_L`, `Hamlet__138_L`, `Hamlet__114_L`). 210 pages
  leave > 200 px of ink with ours, 114 with CTD.
- **Ours erases less art**: about half CTD's stray erase per page (pages
  with > 2,000 stray px: 331 vs 511; some "stray" is real unboxed text).
- Mask threshold 0.4 vs 0.5: app-mask 2-px F1 0.896 vs 0.888, erase recall
  unchanged; small gain.
- Caveats: val labels are auto masks from the same dataset ours trained
  on (home advantage); not yet scored on the hand-checked test pages, OCR
  error or CPU speed (D10 promotion rule). CTD's speed here (14 s/page) is
  meaningless: 96 workers on ~13.6 cores.

### 2026-12-20 — What holds back the det-v1 mask score (D10 step 1, part)

Ran `best.pt` (epoch 23) locally on the 300 val pages and the 200 approved
test pages with a one-off script (not committed; no code changed). Numbers
are page-pixel masks at threshold 0.5 unless noted.

| | Val (auto masks) | Test (hand masks) |
|---|---|---|
| Strict mask P / R / F1 | 0.707 / 0.765 / 0.735 | 0.724 / 0.648 / 0.684 |
| 1-px-tolerant F1 | **0.947** | 0.878 |
| 2-px-tolerant F1 | 0.960 | 0.896 |
| Wrong pixels within 1 px of the other mask (FP / FN) | 82 % / 88 % | 87 % / 51 % |
| Dark boxed ink within 6 px of the predicted mask ("erase recall") | 0.975 | 0.942 |
| Best threshold (strict F1) | 0.4 (0.740) | 0.3 (0.696) |

- **Main cause: grading, not the model.** Most errors are a 1-px band at
  letter edges (strokes are 2–4 px). Resizing alone (page → 1024 px →
  page) caps a perfect mask at F1 ~0.98. The restorer grows the mask by
  6–8 px before erasing (`providers/restoration.py`), so these edges
  don't matter for the app.
- **Label noise.** On val, many "false alarms" are real text Manga109 never
  boxed (titles, headers): the model is right. On the test pages, 10 % of
  hand-mask "ink" is light paint over paper and 9 % is unboxed text; these
  account for ~26 % and ~25 % of test misses. Unboxed titles are painted on
  some test pages and not on others (e.g. `TetsuSan__033_L`). Auto masks
  vs hand masks on the same pages: P 0.997, R 0.887.
- **Real model gaps (small).** Whole blocks with almost no mask: 2 % of
  val boxes / 6 % of test boxes hold 10 % / 21 % of missed dark ink, and
  about half of those blocks also have no box. Types: big display text
  (strokes ≥ 8 px: recall 0.43–0.53, box found 73–82 %), thin handwritten
  author notes, decorated letters (e.g. "FIN"). Most ink (thin and normal
  strokes) is fine apart from the edge band.
- **Points to:** step 2 (choose checkpoints by edge-tolerant mask F1 +
  erase recall; mask threshold ~0.4); settle the test-set flaws before
  the CTD comparison; for a fine-tune, more big/decorated/handwritten
  text in the synthetic pages rather than a mask-loss change.
- **Picture gallery (local only, never commit):**
  `~/datasets/manga109-detector/runs/det-v1/gallery/index.html` shows 32
  `samples/ja` pages, 35 test pages and 13 val pages. Each page shows the
  original, our boxes + mask, CTD's, ours vs labels, and both models' masks
  run through the app's real erase step (big-LaMa). On these 35 test pages,
  median 1-px-tolerant mask F1 is 0.984 for ours vs 0.785 for CTD (a sample,
  not the formal comparison).

### 2026-12-20 — Detector model + training code; first RunPod run (D10 step 4)

- Built `training/detection/` `model.py`, `losses.py`, `inference.py`,
  `data.py`, `evaluate.py`, `train.py`, `onnx_export.py`; CLI `train`,
  `evaluate`, `export-onnx`; `synthetic --workers`; `train` extra
  (`onnx<1.18`, see D10); `training/runpod/setup.sh`; `training/README.md`.
- QA round 1 failed with two real bugs, both fixed with regression tests:
  every epoch reused the same crop per page (seed from the worker's fixed
  seed), and boxes too thin to cover a grid point got no box loss. QA
  passed the fixes and the later thread-limit commit.
- ONNX lesson: export with the wrapper in eval mode, at a fixed size;
  `cv2.dnn` cannot read symbolic sizes but runs the graph at any multiple
  of 32 (checked against PyTorch).
- RunPod B300 (no persistent volume): train/val uploaded (7 GB; test
  books stay local); 20,000 synthetic pages (54,688 blocks) in ~3 min with
  120 workers once BLAS/OpenCV threads were capped at one per worker.
  The image's torch 2.8 trained at ~21 pages/s (no sm_103 kernels); a
  torch 2.14 + CUDA 13 venv with channels-last gives ~178 pages/s.
  Smoke runs passed (box F1 0.78 after 200 steps on 6,400 pages).
- Full run `det-v1` started (30 epochs, batch 32, 48 workers). The GPU
  was only partly busy (~430 W of 1,100 W, 61–93 % utilisation): the loss
  assigned targets image by image in the loop. The user chose to keep the
  run going; the loss is now batched, with targets made in the DataLoader
  workers (~1.6× faster steps, for the next run). Suite: 441 passed.
- `det-v1` finished at ~09:51 UTC (~2 h, ~3.9 min per epoch). Validation
  (300 val pages; ★ = new best):

  | Epoch | Box P | Box R | Box F1 | Mask P | Mask R | Mask F1 | Score |
  |---|---|---|---|---|---|---|---|
  | 1 | 0.871 | 0.982 | 0.923 | 0.676 | 0.709 | 0.692 | 0.8075 ★ |
  | 4 | 0.935 | 0.968 | 0.951 | 0.710 | 0.749 | 0.729 | 0.8402 ★ |
  | 6 | 0.820 | 0.973 | 0.890 | 0.699 | 0.710 | 0.705 | 0.7974 |
  | 12 | 0.946 | 0.971 | 0.958 | 0.707 | 0.755 | 0.730 | 0.8441 ★ |
  | 20 | 0.932 | 0.984 | 0.957 | 0.706 | 0.759 | 0.732 | 0.8442 ★ |
  | **23** | **0.934** | 0.983 | **0.957** | 0.707 | 0.765 | 0.735 | **0.8461 ★** |
  | 29 | 0.929 | 0.983 | 0.956 | 0.713 | 0.760 | 0.736 | 0.8456 |
  | 30 | 0.929 | 0.983 | 0.955 | 0.709 | 0.765 | 0.736 | 0.8454 |

  Boxes are strong (recall ~0.98); the mask (~0.735) holds the score back,
  possibly partly from strict 1-px grading against imperfect auto masks
  (see the improvement plan). All epochs: `metrics.jsonl`. `best.pt`
  (epoch 23), `metrics.jsonl` and `config.json` were downloaded to
  `~/datasets/manga109-detector/runs/det-v1/` (sha256 matches the pod).

### 2026-12-20 — Test set accepted; moving to training (D10)

- The user went through the 10 re-opened pages with the new Eraser
  (erasing now works: 9 pages erased) and approved all 200. Broad round
  paint over letters remains on about 12 pages, and leftover tone in about
  6 boxes. The user said "good for now" and asked to start the training
  phase (step 4).

### 2026-12-20 — Review tool: Eraser toggle (D10)

- The user confirmed that right-drag doesn't erase on their touchpad.
  Added `E` / the Eraser button, which makes left-drag erase. QA PASSED:
  404 tests, and the new e2e test fails on the old code.
- The 10 pages were reset to the post-tone-pass masks and sent back with
  notes explaining E. The previous state is backed up in
  `testset-backup-2026-12-20b-*`.
- Commit: 198bb52, plus docs.

### 2026-12-20 — Review tool: navigation fix (D10)

- The 10 sent-back pages were lost once: a review window opened earlier
  overwrote `review.json` when it closed. Claude sent them back again.
- The user reported that Next and Approve didn't reach the 10. Both
  stepped through pages in order. Approve now jumps (wrapping) to the next
  page that isn't approved, and the new `U` key does the same without
  approving. QA PASSED: 403 tests, with regression tests that fail on the
  old code. QA also found that approving the last page left its frames
  drawn; fixed, and re-QA PASSED.
- E2E tests now wait until the window is active before pressing keys. That
  removed the earlier workaround of calling `approve()` directly.
- The user then approved all 10 pages, with 0 pixels erased and new paint
  over the areas the notes said to erase. Waiting on the user's answer
  about right-drag before any tool or data change.
- Commits: 6a2747c, 5a026cf, plus docs.

### 2026-12-20 — Detector test set: checking the user's review (D10)

- The user approved all 200 test pages. Claude compared every mask with
  its draft:
  - 21 pages were edited, and the edits only add pixels;
  - 6 of the 22 brush pages were edited;
  - the paint is broad on 5 pages;
  - text without a box was painted on 15 pages;
  - about 10 pages still had screentone marked as letters.
- The user chose to fix only the screentone. New `BoxFix.TONE` /
  `remove_tone` removes tiny shapes without a solid-paper ring, and new
  `TestSet.reopen` sends a page back to `checked` with framed boxes.
- QA first FAILED the real-data run: a "solid blob" thickness rule had
  deleted real kanji (信, 啓, 大). The rule was removed, with a regression
  test, and the pages were redone from the backup. On the second pass QA
  PASSED: 401 tests, and no removed piece of 12 px or more on any page.
- Real data: 21 boxes on 10 pages cleaned and sent back (190 approved,
  10 checked). Backup at
  `~/datasets/manga109-detector/testset-backup-2026-12-20-*`.
- Commits: 0e595fa, b402500, 4cd258b, plus docs.

### 2026-12-19 — Detector training data: steps 1–3 (D10)

- **New `training/detection/` package**, a command line (`python -m
  training.detection`) and a `train-data` extra in `pyproject.toml`:
  - Manga109 reader, book splits (87/11/11, seed 109), spread → page cut;
  - auto masks with a quality check;
  - export, synthetic pages (13 OFL fonts), and the test set with its
    brush review tool.
- **Auto-mask rules were tuned by looking at real pages.** The first rule
  dropped every shape touching the box edge, which removed letters. Bubble
  borders and anti-aliasing made plain bubbles fail. Then screentone, art
  lines and ellipsis dots each needed a rule of their own. The final rules
  are in `docs/reference/training/detection.md`.
- **Full export:** 21,204 pages and 159,598 boxes; 96% pass (7.4 GB, in
  `~/datasets/manga109-detector`).
- **Test set:** 200 pages / 1,635 boxes, with 88 flagged boxes reviewed by
  Claude: 47 accepted, 2 redone light-on-dark, 39 left for the brush on 22
  pages. A sample of 60 passing boxes looked right. Status: 178 checked,
  22 draft.
- **Tests:** 390 passed (74 new: unit, integration and e2e); ruff clean.
- **QA:** independent QA passed. It found 3 minor bugs, all fixed with
  regression tests and re-verified:
  - test-set redo left stale draft pixels;
  - gutter slivers overwrote letters;
  - `--books` replaced the full labels file.

  The existing test set was repaired: the 2 redone boxes were reapplied,
  and no sliver pixels had been affected.
- Next: the user's final check in the review tool, then step 4 (model +
  training on a rented GPU).

### 2026-12-19 — Custom text detector planning (D10)

- No app code changed. `.gitignore` now ignores the local `Manga109*/` folder
  (it sat untracked inside the public repo).
- Checked the local Manga109 v2026 copy: 109 books, 10,619 two-page spreads,
  159,598 text boxes, 63,726 COO SFX polygons, no pixel masks. About 84% of
  sampled text is on plain white background.
- Decided (D10): detector outputs boxes + pixel mask; training code in
  `training/`; training on a rented GPU; dialogue only, SFX left for later.
- Mask labels decided: auto masks on real pages ("don't know" where the
  quality check fails) + synthetic text pages; ~200 hand-corrected test
  pages; no CTD pseudo-labels. Open: weight distribution.

### 2026-12-16 — Custom training deferred; pod wiped (D9)

- No code changed.
- The user recovered the raw Manga109 dataset locally (kept outside the repo).
- At the user's request, everything in the RunPod pod's `/workspace` was
  deleted (~60 GB: processed Manga109 exports, old training code, all
  CRAFT/DBNet/CRNN/SAR checkpoints, the CRAFT trainer). Checked empty after.
- Decision D9: custom models are deferred to the future, not ruled out;
  they'll be re-trained from scratch. Amends D2.

### 2026-12-15 — Typesetting fonts: Chinese boxes, thick English (D8)

- **Bugs (user report):** Chinese translations rendered as boxes; English
  looked too thick. Causes:
  - No font lookup for Chinese: Pillow's built-in font is Latin only.
  - `analyze_region` found an "outline" in almost every plain bubble and
    drew it in black around black text.

  The live check found two more causes of boxes in English: macron letters
  (`Shin'ichirō`) and model-emitted `\u3000`/`\n`.
- **Fix:**
  - New `typeset/fonts.py`: a per-language font lookup (bundled → preferred
    installed fonts, incl. Linux subfolders and WSL's
    `/mnt/c/Windows/Fonts` → Chinese any-font scan). Glyph coverage is
    checked by comparing each glyph against the missing-glyph box.
  - `FontResolver(target_lang=…)`, `TypesetEngine.resolver_for`.
  - The halo is now a contrasting colour, drawn only when the restored
    background clashes (`background_clashes`), at a width that scales with
    the font size.
  - `normalize_text` handles Unicode spaces and line breaks.
  - A missing-font notice goes into `JobResult.notices` and the window's
    "Done" message.
- **Tests:** `tests/unit/test_typeset_fonts.py` (32 tests). Fake fonts are
  built with fontTools, a new `dev` dependency, and an autouse fixture hides
  the machine's fonts. Also 2 integration and 2 e2e tests (Chinese job
  with and without a CJK font). **316 passed**, `ruff` clean, app launches.
  Live re-run of sample 102 (Claude): Chinese draws in YaHei, English in
  Segoe UI at normal weight, macrons render.
- **QA:** the first pass found English never finding a font on native
  Linux (subfolders), fixed in `6077a95`. The second pass: **PASS** on
  every item, with regression tests confirmed failing on the old code.
- `.gitignore` now excludes user fonts in `resources/fonts/`.
- Not changed: the line-height overflow and split vertical narration (see
  "Remaining work").

### 2026-12-15 — Live-model check of page translation (step 6)

- Ran the real pipeline (CTD → MangaOCR CUDA → Claude `claude-sonnet-4-6`
  page translation + review → big-LaMa → typeset) on `samples/ja/` 101–103
  → EN and 102–103 → ZH, using a scratch harness that recorded every
  provider call. No code changed.
- **JSON reliability:** 14/14 calls parsed (Claude wraps replies in
  ```` ```json ```` fences; the parser handles it). No batch splits, no
  plain-text fallbacks. The review → retry → re-review loop ran for real on
  page 103 in both languages.
- **Cost/latency:** 2 calls per page, 4 when the review flags something.
  Translate calls took 7–28 s and reviews 1–16 s, about 50 s per page.
  89 regions in total, 6 flagged; 9 EN and 3 ZH glossary candidates
  (sensible names and romanization).
- **Quality:** good, natural EN/ZH, and page context helps (e.g.
  `YouTubeで!` → "YouTube?!"). Problems found are listed in "Remaining work"
  (low-confidence flag gap, review ping-pong, typesetting overflow, a few
  mistranslations).
- Ollama/Sakura not tested: neither is installed or reachable from WSL.

### 2026-12-15 — Glossary review UI (roadmap step 7)

- **User decisions (D7):** window opened from Settings and the banner;
  approving a clash replaces; banner also after a job without review; alias
  linking and honorific rules out of scope.
- `rag/workspace.py`: `entries`, `entries_with_source`, `save_entry`,
  `delete_entry`, `reject`, `conflicting_entry`, `list_series`,
  `WORKSPACE_ERRORS`; `approve` replaces a clash (keeps id + aliases);
  exact lookups use a metadata query; an `RLock` serializes access.
  **Bugs fixed:** the same suggestion was queued on every page it appeared
  on; approving a clash added a second entry for the same source.
- `PipelineService`: one cached workspace per series, `list_series()`,
  `workspace_root`/`embedding_function` for tests.
- New `ui/glossary_dialog.py` (`GlossaryDialog`, `GlossaryEntryDialog`,
  `GlossaryBanner`); `MainWindow` banner + `open_glossary`; Settings
  *Series Glossary…* button.
- **Tests:** 280 pass (was 248), `ruff` clean, app launches. New
  `tests/e2e/test_glossary_ui.py`; workspace, service and page-translation
  tests extended.
- **QA:** first pass PASS with four issues: unsynchronized queue writes
  between the job thread and the GUI, an edit could create a duplicate
  source, *Add…* replaced silently, banner undercount. Fixed the first three
  (workspace lock, `save_entry` + confirmation prompts, uncaught ChromaError
  added) with regression tests that fail on the old code; the fourth is a
  follow-up. Second pass PASS (lock reviewed: no deadlock path).

### 2026-12-14 — Page-level translation (roadmap step 6)

- **User decisions (D6):** one JSON call per page; one optional page review
  (default `auto`: on for cloud, off for local); broken JSON → smaller
  batches, then a plain-text pass per bubble; the old per-bubble mode is not
  a setting.
- `translation/page.py` (new): page translate/review prompts and tolerant
  parsers. `TranslationOrchestrator.translate_page` replaces
  `translate_region` and `propose_glossary` (removed, with the per-bubble QA
  chain). `PipelineOrchestrator._translate_page` sends dialogue as one page,
  keeps SFX separate, and writes the page's glossary candidates. New
  `ProviderSettings.page_review` + Settings → *Translation review pass*;
  `page_review_enabled()` in the service.
- **Tests:** 248 pass (was 200), `ruff` clean, app launches. New
  `tests/unit/test_page_prompts.py`, `tests/integration/test_page_translation.py`;
  `tests/unit/test_translation_qa.py` rewritten; service, config and e2e
  tests extended.
- **QA:** first independent pass PASS with two medium findings: odd review
  JSON (`"issues": "none"`) crashed the job (pre-existing in
  `QAResult.from_json`, now reachable), and a failed review/retry call threw
  away the page's good drafts. Fixed both, plus clamping review confidence,
  string-only text fields and Claude `max_tokens` 1024 → 4096. The second
  pass FAILED on a new crash from that fix (`"id": "--5"`); fixed. Third pass
  PASS. Remaining minor items are under "Page-translation follow-ups".
- Not run against a live model yet (no provider was configured in this
  session).

### 2026-12-14 — big-LaMa restorer (roadmap step 5)

- **User decisions (D5):** big-LaMa is the default restorer. LaMa MPE, AOT and
  lama_large are removed. LaMa runs on every crop for now.
- `LaMaMangaRestorer` (`providers/restoration.py`) loads IOPaint's
  TorchScript export with `torch.jit.load` (CUDA when available). The weights
  (206 MB, MIT) download on first use via `ensure_weights` and the Settings
  toggle. For each page it:
  1. grows the mask 8 px;
  2. plans crops with 64 px of context, merging only crops that mostly
     overlap;
  3. fills the crops in order from the page filled so far, scaling crops
     over 1024 px and padding to a multiple of 8;
  4. blends across a 3 px feather band.

  Failures fall back to `cv2.inpaint` with a note. The orchestrator shows a
  "Downloading the LaMa inpainting model…" message before restoring when
  needed.
- Measured on `samples/ja/` 101/102/115: ~0.6–1.5 s/page on CUDA, ~7–14
  s/page on CPU. Art behind text (screentone, clothing, backgrounds) is
  redrawn instead of smudged. A dark title badge still becomes a dark bar.
- **Tests:** 200 pass (was 166), `ruff` clean, app launches. Also checked
  the full default pipeline through `PipelineService` on CUDA. New tests:
  `tests/unit/test_lama_restorer.py`, `tests/integration/test_lama_real.py`
  (real weights), LaMa fallback/notice tests, config migration, registry,
  and an e2e Settings test.
- **QA:** the first independent pass FAILED on test gaps:
  - paste-back beyond the mask was untested;
  - a misnamed crop-order test;
  - feathering was a no-op (`mask_blur_px` had no effect).

  Fixed: feathering made real (`feather_alpha`), the tests rewritten, and
  `torch.jit.Error` now falls back too. The second pass returned PASS, with
  10 code mutations all caught. Docs were started while the second QA pass
  was still running (before its verdict); they were checked against the
  final code.
- New `THIRD_PARTY_MODELS.md` entry, D5 in `docs/DECISIONS.md`, and README
  updated.

### 2026-12-14 — Pixel-mask restoration (roadmap step 4)

- `CTDDetector.detect_with_mask` decodes CTD's `seg` output (padding cut,
  resized to the page, threshold 0.3) into a page text mask. New optional
  `MaskingTextDetector` protocol; the mask is stored on `Page.text_mask`.
- `build_restoration_mask(image, regions, text_mask)` marks only the ink
  inside each region and furigana box. A box without ink, or no mask at all,
  falls back to the whole box. The builder doesn't dilate; the restorer does.
- **Behaviour change:** the orchestrator erases only regions with a non-blank
  translation (`_regions_to_clear`, the same set the typesetter draws). Before,
  every detected region was erased, leaving empty bubbles for untranslated
  SFX, failed translations and text cleared in review.
- On all 32 `samples/ja/` pages: ~4.1% of each page erased (CTD boxes
  12.7%). The side-by-side images showed clean bubbles and much less smearing
  of text over art.
- **Tests:** 166 pass (was 146), `ruff` clean, app launches. New
  `tests/integration/test_restoration_mask.py`, plus new tests in
  `test_cropper.py`, `test_ctd_detector.py`, `test_ctd_real.py` (real
  weights) and one e2e test (cleared translation keeps the original text).
  The behaviour-change tests fail on the old code.
- **QA:** independent pass returned PASS with no required fixes. Two optional
  test improvements were applied: a real-weights assertion that couldn't tell
  old from new behaviour, and a CTD-fails-mid-job test. Both were re-checked.
- Committed as small commits under the new git rule (D4).

### 2026-12-14 — Git workflow rule

- User decision (D4): agents commit small pieces as soon as they look good,
  without asking, and push once when the run ends. Added
  `.claude/rules/git-workflow.md` and a pointer in `CLAUDE.md`. No app code
  changed.
- Step 3 (CTD) was committed and pushed to `origin/main` (`0055bec`).

### 2026-12-13 — CTD wired (roadmap step 3)

- **User decision:** downloading model weights on first run is OK (recorded
  in `docs/DECISIONS.md` D3).
- **New `providers/weights.py`:** pinned `WeightSpec`s plus `ensure_weights`.
  It downloads to a `.part` file, SHA-256-checks it, moves it into place
  atomically, uses a per-file lock, and repairs a corrupt cache. Every
  failure becomes `ModelLoadError`, so the pipeline falls back to OpenCV.
- **`CTDDetector` rewritten:** ONNX through `cv2.dnn`, our own `blk`
  decoding (score = obj × max cls, NMS 0.35, nested-box suppression),
  confidence 0.2, orientation from box shape, manga reading order. On all 32
  `samples/ja/` pages: ~11 blocks/page, ~1.5 s/page on CPU. The orchestrator
  shows a "Downloading the CTD text detector (95 MB, first run only)..."
  message before the first page when a download is needed.
- **Settings:** new "Download models on first use" checkbox
  (`AppConfig.allow_model_downloads`, default on). **Bug fixed:** saved
  Settings never reached `PipelineService`, so provider changes only applied
  after a restart. `MainWindow` now updates `service.config`.
- **New `THIRD_PARTY_MODELS.md`:** sources, checksums, licenses and the
  Manga109 non-commercial note. README updated.
- **Tests:** 146 pass (was 104), `ruff` clean, app launches. New:
  `tests/unit/test_weights.py`, `tests/unit/test_ctd_detector.py`,
  `tests/integration/test_ctd_real.py` (real weights; skips if absent), plus
  fallback/service/config/registry/e2e Settings tests. `tests/conftest.py`
  blocks real downloads in all tests. Verified one real download through the
  app's downloader (2.4 s).
- **QA:** the first independent pass FAILED on one bug. A dropped connection
  mid-download (`http.client.IncompleteRead`) escaped as a non-
  `ModelLoadError`, which crashed the job and left a `.part` file. Fixed with
  a regression test; the second QA pass returned PASS.

### 2026-12-11 — Model spike (roadmap step 2): GO on CTD + big-LaMa

- Downloaded CTD ONNX (manga-image-translator release `beta-0.2.1`) and
  IOPaint's `anime-manga-big-lama.pt`. Recorded URLs, sizes and SHA-256.
  Licenses: CTD repos GPL-3.0 with no weight license (grey area accepted by
  D3); LaMa weights MIT (HF `dreMaz/AnimeMangaInpainting`), not Apache-2.0 as
  D3 assumed. IOPaint is archived on GitHub (hosting risk; fallback noted).
- CTD runs in `cv2.dnn` (1.3 s/page CPU). Wrote our own post-processing from
  the tensor shapes (blocks/NMS, `seg` text mask); no upstream code copied.
  big-LaMa runs via `torch.jit.load` (0.9 s/page CUDA, 21.6 s/page CPU).
- On all 32 `samples/ja/` pages: the OpenCV detector's boxes cover ~59% of
  each page and its text removal ruins the art; CTD blocks are tight, and its
  pixel mask + LaMa gives clean results. Recommendations for steps 3–5 are
  in the report.
- No app code changed, so build-and-test/QA did not apply. The spike script
  and comparison images stayed in the session scratchpad (derived from the
  local-only samples).

### 2026-12-09 — Progress tracking set up; spike deferred

- Added `docs/DECISIONS.md` (decision log: D1 JA-only, D2 no training, D3
  stay MIT) and the roadmap + "Start here" sections in this file.
  `CLAUDE.md` now tells every session to read both files first and keep them
  updated.
- The model spike (roadmap step 2) was **deferred by the user**; nothing
  started.

### 2026-12-09 — Licensing decision: stay MIT

- Decided to stay MIT and integrate CTD / LaMa only in GPL-safe ways (ONNX
  CTD + own post-processing; IOPaint anime-manga big-LaMa instead of LaMa
  MPE; no GPL code copied; weights downloaded at runtime, not bundled).
  Recorded as D3 in `docs/DECISIONS.md` along with D1 (JA-only) and D2 (no
  training). Added the roadmap above. No code changes.

### 2026-12-09 — Rescope to Japanese manga only; drop model training

- **Archived** (moved to `../image-translator-archive/`): `training/`,
  `manga-fine-tune-datasets/`, `Train-SAR.md`, `model_training_context.md`,
  `data/`, `.benchmarks`, 16 training unit tests, `korean-sample/`,
  `tests/fixtures/ko`, `grammar/ko.md`, Track B docs, the training venv. (The archive folder was deleted later the same day.)
- **Flattened** `model-fine-tune/` into the repo root; `Japanese sample/` →
  `samples/ja/`.
- **Code:** removed `ContentType`, `SourceLang.KO`, `ModelTrack`; added
  `SOURCE_LANG`. `ModelSelection` is now `detector`/`ocr`/`restorer` with a
  legacy-config migration. Registry lost its language filter/track. Removed
  PaddleOCR, EasyOCR, MIT-48px, Paddle det and CRAFT providers and the OCR
  fallback. UI: no content-type combo; single OCR dropdown. `auto` provider
  picks by target language. Dropped training-only deps (pyyaml, typer, rich,
  tqdm), the `ocr-paddle`/`ocr-easy`/`train-*` extras and the `phase0`
  script; added a `dev` extra.
- **Tests:** updated conftest, e2e, integration and unit tests; new regression
  tests for legacy-config migration, target-based `auto` provider selection,
  and OCR-unavailable failure. Fixed the pre-existing environment-dependent
  `test_detect_backend_falls_back_to_cpu_without_gpu` (now monkeypatches the
  GPU probe). **104 passed**, `ruff` clean, app launches; real sample run:
  30 regions, MangaOCR text, output written.
- **QA:** independent QA subagent re-ran lint, the full suite, and the launch
  check: **PASS**. Its non-blocking findings (stale launcher venv, stale
  README, docstring wording, requirements/pyproject mismatch) were fixed.

### 2026-08-09 — BERT post-correct paused (train dump = memorization)

- Honest SAR train dump via `mim test` finished (2660/2660): word_acc
  **0.9958** (537 wrong / 127646). Verify aborted; retrain never started.
- Revised finding: ~99.6% on train is **SAR memorizing the train split**, not
  a corrupt dump. Val/test remain ~0.70/0.72. Train hyps unfit for
  post-correct pairs.
- Latest completed corrector still **r1.0** (val-holdout): test CER 0.164 →
  0.316, gate fail. Do not promote.
- **Paused** at user request. Resume later with val-based pairs + method
  changes (gated apply / copy-bias / edit MLM), not another train dump.
- Details: `model_training_context.md` (BERT Post-Correct + Next Steps +
  Issues #9).

### 2026-08-08 — Pod migration audit + BERT post-correct

- Migrated RunPod SSH: `85vr9cha0yfelc-6441159b@ssh.runpod.io`.
- Audit: training env/data/DBNet/SAR/`ja_bert_rec` OK; app `.venv` python
  broken; SAR train prediction dump ~99.5% word_acc (later reinterpreted as
  memorization — see 2026-08-09).
- Implemented BERT post-correct trainer + held-out eval + SAR dump helper;
  wired `phase0 train-ocr ja_bert_correct`. Unit tests passed.
- Diagnostic r0.25: test CER 0.164 → 0.782 (fail). r1.0: test CER 0.164 →
  0.316 (fail).
- Launched dump+retrain chain (`sar_dump_then_correct`); completed dump then
  aborted on verify (see 2026-08-09).

### 2026-07-04 — Track B BERT full recognizer (after SAR plateau)

- SAR frozen: keep seqfix3 `epoch_13.pth` as OCR candidate; no further SAR
  fine-tunes on the filtered/cleanup path.
- Implemented TrOCR-style **ViT + JA char-BERT** full recognizer in
  `training/ocr/bert_rec_train.py` (replaces text-only MLM scaffold).
- Wired `phase0 train-ocr ja_bert_rec` with `--epochs` / `--batch-size` / `--lr`
  overrides; held-out helper `run_bert_rec_heldout_eval.py`.
- Unit tests: `tests/unit/test_bert_rec_train.py` (7 passed).
- Pod diagnostic running: tmux `ja_bert_rec_10ep`, 10 epochs on
  `rec_clean_text` (127646 train / 16038 val), GPU active.
- Next after rec results: BERT **post-correct** (PLAN gate ≥ 2 pt CER).

### 2026-06-13 — Project process setup

- Created `.claude/rules/*`, `.claude/skills/*`, root `CLAUDE.md`, and the
  `docs/` scaffolding. No app code yet.

### 2026-06-13 — Track A app implementation (Phases 1–6, minus deferred Track B)

- Built the `model-fine-tune/image_translator/` package: data models,
  compute backends (CPU/CUDA/ROCm + fallback), `ModelRegistry` + Track A
  registrations, provider layer (detection/OCR/restoration + translation
  providers), pipeline (`PipelineOrchestrator`, cropper, furigana strip,
  export), multi-agent `TranslationOrchestrator` + bundled skills, ChromaDB
  `SeriesWorkspace` RAG with confidence gates, typeset engine, keyring store,
  and the PySide6 UI (MainWindow/ImageCanvas/JobQueue/ReviewPanel/
  SettingsDialog/PipelineWorker) + `__main__`/`app.py`.
- Updated `pyproject.toml`: app/rag/cloud/local-llm/ocr/detect/restore
  extras, `image-translator` console script, pytest markers, ruff config.
- Tests: `tests/{unit,integration,e2e}` + `conftest.py`. **77 passed**
  (unit 61, integration 13, e2e 3), `ruff check` clean.
- Independent QA subagent re-ran build + full suite + lint + scope audit:
  **PASS**, no drift.
- Remaining: wire real upstream inference bodies (CTD/CRAFT/Paddle-det,
  MIT-48px, LaMa/AOT) behind their existing lazy wrappers; PyInstaller
  packaging; dedicated glossary management panel.

### 2026-06-13 — Make the app run end-to-end offline (no error popups)

- Launched the app: startup was clean but two issues surfaced — a noisy torch
  **CUDA UserWarning** on every start, and the default Translate flow raised an
  error dialog because the CTD/LaMa stubs aren't wired.
- **GPU probe** (`compute/backend.py`): added `_cuda_is_available()` that
  probes `torch.cuda.is_available()` under suppressed warnings + broad
  exception catch, so an old/unusable driver falls back to CPU silently.
- **Weightless offline providers**: `OpenCVDetector` (MSER + character
  grouping, downscaled for memory) and `OpenCVInpaintRestorer` (`cv2.inpaint`)
  — real detection/inpainting with no weights or network. Registered as
  `opencv` / `opencv_inpaint`.
- **Graceful fallback** (`pipeline/orchestrator.py`): when the selected
  detector/restorer raises `ProviderUnavailableError`/`ModelLoadError`, the
  pipeline falls back to the registered OpenCV provider and emits a
  user-visible note instead of failing the job (no fallback loop if the
  selected model already IS the OpenCV one).
- Installed **manga-ocr** in the runtime → real Japanese OCR works; verified
  the full default pipeline on a real sample page: regions detected, JA text
  OCR'd, translation failed gracefully without a configured LLM (region
  flagged, no crash), image exported, `ERROR: None`.
- Tests: `tests/unit/test_opencv_providers.py`,
  `tests/integration/test_pipeline_fallback.py`, GPU-warning test in
  `tests/unit/test_compute_and_registry.py`. **87 passed**, `ruff` clean.
- Independent QA subagent re-verified build + suite + lint + GPU-warning +
  real fallback run + scope: **PASS**, no drift. Addressed its one note
  (deduplicated the fallback-id constants into `registry/builtin.py`).
- Final app relaunch: starts clean (no CUDA warning), window shows on WSLg.

### 2026-06-13 — Settings crash on boxes with no OS keyring backend

- Opening **Settings** crashed with `keyring.errors.NoKeyringError` on
  WSL/headless machines (no Secret Service/DBus keyring). `keyring_store` only
  caught `ImportError`, so `get_api_key`/`has_api_key` propagated and crashed
  `SettingsDialog.__init__`.
- **Fix** (`keyring_store.py`): reads now degrade gracefully — `get_api_key`
  tries the keyring (catching `keyring.errors.KeyringError`), then falls back
  to a per-provider **environment variable** (`OPENAI_API_KEY` /
  `ANTHROPIC_API_KEY`), else `None`; `has_api_key` never raises;
  `delete_api_key` is a no-op when unavailable; `set_api_key` raises a friendly
  `ProviderUnavailableError` (naming the env var) when no backend exists.
  Secrets are still never written to a plaintext config file.
- `SettingsDialog._save_key` now catches that error and shows a warning dialog
  instead of crashing.
- Tests: no-backend → None/False/no-raise, env-var fallback, friendly set
  error, delete no-op (`tests/unit/test_config_and_keyring.py`), and an e2e
  `SettingsDialog` construction under a no-backend keyring. **92 passed**,
  `ruff` clean. Verified on the real (no-backend) box: Settings opens cleanly.
- Independent QA subagent re-verified suite + lint + real-box repro + security
  (no plaintext key writes): **PASS**.

### 2026-06-13 — Verified end-to-end real translation with a Claude API key

- Ran the **Japanese sample** through the full pipeline with a live Anthropic
  key (supplied via the `ANTHROPIC_API_KEY` env var → picked up by
  `keyring_store.get_api_key`'s env fallback; provider set to `claude`).
- Confirmed `ClaudeProvider` works against model id **`claude-sonnet-4-6`**
  (connectivity probe returned a clean translation); the full multi-agent chain
  (translate + context/grammar/naturalness QA) ran without error.
- Full pipeline on a real page: OpenCV detector fallback → MangaOCR
  (`ちょ、ちょっといいのですから、おまえに興味…`) → Claude translation
  ("H-hey, it's not like I'm interested in you or anything!", confidence 0.85,
  not flagged) → OpenCV inpaint → typeset → export. **No errors, no error
  dialogs** via both the headless service and the `MainWindow` GUI flow.
- No code changes were required — the app translated end-to-end as built.
  Full suite still **92 passed**, `ruff` clean.
- **Known limitation reconfirmed (not a bug):** the weightless `OpenCVDetector`
  fallback under-detects on dense manga pages (≈1 region on the test page), so
  only some bubbles are translated without the upstream CTD weights. Tracked in
  "Remaining work" / `docs/features/offline-fallback.md`.
- Note: this run made no code changes, so the QA-subagent gate (for
  code-touching tasks) did not apply; build-and-test (suite + lint) was re-run
  green.

### 2026-06-13 — Fix weak detection + manga OCR rotation + target typeset direction

Follow-up after the Claude run exposed real quality bugs (the prior
"≈1 region" note above is now **resolved**):

- **Detector rewrite** (`providers/detection.py`): the MSER-based
  `OpenCVDetector` mis-fired on manga line art (≈16k false "characters" → all
  merged into one rejected blob → 0–1 regions/page). Replaced with
  **speech-bubble detection** (Otsu threshold → flood-fill page background from
  the borders → keep enclosed white bubble interiors filtered by size / dark-ink
  fraction / solidity). Real JA pages now yield **18–30 regions** (was 0–1);
  blank pages yield 0. Still weightless/offline.
- **MangaOCR rotation fix** (`providers/ocr.py`, `pipeline/orchestrator.py`):
  MangaOCR reads vertical text natively, so it declares `handles_vertical=True`
  and the orchestrator's `_crop_config_for` disables crop pre-rotation for it
  (pre-rotating corrupted the OCR). Horizontal-only recognizers keep rotation.
- **Typeset direction** (`typeset/engine.py`): translated EN/ZH text is now laid
  out **horizontally** regardless of the source bubble's (often vertical)
  orientation (`_target_orientation`), so English no longer stacks vertically.
- **Verified with Claude** on `Japanese sample/102.png`: all **30** regions
  detected, OCR'd, and translated end-to-end (e.g. 梟木豊ヘッドコーチ岡山ティナFSC
  → "Yutaka Fukurogi — Head Coach, Okayama Tina FSC"), inpainted, typeset, and
  exported with the English rendered into the bubbles. No errors.
- Tests added: bubble-detection fixtures + empty-bubble rejection
  (`tests/unit/test_opencv_providers.py`), crop-rotation selection
  (`tests/unit/test_orchestrator_helpers.py`), horizontal target typeset
  (`tests/unit/test_typeset_and_export.py`). **97 passed**, `ruff` clean.
- Independent QA subagent re-verified suite + lint + real-page detection counts
  + scope: **PASS**, no drift.
- Remaining detector limit (documented): open/borderless narration and SFX
  (text not inside a closed bubble) is still not detected by the weightless
  fallback; wire upstream CTD for full coverage.

### 2026-06-13 — Korean manhwa: EasyOCR fallback (PaddleOCR broken on this CPU)

Running the Korean **manhwa** sample (`korean-sample/`, webtoon strips
1272×19k–45k px) exposed that **PaddleOCR is unusable here**: paddlepaddle
3.3.1 raises `NotImplementedError: ConvertPirAttribute2RuntimeAttribute …
onednn_instruction.cc` at predict time (PIR/oneDNN incompatibility;
`FLAGS_use_mkldnn=0` is not honoured). Fix — add a working OCR engine and a
graceful OCR fallback, keeping the PLAN default intact:

- **EasyOCR provider** (`providers/ocr.py` `EasyOCRProvider`, torch-based) for
  Korean/Japanese; registered as `easyocr_ko` / `easyocr_ja` alternates.
- **PaddleOCR errors wrapped** as `ProviderUnavailableError` so a runtime
  failure triggers fallback instead of crashing.
- **OCR fallback** (`pipeline/orchestrator.py` `_run_ocr`/`_fallback_ocr`):
  when the selected OCR fails, fall back to `FALLBACK_OCR[source_lang]`
  (EasyOCR) with a user-visible note; raises `PipelineError` only if no
  fallback is registered or the fallback itself fails (no loop).
- **Verified with Claude** on the top of `korean-sample/65-1.jpg`
  (content type Manhwa → source KO): CTD→OpenCV detect, **PaddleOCR→EasyOCR**,
  LaMa→OpenCV inpaint all fired; `C팀 무대로 올라와주세요` → EasyOCR
  `@팀 무대로 올라와주세요` → Claude **"@Team, please come up to the stage."**,
  inpainted + typeset + exported. **No errors.**
- Tests: `test_ocr_falls_back_to_easyocr`, `test_ocr_failure_without_fallback_raises`
  (`tests/integration/test_pipeline_fallback.py`). **99 passed**, `ruff` clean.
- Independent QA subagent re-verified suite + lint + registry + scope: **PASS**.
- **Reality note (not PLAN drift):** PLAN's manhwa OCR default stays
  `paddle_rec_ko`; on platforms where Paddle 3.x is broken the app
  automatically uses EasyOCR. Manhwa quality limits: the weightless bubble
  detector yields false positives on light-coloured objects (mostly OCR to
  empty → skipped), EasyOCR misreads some stylised glyphs (C→@), and OpenCV
  inpaint smears large bubble interiors — all improve by wiring upstream
  CTD/Paddle/LaMa weights.

### 2026-06-13 — Setting an API key in Settings on boxes with no keyring backend

- Reported: setting any API key in Settings hit a keyring error and the user
  could not store/use a key. Reproduced: not a crash — `set_api_key` already
  raised a friendly `ProviderUnavailableError` and the dialog showed a warning,
  but it was a **dead end** (no way to actually set a key without an OS keyring
  backend, which WSL/headless lack).
- **Fix** (`keyring_store.py`): `set_api_key` now returns `"keyring"` when it
  persists to the OS keyring, or falls back to setting the provider's
  **environment variable for the current process only** (in-memory, never
  written to disk) and returns `"session"`. It raises `ProviderUnavailableError`
  only when there is no keyring backend *and* no env-var mapping (e.g. local
  providers). Added `env_var_for(provider)`.
- `SettingsDialog._save_key` now shows an **information** dialog on the
  `"session"` path ("kept in memory this session; set the env var to persist")
  instead of a dead-end warning, so translation works immediately after the
  user enters a key.
- Verified on the real keyringless box: entering a Claude key in Settings →
  info dialog (not error), `get_api_key("claude")` returns it,
  `ClaudeProvider.is_available()` → True.
- Tests: session-env fallback / keyring-success / no-fallback-raise
  (`tests/unit/test_config_and_keyring.py`) + an e2e asserting the dialog shows
  *information* and the key is usable (`tests/e2e/test_app_flow.py`).
  **102 passed**, `ruff` clean.
- Independent QA subagent re-verified suite + lint + real-box repro + dialog
  path + security (key only in memory/keyring, never on disk/logs): **PASS**.
- Security note: a session-only key is **not persisted**; the secret stays in
  the process environment, consistent with "keyring only, never plaintext
  config". To persist, set `ANTHROPIC_API_KEY`/`OPENAI_API_KEY` before launch or
  install a keyring backend.

### 2026-06-19 — Manga109 v2026 Track B data preparation

- **Manga109 v2026 ingest** (`training/data/prepare.py`): added support for the
  current book-level XML layout (`annotations/{Book}.xml`) and page images
  (`images/{Book}/{page:03d}.jpg`), while preserving the older Manga109-s path.
- **COO SFX merge**: matching `annotations_COO/{Book}.xml` text regions are
  merged into page samples as `is_sfx=True`.
- **Export collision fix**: full-page detection/restoration exports now include
  the parent book in filenames (for example `Book__000.jpg`), avoiding
  overwrites across books that share numeric page filenames.
- **Generated data**: extracted `Manga109_released_2026_05_21.zip` and ran
  `python -m training prepare --manga109-root .../Manga109_released_2026_05_21`.
  Output is ready at `model-fine-tune/training/data/processed/`.
- Prepared counts: **10,071** labeled pages; split train/val/test =
  **8,056 / 1,007 / 1,008**. OCR crops = **127,657 / 16,038 / 15,900**.
  Detection labels and restoration pairs match the page counts for each split.
- Tests: added `tests/unit/test_manga109_prepare.py` for v2026 parsing,
  COO/SFX tagging, bbox/polygon conversion, and unique export filenames.
  Full suite **104 passed**, `ruff` clean.
- Independent QA subagent re-ran status, full lint, full suite, and test/scope
  audit: **PASS**. Residual risk: legacy Manga109-s parsing is preserved but not
  covered by a new regression test.
- Remaining Track B evaluation note: splits are still page-level rather than
  book-level; consider book-level splits before promoting custom checkpoints.

### 2026-06-21 — CRAFT training with EasyOCR trainer

- **CRAFT trainer path:** MMOCR 1.0.1 does not include CRAFT training support,
  so CRAFT was trained with EasyOCR's standalone `trainer/craft` in an isolated
  pod environment at `/workspace/craft-training/.venv-craft`.
- **New converter** (`training/data/export_craft.py`): converts prepared MMOCR
  detection JSON plus sibling `anns/*.txt` files into EasyOCR CRAFT's custom
  ICDAR layout (`ch4_training_images`, `ch4_training_localization_transcription_gt`,
  `ch4_test_images`, `ch4_test_localization_transcription_gt`). It preserves
  unique page names and folds multiline transcriptions into the prior label.
- **Converted Manga109 data on pod:** train `8056` pages / `127660`
  annotations; validation `1007` pages / `16038` annotations.
- **Training completed:** one-step smoke checkpoint plus a 1000-iteration
  single-GPU CRAFT run produced checkpoints at steps `250`, `500`, `750`, and
  `1000`, all downloaded under
  `model-fine-tune/training/checkpoints/detection/craft/`.
- **Validation result:** final step `1000` checkpoint evaluated to precision
  `0`, recall `0.0`, hmean `0`; best checked CRAFT checkpoint was step `750`
  with precision `0.9936`, recall `0.0680`, hmean `0.1273`. This fails the
  Track B detection gate and is not a promotion candidate.
- **Detector comparison remains:** DBNet R34 hmean `0.9343` > TextSnake hmean
  `0.3907` > CRAFT best hmean `0.1273`; keep DBNet R34 as the detector
  candidate.
- **Tests/QA:** `python -m training.data.export_craft --help` passes; full
  suite **106 passed**; source/test `ruff` clean with generated checkpoints
  excluded. Independent QA subagent re-ran CLI/help, full suite, scoped lint,
  and test audit: **PASS**.

### 2026-06-21 — Detector Track B wrap-up before OCR

- **DBNet visual sanity check:** ran `dbnet_r34/epoch_50.pth` through MMOCR
  inferencer on five representative validation pages and saved overlays under
  `model-fine-tune/training/checkpoints/detection/dbnet_r34/visual_sanity/`.
- **Spot-check results:** medium/dense manga pages matched expected text regions
  well (`13/15`, `21/21`, `34/42`, `41/48` bbox-level matches in the checked
  pages). A sparse cover/title page matched the only ground-truth text region
  but also over-detected decorative/title text (`1` GT, `12` predictions).
- **Decision:** keep `dbnet_r34/epoch_50.pth` as the current Track B detector
  candidate. Do not promote TextSnake or CRAFT from the first comparison runs.
- **Caveat:** current validation is still page-level and first-pass visual
  sanity is small; before final promotion, prefer book-level splits and broader
  visual checks on held-out titles.

### 2026-06-21 — Japanese MMOCR CRNN OCR diagnostic

- **MMOCR CRNN training path:** added `training/data/export_mmocr_rec.py` to
  convert prepared Paddle-style OCR crop labels into MMOCR text-recognition JSON
  and a custom Manga109 character dictionary. `training/ocr/train.py` now writes
  a generated CRNN config using the installed MMOCR config, custom train/val/test
  roots, `zero_infinity=True`, and a wider `320x32` CRNN input to avoid CTC NaNs
  on long labels.
- **Evaluation helper:** added `training/ocr/eval.py` for CER aggregation from
  OCR prediction JSON against `label.txt`; the Track B OCR promotion gate remains
  CER `<= 15%`.
- **Unrotated CRNN result:** stopped the first full CRNN run around epoch `36/80`
  after validation stayed near zero despite loss falling (`val epoch 35:
  word_acc 0.0017, char_recall 0.0001, char_precision 0.0354`).
- **Bottleneck audit:** CTC length was not the main issue (`T=81`; strict
  CTC-impossible validation samples `4/16038`, `0.02%`). Dictionary OOV was also
  negligible (validation OOV chars `0.0207%`). Crop geometry was the clear
  issue: `87.64%` of validation OCR crops were taller than wide.
- **Rotation fix:** added `training/data/mmocr_transforms.py` with
  `RotateTallForCRNN`, a custom MMOCR transform that rotates tall crops
  counterclockwise before CRNN resize/rescale. Generated CRNN configs import this
  transform in train/val/test pipelines.
- **Rotated CRNN diagnostic:** a 20-epoch run completed under
  `training/checkpoints/ocr/mmocr_crnn_rotfix/`. Rotation improved validation
  but not enough for promotion (`epoch 20: word_acc 0.0316, char_recall 0.0092,
  char_precision 0.1286`).
- **Decision:** do not promote CRNN from this diagnostic. Next OCR work should
  try SAR/attention-based OCR or add line/column-level crop splitting before
  retrying CRNN.
- **Tests/QA:** added unit tests for MMOCR recognition export, CRNN config
  generation, CTC rotation transform, and CER evaluation. Full suite **116
  passed**, scoped `ruff` clean, and independent QA subagent re-ran CLI status,
  full tests, lint, and scope audit: **PASS**.

### 2026-06-22 — MMOCR SAR OCR plateau restart

- **SAR first diagnostic status:** the first SAR run was stopped after epoch 9
  metrics had plateaued around epoch 4-8 (`word_acc` about `0.379`,
  `char_recall` about `0.553`). A later stabilized resume reached epoch 10
  validation, but still showed full-validation batches around `5.55s`.
- **Validation bottleneck audit:** MMOCR validation already runs under
  `@torch.no_grad()`, and SAR uses `ParallelSARDecoder` +
  `AttentionPostprocessor` with greedy `torch.max` decoding, not beam search.
  Validation `data_time` was about `0.005s/batch`, so the slow path is SAR
  inference/decoding/metrics over the full `16038` validation crops, not disk
  loading or graph construction.
- **Restarted SAR from scratch:** launched
  `training/checkpoints/ocr/mmocr_sar_plateau_lr2e-4/` on the RunPod in tmux
  session `manga-ocr-sar-plateau`, preserving prior `mmocr_sar/` artifacts.
  Config uses Adam `lr=2e-4`, `ReduceOnPlateauLR` monitoring
  `Manga109/recog/word_acc`, gradient clipping `max_norm=5.0`, train batch
  `16`, val/test batch `32`, `pin_memory=True`, and existing worker
  parallelism.
- **Startup verification:** epoch 1 started cleanly with GPU around `97-100%`
  utilization and finite loss (`step 100 loss_ce 5.3030`, `step 800 loss_ce
  4.4356`) at logged LR `2.0000e-04`; `grad_norm` is reported.
- **Tests/QA:** `python -m training --help` passes; focused OCR tests **11
  passed**; full suite **117 passed**; source/test `ruff` passes when generated
  checkpoints are excluded. Full `ruff check .` still reports pre-existing
  generated checkpoint config `E501` lines under `training/checkpoints/`.
  Independent QA subagent re-ran CLI/help, focused tests, full suite, scoped
  lint, generated-config audit, and skip/xfail audit: **PASS**.

### 2026-06-24 — SAR OCR normalization and split-validation continuation

- **OCR label normalization:** added deterministic cleanup/export support for a
  separate normalized MMOCR recognition dataset under
  `training/data/processed/mmocr/rec_clean_text/`. The first pass normalizes
  width/compatibility forms, punctuation/ellipsis conventions, and internal
  spacing without overwriting the baseline export.
- **Cleanup counts:** normalized labels were substantial while filtering was
  conservative: train `53153` normalized / `11` filtered, val `6615` normalized /
  `0` filtered, test `6636` normalized / `1` filtered. Long-label split
  candidates were recorded for later crop splitting.
- **Normalization result:** one SAR epoch on normalized labels from the previous
  best checkpoint reached cleaned-label validation `word_acc=0.6900`. On the
  same cleaned held-out test labels, the old best checkpoint scored
  `word_acc=0.3986`, while the normalized-label checkpoint scored
  `word_acc=0.7079`.
- **Validation speedup:** SAR validation was bottlenecked by fixed-length
  decoding, not data loading. Added split-validation support:
  short/main validation uses `max_seq_len=64`, batch `48`; the 12 long
  validation samples use `max_seq_len=128`, batch `8`; weighted combined metrics
  are written separately. The short pass is about `12` minutes instead of about
  `46` minutes for the original full validation.
- **New helper:** added `training/ocr/split_validation.py` and
  `tests/unit/test_split_validation.py` to split MMOCR annotations and combine
  short/long validation metric logs. Focused tests pass and Ruff is clean for
  the new helper.
- **Active corrected long run:** the earlier `lr=1e-4`/scheduler run was stopped.
  The active run is
  `training/checkpoints/ocr/mmocr_sar_clean_text_fulltrain_splitval64_lr5e-5_16ep/`
  in tmux session `sar_clean_fulltrain_splitval_16ep`, starting from
  `mmocr_sar_clean_text_base_vocab_lr5e-5_1ep/epoch_1.pth`, with Adam
  constant `lr=5e-5`, no scheduler, and **all** cleaned training samples
  (`127646`). It trains for `16` epochs. `train.log` records training,
  validation 1 short, validation 2 long, and combined validation for each epoch.
  Epoch 1 combined validation reached `word_acc=0.69128`,
  `word_acc_ignore_case_symbol=0.79770`, `char_recall=0.76975`,
  `char_precision=0.82267`; epoch 2 training is currently running.
- **Stopped plateaued split-validation branch:** after the first five completed
  combined summaries failed to improve beyond epoch 1 exact `word_acc`, the
  active `sar_clean_fulltrain_splitval_16ep` tmux session was stopped. GPU
  post-check showed no remaining compute process.
- **Wrapper resume fix:** `training/ocr/run_fulltrain_splitval.sh` now resumes
  epochs after 1 from the previous chronological checkpoint
  (`$WORK/epoch_${prev_epoch}.pth`) instead of using bare `--resume`, which had
  allowed MMEngine to rewind to `last_checkpoint`/best-so-far and repeat earlier
  epoch cycles. Added `tests/unit/test_fulltrain_splitval_wrapper.py`.
- **Verification:** remote wrapper syntax/content check passed after sync.
  Locally, `bash -n training/ocr/run_fulltrain_splitval.sh`, focused wrapper and
  split-validation tests, full `pytest` (**127 passed, 7 warnings**), scoped
  `ruff`, and independent QA all passed.
- **Concise training log:** updated `training/ocr/run_fulltrain_splitval.sh` so
  the top-level `train.log` no longer captures raw MMOCR settings/config/test
  output. Raw training output is saved per epoch as `train_raw.log`; `train.log`
  keeps filtered live training progress (`Epoch(train)` loss/lr/grad/ETA lines
  and checkpoint-save lines), plus the short validation metric line, long
  validation metric line, and combined validation output for each epoch. Raw long
  validation output remains in `validation_long/test.log`. Failure paths write
  concise pointers to the raw side logs.
- **Verification update:** `tests/unit/test_fulltrain_splitval_wrapper.py` now
  covers chronological resume, concise logging, and failure-pointer handling.
  Remote syntax/content checks passed. Locally, focused wrapper/split-validation
  tests passed (**6 passed**), full `pytest` passed (**129 passed, 7 warnings**),
  scoped `ruff` passed, and independent QA passed.
- **Training-progress log clarification:** after user clarification, added a
  `filter_training_progress` step so top-level `train.log` includes useful live
  training lines while still excluding the raw settings/config dump. Remote
  content check and independent QA passed.
- **Corrected run restarted:** launched a fresh sequential workdir
  `training/checkpoints/ocr/mmocr_sar_clean_text_fulltrain_splitval64_lr5e-5_16ep_seqfix/`
  in tmux session `sar_clean_seqfix_16ep`, copied/retargeted the 16 epoch configs
  from the stopped branch, and started the fixed wrapper. A first launch exposed
  buffering in the progress filter, so the wrapper was patched to flush filtered
  `Epoch(train)`/checkpoint lines immediately, synced to the pod, and relaunched
  from scratch. Startup verification shows live training in `train.log`, raw
  settings retained only in `train_raw.log`, and GPU utilization around `97%`.
  Latest observed epoch 1 training lines reached step `300/7978` at `lr=5e-5`
  with `loss_ce` down to about `0.5183`.
- **Epoch 1 seqfix validation:** short/main validation reached `word_acc=0.6921`,
  `word_acc_ignore_case_symbol=0.7994`, `char_recall=0.7747`,
  `char_precision=0.8188`. The 12 long validation samples again scored
  `word_acc=0.0000`, `char_recall=0.0300`, `char_precision=0.1000`. Combined
  weighted validation is `word_acc=0.69158`,
  `word_acc_ignore_case_symbol=0.79880`, `char_recall=0.77414`,
  `char_precision=0.81826`.
- **Epoch 2 resume fix:** MMOCR `train.py` treats `--resume` as a boolean flag,
  so passing a checkpoint path caused epoch 2 to fail. The wrapper now writes the
  previous chronological checkpoint to `$WORK/last_checkpoint`, invokes bare
  `--resume`, and supports a third `START_EPOCH` argument so a stopped run can
  continue from epoch 2 without truncating `train.log`. Synced to pod and
  relaunched `sar_clean_seqfix_16ep` from epoch 2. Focused tests/lint, full
  `pytest` (**129 passed, 7 warnings**), and independent QA passed.
- **Seqfix load_from override bug:** epoch 4 ETA looked too long because the
  segment was logging `Epoch(train) [2]` and loading the original base
  `load_from` checkpoint instead of continuing from `epoch_3.pth`. The generated
  configs' `load_from` setting was overriding the chronological `last_checkpoint`
  resume. Stopped `sar_clean_seqfix_16ep`, updated the wrapper to pass
  `--cfg-options load_from=None` for resumed epochs, and launched a fresh clean
  run in
  `training/checkpoints/ocr/mmocr_sar_clean_text_fulltrain_splitval64_lr5e-5_16ep_seqfix2/`
  under tmux session `sar_clean_seqfix2_16ep`. Treat prior `seqfix` metrics after
  epoch 1 as polluted by the resume bug; use `seqfix2` going forward. Focused
  wrapper tests/lint and full `pytest` (**129 passed, 7 warnings**) passed.
- **Wrapper hardening and executable QA:** `training/ocr/run_fulltrain_splitval.sh`
  now has test-only environment overrides for project/tool paths, keeps
  production defaults unchanged, and for resumed epochs requires
  `$WORK/epoch_${prev_epoch}.pth`, writes it to `$WORK/last_checkpoint`, invokes
  bare `--resume`, and passes `--cfg-options load_from=None`. Added guarded
  failure logging for train, short metric extraction, long validation command,
  long metric extraction, and combined validation failures. Expanded
  `tests/unit/test_fulltrain_splitval_wrapper.py` to execute the real shell
  wrapper with fake train/test tools across normal 1-3 chaining, later
  `START_EPOCH`, missing checkpoint, failure paths, and logging behavior.
  Verification: focused wrapper/split-validation tests **14 passed**, full
  `pytest` **137 passed, 7 warnings**, scoped `ruff` passed, remote syntax/content
  check passed, and independent QA passed. Pod is idle; no training is active.
- **Chronological-resume QA follow-up:** re-reviewed the wrapper and confirmed
  epoch 2 resumes from `epoch_1.pth`, epoch 3 from `epoch_2.pth`, epoch 4 from
  `epoch_3.pth`, and so on by rewriting `last_checkpoint` before each resumed
  segment and passing `--cfg-options load_from=None`. Strengthened the executable
  fake-tool test so it fails if `--resume` is followed by a checkpoint path,
  directly guarding against the earlier MMOCR CLI mistake. Final local checks:
  focused wrapper/split-validation tests **14 passed**, full `pytest` **137
  passed, 7 warnings**, scoped `ruff` passed. Remote syntax/content checks passed
  after syncing the strengthened test; the pod remains idle with no active tmux
  training session.
- **Seqfix3 completed and checkpoint candidate selected:** final 16-epoch
  validation selected
  `training/checkpoints/ocr/mmocr_sar_clean_text_fulltrain_splitval64_lr5e-5_16ep_seqfix3/epoch_13.pth`
  as the main OCR checkpoint candidate by exact `word_acc=0.6983` and
  symbol-insensitive `word_acc=0.8057`. Epoch 14 was best by `char_recall`
  (`0.7852`) and epoch 11 by `char_precision` (`0.8321`), but epochs 15-16 did
  not beat epoch 13 on word accuracy.
- **Long OCR crop splitting prepared:** added deterministic long-text crop
  splitting under `training/data/ocr_crop_split.py`, opt-in
  `rec_clean_text_split` MMOCR export support, `phase0 export-ocr-split`,
  `phase0 audit-ocr-rec`, and `phase0 prepare-sar-split-run`. The split export
  writes `split_report.json` per split and keeps baseline exports unchanged.
- **Prepared next SAR diagnostic workdir on pod:** generated
  `training/checkpoints/ocr/mmocr_sar_clean_text_split_from_epoch13_lr2p5e-5_5ep/`
  from seqfix3 `epoch_13.pth` without launching training. Remote metadata:
  train `127759` samples (`106` originals split into `219` chunks), val `16050`
  samples (`12` originals split into `24` chunks), test `15909` samples (`10`
  originals split into `20` chunks), and `0` remaining labels over threshold.
  Validation split summary is now short `16050`, long `0`; the wrapper skips
  long validation cleanly when `LONG_COUNT=0`.
- **Verification:** local CLI import/help passed; focused OCR split/export/
  wrapper tests **39 passed**; full `pytest` **145 passed, 7 warnings**; wrapper
  `bash -n` passed; scoped `ruff` passed. Independent QA re-ran the same checks
  and passed. Remote import and wrapper syntax passed; remote pytest was not run
  because the pod training venv lacks `pytest`.
- **Split-crop SAR diagnostic launched:** initial startup exposed and fixed two
  continuation issues before epoch 1 completed: SAR config generation now uses
  the requested `lr=2.5e-5`, and split-run configs use the original
  `training/data/processed/mmocr/rec/train/dict.txt` dictionary so
  `seqfix3/epoch_13.pth` loads without decoder size mismatch. Local focused
  tests **26 passed**, full `pytest` **145 passed, 7 warnings**, scoped `ruff`
  passed, and independent QA passed for the fix. Relaunched tmux session
  `sar_split_epoch13_5ep`; startup verified no size mismatch, `lr=2.5000e-05`,
  and GPU active.
- **Split-crop SAR fast validation fix:** stopped slow epoch 1 validation after
  observing SAR still decoding with `max_seq_len=128` and eval batch `32`.
  `prepare_mmocr_sar_split_run` now generates split diagnostic SAR configs with
  `max_seq_len=split_threshold` (`64` for this run), eval batch `48`, and a
  `validation_short.py` config so an already-saved checkpoint can be tested
  without retraining the epoch. Synced to pod, regenerated the diagnostic
  workdir while preserving `epoch_1.pth`, launched fast validation for epoch 1,
  and chained continuation from epoch 2 through 5. Fast validation is active in
  tmux session `sar_split_epoch13_5ep`; observed progress improved to
  `Epoch(test) [100/335] time=2.1607s/batch` versus the previous
  `Epoch(val) [100/502]` at about `5.55s/batch`. Local focused tests
  **27 passed**, full `pytest` **146 passed, 7 warnings**, scoped `ruff` passed,
  and independent QA passed.
- **OCR optimization plan implemented:** added
  `training/ocr/model_dossier.py` for a concise current-model JSON dossier,
  crop-boundary audit and punctuation-canonicalized metrics in
  `training/ocr/eval.py`, and an opt-in projection-valley split mode in
  `training/data/ocr_crop_split.py`. The CLI now exposes
  `ocr-model-dossier`, `audit-ocr-crops`, `eval-ocr-canonical`, and
  `export-ocr-split --split-mode projection`. The plan file was not edited.
- **Remote OCR reports:** synced the implementation to the RunPod training copy.
  Generated `training/checkpoints/ocr/current_model_dossier.json`, a seqfix3
  `epoch_13.pth` crop-boundary audit (`668 / 15909` high-expansion candidates),
  and canonical punctuation metrics (`raw_exact=0.7204`,
  `canonical_exact=0.7579`) under the existing held-out eval directory.
- **Projection split-v2 export and eval:** exported non-destructive
  `training/data/processed/mmocr/rec_clean_text_split_v2/` with projection
  splitting. Counts: train `127712` samples (`62` originals split into `128`
  chunks, `44` still over threshold), val `16045` samples (`7` into `14`, `5`
  still over threshold), test `15904` samples (`5` into `10`, `5` still over
  threshold). Seqfix3 `epoch_13.pth` on split-v2 scored `word_acc=0.7206`,
  `word_acc_ignore_case_symbol=0.8259`, `char_recall=0.8047`,
  `char_precision=0.8418`; canonical exact reached `0.7581`.
- **Retraining decision:** do not launch another SAR continuation yet. Split-v2
  is a tiny improvement and slightly reduces truncation, but remaining issues are
  dominated by character substitutions and crop-boundary/high-expansion errors.
  Next Track B OCR work should inspect `crop_boundary_audit.json`, improve
  detection/crop geometry, and keep punctuation canonicalization as a measured
  postprocess before any model promotion.
- **Verification:** focused OCR tests **25 passed**, full `pytest` **152 passed,
  7 warnings**, source/test `ruff` excluding generated checkpoints passed, and
  independent QA passed. Full `ruff check .` still fails on pre-existing
  generated checkpoint config line-length issues under
  `training/checkpoints/detection/`.
- **OCR crop-audit follow-up:** inspected the top crop-boundary audit samples via
  an enriched report/contact sheet. The dominant failure is not padding but
  label/crop mismatch: large speech bubbles or full text columns labeled with
  short substrings such as `ああ`, `と`, or `東海道`.
- **Runtime punctuation postprocess:** Track A OCR provider outputs now pass
  through `canonicalize_ocr_punctuation` in `image_translator/providers/ocr.py`.
  This applies the measured dash/wave/quote/repeated punctuation cleanup without
  wiring any Track B SAR checkpoint into the app.
- **Audit-filtered held-out diagnostic:** added
  `filter_textrecog_annotation_by_audit` and the CLI command
  `filter-ocr-audit-candidates`. Filtering the split-v2 held-out annotation by
  audited `possible_extra_text` candidates removed `545` samples and kept
  `15359`. The same seqfix3 `epoch_13.pth` checkpoint then scored
  `word_acc=0.7462`, `word_acc_ignore_case_symbol=0.8447`,
  `char_recall=0.8047`, `char_precision=0.8697`, and canonical exact `0.7849`.
  The possible-extra-text bucket dropped from `552` to `7`.
- **Cleanup filter note:** added an opt-in `filter_short_text_large_crop` cleanup
  option and `export-ocr-split --filter-short-label-large-crop`, but a full
  train/val/test image-inspection export was too slow for this iteration and was
  stopped. Use audit-list filtering for immediate diagnostics; optimize full
  export/quarantine-list generation before using it for retraining.
- **Verification update:** local full `pytest` **156 passed, 7 warnings**, scoped
  `ruff` passed, focused OCR tests passed, and independent QA passed. QA also
  confirmed Track A OCR defaults remain MangaOCR/Paddle and no SAR checkpoint was
  promoted.
- **OCR quarantine workflow:** added metadata/header-only quarantine helpers in
  `training/ocr/eval.py` and CLI commands `build-ocr-quarantine-list` /
  `filter-ocr-quarantine-list`. The workflow flags short labels on large crops
  from MMOCR annotation text plus image dimensions, avoiding the slow pixel
  density scan from the earlier full-export attempt.
- **Quarantine split diagnostics:** generated conservative split-v2 quarantine
  lists (`max_text_length=4`, `min_area=6000`) on the pod: train `2195/127712`,
  val `279/16045`, test `288/15904`. Seqfix3 `epoch_13.pth` on the conservative
  filtered test scored `word_acc=0.7285`, symbol-insensitive `0.8314`, and
  canonical exact `0.7659`.
- **Tuned quarantine diagnostic:** a held-out threshold sweep selected
  `max_text_length=6`, `min_area=6000` as a better bounded test rule. Generated
  filtered annotations under
  `training/data/processed/mmocr/rec_clean_text_split_v2_quarantine_len6_area6000_filtered/`.
  Counts: train `5301/127712` quarantined, val `681/16045`, test `669/15904`.
  Seqfix3 `epoch_13.pth` on the tuned filtered test scored `word_acc=0.7356`,
  `word_acc_ignore_case_symbol=0.8358`, `char_recall=0.8057`,
  `char_precision=0.8584`, and canonical exact `0.7729`; possible-extra-text
  errors dropped to `281`.
- **Verification update:** local full `pytest` **158 passed, 7 warnings**, scoped
  `ruff` passed, focused OCR tests **16 passed**, and independent QA passed.
- **SAR quarantine review artifacts:** executed Phase 1 of `Train-SAR.md` by
  generating review contact sheets and JSON templates from the tuned quarantine
  lists. Artifacts are under
  `model-fine-tune/training/reports/ocr_quarantine_review_len6_area6000/` and on
  the pod at `training/reports/ocr_quarantine_review_len6_area6000/`. The bundle
  covers 100 train, 50 val, and 50 test candidates with ranked top-area and
  very-short-label samples. No SAR training was launched because review
  decisions remain unfilled and the plan requires the 80% true-positive review
  gate before continuation training.
- **SAR quarantine first-pass review decision:** filled the generated review
  JSON with first-pass visual classifications and wrote
  `first_pass_visual_review_summary.json`. The tuned rule failed the Phase 1
  gate: train true-positive rate `49.0%`, val `44.0%`, test `40.0%`, overall
  `45.5%` (`91/200`). Most false positives are valid short/large crops such as
  `OLランチ`, single SFX/title crops, punctuation, and one-character crops. Do not
  train SAR on
  `rec_clean_text_split_v2_quarantine_len6_area6000_filtered`; refine the rule
  before building another cleaned dataset candidate.
- **Interactive SAR quarantine reviewer:** added a local Tkinter/Pillow utility
  launched with `python -m training.ocr.quarantine_review_app --review-root
  training/reports/ocr_quarantine_review_len6_area6000`. It displays each crop
  beside its label/metadata, supports button clicks and K/R/S/D shortcuts for
  `keep`, `needs_relabel`, `needs_split`, and `drop`, and persists updates to
  per-split JSON plus combined summaries/manifest. Individual crop images are
  used when present; otherwise the tool extracts the crop tile from the generated
  contact sheets. Verification: focused reviewer tests **6 passed**, full
  `pytest` **164 passed, 7 warnings**, scoped `ruff` passed, app `--help`
  passed, and independent QA passed after headless `ReviewSession` coverage was
  added for the apply/save/advance workflow.
- **Reviewer label display fix:** updated the quarantine reviewer to display
  actual Japanese/Chinese labels instead of contact-sheet ASCII escape text. The
  side panel now decodes unicode-escape tokens, preserves normal UTF-8 labels,
  chooses a CJK-capable Tk font when available, and crops the contact-sheet image
  band tightly enough to exclude the `label_u=...` metadata strip. Verification:
  focused reviewer tests **7 passed**, full `pytest` **165 passed, 7 warnings**,
  scoped `ruff` passed, app `--help` passed, and independent QA confirmed sanity
  output `第一話`, `第一話`, `汉字`.
- **Reviewer label normalization follow-up:** normalized `text` through the
  decoder when loading `review_items.json` and removed the diagnostic unicode
  escape line from the UI metadata, so escaped JSON labels no longer appear as
  `Label: \u...` in the side panel. Verification: focused reviewer tests
  **8 passed**, full `pytest` **166 passed, 7 warnings**, scoped `ruff` passed,
  app `--help` passed, and independent QA confirmed `val-001` displays
  `早乙女真希志`.
- **Reviewer CJK font rendering follow-up:** the prominent side-panel label now
  renders as a PIL image using a discovered CJK font file, including Windows
  fonts under `/mnt/c/Windows/Fonts` such as `YuGothM.ttc`, instead of relying on
  Tk text glyph support. This addresses WSL/Tk cases where decoded Japanese text
  still appears incorrectly. Verification: focused reviewer tests **9 passed**,
  full `pytest` **167 passed, 7 warnings**, scoped `ruff` passed, app `--help`
  passed, and independent QA confirmed the sanity render selected
  `/mnt/c/Windows/Fonts/YuGothM.ttc` with image size `(220, 72)`.
- **Human quarantine review result:** user completed all 200 selected review
  decisions in the interactive SAR quarantine reviewer. Final counts: train
  `50 keep / 49 needs_split / 1 drop`, val `28 keep / 21 needs_split /
  1 needs_relabel`, test `28 keep / 21 needs_split / 1 needs_relabel`.
  True-positive gate rates are train `50.0%`, val `44.0%`, test `44.0%`,
  overall `47.0%` (`94/200`). The tuned `max_text_length=6`, `min_area=6000`
  metadata quarantine rule fails the 80% Phase 1 gate; do not train SAR on
  `rec_clean_text_split_v2_quarantine_len6_area6000_filtered`. Next work is
  quarantine rule refinement to reduce false positives.
- **Refined quarantine rule proposal:** analyzed `keep` vs true-positive
  decisions from the 200 reviewed candidates. False positives skew toward valid
  longer labels and repeated logo/title/SFX crops (`OLランチ` was `33/33 keep`);
  true positives skew toward one-character labels and smaller/medium multi-text
  crops. Best practical reviewed-sample rule is precision-first:
  (`text_length <= 1 and area >= 6000 and aspect_ratio >= 1.2`) OR
  (`text_length <= 4 and area >= 10000 and aspect_ratio <= 2.0`), with
  `OLランチ` allowlisted if still selected. On the reviewed sample this selected
  `69/200`, with `60` true positives and `9` keeps (`86.96%` precision). Next
  step is to regenerate full train/val/test quarantine lists on the pod and
  review a new candidate bundle before any SAR continuation.
- **Refined quarantine lists and review bundle:** added named OCR quarantine
  rules plus the fast `refine-ocr-quarantine-list` path, then derived
  `shortchar_or_lowaspect_shortlabel_v1` from the existing tuned quarantine
  lists on the new pod. Candidate counts: train `618/127712`, val `79/16045`,
  test `71/15904`; `OLランチ` is allowlisted. Generated a new review bundle at
  `model-fine-tune/training/reports/ocr_quarantine_review_shortchar_or_lowaspect_shortlabel_v1/`
  with 100 train, 50 val, and 50 test items. Verification: focused OCR tests
  **18 passed**, full CPU-only `pytest` **169 passed, 7 warnings**, and scoped
  `ruff` passed. No SAR continuation or filtered training dataset was launched.
- **Refined quarantine human review result:** user completed all 200 decisions
  for `ocr_quarantine_review_shortchar_or_lowaspect_shortlabel_v1`. Final
  counts: train `1 drop / 23 keep / 17 needs_relabel / 59 needs_split`, val
  `8 keep / 2 needs_relabel / 40 needs_split`, test
  `16 keep / 3 needs_relabel / 31 needs_split`; overall `153/200` true
  positives (`76.5%`). The rule fails the 80% gate, so do not build a filtered
  dataset or launch SAR continuation. The single-character bucket is strong
  (`90.9%` true positive), but the short-label low-aspect bucket is weak
  (`72.4%`); next work is another refinement focused on that bucket/test split.
- **Refined quarantine v2 rule:** tightened the second refined bucket to
  `text_length <= 4`, `area >= 10000`, `aspect_ratio <= 1.6` while keeping the
  strong single-character bucket unchanged. Added the named rule
  `shortchar_or_lowaspect_shortlabel_v2`; `refine-ocr-quarantine-list` now
  defaults to v2. Candidate counts: train `444/127712`, val `50/16045`, test
  `49/15904`. Reusing the completed v1 review decisions, v2 passes the gate on
  the selected subset: train `82.5%`, val `84.8%`, test `80.0%`, overall
  `82.4%` (`122/148`). Verification: focused OCR tests **19 passed**, full
  CPU-only `pytest` **170 passed, 7 warnings**, and scoped `ruff` passed.
  Independent QA reran the same checks, confirmed the CLI default, and matched
  the generated counts/projection. Next work is to build the v2 filtered dataset
  candidate and run diagnostics before any longer SAR continuation.
- **V2 filtered OCR dataset + held-out diagnostic:** built
  `rec_clean_text_split_v2_quarantine_shortchar_or_lowaspect_shortlabel_v2_filtered`
  on the pod. Counts: train `127268` kept / `444` filtered, val `15995` kept /
  `50` filtered, test `15855` kept / `49` filtered. Evaluated seqfix3
  `epoch_13.pth` on the v2-filtered held-out test: `word_acc=0.7225`,
  `word_acc_ignore_case_symbol=0.8278`, `char_recall=0.8049`,
  `char_precision=0.8454`, `canonical_exact=0.7601`. Error buckets still show
  `515` possible-extra-text cases and `629/15855` crop-boundary audit flags. The
  diagnostic is a small positive move from unfiltered split-v2 (`word_acc=0.7206`,
  `canonical_exact=0.7581`), but far weaker than direct audit filtering
  (`word_acc=0.7462`, `canonical_exact=0.7849`). No long SAR continuation was
  launched; next training step should be only a short v2-filtered continuation
  diagnostic, followed by eval on both unfiltered and v2-filtered held-out tests.
- **Short v2-filtered SAR continuation diagnostic launched:** created
  `training/checkpoints/ocr/mmocr_sar_v2_filtered_from_epoch13_lr2p5e-5_3ep/`
  with three epoch configs from seqfix3 `epoch_13.pth`, LR `2.5e-5`, batch size
  `16`, and split validation (`15990` short / `5` long). Launched tmux session
  `sar_v2_filtered_diag_3ep`; startup is healthy with checkpoint loaded and
  epoch 1 training active (`[1][1300/7955]`, `loss_ce=0.6115`, GPU ~98%). Next
  step after completion is to evaluate resulting checkpoints on both unfiltered
  split-v2 and v2-filtered held-out tests before deciding on any longer SAR run.
- **Short v2-filtered SAR continuation completed:** pod is idle, no tmux sessions
  are running, and checkpoints `epoch_1.pth`, `epoch_2.pth`, `epoch_3.pth` exist
  under `mmocr_sar_v2_filtered_from_epoch13_lr2p5e-5_3ep/`. Combined validation:
  epoch 1 `word_acc=0.6990`, symbol `0.8041`, char precision `0.8213`; epoch 2
  `word_acc=0.6966`, symbol `0.8039`, char precision `0.8177`; epoch 3
  `word_acc=0.6972`, symbol `0.8038`, char precision `0.8254`. This did not
  beat the previous seqfix3 validation baseline on exact/symbol word accuracy.
  Lightweight logs/metrics/configs were synced locally. Next work is held-out
  eval for epochs 1-3 on both unfiltered split-v2 and v2-filtered held-out tests;
  do not launch longer v2-filtered SAR training unless held-out eval proves a
  gain.
- **Audit-filtered dataset + SAR diagnostic + held-out eval (2026-07-02):**
  built full split-v2 audit-filtered dataset at
  `rec_clean_text_split_v2_audit_filtered/` (train kept `127703`, val `15484`,
  test `15359`; filter bucket `possible_extra_text`). seqfix3 `epoch_13.pth`
  on audit-filtered test: `word_acc=0.7462` vs unfiltered `0.7206` (diagnostic
  only). Short SAR diagnostic from `epoch_13` on audit-filtered train/val
  (`mmocr_sar_audit_filtered_from_epoch13_lr2p5e-5_3ep/`, 3 epochs) completed;
  best audit-filtered **val** word_acc `0.7216` (epoch 2). Unfiltered held-out
  promotion eval: epoch 1 `0.7179`, epoch 2 **`0.7203`**, epoch 3 `0.7186` vs
  baseline **`0.7206`** — none beat baseline. **Decision:** keep seqfix3
  `epoch_13.pth`; do not promote audit-filtered or v2-filtered SAR checkpoints.
  Pod verified idle; safe to stop. Next: train-set quarantine from audit labels,
  or detection/crop/punctuation levers — not another SAR continuation without
  held-out gain.
