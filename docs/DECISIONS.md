# Decisions

Log of project-level decisions: what was decided, why, and what it commits us
to. Newest first. `PLAN.md` is the original spec (read-only for agents);
where a decision here contradicts it, this file and `docs/PROGRESS.md`
describe the current reality until the user updates `PLAN.md`.

Each entry: **Status** (Decided / Open / Superseded), **Context**,
**Decision**, **Consequences**.

---

## D13 — Custom OCR model: trained from scratch, compared with MangaOCR

**Status:** Decided (2026-12-29, user). **Target met 2027-01-01.** Continues D9; replaces D2's "no
custom training" for OCR.

- **Goal:** our own OCR model that matches MangaOCR: at most 3.6 % character errors on
  the 200 test pages and no worse on hard text (not measured yet).
- **From scratch**, as with the detector, since fine-tuning gave poor results in summer.
- **MangaOCR is the only model we compare against.** The three newer models of the draft
  plan are not run; Baberu stays a fallback idea if the trial falls well short.
- Sound effects stay on the page; the model needn't read them.
- **Labels MangaOCR misreads are kept** as hard examples, not deleted: they are mostly right.
- **Heavy tests run on the pod**, not on the user's computer (7.6 GB RAM).
- **Text sources for drawn blocks (user, 2026-12-29): Aozora Bunko and Tatoeba**, plus our
  own Manga109 training labels redrawn in other fonts.
  - Aozora Bunko: works out of copyright may be copied, shared and adapted, also
    commercially; we use the cleaned copy `globis-university/aozorabunko-clean` (CC BY 4.0),
    modern spelling only. Tatoeba: CC BY 2.0 FR. Neither names AI training; we rely on
    their broad terms. Copyright expiry follows Japanese law.
  - Not used: Japanese Wikipedia (its share-alike rule could clash with D12) and CC-100
    (web text, no licence for the pages themselves). Reconsider if the trial shows a
    need for more modern text.
  - The credits in `THIRD_PARTY_MODELS.md` must ship with any weights trained on them.
- Order: clean labels (done), synthetic text (done), a small trial (done), then the full run.
- **Full run on a B300 pod (user, 2026-12-31)**, planned for 2027-01-01; the user starts the
  pod. 4090 pods run tests only. The user wants the B300 fully used (memory, power up to 1,100 W):
  the batch is chosen with `python -m training.ocr benchmark`. Power can't be set, only
  approached by keeping the GPU busy.
- **Result (2027-01-01):** 1.99 % on the 200 test pages (MangaOCR 3.59 %) and 11.4 % on the
  hard text (MangaOCR 26.6 %). Details: `docs/features/ocr-model-training.md`, "Full run".
- **Our model is the app's default OCR (user, 2027-01-01)**, ahead of MangaOCR, which stays
  as the other choice. **Built 2027-01-01** as "Inksight OCR" (`docs/features/ocr.md`): ONNX
  Runtime on the CPU, MangaOCR as fallback. A MangaOCR saved in older settings is switched
  once, since it was the only choice. `LICENSE` names the weights.
- **Hard-text target measured (2026-12-31):** MangaOCR 26.6 % on the user's 239 checked
  hard blocks; ours must not do worse.
- The weights fall under D12 (non-commercial), with the same accepted Manga109 risk (user,
  2027-01-01).
- Background: `docs/spikes/2026-12-27-ocr-model-plan.md`.

---

## D12 — Inksight weights: open, non-commercial / research use only

**Status:** Decided (2026-12-26, user).

### Context

Inksight 4 was trained on the full Manga109, whose readme says "academic purposes
only", no commercial use and no transfer of the data. It says nothing about
trained models. Manga109-s (87 books) explicitly allows publishing trained models
with credit; CTD was trained on that version.

### Decision

- Inksight is an open-weights model for **non-commercial / research use only**
  (CC BY-NC 4.0). The code stays MIT (D3). Both are stated in `LICENSE`.
- The user wants to distribute it with the app.

### Consequences

- D3 rule 2 (weights never bundled) still holds for other people's models. A
  release package may include Inksight weights together with `LICENSE`. Weights
  are still never committed to git. Done for Linux (2026-12-26), not published:
  `docs/features/release-package.md`.
- The package must hold no GPL-only library, and a licence text for everything in it. The
  build checks this, except for C/C++ code compiled into other libraries (by hand).
- An app package that includes Inksight can't be sold as it is.
- **Known risk, accepted by the user:** whether "academic purposes only" allows
  publishing a model trained on the full dataset is not stated. Asking the
  Manga109 team, or retraining on Manga109-s, would settle it. Accepted for
  Inksight OCR as well (user, 2027-01-01).

---

## D11 — Byproducts live in `image-translator-runs/`

**Status:** Decided (2026-12-25, user).

### Context

Checkpoints and galleries were spread over `~/datasets/manga109-detector/`.
On 2026-12-25 the user had them moved next to the repo.

### Decision

All byproducts of this project go in `mythings/image-translator-runs/`
(`../image-translator-runs/`). The rule is in `CLAUDE.md`, "Working
conventions".

### Consequences

- The Manga109 dataset and the training data built from it stay in
  `~/datasets/manga109-detector/` (D9: outside OneDrive).
- Evaluation outputs made before this rule are still under
  `~/datasets/manga109-detector/runs/`.

---

## D10 — Custom text detector: plan (in progress)

**Status:** Decided (2026-12-19), except how the weights reach users. Builds on
D9 (training deferred, restarts from raw Manga109).

### Context

The user started planning the first custom model: text detection, trained
on the local full Manga109 v2026 release (109 books, 10,619 two-page spread
images of 1654x1170, 159,598 text boxes with transcriptions, 63,726 COO SFX
polygons, no pixel-level text masks). A sample of 5,309 boxes over 327
images found about 84% of text on plain white backgrounds and 16% on
art or screentone.

### Decided

- **Model outputs: boxes + pixel text mask** (option B of boxes only /
  boxes + mask / boxes + mask + lines). It is a drop-in replacement for
  CTD's `detect_with_mask`. Design: shared backbone (ResNet-34 class) with a
  feature pyramid, an anchor-free box head and a U-Net-style mask head.
  The backbone is shared so a line head can be added later without
  starting over. Written from scratch with permissive libraries only (D3:
  no CTD code, no Ultralytics/AGPL). Export to ONNX that runs in `cv2.dnn`.
- **Training code lives in `training/` in this repo** (MIT). The dataset,
  generated labels and checkpoints are never committed.
- **Compute: a rented GPU** (e.g. RunPod) for training runs. The local
  RTX 3060 Laptop (6 GB) is for small smoke runs only.
- **Dialogue only, no SFX for now** (2026-12-19). Train on Manga109's text
  boxes, which cover dialogue, thoughts and narration. COO's sound-effect
  outlines are not used yet. Only 68 of 61,465 COO regions overlap a
  Manga109 text box, so the model will learn to treat SFX as background, as
  CTD does today. An SFX class can be added later.
- **Mask labels** (2026-12-19). Manga109 boxes only say where text is, not
  which pixels are ink (the median box is ~15% ink), so masks are made:
  - *Auto masks on real pages:* inside each Manga109 box, split dark from
    light (Otsu) and drop shapes that continue outside the box (bubble
    borders). Shapes that only touch the edge are letters and must be kept:
    a first try that dropped every edge-touching shape also removed real
    letters. Then a quality check on the background. Boxes that pass give
    their mask. Boxes that fail are marked "don't know" (ignored by the
    mask loss, still used for boxes). Outside boxes = not text.
  - *Synthetic pages:* Japanese text drawn with open-licence fonts onto
    text-free Manga109 areas (vertical/horizontal, sizes, outlines, hollow
    letters, tilt, furigana), giving exact masks, mostly on busy art where
    auto masks fail.
  - *Test set:* ~200 real pages hand-corrected by the user (start from the
    auto mask, fix with a brush), never trained on; used to score the
    model and CTD on the same pages.
  - *No CTD pseudo-labels:* they would copy CTD's errors and depend on
    weights with an unclear licence.
- **The Manga109 folder is git-ignored** (`.gitignore`, 2026-12-19): its
  licence is academic-only with no transfer to third parties, and the repo
  is public.
- **Test-set review fixes (2026-12-20):** after the user's review, the user
  chose to fix only the screentone left in masks. Claude removes single
  tone dots automatically and sends those pages back for the user to
  re-check. A cleaning step may only remove shapes smaller than a letter
  fragment (under 12 px); it must never delete letters.
- **Test set accepted as it is (2026-12-20):** after the third pass on the
  10 re-opened pages, the user said the test set is good for now and moved
  on to training. All 200 pages are `approved`. Known flaws: broad round
  paint over letters on about 12 pages, and leftover tone dots in about 6
  boxes. The ink-only brush and blob shrinking that were offered were not
  done.
- **Training on RunPod, test run included (2026-12-20):** the user chose
  RunPod for both the smoke run and the full run, after being told Manga109
  says "no transfer to third parties". Only the train and val splits were
  uploaded; the test books stay local. The pod has no persistent volume, so
  results are copied off as soon as a run ends, and the Manga109 data is
  deleted from the pod when training is finished.
- **Model and training setup (2026-12-20):** ImageNet ResNet-34 (one grey
  channel) + FPN, anchor-free box head on strides 8/16/32 with levels by a
  box's short side (40/96 px), U-Net mask head; 768-px crops of pages at
  about 1024 px on the long side; AdamW 1e-3, batch 32, 30 epochs; `best.pt`
  by mean of box F1 and mask F1 on 300 val pages. ONNX is accepted only if
  `cv2.dnn` matches PyTorch. On the B300 pod, training uses a PyTorch 2.14 +
  CUDA 13 venv: the image's PyTorch 2.8 had no B300 kernels and ran ~8×
  slower in real training.
- **Backbone comparison (user, 2026-12-26):** train RegNetX-3.2GF and a new
  ResNet-34 the same way, from ImageNet weights. Inksight 4 is not a fair
  baseline, since it started from det-v3. Try both at once on the B300 and
  batches up to 128; the benchmark decides. Both always get the same settings.
  - **Result (2026-12-27):** batch 64, one model after the other: side by side
    does only about 91 % of the work in the same time. Don't benchmark this
    setup again (user): `training/README.md`, "Tested B300 setup".
  - **Second seed only if the results are close** (user, 2026-12-27).
  - **Inksight 4 stays the model (user, 2026-12-27).** From the gallery, the user finds the
    new ResNet-34 good but inferior to Inksight 4, and improvable later. Both new
    models are archived; what to do with them is decided later.
  - **RegNetX is the candidate for more training (user, 2026-12-27),** if and when the
    models are to be improved: in the gallery it finds some hard text that the other two
    miss. On the hard-case set it is clearly best (over 5 points) of our three on 3
    of 61 pages, to look at first:
    `PrismHeart__000_L`, `HarukaRefrain__081_L`, `HinagikuKenzan__000_R` (new
    ResNet-34: 12 pages, Inksight 4: 7). Its text left on synthetic hard pages was
    lowest in the last round, so it may not have finished learning.
- **`train` extra pins `onnx<1.18`:** newer onnx needs protobuf 6+, which
  breaks the Google libraries the app's cloud providers use.
- **det-v2: fine-tune for missed text, full set of fixes (2026-12-20).**
  The user saw det-v1 skip text that should be masked (e.g.
  `PrismHeart__088_L`) and asked to focus on missed text. Cause found:
  Manga109 leaves much handwriting and many titles unboxed, and the labels
  called them background. The user chose the full set of fixes over the
  "don't know" change alone:
  - text det-v1 finds outside Manga109 boxes becomes **"don't know"**
    (ignored by the mask and box-score losses), never a text label; COO
    sound effects stay background; made with our own checkpoint, not CTD
    (so the "no CTD pseudo-labels" rule holds);
  - hard pages repeated; more handwriting, big titles and decorated fonts
    in synthetic pages; recall-leaning mask loss; fine-tune from det-v1
    (`--init-from`); `best.pt` picked by `score_v2` (box F1, 1-px-tolerant
    mask F1, block recall).
  Hints are made locally (no Manga109 page leaves the machine for this);
  only the hints file goes to the pod with the train/val data. The user
  starts a new pod for the run; the old one is not reused.
- **det-v2 is the best checkpoint (2026-12-20).** After the gallery check
  (more labelled ink marked on 33 of 35 hand-checked pages, worse on none)
  the user agreed det-v2 replaces det-v1: more aggressive is better for
  erasing. Next goal set by the user: raise precision (fewer extra boxes
  and stray marks) without losing that recall, measured against CTD.

- **Next goal: a cleaner erase, judged by the erase check (2026-12-20).**
  The user said extra boxes are acceptable; what matters is less ink left
  after the app's erase step. Targets: ink left ≤ CTD's 0.83 % with no
  more than ~3,550 erased art pixels per page (CTD's), on all val pages,
  plus the gallery. The furigana fix was dropped (98 of 16,970 found
  blocks, 0.17 % of their ink).
- **det-v3: fine-tune for shouts, titles and odd letters (2026-12-20/21).**
  The user approved det-v3: det-v2 hints, synthetic shouts, titles,
  pattern-filled and white-on-black letters, fine-tune from det-v2. Work
  split chosen by the user: code locally, kept in sync with the pod; long
  runs (full test suite, hints, synthetic pages, training, erase checks)
  on the pod so the local machine stays usable. Code reaches the pod by
  git (clone + a bundle of unpushed commits), never by pushing unverified
  work. Hints were made on the pod this time; the user approved uploading
  the 87 training books' `annotations_COO` files (never the test books').
- **det-v3 result (2026-12-21).** Ink left 0.87 % / 3,569 stray px per
  page at box threshold 0.3 (det-v2 1.06 % / 3,188; CTD 0.83 % / 3,554):
  18 % less ink than det-v2, stray level with CTD, just short of CTD on
  ink. Recommended as the new best checkpoint (`best.pt`, epoch 5) over
  det-v2; the user moved to wrap-up after seeing the numbers and gallery.
  Next idea (not started): an app-side erase rule for partial masks,
  measured with the erase check before any app change.
- **Backups on the pod's `/workspace` volume (2026-12-21).** The user asked
  to back up code, checkpoints, scripts and logs there, and then also the
  Manga109 train/val pages, masks, training-book COO files and hints, and
  will remove the Manga109 part themselves later. Test books are not on
  the pod and stay local.
- **Detection plan after det-v3 (2026-12-21).** The user agreed the order:
  (1) measure the partial-mask erase rule with the erase check, (2)
  settle the test-set flaws, (3) full det-v3 vs CTD comparison on the
  test pages (boxes, mask, erase, OCR error, CPU speed), (4) add our
  detector to the app if it wins, else det-v4. Step 1 is done: det-v3 +
  rule (ratio 0.2, dark 120) leaves 0.82 % ink vs CTD's 0.83 % but erases
  ~12 % more art; the rule hardly helps CTD. **On hold
  (user, 2026-12-22):** the rule stays out of the app for now. Keep its
  code (`Rule`, `fill_partial_masks`, `erase-check --partial-ratio`) so it
  can be measured again later, e.g. on det-v4; don't remove it as unused.
- **Hard-case set before det-v4 (2026-12-22).** After the rule gallery the
  user found the detectors weak on handwriting fonts (thin, crooked
  strokes; notes with arrows), outlined/two-tone titles and side text,
  which Manga109's boxes (and so our scores) don't cover. Decided:
  - build a ~60-page hand-checked hard-case set first (test-split pages
    plus the user's local samples), so det-v4 can be measured;
  - drafts only from Manga109 dialogue boxes plus a box + fill tool in the
    review tool, never from model output;
  - labels: whole letters including their outline; arrows and hearts that
    belong to a note are text; sound effects are not; side and editorial
    text counts as text (the app decides later whether to translate it);
  - det-v4 adds synthetic handwriting with thin and crooked strokes, loose
    arrows, harder outlined styles, side-text columns and bigger crops;
  - the partial-mask rule fills dark backgrounds of outlined titles, so it
    needs a background check before it can be considered for the app.
  - (2026-12-22, while checking the labels) laughter written out
    (「ぶぁっはっはっ」) and 「サン カーン」 (a bell) count as sound
    effects: no paint, no box, even where Manga109 boxed them.
- **`training/detection/` grouped into folders by function (2026-12-21).**
  The user asked for it: `dataset/`, `synthetic/`, `testset/`, `model/`,
  `train/`, `evaluate/`. Rule it sets: put new detection modules in the
  folder that matches what they do, and keep the command line
  (`python -m training.detection …`) stable across such moves.

- **Hard-case set scored (2026-12-22):** det-v3 leaves 25.6 % of the
  letter pixels, CTD 32.1 %; det-v3 finds more blocks, CTD's mask is far
  more complete inside its boxes. The erase check now reports
  `text_left_*` (all painted letters) next to `ink_left_*`; use the former
  on the hard set. Table in `docs/features/detector-training.md`.
- **Brush blobs trimmed in the hard set (user, 2026-12-22):** paint covers the
  letters, not the blank paper around them. Only real blobs changed, after a
  backup; both detectors were re-scored on the new labels. The user also chose
  outlined and two-tone title letters for det-v4 (built the same day).
- **det-v4 recipe (user, 2026-12-23):** 26,000 practice pages, 896 px crops;
  about 20 % of the training samples show pen-written notes, 13 % large
  lettering, 10 % printed paragraphs, 8 % side text. Real pages should not fall
  much below 40 %. Book covers, contents and publisher pages without labels are
  left out, because they teach that printed text is background.
- **det-v4 result (2026-12-23):** round 6 recommended (hard-set text left 18.7 %
  vs det-v3 25.6 %, CTD 32.2 %); confirmed by the user on 2026-12-25.
- **Rounds are picked by text left after erasing (2026-12-25).** The user asked to
  fix the training evaluation. `erase_score` (real + synthetic hard val pages,
  erased art as a limit at CTD's level) replaces `score_v2`, which ranked
  det-v4's rounds in reverse. Rules it sets: never pick a round on the 61
  hard-case pages, they are the final test; compare close rounds there and in a
  gallery before choosing one.

### Open

- How trained weights reach users: licence and packaging decided in D12; the
  packaging itself is not built yet (roadmap step 9).
- **Decided (2026-12-26):** round 6 is a selectable detector in the app, named
  **Inksight 4** (id `det_v4`); the OpenCV detector is shown as **Basic**. CTD
  stays the default and is Inksight's first fallback. It drops boxes with no
  marked letters. Listed only when its weights file is on the computer.
- **Settled (2026-12-26, user):** CTD stays the app's default detector.
- **Settled (2026-12-25):** flawed test pages. The user agreed to score the 5
  broad-paint pages on boxes and OCR only, and to ignore painted text that has
  no Manga109 box. The masks were not changed.

### Consequences

- Splits are by book (87 / 11 / 11, seed 109), not by page (lesson from D9).
- Built 2026-12-19 (steps 1–3):
  - The auto-mask quality check ended up stricter on art than the first
    estimate and looser on plain bubbles, so 96% of boxes pass, not ~84%.
    The failing 4% are mostly screentone, art or grey behind the text.
  - Generated data lives in `~/datasets/manga109-detector`, outside the
    repo and outside OneDrive. Fonts are cached in
    `~/.cache/image-translator-training/fonts`.
  - The full synthetic set is generated on the training machine.
  - The test set counts only pages the user has `approved`.
- A custom detector becomes the default only if it matches or beats CTD on
  the same held-out pages (box F1, mask quality, OCR error, CPU speed).
  Until then CTD stays the default.

---

## D9 — Custom models: deferred to the future, not ruled out

**Status:** Decided (2026-12-16). Amends D2.

### Context

D2 dropped custom training. On 2026-12-16 the user said the long-term vision
is to add custom models to the app later, and that everything will be
re-trained from scratch then. The user has recovered the raw Manga109
dataset locally for that work. The RunPod pod that still held the old
processed data, training code and checkpoints (~60 GB) was wiped the same
day at the user's request.

### Decision

Custom training is **deferred**, not abandoned. No training work happens
now; the app keeps running on upstream pre-trained models only. When
training restarts, it starts from scratch from the raw Manga109 data.

### Consequences

- No old checkpoints, processed exports or training code survive anywhere
  (local archive deleted 2026-12-09, pod wiped 2026-12-16).
- The raw Manga109 data stays outside the repo and outside OneDrive-synced
  project folders; it must never be committed (the repo is public, and
  Manga109's terms restrict commercial use, see D3).
- Lessons from the old run to carry over: split by **book**, not page, before
  trusting test metrics; version the OCR character dictionary with the
  checkpoint; promote a model only through the registry after it passes
  held-out gates.

---

## D8 — Fonts: use an installed font per target language; halo only when needed

**Status:** Decided (2026-12-15, while fixing the user's "Chinese shows as
boxes / English too thick" report)

### Context

The typeset stage drew with Pillow's built-in font unless a font sat in
`resources/fonts/`. That folder is empty because fonts aren't committed:
they're large and have their own licenses, and D3 keeps the repo free of
third-party assets. The built-in font has no CJK glyphs and no macron
letters. Separately, the style analyzer added a black outline to black text
in plain bubbles.

### Decision

- **Don't bundle fonts.** Use an **installed font** that covers the target
  language, checked glyph by glyph:
  - Chinese: Microsoft YaHei (every Windows), Noto Sans CJK SC, WenQuanYi
    and others.
  - English: Segoe UI, Arial, Noto Sans, DejaVu Sans and others, which
    include macron letters.

  `resources/fonts/` is an optional override.
- If no font can draw the target language, **say so to the user** in the
  job's "Done" message. Don't fail the job.
- The outline is a **halo in a contrasting colour**, drawn only when the
  restored background would make the text hard to read. It never thickens
  the text.

### Consequences

- Linux users need a CJK font installed for Chinese (README says how).
- Packaging (roadmap step 9) needn't ship fonts. A future bundled font
  must have a license that allows redistribution (e.g. OFL Noto) and its
  license file shipped with it.
- PLAN.md's "bundled font library" + style "auto_match" isn't built: fonts
  are picked by language coverage only. Recorded as drift in
  `docs/PROGRESS.md`.

---

## D7 — Glossary review UI: a window, a banner, replace on approve

- **Date:** 2026-12-15
- **Status:** Decided (user approved roadmap step 7 and its four defaults).

### Context

Since step 6 every page proposes glossary entries, and mid-confidence ones
(0.50–0.84) and clashes went to a JSON queue nobody could see. `PLAN.md`
("Glossary review UI") asks for a Settings → Series Glossary surface and an
"N pending glossary entries from this job" banner.

### Decision

- The glossary is managed in a **Series Glossary window** opened from a
  button in Settings **and** from the review banner (not a Settings tab).
- **Approving an entry that clashes with an existing one replaces the old
  translation** (keeping its id and aliases). Adding or editing an entry
  into a source text that already has a translation asks first.
- The banner also appears **when the job finishes**, so jobs without
  "Review before render" still surface new suggestions. It offers
  *Approve all new* (skips clashes) and *Review…*.
- **Out of scope:** alias/nickname linking and per-series honorific rules
  (`PLAN.md` "Alias linking", "Honorific / register policy").

### Consequences

- `PLAN.md`'s conflict policy ("never auto-overwrite") still holds for
  automatic writes; a user's approval now overwrites. Recorded as drift.
- The banner has no per-entry approve/reject; that lives in the window.
- The same suggestion is queued once, and the workspace serializes writes
  from the pipeline thread and the GUI.

---

## D6 — Translate one page per call; one optional review pass

- **Date:** 2026-12-14
- **Status:** Decided (user approved roadmap step 6 and its three defaults).

### Context

`PLAN.md` ("Translation pipeline", Rounds 16–17) makes the page the unit of
work but checks every bubble with three sequential QA passes (context,
grammar, naturalness) and a per-bubble retry. The code ran that chain plus a
glossary call for each bubble on its own: 5–9 LLM calls per bubble, 50–90 for
a 10-bubble page. That was slow on local models, costly on cloud APIs, and
each bubble was translated without seeing the bubbles around it, which hurts
Japanese (omitted subjects, tone).

### Decision

- **One JSON call per page** translates every dialogue bubble together, in
  reading order, and returns glossary candidates in the same reply.
- **One optional page review call** replaces the three QA passes. Flagged
  bubbles are retried once with feedback and re-reviewed; still failing →
  flagged for review. Default `auto`: **on for cloud providers** (Claude,
  OpenAI), **off for local models**; Settings can force `on`/`off`.
- **Broken JSON:** retry the missed bubbles in smaller batches, splitting in
  half when nothing usable came back; a single bubble that still fails gets a
  plain-text translate pass.
- The old per-bubble mode is **not a user setting**; the plain-text pass is
  the only per-bubble path left.

### Consequences

- 1–2 calls per page (4 when the review flags something).
- `PLAN.md`'s three sequential QA subagents, "all providers run the full
  subagent chain" and the ~4–5× cost note no longer match; recorded as drift
  in `docs/PROGRESS.md`.
- With review off (the local default) there is no QA pass; only low
  self-confidence or empty output flags a bubble.
- **Changed 2026-12-26 (user approved):** low self-confidence (below 0.5) also
  flags a bubble when the review ran and passed it. Before, a placeholder for
  unreadable text could be typeset without a flag.
- Glossary candidates use the translator's own confidence (no separate
  extraction call).

---

## D5 — big-LaMa (anime-manga) is the only model restorer

- **Date:** 2026-12-14
- **Status:** Decided (user approved the step 5 defaults).

### Context

`PLAN.md` lists LaMa MPE as the default restorer, with AOT and advimman
big-LaMa as alternates. D3 ruled out LaMa MPE (it needs GPL model code), and
none of the three had a GPL-safe model wired in, so they could only ever
fall back to OpenCV.

### Decision

- The default restorer is the **anime-manga big-LaMa** TorchScript model
  (`lama_manga`, MIT, downloaded on first use).
- `lama_mpe`, `aot` and `lama_large` are **removed** from the app and from
  Settings. Saved configs that select them load as `lama_manga`.
- `opencv_inpaint` stays as the selectable, weightless fallback.
- LaMa redraws text over art. Text on one flat colour is painted over with that
  colour instead (user, 2027-01-02): 8.5 s → 2.3 s per page on the CPU, and cleaner.

### Consequences

- `PLAN.md`'s restorer table and defaults no longer match; recorded as
  drift in `docs/PROGRESS.md`.
- PyTorch becomes a practical requirement for good text removal (it is
  already installed for MangaOCR).

---

## D4 — Commit as you go, push when the run ends

- **Date:** 2026-12-14
- **Status:** Decided (user).

### Context

Until now agents committed and pushed only when asked. That left finished
work sitting uncommitted, and one large commit mixed many unrelated changes.

### Decision

Agents commit **without asking** as soon as a piece of work looks good,
using **tiny, single-purpose commits with clear messages**. They **push once,
at the end of the run**.

### Consequences / rules

Full rule: `.claude/rules/git-workflow.md` (linked from `CLAUDE.md`).

1. "Looks good" for code means it imports, `ruff` is clean, and that piece's
   tests pass.
2. Stage files explicitly. Never commit weights, samples or secrets.
3. Push only after build-and-test, QA and docs are all done; fast-forward
   only. If the remote has diverged, stop and ask; never force-push.
4. Never push failing or unverified work. The GitHub repo is public.

---

## D3 — Stay MIT; use only GPL-safe model integrations

- **Date:** 2026-12-09
- **Status:** Decided. Sources, checksums and licenses verified by the
  2026-12-11 model spike (`docs/spikes/2026-12-11-model-spike.md`): both
  routes work, GO on both.

### Context

The two models we want for higher quality come from GPL-3.0 projects:
CTD (comic-text-detector) for detection and LaMa MPE (manga-image-translator)
for text removal. This project is MIT. Copying GPL code into an app and
distributing it makes the whole app GPL.

Licensing has three separate layers:

| Layer | Risk to MIT | Notes |
|---|---|---|
| **Code** (model definitions, post-processing) | High: copying it makes the app GPL | This is what we must avoid |
| **Weights** (`.onnx` / `.pt` files) | Unclear: unsettled whether weights are copyrightable or covered by a repo's GPL | Avoid redistributing them |
| **Training data** (Manga109) | Separate from GPL; applies on either route | Manga109's terms restrict commercial use; manga-ocr, CTD and likely the manga LaMa models were trained on it |

Options considered:

- **A. Stay MIT** with GPL-safe integrations (chosen).
- **B. Relicense to GPL-3.0** and reuse manga-image-translator code directly.
  Less work and no grey areas around code, but every fork must stay GPL.

### Decision

Stay **MIT**. Integrate models only in ways that copy no GPL code:

- **Detection:** CTD's **ONNX export**, run via OpenCV's `cv2.dnn` (OpenCV is
  already a dependency; no model code, no torch needed). We write our own
  post-processing (output tensors → boxes, orientation, text mask).
- **Text removal:** IOPaint's **anime-manga big-LaMa** TorchScript weights
  (**MIT** per the Hugging Face model card, confirmed 2026-12-11; IOPaint
  itself is Apache-2.0) loaded with `torch.jit.load`, instead of LaMa MPE
  (which needs GPL model code).

### Consequences / rules

1. **No code from comic-text-detector or manga-image-translator** is copied
   or adapted. Post-processing is written from the model's output format
   (tensor shapes and meaning), checked against real outputs from the spike.
2. **Weights are never committed or bundled** in the repo or the installer.
   They download on first run from the original source into
   `~/.cache/image-translator/models/`, with a checksum check.
3. Add **`THIRD_PARTY_MODELS.md`** (after the spike confirms sources):
   each model, source URL, license, and the Manga109 non-commercial note.
   The first-run download prompt links to it.
4. **OpenCV fallbacks stay**, so the app works if a user declines a download.
5. `PLAN.md`'s "Restoration: LaMa MPE (default)" will no longer hold once
   big-LaMa is wired; record that as drift in `docs/PROGRESS.md`.
6. Cost accepted: we write and maintain our own CTD post-processing, and
   lose LaMa MPE specifically (anime-manga big-LaMa should be close; the
   spike will confirm).

### Still open

- **Commercial use later?** Not decided. Doesn't change this decision, but
  the Manga109 terms would matter for any paid product or service.
- ~~Download on first run vs. bundling weights~~ — **confirmed by the user
  on 2026-12-13**: weights download on first run (rule 2 stands). Settings
  has a "Download models on first use" toggle (default on). Turning it off
  makes a missing model fall back to OpenCV (rule 4). Instead of a blocking
  prompt, the first run shows a "Downloading … (first run only)" status
  message, and the toggle's tooltip points to `THIRD_PARTY_MODELS.md`
  (rule 3).

---

## D2 — Drop custom model training

- **Date:** 2026-12-09
- **Status:** Decided; amended by D9 (2026-12-16: deferred, not ruled out)

### Context

"Track B" aimed to fine-tune custom detection/OCR/inpainting models. Results:
the DBNet detector was good (hmean 0.934), but no OCR model met the CER ≤ 15%
gate (best SAR ≈ 16.4% test CER; the BERT post-corrector made it worse).
Upstream pre-trained models (manga-ocr, CTD, LaMa) already target manga.

### Decision

Drop all custom training. The app uses upstream pre-trained models only.

### Consequences

- Training code, datasets, checkpoints and training tests were removed from
  the repo. The archive (`../image-translator-archive/`, 23 GB) was later
  deleted, so that material is gone.
- Remaining quality work is wiring upstream models (see D3), not training.

---

## D1 — Japanese manga only (EN + ZH targets)

- **Date:** 2026-12-09
- **Status:** Decided

### Context

The original plan covered Japanese manga and Korean manhwa. Korean added a
content-type toggle, a separate OCR stack (PaddleOCR, which crashes on the
dev machine, with an EasyOCR fallback), Korean translation defaults and
webtoon-strip handling.

### Decision

Support **Japanese manga only**. Keep **both target languages** (English and
Chinese) and **both local and cloud** translation providers.

### Consequences

- Removed: Manga/Manhwa toggle, `SourceLang.KO`, PaddleOCR, EasyOCR,
  MIT-48px, CRAFT, Paddle-det, the OCR fallback, Korean samples and prompts.
- MangaOCR is the only OCR engine (no fallback).
- Translation `auto` now picks by target language: Sakura for ZH (it is
  JA→ZH only), Ollama for EN.
- The repo was flattened out of `model-fine-tune/` to the root.
- `PLAN.md` still describes the old scope; see `docs/PROGRESS.md` →
  "PLAN.md drift".
