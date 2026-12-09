# Interview Q&A — Image Translator Project

Verbatim conversation history (interview prep session, 2026-07-16).

---

## User

> Give me a set of interview questions and answers for this project

## Assistant

Here's an interview Q&A set for the Image Translator project, grounded in what's actually built. Answers are written the way you'd deliver them as the candidate — concrete, with the trade-off reasoning interviewers probe for.

---

### Project overview

**Q1. Give me the elevator pitch — what is this project?**

It's an open-source PySide6 desktop app (Windows + Linux) that visually translates manga (Japanese) and manhwa (Korean) into Simplified Chinese or English. You import pages, and the app runs an eight-stage pipeline: detect text regions → crop them → OCR → translate via a multi-agent LLM orchestrator with RAG → optional human review → inpaint the original text away → typeset the translation back onto the page → export. The goal is output that looks like the page was originally lettered in the target language, not screenshots with subtitles.

**Q2. Why a desktop app instead of a web service?**

Three reasons. First, the heavy work is local model inference (detection, OCR, inpainting) — users with a GPU shouldn't pay cloud costs or upload copyrighted pages to a server. Second, the review step is interactive image editing (drag-resize region overlays, per-bubble edits), which fits a native canvas better than a browser. Third, privacy: pages and API keys never leave the machine unless the user explicitly picks a cloud translation provider.

---

### Architecture

**Q3. Walk me through the architecture.**

There are three layers. The top is the PySide6 UI — `MainWindow`, `ImageCanvas` with region overlays, `JobQueue`, `SettingsDialog`, `ReviewPanel`. The middle is a `PipelineOrchestrator` that runs the stages per page and can pause and resume at the review step. The bottom is a provider layer behind small interfaces — `TextDetector`, `OCRService`, `TranslationProvider`, `ImageRestorer` — resolved through a `ModelRegistry` so users can swap the model for any stage in Settings. Cross-cutting pieces: a `ComputeBackend` abstraction (CPU/CUDA/ROCm with graceful fallback), a `TranslationOrchestrator` that layers multi-agent QA and RAG on top of any translation provider, and a `SeriesWorkspace` — a per-series ChromaDB store holding glossaries per target language.

**Q4. Why the provider-interface + registry design instead of hardcoding models?**

The model landscape here changes fast and no single model wins every case — MangaOCR is best for Japanese but useless for Korean; Sakura is a strong JA→ZH translator but you want Claude or GPT for JA→EN. Interfaces let each stage have multiple interchangeable implementations, and the registry makes selection data-driven: the Settings UI is generated from registry entries, and adding a model is registering it, not touching UI code. It also enabled a key development trick — every interface has a fake implementation, so the entire pipeline ran end-to-end in tests before any real weights were wired.

**Q5. How do you handle users with different hardware?**

Through the `ComputeBackend` abstraction: `CPUBackend`, `CUDABackend`, `ROCmBackend`. At startup the app quietly probes for CUDA/ROCm and falls back to CPU without erroring — a wrong GPU setup should degrade performance, never crash the app. Model weights download on first run rather than shipping in the installer, and there are deliberately weightless fallbacks: an OpenCV-based detector and OpenCV inpainting restorer that work fully offline with no downloads at all.

---

### Pipeline design

**Q6. Why detect and crop before OCR instead of full-page OCR?**

Manga pages are hostile to general OCR: vertical Japanese text, tiny furigana annotations above kanji, stylized sound effects, and text overlapping art. Detecting speech-bubble regions first means the OCR model sees small, normalized crops — which is what specialized models like MangaOCR are trained on. It also gives us the region geometry we need anyway for the later stages: inpainting masks and typesetting placement. Full-page OCR would return a wall of text with no idea where each line lives on the page.

**Q7. What's the trickiest image-processing problem you dealt with?**

Furigana — small phonetic hints printed beside kanji in manga. If they go into OCR, they corrupt the reading (you get the kanji and its pronunciation interleaved). The cropper has a furigana-strip step that removes those satellite characters from the crop before OCR. It matters because it's a domain-specific failure mode a generic OCR pipeline wouldn't even know it has.

**Q8. How does the pipeline handle the human-in-the-loop review step?**

The orchestrator is resumable: after translation it can pause the job, surface everything in the `ReviewPanel` — editable OCR text and translation per region, confidence scores, QA flags, a per-region "translate SFX" toggle — then resume into restore → typeset → export with the user's edits. Making the pipeline pausable rather than modal was a deliberate design choice: review is a checkpoint in the job's state machine, so a job can be resumed later, and "review before render" is just a setting you can switch off for batch runs.

---

### Translation quality (the differentiator)

**Q9. LLMs can already translate Japanese. What does your orchestration layer add?**

Raw single-shot translation fails in comic-specific ways: character names drift between chapters, honorifics get mangled, lines are translated without visual context, and translations overflow speech bubbles. The `TranslationOrchestrator` addresses each: it translates a whole page in reading order (so bubbles share context), injects RAG glossary hits so "サクラ" is always the same "Sakura" it was in chapter 1, injects soft per-bubble character limits estimated from the typeset engine so text fits, and then runs three QA passes over the draft — context faithfulness, grammar, and naturalness — with one retry on failure and a flag for human review if it still fails. All passes use the same underlying model in v1, so it works identically for a local Sakura model and cloud Claude.

**Q10. Explain the RAG design. Why per-series, and why per-target-language glossaries?**

Each series gets its own `SeriesWorkspace`, a ChromaDB collection. Per-series because terminology is series-scoped — a name or magic-system term from one series would pollute another. Per-target-language because a glossary entry's *value* is target-specific: the same Japanese name maps to a Chinese transliteration in ZH mode and a romanization in EN mode; a shared glossary would hand ZH translations to the EN pipeline. Writes are confidence-gated — the orchestrator only promotes a term to the glossary above a threshold, and there's a glossary review UI, so one bad extraction can't silently corrupt every future chapter.

**Q11. Why the same model for translator and QA agents? Isn't self-review weak?**

It's a scoped v1 decision. Same-model QA is weaker than a distinct judge, but it still catches real errors because the QA passes are *narrower tasks* than translation — checking one sentence against one source line with a specific rubric is easier than translating a page, so the model performs better at it. The architecture doesn't bake the limitation in: the orchestrator addresses passes through the `TranslationProvider` interface, so a multi-model orchestrator is a config change, not a redesign. That was the trade: ship a quality layer now that works offline with a single local model, keep the upgrade path open.

---

### Desktop/Qt engineering

**Q12. How do you keep the UI responsive while running model inference?**

Pipeline work runs in a worker on a `QThread`, communicating with the UI purely through Qt signals — progress, stage transitions, review-pause requests, errors. The UI thread never blocks on inference, and the worker never touches widgets directly; the signal/slot mechanism handles the cross-thread marshalling. The `JobQueue` sits on top so multiple pages process sequentially while the user keeps interacting — including doing review on one page while the next is still in OCR.

**Q13. How do you handle secrets like API keys?**

OS keyring only — via the `keyring` library, so Windows Credential Manager or Secret Service on Linux. Keys never appear in the config file or logs. This was a hard project rule, and there's a dedicated `keyring_store` module wrapping it so no other code path can accidentally persist a key to disk.

---

### Testing & process

**Q14. How do you test something that depends on ML models, LLM APIs, and a GUI?**

Layered, with strict fakes at the boundaries. Unit tests cover pure logic — geometry, cropping, layout, registry resolution — fast and offline. Integration tests run real stage combinations (detect → crop → OCR, translate → restore → typeset) against small fixture images from the bundled Japanese and Korean sample pages, with fake providers standing in for model weights and network. E2E tests drive the actual import → process → export flow with pytest-qt against real sample images and assert on the final output — file written, region count, translated text present. Everything runs offline; the suite is currently 102 tests, green, with `ruff` clean. The one thing fakes can't prove — real model quality — was verified manually end-to-end with a live Claude key on both samples.

**Q15. What does "fake provider" mean concretely, and how do you avoid the trap of mocking away the thing you're testing?**

A fake is a full implementation of the provider interface with deterministic behavior — `FakeRestorer` returns a plausibly inpainted image, the fake translator returns tagged translations — not a `MagicMock`. The project rule is: mock only external dependencies (weights, network, keyring), never the behavior under test. So a test for the cropper runs the *real* cropper on a real fixture image; only the downstream OCR is fake. There's even an enforced anti-pattern list — no `xfail` to reach green, no testing only the file you touched — and every change goes through an independent QA re-verification pass before it's called done.

---

### Judgment & trade-offs

**Q16. What's a scoping decision you're proud of?**

Splitting Track A from Track B. The tempting version of this project starts with fine-tuning custom detection/OCR models — months of dataset work before anything is usable. Instead, Track A builds the entire product on upstream pre-trained models behind the registry abstraction, and Track B (fine-tuned TextSnake/DBNet, custom OCR, MAT inpainting) is deferred — its training scaffolding exists but nothing blocks on it. Because everything is registry-driven, promoting a fine-tuned model later is a registration plus eval gates, with zero app changes. Ship the system, upgrade the components.

**Q17. What's honestly unfinished, and what would you do next?**

Some upstream model inference bodies are scaffolded but not wired — CTD/CRAFT detection and LaMa/AOT restoration — so offline runs currently use the OpenCV-based detector and inpainter, which work but are the quality floor. PyInstaller packaging isn't set up yet. Next priorities in order: wire the remaining inference bodies (biggest quality lift per effort), packaging (biggest adoption lift), then batch/chapter-level context in the translation orchestrator, since v1 context is page-scoped plus RAG.

**Q18. If usage grew 100×, what breaks first?**

Nothing server-side breaks — it's local-first, so compute scales with users' own machines, which is a deliberate strength. What actually strains: model weight distribution (first-run downloads would need a CDN or mirror strategy), ChromaDB workspaces for very long series (hundreds of chapters of glossary entries — would need pruning/dedup), and cloud-provider rate limits for users batch-processing whole volumes, which the job queue would need backoff and budgeting for. The interesting scaling axis is *content* scaling, not user scaling.

---

A tip for using these: Q9–Q11 (the multi-agent + RAG translation layer) is your strongest differentiated material — most candidates showing an "AI app" have a single prompt call, and this has an actual quality architecture with confidence gates and a human-in-the-loop path. Q14–Q15 is the second-strongest, since testing ML-backed GUI apps is something interviewers rarely see done well. If you'd like, I can also produce a shorter "5-minute walkthrough" script version, or save this set as a markdown file in the project.

---

## User

> Let's focus more on the model training

## Assistant

That training history is rich — real diagnostic-and-decision cycles with numbers. Here's a training-focused interview Q&A set, written in your voice as the candidate, using the actual results from the Track B work.

---

### Data preparation

**Q1. Where does your training data come from, and how do you prepare it?**

The core corpus is Manga109 (the 2026 release) — annotated manga pages covering text detection, OCR, and restoration — merged with COO annotations for sound effects, plus local sample pages as gitignored val/test fixtures with sidecar JSON labels. A `prepare` step ingests everything into a unified manifest with train/val/test splits, then per-framework exporters produce whatever each trainer needs: ICDAR-layout files for the CRAFT trainer, MMOCR recognition JSON plus a custom character dictionary built from the corpus, Paddle-style crop labels, and restoration masks. The key property is that exports are non-destructive — every cleaned or filtered dataset variant is written alongside the baseline, never over it, so I can always evaluate any checkpoint against any dataset version.

**Q2. Why build a unified manifest instead of feeding each dataset to its trainer directly?**

Three trainers, three annotation formats, one ground truth. Manga109 gives page-level XML; COO gives separate SFX XML per book; fixtures give my own JSON. If each trainer parsed raw sources independently, the train/val/test splits would drift between detection and OCR, and any label fix would need reapplying in three places. With a single manifest, splits and label semantics are decided once, and converters are thin, testable functions — I have unit tests for the v2026 parsing, the COO/SFX tagging, and bbox/polygon conversion.

---

### Detection

**Q3. Tell me about the detection training.**

I fine-tuned three architectures on Manga109 — CRAFT, TextSnake, and DBNet with a ResNet-34 backbone — about 8,000 pages with 127k text regions. One practical wrinkle: MMOCR 1.x dropped CRAFT training support, so I trained CRAFT through the EasyOCR trainer instead, which meant writing a converter from my MMOCR-style exports to ICDAR layout. For selection I ran the candidates on representative validation pages and inspected overlays: DBNet matched dense dialogue pages well (e.g. 21/21, 13/15 region matches) but over-detected decorative text on sparse cover pages (12 predictions against 1 ground-truth region). I kept DBNet `epoch_50` as the Track B candidate but did not promote it to the app — the promotion gate is mean IoU ≥ 0.75 on a proper held-out set, and I explicitly flagged that my splits were page-level, so a book the model saw in training can appear in validation. Before final promotion I'd re-split by book.

**Q4. Why does page-level vs. book-level splitting matter?**

Leakage. Pages from the same manga share art style, fonts, bubble shapes, and layout conventions, so a page-level split lets the model partially memorize each book's visual style and inflates validation scores. Book-level splits measure what I actually care about: generalization to a series the model has never seen — which is exactly the user's situation.

---

### OCR — the deep dive

**Q5. Walk me through your OCR training. What went wrong first?**

The first run was CRNN (CTC-based) on Japanese crops, and it failed in an instructive way: training loss fell normally while validation word accuracy stayed near zero — 0.0017 at epoch 35. Instead of tweaking hyperparameters, I audited every hypothesis. CTC feasibility: with input width giving T=81 timesteps, only 4 of 16,038 validation samples were CTC-impossible — not the cause. Dictionary OOV: 0.02% of characters — not the cause. Crop geometry: 87.6% of validation crops were taller than wide, because manga text is vertical, and CRNN's resize was squashing vertical columns into unreadable horizontal strips. That was the cause. I wrote a custom MMOCR transform, `RotateTallForCRNN`, rotating tall crops 90° before resize. Accuracy improved ~20× but only to 0.03 word accuracy — so I concluded CRNN itself was a poor fit for this data and moved to SAR, an attention-based recognizer. The lesson I'd emphasize: quantify each failure hypothesis before touching the model.

**Q6. What was the single biggest accuracy win, and where did it come from?**

Label cleaning, not architecture. SAR plateaued around 0.38–0.40 word accuracy, and error inspection showed much of it was the *labels* disagreeing with themselves — full-width vs. half-width forms, multiple ellipsis and dash conventions, inconsistent internal spacing. I built a deterministic normalization pass (53k train labels normalized, only 11 filtered) exported as a separate dataset. One epoch of continuation on normalized labels took held-out word accuracy from 0.399 to 0.708. That's a ~31-point jump from data work versus months of architecture iteration for single digits — the clearest evidence in the project that in fine-tuning regimes, label quality dominates.

**Q7. You mention a "quarantine" workflow with a human review gate. Explain it.**

After training plateaued at ~0.72, error audits showed the residual noise was label/crop mismatch: large speech bubbles annotated with a short substring — a whole text column labeled just `と` or `ああ`. You can't fix that with normalization; it needs judgment. So I built a metadata-based quarantine rule (short label + large crop area) to flag suspects cheaply, and a review app that shows each crop beside its label with keep / needs-relabel / needs-split / drop decisions. The critical discipline is the gate: a quarantine rule must hit ≥ 80% true-positive precision on a 200-sample human review before I'll filter training data with it. The first rule scored 45.5% — meaning half of what it would have deleted was *good* data (a recurring logo crop, `OLランチ`, was 33/33 valid). I refined against the review decisions twice: v1 hit 76.5%, and v2 — tightening the weak bucket to aspect ratio ≤ 1.6 — passed at 82.4%. Without the gate I'd have silently thrown away thousands of valid samples and called it "cleaning."

**Q8. Did the cleaned-data retraining actually work?**

Honestly — no, and that's the result I find most useful to talk about. I ran short continuation diagnostics from the best checkpoint on both filtered variants. The audit-filtered model's best *unfiltered* held-out score was 0.7203 versus the 0.7206 baseline; the v2-filtered run also failed to beat baseline. Here's the subtlety: the baseline checkpoint scores 0.7462 when *evaluated* on audit-filtered test data — so the filtering genuinely identifies mislabeled eval samples — but *training* without those samples didn't produce a better model. The noise was hurting measurement more than learning. Decision: keep the baseline checkpoint, don't promote either continuation, and redirect effort to the actual dominant error sources — crop geometry from detection, and character substitutions — rather than launching another SAR run hoping for a different outcome. I always evaluated promotions on the *unfiltered* held-out set precisely so I couldn't accidentally "improve" the model by making the test easier.

**Q9. What's the current OCR state and next step?**

Frozen candidate: SAR at epoch 13, word accuracy 0.6983 exact, 0.8057 symbol-insensitive on held-out. After the data-cleaning avenue showed diminishing returns, I pivoted to a BERT-based full recognizer as the next architecture diagnostic, with a BERT post-correction model after that — its promotion gate is a ≥ 2-point CER improvement over the recognizer alone. One thing did ship to the app immediately: the punctuation canonicalization I built for measurement (raw exact 0.7204 → canonical 0.7579) runs as a postprocess on the Track A upstream OCR providers, since it's a model-independent win.

---

### Evaluation & MLOps

**Q10. How do you decide whether a fine-tuned model gets promoted into the app?**

Fixed eval gates, defined before training started: detection mean IoU ≥ 0.75, OCR CER ≤ 15% per language, BERT post-correct ≥ 2-point CER gain, restoration SSIM ≥ 0.85. A `gates` CLI command checks them, and only passing models get exported to the registry the app reads. Deciding thresholds in advance matters because after weeks of training you're motivated to rationalize whatever number you got — the gate removes that discretion. To date nothing has passed convincingly enough to displace the upstream defaults, and the app is architected so that's fine: Track B promotion is a registry swap, zero app changes.

**Q11. Your training ran on remote GPU pods. How did you manage those runs, and what broke?**

RunPod instances, launched inside tmux so runs survive disconnects, with configs and code synced from local and lightweight artifacts (metrics, logs, selected checkpoints) synced back. Two things broke memorably, both around resume semantics. MMOCR's `--resume` is a boolean flag, but I'd passed it a checkpoint path — and separately, MMEngine's `load_from` config silently overrode chronological resume, so an epoch-4 segment was quietly retraining from the base checkpoint while logging as epoch 2. I caught it because the ETA looked wrong. The fix was a wrapper that writes the previous checkpoint into `last_checkpoint`, forces `load_from=None` on resumed segments — and, importantly, I marked the metrics from the polluted run as invalid rather than keeping them. Then I did something unusual: I wrote executable tests for the shell wrapper itself, running it against fake train/test binaries, including one that fails if `--resume` is ever followed by a path — a regression test for the exact operational mistake. Training infra is code; it deserves tests.

**Q12. Validation was slow. What did you do?**

Full SAR validation took ~46 minutes per epoch — over 16k crops. I profiled before optimizing: data loading was ~5ms/batch, decoding already greedy, so the cost was attention decoding at `max_seq_len=128` forced by a handful of long labels. The fix was split validation: 12 long samples run separately at seq-len 128 while the rest run at 64 with larger batches, with weighted metric recombination. Validation dropped to ~12 minutes — nearly 4× — with identical metrics. Later, deterministic long-crop splitting removed the long tail entirely. On a rented GPU billed by the hour, that's directly money, and it changed how often I could afford to validate.

---

### Judgment

**Q13. You spent weeks on OCR fine-tuning that didn't beat a pretrained model. Was that wasted?**

No, and the project structure is why. The app never depended on this work — Track A ships on upstream models (MangaOCR, PaddleOCR), and Track B was explicitly framed as "swap in via the registry *if* it passes gates." What the training produced: a reusable data pipeline over Manga109+COO, a quantified error taxonomy for manga OCR (crop geometry, label noise, punctuation conventions — each with measured impact), one improvement that shipped to production anyway (punctuation canonicalization), and gate infrastructure that will evaluate the next candidate in minutes. The alternative framing is that I *prevented* a bad promotion three separate times because the held-out eval discipline caught regressions that validation metrics alone would have let through.

**Q14. If you had 10× the GPU budget, what would you do differently?**

Not "train longer" — the evidence says the ceiling is data, not compute. In order: relabel the quarantined crops properly (the review app already produces keep/relabel/split decisions; I'd act on them at scale), move to book-level splits and retrain detection with crop-quality metrics feeding the OCR audit — since crop-boundary errors were a dominant OCR failure bucket, detection and OCR quality are coupled and should be optimized jointly — then use spare budget for architecture breadth (the BERT recognizer, larger SAR variants) as cheap short diagnostics before any long run, which is the pattern I already used: 3-epoch probes before committing to 16-epoch runs.

---

If you want, I can merge this with the earlier app-architecture set into a single prep document (or artifact) organized by interview round — e.g. "system design," "ML deep-dive," "debugging war stories."

---

## User

> Focus a bit more on the technical frameworks of the training

## Assistant

Here's a framework-focused Q&A set — the "which tools, why, and how they actually behave" layer, grounded in the real code under `model-fine-tune/training/`. These are the questions you'd get from an interviewer who knows the OpenMMLab/HuggingFace ecosystems.

---

### Stack overview

**Q1. What's your training stack, framework by framework?**

Four stacks behind one CLI. Detection and most OCR run on **MMOCR 1.x** (OpenMMLab, on top of MMEngine and PyTorch) — DBNet, TextSnake, and the CRNN and SAR recognizers. CRAFT is the exception: MMOCR 1.0.1 dropped CRAFT training, so it trains through the **EasyOCR trainer** with a data converter. Korean recognition has a **PaddleOCR** fine-tuning path. The newest OCR direction is **HuggingFace Transformers** — a TrOCR-style `VisionEncoderDecoderModel` with a ViT encoder and a language-specific BERT decoder. Restoration (LaMa, LiteLaMa, MAT) is scaffolded on their respective PyTorch codebases. On top sits my own `phase0` CLI that owns data prep, config generation, launching trainers as subprocesses, and eval gates — so the frameworks are pluggable backends, not the architecture.

**Q2. Why MMOCR rather than rolling your own PyTorch training loops?**

For document/scene-text models, MMOCR gives me reference implementations of exactly the architectures I wanted to compare — DBNet, TextSnake, SAR, CRNN — with pretrained weights, standard metrics (word accuracy, char recall/precision, hmean-iou), and a battle-tested MMEngine runner handling checkpointing, schedulers, and logging. Comparing four architectures with hand-rolled loops means four chances to introduce a training bug that masquerades as an architecture difference. The cost is MMEngine's config system and its quirks — which I hit hard and can talk about — but for a comparison study, consistency of the training harness matters more than control.

**Q3. How do you manage four heavy, partially conflicting dependency stacks?**

Optional extras in `pyproject.toml`: `pip install -e ".[train-mmocr]"`, `[train-paddle]`, `[train-bert]`, `[train-restore]`. The core CLI — prepare, status, gates — installs with none of them, so data prep and eval run on a clean CPU box, and each GPU pod installs only the stack it's training. This matters practically: OpenMMLab packages pin tight ranges of torch/mmcv that don't always coexist with Paddle's ecosystem, and keeping them out of the app's dependency tree entirely means the desktop app never inherits training-stack conflicts.

---

### MMEngine / MMOCR deep-dive

**Q4. How do you configure MMOCR runs — do you hand-edit its Python configs?**

No — configs are generated by code. My `training/ocr/train.py` resolves a base config from the installed MMOCR package (e.g. `sar_resnet31_parallel-decoder_5e_st-sub_mj-sub_sa_real.py`) and programmatically writes a derived config: my dataset roots and annotation JSON, my custom character dictionary, optimizer and LR overrides, `max_seq_len`, evaluation batch sizes, and pipeline transforms. Every generated config is written into the run's work directory alongside a JSON metadata file, so each checkpoint directory is self-describing — I can reconstruct exactly what any run trained on. Hand-edited configs drift; generated ones are reproducible and unit-testable, and I do test the generation logic.

**Q5. You wrote a custom MMOCR transform. How does that work mechanically?**

MMOCR pipelines are declarative — a list of dicts naming transforms resolved through MMEngine's registry. My `RotateTallForCRNN` in `training/data/mmocr_transforms.py` is a transform class registered into that registry; it rotates crops taller than wide 90° counterclockwise before the resize step, because CRNN's fixed-height resize destroys vertical manga text. The generated configs then import the module (so registration runs) and insert the transform into train/val/test pipelines by name. The subtle part is placement: it must run before resize/rescale, and identically in all three pipelines — a train-only transform would create a train/eval distribution mismatch that looks like a model problem.

**Q6. You hit problems with MMEngine's resume semantics. Explain what actually happens.**

MMEngine has two distinct mechanisms that look similar: `load_from` (initialize weights from a checkpoint, start training fresh) and `resume` (restore weights *plus* optimizer state, scheduler, and epoch counter, discovered via a `last_checkpoint` file in the work dir). I ran multi-epoch training as sequential single-epoch segments — one generated config per epoch — and hit two failure modes. First, MMOCR's CLI treats `--resume` as a boolean; passing a checkpoint path fails. Second, and nastier: if a generated config sets `load_from`, it *overrides* the resume path — my epoch-4 segment silently reloaded the original base checkpoint and logged as epoch 2. The fix, in a hardened shell wrapper: write the previous epoch's checkpoint into `last_checkpoint` explicitly, invoke bare `--resume`, and force `--cfg-options load_from=None` on every resumed segment. I then wrote executable tests that run the wrapper against fake train/test binaries, including one that fails if `--resume` is ever followed by a path. The takeaway I'd offer: framework config systems with multiple weight-loading knobs need their precedence rules verified, not assumed.

**Q7. Why run epochs as separate segments instead of one 16-epoch MMEngine run?**

Control and survivability on rented GPUs. Per-epoch segments let me run my own split-validation between epochs (which stock MMEngine validation didn't support), swap validation configs mid-run without touching training, stop cleanly after any epoch based on metrics, and resume from an exact checkpoint if a pod dies — each segment is idempotent. The cost was exactly the resume-semantics complexity from the previous question, which is why the wrapper ended up with real tests.

**Q8. Compare CTC and attention decoding as you experienced them in MMOCR.**

CRNN is CTC-based: a convolutional backbone produces T timesteps (81 at my 320×32 input width), and CTC requires T ≥ label length — long Japanese labels near that bound produce infinite loss, so I set `zero_infinity=True` and widened the input. It's fast and alignment-free but assumes horizontal left-to-right text, which is why vertical crops destroyed it. SAR is attention-based: ResNet-31 backbone with a `ParallelSARDecoder` that attends over 2D feature maps and emits characters autoregressively up to `max_seq_len`, greedy-decoded through an `AttentionPostprocessor`. It handled the rotated vertical text far better (0.03 → 0.70 word accuracy), but autoregressive decoding made *validation* the bottleneck — cost scales with `max_seq_len` whether or not the text is long, which is what motivated my split-validation at seq-len 64/128. That's a general lesson: with autoregressive models, eval cost is a first-class engineering concern, not an afterthought.

**Q9. What's the role of the character dictionary in MMOCR, and what bug did it cause?**

MMOCR recognizers classify over a fixed dictionary file — one character per line — that determines the decoder's output layer size. I build a custom dictionary from the Manga109 corpus at export time since manga vocabulary (SFX glyphs, iteration marks, full-width forms) isn't covered by MMOCR's stock English dicts. The bug: when I generated a continuation run from a cleaned dataset export, the new export produced a slightly different dictionary, so the generated config's decoder head no longer matched the checkpoint I was fine-tuning from — size-mismatch on load. The fix was a `_checkpoint_compatible_dictionary` step: continuation runs must reuse the *original* training dictionary, not the current export's. General principle: the dictionary is part of the model contract, versioned with the checkpoint, not with the data.

---

### Beyond MMOCR

**Q10. Why did CRAFT need a completely different trainer, and what did that cost?**

MMOCR 1.x ships CRAFT inference configs but no training support — its weak-supervision training scheme (character-level pseudo-labels refined from word-level boxes) never landed. Options were: implement CRAFT training myself, skip CRAFT, or use the EasyOCR-maintained trainer. I chose the trainer, which cost a data converter (`export_craft.py`) from my MMOCR-style exports to ICDAR 2015 layout — image folders plus per-image transcription ground-truth files — and a separate venv on the pod because its dependencies conflict with MMOCR's. That's a realistic ecosystem lesson: "the framework supports model X" often means inference only, and you find out from the source, not the docs.

**Q11. Tell me about the BERT/ViT recognizer — why move to HuggingFace after all that MMOCR work?**

SAR plateaued around 0.70–0.72 word accuracy and the residual errors were character substitutions — a language-modeling weakness, since SAR's decoder is a from-scratch LSTM/attention head with no linguistic prior. The TrOCR-style approach attacks exactly that: HuggingFace's `VisionEncoderDecoderModel` glues a pretrained ViT image encoder (`google/vit-base-patch16-224-in21k`) to a pretrained language-specific BERT decoder — a Japanese character-level BERT, or KoBERT for Korean — with cross-attention, so the decoder starts knowing the language before seeing a single crop. HuggingFace is the right home for this because the value *is* the pretrained checkpoints and the generation utilities; MMOCR has no equivalent. It slotted into my existing harness cleanly — same exported crops, same CER/word-acc metrics from `training/eval/metrics.py`, same eval gates — which is the payoff of keeping data and eval framework-agnostic. There's also a planned lighter variant: BERT as a *post-correction* seq2seq over OCR output text, gated on a ≥ 2-point CER improvement.

**Q12. Where does PaddleOCR fit, and how is fine-tuning it different from MMOCR?**

Paddle is the Korean path — PaddleOCR's KO recognition models are the strongest Korean OCR available, so fine-tuning starts from their checkpoint rather than porting Korean to MMOCR. It's a genuinely different world: PaddlePaddle instead of PyTorch (so nothing shares tensors or checkpoints with the rest), YAML configs instead of Python, its own label format — which my exporters emit natively as one of the export targets. That's precisely why the unified manifest exists: train/val/test splits are decided once upstream, and Paddle vs. MMOCR is just a choice of exporter, so cross-framework comparisons are apples-to-apples on identical splits.

---

### Harness & evaluation

**Q13. Your CLI launches trainers via subprocess rather than importing them. Why?**

Isolation, on three axes. Dependency isolation: importing MMOCR, Paddle, and Transformers into one process is somewhere between fragile and impossible; subprocesses let each trainer own its environment — CRAFT even runs from a separate venv. Failure isolation: a CUDA OOM or a segfault in a C++ op kills the child, not my orchestrator, which can log it and exit cleanly. And process-level reproducibility: since every run is "this config file, this command line," the exact invocation is trivially loggable and replayable by hand on the pod. The trade-off is losing in-process introspection of training state — I get metrics by parsing the frameworks' logs and metric JSON, which is why the log-filtering wrapper exists and is itself tested.

**Q14. How do you evaluate consistently across frameworks that each report metrics differently?**

I don't trust any framework's headline number for promotion decisions. Each framework writes predictions; my own `training/eval/` computes the gate metrics — CER aggregation, word accuracy, IoU, SSIM — from prediction-vs-ground-truth files, uniformly. `phase0 gates` checks them against thresholds fixed in `phase0.yaml` (detection IoU ≥ 0.75, OCR CER ≤ 15%, BERT post-correct ≥ 2pt CER gain, restoration SSIM ≥ 0.85), and only passing models are exported by `export_registry.py` into `~/.cache/image-translator/models/` where the desktop app's `ModelRegistry` discovers them. The framework-specific metrics (MMOCR's `word_acc_ignore_case_symbol`, char recall/precision) I use for *diagnosis* during training, but promotion runs through one neutral evaluator — otherwise "MMOCR's word accuracy" vs "Paddle's accuracy" vs "my CER" quietly become three different quantities and cross-framework decisions are meaningless.

---

These pair naturally with the earlier set: if an interviewer opens with Q5–Q8 from the previous round (the CRNN/SAR debugging story), this set is where you go when they follow up with "wait, how did you actually implement that in MMOCR?" — Q5, Q6, and Q9 here are those follow-ups. Want me to compile all three sets into one organized prep document?

---

## User

> Put the conversation history verbatim in the md file
