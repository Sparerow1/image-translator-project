# Model spike — CTD + anime-manga big-LaMa vs OpenCV (2026-12-11)

Roadmap step 2 (`docs/PROGRESS.md`). Goal: confirm sources, licenses and
checksums for the two upstream models chosen in `docs/DECISIONS.md` D3, check
they run through the GPL-safe routes (CTD ONNX via `cv2.dnn`; big-LaMa via
`torch.jit.load`), and compare them against the app's OpenCV fallbacks on all
32 pages of `samples/ja/` (1114×1600).

No app code was changed. The spike script and outputs lived in the session
scratchpad (not committed: the comparison images are derived from the
local-only sample pages).

**Verdict: GO on both models.** Proceed with roadmap steps 3–5.

## 1. Sources, checksums, licenses

| | CTD (comic-text-detector) | anime-manga big-LaMa |
|---|---|---|
| File | `comictextdetector.pt.onnx` | `anime-manga-big-lama.pt` (TorchScript) |
| URL | `https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.2.1/comictextdetector.pt.onnx` (identical file also in tag `beta-0.3`) | `https://github.com/Sanster/models/releases/download/AnimeMangaInpainting/anime-manga-big-lama.pt` |
| Size | 94,669,756 bytes | 205,717,870 bytes |
| SHA-256 | `1a86ace74961413cbd650002e7bb4dcec4980ffa21b2f19b86933372071d718f` | `479d3afdcb7ed2fd944ed4ebcc39ca45b33491f0f2e43eb1000bd623cfb41823` |
| MD5 | — | `29f284f36a0a510bcacf39ecf4c4d54f` (matches the value IOPaint publishes) |
| Origin | dmMaze/comic-text-detector (its README points to the manga-image-translator release above; the repo has no releases of its own) | TorchScript conversion by IOPaint of `lama_large_512px.ckpt` from Hugging Face `dreMaz/AnimeMangaInpainting` (big-LaMa fine-tuned on "300k manga and anime style data") |
| License | Code repos are **GPL-3.0**; no separate license for the weights | Model card: **MIT**. Base big-LaMa (advimman/lama) is Apache-2.0; IOPaint is Apache-2.0 |
| Training data | ~13k images: 1/3 Manga109-s, 1/3 Digital Comic Museum, 1/3 synthetic. Block detector trained with the YOLOv5 repo (AGPL-3.0) | Unstated "manga and anime style data" |

Notes:

- **Correction to D3:** the LaMa weights are MIT (HF model card), not
  "believed Apache-2.0".
- **CTD weights remain the grey area D3 already accepted:** GPL repo, no
  weight license, Manga109-s in the training data. We never redistribute them
  (download on first run); `THIRD_PARTY_MODELS.md` must state this.
- **Hosting risk:** IOPaint (`Sanster/IOPaint`) is **archived** on GitHub. The
  `Sanster/models` release still serves the file. Fallback if it disappears:
  convert the HF `lama_large_512px.ckpt` ourselves (needs LaMa model code,
  Apache-2.0, so MIT-compatible).

## 2. Do they run on the GPL-safe routes?

**CTD via `cv2.dnn` (OpenCV 4.10): yes.** No torch needed.

- Input `images` `[1, 3, 1024, 1024]` float, RGB in `[0, 1]`. Letterbox:
  resize long side to 1024, pad bottom/right (pad value made no difference).
  Manga is greyscale so RGB vs BGR gave identical results; use RGB.
- Outputs (already probabilities, no sigmoid needed):
  - `blk` `[1, 64512, 7]`: YOLO-style rows `cx, cy, w, h, obj, cls0, cls1` in
    input pixels (64512 = 3 anchors × (128² + 64² + 32²)). Score = `obj ×
    max(cls)`, then `cv2.dnn.NMSBoxes` (IoU 0.35), then divide by the resize
    scale.
  - `seg` `[1, 1, 1024, 1024]`: per-pixel text probability.
  - `det` `[1, 2, 1024, 1024]`: text-line probability map + threshold map
    (DBNet-style).
- `cls0` never won on any of the 32 pages, so the class index is **not** an
  orientation signal for Japanese; derive orientation from box aspect ratio
  and/or the line map.
- This post-processing was written from the tensor shapes and checked on real
  outputs. No upstream code was read or copied (D3 rule 1).

**big-LaMa via `torch.jit.load`: yes.** Call `model(image, mask)`: image
`[1, 3, H, W]` RGB in `[0, 1]`, mask `[1, 1, H, W]` in `{0, 1}`, H and W padded
to multiples of 8. The output is RGB in `[0, 1]`. Paste the result back only
inside the mask.

## 3. Results on `samples/ja/` (32 pages)

| Metric (mean per page) | App today (OpenCV) | CTD |
|---|---|---|
| Regions detected | 19.3 | 10.6 at conf 0.4 · 11.5 at conf 0.15 |
| Restoration mask area | **59 %** of the page (filled boxes) | **8.8 %** (pixel mask inside blocks) |
| Share of its boxes matched by the other detector | 31 % of OpenCV boxes overlap a CTD block | 93 % of CTD blocks overlap an OpenCV box (because OpenCV boxes are huge) |

What the overlay and before/after images showed:

- **The current OpenCV detector is the weakest part of the app.** It boxes
  whole panels, faces and furniture, and misses dense bubbles (page 115's
  bottom panel). The box mask then makes `cv2.inpaint` smear large grey
  shapes over the art. On most pages the current output destroys large parts
  of the page.
- **CTD blocks** are tight around bubbles and captions, vertical and
  horizontal. At conf 0.4 it misses some large narration and tiny captions.
  At ~0.15 it picks those up for only +1 block/page. **Start step 3 at
  ~0.2 and tune.**
- **CTD's `seg` mask** catches almost every piece of text, including SFX,
  margin narration and footnotes. Step 4 should clip it to the regions being
  translated (dialogue, plus SFX only when the user keeps SFX on), as the
  spike did.
- **CTD mask + OpenCV inpaint** is already a big improvement: white bubbles
  come out clean. That makes step 4 valuable even before LaMa.
- **CTD mask + big-LaMa** is best: clean bubbles, screentone and art behind
  text reconstructed. Flaws seen: a dark title badge ("score39 試行錯誤",
  p.102) became a solid black bar; a few faint ellipsis dots remained;
  decorative text bordering a bubble (p.115 "ぺらぺら") was partly erased with
  the dialogue.
- **LaMa with the old box mask** is still poor (the boxes are too large), so
  step 4 (pixel mask) matters more than step 5 on its own.

## 4. Speed (this dev box: RTX 3060 Laptop 6 GB, 16 CPU threads)

| Stage | Time |
|---|---|
| OpenCV detector | 0.02 s/page |
| CTD, `cv2.dnn` on CPU | 1.3 s/page (pip OpenCV has no CUDA backend) |
| `cv2.inpaint` (box mask) | 0.7 s/page |
| big-LaMa, CUDA, whole page | 0.9 s/page, 1.5 GB peak VRAM |
| big-LaMa, CPU, whole page | **21.6 s/page** |
| big-LaMa, CPU, one 512×512 crop | 2.6 s |
| Download both models | ~6 s here (300 MB total) |
| Whole spike run (32 pages, all variants) | ~2 min 15 s |

**For step 5:** CPU-only users need LaMa to run on **per-region crops**
(mask bounding box plus a margin), not the whole page. Consider plain
`cv2.inpaint` for regions whose surroundings are flat white (most dialogue
bubbles), and LaMa only where there is texture.

## 5. Recommendations for the next steps

1. **Step 3 — wire CTD:** `cv2.dnn` + the post-processing above; conf ~0.2,
   NMS 0.35; orientation from aspect ratio/line map; first-run download with
   the SHA-256 above into `~/.cache/image-translator/models/`; add
   `THIRD_PARTY_MODELS.md`. Make CTD the default detector, with OpenCV as the
   fallback (its quality is poor; consider warning the user when it's in use).
2. **Step 4 — pixel mask:** `seg > 0.3`, clipped to kept regions, dilated
   ~5 px; carry it on the region (`TextRegion.polygon` or a page-level mask)
   into `build_restoration_mask`.
3. **Step 5 — big-LaMa:** `torch.jit.load`, per-region crops, CUDA when
   available; keep `cv2.inpaint` as the fallback. Watch the dark-badge
   artifact.
