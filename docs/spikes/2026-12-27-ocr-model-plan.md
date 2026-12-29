# OCR model: findings and draft plan (2026-12-27)

**Status: step 1 in progress since 2026-12-28 (see "Step 1 progress"); whether to
train is not decided.** MangaOCR stays the app's only OCR engine meanwhile.

## What the user said

- Sound effects stay on the page, so the OCR model doesn't need to read them.
- Last summer's OCR models were fine-tuned from existing ones, with poor results.
- Training our own from scratch, as with the text detector, can be considered.

## Where MangaOCR stands

200 hand-checked test pages, on the labelled boxes, letters and digits only
(1,592 blocks, 18,916 characters):

- 3.6 % character errors; 83 % of blocks have none.
- 40 blocks hold half of the errors. The 26 blocks that are more than half wrong
  hold 30 %.
- By book: 0.8 % to 8.5 % (highest: PrismHeart).
- The worst blocks are often **invented text**: fluent Japanese unrelated to the
  page, which a translator can't recognise as an error. They look like
  handwriting and small print from their text; the crops have not been checked.
- MangaOCR was trained on Manga109-s, so it may have seen some of these books and
  the true error on new manga may be higher.

## Why the summer models fell short (`docs/PROGRESS.md`, June to August)

Best was about 16.4 % character errors. The notes point to the setup:

- CRNN and SAR are single-line models; 88 % of the crops were taller than wide,
  often several columns.
- Thousands of crops looked mislabelled, e.g. a full bubble labelled with one or two
  characters.
- The last SAR model scored about 99.5 % on its training crops: memorised.
- No synthetic training data is mentioned.

## Newer models (all Apache-2.0)

Numbers are the authors' own, from their model cards (read 2026-12-27), on
different versions of a benchmark: not independent, not comparable with ours.

| Model | Size | Claims and notes |
|---|---|---|
| [Baberu OCR](https://huggingface.co/genshiai-daichi/baberu-ocr) 1.2 | 115M, ONNX 122-243 MB | Handwriting 67.3 vs MangaOCR 48.3, printed 90.7 vs 88.3. Whole bubble. Trained on 74 of the 87 Manga109-s books (list published). Training scripts included. Garbles past about 190 characters |
| [charspot-v2](https://huggingface.co/muscgab/manga-ocr-charspot-v2-base) | 47M, ONNX 193 MB | Finds and classifies each character, no text decoder, so it should invent less (our inference). 83 ms per crop on CPU. Its author also made the benchmark; overlap with the test pages can't be excluded |
| [PP-OCRv6 manga](https://huggingface.co/Kellenok/PP-OCRv6_manga) 0.3 | about 12 MB | Finds lines itself. Trained on Manga109-s, held-out books not stated |
| [PaddleOCR-VL for manga](https://huggingface.co/jzhang533/PaddleOCR-VL-For-Manga) | 1.0B | Probably too heavy for CPU users. Test crops come from the same books as its training crops |

## Draft plan

1. **Set the target.** A hand-checked hard-text set without sound effects (about
   200-300 blocks: handwriting, titles, white on black), drafted by the agent and
   checked by the user. Score MangaOCR and the first three models above on it and on the
   200 pages: character errors, invented text, CPU speed. Report books a model
   can't have seen separately, where known. No pod needed.
2. **Data.** Clean the real blocks (126,696 from the 87 training books). Only 2,795
   different characters occur, 660 of them fewer than five times, so add
   synthetic blocks (a few million): vertical columns, furigana, handwriting fonts,
   white on black. Needs a Japanese text source whose licence allows it.
3. **Model.** From scratch the way the detector was: a general pretrained image
   backbone, the reading part trained by us. Reads a whole bubble, small enough
   for a CPU, gives a confidence so unreadable text is flagged, not invented.
4. **Small trial first;** stop and rethink if it is nowhere near MangaOCR.
5. **Full run on a pod**, split by book, one evaluation on held-out books.

**Accept only if** it is better on hard text, no worse on ordinary text, invents less,
and is not noticeably slower on a CPU.

**Risk:** 3.6 % is a high bar, so the likely gain is hard and invented text. If a
newer model already solves that, switching is cheaper than training. Weights trained
on the full Manga109 fall under D12 (non-commercial).

## Open questions

- Start with step 1 (download the three models, draft the hard-text set)?
- From scratch, or fine-tune the best newer model? Step 1 should tell.

Error breakdown (local only, quotes manga text):
`../image-translator-runs/ocr-plan-2026-12-27/`.

## Step 1 progress (2026-12-28)

- **MangaOCR's 26 worst blocks, looked at:** mostly handwriting (often slanted or
  blurred), plus a few drawn titles and long dash strokes. Nearly all are readable by
  a person, so there is room to improve. A few of the short ones are only about how a
  long dash is counted.
- **Fair test found:** 22 of the 109 books are not in Manga109-s (by the book list
  published with Baberu), so models trained only on Manga109-s should not have seen
  them: 4,166 exported pages, 36,386 text blocks. Two are test books (ReveryEarth,
  ShimatteIkouze_vol26). charspot's private training data can't be checked. For our
  own model, only those two are held out.
- **Overlap:** nine of the 11 test books are in Baberu's training list, so its score
  on the 200 test pages would flatter it.
- **Hard-text set, draft:** 243 blocks from the 61 hard pages: 116 transcribed by the
  agent (57 handwriting, 38 titles, 14 white on black, 7 over art; 10 marked unsure) and
  127 with Manga109's text, not all of them hard. Sound effects and cut-off boxes are
  left out. Not a reference until the user has checked it.
- **Models, pinned and downloaded, not run:** Baberu `b986843`, charspot-v2 `3f3bbae`
  (code `e2b0f7f`), PP-OCRv6 manga `d658389`. All have ONNX files.
- **Next:** score MangaOCR and the three models on the 200 pages, the 22 books and the
  checked hard set, then measure CPU speed.
