# Third-party models

image-translator's code is MIT-licensed. It uses pre-trained models made by other
people, and two of our own. **No model weights are included in this repository, and a release
package includes only our own.** The app downloads each of the others the first time it is needed, directly
from the original publisher. It verifies every file against a pinned SHA-256
checksum before use, and stores it in the per-user model cache:

- Linux: `~/.cache/image-translator/models/`
- Windows: `%LOCALAPPDATA%\image-translator\Cache\models\`

You can turn downloads off in **Settings → "Download models on first use"**.
When off, the app uses its built-in OpenCV detector ("Basic") and inpainter, which need
no weights (lower quality).

No code from the projects below is copied into this app. Where a model came
from a GPL-licensed project, we only load its published weight file and run it
with our own code (see `docs/DECISIONS.md` D3).

## CTD — comic text detector (detection, default)

| | |
|---|---|
| Used for | Finding text blocks on a manga page |
| File | `comictextdetector.pt.onnx` (ONNX, run with OpenCV `cv2.dnn`) |
| Source | <https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.2.1/comictextdetector.pt.onnx> |
| Size | 94,669,756 bytes |
| SHA-256 | `1a86ace74961413cbd650002e7bb4dcec4980ffa21b2f19b86933372071d718f` |
| Original project | [dmMaze/comic-text-detector](https://github.com/dmMaze/comic-text-detector) |
| License | The code repositories are GPL-3.0. No separate license is published for the weights. We do not redistribute them. |
| Training data | Includes Manga109-s, Digital Comic Museum and synthetic pages |

## big-LaMa, anime-manga version (text removal, default)

| | |
|---|---|
| Used for | Redrawing the artwork where text was erased (inpainting) |
| File | `anime-manga-big-lama.pt` (TorchScript, run with PyTorch `torch.jit.load`) |
| Source | <https://github.com/Sanster/models/releases/download/AnimeMangaInpainting/anime-manga-big-lama.pt> |
| Size | 205,717,870 bytes |
| SHA-256 | `479d3afdcb7ed2fd944ed4ebcc39ca45b33491f0f2e43eb1000bd623cfb41823` |
| Original model | [dreMaz/AnimeMangaInpainting](https://huggingface.co/dreMaz/AnimeMangaInpainting) (big-LaMa fine-tuned on manga/anime images); TorchScript conversion by [IOPaint](https://github.com/Sanster/IOPaint) |
| License | **MIT** (Hugging Face model card). Base LaMa ([advimman/lama](https://github.com/advimman/lama)) and IOPaint are Apache-2.0. |
| Training data | Unstated "manga and anime style data" |

Note: IOPaint is archived on GitHub. If the file above ever disappears, the
original Hugging Face checkpoint can be converted instead.

## MangaOCR (OCR, used when Inksight OCR isn't installed)

Installed through the `manga-ocr` Python package (`[ocr-manga]` extra), which
downloads its own weights from Hugging Face on first use.
Source: [kha-white/manga-ocr](https://github.com/kha-white/manga-ocr)
(Apache-2.0). Trained on Manga109-s and synthetic data.

## Our own models: Inksight OCR (default) and Inksight 4 (detector, optional)

Not third-party models, listed here for completeness: trained by this project
on Manga109, starting from torchvision's ImageNet ResNet-34 weights (BSD). They are
**included in the release package** and not published separately. Without the package, the
app uses them only when their files are in the model cache: `ocr/inksight-ocr-1.onnx` and
`detection/det-v4-round06.onnx`.

**License: non-commercial / research use only (CC BY-NC 4.0)**, not MIT. See
[LICENSE](LICENSE), Part 2.

### Text used to train Inksight OCR

Sentences from these sources were drawn as pictures to train it. The texts themselves are
not in this repository or the app:

- [Aozora Bunko](https://www.aozora.gr.jp/), works out of copyright, in the cleaned copy
  [globis-university/aozorabunko-clean](https://huggingface.co/datasets/globis-university/aozorabunko-clean)
  (CC BY 4.0). Changed: split into sentences, shortened, symbols unified.
- [Tatoeba](https://tatoeba.org/), Japanese sentences
  ([CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/)). Changed the same way.

## Note on Manga109 (non-commercial)

CTD and MangaOCR were trained partly on **Manga109**. Manga109's terms
restrict commercial use. The app's MIT license covers this app's code only.
It does not grant rights to the models or their training data. If you plan
any commercial use, check each model's terms first.
