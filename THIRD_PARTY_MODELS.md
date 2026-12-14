# Third-party models

image-translator is MIT-licensed. It uses pre-trained models made by other
people. **No model weights are included in this repository or in any release
package.** The app downloads each model the first time it is needed, directly
from the original publisher. It verifies every file against a pinned SHA-256
checksum before use, and stores it in the per-user model cache:

- Linux: `~/.cache/image-translator/models/`
- Windows: `%LOCALAPPDATA%\image-translator\Cache\models\`

You can turn downloads off in **Settings → "Download models on first use"**.
When off, the app uses its built-in OpenCV detector and inpainter, which need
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

## MangaOCR (OCR, default)

Installed through the `manga-ocr` Python package (`[ocr-manga]` extra), which
downloads its own weights from Hugging Face on first use.
Source: [kha-white/manga-ocr](https://github.com/kha-white/manga-ocr)
(Apache-2.0). Trained on Manga109-s and synthetic data.

## Note on Manga109 (non-commercial)

CTD and MangaOCR were trained partly on **Manga109**. Manga109's terms
restrict commercial use. The app's MIT license covers this app's code only.
It does not grant rights to the models or their training data. If you plan
any commercial use, check each model's terms first.

*Planned: an anime-manga big-LaMa inpainting model (MIT) will be listed here
when it is wired in (roadmap step 5).*
