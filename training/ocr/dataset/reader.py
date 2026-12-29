"""Let MangaOCR read exported blocks, to point :mod:`.clean` at odd labels.

Needs a GPU to be practical (about 120 blocks/s on a laptop RTX 3060). The
run resumes: pages already in the output file are skipped.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path

import cv2
import numpy as np

from training.detection.dataset.export import PageRecord, read_gray

logger = logging.getLogger(__name__)

MODEL_NAME = "kha-white/manga-ocr-base"
CROP_PADDING = 4  # As the app crops (``CropConfig.padding_px``).
INPUT_SIZE = 224
BATCH = 256
CHUNK_BLOCKS = 4096

#: Reads a batch of ``(n, 224, 224)`` crops, writing at most ``max_length`` tokens each.
ReadBatch = Callable[[np.ndarray, int], list[str]]


def finished_pages(path: Path) -> set[str]:
    """Return the pages already read, cutting off a half-written last line."""
    if not path.is_file():
        return set()
    data = path.read_bytes()  # Bytes: the cut can fall inside a character.
    end = data.rfind(b"\n") + 1
    if end < len(data):
        with path.open("r+b") as file:
            file.truncate(end)
    return {json.loads(line)["page"] for line in data[:end].splitlines()}


def page_crops(root: Path, record: PageRecord) -> np.ndarray:
    """Return the page's blocks as ``(n, 224, 224)`` grayscale crops."""
    page = read_gray(root / record.image)
    pad = CROP_PADDING
    crops = [page[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
             for x0, y0, x1, y1 in record.boxes]
    return np.stack([cv2.resize(crop, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA
                                if min(crop.shape) > INPUT_SIZE else cv2.INTER_LINEAR)
                     for crop in crops])


def read_sorted(crops: np.ndarray, lengths: Sequence[int], read_batch: ReadBatch) -> list[str]:
    """Read crops in batches of similar label length, returning them in input order.

    Short texts don't wait for long ones. Reads much longer than any label in
    the batch are cut; they already count as a disagreement.
    """
    order = sorted(range(len(lengths)), key=lengths.__getitem__)
    texts = [""] * len(order)
    for start in range(0, len(order), BATCH):
        picked = order[start:start + BATCH]
        limit = min(300, int(1.5 * lengths[picked[-1]]) + 12)
        for i, text in zip(picked, read_batch(crops[picked], limit), strict=True):
            texts[i] = "".join(text.split())
    return texts


def _chunks(root: Path, records: Iterable[PageRecord]
            ) -> Iterator[tuple[list[PageRecord], np.ndarray]]:
    pages: list[PageRecord] = []
    crops: list[np.ndarray] = []
    for record in records:
        pages.append(record)
        crops.append(page_crops(root, record))
        if sum(map(len, crops)) >= CHUNK_BLOCKS:
            yield pages, np.concatenate(crops)
            pages, crops = [], []
    if pages:
        yield pages, np.concatenate(crops)


def read_pages(root: Path, records: Iterable[PageRecord], out: Path,
               read_batch: ReadBatch) -> int:
    """Read every block of ``records`` and append one line per page to ``out``.

    Returns:
        How many blocks were read this time.
    """
    done = finished_pages(out)
    todo = [record for record in records if record.boxes and record.id not in done]
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out.open("a", encoding="utf-8") as file:
        for pages, crops in _chunks(root, todo):
            lengths = [len(text) for page in pages for text in page.texts]
            texts = iter(read_sorted(crops, lengths, read_batch))
            for page in pages:
                reads = [next(texts) for _ in page.boxes]
                file.write(json.dumps({"page": page.id, "reads": reads},
                                      ensure_ascii=False) + "\n")
            file.flush()
            count += len(lengths)
            logger.info("Read %d blocks", count)
    return count


def load_manga_ocr() -> ReadBatch:  # pragma: no cover - needs weights and a GPU
    """Return a greedy MangaOCR batch reader on the GPU (CPU if there is none)."""
    import torch
    from transformers import AutoTokenizer, VisionEncoderDecoderModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME).to(device, dtype).eval()

    def read_batch(crops: np.ndarray, max_length: int) -> list[str]:
        pixels = torch.from_numpy(crops).to(device, dtype).div_(127.5).sub_(1)
        with torch.inference_mode():
            tokens = model.generate(pixels[:, None].expand(-1, 3, -1, -1),
                                    max_length=max_length, num_beams=1)
        return tokenizer.batch_decode(tokens, skip_special_tokens=True)

    return read_batch
