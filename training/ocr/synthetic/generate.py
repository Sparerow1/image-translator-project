"""Finished OCR training blocks: lettering on a bubble, screentone, black or real art.

Blocks look like the crops the app sends to OCR: at page size (letters mostly around
18 px), with the detector's loose box edges, scan blur and JPEG noise. They are written in
packs: ``0000.tar`` with the pictures and ``0000.jsonl`` with one line per picture. A pack
depends only on the seed, its number and the inputs, so an interrupted run can go on.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import random
import tarfile
from collections import Counter, OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from training.detection.dataset.export import PageRecord, read_gray

from ..dataset.reader import CROP_PADDING
from .corpus import Corpus, is_kanji, to_manga
from .fonts import ocr_font_style
from .render import CannotDrawError, Look, can_draw, render_text, usable_chars

logger = logging.getLogger(__name__)

PACK_BLOCKS = 5000
DRAWING_VERSION = 1
"""Raise this when the drawing code changes, so old and new packs are never mixed."""
BACKGROUNDS = ("bubble", "tone", "black", "art")


@dataclass(frozen=True, slots=True)
class BlockConfig:
    """How often each kind of block is drawn."""

    source_weights: tuple[tuple[str, float], ...] = (
        ("manga109", 0.3), ("tatoeba", 0.25), ("aozora", 0.25), ("rare", 0.2))
    style_weights: tuple[tuple[str, float], ...] = (
        ("mixed", 0.36), ("mincho", 0.1), ("gothic", 0.1), ("rounded", 0.08),
        ("handwriting", 0.27), ("display", 0.07), ("decorated", 0.02))
    """``mixed`` is kana in a mincho face with gothic kanji, the usual manga print."""
    background_weights: tuple[float, ...] = (0.68, 0.08, 0.1, 0.14)
    horizontal_prob: float = 0.12
    furigana_prob: float = 0.35
    typical_px: float = 18.0
    jpeg_quality: tuple[int, int] = (50, 95)


@dataclass(frozen=True, slots=True)
class DrawnBlock:
    """One finished block: a grayscale crop, its label and how it was made."""

    image: np.ndarray
    text: str
    source: str
    style: str
    background: str
    vertical: bool
    furigana: bool


class ArtPatches:
    """Random pieces of real pages without text.

    Text in the picture that isn't in the label would teach the model to skip text.
    ``unlabelled`` holds, per page id, the boxes of text Manga109 leaves out (signs and
    notes our detector found, sound effects). Pages missing from it aren't used, nor are
    pages without any labelled text: covers, contents and adverts, full of other print.
    """

    def __init__(self, root: Path, records: Sequence[PageRecord],
                 unlabelled: Mapping[str, Sequence[Sequence[int]]], keep: int = 48) -> None:
        records = [r for r in records if r.boxes and r.id in unlabelled]
        self._text = {r.id: [[int(v) for v in box] for box in (*r.boxes, *unlabelled[r.id])]
                      for r in records}
        self._root, self._records, self._keep = root, list(records), keep
        self._pages: OrderedDict[str, np.ndarray] = OrderedDict()

    @property
    def text_boxes(self) -> dict[str, list[list[int]]]:
        """The pages in use, with the boxes to stay out of."""
        return self._text

    def _page(self, record: PageRecord) -> np.ndarray:
        if record.id not in self._pages:
            self._pages[record.id] = read_gray(self._root / record.image)
            if len(self._pages) > self._keep:
                self._pages.popitem(last=False)
        return self._pages[record.id]

    def pick(self, height: int, width: int, rng: random.Random) -> np.ndarray | None:
        """A ``height`` x ``width`` piece, or ``None`` if no free one was found."""
        for _ in range(12 if self._records else 0):
            record = rng.choice(self._records)
            if record.width <= width or record.height <= height:
                continue
            x, y = rng.randrange(record.width - width), rng.randrange(record.height - height)
            if any(x < x1 and x0 < x + width and y < y1 and y0 < y + height
                   for x0, y0, x1, y1 in self._text[record.id]):
                continue
            patch = self._page(record)[y:y + height, x:x + width]
            if patch.std() > 12:  # Not just empty paper.
                return patch.copy()
        return None


def _weighted(pairs: Sequence[tuple[str, float]], rng: random.Random) -> str:
    return rng.choices([name for name, _ in pairs], [weight for _, weight in pairs])[0]


def _tone(shape: tuple[int, int], rng: random.Random) -> np.ndarray:
    """Flat grey or a dot screen."""
    paper = np.full(shape, rng.randint(150, 225), np.float32)
    if rng.random() < 0.6:
        pitch, angle = rng.uniform(3, 7), rng.uniform(0, math.pi / 2)
        ys, xs = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32) * (2 * math.pi / pitch)
        wave = (np.cos(xs * math.cos(angle) + ys * math.sin(angle))
                + np.cos(ys * math.cos(angle) - xs * math.sin(angle)))
        paper = 250 - rng.uniform(60, 130) / (1 + np.exp(-4 * (wave - rng.uniform(0.2, 1.2))))
    return paper.astype(np.float32)


def _draw_border(page: np.ndarray, ink: int, rng: random.Random) -> None:
    """A panel border along one edge, in the padding, where the box reaches it."""
    width = rng.randint(1, 3)
    edge = rng.choice((np.s_[:width], np.s_[-width:], np.s_[:, :width], np.s_[:, -width:]))
    page[edge] = ink


class BlockMaker:
    """Draws random blocks from a corpus."""

    def __init__(self, corpus: Corpus, fonts: Sequence[Path], art: ArtPatches | None = None,
                 config: BlockConfig | None = None) -> None:
        self.corpus, self.art, self.config = corpus, art, config or BlockConfig()
        self._by_style: dict[str, list[Path]] = {}
        for font in fonts:
            self._by_style.setdefault(ocr_font_style(font), []).append(font)
        self.fonts = list(fonts)
        self._rare = sorted(corpus.rare)
        self._sources = [(name, weight) for name, weight in self.config.source_weights
                         if (self._rare if name == "rare" else corpus.lines.get(name))]
        self._donors = [text for name, lines in corpus.lines.items()
                        if name != "manga109" for text in lines] or corpus.lines["manga109"]

    def pick_text(self, rng: random.Random) -> tuple[str, str]:
        """A random ``(text, source)``."""
        source = _weighted(self._sources, rng)
        if source == "manga109":
            return rng.choice(self.corpus.lines[source]), source
        length = max(2, rng.choice(self.corpus.lengths))
        if source != "rare":
            return to_manga(rng.choice(self.corpus.lines[source]), length, rng), source
        char = rng.choice(self._rare)
        found = self.corpus.rare[char]
        if found:
            return to_manga(rng.choice(found), length, rng, char), source
        # No sentence has it: a symbol goes to the end, a kanji or kana anywhere.
        text = to_manga(rng.choice(self._donors), length, rng)
        at = rng.randint(0, len(text)) if char.isalpha() else len(text)
        return text[:at] + char + text[at:], source

    @staticmethod
    def _covers(font: Path, chars: set[str], vertical: bool) -> bool:
        known = usable_chars(font, vertical)
        return all(can_draw(char, known) for char in chars)

    def pick_fonts(self, text: str, vertical: bool, rng: random.Random
                   ) -> tuple[str, Path, Path | None]:
        """``(style, font, kana font)`` that can draw all of ``text``.

        Raises:
            CannotDrawError: if no font can.
        """
        kanji = {char for char in text if is_kanji(char)}
        others = set(text) - kanji
        for _ in range(8):
            style = _weighted(self.config.style_weights, rng)
            if style == "mixed":
                gothic = [f for f in self._by_style.get("gothic", [])
                          if self._covers(f, kanji, vertical)]
                kana = [f for f in self._by_style.get("mincho", [])
                        if self._covers(f, others, vertical)]
                if gothic and kana:
                    return style, rng.choice(gothic), rng.choice(kana)
                continue
            fonts = [f for f in self._by_style.get(style, [])
                     if self._covers(f, set(text), vertical)]
            if fonts:
                return style, rng.choice(fonts), None
        fonts = [f for f in self.fonts if self._covers(f, set(text), vertical)]
        if not fonts:
            raise CannotDrawError(f"No font can draw {text!r}")
        font = rng.choice(fonts)
        return ocr_font_style(font), font, None

    def make(self, rng: random.Random) -> DrawnBlock:
        """Draw one random block."""
        while True:
            text, source = self.pick_text(rng)
            try:
                return self.draw(text, rng, source=source)
            except CannotDrawError as exc:
                logger.debug("Skipped a text: %s", exc)

    def draw(self, text: str, rng: random.Random, *, source: str = "") -> DrawnBlock:
        """Draw ``text`` with a random look.

        Raises:
            CannotDrawError: if no font has all of its characters.
        """
        config = self.config
        vertical = rng.random() >= config.horizontal_prob
        style, font, kana_font = self.pick_fonts(text, vertical, rng)
        by_hand = style == "handwriting"
        background = rng.choices(BACKGROUNDS, config.background_weights)[0]
        has_kanji = any(map(is_kanji, text))
        furigana = has_kanji and rng.random() < config.furigana_prob
        font_px = min(70.0, max(11.0, config.typical_px * math.exp(rng.gauss(0, 0.22))))
        if len(text) <= 12 and rng.random() < 0.12:
            font_px = rng.uniform(28, 64)
        outlined = background == "art" or (
            background == "tone" and (by_hand or rng.random() < 0.4))
        tilted = rng.random() < (0.3 if by_hand else 0.1)
        look = Look(
            font, font_px, vertical, kana_font, weight=rng.randint(400, 900),
            line_gap=rng.uniform(0.12, 0.5) + (0.3 if furigana else 0),
            tracking=rng.uniform(-0.04, 0.1),
            furigana=rng.choice((1.0, 1.0, 0.4)) if furigana else 0.0,
            outline=rng.uniform(0.08, 0.18) if outlined else 0.0,
            shaky=rng.uniform(0.3, 1.0) if by_hand else 0.0,
            stagger=rng.choice((0.0, 0.0, 1.0)),
            rotation=rng.gauss(0, 6 if by_hand else 3) if tilted else 0.0)
        per_line = rng.uniform(3, 8.5) if vertical else rng.uniform(5, 14)
        letters, inked = render_text(text, max(1, round(len(text) / per_line)), look, rng)
        image, background = self._compose(letters, inked, background, outlined, rng)
        return DrawnBlock(self._scan(image, rng), text, source, style, background, vertical,
                          look.furigana > 0)

    def _compose(self, letters: np.ndarray, inked: np.ndarray, background: str, outlined: bool,
                 rng: random.Random) -> tuple[np.ndarray, str]:
        """Put the letters on a background, with a box as loose as a detector's."""
        # The box may cut one pixel off the ink; the app's padding then adds some back.
        pads = [CROP_PADDING + max(-1, round(rng.gauss(4, 3.5))) for _ in range(4)]
        shape = (letters.shape[0] + pads[0] + pads[1], letters.shape[1] + pads[2] + pads[3])
        # Most scans are cleaned to pure black on pure white.
        ink, paper = (0, 255) if rng.random() < 0.7 else (rng.randint(0, 45), rng.randint(225, 254))
        page = None
        if background == "art":
            page = self.art.pick(*shape, rng) if self.art else None
            if page is None:
                background = "tone"
        if page is None:
            page = np.full(shape, paper, np.float32)
            if background == "tone":
                page = _tone(shape, rng)
            elif background == "black":
                page = np.full(shape, ink, np.float32)
                ink = paper
            elif rng.random() < 0.4:
                page = self._bubble(shape, paper, rng)
            if background in ("bubble", "black") and rng.random() < 0.15:
                _draw_border(page, ink, rng)
        page = page.astype(np.float32)
        inside = np.s_[pads[0]:pads[0] + letters.shape[0], pads[2]:pads[2] + letters.shape[1]]
        if outlined:
            if rng.random() < 0.35:
                ink, paper = paper, ink
            page[inside] += (paper - page[inside]) * inked
        page[inside] += (ink - page[inside]) * letters
        return page, background

    def _bubble(self, shape: tuple[int, int], paper: int, rng: random.Random) -> np.ndarray:
        """White paper with the bubble's edge, and what lies outside it, in the corners."""
        height, width = shape
        outside = self.art.pick(height, width, rng) if self.art and rng.random() < 0.6 else None
        page = np.full(shape, paper, np.uint8) if outside is None else outside
        reach = rng.uniform(1.42, 1.75)  # sqrt(2) and more: the text's corners stay inside.
        center = (width // 2, height // 2)
        axes = (max(1, round(width / 2 * reach)), max(1, round(height / 2 * reach)))
        cv2.ellipse(page, center, axes, 0, 0, 360, int(paper), -1)
        cv2.ellipse(page, center, axes, 0, 0, 360, rng.randint(0, 50), rng.randint(1, 3),
                    cv2.LINE_AA)
        return page

    def _scan(self, image: np.ndarray, rng: random.Random) -> np.ndarray:
        """Blur a little and pass through JPEG, as scanned pages are."""
        if rng.random() < 0.35:
            image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.3, 0.8))
        if rng.random() < 0.25:
            noise = np.random.default_rng(rng.getrandbits(64))
            image = image + noise.normal(0, rng.uniform(1, 6), image.shape)
        gray = np.clip(image + 0.5, 0, 255).astype(np.uint8)
        quality = rng.randint(*self.config.jpeg_quality)
        return cv2.imdecode(cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, quality])[1],
                            cv2.IMREAD_GRAYSCALE)


def write_pack(maker: BlockMaker, out: Path, number: int, blocks: int, seed: int) -> Counter[str]:
    """Write pack ``number`` with ``blocks`` blocks; return counts of what was drawn.

    The ``.jsonl`` is renamed into place last: a pack that has one is complete.
    """
    rng = random.Random(f"{seed}/{number}")
    counts: Counter[str] = Counter()
    tar_part, list_part = out / f"{number:04d}.tar.part", out / f"{number:04d}.jsonl.part"
    with tarfile.open(tar_part, "w") as tar, list_part.open("w", encoding="utf-8") as listing:
        for i in range(blocks):
            block = maker.make(rng)
            name = f"{number:04d}-{i:05d}.png"
            data = io.BytesIO()
            Image.fromarray(block.image).save(data, format="PNG")
            info = tarfile.TarInfo(name)
            info.size = data.tell()
            data.seek(0)
            tar.addfile(info, data)
            listing.write(json.dumps({
                "image": name, "text": block.text, "source": block.source, "style": block.style,
                "background": block.background, "vertical": block.vertical,
                "furigana": block.furigana}, ensure_ascii=False) + "\n")
            counts.update((block.source, block.style, block.background,
                           "vertical" if block.vertical else "horizontal"))
            counts["furigana"] += block.furigana
    tar_part.replace(out / f"{number:04d}.tar")
    list_part.replace(out / f"{number:04d}.jsonl")
    return counts


def read_pack(out: Path, number: int) -> Iterator[tuple[np.ndarray, dict]]:
    """Yield ``(picture, listing entry)`` for each block of a pack."""
    with tarfile.open(out / f"{number:04d}.tar") as tar, \
            (out / f"{number:04d}.jsonl").open(encoding="utf-8") as listing:
        for member, line in zip(tar, listing, strict=True):
            entry = json.loads(line)
            if member.name != entry["image"]:
                raise ValueError(f"Pack {number}: {member.name} is listed as {entry['image']}")
            yield np.asarray(Image.open(tar.extractfile(member))), entry


def _is_complete(out: Path, number: int, blocks: int) -> bool:
    listing = out / f"{number:04d}.jsonl"
    if not listing.is_file():
        return False
    with listing.open("rb") as file:
        return sum(1 for _ in file) == blocks


def _check_same_run(maker: BlockMaker, out: Path, seed: int) -> None:
    """Refuse to mix packs drawn from other text, fonts, art, settings, rules or seed."""
    corpus = maker.corpus
    content = json.dumps([DRAWING_VERSION, corpus.lines, corpus.rare, corpus.lengths,
                          sorted(corpus.charset),
                          [font.name for font in maker.fonts], repr(maker.config),
                          maker.art.text_boxes if maker.art else None, seed])
    run = hashlib.sha256(content.encode()).hexdigest()
    path = out / "run.txt"
    if path.is_file():
        if path.read_text() != run:
            raise ValueError(f"{out} holds packs from other settings; use a new folder")
    elif any(out.glob("*.jsonl")):
        raise ValueError(f"{out} holds packs of unknown settings; use a new folder")
    else:
        path.write_text(run)


_worker: tuple[BlockMaker, Path, int] | None = None


def _start_worker(maker: BlockMaker, out: Path, seed: int) -> None:
    global _worker
    cv2.setNumThreads(1)
    _worker = maker, out, seed


def _work(job: tuple[int, int]) -> Counter[str]:
    maker, out, seed = _worker
    return write_pack(maker, out, *job, seed)


def write_packs(maker: BlockMaker, out: Path, count: int, *, seed: int = 0, workers: int = 1
                ) -> Counter[str]:
    """Write ``count`` blocks into packs under ``out``, skipping complete packs.

    Raises:
        ValueError: if ``out`` holds packs drawn with other inputs.

    Returns:
        Counts of what this call drew.
    """
    out.mkdir(parents=True, exist_ok=True)
    _check_same_run(maker, out, seed)
    jobs = [(n, min(PACK_BLOCKS, count - n * PACK_BLOCKS))
            for n in range(math.ceil(count / PACK_BLOCKS))]
    jobs = [job for job in jobs if not _is_complete(out, *job)]
    total: Counter[str] = Counter()
    if workers <= 1:
        for job in jobs:
            total += write_pack(maker, out, *job, seed)
        return total
    with ProcessPoolExecutor(workers, initializer=_start_worker,
                             initargs=(maker, out, seed)) as pool:
        for done, counts in enumerate(pool.map(_work, jobs), 1):
            total += counts
            logger.info("%d of %d packs written", done, len(jobs))
    return total
