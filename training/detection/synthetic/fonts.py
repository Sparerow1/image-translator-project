"""Open-licence Japanese fonts for synthetic training pages.

All fonts are SIL Open Font License (OFL) from the Google Fonts repository.
They are downloaded on demand into a cache folder and never committed or
shipped (same rule as the app's fonts, D8). The mix covers gothic, mincho,
rounded, heavy display and several handwriting styles, because real manga
lettering is often hand-drawn.
"""

from __future__ import annotations

import logging
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from PIL import ImageFont

logger = logging.getLogger(__name__)

_BASE_URL = "https://raw.githubusercontent.com/google/fonts/main/ofl/"
DEFAULT_FONT_DIR = Path.home() / ".cache" / "image-translator-training" / "fonts"


@dataclass(frozen=True, slots=True)
class FontSource:
    """One downloadable font file."""

    filename: str
    path: str
    """Path under the Google Fonts ``ofl/`` folder (URL-quoted)."""
    style: str

    @property
    def url(self) -> str:
        return _BASE_URL + self.path


FONT_SOURCES: tuple[FontSource, ...] = (
    FontSource("NotoSansJP.ttf", "notosansjp/NotoSansJP%5Bwght%5D.ttf", "gothic"),
    FontSource("NotoSerifJP.ttf", "notoserifjp/NotoSerifJP%5Bwght%5D.ttf", "mincho"),
    FontSource("ShipporiMincho-Bold.ttf", "shipporimincho/ShipporiMincho-Bold.ttf", "mincho"),
    FontSource("ZenMaruGothic-Bold.ttf", "zenmarugothic/ZenMaruGothic-Bold.ttf", "rounded"),
    FontSource("MPLUSRounded1c-Bold.ttf", "mplusrounded1c/MPLUSRounded1c-Bold.ttf", "rounded"),
    FontSource("DelaGothicOne-Regular.ttf", "delagothicone/DelaGothicOne-Regular.ttf",
               "display"),
    FontSource("RocknRollOne-Regular.ttf", "rocknrollone/RocknRollOne-Regular.ttf", "display"),
    FontSource("MochiyPopOne-Regular.ttf", "mochiypopone/MochiyPopOne-Regular.ttf", "display"),
    FontSource("KleeOne-SemiBold.ttf", "kleeone/KleeOne-SemiBold.ttf", "handwriting"),
    FontSource("YuseiMagic-Regular.ttf", "yuseimagic/YuseiMagic-Regular.ttf", "handwriting"),
    FontSource("HachiMaruPop-Regular.ttf", "hachimarupop/HachiMaruPop-Regular.ttf",
               "handwriting"),
    FontSource("ZenKurenaido-Regular.ttf", "zenkurenaido/ZenKurenaido-Regular.ttf",
               "handwriting"),
    FontSource("Yomogi-Regular.ttf", "yomogi/Yomogi-Regular.ttf", "handwriting"),
    # Outlined / layered display letters, for titles and decorated text.
    FontSource("RampartOne-Regular.ttf", "rampartone/RampartOne-Regular.ttf", "decorated"),
    FontSource("TrainOne-Regular.ttf", "trainone/TrainOne-Regular.ttf", "decorated"),
)

FONT_STYLES: dict[str, str] = {source.filename: source.style for source in FONT_SOURCES}
"""Style of each known font file (``gothic``, ``handwriting``, ``display``, ...)."""


def font_style(path: Path) -> str:
    """The style of font file ``path`` (``"other"`` if it is not one of ours)."""
    return FONT_STYLES.get(path.name, "other")


class FontDownloadError(RuntimeError):
    """A font could not be downloaded or is not a usable font file."""


def download_fonts(font_dir: Path = DEFAULT_FONT_DIR,
                   sources: tuple[FontSource, ...] = FONT_SOURCES, *,
                   timeout: float = 60.0) -> list[Path]:
    """Download any missing fonts into ``font_dir`` and return all their paths.

    Raises:
        FontDownloadError: if a download fails or the file isn't a font.
    """
    font_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for source in sources:
        path = font_dir / source.filename
        if not path.is_file():
            logger.info("Downloading font %s", source.filename)
            partial = path.with_suffix(".part")
            try:
                with urllib.request.urlopen(source.url, timeout=timeout) as response:
                    partial.write_bytes(response.read())
            except (urllib.error.URLError, OSError) as exc:
                partial.unlink(missing_ok=True)
                raise FontDownloadError(f"Cannot download {source.url}: {exc}") from exc
            _check_font(partial)
            partial.replace(path)
        paths.append(path)
    return paths


def _check_font(path: Path) -> None:
    try:
        ImageFont.truetype(str(path), 20)
    except OSError as exc:
        path.unlink(missing_ok=True)
        raise FontDownloadError(f"Not a usable font file: {path.name}") from exc


def find_fonts(font_dir: Path = DEFAULT_FONT_DIR) -> list[Path]:
    """Return the ``.ttf``/``.otf`` files already in ``font_dir``, sorted."""
    if not font_dir.is_dir():
        return []
    return sorted(p for p in font_dir.iterdir() if p.suffix.lower() in {".ttf", ".otf"})
