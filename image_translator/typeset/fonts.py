"""Find a font that can render the target language.

Fonts are not shipped with the app (their size and licenses; see
``resources/fonts/README.md``), so the typeset stage looks for one:

1. any font dropped into ``resources/fonts/`` that covers the language;
2. a well-known installed font for the language (e.g. Microsoft YaHei, Noto
   Sans CJK SC, WenQuanYi for Simplified Chinese), searched in the usual
   Windows / Linux / macOS font folders, plus the Windows fonts folder as
   seen from WSL;
3. for Chinese, as a last resort, any installed font that has the glyphs.

English prefers a common installed font too, because Pillow's built-in font
lacks the macron letters of romanized Japanese names (ō, ū); without one it
falls back to that built-in font. Chinese needs a CJK font: without one every
character renders as a missing-glyph box.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import ImageFont

from ..config import RESOURCES_DIR

logger = logging.getLogger(__name__)

FONTS_DIR = RESOURCES_DIR / "fonts"
FONT_SUFFIXES = (".ttf", ".otf", ".ttc", ".otc")

# Characters a font must render to count as covering the language. The EN
# sample includes the macron vowels of romanized names (Shin'ichirō, Yūta); the
# ZH sample mixes common characters with simplified-only forms (们, 这, 说).
# JA is not a target language; the app window uses it to show the source text.
COVERAGE_SAMPLES: dict[str, str] = {"en": "Agōū", "zh": "中文们这说", "ja": "日本語あア"}
# What a font must draw for the language to be readable at all (the missing-
# font notice); Pillow's built-in font meets this for English.
REQUIRED_SAMPLES: dict[str, str] = {"en": "Ag", "zh": "中文们这说", "ja": "日本語あア"}

# Installed fonts to prefer per language, best first (lower-case file names).
PREFERRED_FONTS: dict[str, tuple[str, ...]] = {
    "en": (
        "segoeui.ttf",  # Segoe UI (Windows)
        "arial.ttf",
        "notosans-regular.ttf",
        "dejavusans.ttf",
        "liberationsans-regular.ttf",
        "ubuntu-r.ttf",
        "helvetica.ttc",
    ),
    "zh": (
        "msyh.ttc",  # Microsoft YaHei (every Windows install)
        "notosanscjksc-regular.otf",
        "notosanscjk-regular.ttc",
        "sourcehansanssc-regular.otf",
        "sourcehansans-regular.ttc",
        "notosanssc-regular.otf",
        "notosanssc-regular.ttf",
        "notosanssc-vf.ttf",
        "notosanssc[wght].ttf",
        "wqy-microhei.ttc",
        "wqy-zenhei.ttc",
        "pingfang.ttc",
        "hiragino sans gb.ttc",
        "simhei.ttf",
        "deng.ttf",
        "droidsansfallbackfull.ttf",
        "simsun.ttc",
    ),
    "ja": (
        "meiryo.ttc",  # Meiryo (Windows); about as heavy as YaHei on screen
        "yugothm.ttc",
        "yugothr.ttc",
        "msgothic.ttc",
        "notosanscjkjp-regular.otf",
        "notosanscjk-regular.ttc",
        "notosansjp-regular.otf",
        "notosansjp-regular.ttf",
        "notosansjp-vf.ttf",
        "notosansjp[wght].ttf",
        "ipagp.ttf",
        "ipag.ttf",
        "takaopgothic.ttf",
        "vl-pgothic-regular.ttf",
        "hiragino kaku gothic pron.ttc",
    ),
}

# Family-name hints for picking the right language's face in a collection
# (e.g. "Noto Sans CJK SC" among its JP/KR/TC/HK faces).
_FACE_HINTS: dict[str, tuple[str, ...]] = {
    "zh": (" SC", "GB", "YaHei", "Simplified"), "ja": (" JP",)}
_MAX_FACES = 32
_PROBE_SIZE = 24
_MISSING_PROBE = "\U0010FFFD"  # a private-use code point no font draws


@dataclass(frozen=True, slots=True)
class FontChoice:
    """A font file and, for a collection (``.ttc``), which face to use."""

    path: Path
    index: int = 0


def load_font(choice: FontChoice, size: int) -> ImageFont.FreeTypeFont:
    """Load ``choice`` at ``size`` px, at its Regular weight if it is variable.

    Raises:
        OSError: If the file cannot be read as a font.
    """
    font = ImageFont.truetype(str(choice.path), size, index=choice.index)
    _use_regular_weight(font)
    return font


def font_covers(font: ImageFont.FreeTypeFont | ImageFont.ImageFont, text: str) -> bool:
    """True if ``font`` draws every non-space character of ``text``.

    A character the font lacks is drawn as its missing-glyph box, which looks
    the same as the box for a code point no font has.
    """
    probe = font.getmask(_MISSING_PROBE)
    probe_bytes = bytes(probe)
    for char in text:
        if char.isspace():
            continue
        mask = font.getmask(char)
        if mask.size == probe.size and bytes(mask) == probe_bytes:
            return False
    return True


def system_font_dirs() -> list[Path]:
    """The usual font folders on this machine that exist, without duplicates."""
    home = Path.home()
    candidates: list[Path] = []
    if windir := os.environ.get("WINDIR"):
        candidates.append(Path(windir) / "Fonts")
    if local := os.environ.get("LOCALAPPDATA"):
        candidates.append(Path(local) / "Microsoft" / "Windows" / "Fonts")
    candidates += [
        home / ".local" / "share" / "fonts",
        home / ".fonts",
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
        Path("/System/Library/Fonts"),
        Path("/Library/Fonts"),
        home / "Library" / "Fonts",
        Path("/mnt/c/Windows/Fonts"),  # Windows fonts seen from WSL
    ]
    seen: set[Path] = set()
    dirs: list[Path] = []
    for path in candidates:
        if path in seen or not path.is_dir():
            continue
        seen.add(path)
        dirs.append(path)
    return dirs


def find_font(target_lang: str, *, search_dirs: tuple[Path, ...] | None = None,
              bundled_dir: Path | None = None) -> FontChoice | None:
    """Find a font that renders ``target_lang`` ("en", "zh" or "ja").

    Args:
        target_lang: Language code.
        search_dirs: Installed-font folders to search; the usual system
            folders when None (tests pass a temp folder).
        bundled_dir: Folder of app-supplied fonts; ``resources/fonts/`` when
            None.

    Returns:
        The font to use, or None when nothing suitable was found (English then
        uses Pillow's default font; Chinese cannot be rendered).
    """
    dirs = tuple(system_font_dirs()) if search_dirs is None else tuple(search_dirs)
    return _find_font_cached(target_lang, dirs, bundled_dir or FONTS_DIR)


def clear_font_cache() -> None:
    """Forget earlier :func:`find_font` results (after fonts were installed)."""
    _find_font_cached.cache_clear()


@lru_cache(maxsize=32)
def _find_font_cached(target_lang: str, search_dirs: tuple[Path, ...],
                      bundled_dir: Path) -> FontChoice | None:
    sample = COVERAGE_SAMPLES.get(target_lang, COVERAGE_SAMPLES["en"])
    hints = _FACE_HINTS.get(target_lang, ())
    for path in _font_files([bundled_dir]):
        if choice := _covering_face(path, sample, hints):
            return choice

    preferred = PREFERRED_FONTS.get(target_lang, ())
    # Cheap first pass: preferred fonts sitting directly in a font folder
    # (Windows keeps every font flat in one folder), without listing it.
    for name in preferred:
        for folder in search_dirs:
            path = _existing_file(folder, name)
            if path and (choice := _covering_face(path, sample, hints)):
                return choice

    # Linux keeps fonts in subfolders (truetype/dejavu/DejaVuSans.ttf) with
    # mixed-case names: match preferred names case-insensitively, recursively.
    installed = _font_files(search_dirs)
    by_name: dict[str, Path] = {}
    for path in installed:
        by_name.setdefault(path.name.lower(), path)
    for name in preferred:
        if (path := by_name.get(name)) and (
                choice := _covering_face(path, sample, hints)):
            return choice

    if target_lang == "en":
        return None  # Pillow's built-in font (no macron letters).
    for path in installed:
        if choice := _covering_face(path, sample, hints):
            logger.info("Using installed font %s for '%s' text", path, target_lang)
            return choice
    logger.warning("No installed font can render '%s' text", target_lang)
    return None


def _existing_file(folder: Path, name: str) -> Path | None:
    """``folder/name`` if it exists, matching the name's case loosely."""
    for candidate in {name, name.upper(), name.title()}:
        path = folder / candidate
        if path.is_file():
            return path
    return None


def _font_files(dirs) -> list[Path]:  # noqa: ANN001 - iterable of Path
    """Font files under ``dirs`` (recursive), sorted for a stable choice."""
    files: list[Path] = []
    for folder in dirs:
        if not Path(folder).is_dir():
            continue
        try:
            files += sorted(p for p in Path(folder).rglob("*")
                            if p.suffix.lower() in FONT_SUFFIXES and p.is_file())
        except OSError:
            logger.debug("Could not list fonts in %s", folder, exc_info=True)
    return files


def _covering_face(path: Path, sample: str, hints: tuple[str, ...]
                   ) -> FontChoice | None:
    """The face of ``path`` that draws ``sample``, preferring a hinted family."""
    covering: list[tuple[FontChoice, str]] = []
    for index in range(_MAX_FACES):
        choice = FontChoice(path, index)
        try:
            font = load_font(choice, _PROBE_SIZE)
        except OSError:
            break  # past the last face (or not a font at all)
        if font_covers(font, sample):
            covering.append((choice, font.getname()[0] or ""))
        if path.suffix.lower() not in (".ttc", ".otc"):
            break
    for choice, family in covering:
        if any(hint in family for hint in hints):
            return choice
    return covering[0][0] if covering else None


def _use_regular_weight(font: ImageFont.FreeTypeFont) -> None:
    """Switch a variable font to its Regular instance (some default to Thin)."""
    try:
        names = font.get_variation_names()
    except (OSError, AttributeError):
        return  # not a variable font
    for name in names:
        label = name.decode() if isinstance(name, bytes) else str(name)
        if label.lower() == "regular":
            try:
                font.set_variation_by_name(name)
            except (OSError, ValueError):
                logger.debug("Could not select Regular in %s", font.getname())
            return
