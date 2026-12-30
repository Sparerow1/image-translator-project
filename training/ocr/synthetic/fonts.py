"""Fonts for drawn OCR blocks: the detector's fonts plus more hands and print faces.

All are SIL Open Font License files from Google Fonts, kept in their own cache
folder so the detector's synthetic pages keep using the same fonts as before.
"""

from __future__ import annotations

from pathlib import Path

from training.detection.synthetic.fonts import FONT_SOURCES, FontSource, download_fonts

OCR_FONT_DIR = Path.home() / ".cache" / "image-translator-training" / "fonts-ocr"

OCR_FONT_SOURCES: tuple[FontSource, ...] = (
    *FONT_SOURCES,
    FontSource("ShipporiAntique-Regular.ttf",
               "shipporiantique/ShipporiAntique-Regular.ttf", "mincho"),
    FontSource("ZenAntique-Regular.ttf", "zenantique/ZenAntique-Regular.ttf", "mincho"),
    FontSource("ZenOldMincho-Black.ttf", "zenoldmincho/ZenOldMincho-Black.ttf", "mincho"),
    FontSource("BIZUDMincho-Regular.ttf", "bizudmincho/BIZUDMincho-Regular.ttf", "mincho"),
    FontSource("KaiseiDecol-Bold.ttf", "kaiseidecol/KaiseiDecol-Bold.ttf", "mincho"),
    FontSource("BIZUDGothic-Bold.ttf", "bizudgothic/BIZUDGothic-Bold.ttf", "gothic"),
    FontSource("ZenKakuGothicNew-Black.ttf",
               "zenkakugothicnew/ZenKakuGothicNew-Black.ttf", "gothic"),
    FontSource("MPLUS1p-Bold.ttf", "mplus1p/MPLUS1p-Bold.ttf", "gothic"),
    FontSource("KiwiMaru-Medium.ttf", "kiwimaru/KiwiMaru-Medium.ttf", "rounded"),
    FontSource("ReggaeOne-Regular.ttf", "reggaeone/ReggaeOne-Regular.ttf", "display"),
    FontSource("PottaOne-Regular.ttf", "pottaone/PottaOne-Regular.ttf", "display"),
    FontSource("DarumadropOne-Regular.ttf",
               "darumadropone/DarumadropOne-Regular.ttf", "handwriting"),
    FontSource("SlacksideOne-Regular.ttf",
               "slacksideone/SlacksideOne-Regular.ttf", "handwriting"),
    FontSource("NewTegomin-Regular.ttf", "newtegomin/NewTegomin-Regular.ttf", "handwriting"),
    FontSource("Stick-Regular.ttf", "stick/Stick-Regular.ttf", "handwriting"),
    FontSource("KleeOne-Regular.ttf", "kleeone/KleeOne-Regular.ttf", "handwriting"),
    FontSource("YujiSyuku-Regular.ttf", "yujisyuku/YujiSyuku-Regular.ttf", "handwriting"),
    FontSource("YujiBoku-Regular.ttf", "yujiboku/YujiBoku-Regular.ttf", "handwriting"),
)

OCR_FONT_STYLES: dict[str, str] = {source.filename: source.style for source in OCR_FONT_SOURCES}


def ocr_font_style(path: Path) -> str:
    """The style of font file ``path`` (``"other"`` if it is not one of ours)."""
    return OCR_FONT_STYLES.get(path.name, "other")


def download_ocr_fonts(font_dir: Path = OCR_FONT_DIR) -> list[Path]:
    """Download any missing font into ``font_dir`` and return all their paths.

    Raises:
        FontDownloadError: if a download fails or the file isn't a font.
    """
    return download_fonts(font_dir, OCR_FONT_SOURCES)
