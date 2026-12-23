"""Named settings for synthetic pages, one per training run (D10)."""

from __future__ import annotations

from .generate import SyntheticConfig

RECIPES: dict[str, SyntheticConfig] = {
    # Aimed at what det-v3 misses on the hard-case set. With 26,000 pages and
    # 896 px crops about 20 % of all training samples show pen-written notes,
    # 13 % large lettering, 10 % printed paragraphs and 8 % side text.
    "det-v4": SyntheticConfig(
        font_style_weights=(("handwriting", 3.0), ("decorated", 2.0)),
        big_text_prob=0.1,
        shout_prob=0.15,
        title_prob=0.1,
        style_weights=(0.35, 0.35, 0.15, 0.15, 0.08, 0.05, 0.08, 0.0, 0.0, 0.0, 0.05),
        lettering_prob=0.4,
        lettering_font_px=(100, 300),
        lettering_style_weights=(0.35, 0.3, 0.1, 0.05, 0.05, 0.03, 0.12,
                                 0.1, 0.08, 0.08, 0.24),
        side_text_prob=0.17,
        side_title_prob=0.3,
        side_strip_weights=(1.0, 2.0, 1.0),
        note_prob=0.34,
        note_paragraph_prob=0.45,
        note_paragraph_lines=(3, 16),
        note_paragraph_chars=(7, 24),
        paragraph_prob=0.14,
        blank_page_prob=0.08,
    ),
}
