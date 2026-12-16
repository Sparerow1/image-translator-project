# Bundled fonts (optional)

The app ships no fonts: they are large and have their own licenses. The
typeset stage finds one per target language instead
(`image_translator/typeset/fonts.py`):

1. A font in **this folder** (`*.ttf`, `*.otf`, `*.ttc`, `*.otc`) that covers
   the language. Put one here to override the system choice.
2. A common installed font. For Chinese: Microsoft YaHei, Noto Sans CJK SC,
   WenQuanYi and others. For English: Segoe UI, Arial, Noto Sans, DejaVu
   Sans and others.
3. Otherwise, English uses Pillow's built-in font. That font has no macron
   letters, so ō and ū show as boxes. Chinese can't be drawn at all, and the
   app says so when the job finishes.

Fonts here are not committed (see `.gitignore`/`docs/DECISIONS.md` D8).
