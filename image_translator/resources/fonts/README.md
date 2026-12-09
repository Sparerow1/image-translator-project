# Bundled fonts

Drop high-coverage CJK + Latin TrueType/OpenType fonts here (e.g. Noto Sans
CJK) for the typeset stage. `FontResolver` picks the first `*.ttf`/`*.otf` it
finds; if none are present it falls back to Pillow's scalable default font
(Latin-only glyph coverage).

Fonts are **not** committed — they are large and may have their own licenses.
Add them locally or bundle them at packaging time.
