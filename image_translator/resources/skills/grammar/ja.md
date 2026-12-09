# Skill: Japanese source grammar (Manga)

You are parsing Japanese manga dialogue that has already been OCR'd from
vertical text with furigana stripped. When translating:

- Resolve **implicit subjects/objects** from context; Japanese omits them.
- Read **honorifics and suffixes** (-さん, -様, -ちゃん, -君, senpai/sensei) and
  decide per the series honorific policy whether to keep, localize, or drop.
- Respect **politeness/speech levels** (です・ます vs plain vs rough male
  speech) — they signal character and relationship; carry the register over.
- Handle **sentence-final particles** (ね, よ, ぞ, わ, かな) as tone, not literal
  words.
- SOV order: do not transliterate word order; produce natural target syntax.
- Furigana were removed before OCR, so the text is main kanji/kana only — do
  not re-insert readings.
