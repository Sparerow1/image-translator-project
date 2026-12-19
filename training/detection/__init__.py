"""Data tools for the custom text detector (boxes + pixel mask, D10).

Pipeline: read Manga109 (:mod:`.manga109`) → split by book (:mod:`.splits`)
→ cut spreads into pages (:mod:`.pages`) → auto masks (:mod:`.automask`) →
export (:mod:`.export`); plus synthetic pages (:mod:`.synthetic`) and the
hand-checked test set (:mod:`.testset`, :mod:`.review_tool`).
"""
