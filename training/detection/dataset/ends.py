"""Cover, contents and publisher pages that Manga109 left without labels (D10, det-v4).

Manga109 boxes the story's text. The first and last pages of a book (cover,
contents, publisher's page) are often full of printed text with no box at all,
so in training they teach the detector that printed text on a plain page is
background. Such pages are left out; those that hold only art are no loss.
"""

from __future__ import annotations

from collections.abc import Iterable

from .export import PageRecord

END_PAGES = 4
"""How many double pages at each end of a book count as its ends."""


def without_unlabelled_ends(records: Iterable[PageRecord], ends: int = END_PAGES
                            ) -> list[PageRecord]:
    """``records`` without the pages at a book's ends that have no box at all.

    Args:
        records: Pages of whole books; each book's ends are taken from the
            lowest and highest page index among them.
        ends: Double pages at each end. ``0`` keeps every page.
    """
    records = list(records)
    spans: dict[str, tuple[int, int]] = {}
    for record in records:
        low, high = spans.get(record.book, (record.index, record.index))
        spans[record.book] = min(low, record.index), max(high, record.index)

    def at_an_end(record: PageRecord) -> bool:
        low, high = spans[record.book]
        return record.index < low + ends or record.index > high - ends

    return [record for record in records if record.boxes or not at_an_end(record)]
