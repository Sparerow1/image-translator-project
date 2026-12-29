"""Command line for the OCR data tools.

Usage (from the repo root)::

    python -m training.ocr read  [--data DIR] [--split train] [--out DIR]
    python -m training.ocr clean [--data DIR] [--split train] [--out DIR] [--decisions FILE]

``read`` lets MangaOCR read every block (only to find odd labels), ``clean``
writes ``<split>.jsonl`` and ``<split>-summary.json``. ``--data`` is the
detector export; ``--out`` defaults to ``~/datasets/manga109-ocr``: keep both
outside the repo and outside OneDrive (D9).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from training.detection.dataset.export import read_labels

from .dataset.clean import apply_decisions, clean_page, read_reads, summarize, write_blocks

DEFAULT_DATA = Path.home() / "datasets" / "manga109-detector"
DEFAULT_OUT = Path.home() / "datasets" / "manga109-ocr"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m training.ocr",
                                     description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("read", "MangaOCR reads every block"),
                       ("clean", "write cleaned labels")):
        command = commands.add_parser(name, help=text)
        command.add_argument("--data", type=Path, default=DEFAULT_DATA)
        command.add_argument("--split", default="train", choices=["train", "val"])
        command.add_argument("--out", type=Path, default=DEFAULT_OUT)
        if name == "clean":
            command.add_argument("--decisions", type=Path, help="checked answers (JSON)")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one command. Returns the process exit code."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    root = args.data / "manga109" / args.split
    labels = root / "labels.jsonl"
    if not labels.is_file():
        print(f"No exported labels at {labels}", file=sys.stderr)
        return 1
    records = read_labels(labels)
    reads_path = args.out / f"mangaocr-{args.split}.jsonl"
    if args.command == "read":
        from .dataset.reader import load_manga_ocr, read_pages

        print(f"Read {read_pages(root, records, reads_path, load_manga_ocr())} blocks")
        return 0
    reads = read_reads(reads_path) if reads_path.is_file() else {}
    blocks = [block for record in records for block in clean_page(record, reads.get(record.id))]
    if args.decisions:
        apply_decisions(blocks, json.loads(args.decisions.read_text(encoding="utf-8")))
    write_blocks(blocks, args.out / f"{args.split}.jsonl")
    summary = json.dumps(summarize(blocks), indent=2, ensure_ascii=False)
    (args.out / f"{args.split}-summary.json").write_text(summary, encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
