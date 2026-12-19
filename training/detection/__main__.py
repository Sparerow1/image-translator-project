"""Command line for the detector data tools.

Usage (from the repo root)::

    python -m training.detection export   --manga109 <Manga109 folder> [--out DIR]
    python -m training.detection fonts    [--font-dir DIR]
    python -m training.detection synthetic --count 20000 [--out DIR]
    python -m training.detection testset  [--count 200] [--out DIR]
    python -m training.detection review   [--out DIR]

``--out`` defaults to ``~/datasets/manga109-detector``: keep generated data
outside the repo and outside OneDrive (D9).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from .fonts import DEFAULT_FONT_DIR, download_fonts, find_fonts

DEFAULT_OUT = Path.home() / "datasets" / "manga109-detector"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m training.detection",
                                     description=__doc__.split("\n\n")[0])
    parser.add_argument("-v", "--verbose", action="store_true")
    commands = parser.add_subparsers(dest="command", required=True)

    export = commands.add_parser("export", help="pages, auto masks and labels from Manga109")
    export.add_argument("--manga109", type=Path, required=True)
    export.add_argument("--out", type=Path, default=DEFAULT_OUT)
    export.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    export.add_argument("--books", nargs="*", help="only these books (for a quick try)")

    fonts = commands.add_parser("fonts", help="download the open-licence fonts")
    fonts.add_argument("--font-dir", type=Path, default=DEFAULT_FONT_DIR)

    synthetic = commands.add_parser("synthetic", help="pages with drawn-on text")
    synthetic.add_argument("--out", type=Path, default=DEFAULT_OUT)
    synthetic.add_argument("--count", type=int, default=20000)
    synthetic.add_argument("--split", default="train")
    synthetic.add_argument("--seed", type=int, default=0)
    synthetic.add_argument("--font-dir", type=Path, default=DEFAULT_FONT_DIR)

    testset = commands.add_parser("testset", help="draft the hand-checked test set")
    testset.add_argument("--out", type=Path, default=DEFAULT_OUT)
    testset.add_argument("--count", type=int, default=200)
    testset.add_argument("--seed", type=int, default=0)

    review = commands.add_parser("review", help="open the test-set review tool")
    review.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one command; returns the process exit code."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(message)s")
    if args.command == "export":
        from .export import export_manga109

        summary = export_manga109(args.manga109, args.out, books=args.books,
                                  workers=args.workers)
        print(json.dumps(summary, indent=2))
    elif args.command == "fonts":
        print(f"{len(download_fonts(args.font_dir))} fonts in {args.font_dir}")
    elif args.command == "synthetic":
        from .synthetic import make_synthetic_set

        fonts = find_fonts(args.font_dir)
        if not fonts:
            print("No fonts found: run `python -m training.detection fonts` first",
                  file=sys.stderr)
            return 1
        blocks = make_synthetic_set(args.out, args.out, args.count, fonts,
                                    split=args.split, seed=args.seed)
        print(f"{args.count} pages, {blocks} synthetic text blocks")
    elif args.command == "testset":
        from .testset import build_test_set

        test_set = build_test_set(args.out, count=args.count, seed=args.seed)
        flagged = sum(len(review.flagged) for review in test_set.reviews.values())
        print(f"{len(test_set.records)} test pages, {flagged} boxes flagged for checking "
              f"in {test_set.root}")
    elif args.command == "review":
        from .review_tool import run

        return run(args.out / "testset")
    return 0


if __name__ == "__main__":
    sys.exit(main())
