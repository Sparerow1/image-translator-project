"""Command line for the detector data and training tools.

Usage (from the repo root)::

    python -m training.detection export   --manga109 <Manga109 folder> [--out DIR]
    python -m training.detection fonts    [--font-dir DIR]
    python -m training.detection synthetic --count 20000 [--out DIR]
    python -m training.detection testset  [--count 200] [--out DIR]
    python -m training.detection review   [--out DIR]
    python -m training.detection train    --run RUN [--data DIR] [--epochs 30] ...
    python -m training.detection evaluate --checkpoint RUN/best.pt [--split val]
    python -m training.detection export-onnx --checkpoint RUN/best.pt --onnx OUT.onnx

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
    synthetic.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))

    testset = commands.add_parser("testset", help="draft the hand-checked test set")
    testset.add_argument("--out", type=Path, default=DEFAULT_OUT)
    testset.add_argument("--count", type=int, default=200)
    testset.add_argument("--seed", type=int, default=0)

    review = commands.add_parser("review", help="open the test-set review tool")
    review.add_argument("--out", type=Path, default=DEFAULT_OUT)

    train = commands.add_parser("train", help="train the detector (resumes RUN/last.pt)")
    train.add_argument("--run", type=Path, required=True, help="folder for this run")
    train.add_argument("--data", type=Path, default=DEFAULT_OUT)
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--batch-size", type=int, default=16)
    train.add_argument("--lr", type=float, default=1e-3)
    train.add_argument("--crop", type=int, default=768)
    train.add_argument("--workers", type=int, default=8)
    train.add_argument("--limit-train", type=int, help="only this many pages (smoke run)")
    train.add_argument("--val-pages", type=int, default=300)
    train.add_argument("--log-every", type=int, default=50)
    train.add_argument("--no-pretrained", action="store_true")
    train.add_argument("--no-synthetic", action="store_true")
    train.add_argument("--device", help="cuda or cpu (default: cuda if available)")

    evaluate = commands.add_parser("evaluate", help="score a checkpoint")
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--data", type=Path, default=DEFAULT_OUT)
    evaluate.add_argument("--split", default="val", choices=["train", "val", "test", "testset"])
    evaluate.add_argument("--limit", type=int, help="score only this many pages")
    evaluate.add_argument("--device", default="cpu")

    onnx = commands.add_parser("export-onnx", help="export a checkpoint for cv2.dnn")
    onnx.add_argument("--checkpoint", type=Path, required=True)
    onnx.add_argument("--onnx", type=Path, required=True)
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
                                    split=args.split, seed=args.seed, workers=args.workers)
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
    elif args.command == "train":
        from dataclasses import replace

        from .data import AugmentConfig
        from .train import TrainConfig, train

        config = TrainConfig(
            data_dir=str(args.data), run_dir=str(args.run), epochs=args.epochs,
            batch_size=args.batch_size, lr=args.lr, workers=args.workers,
            limit_train=args.limit_train, val_pages=args.val_pages, log_every=args.log_every,
            pretrained=not args.no_pretrained, synthetic=not args.no_synthetic,
            augment=replace(AugmentConfig(), crop=args.crop))
        if args.device:
            config.device = args.device
        print(json.dumps(train(config), indent=2))
    elif args.command == "evaluate":
        from .evaluate import evaluate_pages, scores_as_dict, split_records
        from .inference import predict
        from .train import load_model

        model = load_model(args.checkpoint, args.device)
        base, records = split_records(args.data, args.split, args.limit)
        scores = evaluate_pages(lambda g: predict(model, g, device=args.device), base, records)
        print(json.dumps(scores_as_dict(scores), indent=2))
    elif args.command == "export-onnx":
        from .onnx_export import check_onnx, export_onnx
        from .train import load_model

        model = load_model(args.checkpoint)
        export_onnx(model, args.onnx)
        print(f"Wrote {args.onnx}; cv2.dnn matches PyTorch (max diff "
              f"{check_onnx(model, args.onnx):.5f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
