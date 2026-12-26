"""Command line for the detector data and training tools.

Usage (from the repo root)::

    python -m training.detection export   --manga109 <Manga109 folder> [--out DIR]
    python -m training.detection fonts    [--font-dir DIR]
    python -m training.detection hints    --checkpoint RUN/best.pt --hints FILE [--manga109 ZIP]
    python -m training.detection synthetic --count 20000 [--out DIR] [--hints FILE] ...
    python -m training.detection testset  [--count 200] [--out DIR]
    python -m training.detection review   [--out DIR] [--set testset|hardset]
    python -m training.detection hardset  --pages IDS.json [--images PNG ...] [--out DIR]
    python -m training.detection train    --run RUN [--data DIR] [--epochs 30] ...
    python -m training.detection benchmark [--batch-sizes 32 128] [--together] ...
    python -m training.detection evaluate --checkpoint RUN/best.pt [--split val]
    python -m training.detection validate --checkpoints RUN/rounds/*.pt [--hints FILE]
    python -m training.detection erase-check --checkpoint RUN/best.pt [--split val] ...
    python -m training.detection erase-check --ctd [--partial-ratio 0 0.3 0.5] ...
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

from .synthetic.fonts import DEFAULT_FONT_DIR, download_fonts, find_fonts

DEFAULT_OUT = Path.home() / "datasets" / "manga109-detector"
BACKBONE_NAMES = ["resnet34", "regnet_x_3_2gf"]
VARIANT_NAMES = ["plain", "fused", "compile", "fast"]
SPLITS = ["train", "val", "val-hard", "test", "testset", "hardset"]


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
    synthetic.add_argument("--hints", type=Path,
                           help="page hints: keep drawn text off unlabelled text")
    synthetic.add_argument("--style-weight", action="append", default=[], metavar="STYLE=W",
                           help="font style weight, e.g. handwriting=3 (repeatable)")
    synthetic.add_argument("--big-text-prob", type=float, default=0.0,
                           help="share of blocks drawn as large titles")
    synthetic.add_argument("--fill-weight", action="append", default=[], metavar="STYLE=W",
                           help="letter style weight, e.g. panel=0.1 (repeatable; styles: "
                                "plain outlined inverted hollow screentone crosshatch panel "
                                "double_rim split gradient shadow)")
    synthetic.add_argument("--shout-prob", type=float, default=0.0,
                           help="share of blocks drawn as big slanted shouts")
    synthetic.add_argument("--title-prob", type=float, default=0.0,
                           help="share of blocks drawn as title lines")
    synthetic.add_argument("--lettering-prob", type=float, default=0.0,
                           help="share of pages with a block of large lettering (1-4 lines)")
    synthetic.add_argument("--side-text-prob", type=float, default=0.0,
                           help="share of pages with a tall text column at the page edge")
    synthetic.add_argument("--note-prob", type=float, default=0.0,
                           help="share of pages with pen-written notes (arrows, hearts)")
    synthetic.add_argument("--recipe",
                           help="a named mix, e.g. det-v4; replaces every style and share option")
    synthetic.add_argument("--skip-unlabelled-ends", action="store_true",
                           help="leave out cover, contents and publisher pages without labels")

    hints = commands.add_parser("hints", help="ignore regions + hard pages from a checkpoint")
    hints.add_argument("--checkpoint", type=Path, required=True)
    hints.add_argument("--hints", type=Path, required=True, help="output file (JSON lines)")
    hints.add_argument("--data", type=Path, default=DEFAULT_OUT)
    hints.add_argument("--split", default="train", choices=["train", "val", "test"])
    hints.add_argument("--manga109", type=Path,
                       help="Manga109 release folder or .zip: sound effects stay background")
    hints.add_argument("--score-threshold", type=float, default=0.2,
                       help="lowest box confidence used for ignore regions")
    hints.add_argument("--hard-recall", type=float, default=0.6)
    hints.add_argument("--limit", type=int, help="only this many pages (quick try)")
    hints.add_argument("--device", default="cpu")
    hints.add_argument("--workers", type=int, default=1,
                       help="processes, each with its own model copy (same result)")

    testset = commands.add_parser("testset", help="draft the hand-checked test set")
    testset.add_argument("--out", type=Path, default=DEFAULT_OUT)
    testset.add_argument("--count", type=int, default=200)
    testset.add_argument("--seed", type=int, default=0)

    hardset = commands.add_parser("hardset", help="draft the hard-case set from chosen pages")
    hardset.add_argument("--pages", type=Path, required=True,
                         help="JSON list of test-split page ids")
    hardset.add_argument("--images", type=Path, nargs="*", default=[],
                         help="outside page images to add (no boxes)")
    hardset.add_argument("--out", type=Path, default=DEFAULT_OUT)

    review = commands.add_parser("review", help="open the test-set review tool")
    review.add_argument("--out", type=Path, default=DEFAULT_OUT)
    review.add_argument("--set", default="testset", choices=["testset", "hardset"],
                        help="which review folder under --out to open")

    train = commands.add_parser("train", help="train the detector (resumes RUN/last.pt)")
    train.add_argument("--run", type=Path, required=True, help="folder for this run")
    train.add_argument("--data", type=Path, default=DEFAULT_OUT)
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--batch-size", type=int, default=16)
    train.add_argument("--lr", type=float, default=1e-3)
    train.add_argument("--crop", type=int, default=768)
    train.add_argument("--workers", type=int, default=8)
    train.add_argument("--limit-train", type=int, help="only this many pages (smoke run)")
    train.add_argument("--val-pages", type=int,
                       help="real validation pages per round (default: all)")
    train.add_argument("--val-hints", type=Path,
                       help="page hints of the val split: excuse text Manga109 never labelled")
    train.add_argument("--val-workers", type=int, default=4, help="validation scoring processes")
    train.add_argument("--max-stray", type=float,
                       help="most erased art pixels per page for a good round "
                            "(default: CTD's level)")
    train.add_argument("--log-every", type=int, default=50)
    train.add_argument("--no-pretrained", action="store_true")
    train.add_argument("--no-synthetic", action="store_true")
    train.add_argument("--device", help="cuda or cpu (default: cuda if available)")
    train.add_argument("--warmup-steps", type=int, default=500)
    train.add_argument("--init-from", type=Path, help="start from this checkpoint's weights")
    train.add_argument("--hints", type=Path, help="page hints file (from `hints`)")
    train.add_argument("--hard-repeat", type=int, default=1,
                       help="show pages the hints mark hard this many times per epoch")
    train.add_argument("--skip-unlabelled-ends", action="store_true",
                       help="leave out cover, contents and publisher pages without labels")
    train.add_argument("--mask-pos-weight", type=float, default=1.0,
                       help="BCE weight of text pixels (>1: missed ink costs more)")
    train.add_argument("--tversky-beta", type=float, default=0.5,
                       help="overlap-loss weight of missed text (0.5 = Dice)")
    train.add_argument("--select-by", default="erase_score",
                       choices=["erase_score", "score", "score_v2"],
                       help="validation score that picks best.pt")
    train.add_argument("--backbone", default="resnet34", choices=BACKBONE_NAMES)
    train.add_argument("--compile", action="store_true",
                       help="torch.compile the network (slow first steps, then faster)")
    train.add_argument("--fused", action="store_true", help="AdamW's single-kernel update")

    bench = commands.add_parser("benchmark", help="pages per second of training setups")
    bench.add_argument("--data", type=Path, default=DEFAULT_OUT)
    bench.add_argument("--backbones", nargs="+", default=BACKBONE_NAMES, choices=BACKBONE_NAMES)
    bench.add_argument("--batch-sizes", type=int, nargs="+", default=[32, 64, 128])
    bench.add_argument("--variants", nargs="+", default=["plain", "fast"], choices=VARIANT_NAMES,
                       help="fast = --compile and --fused")
    bench.add_argument("--together", action="store_true",
                       help="also train all the backbones side by side")
    bench.add_argument("--from-loader", action="store_true",
                       help="read new pages all the time, as training does (default: repeat "
                            "a few batches, to see what the GPU alone can do)")
    bench.add_argument("--crop", type=int, default=896)
    bench.add_argument("--workers", type=int, default=8, help="page-reading processes per model")
    bench.add_argument("--seconds", type=float, default=20.0, help="timed part of each setup")
    bench.add_argument("--warmup", type=int, default=20, help="steps before the timing starts")
    bench.add_argument("--device", help="cuda or cpu (default: cuda if available)")
    bench.add_argument("--results", type=Path, help="also append each result here (JSON lines)")

    evaluate = commands.add_parser("evaluate", help="score a checkpoint")
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--data", type=Path, default=DEFAULT_OUT)
    evaluate.add_argument("--split", default="val", choices=SPLITS)
    evaluate.add_argument("--limit", type=int, help="score only this many pages")
    evaluate.add_argument("--device", default="cpu")

    validate = commands.add_parser("validate", help="score checkpoints the way training does")
    validate.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    validate.add_argument("--data", type=Path, default=DEFAULT_OUT)
    validate.add_argument("--hints", type=Path, help="page hints of the val split")
    validate.add_argument("--val-pages", type=int, help="real pages (default: all)")
    validate.add_argument("--max-stray", type=float,
                          help="most erased art pixels per page (default: CTD's level)")
    validate.add_argument("--device", default="cpu")
    validate.add_argument("--workers", type=int, default=1, help="scoring processes")

    erase = commands.add_parser("erase-check", help="ink left / art erased by the app's erase")
    source = erase.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--ctd", action="store_true",
                        help="score CTD at the app's settings instead (CPU, one per worker)")
    erase.add_argument("--data", type=Path, default=DEFAULT_OUT)
    erase.add_argument("--split", default="val", choices=SPLITS)
    erase.add_argument("--box-threshold", type=float, default=0.3)
    erase.add_argument("--mask-threshold", type=float, default=0.5)
    erase.add_argument("--hints", type=Path,
                       help="page hints of the split: excuse text Manga109 never labelled")
    erase.add_argument("--limit", type=int, help="score only this many pages")
    erase.add_argument("--device", default="cpu")
    erase.add_argument("--workers", type=int, default=1, help="scoring processes")
    erase.add_argument("--partial-ratio", type=float, nargs="+", default=[0.0],
                       help="partial-mask rule: fill a box's dark pixels when the mask "
                            "covers less than this share of them (0 = off); several "
                            "values are scored in one run")
    erase.add_argument("--dark-level", type=int, nargs="+",
                       help="grey levels at or below which a pixel is dark (rule only; "
                            "default: the labels' dark-ink level, 170)")

    onnx = commands.add_parser("export-onnx", help="export a checkpoint for cv2.dnn")
    onnx.add_argument("--checkpoint", type=Path, required=True)
    onnx.add_argument("--onnx", type=Path, required=True)
    return parser


def fill_weights(items: list[str]) -> tuple[float, ...] | None:
    """Letter-style weights from ``STYLE=W`` items, starting from the defaults.

    Styles not named keep their default weight (0 for the det-v3 and det-v4 styles).
    Returns ``None`` when ``items`` is empty.

    Raises:
        ValueError: for a malformed item or an unknown style.
    """
    from .synthetic.generate import STYLES, SyntheticConfig

    if not items:
        return None
    defaults = SyntheticConfig().style_weights
    weights = dict(zip(STYLES, list(defaults) + [0.0] * (len(STYLES) - len(defaults)),
                       strict=True))
    for item in items:
        name, sep, value = item.partition("=")
        if not sep or name not in weights:
            raise ValueError(f"expected STYLE=NUMBER with STYLE one of {', '.join(STYLES)}: "
                             f"{item!r}")
        weights[name] = float(value)
    return tuple(weights[name] for name in STYLES)


def main(argv: list[str] | None = None) -> int:
    """Run one command; returns the process exit code."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(message)s")
    if args.command == "export":
        from .dataset.export import export_manga109

        summary = export_manga109(args.manga109, args.out, books=args.books,
                                  workers=args.workers)
        print(json.dumps(summary, indent=2))
    elif args.command == "fonts":
        print(f"{len(download_fonts(args.font_dir))} fonts in {args.font_dir}")
    elif args.command == "synthetic":
        from .synthetic.generate import SyntheticConfig, make_synthetic_set
        from .synthetic.recipes import RECIPES
        from .train.hints import read_hints

        fonts = find_fonts(args.font_dir)
        if not fonts:
            print("No fonts found: run `python -m training.detection fonts` first",
                  file=sys.stderr)
            return 1
        try:
            weights = tuple((style, float(w)) for style, w in
                            (item.split("=", 1) for item in args.style_weight))
        except ValueError:
            print("--style-weight takes STYLE=NUMBER, e.g. handwriting=3", file=sys.stderr)
            return 2
        try:
            fills = fill_weights(args.fill_weight)
        except ValueError as error:
            print(f"--fill-weight: {error}", file=sys.stderr)
            return 2
        plain = SyntheticConfig()
        config = SyntheticConfig(font_style_weights=weights, big_text_prob=args.big_text_prob,
                                 shout_prob=args.shout_prob, title_prob=args.title_prob,
                                 lettering_prob=args.lettering_prob,
                                 side_text_prob=args.side_text_prob,
                                 note_prob=args.note_prob,
                                 **({"style_weights": fills} if fills else {}))
        if args.recipe:
            if args.recipe not in RECIPES:
                print(f"--recipe: expected one of {', '.join(RECIPES)}", file=sys.stderr)
                return 2
            if config != plain:
                print("--recipe can't be combined with style or share options", file=sys.stderr)
                return 2
            config = RECIPES[args.recipe]
        blocks = make_synthetic_set(args.out, args.out, args.count, fonts,
                                    split=args.split, seed=args.seed, workers=args.workers,
                                    config=config,
                                    hints=read_hints(args.hints) if args.hints else None,
                                    skip_unlabelled_ends=args.skip_unlabelled_ends)
        print(f"{args.count} pages, {blocks} synthetic text blocks")
    elif args.command == "hints":
        from .evaluate.scores import split_records
        from .model.inference import predict
        from .train.hints import make_hints, make_hints_parallel, summarize, write_hints
        from .train.loop import load_model

        base, records = split_records(args.data, args.split, args.limit)
        sfx = None
        if args.manga109:
            from .dataset.sfx import read_sfx_boxes

            sfx = read_sfx_boxes(args.manga109, {r.book for r in records})
        if args.workers > 1:
            page_hints = make_hints_parallel(
                args.checkpoint, base, records, workers=args.workers, device=args.device,
                score_threshold=args.score_threshold, sfx=sfx, hard_recall=args.hard_recall)
        else:
            model = load_model(args.checkpoint, args.device)
            page_hints = make_hints(
                lambda g: predict(model, g, score_threshold=args.score_threshold,
                                  device=args.device),
                base, records, sfx=sfx, hard_recall=args.hard_recall)
        write_hints(args.hints, page_hints)
        print(json.dumps(summarize(page_hints), indent=2))
    elif args.command == "testset":
        from .testset.core import build_test_set

        test_set = build_test_set(args.out, count=args.count, seed=args.seed)
        flagged = sum(len(review.flagged) for review in test_set.reviews.values())
        print(f"{len(test_set.records)} test pages, {flagged} boxes flagged for checking "
              f"in {test_set.root}")
    elif args.command == "hardset":
        from .testset.core import build_hard_set

        try:
            page_ids = json.loads(args.pages.read_text(encoding="utf-8"))
            hard_set = build_hard_set(args.out, page_ids, args.images)
        except (OSError, KeyError, ValueError) as error:   # incl. missing/bad --pages
            print(f"hardset: {error}", file=sys.stderr)
            return 2
        flagged = sum(len(review.flagged) for review in hard_set.reviews.values())
        print(f"{len(hard_set.records)} hard-case pages, {flagged} boxes flagged for checking "
              f"in {hard_set.root}")
    elif args.command == "review":
        from .testset.review_tool import run

        return run(args.out / args.set)
    elif args.command == "train":
        from dataclasses import replace

        from .model.losses import LossConfig
        from .model.network import DetectorConfig
        from .train.data import AugmentConfig
        from .train.loop import TrainConfig, train

        config = TrainConfig(
            data_dir=str(args.data), run_dir=str(args.run), epochs=args.epochs,
            batch_size=args.batch_size, lr=args.lr, workers=args.workers,
            limit_train=args.limit_train, val_pages=args.val_pages, log_every=args.log_every,
            pretrained=not args.no_pretrained, synthetic=not args.no_synthetic,
            augment=replace(AugmentConfig(), crop=args.crop), warmup_steps=args.warmup_steps,
            init_from=str(args.init_from) if args.init_from else None,
            hints=str(args.hints) if args.hints else None, hard_repeat=args.hard_repeat,
            skip_unlabelled_ends=args.skip_unlabelled_ends, select_by=args.select_by,
            val_hints=str(args.val_hints) if args.val_hints else None,
            val_workers=args.val_workers, max_stray=args.max_stray,
            loss=LossConfig(mask_pos_weight=args.mask_pos_weight,
                            tversky_beta=args.tversky_beta),
            model=DetectorConfig(backbone=args.backbone), compile=args.compile,
            fused=args.fused)
        if args.device:
            config.device = args.device
        print(json.dumps(train(config), indent=2))
    elif args.command == "benchmark":
        from dataclasses import replace

        from .train.benchmark import format_row, measure, plan
        from .train.data import AugmentConfig
        from .train.loop import TrainConfig

        config = TrainConfig(data_dir=str(args.data), run_dir="", workers=args.workers,
                             augment=replace(AugmentConfig(), crop=args.crop))
        if args.device:
            config.device = args.device
        for setup in plan(args.backbones, args.batch_sizes, args.variants, args.together):
            result = measure(setup, config, seconds=args.seconds, warmup=args.warmup,
                             from_loader=args.from_loader)
            print(format_row(result), flush=True)
            if args.results:
                args.results.parent.mkdir(parents=True, exist_ok=True)
                with args.results.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(result) + "\n")
    elif args.command == "evaluate":
        from .evaluate.scores import evaluate_pages, scores_as_dict, split_records
        from .model.inference import predict
        from .train.loop import load_model

        model = load_model(args.checkpoint, args.device)
        base, records = split_records(args.data, args.split, args.limit)
        scores = evaluate_pages(lambda g: predict(model, g, device=args.device), base, records)
        print(json.dumps(scores_as_dict(scores), indent=2))
    elif args.command == "validate":
        from .evaluate.validation import validate_detector
        from .model.inference import predict
        from .train.hints import read_hints
        from .train.loop import load_model

        results = {}
        for path in args.checkpoints:
            model = load_model(path, args.device)
            results[str(path)] = validate_detector(
                lambda g, model=model: predict(model, g, device=args.device), args.data,
                pages=args.val_pages, hints=read_hints(args.hints) if args.hints else None,
                max_stray=args.max_stray, workers=args.workers)
        best = max(results, key=lambda name: results[name]["erase_score"])
        print(json.dumps({"best": best, "checkpoints": results}, indent=2))
    elif args.command == "erase-check":
        from .evaluate.erase_check import erase_check, rules_for
        from .train.hints import DARK_INK, read_hints

        if not all(0 <= r <= 1 for r in args.partial_ratio):
            print("--partial-ratio values must be between 0 and 1", file=sys.stderr)
            return 2
        result = erase_check(None if args.ctd else args.checkpoint, args.data, args.split,
                             box_threshold=args.box_threshold,
                             mask_threshold=args.mask_threshold, limit=args.limit,
                             device=args.device, workers=args.workers,
                             rules=rules_for(args.partial_ratio, args.dark_level or [DARK_INK]),
                             hints=read_hints(args.hints) if args.hints else None)
        print(json.dumps(result, indent=2))
    elif args.command == "export-onnx":
        from .model.onnx_export import check_onnx, export_onnx
        from .train.loop import load_model

        model = load_model(args.checkpoint)
        export_onnx(model, args.onnx)
        print(f"Wrote {args.onnx}; cv2.dnn matches PyTorch (max diff "
              f"{check_onnx(model, args.onnx):.5f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
