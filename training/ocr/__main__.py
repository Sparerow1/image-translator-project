"""Command line for the OCR data tools.

Usage (from the repo root)::

    python -m training.ocr read  [--data DIR] [--split train] [--out DIR]
    python -m training.ocr clean [--data DIR] [--split train] [--out DIR] [--decisions FILE]
    python -m training.ocr corpus --aozora FILE --tatoeba FILE [--out DIR]
    python -m training.ocr draw --count N --packs DIR [--data DIR] [--out DIR]
    python -m training.ocr crops [--split train] [--data DIR] [--out DIR]
    python -m training.ocr train --run DIR [--steps N] [--batch-size N]
    python -m training.ocr benchmark [--batch-sizes N ...] [--from-loader]
    python -m training.ocr export --run DIR --onnx FILE [--blocks N]

``read`` lets MangaOCR read every block (only to find odd labels), ``clean``
writes ``<split>.jsonl`` and ``<split>-summary.json``. ``corpus`` collects the text for
drawn blocks into ``corpus.json`` and ``draw`` draws them. ``crops`` cuts the kept real
blocks out of their pages into ``crops-<split>/``, and ``train`` trains the network on both.
``benchmark`` measures speed, GPU memory and power per batch size. ``export`` writes a run's
best network as the ONNX file the app loads, and checks its readings on validation blocks.
``--data`` is the detector export; ``--out`` defaults to ``~/datasets/manga109-ocr``: keep both
outside the repo and outside OneDrive (D9).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import astuple
from pathlib import Path
from typing import TYPE_CHECKING

from training.detection.dataset.export import read_labels

if TYPE_CHECKING:
    from .train.loop import TrainConfig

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
    corpus = commands.add_parser("corpus", help="collect the text for drawn blocks")
    corpus.add_argument("--aozora", type=Path, required=True, help="aozorabunko-clean .jsonl.gz")
    corpus.add_argument("--tatoeba", type=Path, required=True, help="jpn_sentences.tsv.bz2")
    draw = commands.add_parser("draw", help="draw text blocks")
    draw.add_argument("--count", type=int, required=True)
    draw.add_argument("--packs", type=Path, required=True, help="output folder")
    draw.add_argument("--data", type=Path, default=DEFAULT_DATA)
    draw.add_argument("--hints", type=Path, default=DEFAULT_DATA / "hints-det-v3.jsonl",
                      help="the pages' unlabelled text, from training.detection hints")
    draw.add_argument("--sfx", type=Path, default=DEFAULT_DATA / "coo-train",
                      help="folder with the sound-effect annotations (COO)")
    crops = commands.add_parser("crops", help="cut the real blocks out of their pages")
    crops.add_argument("--split", default="train", choices=["train", "val"])
    crops.add_argument("--data", type=Path, default=DEFAULT_DATA)
    trainer = commands.add_parser("train", help="train the OCR network")
    trainer.add_argument("--run", type=Path, required=True, help="run folder (resumes)")
    speed = commands.add_parser("benchmark", help="speed, memory and power per batch size")
    speed.add_argument("--batch-sizes", type=int, nargs="+", default=[1024, 2048, 4096])
    speed.add_argument("--seconds", type=float, default=20, help="timed part per batch size")
    speed.add_argument("--from-loader", action="store_true",
                       help="new blocks all the time, as in training: can the CPU keep up?")
    export = commands.add_parser("export", help="write the app's ONNX file")
    export.add_argument("--run", type=Path, required=True, help="run folder with best.pt")
    export.add_argument("--onnx", type=Path, required=True, help="file to write")
    export.add_argument("--blocks", type=int, default=300, help="validation blocks to check")
    for command in (trainer, speed):
        command.add_argument("--drawn", type=Path, nargs="*",
                             help="drawn pack folders (default: <out>/synthetic)")
    trainer.add_argument("--steps", type=int, default=40_000)
    trainer.add_argument("--batch-size", type=int, default=128,
                         help="blocks per batch on average; decides the GPU memory used")
    trainer.add_argument("--lr", type=float, default=4e-4)
    trainer.add_argument("--real-share", type=float, default=0.5)
    trainer.add_argument("--round-steps", type=int, default=2000)
    trainer.add_argument("--val-blocks", type=int, default=4000)
    for command in (trainer, speed):
        command.add_argument("--device", default="cuda",
                             help="cuda (the NVIDIA GPU; fails if there is none), cuda:1 or cpu")
        command.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    for command in (crops, trainer, speed, export):
        command.add_argument("--out", type=Path, default=DEFAULT_OUT)
    for command in (corpus, draw):
        command.add_argument("--out", type=Path, default=DEFAULT_OUT,
                             help="folder with train.jsonl and corpus.json")
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    return parser


def _corpus(args: argparse.Namespace) -> int:
    from .synthetic.corpus import build_corpus, read_aozora, read_tatoeba
    from .synthetic.corpus import read_labels as read_texts
    from .synthetic.fonts import download_ocr_fonts
    from .synthetic.render import drawable_chars

    drawable = frozenset().union(*map(drawable_chars, download_ocr_fonts()))
    corpus = build_corpus(
        read_texts(args.out / "train.jsonl"),
        {"aozora": read_aozora(args.aozora), "tatoeba": read_tatoeba(args.tatoeba)},
        drawable, workers=args.workers, seed=args.seed)
    corpus.save(args.out / "corpus.json")
    for name, lines in corpus.lines.items():
        print(f"{name}: {len(lines)} sentences")
    print(f"{len(corpus.charset)} characters, {len(corpus.rare)} of them rare; no sentence for "
          + "".join(char for char, found in corpus.rare.items() if not found))
    return 0


def _draw(args: argparse.Namespace) -> int:
    from training.detection.dataset.sfx import read_sfx_boxes
    from training.detection.train.hints import read_hints

    from .synthetic.corpus import Corpus
    from .synthetic.fonts import download_ocr_fonts
    from .synthetic.generate import ArtPatches, BlockMaker, write_packs

    # Only training pages: their art must not come from validation or test books.
    root = args.data / "manga109" / "train"
    records = read_labels(root / "labels.jsonl")
    sfx = read_sfx_boxes(args.sfx, {record.book for record in records})
    unlabelled = {page: [*hint.ignore, *map(astuple, sfx.get(page, []))]
                  for page, hint in read_hints(args.hints).items()}
    art = ArtPatches(root, records, unlabelled)
    maker = BlockMaker(Corpus.load(args.out / "corpus.json"), download_ocr_fonts(), art)
    counts = write_packs(maker, args.packs, args.count, seed=args.seed, workers=args.workers)
    print(json.dumps(dict(counts.most_common()), indent=2, ensure_ascii=False))
    return 0


def _crops(args: argparse.Namespace) -> int:
    from .dataset.crops import write_crops

    root = args.data / "manga109" / args.split
    with (args.out / f"{args.split}.jsonl").open(encoding="utf-8") as file:
        blocks = [json.loads(line) for line in file]
    counts = write_crops(root, read_labels(root / "labels.jsonl"), blocks,
                         args.out / f"crops-{args.split}")
    print(f"{counts.total()} blocks from {len(counts)} books")
    return 0


def _train_config(args: argparse.Namespace, **settings: object) -> TrainConfig:
    """The data, device and speed settings ``train`` and ``benchmark`` share."""
    # Block sizes change every batch; without this, freed GPU memory is too scattered to reuse
    # and a 6 GB card spills into system memory, ten times slower. Must precede torch's import.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from .synthetic.corpus import Corpus
    from .train.loop import TrainConfig

    drawn = args.drawn if args.drawn is not None else [args.out / "synthetic"]
    return TrainConfig(
        real=[str(args.out / "crops-train")],
        drawn=[str(folder) for folder in drawn], val=str(args.out / "crops-val"),
        vocab="".join(sorted(Corpus.load(args.out / "corpus.json").charset)),
        workers=args.workers, device=args.device, **settings)


def _train(args: argparse.Namespace) -> int:
    config = _train_config(
        args, run_dir=str(args.run), steps=args.steps, batch_size=args.batch_size, lr=args.lr,
        real_share=args.real_share, round_steps=args.round_steps, val_blocks=args.val_blocks)
    from .train.loop import train

    print(json.dumps(train(config), indent=2))
    return 0


def _benchmark(args: argparse.Namespace) -> int:
    config = _train_config(args, run_dir="", pretrained=False)
    from .train.benchmark import measure

    for result in measure(config, args.batch_sizes, args.seconds, args.from_loader):
        print(json.dumps(result), flush=True)
    return 0


def _export(args: argparse.Namespace) -> int:
    from .dataset.packs import PackSet
    from .model.onnx_export import check_onnx, export_onnx
    from .train.data import cut
    from .train.loop import load_model, validation_blocks

    model, vocab = load_model(args.run / "best.pt")
    export_onnx(model, vocab, args.onnx)
    packs = PackSet([args.out / "crops-val"])
    blocks = [cut(packs.image(i), packs.boxes[i]) for i in validation_blocks(packs, args.blocks)]
    worst = check_onnx(model, vocab, args.onnx, blocks)
    print(f"{args.onnx}: same text on {len(blocks)} blocks, confidence within {worst:.6f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run one command. Returns the process exit code."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.command == "export":
        if not (args.run / "best.pt").is_file():
            print(f"No file at {args.run / 'best.pt'}", file=sys.stderr)
            return 1
        return _export(args)
    if args.command in ("crops", "train", "benchmark"):
        needed = ([args.out / f"{args.split}.jsonl"] if args.command == "crops"
                  else [args.out / "corpus.json"])
        for path in needed:
            if not path.is_file():
                print(f"No file at {path}", file=sys.stderr)
                return 1
        return {"crops": _crops, "train": _train, "benchmark": _benchmark}[args.command](args)
    if args.command in ("corpus", "draw"):
        needed = ([args.out / "train.jsonl", args.aozora, args.tatoeba]
                  if args.command == "corpus" else
                  [args.out / "corpus.json", args.data / "manga109" / "train" / "labels.jsonl",
                   args.hints])
        for path in needed:
            if not path.is_file():
                print(f"No file at {path}", file=sys.stderr)
                return 1
        return _corpus(args) if args.command == "corpus" else _draw(args)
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
