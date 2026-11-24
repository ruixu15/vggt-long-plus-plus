"""Reconstruct an RGB sequence, evaluate predictions, or prepare benchmark data."""

import argparse
import logging
import sys
from pathlib import Path

from .config import BENCHMARK_NAMES, PROFILES, load_config
from .data import ImageSequence, benchmark_images
from .evaluation.cli import add_evaluation_commands


def add_reconstruction_arguments(parser):
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--images", type=Path, help="directory of images in temporal order"
    )
    source.add_argument("--benchmark", choices=PROFILES)
    parser.add_argument("--sequence", help="sequence name for a benchmark")
    parser.add_argument(
        "--data-root", type=Path, help="override the benchmark's dataset root"
    )
    parser.add_argument("--config", type=Path, help="YAML overrides for this run")
    parser.add_argument(
        "--output", type=Path, required=True, help="new directory for this sequence"
    )


def reconstruct_sequence(args):
    if args.benchmark and args.sequence is None:
        raise ValueError("--benchmark requires --sequence")
    if args.images and (args.sequence or args.data_root):
        raise ValueError("--sequence and --data-root apply only to --benchmark")
    if args.output.exists():
        raise FileExistsError(
            f"Output already exists: {args.output}. Choose a new directory."
        )
    config = load_config(args.benchmark or "base", args.config)
    sequence = (
        ImageSequence.from_directory(args.images)
        if args.images
        else benchmark_images(
            args.benchmark, args.data_root or config["dataset"]["root"], args.sequence
        )
    )
    if not len(sequence):
        raise ValueError("The input sequence contains no RGB images")
    from .system import reconstruct

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    reconstruct(sequence, config, args.output)


def prepare_dataset(args):
    from .datasets.prepare import prepare_benchmark

    prepare_benchmark(
        args.benchmark,
        source=args.source,
        output=args.output,
        sequence=args.sequence,
        workers=args.workers,
    )


def prepare_oxford_reference(args):
    from .evaluation.oxford_map.reference import prepare

    manifest = prepare(
        args.sequence_dir, args.calibration, args.scan, args.output, args.backend
    )
    print(f"Reference ready: {args.output} ({manifest['identity']['sequence']})")


def add_preparation_commands(parser):
    datasets = parser.add_subparsers(dest="benchmark", metavar="DATASET", required=True)
    for name, title in BENCHMARK_NAMES.items():
        data = datasets.add_parser(name, help=title)
        data.set_defaults(handler=prepare_dataset, workers=2)
        data.add_argument(
            "--source", type=Path, help="local source (default: downloads/<benchmark>)"
        )
        data.add_argument(
            "--output", type=Path, help="dataset root (default: benchmark profile)"
        )
        data.add_argument(
            "--sequence",
            help="prepare one sequence (default: the full evaluation split)",
        )
        if name in ("7scenes", "nrgbd"):
            data.add_argument(
                "--workers", type=int, help="RGB-D preprocessing workers (default: 2)"
            )

    reference = datasets.add_parser(
        "oxford-reference",
        help="build a visible laser-scan reference for one Oxford Spires sequence",
    )
    reference.set_defaults(handler=prepare_oxford_reference)
    reference.add_argument(
        "--sequence-dir", type=Path, required=True, help="rectified sequence directory"
    )
    reference.add_argument(
        "--calibration", type=Path, required=True, help="Oxford cam0.yaml"
    )
    reference.add_argument(
        "--scan",
        type=Path,
        required=True,
        help="merged site survey in PCD, E57 or XYZ .npy format",
    )
    reference.add_argument(
        "--output", type=Path, required=True, help="reference directory"
    )
    reference.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="vggt-long-plus-plus",
        description=__doc__,
        epilog="Reconstruct your own images with vggt-long-plus-plus --images DIR --output DIR.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    reconstruction = commands.add_parser(
        "reconstruct", help="reconstruct one sequence (default)"
    )
    reconstruction.set_defaults(handler=reconstruct_sequence)
    add_reconstruction_arguments(reconstruction)
    add_evaluation_commands(
        commands.add_parser("eval", help="evaluate a saved reconstruction")
    )
    add_preparation_commands(
        commands.add_parser(
            "prepare", help="prepare local benchmark data or an Oxford reference"
        )
    )

    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0].startswith("-") and argv[0] not in ("-h", "--help"):
        argv = ["reconstruct", *argv]
    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
