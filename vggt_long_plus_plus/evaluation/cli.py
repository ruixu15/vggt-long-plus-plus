"""Evaluate the trajectory or dense geometry of one saved reconstruction."""

import argparse
from pathlib import Path

from ..config import BENCHMARK_NAMES


def add_sequence_arguments(parser, *, require_sequence=True):
    parser.add_argument(
        "--sequence", required=require_sequence, help="benchmark sequence name"
    )
    parser.add_argument(
        "--data-root", type=Path, help="dataset root (default: benchmark profile)"
    )


def add_evaluation_commands(parser):
    tasks = parser.add_subparsers(dest="metric", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--prediction",
        type=Path,
        metavar="DIR",
        required=True,
        help="prediction directory for one sequence",
    )
    common.add_argument("--output", type=Path, help="also save the metrics as JSON")
    trajectory = tasks.add_parser(
        "trajectory",
        parents=[common],
        help="camera trajectory accuracy",
        description="Evaluate camera-to-world poses from trajectory.txt.",
    )
    source = trajectory.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "benchmark",
        nargs="?",
        choices=("kitti", "oxford_spires", "vbr"),
        help="benchmark to evaluate (requires --sequence)",
    )
    source.add_argument(
        "--reference",
        type=Path,
        metavar="FILE",
        help="camera-to-world poses in input frame order",
    )
    add_sequence_arguments(trajectory, require_sequence=False)

    dense = tasks.add_parser("dense", help="dense reconstruction quality")
    datasets = dense.add_subparsers(
        dest="benchmark", metavar="BENCHMARK", required=True
    )
    oxford = datasets.add_parser(
        "oxford_spires",
        parents=[common],
        help="Oxford Spires laser-scanned surfaces",
        description="Evaluate VGGT-Long++ output or external pointmaps (trajectory.npz and points/*.npy).",
    )
    oxford.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="reference directory for this sequence",
    )
    oxford.add_argument(
        "--scratch-dir", type=Path, help="directory for temporary pointmap data"
    )
    oxford.add_argument(
        "--workers",
        type=int,
        default=1,
        help="CPU nearest-neighbor workers (-1 for all)",
    )
    oxford.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
    for name in ("7scenes", "nrgbd"):
        indoor = datasets.add_parser(
            name,
            parents=[common],
            help=BENCHMARK_NAMES[name],
            description="Evaluate VGGT-Long++ output, world-space points/*.exr, or RGB-D predictions.",
        )
        add_sequence_arguments(indoor)
    parser.set_defaults(handler=evaluate)


def evaluate(args):
    from .results import report

    if not args.prediction.is_dir():
        raise ValueError(f"--prediction expects a directory, got {args.prediction}")
    if args.metric == "trajectory":
        from .trajectory import score_trajectory

        result = score_trajectory(
            args.benchmark,
            args.sequence,
            args.prediction,
            args.data_root,
            reference_path=args.reference,
        )
    elif args.benchmark == "oxford_spires":
        from .oxford_map.evaluate import evaluate_directory
        from .oxford_map.reference import Reference

        result = evaluate_directory(
            Reference(args.reference),
            args.prediction,
            backend=args.backend,
            workers=args.workers,
            scratch_dir=args.scratch_dir,
        )
    else:
        from .indoor_rgbd.evaluate import score_indoor

        result = score_indoor(
            args.benchmark,
            args.sequence,
            prediction=args.prediction,
            data_root=args.data_root,
        )
    report(result, args.output)
