#!/usr/bin/env python3
"""Generate LiDAR-derived depth for every aligned RGB frame."""

import argparse
from pathlib import Path

from predict_dense_depth import main as predict_depth


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence-dir", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--height", type=int, default=704)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument(
        "--frame-id",
        action="append",
        default=[],
        help="Only prepare this frame ID (repeatable); default prepares every aligned RGB frame",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print selected frame IDs without loading CUDA",
    )
    args = parser.parse_args()
    if args.rank < 0 or args.world_size < 1 or args.rank >= args.world_size:
        parser.error("require 0 <= rank < world-size")
    if args.height < 1 or args.width < 1:
        parser.error("--height and --width must be positive")

    sequence = args.sequence_dir
    images = sorted((sequence / "images").glob("*.jpg"))
    if args.frame_id:
        requested = set(args.frame_id)
        images = [image for image in images if image.stem in requested]
        missing = sorted(requested - {image.stem for image in images})
        if missing:
            raise FileNotFoundError(f"Requested RGB frame IDs are absent: {missing}")

    selected = images[args.rank :: args.world_size]
    if args.dry_run:
        print(
            f"Selected {len(selected)} aligned depth frames from {sequence}: "
            + " ".join(image.stem for image in selected)
        )
        return

    for image in selected:
        output = sequence / "depth" / f"{image.stem}_pred_depth.npy"
        if output.exists():
            continue
        predict_depth(
            [
                "--points-bin",
                str(sequence / "velodyne" / f"{image.stem}.bin"),
                "--calib-txt",
                str(sequence / "calib" / f"{image.stem}.txt"),
                "--image-size",
                str(args.height),
                str(args.width),
                "--points-format",
                "vod7",
                "--prediction-model",
                "kernel",
                "--backend",
                "torch",
                "--device",
                f"cuda:{args.rank}",
                "--intrinsics-source",
                "calib",
                "--intrinsics-source-image-size",
                "1080",
                "1920",
                "--num-workers",
                "0",
                "--no-progress",
                "--output",
                str(output),
            ]
        )
        print(f"Completed LiDAR depth {image.stem}", flush=True)


if __name__ == "__main__":
    main()
