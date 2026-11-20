#!/usr/bin/env python3
"""Generate dense depth maps for prepared View-of-Delft example sequences."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import imageio.v2 as imageio


def sorted_files(path: Path, patterns: tuple[str, ...]) -> list[Path]:
    files: list[Path] = []
    for pattern in patterns:
        files.extend(path.glob(pattern))
    return sorted(files, key=lambda p: p.name)


def first_file(path: Path, patterns: tuple[str, ...]) -> Path:
    files = sorted_files(path, patterns)
    if not files:
        raise FileNotFoundError(f"No files matching {patterns} under {path}")
    return files[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples-root", type=Path, default=Path("examples"))
    parser.add_argument("--glob", default="vod_*", help="Sequence directory glob under examples-root")
    parser.add_argument("--force", action="store_true", help="Regenerate depth even if output exists")
    parser.add_argument("--points-format", default="vod7", choices=["vod7", "xyz3"])
    parser.add_argument(
        "--mode",
        choices=["first", "all"],
        default="first",
        help="Generate only the first frame depth, or all velodyne/*.bin frames in each sequence.",
    )
    args = parser.parse_args()

    seq_dirs = sorted(p for p in args.examples_root.glob(args.glob) if p.is_dir())
    if not seq_dirs:
        raise SystemExit(f"No sequence directories found: {args.examples_root / args.glob}")

    for seq in seq_dirs:
        if args.mode == "first":
            stems = [first_file(seq / "images", ("*.jpg", "*.jpeg", "*.png")).stem]
        else:
            stems = [p.stem for p in sorted_files(seq / "velodyne", ("*.bin",))]
            if not stems:
                raise FileNotFoundError(f"No velodyne/*.bin files under {seq}")

        for stem in stems:
            image_candidates = sorted_files(seq / "images", (f"{stem}.jpg", f"{stem}.jpeg", f"{stem}.png"))
            if not image_candidates:
                raise FileNotFoundError(f"No image matching frame {stem} under {seq / 'images'}")
            image = image_candidates[0]
            points = seq / "velodyne" / f"{stem}.bin"
            calib = seq / "calib" / f"{stem}.txt"
            out = seq / "depth" / f"{stem}_pred_depth.npy"
            if out.exists() and not args.force:
                print(f"skip existing {out}")
                continue
            if not points.exists():
                raise FileNotFoundError(points)
            if not calib.exists():
                raise FileNotFoundError(calib)

            img = imageio.imread(image)
            height, width = img.shape[:2]
            out.parent.mkdir(parents=True, exist_ok=True)
            cmd = [
                "pixi",
                "run",
                "predict-dense-depth",
                "--",
                "--points-bin",
                str(points),
                "--calib-txt",
                str(calib),
                "--image-size",
                str(height),
                str(width),
                "--points-format",
                args.points_format,
                "--output",
                str(out),
            ]
            print(" ".join(cmd))
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
