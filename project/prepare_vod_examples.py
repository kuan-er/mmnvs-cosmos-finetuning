#!/usr/bin/env python3
"""Prepare View-of-Delft sequences for MultiModalNVS evaluation."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def frame_id(path: Path) -> str | None:
    stem = path.stem
    return stem if stem.isdigit() else None


def score_path(path: Path, hints: tuple[str, ...]) -> int:
    text = path.as_posix().lower()
    return sum(1 for hint in hints if hint in text)


def choose(paths: list[Path], hints: tuple[str, ...]) -> Path:
    return sorted(paths, key=lambda p: (-score_path(p, hints), len(p.as_posix()), p.as_posix()))[0]


def index_vod(root: Path) -> dict[str, dict[str, list[Path]]]:
    idx: dict[str, dict[str, list[Path]]] = defaultdict(lambda: defaultdict(list))
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        fid = frame_id(path)
        if fid is None:
            continue
        suffix = path.suffix.lower()
        lower = path.as_posix().lower()
        if suffix in IMAGE_EXTS:
            idx[fid]["image"].append(path)
        elif suffix == ".txt" and "calib" in lower:
            idx[fid]["calib"].append(path)
        elif suffix == ".json" and ("pose" in lower or "extrinsic" in lower):
            idx[fid]["pose"].append(path)
        elif suffix == ".bin":
            idx[fid]["points"].append(path)
    return idx


def image_pose_ids(idx: dict[str, dict[str, list[Path]]]) -> list[str]:
    ids = []
    for fid, files in idx.items():
        if all(files.get(k) for k in ("image", "pose")):
            ids.append(fid)
    return sorted(ids, key=int)


def contiguous_windows(idx: dict[str, dict[str, list[Path]]], ids: list[str], length: int, stride: int) -> list[list[str]]:
    id_set = set(ids)
    windows: list[list[str]] = []
    for start in ids[:: max(stride, 1)]:
        start_files = idx[start]
        if not start_files.get("calib") or not start_files.get("points"):
            continue
        seq = [f"{int(start) + i:05d}" for i in range(length)]
        if all(fid in id_set for fid in seq):
            windows.append(seq)
    return windows


def copy_or_link(src: Path, dst: Path, symlink: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if symlink:
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def write_intrinsics(calib_path: Path, out_path: Path) -> None:
    p2 = None
    for line in calib_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("P2:"):
            vals = [float(x) for x in line.split(":", 1)[1].split()]
            p2 = vals
            break
    if p2 is None or len(p2) < 7:
        return
    data = {
        "fx": p2[0],
        "fy": p2[5],
        "cx": p2[2],
        "cy": p2[6],
        "source": str(calib_path),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def selected_sensor_ids(seq: list[str], mode: str, keyframe_stride: int) -> list[str]:
    if mode == "start":
        return [seq[0]]
    if mode == "keyframes":
        stride = max(keyframe_stride, 1)
        return seq[::stride]
    if mode == "all":
        return seq
    raise ValueError(f"Unknown sensor copy mode: {mode}")


def prepare_window(
    idx: dict[str, dict[str, list[Path]]],
    seq: list[str],
    out_root: Path,
    symlink: bool,
    sensor_copy: str,
    keyframe_stride: int,
) -> None:
    out = out_root / f"vod_{seq[0]}-{seq[-1]}"
    for fid in seq:
        files = idx[fid]
        image = choose(files["image"], ("image", "camera", "rgb", "training"))
        pose = choose(files["pose"], ("pose", "extrinsic", "training"))

        copy_or_link(image, out / "images" / f"{fid}{image.suffix.lower()}", symlink)
        copy_or_link(pose, out / "poses" / f"{fid}.json", symlink)

    for fid in selected_sensor_ids(seq, sensor_copy, keyframe_stride):
        files = idx[fid]
        if not files.get("calib") or not files.get("points"):
            raise FileNotFoundError(f"Missing calib/bin files for selected sensor frame {fid}")
        calib = choose(files["calib"], ("calib", "training"))
        points = choose(files["points"], ("velodyne", "lidar", "radar", "training"))
        copy_or_link(calib, out / "calib" / f"{fid}.txt", symlink)
        copy_or_link(points, out / "velodyne" / f"{fid}.bin", symlink)
        write_intrinsics(calib, out / "intrinsics" / f"{fid}.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vod-root", required=True, type=Path, help="Root of the extracted View-of-Delft dataset")
    parser.add_argument("--out-root", type=Path, default=Path("examples"), help="Output examples directory")
    parser.add_argument("--length", type=int, default=16, help="Frames per evaluation sequence")
    parser.add_argument("--stride", type=int, default=16, help="Stride between sequence starts")
    parser.add_argument("--max-sequences", type=int, default=20, help="Maximum number of sequences to prepare")
    parser.add_argument("--symlink", action="store_true", help="Symlink files instead of copying them")
    parser.add_argument(
        "--sensor-copy",
        choices=["start", "keyframes", "all"],
        default="start",
        help="Which calib/bin frames to copy. Use all for 10Hz LiDAR online generation.",
    )
    parser.add_argument(
        "--keyframe-stride",
        type=int,
        default=10,
        help="Frame stride used by --sensor-copy keyframes, e.g. 10 for 10Hz LiDAR with 1Hz RGB anchors.",
    )
    args = parser.parse_args()

    idx = index_vod(args.vod_root)
    ids = image_pose_ids(idx)
    windows = contiguous_windows(idx, ids, args.length, args.stride)[: args.max_sequences]
    if not windows:
        raise SystemExit(
            f"No complete {args.length}-frame windows found under {args.vod_root}. "
            "Expected image/pose files for every frame and calib/bin files for the start frame."
        )

    for seq in windows:
        prepare_window(idx, seq, args.out_root, args.symlink, args.sensor_copy, args.keyframe_stride)

    print(f"Prepared {len(windows)} sequence(s):")
    for seq in windows:
        print(f"  {args.out_root / f'vod_{seq[0]}-{seq[-1]}'}")


if __name__ == "__main__":
    main()
