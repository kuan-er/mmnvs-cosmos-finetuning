#!/usr/bin/env python3
"""Select a manifest clip with measurable camera translation.

The selector operates on the clips that were actually used by training rather
than inventing a new evaluation window. By default it chooses the clip with
the largest start-to-end camera displacement in the requested split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_camera_position(path: Path) -> np.ndarray:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "mapToCamera" not in payload:
        raise KeyError(f"{path} does not contain mapToCamera")
    transform = np.asarray(payload["mapToCamera"], dtype=np.float64).reshape(4, 4)
    if not np.all(np.isfinite(transform)):
        raise ValueError(f"{path} contains a non-finite pose")
    if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise ValueError(f"{path} is not a homogeneous camera-to-world pose")
    return transform[:3, 3]


def clip_motion(clip: dict, prepared_root: Path) -> dict:
    sequence = clip.get("sequence")
    if not sequence:
        raise ValueError(
            f"Clip {clip.get('name', '<unnamed>')} has no sequence field; "
            "this selector expects a multi-sequence manifest"
        )
    ids = clip.get("ids", [])
    if len(ids) < 2:
        raise ValueError(f"Clip {clip.get('name', '<unnamed>')} has fewer than two frames")
    pose_dir = prepared_root / sequence / "poses"
    positions = [load_camera_position(pose_dir / f"{frame_id}.json") for frame_id in ids]
    steps = [float(np.linalg.norm(second - first)) for first, second in zip(positions, positions[1:])]
    return {
        "sequence": sequence,
        "frame_count": len(ids),
        "first_frame_id": ids[0],
        "last_frame_id": ids[-1],
        "endpoint_displacement_m": float(np.linalg.norm(positions[-1] - positions[0])),
        "cumulative_translation_m": float(sum(steps)),
        "maximum_step_translation_m": float(max(steps)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation"), default="train")
    parser.add_argument("--clip-name", default=None, help="Select this exact manifest clip instead")
    parser.add_argument("--min-endpoint-meters", type=float, default=0.1)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--selection-json", type=Path, required=True)
    parser.add_argument("--frame-ids-file", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    candidates = [clip for clip in manifest.get("clips", []) if clip.get("split") == args.split]
    if args.clip_name is not None:
        candidates = [clip for clip in candidates if clip.get("name") == args.clip_name]
        if not candidates:
            raise SystemExit(f"Clip {args.clip_name!r} is not in manifest split {args.split!r}")
    if not candidates:
        raise SystemExit(f"Manifest contains no clips in split {args.split!r}")

    scored = [(clip_motion(clip, args.prepared_root), clip) for clip in candidates]
    # Endpoint displacement rejects stationary clips with pose jitter. The
    # cumulative distance is a deterministic tie-breaker for curved paths.
    motion, selected = max(
        scored,
        key=lambda item: (
            item[0]["endpoint_displacement_m"],
            item[0]["cumulative_translation_m"],
            item[1]["name"],
        ),
    )
    if motion["endpoint_displacement_m"] < args.min_endpoint_meters:
        raise SystemExit(
            f"Most dynamic {args.split} clip moves only "
            f"{motion['endpoint_displacement_m']:.4f} m from start to end, below "
            f"--min-endpoint-meters={args.min_endpoint_meters:g}. Choose another split "
            "or explicitly lower the threshold."
        )

    result = {
        "clip_name": selected["name"],
        "split": selected["split"],
        **motion,
        "duration_seconds": (motion["frame_count"] - 1) / args.fps,
        "selection_policy": (
            "exact --clip-name" if args.clip_name is not None else "maximum endpoint displacement"
        ),
        "manifest": str(args.manifest.resolve()),
        "prepared_root": str(args.prepared_root.resolve()),
    }
    args.selection_json.parent.mkdir(parents=True, exist_ok=True)
    args.frame_ids_file.parent.mkdir(parents=True, exist_ok=True)
    args.selection_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.frame_ids_file.write_text("\n".join(selected["ids"]) + "\n", encoding="utf-8")
    print(
        f"Selected {result['clip_name']} ({result['split']}): "
        f"{result['first_frame_id']} -> {result['last_frame_id']}, "
        f"endpoint={result['endpoint_displacement_m']:.3f} m, "
        f"path={result['cumulative_translation_m']:.3f} m, "
        f"duration={result['duration_seconds']:.1f} s"
    )


if __name__ == "__main__":
    main()
