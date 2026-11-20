#!/usr/bin/env python3
"""Replay or deploy the geometry-first 10Hz online RGB synthesis pipeline."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np

from multimodal_nvs.refinement.online_warp_refiner import (
    DiffusersInpaintRefiner,
    OnlineWarpRenderer,
    OpenCVInpaintRefiner,
    PassthroughRefiner,
    TorchForwardWarper,
    load_refiner_plugin,
)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def numeric_key(value: str | Path) -> tuple[int, int | str]:
    stem = value.stem if isinstance(value, Path) else str(value)
    try:
        return (0, int(stem))
    except ValueError:
        return (1, stem)


def indexed_files(directory: Path, extensions: tuple[str, ...]) -> dict[str, Path]:
    if not directory.exists():
        return {}
    paths = [path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in extensions]
    return {path.stem: path for path in sorted(paths, key=numeric_key)}


def indexed_depths(directory: Path) -> dict[str, Path]:
    return {
        path.name[: -len("_pred_depth.npy")]: path
        for path in sorted(directory.glob("*_pred_depth.npy"), key=numeric_key)
    }


def load_pose(path: Path, world_key: str, pose_format: str) -> np.ndarray:
    merged: dict = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            merged.update(json.loads(line))
    if world_key not in merged:
        raise KeyError(f"Missing {world_key!r} in {path}")
    pose = np.asarray(merged[world_key], dtype=np.float64).reshape(4, 4)
    if pose_format == "c2w":
        pose = np.linalg.inv(pose)
    return pose.astype(np.float32)


def read_intrinsics(path: Path, source_height: int, source_width: int, height: int, width: int) -> np.ndarray:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("P2:"):
            values = [float(value) for value in line.split(":", 1)[1].split()]
            if len(values) < 7:
                break
            scale_x = width / source_width
            scale_y = height / source_height
            return np.array(
                [
                    [values[0] * scale_x, 0.0, values[2] * scale_x],
                    [0.0, values[5] * scale_y, values[6] * scale_y],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            )
    raise ValueError(f"Could not read P2 intrinsics from {path}")


def read_rgb(path: Path, height: int, width: int) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    if bgr.shape[:2] != (height, width):
        bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_depth(path: Path, height: int, width: int, variance_scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    depth = np.load(path).astype(np.float32)
    valid_path = path.with_name(path.name.replace("_pred_depth.npy", "_pred_depth_valid.npy"))
    variance_path = path.with_name(path.name.replace("_pred_depth.npy", "_pred_depth_variance.npy"))
    valid = np.load(valid_path).astype(bool) if valid_path.exists() else np.isfinite(depth) & (depth > 0.0)
    variance = np.load(variance_path).astype(np.float32) if variance_path.exists() else np.zeros_like(depth)
    if depth.shape != (height, width):
        depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)
        valid = cv2.resize(valid.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
        variance = cv2.resize(variance, (width, height), interpolation=cv2.INTER_NEAREST)
    valid &= np.isfinite(depth) & (depth > 0.0)
    depth = np.where(valid, depth, 0.0).astype(np.float32)
    finite_variance = np.where(np.isfinite(variance), np.maximum(variance, 0.0), np.inf)
    if variance_scale > 0.0:
        confidence = np.exp(-finite_variance / variance_scale).astype(np.float32)
    else:
        confidence = np.ones_like(depth, dtype=np.float32)
    confidence[~valid] = 0.0
    return depth, valid, confidence


def build_refiner(args: argparse.Namespace):
    if args.refiner_plugin:
        return load_refiner_plugin(args.refiner_plugin, args)
    if args.refiner == "none":
        return PassthroughRefiner()
    if args.refiner == "opencv":
        return OpenCVInpaintRefiner(args.inpaint_radius)
    return DiffusersInpaintRefiner(
        model_path=args.refiner_model,
        device=args.refiner_device,
        prompt=args.refiner_prompt,
        negative_prompt=args.refiner_negative_prompt,
        steps=args.refiner_steps,
        guidance_scale=args.refiner_guidance,
        seed=args.seed,
        dtype=args.refiner_dtype,
    )


def save_debug_frame(directory: Path, frame_id: str, output: np.ndarray, debug: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(directory / f"{frame_id}_output.png", output)
    imageio.imwrite(directory / f"{frame_id}_warp.png", debug["fused_rgb"])
    confidence = (np.asarray(debug["confidence"]) * 255.0).clip(0, 255).astype(np.uint8)
    imageio.imwrite(directory / f"{frame_id}_confidence.png", confidence)
    refinement_mask = np.asarray(debug["refinement_mask"], dtype=np.uint8) * 255
    imageio.imwrite(directory / f"{frame_id}_refine_mask.png", refinement_mask)


def run(args: argparse.Namespace) -> None:
    image_by_id = indexed_files(args.images_dir, IMAGE_EXTENSIONS)
    pose_by_id = indexed_files(args.poses_dir, (".json",))
    depth_by_id = indexed_depths(args.depth_dir)
    calib_by_id = indexed_files(args.calib_dir, (".txt",))
    pose_ids = sorted(pose_by_id, key=numeric_key)
    if not pose_ids or not image_by_id:
        raise FileNotFoundError("Prepared sequence must contain poses and at least one RGB anchor")

    first_image = imageio.imread(next(iter(image_by_id.values())))
    source_height = args.intrinsics_source_height or int(first_image.shape[0])
    source_width = args.intrinsics_source_width or int(first_image.shape[1])
    anchor_positions = [index for index, frame_id in enumerate(pose_ids) if frame_id in image_by_id]
    requested_start = pose_ids.index(args.start_frame) if args.start_frame else anchor_positions[0]
    warmup_candidates = [position for position in anchor_positions if position <= requested_start]
    if not warmup_candidates:
        raise ValueError("--start-frame occurs before the first real RGB anchor")
    warmup_start = warmup_candidates[-1]
    requested_end = pose_ids.index(args.end_frame) if args.end_frame else len(pose_ids) - 1
    if args.max_frames is not None:
        requested_end = min(requested_end, requested_start + args.max_frames - 1)
    if requested_end < requested_start:
        raise ValueError("The requested end frame precedes the start frame")

    warper = TorchForwardWarper(
        device=args.warp_device,
        depth_abs_tolerance=args.depth_abs_tolerance,
        depth_rel_tolerance=args.depth_rel_tolerance,
        z_buffer_tolerance=args.z_buffer_tolerance,
        depth_consistency_mode=args.depth_consistency_mode,
    )
    renderer = OnlineWarpRenderer(
        warper=warper,
        refiner=build_refiner(args),
        generated_history_count=args.generated_history_count,
        recency_decay=args.recency_decay,
        anchor_weight=args.anchor_weight,
        generated_weight=args.generated_weight,
        refine_below_confidence=args.refine_below_confidence,
        refined_pixel_history_confidence=args.refined_pixel_history_confidence,
        generated_history_decay=args.generated_history_decay,
        mask_dilation=args.mask_dilation,
    )

    frames: list[np.ndarray] = []
    metadata: list[dict] = []
    for position in range(warmup_start, requested_end + 1):
        frame_id = pose_ids[position]
        if frame_id not in depth_by_id or frame_id not in calib_by_id:
            raise FileNotFoundError(f"Missing depth or calibration for {frame_id}")
        depth, depth_mask, depth_confidence = read_depth(
            depth_by_id[frame_id], args.height, args.width, args.depth_variance_scale
        )
        w2c = load_pose(pose_by_id[frame_id], args.world_key, args.pose_format)
        intrinsics = read_intrinsics(
            calib_by_id[frame_id], source_height, source_width, args.height, args.width
        )
        real_rgb = read_rgb(image_by_id[frame_id], args.height, args.width) if frame_id in image_by_id else None
        start = time.perf_counter()
        output, debug = renderer.step(
            frame_id=frame_id,
            sequence_index=position,
            depth=depth,
            depth_mask=depth_mask,
            depth_confidence=depth_confidence,
            w2c=w2c,
            intrinsics=intrinsics,
            real_rgb=real_rgb,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if position < requested_start:
            continue
        frames.append(output)
        valid_ratio = float(np.mean(~np.asarray(debug["refinement_mask"])))
        metadata.append(
            {
                "frame_id": frame_id,
                "real_rgb_anchor": real_rgb is not None,
                "geometry_keep_ratio": valid_ratio,
                "latency_ms": elapsed_ms,
                "history_sources": [
                    {
                        "frame_id": warped.source_frame_id,
                        "real_anchor": warped.source_is_real_anchor,
                        "age_frames": warped.age_frames,
                        "valid_ratio": float(warped.valid_mask.mean()),
                    }
                    for warped in debug["warped_frames"]
                ],
            }
        )
        print(
            f"[{len(frames):04d}] {frame_id} anchor={real_rgb is not None} "
            f"keep={valid_ratio:.3f} latency={elapsed_ms:.1f}ms"
        )
        if args.save_debug:
            save_debug_frame(args.output_dir / "debug", frame_id, output, debug)

    if not frames:
        raise RuntimeError("No output frames were produced")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    video_path = args.output_dir / args.output_video_name
    imageio.mimsave(video_path, frames, fps=args.fps, quality=8, macro_block_size=1)
    summary = {
        "pipeline": "geometry-warp-single-frame-refiner",
        "refiner": args.refiner_plugin or args.refiner,
        "history": "latest-real-anchor-plus-recent-generated",
        "generated_history_count": args.generated_history_count,
        "frames": metadata,
        "mean_latency_ms": float(np.mean([item["latency_ms"] for item in metadata])),
    }
    (args.output_dir / "online_warp_metadata.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved video: {video_path}")
    print(f"Saved metadata: {args.output_dir / 'online_warp_metadata.json'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence-dir", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path)
    parser.add_argument("--poses-dir", type=Path)
    parser.add_argument("--depth-dir", type=Path)
    parser.add_argument("--calib-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output-video-name", default="online_10hz_warp_refined.mp4")
    parser.add_argument("--height", type=int, default=704)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--start-frame")
    parser.add_argument("--end-frame")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--world-key", default="mapToCamera")
    parser.add_argument("--pose-format", choices=["c2w", "w2c"], default="c2w")
    parser.add_argument("--intrinsics-source-height", type=int)
    parser.add_argument("--intrinsics-source-width", type=int)
    parser.add_argument("--warp-device", default="cuda:0")
    parser.add_argument("--depth-abs-tolerance", type=float, default=0.5)
    parser.add_argument("--depth-rel-tolerance", type=float, default=0.1)
    parser.add_argument("--z-buffer-tolerance", type=float, default=1e-3)
    parser.add_argument(
        "--depth-consistency-mode",
        choices=["off", "behind", "symmetric"],
        default="behind",
        help="behind rejects history surfaces hidden behind current depth; symmetric is stricter",
    )
    parser.add_argument("--depth-variance-scale", type=float, default=0.02)
    parser.add_argument("--generated-history-count", type=int, default=2)
    parser.add_argument("--recency-decay", type=float, default=0.12)
    parser.add_argument("--anchor-weight", type=float, default=1.5)
    parser.add_argument("--generated-weight", type=float, default=1.0)
    parser.add_argument("--refine-below-confidence", type=float, default=0.35)
    parser.add_argument("--refined-pixel-history-confidence", type=float, default=0.1)
    parser.add_argument("--generated-history-decay", type=float, default=0.85)
    parser.add_argument("--mask-dilation", type=int, default=3)
    parser.add_argument("--refiner", choices=["none", "opencv", "diffusers"], default="opencv")
    parser.add_argument("--refiner-plugin", help="Custom module:factory implementing refine(RefinerCondition)")
    parser.add_argument("--refiner-model", default="")
    parser.add_argument("--refiner-device", default="cuda:1")
    parser.add_argument("--refiner-dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--refiner-prompt", default="realistic forward-facing driving camera image")
    parser.add_argument("--refiner-negative-prompt", default=None)
    parser.add_argument("--refiner-steps", type=int, default=4)
    parser.add_argument("--refiner-guidance", type=float, default=1.0)
    parser.add_argument("--inpaint-radius", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--save-debug", action="store_true")
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be positive")
    if args.generated_history_count < 0:
        parser.error("--generated-history-count must be non-negative")
    if args.refiner_plugin and args.refiner == "diffusers":
        parser.error("Choose either --refiner-plugin or --refiner diffusers")
    args.images_dir = args.images_dir or args.sequence_dir / "images"
    args.poses_dir = args.poses_dir or args.sequence_dir / "poses"
    args.depth_dir = args.depth_dir or args.sequence_dir / "depth"
    args.calib_dir = args.calib_dir or args.sequence_dir / "calib"
    return args


if __name__ == "__main__":
    run(parse_args())
