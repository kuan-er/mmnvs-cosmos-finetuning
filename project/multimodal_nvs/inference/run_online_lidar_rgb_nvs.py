#!/usr/bin/env python3
"""Generate with causal real-RGB anchors and per-frame real LiDAR depth.

Each non-recursive 121-frame request uses two geometry buffers: the latest
scheduled RGB anchor warped with its matching depth, and the current frame's
LiDAR depth encoding. The former first-frame-depth and recursive framewise
pipelines are intentionally unsupported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import imageio.v2 as imageio
import numpy as np

from multimodal_nvs import PROJECT_ROOT
from multimodal_nvs.conditioning import build_rgb_lidar_conditioning
from multimodal_nvs.conditioning.rgb_lidar import sensor_stride

IMAGE_EXTS = (".jpg", ".jpeg", ".png")
GEN3C_CHUNK_FRAMES = 121


def numeric_key(path_or_id: Path | str) -> tuple[int, int | str]:
    stem = path_or_id.stem if isinstance(path_or_id, Path) else str(path_or_id)
    try:
        return (0, int(stem))
    except ValueError:
        return (1, stem)


def indexed_files(directory: Path, exts: tuple[str, ...]) -> dict[str, Path]:
    if not directory.exists():
        return {}
    files = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in exts]
    return {p.stem: p for p in sorted(files, key=numeric_key)}


def indexed_depths(directory: Path) -> dict[str, Path]:
    if not directory.exists():
        return {}
    depths = {}
    for p in sorted(directory.glob("*_pred_depth.npy"), key=numeric_key):
        depths[p.name[: -len("_pred_depth.npy")]] = p
    return depths


def load_multiline_json(path: Path) -> dict:
    merged = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                merged.update(json.loads(line))
    return merged


def invert_se3(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3:4]
    Rt = R.T
    out = np.eye(4, dtype=T.dtype)
    out[:3, :3] = Rt
    out[:3, 3] = (-Rt @ t)[:, 0]
    return out


def to_gen3c_world_axes() -> np.ndarray:
    S = np.eye(4, dtype=np.float64)
    S[:3, :3] = np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64
    )
    return S


def camera_transform_matrix(name: str) -> np.ndarray:
    C = np.eye(4, dtype=np.float64)
    if name in ("identity", "opencv"):
        return C
    if name == "swap_xz_negx":
        C[:3, :3] = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        return C
    if name == "swap_xz_negz":
        C[:3, :3] = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        return C
    if name == "swap_xz_negy":
        C[:3, :3] = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
        return C
    raise ValueError(f"Unknown camera transform: {name}")


def load_w2cs(
    pose_paths: list[Path],
    world_key: str,
    camera_transform: str,
    relative_to_first: bool,
    to_gen3c_world: bool,
) -> np.ndarray:
    C_cam = camera_transform_matrix(camera_transform)
    S_world = to_gen3c_world_axes()
    w2cs = []
    for pose_path in pose_paths:
        data = load_multiline_json(pose_path)
        if world_key not in data:
            raise KeyError(f"Missing '{world_key}' in {pose_path}")
        T = np.asarray(data[world_key], dtype=np.float64).reshape(4, 4)
        w2c = C_cam @ invert_se3(T)
        if to_gen3c_world:
            w2c = w2c @ S_world
        w2cs.append(w2c.astype(np.float32))
    arr = np.stack(w2cs, axis=0)
    if relative_to_first:
        first_inv = np.linalg.inv(arr[0].astype(np.float64))
        arr = np.stack([(w.astype(np.float64) @ first_inv).astype(np.float32) for w in arr], axis=0)
    return arr


def read_calib_p2(path: Path) -> tuple[float, float, float, float]:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("P2:"):
            vals = [float(x) for x in line.split(":", 1)[1].split()]
            if len(vals) < 7:
                break
            return vals[0], vals[5], vals[2], vals[6]
    raise ValueError(f"Could not read P2 intrinsics from {path}")


def image_shape(path: Path) -> tuple[int, int]:
    arr = imageio.imread(path)
    return int(arr.shape[0]), int(arr.shape[1])


def load_rgb(path: Path, height: int, width: int) -> np.ndarray:
    import cv2

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[:2] != (height, width):
        rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    return rgb.astype(np.float32) / 255.0


def load_depth(path: Path, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    depth = np.load(path).astype(np.float32)
    if depth.shape != (height, width):
        depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)
    mask = np.isfinite(depth) & (depth > 0)
    depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return depth, mask.astype(np.float32)


def scaled_intrinsics(calib_path: Path, source_image: Path, height: int, width: int) -> np.ndarray:
    fx, fy, cx, cy = read_calib_p2(calib_path)
    src_h, src_w = image_shape(source_image)
    sx = width / src_w
    sy = height / src_h
    K = np.eye(3, dtype=np.float32)
    K[0, 0] = fx * sx
    K[1, 1] = fy * sy
    K[0, 2] = cx * sx
    K[1, 2] = cy * sy
    return K


def offload_moge(model: object) -> None:
    moge_model = getattr(model, "moge_model", None)
    if moge_model is not None:
        moge_model.to("cpu")
        import torch

        torch.cuda.empty_cache()


def interpolate_se3(source: np.ndarray, target: np.ndarray, alpha: float) -> np.ndarray:
    import cv2

    relative_rotation = source[:3, :3].T @ target[:3, :3]
    rotation_vector = cv2.Rodrigues(relative_rotation)[0] * float(alpha)
    interpolated = np.eye(4, dtype=np.float64)
    interpolated[:3, :3] = source[:3, :3] @ cv2.Rodrigues(rotation_vector)[0]
    interpolated[:3, 3] = (1.0 - alpha) * source[:3, 3] + alpha * target[:3, 3]
    return interpolated


def resample_w2cs(w2cs: np.ndarray, output_frames: int) -> np.ndarray:
    if len(w2cs) == output_frames:
        return w2cs.astype(np.float32)
    if len(w2cs) == 1:
        return np.repeat(w2cs, output_frames, axis=0).astype(np.float32)

    camera_to_world = np.linalg.inv(w2cs.astype(np.float64))
    sample_positions = np.linspace(0.0, len(w2cs) - 1, output_frames)
    output = []
    for position in sample_positions:
        lower = min(int(np.floor(position)), len(w2cs) - 1)
        upper = min(lower + 1, len(w2cs) - 1)
        alpha = float(position - lower)
        interpolated_c2w = interpolate_se3(camera_to_world[lower], camera_to_world[upper], alpha)
        output.append(np.linalg.inv(interpolated_c2w).astype(np.float32))
    return np.stack(output)


def resample_request(
    w2cs: np.ndarray,
    intrinsics: np.ndarray,
    output_frames: int = GEN3C_CHUNK_FRAMES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    useful = len(w2cs)
    if useful > output_frames:
        raise ValueError(
            f"Cannot retain {useful} distinct output poses from only {output_frames} model frames"
        )
    resampled_w2cs = resample_w2cs(w2cs, output_frames)
    if len(intrinsics) == 1:
        resampled_intrinsics = np.repeat(intrinsics, output_frames, axis=0)
    else:
        sample_positions = np.linspace(0.0, len(intrinsics) - 1, output_frames)
        resampled_intrinsics = np.stack(
            [
                (1.0 - (position - int(np.floor(position)))) * intrinsics[int(np.floor(position))]
                + (position - int(np.floor(position))) * intrinsics[min(int(np.floor(position)) + 1, len(intrinsics) - 1)]
                for position in sample_positions
            ]
        ).astype(np.float32)
    selected_indices = np.rint(np.linspace(0, output_frames - 1, useful)).astype(np.int64)
    return resampled_w2cs, resampled_intrinsics.astype(np.float32), selected_indices


def build_segments(
    pose_ids: list[str],
    image_by_id: dict[str, Path],
    depth_by_id: dict[str, Path],
    fps: int,
    rgb_hz: float,
    max_segments: int | None,
) -> list[tuple[int, int, int | None]]:
    stride = sensor_stride(float(fps), float(rgb_hz))
    common_positions = [
        position
        for position, frame_id in enumerate(pose_ids)
        if frame_id in image_by_id and frame_id in depth_by_id
    ]
    if not common_positions:
        raise FileNotFoundError("No RGB frame with matching LiDAR depth was found")
    anchors = list(range(common_positions[0], len(pose_ids), stride))
    missing_rgb = [pose_ids[position] for position in anchors if pose_ids[position] not in image_by_id]
    missing_depth = [pose_ids[position] for position in anchors if pose_ids[position] not in depth_by_id]
    if missing_rgb:
        raise FileNotFoundError(
            f"Missing scheduled {rgb_hz:g}Hz RGB anchors: {missing_rgb[:8]}"
        )
    if missing_depth:
        raise FileNotFoundError(
            f"Missing LiDAR depth at scheduled RGB anchors: {missing_depth[:8]}"
        )

    segments = []
    for i, pos in enumerate(anchors):
        next_anchor = anchors[i + 1] if i + 1 < len(anchors) else None
        end = next_anchor if next_anchor is not None else len(pose_ids) - 1
        if end <= pos:
            continue
        segments.append((pos, end, next_anchor if next_anchor == end else None))
        if max_segments is not None and len(segments) >= max_segments:
            break
    return segments


def make_model_args(cli: argparse.Namespace) -> argparse.Namespace:
    gen3c_root = PROJECT_ROOT / "GEN3C"
    sys.path.insert(0, str(gen3c_root))
    from cosmos_predict1.diffusion.inference.gen3c_persistent import create_parser

    model_args = create_parser().parse_args([])
    model_args.checkpoint_dir = str(cli.checkpoint_dir)
    model_args.lora_checkpoint = str(cli.lora_checkpoint) if cli.lora_checkpoint else None
    model_args.prompt_upsampler_dir = cli.prompt_upsampler_dir
    model_args.video_save_folder = str(cli.output_dir / "segments")
    model_args.video_save_name = ""
    model_args.prompt = cli.prompt
    model_args.batch_input_path = None
    model_args.input_image_path = None
    model_args.trajectory = "none"
    model_args.num_video_frames = GEN3C_CHUNK_FRAMES
    model_args.height = cli.height
    model_args.width = cli.width
    model_args.fps = cli.fps
    model_args.seed = cli.seed
    model_args.num_steps = cli.num_steps
    model_args.guidance = cli.guidance
    model_args.num_gpus = cli.num_gpus
    model_args.disable_prompt_upsampler = True
    model_args.disable_guardrail = True
    model_args.disable_prompt_encoder = cli.disable_prompt_encoder
    model_args.offload_diffusion_transformer = cli.offload_diffusion_transformer
    model_args.offload_tokenizer = cli.offload_tokenizer
    model_args.offload_text_encoder_model = cli.offload_text_encoder_model
    model_args.offload_prompt_upsampler = cli.offload_prompt_upsampler
    model_args.offload_guardrail_models = cli.offload_guardrail_models
    model_args.noise_aug_strength = cli.noise_aug_strength
    model_args.filter_points_threshold = cli.filter_points_threshold
    model_args.foreground_masking = cli.foreground_masking
    model_args.save_buffer = cli.save_buffer
    return model_args


def is_rank0_process() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def save_video(path: Path, frames: list[np.ndarray], fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, frames, fps=fps, quality=8, macro_block_size=1)


def sync_cuda_if_available() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        return


def timed_inference_on_cameras(model: object, *args, **kwargs) -> tuple[object, float]:
    sync_cuda_if_available()
    start = time.perf_counter()
    result = model.inference_on_cameras(*args, **kwargs)
    sync_cuda_if_available()
    return result, time.perf_counter() - start


def seed_model_rgb(model: object, rgb: np.ndarray) -> None:
    """Set only the diffusion seed image; geometry comes from the two overrides."""
    model.clear_cache()
    model.set_seeding_image_from_values(rgb.astype(np.float32))
    offload_moge(model)


def prepare_chunk_sensor_conditioning(
    *,
    args: argparse.Namespace,
    model: object,
    pose_ids: list[str],
    start: int,
    end: int,
    w2cs: np.ndarray,
    source_intrinsics: np.ndarray,
    request_w2cs: np.ndarray,
    request_intrinsics: np.ndarray,
    image_by_id: dict[str, Path],
    depth_by_id: dict[str, Path],
) -> tuple[object, object, dict]:
    """Build one 121-frame condition from 1 Hz RGB and every 10 Hz depth."""
    stride = sensor_stride(float(args.fps), float(args.rgb_hz))
    source_count = end - start + 1
    source_positions = np.rint(
        np.linspace(0, source_count - 1, len(request_w2cs))
    ).astype(np.int64)
    source_ids = [pose_ids[start + int(position)] for position in source_positions]
    missing_depth = sorted({frame_id for frame_id in source_ids if frame_id not in depth_by_id})
    if missing_depth:
        raise FileNotFoundError(
            "10Hz sensor-fusion conditioning requires depth for every requested frame; "
            f"missing {missing_depth[:8]}"
        )
    depth_and_mask = [
        load_depth(depth_by_id[frame_id], args.height, args.width) for frame_id in source_ids
    ]
    lidar_depths = np.stack([item[0] for item in depth_and_mask])
    lidar_masks = np.stack([item[1] for item in depth_and_mask])

    local_anchor_positions = np.arange(0, source_count, stride, dtype=np.int64)
    anchor_ids = [pose_ids[start + int(position)] for position in local_anchor_positions]
    missing_rgb = [frame_id for frame_id in anchor_ids if frame_id not in image_by_id]
    missing_anchor_depth = [frame_id for frame_id in anchor_ids if frame_id not in depth_by_id]
    if missing_rgb or missing_anchor_depth:
        raise FileNotFoundError(
            f"Incomplete scheduled RGB/LiDAR anchors; missing_rgb={missing_rgb[:8]}, "
            f"missing_depth={missing_anchor_depth[:8]}"
        )
    anchor_images = np.stack(
        [load_rgb(image_by_id[frame_id], args.height, args.width) for frame_id in anchor_ids]
    )
    anchor_depth_and_mask = [
        load_depth(depth_by_id[frame_id], args.height, args.width) for frame_id in anchor_ids
    ]
    anchor_depths = np.stack([item[0] for item in anchor_depth_and_mask])
    anchor_masks = np.stack([item[1] for item in anchor_depth_and_mask])
    anchor_for_frame = (
        np.searchsorted(local_anchor_positions, source_positions, side="right") - 1
    ).astype(np.int64)
    device = getattr(model, "device_with_rank", "cuda")
    images, masks, stats = build_rgb_lidar_conditioning(
        target_w2cs=request_w2cs,
        target_intrinsics=request_intrinsics,
        lidar_depths=lidar_depths,
        lidar_masks=lidar_masks,
        anchor_images=anchor_images,
        anchor_depths=anchor_depths,
        anchor_masks=anchor_masks,
        anchor_w2cs=w2cs[start + local_anchor_positions],
        anchor_intrinsics=source_intrinsics[local_anchor_positions],
        anchor_for_frame=anchor_for_frame,
        max_depth=args.lidar_depth_max,
        device=device,
        filter_points_threshold=args.filter_points_threshold,
    )
    stats.update(
        {
            "rgb_anchor_ids": anchor_ids,
            "lidar_source_frames": len(set(source_ids)),
            "model_lidar_condition_frames": len(source_ids),
        }
    )
    return images, masks, stats


def checkpoint_directory(args: argparse.Namespace) -> Path:
    encoded = json.dumps(checkpoint_signature(args), sort_keys=True).encode("utf-8")
    signature_id = hashlib.sha256(encoded).hexdigest()[:12]
    return args.output_dir / "frames" / f"sensor_fusion_{signature_id}"


def checkpoint_signature(args: argparse.Namespace) -> dict:
    prepare_metadata = args.sequence_dir / "prepare_metadata.json"
    metadata_hash = None
    if prepare_metadata.exists():
        metadata_hash = hashlib.sha256(prepare_metadata.read_bytes()).hexdigest()
    signature = {
        "sequence_dir": str(args.sequence_dir.resolve()),
        "prepare_metadata_sha256": metadata_hash,
        "conditioning_contract": "rgb_anchor_plus_per_frame_lidar_v1",
        "height": args.height,
        "width": args.width,
        "fps": args.fps,
        "rgb_hz": args.rgb_hz,
        "num_steps": args.num_steps,
        "guidance": args.guidance,
        "disable_prompt_encoder": args.disable_prompt_encoder,
        "seed": args.seed,
        "camera_transform": args.camera_transform,
        "relative_to_first": args.relative_to_first,
        "to_gen3c_world": not args.no_to_gen3c_world,
        "rgb_intervals_per_request": args.rgb_intervals_per_request,
        "lidar_depth_max": args.lidar_depth_max,
    }
    if args.frame_ids_file is not None:
        signature["frame_ids_file"] = str(args.frame_ids_file.resolve())
        signature["frame_ids_sha256"] = hashlib.sha256(args.frame_ids_file.read_bytes()).hexdigest()
    if args.lora_checkpoint is not None:
        signature["lora_sha256"] = hashlib.sha256(args.lora_checkpoint.read_bytes()).hexdigest()
    return signature


def load_checkpoint_frames(args: argparse.Namespace, frame_ids: list[str]) -> list[np.ndarray] | None:
    if not args.resume:
        return None
    directory = checkpoint_directory(args)
    manifest = directory / "manifest.json"
    if not manifest.exists() or json.loads(manifest.read_text(encoding="utf-8")) != checkpoint_signature(args):
        return None
    paths = [directory / f"{frame_id}.png" for frame_id in frame_ids]
    if not all(path.exists() for path in paths):
        return None
    return [imageio.imread(path).astype(np.uint8) for path in paths]


def save_checkpoint_frames(args: argparse.Namespace, frame_ids: list[str], frames: list[np.ndarray]) -> None:
    if not args.frame_checkpoints or not is_rank0_process():
        return
    directory = checkpoint_directory(args)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "manifest.json").write_text(
        json.dumps(checkpoint_signature(args), indent=2) + "\n", encoding="utf-8"
    )
    for frame_id, frame in zip(frame_ids, frames):
        imageio.imwrite(directory / f"{frame_id}.png", frame)


def save_partial_metadata(args: argparse.Namespace, metadata: list[dict]) -> None:
    if not args.frame_checkpoints or not is_rank0_process():
        return
    path = args.output_dir / "online_segments.partial.json"
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def run_sensor_fusion_generation(
    args: argparse.Namespace,
    model: object,
    pose_ids: list[str],
    w2cs: np.ndarray,
    image_by_id: dict[str, Path],
    depth_by_id: dict[str, Path],
    calib_by_id: dict[str, Path],
    segments: list[tuple[int, int, int | None]],
) -> tuple[list[np.ndarray], list[dict]]:
    final_frames: list[np.ndarray] = []
    metadata: list[dict] = []

    for seg_idx, (start, end, next_anchor) in enumerate(segments):
        start_id = pose_ids[start]
        if start_id not in calib_by_id:
            raise FileNotFoundError(f"Missing calibration for keyframe {start_id}: {args.calib_dir / (start_id + '.txt')}")
        if start_id not in image_by_id:
            raise FileNotFoundError(f"Missing RGB keyframe {start_id}: {args.images_dir / (start_id + '.jpg')}")

        positions = list(range(start, end + 1))
        frame_ids = [pose_ids[position] for position in positions]
        missing_depths = [frame_id for frame_id in frame_ids if frame_id not in depth_by_id]
        if missing_depths:
            raise FileNotFoundError(
                "Per-frame LiDAR conditioning requires depth for every output frame; "
                f"missing {missing_depths[:8]}"
            )
        checkpoint_frames = load_checkpoint_frames(args, frame_ids)
        if checkpoint_frames is not None:
            stride = sensor_stride(float(args.fps), float(args.rgb_hz))
            resumed_sensor_stats = {
                "frames": GEN3C_CHUNK_FRAMES,
                "rgb_anchors": len(range(0, len(frame_ids), stride)),
                "lidar_source_frames": len(frame_ids),
                "model_lidar_condition_frames": GEN3C_CHUNK_FRAMES,
                "lidar_depth_max": float(args.lidar_depth_max),
                "buffer_order": [
                    "real_rgb_anchor_warp",
                    "current_lidar_metric_depth",
                ],
                "coverage": "not recomputed when resuming generated PNGs",
            }
            segment_frames = checkpoint_frames
            if final_frames:
                segment_frames = segment_frames[1:]
            final_frames.extend(segment_frames)
            metadata.append(
                {
                    "segment": seg_idx,
                    "conditioning_mode": "chunked-sensor-fusion",
                    "start_frame": start_id,
                    "end_frame": pose_ids[end],
                    "useful_frames": len(positions),
                    "model_frames": GEN3C_CHUNK_FRAMES,
                    "sensor_conditioning": resumed_sensor_stats,
                    "lidar_sources": {"per_frame_file": len(frame_ids)},
                    "resumed_from_checkpoints": True,
                }
            )
            save_partial_metadata(args, metadata)
            continue

        sync_cuda_if_available()
        segment_start_time = time.perf_counter()
        K = scaled_intrinsics(calib_by_id[start_id], image_by_id[start_id], args.height, args.width)
        rgb = load_rgb(image_by_id[start_id], args.height, args.width)
        seed_model_rgb(model, rgb)

        segment_w2cs = w2cs[start : end + 1].astype(np.float32)
        segment_Ks = np.repeat(K[None, ...], len(segment_w2cs), axis=0).astype(np.float32)
        request_w2cs, request_Ks, selected_indices = resample_request(segment_w2cs, segment_Ks)
        rendered_warp_images, rendered_warp_masks, sensor_stats = (
            prepare_chunk_sensor_conditioning(
                args=args,
                model=model,
                pose_ids=pose_ids,
                start=start,
                end=end,
                w2cs=w2cs,
                source_intrinsics=segment_Ks,
                request_w2cs=request_w2cs,
                request_intrinsics=request_Ks,
                image_by_id=image_by_id,
                depth_by_id=depth_by_id,
            )
        )
        print(
            "       sensor condition: "
            f"rgb_anchors={sensor_stats['rgb_anchors']}, "
            f"lidar_frames={sensor_stats['lidar_source_frames']}, "
            f"rgb_warp_coverage={sensor_stats['rgb_warp_coverage']:.4f}, "
            f"lidar_depth_coverage={sensor_stats['lidar_depth_coverage']:.4f}"
        )
        print(
            f"[{seg_idx + 1}/{len(segments)}] chunked-sensor-fusion "
            f"{start_id} -> {pose_ids[end]} "
            f"({len(positions)} output frames resampled over {GEN3C_CHUNK_FRAMES} model frames)"
        )
        model.args.video_save_name = (
            f"online_sensor_fusion_segment_{seg_idx:04d}_{start_id}_{pose_ids[end]}"
        )
        result, inference_seconds = timed_inference_on_cameras(
            model,
            request_w2cs,
            request_Ks,
            fps=args.fps,
            overlap_frames=1,
            save_buffer=args.save_buffer,
            rendered_warp_images_override=rendered_warp_images,
            rendered_warp_masks_override=rendered_warp_masks,
        )
        if result is None:
            raise RuntimeError(f"GEN3C returned no output for segment {seg_idx}")
        generated = result["video"][0].transpose(0, 2, 3, 1).astype(np.uint8)
        video = generated[selected_indices]
        for local_idx, pos in enumerate(positions):
            fid = pose_ids[pos]
            if args.replace_real_anchors and fid in image_by_id:
                video[local_idx] = (
                    load_rgb(image_by_id[fid], args.height, args.width) * 255.0
                ).clip(0, 255).astype(np.uint8)
        sync_cuda_if_available()
        segment_wall_seconds = time.perf_counter() - segment_start_time
        segment_frames = list(video)
        save_checkpoint_frames(args, frame_ids, segment_frames)
        if final_frames:
            segment_frames = segment_frames[1:]
        final_frames.extend(segment_frames)
        metadata.append(
            {
                "segment": seg_idx,
                "conditioning_mode": "chunked-sensor-fusion",
                "seed_frame": start_id,
                "start_frame": start_id,
                "end_frame": pose_ids[end],
                "useful_frames": len(positions),
                "model_frames": GEN3C_CHUNK_FRAMES,
                "selected_model_indices": selected_indices.tolist(),
                "cache_updates": 0,
                "sensor_conditioning": sensor_stats,
                "lidar_sources": {"per_frame_file": sensor_stats["lidar_source_frames"]},
                "inference_seconds": inference_seconds,
                "segment_wall_seconds": segment_wall_seconds,
                "new_timeline_frames": end - start,
                "retained_generated_frames": sum(
                    not (args.replace_real_anchors and fid in image_by_id)
                    for fid in frame_ids[1:]
                ),
                "timing_scope": "segment includes input/depth loading, cache seed, pose interpolation, request (including segment video encoding), sampling and anchor replacement; excludes PNG checkpoints and final MP4",
                "segment_video": result.get("video_save_path"),
            }
        )
        save_partial_metadata(args, metadata)

    return final_frames, metadata


def run_generation(args: argparse.Namespace) -> None:
    seq = args.sequence_dir
    image_by_id = indexed_files(args.images_dir, IMAGE_EXTS)
    pose_by_id = indexed_files(args.poses_dir, (".json",))
    depth_by_id = {
        frame_id: path
        for frame_id, path in indexed_depths(args.depth_dir).items()
        if frame_id in pose_by_id
    }
    calib_by_id = indexed_files(args.calib_dir, (".txt",))
    pose_ids = sorted(pose_by_id, key=numeric_key)
    if args.frame_ids_file is not None:
        requested_ids = [
            line.strip()
            for line in args.frame_ids_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        if not requested_ids:
            raise ValueError(f"No frame IDs found in {args.frame_ids_file}")
        if len(requested_ids) != len(set(requested_ids)):
            raise ValueError(f"Duplicate frame IDs in {args.frame_ids_file}")
        missing_poses = [frame_id for frame_id in requested_ids if frame_id not in pose_by_id]
        if missing_poses:
            raise FileNotFoundError(
                f"Frame-ID timeline contains IDs without poses: {missing_poses[:8]}"
            )
        pose_ids = requested_ids
    pose_paths = [pose_by_id[fid] for fid in pose_ids]
    all_segments = build_segments(pose_ids, image_by_id, depth_by_id, args.fps, args.rgb_hz, None)
    if args.start_segment >= len(all_segments):
        raise ValueError(
            f"--start-segment {args.start_segment} is outside the available range 0..{len(all_segments) - 1}"
        )
    segments = all_segments[args.start_segment :]
    if args.max_segments is not None:
        segments = segments[: args.max_segments]
    if args.rgb_intervals_per_request > 1:
        grouped_segments = []
        group = []
        for segment in segments:
            candidate = group + [segment]
            pose_frames = candidate[-1][1] - candidate[0][0] + 1
            if group and (
                len(candidate) > args.rgb_intervals_per_request
                or pose_frames > GEN3C_CHUNK_FRAMES
            ):
                grouped_segments.append((group[0][0], group[-1][1], group[-1][2]))
                group = [segment]
            else:
                group = candidate
        if group:
            grouped_segments.append((group[0][0], group[-1][1], group[-1][2]))
        segments = grouped_segments
    if args.window_frames is not None:
        if args.window_frames < 2:
            raise ValueError("--window-frames must be at least 2")
        # Expand each selected RGB interval into a longer pose window. The
        # GEN3C request is still resampled to its fixed 121-frame window.
        expanded = []
        for start, _end, _next_anchor in segments:
            end = min(start + args.window_frames - 1, len(pose_ids) - 1)
            expanded.append((start, end, None))
        segments = expanded

    if args.dry_run:
        if not is_rank0_process():
            return
        print(f"sequence: {seq}")
        print(f"poses: {len(pose_ids)}, images: {len(image_by_id)}, depths: {len(depth_by_id)}")
        print(
            f"segments: {len(segments)} at {args.fps}Hz, rgb_hz={args.rgb_hz}, "
            "conditioning=chunked-sensor-fusion"
        )
        for idx, (start, end, next_anchor) in enumerate(segments):
            missing_depths = [fid for fid in pose_ids[start : end + 1] if fid not in depth_by_id]
            print(
                f"  {idx:03d}: {pose_ids[start]} -> {pose_ids[end]} "
                f"({end - start + 1} output frames, model window {GEN3C_CHUNK_FRAMES})"
                + (f", next_anchor={pose_ids[next_anchor]}" if next_anchor is not None else "")
            )
            print(
                f"       chunked-sensor-fusion model_frames={GEN3C_CHUNK_FRAMES}, "
                f"selected_output_frames={end - start + 1}, per_frame_lidar=True"
            )
            if missing_depths:
                preview = ", ".join(missing_depths[:8])
                suffix = " ..." if len(missing_depths) > 8 else ""
                print(f"       missing LiDAR depths: {len(missing_depths)} ({preview}{suffix})")
        return

    w2cs = load_w2cs(
        pose_paths,
        world_key=args.world_key,
        camera_transform=args.camera_transform,
        relative_to_first=args.relative_to_first,
        to_gen3c_world=not args.no_to_gen3c_world,
    )

    gen3c_root = PROJECT_ROOT / "GEN3C"
    sys.path.insert(0, str(gen3c_root))
    from cosmos_predict1.diffusion.inference.gen3c_persistent import Gen3cPersistentModel

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = Gen3cPersistentModel(make_model_args(args))
    try:
        final_frames, metadata = run_sensor_fusion_generation(
            args, model, pose_ids, w2cs, image_by_id, depth_by_id, calib_by_id, segments
        )
        if is_rank0_process():
            out_video = args.output_dir / args.output_video_name
            save_video(out_video, final_frames, args.fps)
            (args.output_dir / "online_segments.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            print(f"Saved online video: {out_video}")
            print(f"Saved segment metadata: {args.output_dir / 'online_segments.json'}")
    finally:
        model.cleanup()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence-dir", type=Path, required=True, help="Prepared sequence directory, e.g. examples/vod_08350-08365")
    parser.add_argument("--images-dir", type=Path, default=None)
    parser.add_argument("--poses-dir", type=Path, default=None)
    parser.add_argument("--depth-dir", type=Path, default=None)
    parser.add_argument("--calib-dir", type=Path, default=None)
    parser.add_argument(
        "--frame-ids-file",
        type=Path,
        default=None,
        help=(
            "Optional newline-delimited pose/RGB IDs defining the exact inference timeline. "
            "Order is preserved; useful for reproducing a fixed training manifest."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output-video-name", default="online_10hz_rgb1hz.mp4")
    parser.add_argument("--checkpoint_dir", type=Path, default=Path("checkpoints"))
    parser.add_argument(
        "--lora-checkpoint",
        type=Path,
        default=None,
        help="Geometry-conditioned adapter from multimodal_nvs.training.train_gen3c_lora",
    )
    parser.add_argument("--prompt_upsampler_dir", default="Pixtral-12B")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--fps", type=int, default=10, help="Output/pose rate, usually LiDAR rate")
    parser.add_argument("--rgb-hz", type=float, default=1.0, help="Real RGB anchor frequency")
    parser.add_argument(
        "--lidar-depth-max",
        type=float,
        default=80.0,
        help="Metric depth represented by the top of the LiDAR condition encoding",
    )
    parser.add_argument(
        "--rgb-intervals-per-request",
        type=int,
        default=1,
        help=(
            "Group this many consecutive 1 Hz RGB intervals into one Gen3C request. "
            "Use 12 for one 121-frame request at 10 Hz."
        ),
    )
    parser.add_argument("--height", type=int, default=704)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--num_steps", type=int, default=35)
    parser.add_argument("--guidance", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("--world_key", default="mapToCamera")
    parser.add_argument("--camera_transform", default="opencv", choices=["opencv", "identity", "swap_xz_negx", "swap_xz_negz", "swap_xz_negy"])
    parser.add_argument("--relative_to_first", action="store_true", default=True)
    parser.add_argument("--absolute_poses", action="store_false", dest="relative_to_first")
    parser.add_argument("--no_to_gen3c_world", action="store_true")
    parser.add_argument("--noise_aug_strength", type=float, default=0.0)
    parser.add_argument("--filter_points_threshold", type=float, default=0.05)
    parser.add_argument("--foreground_masking", action="store_true")
    parser.add_argument("--save_buffer", action="store_true")
    parser.add_argument("--replace-real-anchors", action="store_true", default=True)
    parser.add_argument("--keep-generated-anchors", action="store_false", dest="replace_real_anchors")
    parser.add_argument("--disable_prompt_encoder", action="store_true")
    parser.add_argument("--offload_diffusion_transformer", action="store_true")
    parser.add_argument("--offload_tokenizer", action="store_true")
    parser.add_argument("--offload_text_encoder_model", action="store_true")
    parser.add_argument("--offload_prompt_upsampler", action="store_true")
    parser.add_argument("--offload_guardrail_models", action="store_true")
    parser.add_argument("--max-segments", type=int, default=None)
    parser.add_argument("--start-segment", type=int, default=0, help="Skip this many real-RGB segments")
    parser.add_argument(
        "--window-frames",
        type=int,
        default=None,
        help="Expand each selected RGB interval to this many pose frames (resampled into the 121-frame model window)",
    )
    parser.add_argument("--resume", action="store_true", help="Reuse completed per-frame PNG checkpoints")
    parser.add_argument(
        "--no-frame-checkpoints",
        action="store_false",
        dest="frame_checkpoints",
        help="Do not save resumable per-frame PNG checkpoints",
    )
    parser.set_defaults(frame_checkpoints=True)
    parser.add_argument("--dry-run", action="store_true", help="Validate timeline/segments without loading GEN3C")
    args = parser.parse_args()

    if args.start_segment < 0:
        parser.error("--start-segment must be non-negative")
    if args.max_segments is not None and args.max_segments <= 0:
        parser.error("--max-segments must be positive")
    if args.rgb_intervals_per_request <= 0:
        parser.error("--rgb-intervals-per-request must be positive")
    if args.lidar_depth_max <= 0:
        parser.error("--lidar-depth-max must be positive")
    try:
        sensor_stride(float(args.fps), float(args.rgb_hz))
    except ValueError as error:
        parser.error(str(error))
    args.images_dir = args.images_dir or args.sequence_dir / "images"
    args.poses_dir = args.poses_dir or args.sequence_dir / "poses"
    args.depth_dir = args.depth_dir or args.sequence_dir / "depth"
    args.calib_dir = args.calib_dir or args.sequence_dir / "calib"
    return args


def main() -> None:
    run_generation(parse_args())


if __name__ == "__main__":
    main()
