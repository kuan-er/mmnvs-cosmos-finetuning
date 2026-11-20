#!/usr/bin/env python3
"""Prepare a collected Bench2Drive-style sequence for MultiModalNVS.

The raw sequence contains independent LiDAR, FAST-LIO pose, and RGB clocks.
This script keeps the LiDAR frame ids, interpolates the LiDAR pose at every
LiDAR timestamp, converts it to a camera pose, and attaches every real RGB
image to its nearest unique LiDAR frame.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Calibration:
    K: np.ndarray
    distortion: np.ndarray
    T_camera_lidar: np.ndarray
    camera_to_lidar_time_offset_ms: float
    camera_model: str
    distortion_model: str
    source: str


def parse_time_id(stem: str) -> float:
    date, hh, mm, ss, ms = stem.rsplit("_", 4)
    del date
    return int(hh) * 3600.0 + int(mm) * 60.0 + int(ss) + int(ms) / 1000.0


def timing_summary(paths: list[Path]) -> dict[str, float | int | None]:
    times = np.asarray([parse_time_id(path.stem) for path in paths], dtype=np.float64)
    intervals = np.diff(times)
    median = float(np.median(intervals)) if intervals.size else None
    return {
        "count": len(paths),
        "median_period_seconds": median,
        "estimated_hz": (1.0 / median if median and median > 0 else None),
        "maximum_period_seconds": (float(intervals.max()) if intervals.size else None),
    }


def sorted_npz(directory: Path) -> list[Path]:
    return sorted(directory.glob("*.npz"), key=lambda path: parse_time_id(path.stem))


def sorted_bins(directory: Path) -> list[Path]:
    return sorted(directory.glob("*.bin"), key=lambda path: parse_time_id(path.stem))


def load_rgb_npz(path: Path) -> np.ndarray:
    """Load and validate one collected RGB frame."""
    archive = np.load(path, allow_pickle=False)
    try:
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError("expected an NPZ archive")
        if "image" not in archive.files:
            raise KeyError("missing 'image' array")
        image = np.asarray(archive["image"])
    finally:
        close = getattr(archive, "close", None)
        if close is not None:
            close()
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image has shape {image.shape}, expected HxWx3")
    if image.dtype != np.uint8:
        raise ValueError(f"image has dtype {image.dtype}, expected uint8")
    return image


def filter_valid_rgb_paths(paths: list[Path]) -> tuple[list[Path], list[dict[str, str]]]:
    valid = []
    invalid = []
    expected_shape = None
    for path in paths:
        try:
            image = load_rgb_npz(path)
            if expected_shape is None:
                expected_shape = image.shape
            elif image.shape != expected_shape:
                raise ValueError(f"image has shape {image.shape}, expected {expected_shape}")
            valid.append(path)
        except (OSError, EOFError, KeyError, ValueError, zipfile.BadZipFile) as error:
            reason = f"{type(error).__name__}: {error}"
            invalid.append({"path": str(path), "reason": reason})
            print(f"WARNING: skipping invalid RGB frame {path}: {reason}", flush=True)
    return valid, invalid


def default_intrinsics(width: int, height: int, hfov_deg: float) -> np.ndarray:
    focal = width / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
    return np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]])


def lidar_to_camera_matrix(name: str) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    if name == "x-forward":
        transform[:3, :3] = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    elif name == "y-forward":
        transform[:3, :3] = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    elif name != "identity":
        raise ValueError(f"Unknown --lidar-to-camera {name}")
    return transform


def validate_se3(transform: np.ndarray, name: str) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float64).reshape(4, 4)
    if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise ValueError(f"{name} must have last row [0, 0, 0, 1]")
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or not np.isclose(
        np.linalg.det(rotation), 1.0, atol=1e-5
    ):
        raise ValueError(f"{name} rotation must be a proper rotation matrix")
    return transform


def load_calibration(
    path: Path | None,
    width: int,
    height: int,
    hfov_deg: float,
    lidar_to_camera: str,
) -> Calibration:
    if path is None:
        return Calibration(
            K=default_intrinsics(width, height, hfov_deg),
            distortion=np.zeros(5, dtype=np.float64),
            T_camera_lidar=lidar_to_camera_matrix(lidar_to_camera),
            camera_to_lidar_time_offset_ms=0.0,
            camera_model="pinhole",
            distortion_model="plumb_bob",
            source=f"approximate:{lidar_to_camera},hfov={hfov_deg:g}",
        )

    data = json.loads(path.read_text(encoding="utf-8"))
    if "image_width" in data or "image_height" in data:
        image_size = (int(data["image_height"]), int(data["image_width"]))
    else:
        image_size = tuple(int(value) for value in data.get("image_size", [height, width]))
    if image_size != (height, width):
        raise ValueError(f"Calibration image_size {image_size} does not match RGB shape {(height, width)}")
    K = np.asarray(data["K"], dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(K)):
        raise ValueError("Calibration K contains missing or non-finite values")
    if K[0, 0] <= 0 or K[1, 1] <= 0 or not np.allclose(K[2], [0.0, 0.0, 1.0], atol=1e-8):
        raise ValueError("Calibration K must be a pinhole intrinsic matrix with positive fx/fy")
    distortion = np.asarray(data.get("distortion", []), dtype=np.float64).reshape(-1)
    if distortion.size not in (0, 4, 5, 8, 12, 14) or not np.all(np.isfinite(distortion)):
        raise ValueError("distortion must contain 0, 4, 5, 8, 12, or 14 finite coefficients")

    transform_keys = [key for key in ("T_camera_lidar", "T_lidar_camera") if key in data]
    if len(transform_keys) != 1:
        raise ValueError("Calibration must contain exactly one of T_camera_lidar or T_lidar_camera")
    transform_key = transform_keys[0]
    transform = validate_se3(np.asarray(data[transform_key], dtype=np.float64), transform_key)
    if transform_key == "T_lidar_camera":
        transform = np.linalg.inv(transform)

    camera_model = str(data.get("camera_model", "pinhole"))
    distortion_model = str(data.get("distortion_model", "plumb_bob"))
    if camera_model != "pinhole":
        raise ValueError(f"Unsupported camera_model {camera_model!r}; only 'pinhole' is currently supported")
    if distortion_model not in ("none", "plumb_bob", "rational_polynomial"):
        raise ValueError(f"Unsupported distortion_model {distortion_model!r}")
    camera_to_lidar_time_offset_ms = float(
        data.get("camera_to_lidar_time_offset_ms", data.get("camera_time_offset_ms", 0.0))
    )
    if not np.isfinite(camera_to_lidar_time_offset_ms):
        raise ValueError("camera_to_lidar_time_offset_ms must be finite")
    return Calibration(
        K=K,
        distortion=distortion,
        T_camera_lidar=transform,
        camera_to_lidar_time_offset_ms=camera_to_lidar_time_offset_ms,
        camera_model=camera_model,
        distortion_model=distortion_model,
        source=str(path),
    )


def standard_pose_matrix(path: Path) -> np.ndarray:
    data = np.load(path)
    pose = np.asarray(data["pose"], dtype=np.float64)
    if pose.shape != (4, 4):
        raise ValueError(f"{path} pose has shape {pose.shape}, expected (4, 4)")
    if np.allclose(pose[:3, 3], 0.0) and not np.allclose(pose[3, :3], 0.0):
        pose = pose.T
    return validate_se3(pose, str(path))


def interpolate_pose(source: np.ndarray, target: np.ndarray, alpha: float) -> np.ndarray:
    relative_rotation = source[:3, :3].T @ target[:3, :3]
    rotation_vector = cv2.Rodrigues(relative_rotation)[0] * float(alpha)
    interpolated = np.eye(4, dtype=np.float64)
    interpolated[:3, :3] = source[:3, :3] @ cv2.Rodrigues(rotation_vector)[0]
    interpolated[:3, 3] = (1.0 - alpha) * source[:3, 3] + alpha * target[:3, 3]
    return interpolated


def pose_at_time(
    target_time: float,
    pose_times: np.ndarray,
    poses: list[np.ndarray],
) -> tuple[np.ndarray, int, int, float]:
    upper = int(np.searchsorted(pose_times, target_time, side="left"))
    if upper == 0:
        return poses[0].copy(), 0, 0, 0.0
    if upper == len(pose_times):
        last = len(pose_times) - 1
        return poses[last].copy(), last, last, 0.0
    lower = upper - 1
    duration = float(pose_times[upper] - pose_times[lower])
    alpha = 0.0 if duration <= 0 else float((target_time - pose_times[lower]) / duration)
    return interpolate_pose(poses[lower], poses[upper], alpha), lower, upper, alpha


def write_calib(path: Path, K: np.ndarray, T_camera_lidar: np.ndarray) -> None:
    projection = np.zeros((3, 4), dtype=np.float64)
    projection[:3, :3] = K
    values = projection.reshape(-1).tolist()
    transform_values = T_camera_lidar[:3].reshape(-1).tolist()
    text = "\n".join(
        [
            f"P{index}: " + " ".join(f"{value:.10g}" for value in values) for index in range(4)
        ]
        + [
            "R0_rect: 1 0 0 0 1 0 0 0 1",
            "Tr_velo_to_cam: " + " ".join(f"{value:.10g}" for value in transform_values),
            "Tr_imu_to_velo:",
            "",
        ]
    )
    path.write_text(text, encoding="utf-8")


def resolved_calibration_dict(calibration: Calibration, width: int, height: int) -> dict:
    return {
        "image_width": width,
        "image_height": height,
        "camera_model": calibration.camera_model,
        "K": calibration.K.tolist(),
        "distortion_model": calibration.distortion_model,
        "distortion": calibration.distortion.tolist(),
        "T_camera_lidar": calibration.T_camera_lidar.tolist(),
        "camera_to_lidar_time_offset_ms": calibration.camera_to_lidar_time_offset_ms,
        "source": calibration.source,
    }


def symlink_or_copy(source: Path, destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        return
    try:
        os.symlink(source, destination)
    except OSError:
        destination.write_bytes(source.read_bytes())


def assign_unique_rgb_anchors(
    images: list[Path],
    frame_ids: list[str],
    frame_times: np.ndarray,
    camera_to_lidar_time_offset_ms: float,
) -> dict[str, Path]:
    selected: dict[str, tuple[float, Path]] = {}
    for image_path in images:
        image_time = parse_time_id(image_path.stem) + camera_to_lidar_time_offset_ms / 1000.0
        if image_time < frame_times[0] or image_time > frame_times[-1]:
            continue
        position = int(np.argmin(np.abs(frame_times - image_time)))
        frame_id = frame_ids[position]
        difference = abs(float(frame_times[position] - image_time))
        if frame_id not in selected or difference < selected[frame_id][0]:
            selected[frame_id] = (difference, image_path)
    return {frame_id: value[1] for frame_id, value in selected.items()}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-sequence", type=Path, required=True)
    parser.add_argument("--output-sequence", type=Path, default=None)
    parser.add_argument("--calibration-json", type=Path, default=None)
    parser.add_argument(
        "--check-calibration",
        action="store_true",
        help="Validate and print the resolved calibration without writing prepared data",
    )
    parser.add_argument("--hfov-deg", type=float, default=69.0)
    parser.add_argument("--lidar-to-camera", choices=["x-forward", "y-forward", "identity"], default="x-forward")
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args(argv)

    raw = args.raw_sequence.resolve()
    output = args.output_sequence
    point_paths = sorted_bins(raw / "points")
    pose_paths = sorted_npz(raw / "poses")
    image_paths = sorted_npz(raw / "images")
    if not point_paths or not pose_paths or not image_paths:
        raise SystemExit("Expected non-empty points/, poses/, and images/ directories")

    image_paths, invalid_images = filter_valid_rgb_paths(image_paths)
    if not image_paths:
        raise SystemExit("No valid RGB NPZ files remain after integrity checks")
    sample_image = load_rgb_npz(image_paths[0])
    height, width = sample_image.shape[:2]
    calibration = load_calibration(
        args.calibration_json, width, height, args.hfov_deg, args.lidar_to_camera
    )
    if args.check_calibration:
        print(json.dumps(resolved_calibration_dict(calibration, width, height), indent=2))
        return
    if args.output_sequence is None:
        parser.error("--output-sequence is required unless --check-calibration is used")

    raw_poses = [standard_pose_matrix(path) for path in pose_paths]
    pose_times = np.asarray([parse_time_id(path.stem) for path in pose_paths], dtype=np.float64)
    indexed_points = list(enumerate(point_paths))
    retained_points = [
        (index, path)
        for index, path in indexed_points
        if pose_times[0] <= parse_time_id(path.stem) <= pose_times[-1]
    ]
    if args.max_frames is not None:
        retained_points = retained_points[: args.max_frames]
    if not retained_points:
        raise SystemExit("No LiDAR frames overlap the FAST-LIO pose time range")

    frame_ids = [f"{index:06d}" for index, _ in retained_points]
    frame_times = np.asarray([parse_time_id(path.stem) for _, path in retained_points], dtype=np.float64)
    rgb_anchors = assign_unique_rgb_anchors(
        image_paths, frame_ids, frame_times, calibration.camera_to_lidar_time_offset_ms
    )
    if not rgb_anchors:
        raise SystemExit("No RGB images overlap the retained LiDAR timeline")

    for directory in ("images", "poses", "velodyne", "calib", "depth"):
        (output / directory).mkdir(parents=True, exist_ok=True)

    T_lidar_camera = np.linalg.inv(calibration.T_camera_lidar)
    rows = []
    for (original_index, point_path), frame_id, point_time in zip(retained_points, frame_ids, frame_times):
        lidar_pose, lower, upper, alpha = pose_at_time(point_time, pose_times, raw_poses)
        camera_pose = lidar_pose @ T_lidar_camera

        symlink_or_copy(point_path, output / "velodyne" / f"{frame_id}.bin")
        (output / "poses" / f"{frame_id}.json").write_text(
            json.dumps({"mapToCamera": camera_pose.reshape(-1).tolist()}) + "\n",
            encoding="utf-8",
        )
        write_calib(output / "calib" / f"{frame_id}.txt", calibration.K, calibration.T_camera_lidar)

        image_path = rgb_anchors.get(frame_id)
        if image_path is not None:
            image = load_rgb_npz(image_path)
            if calibration.distortion.size and np.any(np.abs(calibration.distortion) > 0):
                image = cv2.undistort(image, calibration.K, calibration.distortion, None, calibration.K)
            bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(
                str(output / "images" / f"{frame_id}.jpg"),
                bgr,
                [int(cv2.IMWRITE_JPEG_QUALITY), 95],
            )

        rows.append(
            {
                "frame_id": frame_id,
                "original_point_index": original_index,
                "point": str(point_path),
                "point_time_id": point_path.stem,
                "pose_lower": str(pose_paths[lower]),
                "pose_upper": str(pose_paths[upper]),
                "pose_alpha": f"{alpha:.9f}",
                "rgb_anchor": str(image_path) if image_path is not None else "",
                "rgb_time_offset_ms": (
                    f"{1000.0 * (parse_time_id(image_path.stem) + calibration.camera_to_lidar_time_offset_ms / 1000.0 - point_time):.3f}"
                    if image_path is not None
                    else ""
                ),
            }
        )

    with (output / "alignment.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "raw_sequence": str(raw),
        "frames": len(retained_points),
        "first_frame_id": frame_ids[0],
        "last_frame_id": frame_ids[-1],
        "rgb_anchors": len(rgb_anchors),
        "raw_timing": {
            "images": timing_summary(image_paths),
            "points": timing_summary(point_paths),
            "poses": timing_summary(pose_paths),
        },
        "invalid_rgb_files": invalid_images,
        "image_size": [height, width],
        "calibration_source": calibration.source,
        "camera_model": calibration.camera_model,
        "distortion_model": calibration.distortion_model,
        "camera_to_lidar_time_offset_ms": calibration.camera_to_lidar_time_offset_ms,
        "K": calibration.K.tolist(),
        "distortion": calibration.distortion.tolist(),
        "T_camera_lidar": calibration.T_camera_lidar.tolist(),
        "pose_source": "FAST-LIO LiDAR-to-world",
        "pose_output": "OpenCV camera-to-world",
        "pose_interpolation": "SE(3): linear translation + geodesic rotation",
    }
    (output / "prepare_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    resolved_calibration = resolved_calibration_dict(calibration, width, height)
    (output / "calibration_resolved.json").write_text(
        json.dumps(resolved_calibration, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
