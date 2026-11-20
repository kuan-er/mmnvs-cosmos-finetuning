#!/usr/bin/env python3
"""Convert high-frequency nuScenes CAM_FRONT + LIDAR_TOP into LoRA training inputs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation


def se3(quaternion: list[float], translation: list[float]) -> np.ndarray:
    # nuScenes stores unit quaternions as w, x, y, z.
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = Rotation.from_quat(quaternion[1:] + quaternion[:1]).as_matrix()
    matrix[:3, 3] = translation
    return matrix


def dense_nearest(depth: np.ndarray) -> np.ndarray:
    valid = depth > 0
    if not valid.any():
        raise ValueError("Projected LiDAR has no in-view CAM_FRONT points")
    _, indices = distance_transform_edt(~valid, return_distances=True, return_indices=True)
    dense = depth[tuple(indices)].astype(np.float32)
    dense[valid] = depth[valid]
    return dense


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nuscenes-root", type=Path, required=True)
    parser.add_argument("--version-dir", default="interp_12Hz_trainval")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scenes", type=int, default=20)
    parser.add_argument("--frames-per-scene", type=int, default=235)
    parser.add_argument("--height", type=int, default=352)
    parser.add_argument("--width", type=int, default=640)
    args = parser.parse_args()

    root, tables_dir, out = args.nuscenes_root, args.nuscenes_root / args.version_dir, args.output_dir
    for name in ("images", "poses", "depth", "calib"):
        (out / name).mkdir(parents=True, exist_ok=True)

    # sample_data is large (~1.3 GB), but loading it once avoids repeated scans.
    scenes = json.loads((tables_dir / "scene.json").read_text())
    samples = json.loads((tables_dir / "sample.json").read_text())
    sample_data = json.loads((tables_dir / "sample_data.json").read_text())
    calibrated = {item["token"]: item for item in json.loads((tables_dir / "calibrated_sensor.json").read_text())}
    ego_poses = {item["token"]: item for item in json.loads((tables_dir / "ego_pose.json").read_text())}
    samples_by_token = {item["token"]: item for item in samples}

    scene_tokens: list[tuple[str, set[str]]] = []
    for scene in scenes[: args.scenes]:
        token, scene_sample_tokens = scene["first_sample_token"], set()
        while token:
            scene_sample_tokens.add(token)
            token = samples_by_token[token]["next"]
        scene_tokens.append((scene["name"], scene_sample_tokens))

    global_index = 0
    coverage = []
    for scene_name, scene_sample_tokens in scene_tokens:
        cameras = sorted(
            (item for item in sample_data if item["channel"] == "CAM_FRONT" and item["sample_token"] in scene_sample_tokens),
            key=lambda item: item["timestamp"],
        )[: args.frames_per_scene]
        lidars = sorted(
            (item for item in sample_data if item["channel"] == "LIDAR_TOP" and item["sample_token"] in scene_sample_tokens),
            key=lambda item: item["timestamp"],
        )
        if not cameras or not lidars:
            raise ValueError(f"{scene_name}: missing CAM_FRONT or LIDAR_TOP")

        lidar_index = 0
        for camera in cameras:
            while lidar_index + 1 < len(lidars) and abs(lidars[lidar_index + 1]["timestamp"] - camera["timestamp"]) <= abs(lidars[lidar_index]["timestamp"] - camera["timestamp"]):
                lidar_index += 1
            lidar = lidars[lidar_index]
            frame_id = f"{global_index:06d}"
            image_path = out / "images" / f"{frame_id}.jpg"
            source_path = root / camera["filename"]
            if not image_path.exists():
                os.symlink(source_path, image_path)

            cam_calib, lidar_calib = calibrated[camera["calibrated_sensor_token"]], calibrated[lidar["calibrated_sensor_token"]]
            world_from_camera = se3(ego_poses[camera["ego_pose_token"]]["rotation"], ego_poses[camera["ego_pose_token"]]["translation"]) @ se3(cam_calib["rotation"], cam_calib["translation"])
            world_from_lidar = se3(ego_poses[lidar["ego_pose_token"]]["rotation"], ego_poses[lidar["ego_pose_token"]]["translation"]) @ se3(lidar_calib["rotation"], lidar_calib["translation"])
            points = np.fromfile(root / lidar["filename"], dtype=np.float32).reshape(-1, 5)[:, :3]
            camera_points = (np.linalg.inv(world_from_camera) @ (world_from_lidar @ np.c_[points, np.ones(len(points))].T)).T[:, :3]
            intrinsics = np.asarray(cam_calib["camera_intrinsic"], dtype=np.float32)
            scale_x, scale_y = args.width / camera["width"], args.height / camera["height"]
            scaled_intrinsics = intrinsics.copy()
            scaled_intrinsics[0] *= scale_x
            scaled_intrinsics[1] *= scale_y
            z = camera_points[:, 2]
            u = scaled_intrinsics[0, 0] * camera_points[:, 0] / np.maximum(z, 1e-6) + scaled_intrinsics[0, 2]
            v = scaled_intrinsics[1, 1] * camera_points[:, 1] / np.maximum(z, 1e-6) + scaled_intrinsics[1, 2]
            valid = (z > 0.2) & (u >= 0) & (u < args.width) & (v >= 0) & (v < args.height)
            depth = np.zeros((args.height, args.width), dtype=np.float32)
            for px, py, value in zip(u[valid].astype(np.int32), v[valid].astype(np.int32), z[valid]):
                if depth[py, px] == 0 or value < depth[py, px]:
                    depth[py, px] = value
            coverage.append(float((depth > 0).mean()))
            np.save(out / "depth" / f"{frame_id}_pred_depth.npy", dense_nearest(depth))
            (out / "poses" / f"{frame_id}.json").write_text(json.dumps({"mapToCamera": world_from_camera.reshape(-1).tolist()}) + "\n")
            p2 = [scaled_intrinsics[0, 0], 0, scaled_intrinsics[0, 2], 0, 0, scaled_intrinsics[1, 1], scaled_intrinsics[1, 2], 0, 0, 0, 1, 0]
            (out / "calib" / f"{frame_id}.txt").write_text("P2: " + " ".join(f"{value:.8f}" for value in p2) + "\n")
            global_index += 1
        print(f"{scene_name}: {len(cameras)} frames, total={global_index}", flush=True)

    (out / "prepare_metadata.json").write_text(json.dumps({
        "source": "nuScenes interp_12Hz_trainval",
        "camera": "CAM_FRONT",
        "lidar": "LIDAR_TOP",
        "scenes": args.scenes,
        "frames": global_index,
        "height": args.height,
        "width": args.width,
        "sparse_depth_coverage_mean": float(np.mean(coverage)),
        "depth_fill": "nearest projected LiDAR sample",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
