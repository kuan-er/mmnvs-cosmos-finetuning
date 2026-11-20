#!/usr/bin/env python3
"""Create real-10Hz ground truth, comparisons, and pixel metrics for one generated clip."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np


def load_rgb(path: Path, width: int, height: int) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[:2] != (height, width):
        rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    return rgb.astype(np.uint8)


def read_video(path: Path, width: int, height: int) -> list[np.ndarray]:
    reader = imageio.get_reader(path)
    frames = []
    try:
        for frame in reader:
            rgb = np.asarray(frame)[..., :3].astype(np.uint8)
            if rgb.shape[:2] != (height, width):
                rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
            frames.append(rgb)
    finally:
        reader.close()
    return frames


def label(frame: np.ndarray, text: str) -> np.ndarray:
    output = frame.copy()
    cv2.rectangle(output, (0, 0), (output.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(
        output, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
        (255, 255, 255), 2, cv2.LINE_AA,
    )
    return output


def save_video(path: Path, frames: list[np.ndarray], fps: float) -> None:
    imageio.mimsave(path, frames, fps=fps, quality=8, macro_block_size=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence-dir", type=Path, required=True)
    parser.add_argument("--frame-ids-file", type=Path, required=True)
    parser.add_argument("--generated-video", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=352)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--error-scale", type=float, default=3.0)
    args = parser.parse_args()

    frame_ids = [
        line.strip()
        for line in args.frame_ids_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not frame_ids:
        raise ValueError("The frame-ID timeline is empty")
    ground_truth = [
        load_rgb(args.sequence_dir / "images" / f"{frame_id}.jpg", args.width, args.height)
        for frame_id in frame_ids
    ]
    generated = read_video(args.generated_video, args.width, args.height)
    if len(generated) != len(ground_truth):
        raise ValueError(
            f"Generated/ground-truth frame count mismatch: {len(generated)} vs {len(ground_truth)}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.sequence_dir.name}_{frame_ids[0]}_{frame_ids[-1]}"
    gt_video = args.output_dir / f"{prefix}_ground_truth_10hz.mp4"
    comparison_video = args.output_dir / f"{prefix}_generated_vs_ground_truth_10hz.mp4"
    triptych_video = args.output_dir / f"{prefix}_generated_vs_ground_truth_vs_error_10hz.mp4"

    comparisons = []
    triptychs = []
    per_frame = []
    for frame_id, prediction, target in zip(frame_ids, generated, ground_truth):
        delta = prediction.astype(np.float32) - target.astype(np.float32)
        mse = float(np.mean(delta * delta))
        mae = float(np.mean(np.abs(delta)))
        # JSON has no portable Infinity value; represent a pixel-identical
        # frame's unbounded PSNR as null.
        psnr = None if mse == 0.0 else float(10.0 * np.log10((255.0 ** 2) / mse))
        per_frame.append({"frame_id": frame_id, "mse": mse, "mae": mae, "psnr_db": psnr})
        pred_labeled = label(prediction, f"Generated (LoRA), frame {frame_id}")
        target_labeled = label(target, f"Ground truth RGB 10 Hz, frame {frame_id}")
        error = np.clip(np.abs(delta) * args.error_scale, 0, 255).astype(np.uint8)
        error_labeled = label(error, f"Absolute error x{args.error_scale:g}")
        comparisons.append(np.concatenate([pred_labeled, target_labeled], axis=1))
        triptychs.append(np.concatenate([pred_labeled, target_labeled, error_labeled], axis=1))

    save_video(gt_video, ground_truth, args.fps)
    save_video(comparison_video, comparisons, args.fps)
    save_video(triptych_video, triptychs, args.fps)

    evaluated = per_frame[1:] if len(per_frame) > 1 else per_frame
    finite_psnr = [row["psnr_db"] for row in evaluated if row["psnr_db"] is not None]
    metrics = {
        "generated_video": str(args.generated_video.resolve()),
        "ground_truth_video": str(gt_video.resolve()),
        "frame_count": len(frame_ids),
        "fps": args.fps,
        "resolution": [args.width, args.height],
        "condition_frame_excluded_from_summary": len(per_frame) > 1,
        "summary_frames": len(evaluated),
        "mean_mse": float(np.mean([row["mse"] for row in evaluated])),
        "mean_mae": float(np.mean([row["mae"] for row in evaluated])),
        "mean_psnr_db": float(np.mean(finite_psnr)) if finite_psnr else None,
        "per_frame": per_frame,
    }
    metrics_path = args.output_dir / "real10hz_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Ground truth: {gt_video}")
    print(f"Side-by-side: {comparison_video}")
    print(f"Triptych: {triptych_video}")
    print(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    main()
