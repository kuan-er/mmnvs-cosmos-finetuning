#!/usr/bin/env python3
"""Build observed-RGB and RAFT references for one validation clip.

The dataset has no measured 10 Hz RGB.  This script writes the 1 Hz anchor
video, a 10 Hz hold-last visualization aligned to every pose ID, and an
optional side-by-side comparison with the generated validation video.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F


def numeric_key(path: Path) -> tuple[int, str]:
    try:
        return int(path.stem), path.stem
    except ValueError:
        return 2**63 - 1, path.stem


def load_frame(path: Path, width: int, height: int) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[:2] != (height, width):
        rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    return rgb


def label(frame: np.ndarray, text: str) -> np.ndarray:
    output = frame.copy()
    cv2.rectangle(output, (0, 0), (output.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(
        output,
        text,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return output


def read_video(path: Path, width: int, height: int) -> list[np.ndarray]:
    reader = imageio.get_reader(path)
    frames = []
    try:
        for frame in reader:
            frame = np.asarray(frame)[..., :3].astype(np.uint8)
            if frame.shape[:2] != (height, width):
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            frames.append(frame)
    finally:
        reader.close()
    return frames


def backward_warp(image: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    batch, _, height, width = image.shape
    yy, xx = torch.meshgrid(
        torch.arange(height, device=image.device, dtype=image.dtype),
        torch.arange(width, device=image.device, dtype=image.dtype),
        indexing="ij",
    )
    base = torch.stack((xx, yy), dim=-1).unsqueeze(0).expand(batch, -1, -1, -1)
    sample = base + flow.permute(0, 2, 3, 1)
    sample[..., 0] = 2.0 * sample[..., 0] / max(width - 1, 1) - 1.0
    sample[..., 1] = 2.0 * sample[..., 1] / max(height - 1, 1) - 1.0
    return F.grid_sample(image, sample, mode="bilinear", padding_mode="border", align_corners=True)


@torch.inference_mode()
def raft_interpolate_timeline(
    anchors: list[tuple[str, np.ndarray]],
    timeline_ids: list[str],
    checkpoint: Path,
    requested_device: str,
    batch_size: int,
) -> tuple[list[np.ndarray], str]:
    from torchvision.models.optical_flow import raft_large

    if requested_device == "auto":
        requested_device = "cuda" if torch.cuda.is_available() else "cpu"
    if requested_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--raft-device cuda was requested, but CUDA is unavailable")
        # torch.device("cuda") has index=None, which torch.cuda.set_device()
        # rejects. Resolve it to the process-visible current GPU explicitly.
        device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device.index)
    else:
        device = torch.device("cpu")
    model = raft_large(weights=None, progress=False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    model = model.eval().requires_grad_(False).to(device)

    images = torch.from_numpy(np.stack([frame for _, frame in anchors])).permute(0, 3, 1, 2)
    images = images.to(device=device, dtype=torch.float32) / 255.0
    flow_01_parts = []
    flow_10_parts = []
    for start in range(0, len(images) - 1, batch_size):
        end = min(start + batch_size, len(images) - 1)
        first = images[start:end] * 2.0 - 1.0
        second = images[start + 1 : end + 1] * 2.0 - 1.0
        flow_01_parts.append(model(first, second)[-1].cpu())
        flow_10_parts.append(model(second, first)[-1].cpu())
        print(f"RAFT flow pairs {start + 1}-{end}/{len(images) - 1}", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    # Warping is inexpensive and keeping it on CPU avoids retaining the RAFT model.
    images = images.cpu()
    flow_01 = torch.cat(flow_01_parts)
    flow_10 = torch.cat(flow_10_parts)
    timeline_index = {frame_id: index for index, frame_id in enumerate(timeline_ids)}
    output: list[np.ndarray] = []
    for interval in range(len(anchors) - 1):
        start_id, end_id = anchors[interval][0], anchors[interval + 1][0]
        start, end = timeline_index[start_id], timeline_index[end_id]
        count = end - start + 1
        t = torch.linspace(0.0, 1.0, count, dtype=torch.float32).view(-1, 1, 1, 1)
        image0 = images[interval : interval + 1].expand(count, -1, -1, -1)
        image1 = images[interval + 1 : interval + 2].expand(count, -1, -1, -1)
        f01 = flow_01[interval : interval + 1].expand(count, -1, -1, -1)
        f10 = flow_10[interval : interval + 1].expand(count, -1, -1, -1)
        flow_t0 = -(1.0 - t) * t * f01 + t.square() * f10
        flow_t1 = (1.0 - t).square() * f01 - t * (1.0 - t) * f10
        blended = (1.0 - t) * backward_warp(image0, flow_t0) + t * backward_warp(image1, flow_t1)
        blended[0] = image0[0]
        blended[-1] = image1[-1]
        frames = (
            blended.clamp(0.0, 1.0).permute(0, 2, 3, 1).mul(255.0).round().byte().numpy()
        )
        if output:
            frames = frames[1:]
        output.extend(list(frames))
    if len(output) != len(timeline_ids):
        raise RuntimeError(f"RAFT output/timeline mismatch: {len(output)} vs {len(timeline_ids)}")
    return output, str(device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--generated-video", type=Path)
    parser.add_argument("--start-id", default="000037")
    parser.add_argument("--end-id", default="000139")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=352)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--raft-checkpoint", type=Path)
    parser.add_argument(
        "--existing-raft-video", type=Path,
        help="Reuse an already generated RAFT interpolation video to make the direct RAFT/observed comparison",
    )
    parser.add_argument("--raft-device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--raft-batch-size", type=int, default=5)
    args = parser.parse_args()

    pose_paths = sorted((args.sequence_dir / "poses").glob("*.json"), key=numeric_key)
    pose_ids = [path.stem for path in pose_paths]
    pose_index = {frame_id: index for index, frame_id in enumerate(pose_ids)}
    if args.start_id not in pose_index or args.end_id not in pose_index:
        raise ValueError("Start/end ID is absent from the pose timeline")
    start, end = pose_index[args.start_id], pose_index[args.end_id]
    if end < start:
        raise ValueError("End ID precedes start ID")
    timeline_ids = pose_ids[start : end + 1]

    image_paths = {
        path.stem: path
        for path in sorted((args.sequence_dir / "images").glob("*.jpg"), key=numeric_key)
        if path.stem in pose_index and start <= pose_index[path.stem] <= end
    }
    if args.start_id not in image_paths:
        raise FileNotFoundError(f"No starting RGB anchor for {args.start_id}")

    anchors = [(frame_id, load_frame(path, args.width, args.height)) for frame_id, path in image_paths.items()]
    anchor_by_id = dict(anchors)
    held_frames = []
    held_sources = []
    current = None
    current_id = None
    for frame_id in timeline_ids:
        if frame_id in anchor_by_id:
            current = anchor_by_id[frame_id]
            current_id = frame_id
        if current is None:
            raise RuntimeError(f"No RGB available at or before pose {frame_id}")
        held_frames.append(current.copy())
        held_sources.append(current_id)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sequence_name = args.sequence_dir.name
    clip_prefix = f"{sequence_name}_{args.start_id}_{args.end_id}"
    anchor_video = args.output_dir / f"{clip_prefix}_observed_rgb_1hz.mp4"
    held_video = args.output_dir / f"{clip_prefix}_observed_rgb_hold_10hz.mp4"
    imageio.mimsave(anchor_video, [frame for _, frame in anchors], fps=1, quality=8, macro_block_size=1)
    imageio.mimsave(held_video, held_frames, fps=args.fps, quality=8, macro_block_size=1)

    comparison_video = None
    raft_video = None
    raft_vs_observed_video = None
    generated_vs_raft_video = None
    triptych_video = None
    raft_device = None
    generated_count = None
    generated = None
    if args.existing_raft_video is not None:
        if not args.existing_raft_video.is_file():
            raise FileNotFoundError(args.existing_raft_video)
        existing_raft = read_video(args.existing_raft_video, args.width, args.height)
        if len(existing_raft) != len(held_frames):
            raise ValueError(
                f"Existing RAFT/reference frame count mismatch: {len(existing_raft)} vs {len(held_frames)}"
            )
        raft_vs_observed = [
            np.concatenate(
                [
                    label(raft, "RAFT pseudo-interpolated (10 Hz)"),
                    label(hold, f"Observed RGB (hold: {source})"),
                ],
                axis=1,
            )
            for raft, hold, source in zip(existing_raft, held_frames, held_sources)
        ]
        raft_vs_observed_video = (
            args.output_dir / f"{clip_prefix}_raft_vs_observed_rgb_hold_10hz.mp4"
        )
        imageio.mimsave(
            raft_vs_observed_video, raft_vs_observed, fps=args.fps, quality=8, macro_block_size=1
        )
        raft_video = args.existing_raft_video
    if args.generated_video is not None and args.generated_video.is_file():
        generated = read_video(args.generated_video, args.width, args.height)
        generated_count = len(generated)
        if len(generated) != len(held_frames):
            raise ValueError(
                f"Generated/reference frame count mismatch: {len(generated)} vs {len(held_frames)}"
            )
        side_by_side = [
            np.concatenate(
                [
                    label(gen, "Generated (LoRA)"),
                    label(ref, f"Observed 1 Hz (hold: {source})"),
                ],
                axis=1,
            )
            for gen, ref, source in zip(generated, held_frames, held_sources)
        ]
        comparison_video = args.output_dir / f"{sequence_name}_generated_vs_observed_hold_10hz.mp4"
        imageio.mimsave(comparison_video, side_by_side, fps=args.fps, quality=8, macro_block_size=1)

    if args.raft_checkpoint is not None:
        if not args.raft_checkpoint.is_file():
            raise FileNotFoundError(args.raft_checkpoint)
        if args.raft_batch_size < 1:
            raise ValueError("--raft-batch-size must be positive")
        raft_frames, raft_device = raft_interpolate_timeline(
            anchors,
            timeline_ids,
            args.raft_checkpoint,
            args.raft_device,
            args.raft_batch_size,
        )
        raft_video = args.output_dir / f"{clip_prefix}_raft_interpolated_10hz.mp4"
        imageio.mimsave(raft_video, raft_frames, fps=args.fps, quality=8, macro_block_size=1)
        # This is the direct teacher/reference diagnostic: RAFT's pseudo-dense
        # RGB versus the latest actual camera observation on the identical pose
        # timeline.  The held side deliberately remains a hold-last signal; it
        # must not be interpreted as measured 10 Hz ground truth.
        raft_vs_observed = [
            np.concatenate(
                [
                    label(raft, "RAFT pseudo-interpolated (10 Hz)"),
                    label(hold, f"Observed RGB (hold: {source})"),
                ],
                axis=1,
            )
            for raft, hold, source in zip(raft_frames, held_frames, held_sources)
        ]
        raft_vs_observed_video = (
            args.output_dir / f"{clip_prefix}_raft_vs_observed_rgb_hold_10hz.mp4"
        )
        imageio.mimsave(
            raft_vs_observed_video, raft_vs_observed, fps=args.fps, quality=8, macro_block_size=1
        )
        if generated is not None:
            generated_vs_raft = [
                np.concatenate(
                    [label(gen, "Generated (LoRA)"), label(ref, "RAFT pseudo-label")],
                    axis=1,
                )
                for gen, ref in zip(generated, raft_frames)
            ]
            generated_vs_raft_video = (
                args.output_dir / f"{sequence_name}_generated_vs_raft_interpolated_10hz.mp4"
            )
            imageio.mimsave(
                generated_vs_raft_video, generated_vs_raft, fps=args.fps, quality=8, macro_block_size=1
            )
            triptych = [
                np.concatenate(
                    [
                        label(gen, "Generated (LoRA)"),
                        label(raft, "RAFT pseudo-label"),
                        label(hold, f"Observed hold: {source}"),
                    ],
                    axis=1,
                )
                for gen, raft, hold, source in zip(generated, raft_frames, held_frames, held_sources)
            ]
            triptych_video = args.output_dir / f"{sequence_name}_generated_vs_raft_vs_observed.mp4"
            imageio.mimsave(triptych_video, triptych, fps=args.fps, quality=8, macro_block_size=1)

    metadata = {
        "sequence": args.sequence_dir.name,
        "start_id": args.start_id,
        "end_id": args.end_id,
        "pose_timeline_frames": len(timeline_ids),
        "observed_rgb_frames": len(anchors),
        "observed_rgb_ids": [frame_id for frame_id, _ in anchors],
        "fps": args.fps,
        "width": args.width,
        "height": args.height,
        "reference_policy": "hold the latest measured ~1 Hz RGB at each ~10 Hz pose; no interpolated pixels",
        "warning": "The dataset has no measured 10 Hz RGB, so the hold video is not 10 Hz ground truth.",
        "generated_video": str(args.generated_video.resolve()) if args.generated_video else None,
        "generated_frames": generated_count,
        "anchor_video": str(anchor_video.resolve()),
        "hold_video": str(held_video.resolve()),
        "comparison_video": str(comparison_video.resolve()) if comparison_video else None,
        "raft_policy": (
            "bidirectional torchvision RAFT endpoint flow with Super-SloMo intermediate-flow approximation; "
            "real RGB endpoints preserved exactly"
            if raft_video else None
        ),
        "raft_warning": "RAFT output is a pseudo-label, not measured 10 Hz RGB." if raft_video else None,
        "raft_device": raft_device,
        "raft_video": str(raft_video.resolve()) if raft_video else None,
        "raft_vs_observed_video": (
            str(raft_vs_observed_video.resolve()) if raft_vs_observed_video else None
        ),
        "generated_vs_raft_video": (
            str(generated_vs_raft_video.resolve()) if generated_vs_raft_video else None
        ),
        "triptych_video": str(triptych_video.resolve()) if triptych_video else None,
    }
    metadata_path = args.output_dir / f"{sequence_name}_reference_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
