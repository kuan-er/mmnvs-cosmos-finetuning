#!/usr/bin/env python3
"""Train Gen3C LoRA with causal RGB anchors and per-frame LiDAR depth.

Every target frame must have real RGB, pose, calibration and dense LiDAR depth.
Only RGB frames selected at ``--rgb-hz`` enter the geometry condition; all RGB
frames remain supervision targets.  The former first-frame-depth and
pseudo-dense RGB training paths are intentionally unsupported.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.checkpoint import checkpoint
from torch.utils.tensorboard import SummaryWriter

from multimodal_nvs import PROJECT_ROOT
from multimodal_nvs.conditioning import (
    anchor_indices_for_length,
    build_rgb_lidar_conditioning,
    frame_anchor_assignments,
)
from multimodal_nvs.conditioning.rgb_lidar import sensor_stride

sys.path.insert(0, str(PROJECT_ROOT / "GEN3C"))
from multimodal_nvs.inference.run_online_lidar_rgb_nvs import (
    GEN3C_CHUNK_FRAMES,
    load_rgb,
    load_depth,
    load_w2cs,
    resample_request,
    scaled_intrinsics,
)
from cosmos_predict1.diffusion.inference.inference_utils import (
    load_model_by_config, load_network_model, load_tokenizer_model,
)
from cosmos_predict1.diffusion.model.model_gen3c import DiffusionGen3CModel
from cosmos_predict1.diffusion.training.utils.peft.lora_config import get_fa_ca_qv_lora_config
from cosmos_predict1.diffusion.training.utils.peft.peft import add_lora_layers, setup_lora_requires_grad
from cosmos_predict1.diffusion.training.utils.layer_control.peft_control_config_parser import LayerControlConfigParser


def add_adapter(model, rank=8, scale=1.0):
    config = get_fa_ca_qv_lora_config(first_nblocks=len(model.net.blocks), rank=rank, scale=scale)
    parsed = LayerControlConfigParser(config).parse()
    add_lora_layers(model.model, parsed)
    count = setup_lora_requires_grad(model.model)
    if count == 0:
        raise RuntimeError("No trainable LoRA weights")
    model.cuda()
    return config, count


def adapter_state(model):
    return {n: p.detach().cpu().clone() for n, p in model.model.named_parameters() if p.requires_grad}


def save_adapter(path, model, optimizer, config, step, args, metrics):
    payload = dict(adapter=adapter_state(model), optimizer=optimizer.state_dict(),
                   lora_config=config, step=step, args=vars(args), metrics=metrics,
                   base_checkpoint=str(Path(args.checkpoint_dir).resolve() / "Gen3C-Cosmos-7B/model.pt"))
    # No base-model tensors are included, and the pretrained checkpoint is never overwritten.
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_adapter(model, path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = payload["lora_config"]
    add_lora_layers(model.model, LayerControlConfigParser(config).parse())
    parameters = dict(model.model.named_parameters())
    with torch.no_grad():
        for name, tensor in payload["adapter"].items():
            if name not in parameters or parameters[name].shape != tensor.shape:
                raise ValueError(f"Adapter shape/name mismatch: {name}")
            parameters[name].copy_(tensor)
    model.cuda()
    return payload


def checkpoint_forward(original, *args, **kwargs):
    if torch.is_grad_enabled():
        return checkpoint(original, *args, use_reentrant=False, **kwargs)
    return original(*args, **kwargs)


def discover_prepared_sequences(root: Path) -> list[Path]:
    """Return one prepared sequence or all prepared children below a root."""
    required = ("images", "poses", "depth", "calib")
    if all((root / name).is_dir() for name in required) and (root / "prepare_metadata.json").is_file():
        return [root]
    sequences = [
        path for path in sorted(root.iterdir())
        if path.is_dir()
        and all((path / name).is_dir() for name in required)
        and (path / "prepare_metadata.json").is_file()
    ]
    if not sequences:
        raise ValueError(f"No prepared sequence found under {root}")
    return sequences


def make_manifest(args):
    root = Path(args.sequence_dir)
    sequences = discover_prepared_sequences(root)
    source_frames = args.anchor_stride + 1 if args.online_trajectory else args.frames
    fixed_clip = args.fixed_clip_start_id is not None
    fixed_range_per_interval = fixed_clip and args.fixed_range_per_interval
    single_sequence_all_clips = getattr(args, "single_sequence_all_clips", False)
    if single_sequence_all_clips and fixed_clip:
        raise ValueError("--single-sequence-all-clips cannot be combined with a fixed clip")
    if fixed_clip:
        if len(sequences) != 1:
            raise ValueError("--fixed-clip-start-id/--fixed-clip-end-id require exactly one sequence")
        if fixed_range_per_interval and not args.online_trajectory:
            raise ValueError("--fixed-range-per-interval requires --online-trajectory")
        seq = sequences[0]
        images = sorted((seq / "images").glob("*.jpg"))
        poses = sorted((seq / "poses").glob("*.json"))
        image_by_id = {path.stem: path for path in images}
        pose_by_id = {path.stem: path for path in poses}
        start_id, end_id = args.fixed_clip_start_id, args.fixed_clip_end_id
        if start_id not in image_by_id or end_id not in image_by_id:
            raise ValueError("Fixed clip start/end must both be observed RGB anchor IDs")
        if start_id not in pose_by_id or end_id not in pose_by_id:
            raise ValueError("Fixed clip start/end must both exist on the pose timeline")
        if int(end_id) <= int(start_id):
            raise ValueError("Fixed clip end must follow its start")
        fixed_images = [path for path in images if int(start_id) <= int(path.stem) <= int(end_id)]
        fixed_poses = [path for path in poses if int(start_id) <= int(path.stem) <= int(end_id)]
        ids = [path.stem for path in fixed_images]
        pose_ids = [path.stem for path in fixed_poses]
        if fixed_range_per_interval and args.anchor_stride != 1:
            raise ValueError("--fixed-range-per-interval requires --anchor-stride 1")
        if not fixed_range_per_interval and len(ids) != source_frames:
            raise ValueError(
                f"Fixed clip has {len(ids)} RGB anchors, but --anchor-stride {args.anchor_stride} "
                f"requires {source_frames}"
            )
        if args.online_trajectory and len(pose_ids) > args.frames:
            raise ValueError(
                f"Fixed clip has {len(pose_ids)} poses, exceeding the {args.frames}-frame model request"
            )
        missing_pose = [frame_id for frame_id in ids if frame_id not in pose_by_id]
        if missing_pose:
            raise ValueError(f"RGB anchors missing matching poses: {missing_pose}")
        eligible = [seq]
    else:
        eligible = [
            seq for seq in sequences
            if len(list((seq / "images").glob("*.jpg"))) >= source_frames
        ]
    skipped = [seq.name for seq in sequences if seq not in eligible]
    if not eligible:
        raise ValueError(f"No sequence has at least {source_frames} real RGB frames")
    if single_sequence_all_clips and len(eligible) != 1:
        raise ValueError(
            f"--single-sequence-all-clips requires exactly one eligible sequence, got {len(eligible)}"
        )

    clips = []
    split_sequences = {}
    if fixed_range_per_interval:
        # Treat each adjacent 1 Hz RGB pair as an independent 121-frame model
        # request. Train and validation intentionally contain the same intervals
        # because this mode is for a strict memorization experiment.
        train_clips = []
        validation_clips = []
        for first, second in zip(ids[:-1], ids[1:]):
            interval_pose_ids = [
                frame_id for frame_id in pose_ids
                if int(first) <= int(frame_id) <= int(second)
            ]
            if len(interval_pose_ids) < 2:
                raise ValueError(f"No dense pose interval for RGB anchors {first} -> {second}")
            common = dict(
                ids=[first, second],
                pose_ids=interval_pose_ids,
                fixed_clip=True,
                per_rgb_interval=True,
            )
            train_clips.append(
                dict(split="train", name=f"train_interval_{first}_{second}", **common)
            )
            validation_clips.append(
                dict(split="validation", name=f"validation_interval_{first}_{second}", **common)
            )
        clips = train_clips + validation_clips
        split_sequences = {"train": [seq.name], "validation": [seq.name]}
        split_index = 0
    elif fixed_clip:
        # Deliberately duplicate the exact same clip for train and validation.
        # This mode measures pure memorization, not held-out generalization.
        common = dict(ids=ids, fixed_clip=True)
        if args.online_trajectory:
            common["pose_ids"] = pose_ids
        clips = [
            dict(split="train", name=f"train_fixed_{ids[0]}_{ids[-1]}", **common),
            dict(split="validation", name=f"validation_fixed_{ids[0]}_{ids[-1]}", **common),
        ]
        split_sequences = {"train": [seq.name], "validation": [seq.name]}
        split_index = 0
    elif len(eligible) == 1 and single_sequence_all_clips:
        # A short sequence cannot provide disjoint 121-frame train/validation
        # ranges. Train on every complete window and duplicate the windows under
        # validation names solely for in-training fit monitoring. This is not a
        # held-out generalization metric.
        seq = eligible[0]
        images = sorted((seq / "images").glob("*.jpg"))
        starts = list(range(0, len(images) - source_frames + 1, args.clip_stride))
        if not starts:
            raise ValueError(f"Insufficient real RGB: {len(images)} < {source_frames}")
        for start in starts:
            ids = [path.stem for path in images[start : start + source_frames]]
            common = dict(sequence=seq.name, ids=ids, overlapping_validation=True)
            clips.append(
                dict(split="train", name=f"train_{seq.name}_{ids[0]}_{ids[-1]}", **common)
            )
            clips.append(
                dict(
                    split="validation",
                    name=f"validation_{seq.name}_{ids[0]}_{ids[-1]}",
                    **common,
                )
            )
        split_sequences = {"train": [seq.name], "validation": [seq.name]}
        split_index = None
    elif len(eligible) == 1:
        # Preserve the original temporal split for single-sequence experiments.
        seq = eligible[0]
        images = sorted((seq / "images").glob("*.jpg"))
        cut = int(len(images) * (1.0 - args.validation_fraction))
        groups = {"train": images[:cut], "validation": images[cut:]}
        split_sequences = {"train": [seq.name], "validation": [seq.name]}
        for split, paths in groups.items():
            starts = list(range(0, len(paths) - source_frames + 1, args.clip_stride))
            if not starts:
                raise ValueError(f"Insufficient real RGB for {split}: {len(paths)} < {source_frames}")
            for start in starts:
                ids = [p.stem for p in paths[start:start + source_frames]]
                clips.append(dict(split=split, ids=ids, name=f"{split}_{ids[0]}_{ids[-1]}"))
        split_index = cut
    else:
        # Split whole sequences so no clip can cross a drive boundary and validation
        # cannot contain neighboring frames from a training drive.
        shuffled = eligible.copy()
        random.Random(args.seed).shuffle(shuffled)
        validation_count = max(1, int(round(len(shuffled) * args.validation_fraction)))
        validation_names = {seq.name for seq in shuffled[:validation_count]}
        split_sequences = {
            "train": sorted(seq.name for seq in eligible if seq.name not in validation_names),
            "validation": sorted(validation_names),
        }
        for seq in eligible:
            split = "validation" if seq.name in validation_names else "train"
            images = sorted((seq / "images").glob("*.jpg"))
            starts = list(range(0, len(images) - source_frames + 1, args.clip_stride))
            for start in starts:
                ids = [p.stem for p in images[start:start + source_frames]]
                clips.append(dict(split=split, sequence=seq.name, ids=ids,
                                  name=f"{split}_{seq.name}_{ids[0]}_{ids[-1]}"))
        split_index = None

    if args.max_validation_clips:
        validation = [clip for clip in clips if clip["split"] == "validation"]
        if len(validation) > args.max_validation_clips:
            kept_names = {
                clip["name"] for clip in random.Random(args.seed + 1701).sample(
                    validation, args.max_validation_clips
                )
            }
            clips = [
                clip for clip in clips
                if clip["split"] != "validation" or clip["name"] in kept_names
            ]

    for split in ("train", "validation"):
        if not any(clip["split"] == split for clip in clips):
            raise ValueError(f"No {split} clips were created")
    if len(eligible) == 1:
        prepared_sha256 = hashlib.sha256((eligible[0] / "prepare_metadata.json").read_bytes()).hexdigest()
        multi_sequence_metadata = {}
    else:
        prepared_sha256 = {
            seq.name: hashlib.sha256((seq / "prepare_metadata.json").read_bytes()).hexdigest()
            for seq in eligible
        }
        multi_sequence_metadata = dict(
            sequence_count=len(eligible), split_sequences=split_sequences,
            skipped_sequences=skipped, validation_fraction=args.validation_fraction,
        )
    raft_sha256 = None
    if args.online_trajectory and args.pseudo_rgb_method == "raft":
        raft_sha256 = hashlib.sha256(Path(args.raft_checkpoint).read_bytes()).hexdigest()
    return dict(clips=clips, height=args.height, width=args.width, frames=args.frames,
                fps=args.model_fps,
                rgb_count=sum(len(list((seq / "images").glob("*.jpg"))) for seq in eligible),
                split_index=split_index, prepared_sha256=prepared_sha256,
                online_trajectory=args.online_trajectory,
                anchor_stride=args.anchor_stride if args.online_trajectory else None,
                model_frames=args.frames,
                pseudo_rgb_method=args.pseudo_rgb_method if args.online_trajectory else None,
                raft_checkpoint_sha256=raft_sha256,
                max_validation_clips=args.max_validation_clips or None,
                single_sequence_all_clips=(
                    dict(
                        enabled=True,
                        sequence=eligible[0].name,
                        training_clips=sum(clip["split"] == "train" for clip in clips),
                        validation_clips=sum(clip["split"] == "validation" for clip in clips),
                        validation_policy=(
                            "overlapping copies of training windows; fit monitoring only, "
                            "not held-out generalization"
                        ),
                    )
                    if single_sequence_all_clips else None
                ),
                fixed_clip=(
                    dict(
                        start_id=args.fixed_clip_start_id,
                        end_id=args.fixed_clip_end_id,
                        rgb_anchors=len(ids),
                        pose_frames=(len(pose_ids) if args.online_trajectory else len(ids)),
                        per_rgb_interval=fixed_range_per_interval,
                        interval_clips=(len(ids) - 1 if fixed_range_per_interval else 1),
                        train_validation_overlap="intentional exact duplicate for memorization test",
                    )
                    if fixed_clip else None
                ),
                target_policy=(
                    "121-frame inference-matched trajectory: observed RGB is exact at selected "
                    f"timeline positions; missing positions use {args.pseudo_rgb_method} pseudo-RGB "
                    "solely to make a VAE target"
                    if args.online_trajectory else
                    "only observed real RGB; no interpolated, duplicated, or generated RGB targets"
                ),
                conditioning_contract=args.conditioning_contract,
                rgb_hz=args.rgb_hz,
                lidar_depth_max=args.lidar_depth_max,
                geometry_policy=(
                    f"causal {args.rgb_hz:g}Hz real-RGB anchor warps plus current-frame "
                    f"{args.model_fps:g}Hz metric LiDAR depth; identical train/inference builder"
                ),
                limitation=(
                    "VAE temporal compression prevents a per-pixel loss mask at individual observed positions; "
                    "pseudo-RGB participates in the latent target between observations"
                    if args.online_trajectory else
                    "all target RGB frames supervise the target, but only causal RGB anchors "
                    "and current-frame LiDAR depth enter the condition"
                ), **multi_sequence_metadata)


def interpolation_coordinates(
    observed_frames: int,
    output_frames: int,
    anchor_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if anchor_indices is None:
        anchor_indices = np.rint(np.linspace(0, output_frames - 1, observed_frames)).astype(np.int64)
    else:
        anchor_indices = np.asarray(anchor_indices, dtype=np.int64)
    if len(anchor_indices) != observed_frames:
        raise ValueError("anchor_indices length does not match observed RGB")
    if anchor_indices[0] != 0 or anchor_indices[-1] != output_frames - 1:
        raise ValueError("The first and last observed RGB must bound the model timeline")
    if np.any(np.diff(anchor_indices) <= 0):
        raise ValueError("Observed RGB model indices must be strictly increasing")
    positions = np.arange(output_frames, dtype=np.int64)
    upper = np.searchsorted(anchor_indices, positions, side="left")
    upper = np.clip(upper, 1, observed_frames - 1)
    lower = upper - 1
    denominator = anchor_indices[upper] - anchor_indices[lower]
    alpha = (positions - anchor_indices[lower]).astype(np.float32) / denominator
    return lower, upper, alpha


def interpolate_rgb_timeline(
    observed: np.ndarray,
    output_frames: int,
    anchor_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Linearly fill a dense RGB timeline, preserving every observed endpoint exactly."""
    lower, upper, alpha = interpolation_coordinates(len(observed), output_frames, anchor_indices)
    return ((1.0 - alpha[:, None, None, None]) * observed[lower]
            + alpha[:, None, None, None] * observed[upper]).astype(np.float32)


def load_raft(checkpoint: Path) -> torch.nn.Module:
    """Load torchvision RAFT from an explicit local checkpoint (never downloads)."""
    from torchvision.models.optical_flow import raft_large

    flow_model = raft_large(weights=None, progress=False)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    flow_model.load_state_dict(state, strict=True)
    return flow_model.eval().requires_grad_(False).cuda()


def backward_warp(image: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Sample ``image`` using target-to-source flow in pixel units."""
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


@torch.no_grad()
def interpolate_rgb_timeline_raft(
    observed: np.ndarray,
    output_frames: int,
    flow_model: torch.nn.Module,
    anchor_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Motion-compensated interpolation while retaining every real anchor exactly.

    The intermediate-flow approximation follows the bidirectional formulation
    used by Super SloMo.  RAFT estimates endpoint flow; no network download is
    attempted here.
    """
    if len(observed) < 2:
        return np.repeat(observed, output_frames, axis=0).astype(np.float32)
    device = next(flow_model.parameters()).device
    images = torch.from_numpy(observed).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
    first, second = images[:-1], images[1:]
    # torchvision RAFT expects RGB in [-1, 1] and dimensions divisible by eight.
    flow_01 = flow_model(first * 2.0 - 1.0, second * 2.0 - 1.0)[-1]
    flow_10 = flow_model(second * 2.0 - 1.0, first * 2.0 - 1.0)[-1]
    lower_indices, upper_indices, alphas = interpolation_coordinates(
        len(observed), output_frames, anchor_indices
    )
    output = torch.empty(
        output_frames, 3, observed.shape[1], observed.shape[2], device=device, dtype=torch.float32
    )
    for interval in range(len(observed) - 1):
        indices = np.flatnonzero((lower_indices == interval) & (upper_indices == interval + 1))
        # Shared endpoints are intentionally written twice with the same real image.
        t = torch.from_numpy(alphas[indices]).to(device).float().view(-1, 1, 1, 1)
        exact_first = t.flatten() == 0
        exact_second = t.flatten() == 1
        f01 = flow_01[interval : interval + 1].expand(len(indices), -1, -1, -1)
        f10 = flow_10[interval : interval + 1].expand(len(indices), -1, -1, -1)
        # Approximate target-to-endpoint flows from the two endpoint flows.
        flow_t0 = -(1.0 - t) * t * f01 + t.square() * f10
        flow_t1 = (1.0 - t).square() * f01 - t * (1.0 - t) * f10
        image0 = first[interval : interval + 1].expand(len(indices), -1, -1, -1)
        image1 = second[interval : interval + 1].expand(len(indices), -1, -1, -1)
        blended = (1.0 - t) * backward_warp(image0, flow_t0) + t * backward_warp(image1, flow_t1)
        if exact_first.any():
            blended[exact_first] = image0[exact_first]
        if exact_second.any():
            blended[exact_second] = image1[exact_second]
        output[torch.from_numpy(indices).to(device)] = blended.clamp_(0.0, 1.0)
    return output.permute(0, 2, 3, 1).cpu().numpy().astype(np.float32)


@torch.no_grad()
def prepare_latents(model, args, manifest, rank, world):
    root, out = Path(args.sequence_dir), Path(args.output_dir)
    cache_dir = out / "latents"
    cache_dir.mkdir(parents=True, exist_ok=True)
    assigned = manifest["clips"][rank::world]
    if all((cache_dir / (clip["name"] + ".pt")).exists() for clip in assigned):
        return
    flow_model = None
    if args.online_trajectory and args.pseudo_rgb_method == "raft":
        flow_model = load_raft(Path(args.raft_checkpoint))
    load_tokenizer_model(model, str(Path(args.checkpoint_dir) / "Cosmos-Tokenize1-CV8x8x8-720p"))
    # Both the chunk reshape and per-temporal-index normalization must change.
    vae = model.tokenizer.video_vae
    vae._pixel_chunk_duration = args.frames
    vae.register_mean_std(str(Path(args.checkpoint_dir) / "Cosmos-Tokenize1-CV8x8x8-720p"))
    model.cuda()
    for clip in manifest["clips"][rank::world]:
        path = cache_dir / (clip["name"] + ".pt")
        if path.exists():
            continue
        sequence_name = clip.get("sequence")
        seq = root if sequence_name is None or root.name == sequence_name else root / sequence_name
        ids = clip["ids"]
        observed_rgb = np.stack([load_rgb(seq / "images" / f"{fid}.jpg", args.height, args.width) for fid in ids])
        trajectory_ids = clip.get("pose_ids", ids)
        trajectory_w2cs = load_w2cs(
            [seq / "poses" / f"{fid}.json" for fid in trajectory_ids],
            "mapToCamera", "opencv", True, True,
        )
        # Prepared frames share the source image dimensions. Calibration may be
        # per-pose even when RGB is sparse, so use each pose calibration with the
        # first observed image only as the source-resolution reference.
        if clip.get("fixed_clip"):
            # Chunked inference reads the starting calibration once and repeats
            # it over the request. Mirror that behavior exactly here.
            start_K = scaled_intrinsics(
                seq / "calib" / f"{ids[0]}.txt",
                seq / "images" / f"{ids[0]}.jpg",
                args.height,
                args.width,
            )
            trajectory_Ks = np.repeat(start_K[None, ...], len(trajectory_ids), axis=0)
        else:
            trajectory_Ks = np.stack([
                scaled_intrinsics(
                    seq / "calib" / f"{fid}.txt",
                    seq / "images" / f"{ids[0]}.jpg",
                    args.height,
                    args.width,
                )
                for fid in trajectory_ids
            ])
        if args.online_trajectory:
            w2cs, Ks, trajectory_model_indices = resample_request(
                trajectory_w2cs, trajectory_Ks, output_frames=args.frames
            )
            trajectory_index = {frame_id: index for index, frame_id in enumerate(trajectory_ids)}
            observed_model_indices = trajectory_model_indices[
                np.asarray([trajectory_index[frame_id] for frame_id in ids], dtype=np.int64)
            ]
            if args.pseudo_rgb_method == "raft":
                rgb = interpolate_rgb_timeline_raft(
                    observed_rgb, args.frames, flow_model, observed_model_indices
                )
            else:
                rgb = interpolate_rgb_timeline(observed_rgb, args.frames, observed_model_indices)
            if not np.array_equal(rgb[observed_model_indices], observed_rgb):
                raise RuntimeError("Dense trajectory construction changed an observed RGB target")
        else:
            # In real-RGB mode every target has a matching observed pose, so no
            # temporal resampling is needed.
            rgb, w2cs, Ks = observed_rgb, trajectory_w2cs, trajectory_Ks
            observed_model_indices = np.arange(len(ids), dtype=np.int64)
        video = torch.from_numpy(rgb).permute(3, 0, 1, 2).unsqueeze(0).cuda() * 2 - 1
        camera = torch.from_numpy(w2cs).unsqueeze(0).cuda()
        intrinsics = torch.from_numpy(Ks).unsqueeze(0).cuda()
        if trajectory_ids != ids:
            raise RuntimeError(
                "Per-frame LiDAR conditioning requires one real RGB/depth target per pose; "
                "pseudo-dense --online-trajectory training is no longer supported"
            )
        all_depth_and_mask = [
            load_depth(
                seq / "depth" / f"{frame_id}_pred_depth.npy",
                args.height,
                args.width,
            )
            for frame_id in ids
        ]
        depths = np.stack([item[0] for item in all_depth_and_mask])
        depth_masks = np.stack([item[1] for item in all_depth_and_mask])
        rgb_stride = sensor_stride(args.model_fps, args.rgb_hz)
        anchor_indices = anchor_indices_for_length(len(ids), rgb_stride)
        anchor_for_frame = frame_anchor_assignments(len(ids), anchor_indices)
        warps, masks, conditioning_stats = build_rgb_lidar_conditioning(
            target_w2cs=w2cs,
            target_intrinsics=Ks,
            lidar_depths=depths,
            lidar_masks=depth_masks,
            anchor_images=rgb[anchor_indices],
            anchor_depths=depths[anchor_indices],
            anchor_masks=depth_masks[anchor_indices],
            anchor_w2cs=w2cs[anchor_indices],
            anchor_intrinsics=Ks[anchor_indices],
            anchor_for_frame=anchor_for_frame,
            max_depth=args.lidar_depth_max,
            device="cuda",
        )
        target = model.encode(video.to(torch.bfloat16))
        geometry = model.encode_warped_frames(warps, masks, torch.bfloat16)
        expected = (1, 16, (args.frames - 1) // 8 + 1, args.height // 8, args.width // 8)
        if tuple(target.shape) != expected or geometry.shape[1] != 64:
            raise RuntimeError(f"Invalid latent shape: {target.shape}, geometry {geometry.shape}")
        if not torch.isfinite(target).all() or not torch.isfinite(geometry).all():
            raise RuntimeError("Nonfinite encoded training data")
        cache_temporary = path.with_suffix('.tmp')
        torch.save(
            dict(
                target=target.cpu(),
                geometry=geometry.cpu(),
                ids=ids,
                pose_ids=trajectory_ids,
                observed_model_indices=torch.from_numpy(observed_model_indices).cpu(),
                split=clip["split"],
                conditioning_stats=conditioning_stats,
            ),
            cache_temporary,
        )
        cache_temporary.replace(path)
        print(
            f"cached {clip['name']} {tuple(target.shape)} "
            f"rgb_anchors={conditioning_stats['rgb_anchors']} "
            f"rgb_warp_coverage={conditioning_stats['rgb_warp_coverage']:.4f} "
            + (
                f"lidar_depth_coverage={conditioning_stats['lidar_depth_coverage']:.4f}"
                if conditioning_stats["lidar_depth_coverage"] is not None
                else "lidar_depth_coverage=none"
            ),
            flush=True,
        )
        del video, target, geometry, warps, masks
    del model.tokenizer
    model.tokenizer = None
    del flow_model
    torch.cuda.empty_cache()


def loss_on_clip(model, net, sample, args, sigma_value=None, noise_seed=None):
    x0 = sample["target"].cuda().float()
    geometry = sample["geometry"].cuda()
    batch = x0.shape[0]
    if sigma_value is None:
        sigma = torch.exp(torch.randn(() if batch == 1 else (batch,), device="cuda") * 1.2 - 1.2).clamp(0.002, 80)
    else:
        sigma = torch.as_tensor(sigma_value, device="cuda", dtype=torch.float32)
    sigma = sigma.expand(batch).reshape(batch, 1, 1, 1, 1)
    generator = None if noise_seed is None else torch.Generator(device="cuda").manual_seed(noise_seed)
    noise = torch.randn(x0.shape, device="cuda", generator=generator)
    xt = x0 + sigma * noise
    sd = model.sigma_data
    c_skip = sd ** 2 / (sigma ** 2 + sd ** 2)
    c_out = sigma * sd / (sigma ** 2 + sd ** 2).sqrt()
    c_in = 1 / (sigma ** 2 + sd ** 2).sqrt()
    net_input = xt * c_in
    # Match Video2World's separately preconditioned first-latent seed.
    net_input[:, :, :1] = x0[:, :, :1] / (sd ** 2 + 0.0001 ** 2) ** 0.5
    indicator = torch.zeros((batch, 1, x0.shape[2], 1, 1), device="cuda", dtype=torch.bfloat16)
    indicator[:, :, :1] = 1
    mask = indicator.expand(batch, 1, *x0.shape[2:])
    pred = net(x=net_input.to(torch.bfloat16), timesteps=(sigma.log() / 4).reshape(batch).to(torch.bfloat16),
        crossattn_emb=torch.zeros(batch, 512, 1024, device="cuda", dtype=torch.bfloat16),
        fps=torch.full((batch,), args.model_fps, device="cuda", dtype=torch.bfloat16),
        padding_mask=torch.zeros(batch, 1, args.height, args.width, device="cuda", dtype=torch.bfloat16),
        condition_video_indicator=indicator, condition_video_input_mask=mask, condition_video_pose=geometry)
    # Algebraically identical to EDM weighted x0 MSE; condition latent is excluded.
    target = (x0 - c_skip * xt) / c_out
    return (pred.float()[:, :, 1:] - target[:, :, 1:]).square().mean()


@torch.no_grad()
def validate(model, samples, args):
    model.net.eval()
    losses = []
    for i, sample in enumerate(samples):
        for j, sigma in enumerate((0.1, 0.5, 2.0)):
            losses.append(loss_on_clip(model, model.net, sample, args, sigma, 19000 + i * 10 + j).item())
    model.net.train()
    return sum(losses) / len(losses)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sequence-dir", required=True)
    p.add_argument("--checkpoint-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--frames", type=int, default=9)
    p.add_argument("--height", type=int, default=352)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--clip-stride", type=int, default=4)
    p.add_argument("--no-activation-checkpointing", action="store_true", help="Keep activations in GPU memory instead of recomputing them")
    p.add_argument("--samples-per-gpu", type=int, help="Total clip draws per GPU, including restored checkpoint history")
    p.add_argument("--batch-size", type=int, default=1, help="Independent clips per GPU and optimizer step")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--validate-every", type=int, default=20)
    p.add_argument("--cache-only", action="store_true")
    p.add_argument("--evaluate-adapter", help="Reload a saved adapter and reproduce held-out loss without training")
    p.add_argument("--resume-checkpoint", help="Continue optimizer and LoRA state from an adapter checkpoint")
    p.add_argument("--init-adapter", help="Initialize LoRA weights from an adapter but start a fresh optimizer and step counter")
    p.add_argument("--checkpoint-every", type=int, default=500, help="Save immutable interval adapter checkpoints")
    p.add_argument("--model-fps", type=float, default=None,
                   help="FPS conditioning sent to Gen3C (default: 1)")
    p.add_argument(
        "--rgb-hz",
        type=float,
        default=1.0,
        help="Real RGB conditioning frequency; every target frame still requires LiDAR depth",
    )
    p.add_argument(
        "--lidar-depth-max",
        type=float,
        default=80.0,
        help="Metric depth mapped to the top of the bounded LiDAR condition encoding",
    )
    p.add_argument("--max-validation-clips", type=int, default=0,
                   help="Deterministically cap expensive held-out clips; 0 validates every clip")
    p.add_argument("--validation-fraction", type=float, default=0.25,
                   help="Validation fraction; multi-sequence inputs are split by whole sequence")
    p.add_argument(
        "--single-sequence-all-clips",
        action="store_true",
        help=(
            "For one short prepared sequence, train on every complete sliding window and use "
            "overlapping copies only for fit-monitoring validation"
        ),
    )
    p.add_argument("--fixed-clip-start-id",
                   help="Use exactly one fixed train/validation window beginning at this RGB/pose ID")
    p.add_argument("--fixed-clip-end-id",
                   help=(
                       "End ID paired with --fixed-clip-start-id; train and validation duplicate "
                       "this clip, which must contain exactly --frames observed RGB images."
                   ))
    p.set_defaults(
        online_trajectory=False,
        anchor_stride=12,
        pseudo_rgb_method="linear",
        raft_checkpoint=None,
        fixed_range_per_interval=False,
    )
    args = p.parse_args()
    if args.samples_per_gpu is not None and args.samples_per_gpu < 1:
        p.error("--samples-per-gpu must be positive")
    if args.batch_size < 1:
        p.error("--batch-size must be positive")
    args.conditioning_contract = "rgb_anchor_plus_per_frame_lidar_v1"
    if args.model_fps is None:
        args.model_fps = 10.0 if args.online_trajectory else 1.0
    if args.frames < 9 or (args.frames - 1) % 8 or args.height % 16 or args.width % 16:
        p.error("frames must be 8k+1 >=9; spatial sizes must be divisible by 16")
    if args.model_fps <= 0:
        p.error("--model-fps must be positive")
    if args.lidar_depth_max <= 0:
        p.error("--lidar-depth-max must be positive")
    try:
        sensor_stride(args.model_fps, args.rgb_hz)
    except ValueError as error:
        p.error(str(error))
    if args.max_validation_clips < 0:
        p.error("--max-validation-clips must be non-negative")
    if not 0.0 < args.validation_fraction < 1.0:
        p.error("--validation-fraction must be between 0 and 1")
    if (args.fixed_clip_start_id is None) != (args.fixed_clip_end_id is None):
        p.error("--fixed-clip-start-id and --fixed-clip-end-id must be provided together")
    if args.fixed_clip_start_id is not None:
        if not args.fixed_clip_start_id.isdigit() or not args.fixed_clip_end_id.isdigit():
            p.error("fixed clip IDs must be numeric frame IDs")
    if args.resume_checkpoint and args.init_adapter:
        p.error("--resume-checkpoint and --init-adapter are mutually exclusive")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed + rank)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(out / "tensorboard")) if rank == 0 else None
    manifest = make_manifest(args)
    manifest_path = out / "dataset_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Output cache manifest mismatch; use a fresh output directory")
    if rank == 0:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    dist.barrier()
    model = load_model_by_config("GEN3C_Cosmos_7B", "cosmos_predict1/diffusion/config/config.py", DiffusionGen3CModel)
    prepare_latents(model, args, manifest, rank, world)
    dist.barrier()
    if args.cache_only:
        dist.destroy_process_group()
        return
    load_network_model(model, str(Path(args.checkpoint_dir) / "Gen3C-Cosmos-7B/model.pt"))
    if args.evaluate_adapter:
        payload = load_adapter(model, args.evaluate_adapter)
        validation = [torch.load(out / "latents" / (c["name"] + ".pt"), weights_only=True)
                      for c in manifest["clips"] if c["split"] == "validation"]
        result = validate(model, validation, args)
        expected = payload["metrics"]["validation_loss"]
        if abs(result - expected) > 1e-5:
            raise RuntimeError(f"Reload validation mismatch: {result} vs {expected}")
        if rank == 0:
            verification = dict(adapter=str(Path(args.evaluate_adapter).resolve()),
                saved_step=payload["step"], expected_validation_loss=expected,
                reloaded_validation_loss=result, absolute_difference=abs(result - expected), passed=True)
            (out / "adapter_reload_verification.json").write_text(json.dumps(verification, indent=2) + "\n")
            print(json.dumps(verification), flush=True)
        dist.barrier()
        dist.destroy_process_group()
        return
    resume_payload = None
    if args.resume_checkpoint:
        resume_payload = load_adapter(model, args.resume_checkpoint)
        config = resume_payload["lora_config"]
        count = setup_lora_requires_grad(model.model)
    elif args.init_adapter:
        init_payload = load_adapter(model, args.init_adapter)
        config = init_payload["lora_config"]
        count = setup_lora_requires_grad(model.model)
    else:
        config, count = add_adapter(model, args.rank)
    if not args.no_activation_checkpointing:
        for block in model.net.blocks.values():
            block.forward = functools.partial(checkpoint_forward, block.forward)
    trainable = [p for p in model.model.parameters() if p.requires_grad]
    frozen_probe = next(p for p in model.net.parameters() if not p.requires_grad).detach().flatten()[:1024].clone()
    net = DistributedDataParallel(model.net, device_ids=[local_rank], broadcast_buffers=False, find_unused_parameters=True)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    if resume_payload is not None:
        optimizer.load_state_dict(resume_payload["optimizer"])
    samples = {s: [torch.load(out / "latents" / (c["name"] + ".pt"), weights_only=True)
                    for c in manifest["clips"] if c["split"] == s] for s in ("train", "validation")}
    torch.manual_seed(args.seed + rank)
    baseline = validate(model, samples["validation"], args)
    start_step = int(resume_payload["step"]) if resume_payload is not None else 0
    samples_seen = int(resume_payload["metrics"].get("samples_seen_per_gpu",
        start_step * int(resume_payload["args"].get("batch_size", 1)))) if resume_payload else 0
    if resume_payload and resume_payload["metrics"].get("world_size", world) != world:
        raise ValueError("Resume with a different world size needs a new sample budget")
    if args.samples_per_gpu is not None:
        if samples_seen > args.samples_per_gpu:
            raise ValueError("Checkpoint already exceeds the requested sample budget")
        args.steps = start_step + math.ceil((args.samples_per_gpu - samples_seen) / args.batch_size)
    metrics_path = out / "training_metrics.json"
    prior_history = []
    if resume_payload is not None and metrics_path.is_file():
        loaded_history = json.loads(metrics_path.read_text())
        # The text log may contain steps newer than the latest durable
        # checkpoint. Keep only metrics whose model/optimizer state is restored.
        prior_history = [row for row in loaded_history if int(row["step"]) <= start_step]
    prior_validation = [
        float(row["validation_loss"])
        for row in prior_history
        if "validation_loss" in row
    ]
    checkpoint_validation = (
        float(resume_payload["metrics"].get("validation_loss", baseline))
        if resume_payload is not None else baseline
    )
    best = min([baseline, checkpoint_validation, *prior_validation])
    if prior_history and int(prior_history[-1]["step"]) == start_step:
        history = prior_history
        history[-1] = dict(
            history[-1], resumed=True, resume_validation_loss=baseline
        )
    else:
        history = prior_history + [
            dict(step=start_step, validation_loss=baseline, resumed=resume_payload is not None)
        ]
    if rank == 0:
        print(json.dumps(dict(baseline_validation=baseline, trainable_parameters=count,
             training_clips=len(samples["train"]), validation_clips=len(samples["validation"]), world_size=world,
             resume_step=start_step, target_optimizer_step=args.steps, samples_seen_per_gpu=samples_seen,
             target_samples_per_gpu=args.samples_per_gpu, batch_size_per_gpu=args.batch_size)), flush=True)
        writer.add_scalar("validation/loss", baseline, start_step)
        writer.add_scalar("system/trainable_parameters", count, start_step)
    model.net.train()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    for step in range(start_step + 1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        effective_batch = args.batch_size if args.samples_per_gpu is None else min(args.batch_size, args.samples_per_gpu - samples_seen)
        selected = [samples["train"][random.randrange(len(samples["train"]))] for _ in range(effective_batch)]
        sample = selected[0] if effective_batch == 1 else {
            key: torch.cat([clip[key] for clip in selected], dim=0) for key in ("target", "geometry")}
        loss = loss_on_clip(model, net, sample, args)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss at step {step}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        if step == 1 and grad_norm.item() == 0:
            raise RuntimeError("Zero LoRA gradient")
        optimizer.step()
        samples_seen += effective_batch
        mean_loss = loss.detach().clone()
        dist.all_reduce(mean_loss)
        mean_loss /= world
        row = dict(step=step, train_loss=mean_loss.item(), grad_norm=grad_norm.item(),
                   elapsed_seconds=time.perf_counter() - started,
                   batch_size_per_gpu=effective_batch, global_batch_size=effective_batch * world,
                   world_size=world, samples_seen_per_gpu=samples_seen, samples_seen_global=samples_seen * world,
                   activation_checkpointing=not args.no_activation_checkpointing,
                   peak_gpu_memory_bytes=torch.cuda.max_memory_allocated())
        if step % args.validate_every == 0 or step % args.checkpoint_every == 0 or step == args.steps:
            dist.barrier()
            value = validate(model, samples["validation"], args)
            row["validation_loss"] = value
            if value < best:
                best = value
                if rank == 0:
                    save_adapter(out / "adapter_best.pt", model, optimizer, config, step, args, row)
            if rank == 0:
                save_adapter(out / "adapter_last.pt", model, optimizer, config, step, args, row)
                if step % args.checkpoint_every == 0:
                    save_adapter(out / f"adapter_step_{step:05d}.pt", model, optimizer, config, step, args, row)
        history.append(row)
        if rank == 0:
            writer.add_scalar("training/loss", row["train_loss"], step)
            writer.add_scalar("training/grad_norm", row["grad_norm"], step)
            writer.add_scalar("training/learning_rate", optimizer.param_groups[0]["lr"], step)
            if "validation_loss" in row:
                writer.add_scalar("validation/loss", row["validation_loss"], step)
            print(json.dumps(row), flush=True)
            metrics_temporary = metrics_path.with_suffix('.tmp')
            metrics_temporary.write_text(json.dumps(history, indent=2) + "\n")
            metrics_temporary.replace(metrics_path)
    probe_after = next(p for p in model.net.parameters() if not p.requires_grad).detach().flatten()[:1024]
    if not torch.equal(frozen_probe, probe_after):
        raise RuntimeError("Frozen base weights changed")
    if rank == 0:
        state = adapter_state(model)
        changed = sum(v.float().square().sum().item() for k, v in state.items() if ".net.1." in k)
        if changed == 0:
            raise RuntimeError("Adapter up-projection weights did not change")
        summary = dict(completed_steps=args.steps, samples_seen_per_gpu=samples_seen,
            samples_seen_global=samples_seen * world, target_samples_per_gpu=args.samples_per_gpu,
            baseline_validation_loss=baseline,
            best_validation_loss=best, final_validation_loss=history[-1]["validation_loss"],
            trainable_parameters=count, base_probe_unchanged=True, adapter_up_squared_norm=changed,
            training_seconds=time.perf_counter() - started, max_gpu_memory_bytes=torch.cuda.max_memory_allocated(),
            limitation=manifest["limitation"])
        (out / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        writer.add_scalar("system/max_gpu_memory_gib", summary["max_gpu_memory_bytes"] / 1024 ** 3, args.steps)
        writer.add_hparams(
            {"rank": args.rank, "lr": args.lr, "frames": args.frames, "height": args.height, "width": args.width},
            {"hparam/best_validation_loss": best, "hparam/final_validation_loss": history[-1]["validation_loss"]},
        )
        writer.close()
        print(json.dumps(summary), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
