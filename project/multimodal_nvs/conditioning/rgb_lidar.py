"""Build matched 1 Hz RGB + 10 Hz LiDAR conditioning for Gen3C.

Gen3C exposes two geometry-buffer slots.  The first slot contains a real RGB
anchor forward-warped with its matching LiDAR depth.  The second contains a
deterministic three-channel encoding of the current LiDAR depth.  Consequently
new geometry remains observable even after a large camera rotation moves the
latest RGB point cloud out of view.

The functions in this module are deliberately shared by training and inference
so that changing the sensor-conditioning contract changes both paths together.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch


def sensor_stride(fps: float, rgb_hz: float) -> int:
    """Return an integer pose-frame stride for a requested RGB frequency."""
    if fps <= 0 or rgb_hz <= 0 or rgb_hz > fps:
        raise ValueError(f"Require 0 < rgb_hz <= fps, got rgb_hz={rgb_hz}, fps={fps}")
    ratio = float(fps) / float(rgb_hz)
    stride = int(round(ratio))
    if not math.isclose(ratio, stride, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(
            f"fps/rgb_hz must be an integer so anchors land on sensor frames; got {ratio}"
        )
    return stride


def anchor_indices_for_length(frame_count: int, stride: int) -> np.ndarray:
    """Select causal RGB anchors, always starting at the request's first frame."""
    if frame_count < 1 or stride < 1:
        raise ValueError("frame_count and stride must be positive")
    return np.arange(0, frame_count, stride, dtype=np.int64)


def frame_anchor_assignments(frame_count: int, anchor_indices: np.ndarray) -> np.ndarray:
    """Map every frame to the latest (causal) real-RGB anchor."""
    anchors = np.asarray(anchor_indices, dtype=np.int64)
    if anchors.ndim != 1 or not len(anchors) or anchors[0] != 0:
        raise ValueError("anchor_indices must be one-dimensional and start at frame zero")
    if np.any(np.diff(anchors) <= 0) or anchors[-1] >= frame_count:
        raise ValueError("anchor_indices must be strictly increasing and inside the timeline")
    positions = np.arange(frame_count, dtype=np.int64)
    return np.searchsorted(anchors, positions, side="right") - 1


def _as_float32(name: str, value: np.ndarray, expected_first: int) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape[0] != expected_first:
        raise ValueError(f"{name} has {array.shape[0]} entries; expected {expected_first}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def encode_metric_depth(
    depths: np.ndarray,
    masks: np.ndarray,
    max_depth: float,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode metric depth as three bounded channels plus an explicit valid mask.

    The channels retain linear, logarithmic and inverse-depth order.  Values are
    mapped to the image range [-1, 1] expected by Gen3C's geometry VAE.
    """
    if max_depth <= 0:
        raise ValueError("max_depth must be positive")
    depth = torch.from_numpy(np.asarray(depths, dtype=np.float32)).to(device)
    mask = torch.from_numpy(np.asarray(masks, dtype=np.float32)).to(device) > 0.5
    if depth.ndim != 3 or mask.shape != depth.shape:
        raise ValueError(f"Expected depth/mask [F,H,W], got {depth.shape} and {mask.shape}")
    depth = torch.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0).clamp_(0.0, max_depth)
    linear = depth / max_depth
    logarithmic = torch.log1p(depth) / math.log1p(max_depth)
    inverse = 1.0 - linear
    cue = torch.stack((linear, logarithmic, inverse), dim=1).mul_(2.0).sub_(1.0)
    cue = torch.where(mask[:, None], cue, torch.full_like(cue, -1.0))
    # Gen3C geometry layout: B,F,N,C,H,W and B,F,N,1,H,W.
    return cue[None, :, None], mask.to(torch.float32)[None, :, None, None]


@torch.no_grad()
def build_rgb_lidar_conditioning(
    *,
    target_w2cs: np.ndarray,
    target_intrinsics: np.ndarray,
    lidar_depths: np.ndarray,
    lidar_masks: np.ndarray,
    anchor_images: np.ndarray,
    anchor_depths: np.ndarray,
    anchor_masks: np.ndarray,
    anchor_w2cs: np.ndarray,
    anchor_intrinsics: np.ndarray,
    anchor_for_frame: np.ndarray,
    max_depth: float,
    device: torch.device | str = "cuda",
    filter_points_threshold: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Create the two Gen3C geometry buffers used by both train and inference.

    Buffer 0 is the latest real RGB anchor warped to every target pose.  Buffer
    1 is the target frame's actual LiDAR depth encoding.  No non-anchor target
    RGB is read while constructing the condition.
    """
    from cosmos_predict1.diffusion.inference.cache_3d import Cache3D_Buffer

    target_w2cs = np.asarray(target_w2cs, dtype=np.float32)
    frame_count = int(target_w2cs.shape[0])
    target_intrinsics = _as_float32("target_intrinsics", target_intrinsics, frame_count)
    lidar_depths = _as_float32("lidar_depths", lidar_depths, frame_count)
    lidar_masks = _as_float32("lidar_masks", lidar_masks, frame_count)
    if target_w2cs.shape != (frame_count, 4, 4):
        raise ValueError(f"target_w2cs must be [F,4,4], got {target_w2cs.shape}")
    if target_intrinsics.shape != (frame_count, 3, 3):
        raise ValueError(f"target_intrinsics must be [F,3,3], got {target_intrinsics.shape}")
    if lidar_depths.ndim != 3 or lidar_masks.shape != lidar_depths.shape:
        raise ValueError(
            f"lidar_depths/lidar_masks must match [F,H,W], got {lidar_depths.shape} "
            f"and {lidar_masks.shape}"
        )

    anchor_images = np.asarray(anchor_images, dtype=np.float32)
    anchor_count = int(anchor_images.shape[0])
    anchor_depths = _as_float32("anchor_depths", anchor_depths, anchor_count)
    anchor_masks = _as_float32("anchor_masks", anchor_masks, anchor_count)
    anchor_w2cs = _as_float32("anchor_w2cs", anchor_w2cs, anchor_count)
    anchor_intrinsics = _as_float32("anchor_intrinsics", anchor_intrinsics, anchor_count)
    if anchor_images.ndim != 4 or anchor_images.shape[-1] != 3:
        raise ValueError(f"anchor_images must be [A,H,W,3], got {anchor_images.shape}")
    if anchor_w2cs.shape != (anchor_count, 4, 4):
        raise ValueError(f"anchor_w2cs must be [A,4,4], got {anchor_w2cs.shape}")
    if anchor_intrinsics.shape != (anchor_count, 3, 3):
        raise ValueError(f"anchor_intrinsics must be [A,3,3], got {anchor_intrinsics.shape}")
    if anchor_masks.shape != anchor_depths.shape:
        raise ValueError("anchor_depths and anchor_masks must have identical shapes")
    if anchor_depths.shape[1:] != lidar_depths.shape[1:]:
        raise ValueError("Anchor and target depths must use the same spatial resolution")
    if anchor_images.shape[1:3] != lidar_depths.shape[1:]:
        raise ValueError("RGB anchors and LiDAR depth must use the same spatial resolution")

    assignments = np.asarray(anchor_for_frame, dtype=np.int64)
    if assignments.shape != (frame_count,):
        raise ValueError(f"anchor_for_frame must be [F], got {assignments.shape}")
    if assignments.min(initial=0) < 0 or assignments.max(initial=0) >= anchor_count:
        raise ValueError("anchor_for_frame contains an invalid anchor index")
    if np.any(np.diff(assignments) < 0):
        raise ValueError("anchor_for_frame must be causal and non-decreasing")

    target_w2c_t = torch.from_numpy(target_w2cs).to(device)
    target_k_t = torch.from_numpy(target_intrinsics).to(device)
    rgb_warp_groups: list[torch.Tensor] = []
    rgb_mask_groups: list[torch.Tensor] = []
    covered_frames = 0
    for anchor_index in range(anchor_count):
        positions = np.flatnonzero(assignments == anchor_index)
        if not len(positions):
            continue
        if positions[-1] - positions[0] + 1 != len(positions):
            raise ValueError("Frames assigned to each RGB anchor must be contiguous")
        image = torch.from_numpy(anchor_images[anchor_index]).permute(2, 0, 1)[None].to(device)
        image = image.mul(2.0).sub(1.0)
        depth = torch.from_numpy(anchor_depths[anchor_index])[None, None].to(device)
        mask = torch.from_numpy(anchor_masks[anchor_index])[None, None].to(device)
        source_w2c = torch.from_numpy(anchor_w2cs[anchor_index])[None].to(device)
        source_k = torch.from_numpy(anchor_intrinsics[anchor_index])[None].to(device)
        cache = Cache3D_Buffer(
            frame_buffer_max=2,
            generator=torch.Generator(device=device).manual_seed(0),
            noise_aug_strength=0.0,
            input_image=image,
            input_depth=depth,
            input_mask=mask,
            input_w2c=source_w2c,
            input_intrinsics=source_k,
            filter_points_threshold=filter_points_threshold,
            foreground_masking=False,
            device=str(device),
        )
        first, last = int(positions[0]), int(positions[-1]) + 1
        warped, warped_mask = cache.render_cache(
            target_w2c_t[None, first:last], target_k_t[None, first:last]
        )
        rgb_warp_groups.append(warped)
        rgb_mask_groups.append(warped_mask)
        covered_frames += last - first
        del cache, image, depth, mask, source_w2c, source_k, warped, warped_mask

    if covered_frames != frame_count:
        raise RuntimeError(f"RGB anchor assignments covered {covered_frames}/{frame_count} frames")
    rgb_warps = torch.cat(rgb_warp_groups, dim=1)
    rgb_masks = torch.cat(rgb_mask_groups, dim=1)
    depth_cues, depth_masks = encode_metric_depth(lidar_depths, lidar_masks, max_depth, device)
    images = torch.cat((rgb_warps, depth_cues), dim=2)
    masks = torch.cat((rgb_masks, depth_masks), dim=2)
    stats = {
        "frames": frame_count,
        "rgb_anchors": anchor_count,
        "rgb_warp_coverage": float(rgb_masks.float().mean().item()),
        "lidar_depth_coverage": float(depth_masks.float().mean().item()),
        "combined_coverage": float(masks.float().mean().item()),
        "lidar_depth_max": float(max_depth),
        "buffer_order": ["real_rgb_anchor_warp", "current_lidar_metric_depth"],
    }
    return images, masks, stats
