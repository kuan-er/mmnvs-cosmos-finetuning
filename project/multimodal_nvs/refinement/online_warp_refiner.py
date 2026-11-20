#!/usr/bin/env python3
"""Geometry-first online RGB synthesis primitives.

The module keeps one real RGB anchor and two recent generated frames, warps
their texture to the current camera using measured depth and poses, and calls
a replaceable single-frame refiner only for uncertain pixels. It is independent
from the existing GEN3C runner so the validated 121-frame pipeline is unchanged.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np
import torch


@dataclass
class HistoryFrame:
    frame_id: str
    sequence_index: int
    image: np.ndarray
    depth: np.ndarray
    depth_mask: np.ndarray
    confidence: np.ndarray
    w2c: np.ndarray
    intrinsics: np.ndarray
    is_real_anchor: bool


@dataclass
class WarpedFrame:
    image: np.ndarray
    depth: np.ndarray
    confidence: np.ndarray
    valid_mask: np.ndarray
    source_frame_id: str
    source_is_real_anchor: bool
    age_frames: int


@dataclass
class RefinerCondition:
    frame_id: str
    fused_rgb: np.ndarray
    fused_depth: np.ndarray
    confidence: np.ndarray
    refinement_mask: np.ndarray
    current_depth: np.ndarray
    current_depth_mask: np.ndarray
    warped_frames: list[WarpedFrame]


class SingleFrameRefiner(Protocol):
    def refine(self, condition: RefinerCondition) -> np.ndarray:
        """Return an RGB uint8 candidate with the same size as fused_rgb."""


class PassthroughRefiner:
    def refine(self, condition: RefinerCondition) -> np.ndarray:
        return condition.fused_rgb.copy()


class OpenCVInpaintRefiner:
    """Deterministic integration baseline; not a learned diffusion model."""

    def __init__(self, radius: float = 3.0):
        self.radius = float(radius)

    def refine(self, condition: RefinerCondition) -> np.ndarray:
        mask = (condition.refinement_mask.astype(np.uint8) * 255)
        if not np.any(mask) or not np.any(~condition.refinement_mask):
            return condition.fused_rgb.copy()
        bgr = cv2.cvtColor(condition.fused_rgb, cv2.COLOR_RGB2BGR)
        result = cv2.inpaint(bgr, mask, self.radius, cv2.INPAINT_TELEA)
        return cv2.cvtColor(result, cv2.COLOR_BGR2RGB)


class DiffusersInpaintRefiner:
    """Optional generic single-image diffusion baseline.

    A task-specific depth-conditioned plugin is preferred for final quality.
    This implementation deliberately composites only uncertain pixels later in
    OnlineWarpRenderer, so a generic inpainting model cannot alter reliable warp
    pixels recursively.
    """

    def __init__(
        self,
        model_path: str,
        device: str,
        prompt: str,
        negative_prompt: str | None,
        steps: int,
        guidance_scale: float,
        seed: int,
        dtype: str,
    ):
        from diffusers import AutoPipelineForInpainting

        if not model_path:
            raise ValueError("--refiner-model is required for --refiner diffusers")
        torch_dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[dtype]
        self.pipeline = AutoPipelineForInpainting.from_pretrained(model_path, torch_dtype=torch_dtype)
        self.pipeline.to(device)
        self.device = device
        self.prompt = prompt
        self.negative_prompt = negative_prompt
        self.steps = int(steps)
        self.guidance_scale = float(guidance_scale)
        self.generator = torch.Generator(device=device).manual_seed(seed)

    def refine(self, condition: RefinerCondition) -> np.ndarray:
        from PIL import Image

        mask = (condition.refinement_mask.astype(np.uint8) * 255)
        result = self.pipeline(
            prompt=self.prompt,
            negative_prompt=self.negative_prompt,
            image=Image.fromarray(condition.fused_rgb),
            mask_image=Image.fromarray(mask),
            num_inference_steps=self.steps,
            guidance_scale=self.guidance_scale,
            generator=self.generator,
            height=condition.fused_rgb.shape[0],
            width=condition.fused_rgb.shape[1],
        ).images[0]
        return np.asarray(result.convert("RGB"), dtype=np.uint8)


def load_refiner_plugin(spec: str, args: object) -> SingleFrameRefiner:
    """Load ``module:factory``; factory receives parsed CLI args."""

    if ":" not in spec:
        raise ValueError("--refiner-plugin must use module:factory syntax")
    module_name, factory_name = spec.split(":", 1)
    factory = getattr(importlib.import_module(module_name), factory_name)
    refiner = factory(args)
    if not hasattr(refiner, "refine"):
        raise TypeError("Refiner plugin must provide refine(RefinerCondition)")
    return refiner


class TorchForwardWarper:
    """Depth-aware forward splatting with target-view z-buffering."""

    def __init__(
        self,
        device: str = "cuda:0",
        depth_abs_tolerance: float = 0.5,
        depth_rel_tolerance: float = 0.1,
        z_buffer_tolerance: float = 1e-3,
        depth_consistency_mode: str = "behind",
    ):
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {device}")
        self.device = torch.device(device)
        self.depth_abs_tolerance = float(depth_abs_tolerance)
        self.depth_rel_tolerance = float(depth_rel_tolerance)
        self.z_buffer_tolerance = float(z_buffer_tolerance)
        if depth_consistency_mode not in ("off", "behind", "symmetric"):
            raise ValueError(f"Unsupported depth consistency mode: {depth_consistency_mode}")
        self.depth_consistency_mode = depth_consistency_mode
        self._pixel_grids: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}

    def _pixel_grid(self, height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
        key = (height, width, str(self.device))
        if key not in self._pixel_grids:
            rows, columns = torch.meshgrid(
                torch.arange(height, device=self.device, dtype=torch.float32),
                torch.arange(width, device=self.device, dtype=torch.float32),
                indexing="ij",
            )
            self._pixel_grids[key] = columns.reshape(-1), rows.reshape(-1)
        return self._pixel_grids[key]

    @torch.inference_mode()
    def warp(
        self,
        source: HistoryFrame,
        target_w2c: np.ndarray,
        target_intrinsics: np.ndarray,
        target_depth: np.ndarray,
        target_depth_mask: np.ndarray,
        target_sequence_index: int,
    ) -> WarpedFrame:
        height, width = target_depth.shape
        if source.image.shape[:2] != (height, width) or source.depth.shape != (height, width):
            raise ValueError("Source RGB/depth and target depth must share the output resolution")

        source_depth = torch.as_tensor(source.depth, device=self.device, dtype=torch.float32).reshape(-1)
        source_mask = torch.as_tensor(source.depth_mask, device=self.device, dtype=torch.bool).reshape(-1)
        source_confidence = torch.as_tensor(source.confidence, device=self.device, dtype=torch.float32).reshape(-1)
        columns, rows = self._pixel_grid(height, width)

        source_K = torch.as_tensor(source.intrinsics, device=self.device, dtype=torch.float32)
        x = (columns - source_K[0, 2]) / source_K[0, 0] * source_depth
        y = (rows - source_K[1, 2]) / source_K[1, 1] * source_depth
        points_source = torch.stack((x, y, source_depth, torch.ones_like(source_depth)), dim=0)

        source_to_target = torch.as_tensor(
            np.asarray(target_w2c, dtype=np.float32) @ np.linalg.inv(source.w2c).astype(np.float32),
            device=self.device,
        )
        points_target = source_to_target @ points_source
        target_z = points_target[2]
        target_K = torch.as_tensor(target_intrinsics, device=self.device, dtype=torch.float32)
        target_u = target_K[0, 0] * points_target[0] / target_z + target_K[0, 2]
        target_v = target_K[1, 1] * points_target[1] / target_z + target_K[1, 2]
        valid = (
            source_mask
            & torch.isfinite(source_depth)
            & torch.isfinite(target_z)
            & (source_depth > 0.0)
            & (target_z > 1e-4)
            & (target_u > -1.0)
            & (target_u < width)
            & (target_v > -1.0)
            & (target_v < height)
            & (source_confidence > 0.0)
        )
        source_indices = torch.nonzero(valid, as_tuple=False).squeeze(1)
        if source_indices.numel() == 0:
            return self._empty_result(height, width, source, target_sequence_index)

        projected_u = target_u[source_indices]
        projected_v = target_v[source_indices]
        lower_x = torch.floor(projected_u).to(torch.int64)
        lower_y = torch.floor(projected_v).to(torch.int64)
        fraction_x = projected_u - lower_x
        fraction_y = projected_v - lower_y
        neighbor_x = torch.stack((lower_x, lower_x + 1, lower_x, lower_x + 1), dim=1).reshape(-1)
        neighbor_y = torch.stack((lower_y, lower_y, lower_y + 1, lower_y + 1), dim=1).reshape(-1)
        splat_weight = torch.stack(
            (
                (1.0 - fraction_x) * (1.0 - fraction_y),
                fraction_x * (1.0 - fraction_y),
                (1.0 - fraction_x) * fraction_y,
                fraction_x * fraction_y,
            ),
            dim=1,
        ).reshape(-1)
        source_indices = source_indices[:, None].expand(-1, 4).reshape(-1)
        projected_z = target_z[source_indices]
        inside = (
            (neighbor_x >= 0)
            & (neighbor_x < width)
            & (neighbor_y >= 0)
            & (neighbor_y < height)
            & (splat_weight > 1e-6)
        )
        source_indices = source_indices[inside]
        projected_z = projected_z[inside]
        splat_weight = splat_weight[inside]
        target_indices = neighbor_y[inside] * width + neighbor_x[inside]
        current_depth = torch.as_tensor(target_depth, device=self.device, dtype=torch.float32).reshape(-1)
        current_mask = torch.as_tensor(target_depth_mask, device=self.device, dtype=torch.bool).reshape(-1)
        observed = current_mask[target_indices] & torch.isfinite(current_depth[target_indices]) & (
            current_depth[target_indices] > 0.0
        )
        tolerance = self.depth_abs_tolerance + self.depth_rel_tolerance * current_depth[target_indices].clamp_min(0.0)
        if self.depth_consistency_mode == "off":
            depth_consistent = torch.ones_like(observed)
        elif self.depth_consistency_mode == "behind":
            depth_consistent = (~observed) | (projected_z <= current_depth[target_indices] + tolerance)
        else:
            depth_consistent = (~observed) | ((projected_z - current_depth[target_indices]).abs() <= tolerance)
        source_indices = source_indices[depth_consistent]
        target_indices = target_indices[depth_consistent]
        projected_z = projected_z[depth_consistent]
        splat_weight = splat_weight[depth_consistent]
        if source_indices.numel() == 0:
            return self._empty_result(height, width, source, target_sequence_index)

        z_buffer = torch.full((height * width,), torch.inf, device=self.device, dtype=torch.float32)
        z_buffer.scatter_reduce_(0, target_indices, projected_z, reduce="amin", include_self=True)
        front = projected_z <= z_buffer[target_indices] + self.z_buffer_tolerance
        source_indices = source_indices[front]
        target_indices = target_indices[front]
        projected_z = projected_z[front]
        splat_weight = splat_weight[front]

        colors = torch.as_tensor(source.image, device=self.device, dtype=torch.float32).reshape(-1, 3)
        point_confidence = source_confidence[source_indices].clamp(0.0, 1.0) * splat_weight
        accumulated_color = torch.zeros((height * width, 3), device=self.device, dtype=torch.float32)
        accumulated_weight = torch.zeros((height * width,), device=self.device, dtype=torch.float32)
        accumulated_color.index_add_(0, target_indices, colors[source_indices] * point_confidence[:, None])
        accumulated_weight.index_add_(0, target_indices, point_confidence)
        output = accumulated_color / accumulated_weight.clamp_min(1e-6)[:, None]

        output_confidence = accumulated_weight.clamp(0.0, 1.0)
        output_depth = z_buffer
        output_depth[~torch.isfinite(output_depth)] = 0.0
        valid_output = accumulated_weight > 0.0
        return WarpedFrame(
            image=output.reshape(height, width, 3).clamp(0, 255).byte().cpu().numpy(),
            depth=output_depth.reshape(height, width).cpu().numpy(),
            confidence=output_confidence.reshape(height, width).cpu().numpy(),
            valid_mask=valid_output.reshape(height, width).cpu().numpy(),
            source_frame_id=source.frame_id,
            source_is_real_anchor=source.is_real_anchor,
            age_frames=max(0, target_sequence_index - source.sequence_index),
        )

    @staticmethod
    def _empty_result(
        height: int,
        width: int,
        source: HistoryFrame,
        target_sequence_index: int,
    ) -> WarpedFrame:
        return WarpedFrame(
            image=np.zeros((height, width, 3), dtype=np.uint8),
            depth=np.zeros((height, width), dtype=np.float32),
            confidence=np.zeros((height, width), dtype=np.float32),
            valid_mask=np.zeros((height, width), dtype=bool),
            source_frame_id=source.frame_id,
            source_is_real_anchor=source.is_real_anchor,
            age_frames=max(0, target_sequence_index - source.sequence_index),
        )


class OnlineWarpRenderer:
    """Stateful online API: one real anchor plus recent generated histories."""

    def __init__(
        self,
        warper: TorchForwardWarper,
        refiner: SingleFrameRefiner,
        generated_history_count: int = 2,
        recency_decay: float = 0.12,
        anchor_weight: float = 1.5,
        generated_weight: float = 1.0,
        refine_below_confidence: float = 0.35,
        refined_pixel_history_confidence: float = 0.1,
        generated_history_decay: float = 0.85,
        mask_dilation: int = 3,
    ):
        self.warper = warper
        self.refiner = refiner
        self.generated_history_count = int(generated_history_count)
        self.recency_decay = float(recency_decay)
        self.anchor_weight = float(anchor_weight)
        self.generated_weight = float(generated_weight)
        self.refine_below_confidence = float(refine_below_confidence)
        self.refined_pixel_history_confidence = float(refined_pixel_history_confidence)
        self.generated_history_decay = float(generated_history_decay)
        self.mask_dilation = int(mask_dilation)
        self.anchor: HistoryFrame | None = None
        self.generated_history: list[HistoryFrame] = []

    def reset(self) -> None:
        self.anchor = None
        self.generated_history.clear()

    def step(
        self,
        frame_id: str,
        sequence_index: int,
        depth: np.ndarray,
        depth_mask: np.ndarray,
        depth_confidence: np.ndarray,
        w2c: np.ndarray,
        intrinsics: np.ndarray,
        real_rgb: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray | list[WarpedFrame]]]:
        if real_rgb is not None:
            image = np.asarray(real_rgb, dtype=np.uint8)
            self.anchor = HistoryFrame(
                frame_id=frame_id,
                sequence_index=sequence_index,
                image=image.copy(),
                depth=depth.copy(),
                depth_mask=depth_mask.copy(),
                confidence=depth_confidence.copy(),
                w2c=w2c.copy(),
                intrinsics=intrinsics.copy(),
                is_real_anchor=True,
            )
            self.generated_history.clear()
            ones = np.ones(depth.shape, dtype=np.float32)
            return image, {
                "fused_rgb": image.copy(),
                "confidence": ones,
                "refinement_mask": np.zeros(depth.shape, dtype=bool),
                "warped_frames": [],
            }

        if self.anchor is None:
            raise RuntimeError("The online renderer must receive a real RGB anchor before generated frames")
        histories = [self.anchor, *self.generated_history[-self.generated_history_count :]]
        warped_frames = [
            self.warper.warp(history, w2c, intrinsics, depth, depth_mask, sequence_index)
            for history in histories
        ]
        fused_rgb, fused_depth, fused_confidence = self._fuse(warped_frames)
        refinement_mask = fused_confidence < self.refine_below_confidence
        holes = fused_confidence == 0.0
        if self.mask_dilation > 0 and np.any(holes):
            kernel_size = 2 * self.mask_dilation + 1
            kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
            refinement_mask |= cv2.dilate(holes.astype(np.uint8), kernel) > 0

        condition = RefinerCondition(
            frame_id=frame_id,
            fused_rgb=fused_rgb,
            fused_depth=fused_depth,
            confidence=fused_confidence,
            refinement_mask=refinement_mask,
            current_depth=depth,
            current_depth_mask=depth_mask,
            warped_frames=warped_frames,
        )
        candidate = np.asarray(self.refiner.refine(condition), dtype=np.uint8)
        if candidate.shape != fused_rgb.shape:
            raise ValueError(f"Refiner returned {candidate.shape}, expected {fused_rgb.shape}")
        alpha = np.clip(
            (self.refine_below_confidence - fused_confidence) / max(self.refine_below_confidence, 1e-6),
            0.0,
            1.0,
        )
        alpha[refinement_mask & (fused_confidence == 0.0)] = 1.0
        output = (
            fused_rgb.astype(np.float32) * (1.0 - alpha[..., None])
            + candidate.astype(np.float32) * alpha[..., None]
        ).clip(0, 255).astype(np.uint8)

        history_confidence = np.where(
            refinement_mask,
            self.refined_pixel_history_confidence,
            fused_confidence * self.generated_history_decay,
        ).astype(np.float32)
        generated = HistoryFrame(
            frame_id=frame_id,
            sequence_index=sequence_index,
            image=output.copy(),
            depth=depth.copy(),
            depth_mask=depth_mask.copy(),
            confidence=(history_confidence * depth_confidence).clip(0.0, 1.0),
            w2c=w2c.copy(),
            intrinsics=intrinsics.copy(),
            is_real_anchor=False,
        )
        self.generated_history.append(generated)
        self.generated_history = self.generated_history[-self.generated_history_count :]
        return output, {
            "fused_rgb": fused_rgb,
            "fused_depth": fused_depth,
            "confidence": fused_confidence,
            "refinement_mask": refinement_mask,
            "warped_frames": warped_frames,
        }

    def _fuse(self, warped_frames: list[WarpedFrame]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not warped_frames:
            raise ValueError("At least one warped history frame is required")
        height, width = warped_frames[0].valid_mask.shape
        color_sum = np.zeros((height, width, 3), dtype=np.float32)
        depth_sum = np.zeros((height, width), dtype=np.float32)
        weight_sum = np.zeros((height, width), dtype=np.float32)
        strongest_confidence = np.zeros((height, width), dtype=np.float32)
        for warped in warped_frames:
            recency = float(np.exp(-self.recency_decay * warped.age_frames))
            source_weight = self.anchor_weight if warped.source_is_real_anchor else self.generated_weight
            weight = warped.confidence * warped.valid_mask * recency * source_weight
            color_sum += warped.image.astype(np.float32) * weight[..., None]
            depth_sum += warped.depth * weight
            weight_sum += weight
            strongest_confidence = np.maximum(strongest_confidence, np.clip(weight, 0.0, 1.0))
        fused_rgb = (color_sum / np.maximum(weight_sum[..., None], 1e-6)).clip(0, 255).astype(np.uint8)
        fused_depth = depth_sum / np.maximum(weight_sum, 1e-6)
        fused_depth[weight_sum == 0.0] = 0.0
        return fused_rgb, fused_depth.astype(np.float32), strongest_confidence
