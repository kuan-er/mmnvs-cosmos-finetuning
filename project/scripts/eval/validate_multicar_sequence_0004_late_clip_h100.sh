#!/usr/bin/env bash
# Evaluate the latest 121-frame seq4 window with 1Hz RGB + 10Hz LiDAR conditions.
# This is an in-sample fit visualization, not a held-out generalization test.

set -Eeuo pipefail

PROJECT_DIR="${PROJECT_DIR:-/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS}"

export PROJECT_DIR
export PREP_ROOT="${PREP_ROOT:-${PROJECT_DIR}/prepared/multicar_20261020_real10hz}"
export TRAIN_OUTPUT="${TRAIN_OUTPUT:-${PROJECT_DIR}/outputs/multicar_20261020_sequence_0004_perframe_lidar_v1_lora_r128}"
export EVAL_ROOT="${EVAL_ROOT:-${PROJECT_DIR}/outputs/multicar_20261020_sequence_0004_perframe_lidar_v1_video_eval}"
export SPLIT="train"
export CLIP_NAME="train_sequence_0004_000026_000146"
export MIN_ENDPOINT_METERS="${MIN_ENDPOINT_METERS:-0.1}"
export NUM_STEPS="${NUM_STEPS:-20}"
export HEIGHT="${HEIGHT:-352}"
export WIDTH="${WIDTH:-640}"
export GUIDANCE="${GUIDANCE:-0.0}"
export SEED="${SEED:-1}"
export LIDAR_DEPTH_MAX="${LIDAR_DEPTH_MAX:-10}"
export REQUIRE_COMPLETE="${REQUIRE_COMPLETE:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

exec bash "${PROJECT_DIR}/scripts/eval/validate_multicar_20261020_motion_clip_h100.sh"
