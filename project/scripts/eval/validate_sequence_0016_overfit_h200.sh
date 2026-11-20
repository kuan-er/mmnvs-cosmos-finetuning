#!/usr/bin/env bash
# Evaluate a moving window that is part of sequence_0016's overfit training split.
# Defaults to train-matched resolution and the conditional branch without CFG.

set -Eeuo pipefail

PROJECT_DIR="${PROJECT_DIR:-/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS}"

export PROJECT_DIR
export TRAIN_OUTPUT="${TRAIN_OUTPUT:-${PROJECT_DIR}/outputs/sequence_0016_online10hz_raft_overfit_from_base}"
export SEQUENCE_NAME="sequence_0016"
export START_SEGMENT="${START_SEGMENT:-3}"
export MAX_SEGMENTS="${MAX_SEGMENTS:-10}"
export RGB_INTERVALS_PER_REQUEST="${RGB_INTERVALS_PER_REQUEST:-12}"
export HEIGHT="${HEIGHT:-352}"
export WIDTH="${WIDTH:-640}"
export GUIDANCE="${GUIDANCE:-0.0}"
export NUM_STEPS="${NUM_STEPS:-20}"
# Keep generated anchors by default so the video measures the model itself.
export REPLACE_REAL_ANCHORS="${REPLACE_REAL_ANCHORS:-0}"

exec bash "${PROJECT_DIR}/scripts/eval/validate_bench2drive_ckpt_video_h200.sh"
