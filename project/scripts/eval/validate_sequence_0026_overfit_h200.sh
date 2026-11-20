#!/usr/bin/env bash
# Validate sequence_0026 and emit observed/RAFT comparison videos.
# The default range (RGB anchors 000041..000142) is exactly the 10 one-second
# intervals used for training. Each interval runs as its own 121-frame request;
# only frames aligned to real LiDAR poses are retained for the final video.

set -Eeuo pipefail

PROJECT_DIR="${PROJECT_DIR:-/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/models}"
TRAIN_OUTPUT="${TRAIN_OUTPUT:-${PROJECT_DIR}/outputs/sequence_0026_000041_000142_per1s121_raft_overfit_from_base}"
SEQUENCE_NAME="sequence_0026"
START_SEGMENT="${START_SEGMENT:-3}"
MAX_SEGMENTS="${MAX_SEGMENTS:-10}"
NUM_STEPS="${NUM_STEPS:-20}"
HEIGHT="${HEIGHT:-352}"
WIDTH="${WIDTH:-640}"
GUIDANCE="${GUIDANCE:-0.0}"
REPLACE_REAL_ANCHORS="${REPLACE_REAL_ANCHORS:-0}"
MAKE_REFERENCES="${MAKE_REFERENCES:-1}"
RAFT_DEVICE="${RAFT_DEVICE:-cuda}"
REFERENCE_ONLY="${REFERENCE_ONLY:-0}"

# Python module entry points below are resolved from the repository root.
cd "${PROJECT_DIR}"

# Automatic reference alignment is defined for this default 102-frame window.
if [[ "${MAKE_REFERENCES}" == 1 && ( "${START_SEGMENT}" != 3 || "${MAX_SEGMENTS}" != 10 ) ]]; then
  echo "MAKE_REFERENCES=1 currently requires START_SEGMENT=3 and MAX_SEGMENTS=10" >&2
  exit 2
fi

if [[ -z "${LORA_CHECKPOINT:-}" ]]; then
  if [[ -f "${TRAIN_OUTPUT}/adapter_best.pt" ]]; then
    LORA_CHECKPOINT="${TRAIN_OUTPUT}/adapter_best.pt"
  elif [[ -f "${TRAIN_OUTPUT}/adapter_last.pt" ]]; then
    LORA_CHECKPOINT="${TRAIN_OUTPUT}/adapter_last.pt"
  else
    echo "No adapter_best.pt or adapter_last.pt found under ${TRAIN_OUTPUT}" >&2
    exit 1
  fi
fi

"${PROJECT_DIR}/.pixi/envs/default/bin/python" - "${LORA_CHECKPOINT}" <<'PY'
import sys
import torch

payload = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
args = payload.get("args", {})
expected = {
    "online_trajectory": True,
    "frames": 121,
    "anchor_stride": 1,
    "model_fps": 10.0,
    "pseudo_rgb_method": "raft",
    "fixed_clip_start_id": "000041",
    "fixed_clip_end_id": "000142",
    "fixed_range_per_interval": True,
}
bad = {key: (args.get(key), value) for key, value in expected.items() if args.get(key) != value}
if bad:
    raise SystemExit(f"Refusing to validate a non-exact-window checkpoint: {bad}")
print("Verified per-1s/121-frame checkpoint: sequence_0026 000041 -> 000142")
PY

checkpoint_name="$(basename "${LORA_CHECKPOINT}" .pt)"
train_name="$(basename "${TRAIN_OUTPUT}")"
EVAL_ROOT="${EVAL_ROOT:-${PROJECT_DIR}/outputs/bench2drive_20260924_video_eval}"
OUTPUT_DIR="${OUTPUT_DIR:-${EVAL_ROOT}/${train_name}_${SEQUENCE_NAME}_${checkpoint_name}_${NUM_STEPS}steps_from${START_SEGMENT}_${MAX_SEGMENTS}segments}"

export PROJECT_DIR CHECKPOINT_DIR TRAIN_OUTPUT SEQUENCE_NAME START_SEGMENT MAX_SEGMENTS
export NUM_STEPS HEIGHT WIDTH GUIDANCE REPLACE_REAL_ANCHORS LORA_CHECKPOINT OUTPUT_DIR
export RGB_INTERVALS_PER_REQUEST="${RGB_INTERVALS_PER_REQUEST:-1}"

if [[ "${REFERENCE_ONLY}" == 1 ]]; then
  if [[ ! -s "${OUTPUT_DIR}/online_10hz_rgb1hz.mp4" ]]; then
    echo "REFERENCE_ONLY=1 but generated video is missing: ${OUTPUT_DIR}/online_10hz_rgb1hz.mp4" >&2
    exit 1
  fi
  echo "[validate] REFERENCE_ONLY=1: reuse existing model video"
else
  bash "${PROJECT_DIR}/scripts/eval/validate_bench2drive_ckpt_video_h200.sh"
fi

if [[ "${MAKE_REFERENCES}" == 1 ]]; then
  RAFT_CHECKPOINT="${RAFT_CHECKPOINT:-${CHECKPOINT_DIR}/torchvision/raft_large_C_T_SKHT_V2-ff5fadd5.pth}"
  echo "[reference] observed RGB, hold-last, RAFT interpolation, and comparison videos"
  "${PROJECT_DIR}/.pixi/envs/default/bin/python" \
    -m multimodal_nvs.evaluation.make_validation_reference \
    --sequence-dir "${PROJECT_DIR}/prepared/bench2drive_20260924_all/${SEQUENCE_NAME}" \
    --output-dir "${OUTPUT_DIR}/reference" \
    --generated-video "${OUTPUT_DIR}/online_10hz_rgb1hz.mp4" \
    --start-id 000041 \
    --end-id 000142 \
    --width "${WIDTH}" \
    --height "${HEIGHT}" \
    --fps 10 \
    --raft-checkpoint "${RAFT_CHECKPOINT}" \
    --raft-device "${RAFT_DEVICE}" \
    --raft-batch-size 5
fi

echo "Validation video: ${OUTPUT_DIR}/online_10hz_rgb1hz.mp4"
if [[ "${MAKE_REFERENCES}" == 1 ]]; then
  echo "RAFT interpolation: ${OUTPUT_DIR}/reference/${SEQUENCE_NAME}_000041_000142_raft_interpolated_10hz.mp4"
  echo "Three-way comparison: ${OUTPUT_DIR}/reference/${SEQUENCE_NAME}_generated_vs_raft_vs_observed.mp4"
fi
