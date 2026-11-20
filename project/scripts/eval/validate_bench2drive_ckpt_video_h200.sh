#!/usr/bin/env bash
# Generate a short 10 Hz RGB video from one training sequence with the trained
# Bench2Drive LoRA. Intended to run on one H200 after training has completed.
#
# Examples:
#   bash scripts/eval/validate_bench2drive_ckpt_video_h200.sh
#   NUM_STEPS=20 MAX_SEGMENTS=10 bash scripts/eval/validate_bench2drive_ckpt_video_h200.sh
#   SEQUENCE_NAME=sequence_0016 MAX_SEGMENTS=0 bash scripts/eval/validate_bench2drive_ckpt_video_h200.sh
#   LORA_CHECKPOINT=/absolute/path/adapter_step_05000.pt bash scripts/eval/validate_bench2drive_ckpt_video_h200.sh

set -Eeuo pipefail

PROJECT_DIR="${PROJECT_DIR:-/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS}"
PREP_ROOT="${PREP_ROOT:-${PROJECT_DIR}/prepared/bench2drive_20260924_all}"
TRAIN_OUTPUT="${TRAIN_OUTPUT:-${PROJECT_DIR}/outputs/bench2drive_20260924_rgb1hz_lidar1hz_lora_r8}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/models}"
EVAL_ROOT="${EVAL_ROOT:-${PROJECT_DIR}/outputs/bench2drive_20260924_video_eval}"

SEQUENCE_NAME="${SEQUENCE_NAME:-}"
LORA_CHECKPOINT="${LORA_CHECKPOINT:-}"
NUM_STEPS="${NUM_STEPS:-5}"
HEIGHT="${HEIGHT:-704}"
WIDTH="${WIDTH:-1280}"
GUIDANCE="${GUIDANCE:-1.0}"
REPLACE_REAL_ANCHORS="${REPLACE_REAL_ANCHORS:-1}"
# sequence_0001 segments 0-6 are nearly stationary. Segment 8 starts a
# sustained-motion window (frames 000088-000190 for the default 10 segments).
START_SEGMENT="${START_SEGMENT:-8}"
MAX_SEGMENTS="${MAX_SEGMENTS:-10}"       # Set 0 to render the complete sequence.
RGB_INTERVALS_PER_REQUEST="${RGB_INTERVALS_PER_REQUEST:-12}"
SEED="${SEED:-1}"
REQUIRE_COMPLETE="${REQUIRE_COMPLETE:-1}"
DRY_RUN="${DRY_RUN:-0}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

export CUDA_VISIBLE_DEVICES
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
SHARED_HF_CACHE="${SHARED_HF_CACHE:-${PROJECT_DIR}/.hf_cache}"
export HF_HOME="${SHARED_HF_CACHE}"
export HF_HUB_CACHE="${SHARED_HF_CACHE}"
export HUGGINGFACE_HUB_CACHE="${SHARED_HF_CACHE}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DIFFUSERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${PROJECT_DIR}/.cache}"

PYTHON="${PROJECT_DIR}/.pixi/envs/default/bin/python"
TORCHRUN="${PROJECT_DIR}/.pixi/envs/default/bin/torchrun"
MANIFEST="${TRAIN_OUTPUT}/dataset_manifest.json"

for required in \
  "${PYTHON}" \
  "${TORCHRUN}" \
  "${MANIFEST}" \
  "${CHECKPOINT_DIR}/Gen3C-Cosmos-7B/model.pt" \
  "${CHECKPOINT_DIR}/Cosmos-Tokenize1-CV8x8x8-720p/decoder.jit"; do
  if [[ ! -e "${required}" ]]; then
    echo "Missing required path: ${required}" >&2
    exit 1
  fi
done

if [[ "${REQUIRE_COMPLETE}" == 1 && ! -f "${TRAIN_OUTPUT}/training_summary.json" ]]; then
  echo "Training has not completed: ${TRAIN_OUTPUT}/training_summary.json is absent." >&2
  echo "Wait for training to finish, or set REQUIRE_COMPLETE=0 to inspect an intermediate checkpoint." >&2
  exit 1
fi

if [[ -z "${SEQUENCE_NAME}" ]]; then
  SEQUENCE_NAME="$(${PYTHON} - "${MANIFEST}" <<'PY'
import json
import sys

manifest = json.load(open(sys.argv[1], encoding="utf-8"))
train = manifest.get("split_sequences", {}).get("train", [])
if not train:
    raise SystemExit("Manifest has no multi-sequence training split")
print(train[0])
PY
)"
fi

"${PYTHON}" - "${MANIFEST}" "${SEQUENCE_NAME}" <<'PY'
import json
import sys

manifest = json.load(open(sys.argv[1], encoding="utf-8"))
sequence = sys.argv[2]
train = manifest.get("split_sequences", {}).get("train", [])
single_sequence_manifest = manifest.get("split_index") is not None and not train
if not single_sequence_manifest and sequence not in train:
    raise SystemExit(f"{sequence} is not in the manifest training split")
scope = "single-sequence manifest" if single_sequence_manifest else "training split"
print(f"Selected training sequence: {sequence} ({scope})")
PY

SEQUENCE_DIR="${PREP_ROOT}/${SEQUENCE_NAME}"
for subdir in images poses depth calib; do
  if [[ ! -d "${SEQUENCE_DIR}/${subdir}" ]]; then
    echo "Missing prepared directory: ${SEQUENCE_DIR}/${subdir}" >&2
    exit 1
  fi
done

if [[ -z "${LORA_CHECKPOINT}" ]]; then
  if [[ -f "${TRAIN_OUTPUT}/adapter_best.pt" ]]; then
    LORA_CHECKPOINT="${TRAIN_OUTPUT}/adapter_best.pt"
  elif [[ -f "${TRAIN_OUTPUT}/adapter_last.pt" ]]; then
    LORA_CHECKPOINT="${TRAIN_OUTPUT}/adapter_last.pt"
  else
    echo "No adapter_best.pt or adapter_last.pt found under ${TRAIN_OUTPUT}" >&2
    exit 1
  fi
fi
if [[ ! -f "${LORA_CHECKPOINT}" ]]; then
  echo "Missing LoRA checkpoint: ${LORA_CHECKPOINT}" >&2
  exit 1
fi

checkpoint_name="$(basename "${LORA_CHECKPOINT}" .pt)"
train_name="$(basename "${TRAIN_OUTPUT}")"
segment_tag="from${START_SEGMENT}_${MAX_SEGMENTS}segments"
if [[ "${MAX_SEGMENTS}" == 0 ]]; then
  segment_tag="from${START_SEGMENT}_full"
fi
OUTPUT_DIR="${OUTPUT_DIR:-${EVAL_ROOT}/${train_name}_${SEQUENCE_NAME}_${checkpoint_name}_${NUM_STEPS}steps_${segment_tag}}"
mkdir -p "${OUTPUT_DIR}" "${HF_HOME}" "${XDG_CACHE_HOME}"

MOGE_MODEL_PATH="$(${PYTHON} - <<'PY'
from huggingface_hub import hf_hub_download

print(hf_hub_download("Ruicheng/moge-vitl", "model.pt", local_files_only=True))
PY
)"
if [[ ! -s "${MOGE_MODEL_PATH}" ]]; then
  echo "MoGe checkpoint is absent from the shared offline cache: ${MOGE_MODEL_PATH}" >&2
  exit 1
fi

RUN_ARGS=(
  --sequence-dir "${SEQUENCE_DIR}"
  --output-dir "${OUTPUT_DIR}"
  --height "${HEIGHT}"
  --width "${WIDTH}"
  --fps 10
  --rgb-hz 1
  --lidar-depth-max 80
  --rgb-intervals-per-request "${RGB_INTERVALS_PER_REQUEST}"
  --checkpoint_dir "${CHECKPOINT_DIR}"
  --lora-checkpoint "${LORA_CHECKPOINT}"
  --num_gpus 1
  --num_steps "${NUM_STEPS}"
  --guidance "${GUIDANCE}"
  --seed "${SEED}"
  --disable_prompt_encoder
  --offload_diffusion_transformer
  --offload_tokenizer
  --start-segment "${START_SEGMENT}"
  --resume
)
if [[ "${MAX_SEGMENTS}" != 0 ]]; then
  RUN_ARGS+=(--max-segments "${MAX_SEGMENTS}")
fi
if [[ "${REPLACE_REAL_ANCHORS}" == 0 ]]; then
  RUN_ARGS+=(--keep-generated-anchors)
fi
if [[ "${DRY_RUN}" == 1 ]]; then
  RUN_ARGS+=(--dry-run)
fi

echo "LoRA checkpoint: ${LORA_CHECKPOINT}"
echo "Offline MoGe checkpoint: ${MOGE_MODEL_PATH}"
echo "Prepared sequence: ${SEQUENCE_DIR}"
echo "Output directory: ${OUTPUT_DIR}"
echo "Denoising steps: ${NUM_STEPS}"
echo "Resolution: ${WIDTH}x${HEIGHT}; guidance: ${GUIDANCE}"
echo "Replace real RGB anchors: ${REPLACE_REAL_ANCHORS}"
echo "RGB intervals per 121-frame request: ${RGB_INTERVALS_PER_REQUEST}"
if [[ "${MAX_SEGMENTS}" == 0 ]]; then
  echo "Segments: complete sequence from ${START_SEGMENT}"
else
  echo "Segments: ${START_SEGMENT} .. $((START_SEGMENT + MAX_SEGMENTS - 1))"
fi

cd "${PROJECT_DIR}"
if [[ "${DRY_RUN}" != 1 ]]; then
  command -v nvidia-smi >/dev/null
  nvidia-smi -L
  "${TORCHRUN}" --standalone --nproc_per_node=1 \
    --module multimodal_nvs.inference.run_online_lidar_rgb_nvs \
    "${RUN_ARGS[@]}" 2>&1 | tee -a "${OUTPUT_DIR}/run.log"
else
  "${PYTHON}" -m multimodal_nvs.inference.run_online_lidar_rgb_nvs \
    "${RUN_ARGS[@]}" 2>&1 | tee -a "${OUTPUT_DIR}/run.log"
fi

VIDEO_PATH="${OUTPUT_DIR}/online_10hz_rgb1hz.mp4"
if [[ "${DRY_RUN}" != 1 ]]; then
  if [[ ! -s "${VIDEO_PATH}" ]]; then
    echo "Expected output video was not created: ${VIDEO_PATH}" >&2
    exit 1
  fi
  echo "Video completed: ${VIDEO_PATH}"
fi
