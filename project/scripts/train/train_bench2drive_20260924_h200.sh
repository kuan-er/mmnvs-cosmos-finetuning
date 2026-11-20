#!/usr/bin/env bash
# Prepare all usable 2026-09-24 Bench2Drive sequences and train one Gen3C LoRA
# on a single H200. Run from any directory; all paths are absolute by default.
#
# Default target: nine consecutive real ~1 Hz RGB anchors. This is a robust
# appearance/geometry domain-adaptation baseline; it is not supervised 10 Hz RGB.
#
# Examples:
#   bash scripts/train/train_bench2drive_20260924_h200.sh
#   STAGE=prepare bash scripts/train/train_bench2drive_20260924_h200.sh
#   STAGE=depth   bash scripts/train/train_bench2drive_20260924_h200.sh
#   STAGE=train   bash scripts/train/train_bench2drive_20260924_h200.sh
#   STEPS=10000 CUDA_VISIBLE_DEVICES=0 bash scripts/train/train_bench2drive_20260924_h200.sh

set -Eeuo pipefail

PROJECT_DIR="${PROJECT_DIR:-/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS}"
DATA_DIR="${DATA_DIR:-/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/datasets/Bench2Drive_Data_26_9_24}"
RAW_ROOT="${RAW_ROOT:-${DATA_DIR}/dataset}"
PREP_ROOT="${PREP_ROOT:-${PROJECT_DIR}/prepared/bench2drive_20260924_all}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/models}"
CALIBRATION_JSON="${CALIBRATION_JSON:-${PROJECT_DIR}/configs/calibration/bench2drive_20260812_calibration_trial.json}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/outputs/bench2drive_20260924_rgb1hz_lidar1hz_lora_r8}"
INIT_ADAPTER="${INIT_ADAPTER:-}"

STAGE="${STAGE:-all}"                 # all | prepare | depth | train
MIN_RGB_FRAMES="${MIN_RGB_FRAMES:-9}"
STEPS="${STEPS:-5000}"
VALIDATE_EVERY="${VALIDATE_EVERY:-500}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-500}"
VALIDATION_FRACTION="${VALIDATION_FRACTION:-0.20}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

export CUDA_VISIBLE_DEVICES
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export HF_HOME="${HF_HOME:-${PROJECT_DIR}/.hf_cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${PROJECT_DIR}/.cache}"

PYTHON="${PROJECT_DIR}/.pixi/envs/default/bin/python"
TORCHRUN="${PROJECT_DIR}/.pixi/envs/default/bin/torchrun"

case "${STAGE}" in
  all|prepare|depth|train) ;;
  *) echo "STAGE must be one of: all, prepare, depth, train" >&2; exit 2 ;;
esac

for required in \
  "${PYTHON}" \
  "${TORCHRUN}" \
  "${CALIBRATION_JSON}" \
  "${CHECKPOINT_DIR}/Gen3C-Cosmos-7B/model.pt" \
  "${CHECKPOINT_DIR}/Cosmos-Tokenize1-CV8x8x8-720p/encoder.jit"; do
  if [[ ! -e "${required}" ]]; then
    echo "Missing required path: ${required}" >&2
    exit 1
  fi
done
if [[ ! -d "${RAW_ROOT}" ]]; then
  echo "Missing raw dataset root: ${RAW_ROOT}" >&2
  exit 1
fi

cd "${PROJECT_DIR}"
mkdir -p "${PREP_ROOT}" "${OUTPUT_DIR}" "${HF_HOME}" "${XDG_CACHE_HOME}"

mapfile -t RAW_SEQUENCES < <(find "${RAW_ROOT}" -mindepth 1 -maxdepth 1 -type d -name 'sequence_*' | sort)
if (( ${#RAW_SEQUENCES[@]} == 0 )); then
  echo "No sequence_* directories found under ${RAW_ROOT}" >&2
  exit 1
fi

if [[ "${STAGE}" == all || "${STAGE}" == prepare ]]; then
  for raw_sequence in "${RAW_SEQUENCES[@]}"; do
    sequence_name="$(basename "${raw_sequence}")"
    rgb_count="$(find "${raw_sequence}/images" -maxdepth 1 -type f -name '*.npz' 2>/dev/null | wc -l)"
    if (( rgb_count < MIN_RGB_FRAMES )); then
      echo "[prepare] skip ${sequence_name}: only ${rgb_count} RGB frames"
      continue
    fi
    first_point="$(find "${raw_sequence}/points" -maxdepth 1 -type f -name '*.bin' -print -quit 2>/dev/null)"
    if [[ -z "${first_point}" ]]; then
      echo "[prepare] skip ${sequence_name}: no LiDAR points"
      continue
    fi
    first_pose="$(find "${raw_sequence}/poses" -maxdepth 1 -type f -name '*.npz' -print -quit 2>/dev/null)"
    if [[ -z "${first_pose}" ]]; then
      echo "[prepare] skip ${sequence_name}: no poses"
      continue
    fi
    prepared_sequence="${PREP_ROOT}/${sequence_name}"
    if [[ -f "${prepared_sequence}/prepare_metadata.json" ]]; then
      echo "[prepare] reuse ${prepared_sequence}"
      continue
    fi
    echo "[prepare] ${sequence_name} (${rgb_count} raw RGB frames)"
    "${PYTHON}" -m multimodal_nvs.data.prepare_bench2drive_sequence \
      --raw-sequence "${raw_sequence}" \
      --output-sequence "${prepared_sequence}" \
      --calibration-json "${CALIBRATION_JSON}"
  done
fi

mapfile -t PREP_SEQUENCES < <(find "${PREP_ROOT}" -mindepth 1 -maxdepth 1 -type d -name 'sequence_*' | sort)
if (( ${#PREP_SEQUENCES[@]} == 0 )); then
  echo "No prepared sequences found under ${PREP_ROOT}; run STAGE=prepare first" >&2
  exit 1
fi

if [[ "${STAGE}" == all || "${STAGE}" == depth ]]; then
  command -v nvidia-smi >/dev/null
  nvidia-smi -L
  for prepared_sequence in "${PREP_SEQUENCES[@]}"; do
    if [[ ! -f "${prepared_sequence}/prepare_metadata.json" ]]; then
      echo "[depth] skip incomplete directory ${prepared_sequence}"
      continue
    fi
    echo "[depth] $(basename "${prepared_sequence}")"
    "${PYTHON}" -m multimodal_nvs.data.prepare_lidar_depths \
      --sequence-dir "${prepared_sequence}" \
      --rank 0 --world-size 1
  done
fi

if [[ "${STAGE}" == all || "${STAGE}" == train ]]; then
  command -v nvidia-smi >/dev/null
  nvidia-smi -L

  missing_depth=0
  while IFS= read -r image_path; do
    depth_path="$(dirname "$(dirname "${image_path}")")/depth/$(basename "${image_path}" .jpg)_pred_depth.npy"
    if [[ ! -f "${depth_path}" ]]; then
      echo "Missing per-frame LiDAR depth: ${depth_path}" >&2
      missing_depth=1
      break
    fi
  done < <(find "${PREP_ROOT}" -path '*/images/*.jpg' -type f | sort)
  if (( missing_depth != 0 )); then
    echo "Run STAGE=depth before training" >&2
    exit 1
  fi

  TRAIN_ARGS=(
    --sequence-dir "${PREP_ROOT}"
    --checkpoint-dir "${CHECKPOINT_DIR}"
    --output-dir "${OUTPUT_DIR}"
    --frames 9
    --height 352
    --width 640
    --clip-stride 4
    --model-fps 1
    --rgb-hz 1
    --lidar-depth-max 80
    --steps "${STEPS}"
    --rank 8
    --lr 1e-4
    --seed 42
    --validate-every "${VALIDATE_EVERY}"
    --checkpoint-every "${CHECKPOINT_EVERY}"
    --validation-fraction "${VALIDATION_FRACTION}"
  )

  if [[ -f "${OUTPUT_DIR}/adapter_last.pt" ]]; then
    echo "[train] resume ${OUTPUT_DIR}/adapter_last.pt"
    TRAIN_ARGS+=(--resume-checkpoint "${OUTPUT_DIR}/adapter_last.pt")
  elif [[ -n "${INIT_ADAPTER}" && -f "${INIT_ADAPTER}" ]]; then
    echo "[train] initialize from ${INIT_ADAPTER}"
    TRAIN_ARGS+=(--init-adapter "${INIT_ADAPTER}")
  else
    echo "[train] initialize a fresh rank-8 LoRA"
  fi

  echo "[train] output: ${OUTPUT_DIR}"
  "${TORCHRUN}" --standalone --nproc_per_node=1 \
    --module multimodal_nvs.training.train_gen3c_lora \
    "${TRAIN_ARGS[@]}" 2>&1 | tee -a "${OUTPUT_DIR}/train.log"
fi
