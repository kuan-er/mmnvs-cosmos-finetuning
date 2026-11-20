#!/usr/bin/env bash
# Train Gen3C LoRA on seq4 with 1Hz real-RGB + 10Hz real-LiDAR conditioning.

set -Eeuo pipefail

PROJECT_DIR="${PROJECT_DIR:-/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS}"
DATA_ROOT="${DATA_ROOT:-/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/datasets/multi-car_scence_test}"
RAW_SEQUENCE="${RAW_SEQUENCE:-${DATA_ROOT}/recovered_sequences/sequence_0004}"
PREP_SEQUENCE="${PREP_SEQUENCE:-${PROJECT_DIR}/prepared/multicar_20261020_real10hz/sequence_0004}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/models}"
CALIBRATION_JSON="${CALIBRATION_JSON:-${PROJECT_DIR}/configs/calibration/multicar_20261020_calibration.json}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/outputs/multicar_20261020_sequence_0004_perframe_lidar_v1_lora_r128}"

cd "${PROJECT_DIR}"

STAGE="${STAGE:-all}"                 # all | prepare | depth | cache | train
FRAMES="${FRAMES:-121}"
HEIGHT="${HEIGHT:-352}"
WIDTH="${WIDTH:-640}"
CLIP_STRIDE="${CLIP_STRIDE:-4}"
STEPS="${STEPS:-5000}"
BATCH_SIZE="${BATCH_SIZE:-1}"
LORA_RANK="${LORA_RANK:-128}"
LR="${LR:-3e-5}"
VALIDATE_EVERY="${VALIDATE_EVERY:-100}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-500}"
MAX_VALIDATION_CLIPS="${MAX_VALIDATION_CLIPS:-2}"
RGB_HZ="${RGB_HZ:-1}"
LIDAR_DEPTH_MAX="${LIDAR_DEPTH_MAX:-10}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

export CUDA_VISIBLE_DEVICES
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export HF_HOME="${HF_HOME:-${PROJECT_DIR}/.hf_cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${PROJECT_DIR}/.cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DIFFUSERS_OFFLINE=1

PYTHON="${PYTHON:-${PROJECT_DIR}/.pixi/envs/default/bin/python}"
TORCHRUN="${TORCHRUN:-${PROJECT_DIR}/.pixi/envs/default/bin/torchrun}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"

case "${STAGE}" in
  all|prepare|depth|cache|train) ;;
  *) echo "STAGE must be one of: all, prepare, depth, cache, train" >&2; exit 2 ;;
esac
if (( FRAMES != 121 )); then
  echo "This launcher is inference-matched for exactly FRAMES=121" >&2
  exit 2
fi
for required in "${PYTHON}" "${TORCHRUN}" "${CALIBRATION_JSON}"; do
  if [[ ! -e "${required}" ]]; then
    echo "Missing required path: ${required}" >&2
    exit 1
  fi
done

mkdir -p "$(dirname "${PREP_SEQUENCE}")" "${OUTPUT_DIR}" "${HF_HOME}" "${XDG_CACHE_HOME}"

if [[ "${STAGE}" == all || "${STAGE}" == prepare ]]; then
  if [[ ! -d "${RAW_SEQUENCE}" ]]; then
    echo "Missing recovered sequence: ${RAW_SEQUENCE}" >&2
    exit 1
  fi
  if [[ -s "${PREP_SEQUENCE}/prepare_metadata.json" ]]; then
    echo "[prepare] reuse ${PREP_SEQUENCE}"
  else
    echo "[prepare] sequence_0004 only"
    "${PYTHON}" -m multimodal_nvs.data.prepare_bench2drive_sequence \
      --raw-sequence "${RAW_SEQUENCE}" \
      --output-sequence "${PREP_SEQUENCE}" \
      --calibration-json "${CALIBRATION_JSON}"
  fi
fi

if [[ ! -s "${PREP_SEQUENCE}/prepare_metadata.json" ]]; then
  echo "Prepared sequence is absent: ${PREP_SEQUENCE}" >&2
  exit 1
fi

if [[ "${STAGE}" == all || "${STAGE}" == depth ]]; then
  command -v nvidia-smi >/dev/null
  nvidia-smi -L
  echo "[depth] sequence_0004 every 10Hz LiDAR frame"
  "${PYTHON}" -m multimodal_nvs.data.prepare_lidar_depths \
    --sequence-dir "${PREP_SEQUENCE}" \
    --height "${HEIGHT}" --width "${WIDTH}" \
    --rank 0 --world-size 1
fi

if [[ "${STAGE}" == all || "${STAGE}" == cache || "${STAGE}" == train ]]; then
  for required in \
    "${CHECKPOINT_DIR}/Gen3C-Cosmos-7B/model.pt" \
    "${CHECKPOINT_DIR}/Cosmos-Tokenize1-CV8x8x8-720p/encoder.jit"; do
    if [[ ! -e "${required}" ]]; then
      echo "Missing required model path: ${required}" >&2
      exit 1
    fi
  done
  command -v nvidia-smi >/dev/null
  nvidia-smi -L

  "${PYTHON}" - "${PREP_SEQUENCE}" "${FRAMES}" "${CLIP_STRIDE}" <<'PY'
import json
import sys
from pathlib import Path

sequence, frames, stride = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
metadata = json.loads((sequence / "prepare_metadata.json").read_text(encoding="utf-8"))
period = metadata.get("raw_timing", {}).get("images", {}).get("median_period_seconds")
if period is None or not 0.07 <= float(period) <= 0.13:
    raise SystemExit(f"Expected real ~10Hz RGB, median period={period}")
images = sorted((sequence / "images").glob("*.jpg"))
starts = list(range(0, len(images) - frames + 1, stride))
if not starts:
    raise SystemExit(f"Need at least {frames} RGB frames, found {len(images)}")
missing = [
    sequence / "depth" / f"{image.stem}_pred_depth.npy"
    for image in images
    if not (sequence / "depth" / f"{image.stem}_pred_depth.npy").is_file()
]
if missing:
    raise SystemExit(f"Missing {len(missing)} per-frame depths; first={missing[0]}. Run STAGE=depth")
print(
    f"Verified sequence_0004: {len(images)} real ~10Hz RGB frames, "
    f"{len(images)} matching 10Hz depths, {len(starts)} complete {frames}-frame training windows"
)
PY

  TRAIN_ARGS=(
    --sequence-dir "${PREP_SEQUENCE}"
    --checkpoint-dir "${CHECKPOINT_DIR}"
    --output-dir "${OUTPUT_DIR}"
    --frames "${FRAMES}"
    --height "${HEIGHT}"
    --width "${WIDTH}"
    --clip-stride "${CLIP_STRIDE}"
    --model-fps 10
    --rgb-hz "${RGB_HZ}"
    --lidar-depth-max "${LIDAR_DEPTH_MAX}"
    --steps "${STEPS}"
    --batch-size "${BATCH_SIZE}"
    --rank "${LORA_RANK}"
    --lr "${LR}"
    --seed 42
    --validate-every "${VALIDATE_EVERY}"
    --checkpoint-every "${CHECKPOINT_EVERY}"
    --max-validation-clips "${MAX_VALIDATION_CLIPS}"
    --single-sequence-all-clips
  )

  if [[ -n "${SAMPLES_PER_GPU:-}" ]]; then
    TRAIN_ARGS+=(--samples-per-gpu "${SAMPLES_PER_GPU}")
  fi

  if [[ "${ACTIVATION_CHECKPOINTING:-1}" == 0 ]]; then
    TRAIN_ARGS+=(--no-activation-checkpointing)
  fi

  if [[ "${STAGE}" == cache ]]; then
    TRAIN_ARGS+=(--cache-only)
  elif [[ -s "${OUTPUT_DIR}/adapter_last.pt" ]]; then
    "${PYTHON}" - "${OUTPUT_DIR}/adapter_last.pt" "${PREP_SEQUENCE}" \
      "${LORA_RANK}" "${CLIP_STRIDE}" "${RGB_HZ}" "${LIDAR_DEPTH_MAX}" <<'PY'
import sys
from pathlib import Path

import torch

payload = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
args = payload.get("args", {})
expected = {
    "sequence_dir": str(Path(sys.argv[2])),
    "online_trajectory": False,
    "single_sequence_all_clips": True,
    "frames": 121,
    "model_fps": 10.0,
    "conditioning_contract": "rgb_anchor_plus_per_frame_lidar_v1",
    "rgb_hz": float(sys.argv[5]),
    "lidar_depth_max": float(sys.argv[6]),
    "rank": int(sys.argv[3]),
    "clip_stride": int(sys.argv[4]),
}
bad = {key: (args.get(key), value) for key, value in expected.items() if args.get(key) != value}
if bad:
    raise SystemExit(f"Refusing to resume an incompatible checkpoint: {bad}")
print(f"Verified compatible sequence_0004 checkpoint at step {payload['step']}")
PY
    TRAIN_ARGS+=(--resume-checkpoint "${OUTPUT_DIR}/adapter_last.pt")
  fi

  echo "[train] data: sequence_0004 only; 1Hz real RGB + every-frame 10Hz LiDAR condition"
  echo "[train] validation: overlapping training-window copies for fit monitoring only"
  echo "[train] LoRA rank=${LORA_RANK}, lr=${LR}, steps=${STEPS}, output=${OUTPUT_DIR}"
  "${PYTHON}" -m torch.distributed.run --standalone --nproc_per_node="${NPROC_PER_NODE}" \
    --module multimodal_nvs.training.train_gen3c_lora \
    "${TRAIN_ARGS[@]}" 2>&1 | tee -a "${OUTPUT_DIR}/train.log"
fi
