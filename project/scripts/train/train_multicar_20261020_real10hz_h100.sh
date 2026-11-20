#!/usr/bin/env bash
# Recover the published multi-car archive, prepare verified real-10Hz clips,
# generate every aligned LiDAR depth, and train Gen3C LoRA on one H100.

set -Eeuo pipefail

PROJECT_DIR="${PROJECT_DIR:-/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS}"
DATA_ROOT="${DATA_ROOT:-/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/datasets/multi-car_scence_test}"
ARCHIVE="${ARCHIVE:-${DATA_ROOT}/2026_10_20.zip}"
RAW_ROOT="${RAW_ROOT:-${DATA_ROOT}/recovered_sequences}"
PREP_ROOT="${PREP_ROOT:-${PROJECT_DIR}/prepared/multicar_20261020_real10hz}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/models}"
CALIBRATION_JSON="${CALIBRATION_JSON:-${PROJECT_DIR}/configs/calibration/multicar_20261020_calibration.json}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/outputs/multicar_20261020_rgb1hz_lidar10hz_lora_r16}"

# Make absolute-path invocation independent of the caller's working directory.
cd "${PROJECT_DIR}"

STAGE="${STAGE:-all}"                 # all | extract | prepare | depth | cache | train
FRAMES="${FRAMES:-121}"
HEIGHT="${HEIGHT:-352}"
WIDTH="${WIDTH:-640}"
CLIP_STRIDE="${CLIP_STRIDE:-4}"
STEPS="${STEPS:-5000}"
LORA_RANK="${LORA_RANK:-16}"
LR="${LR:-5e-5}"
VALIDATE_EVERY="${VALIDATE_EVERY:-250}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-500}"
MAX_VALIDATION_CLIPS="${MAX_VALIDATION_CLIPS:-4}"
VALIDATION_FRACTION="${VALIDATION_FRACTION:-0.20}"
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

PYTHON="${PROJECT_DIR}/.pixi/envs/default/bin/python"
TORCHRUN="${PROJECT_DIR}/.pixi/envs/default/bin/torchrun"

case "${STAGE}" in
  all|extract|prepare|depth|cache|train) ;;
  *) echo "STAGE must be one of: all, extract, prepare, depth, cache, train" >&2; exit 2 ;;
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

mkdir -p "${RAW_ROOT}" "${PREP_ROOT}" "${OUTPUT_DIR}" "${HF_HOME}" "${XDG_CACHE_HOME}"

if [[ "${STAGE}" == all || "${STAGE}" == extract ]]; then
  "${PYTHON}" -m multimodal_nvs.data.extract_multicar_archive \
    --archive "${ARCHIVE}" \
    --output-root "${RAW_ROOT}" \
    --min-frames "${FRAMES}" \
    --compute-sha256
fi

mapfile -t RAW_SEQUENCES < <(find "${RAW_ROOT}" -mindepth 1 -maxdepth 1 -type d -name 'sequence_*' | sort)
if [[ "${STAGE}" == all || "${STAGE}" == prepare ]]; then
  if (( ${#RAW_SEQUENCES[@]} == 0 )); then
    echo "No recovered sequence found; run STAGE=extract first" >&2
    exit 1
  fi
  for raw_sequence in "${RAW_SEQUENCES[@]}"; do
    sequence_name="$(basename "${raw_sequence}")"
    rgb_count="$(find "${raw_sequence}/images" -maxdepth 1 -type f -name '*.npz' 2>/dev/null | wc -l)"
    point_count="$(find "${raw_sequence}/points" -maxdepth 1 -type f -name '*.bin' 2>/dev/null | wc -l)"
    pose_count="$(find "${raw_sequence}/poses" -maxdepth 1 -type f -name '*.npz' 2>/dev/null | wc -l)"
    if (( rgb_count < FRAMES || point_count < FRAMES || pose_count < FRAMES )); then
      echo "[prepare] skip ${sequence_name}: RGB/LiDAR/pose=${rgb_count}/${point_count}/${pose_count}"
      continue
    fi
    prepared_sequence="${PREP_ROOT}/${sequence_name}"
    if [[ -s "${prepared_sequence}/prepare_metadata.json" ]]; then
      echo "[prepare] reuse ${prepared_sequence}"
      continue
    fi
    echo "[prepare] ${sequence_name}: RGB/LiDAR/pose=${rgb_count}/${point_count}/${pose_count}"
    "${PYTHON}" -m multimodal_nvs.data.prepare_bench2drive_sequence \
      --raw-sequence "${raw_sequence}" \
      --output-sequence "${prepared_sequence}" \
      --calibration-json "${CALIBRATION_JSON}"
  done
fi

mapfile -t PREP_SEQUENCES < <(find "${PREP_ROOT}" -mindepth 1 -maxdepth 1 -type d -name 'sequence_*' | sort)
if [[ "${STAGE}" == all || "${STAGE}" == depth ]]; then
  if (( ${#PREP_SEQUENCES[@]} < 2 )); then
    echo "Need at least two prepared sequences for sequence-disjoint train/validation" >&2
    exit 1
  fi
  command -v nvidia-smi >/dev/null
  nvidia-smi -L
  for prepared_sequence in "${PREP_SEQUENCES[@]}"; do
    echo "[depth] $(basename "${prepared_sequence}"): every aligned LiDAR frame"
    "${PYTHON}" -m multimodal_nvs.data.prepare_lidar_depths \
      --sequence-dir "${prepared_sequence}" \
      --height "${HEIGHT}" --width "${WIDTH}" \
      --rank 0 --world-size 1
  done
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

  "${PYTHON}" - "${PREP_ROOT}" "${FRAMES}" "${CLIP_STRIDE}" <<'PY'
import json
import sys
from pathlib import Path

root, frames, stride = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
sequences = []
missing_depth = []
for sequence in sorted(root.glob("sequence_*")):
    metadata_path = sequence / "prepare_metadata.json"
    if not metadata_path.is_file():
        continue
    metadata = json.loads(metadata_path.read_text())
    period = metadata.get("raw_timing", {}).get("images", {}).get("median_period_seconds")
    if period is None or not 0.07 <= float(period) <= 0.13:
        raise SystemExit(f"{sequence.name}: expected real ~10Hz RGB, median period={period}")
    images = sorted((sequence / "images").glob("*.jpg"))
    if len(images) < frames:
        continue
    sequences.append(sequence.name)
    for image in images:
        depth = sequence / "depth" / f"{image.stem}_pred_depth.npy"
        if not depth.is_file():
            missing_depth.append(str(depth))
if len(sequences) < 2:
    raise SystemExit(f"Need >=2 eligible prepared sequences, got {sequences}")
if missing_depth:
    raise SystemExit(f"Missing {len(missing_depth)} per-frame depths; first={missing_depth[0]}. Run STAGE=depth")
print(f"Verified real ~10Hz RGB and per-frame 10Hz depths for {len(sequences)} sequences: {sequences}")
PY

  TRAIN_ARGS=(
    --sequence-dir "${PREP_ROOT}"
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
    --rank "${LORA_RANK}"
    --lr "${LR}"
    --seed 42
    --validate-every "${VALIDATE_EVERY}"
    --checkpoint-every "${CHECKPOINT_EVERY}"
    --validation-fraction "${VALIDATION_FRACTION}"
    --max-validation-clips "${MAX_VALIDATION_CLIPS}"
  )

  if [[ "${STAGE}" == cache ]]; then
    TRAIN_ARGS+=(--cache-only)
  elif [[ -s "${OUTPUT_DIR}/adapter_last.pt" ]]; then
    "${PYTHON}" - "${OUTPUT_DIR}/adapter_last.pt" "${PREP_ROOT}" "${LORA_RANK}" \
      "${CLIP_STRIDE}" "${RGB_HZ}" "${LIDAR_DEPTH_MAX}" <<'PY'
import sys
from pathlib import Path
import torch

payload = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
args = payload.get("args", {})
expected = {
    "sequence_dir": str(Path(sys.argv[2])),
    "online_trajectory": False,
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
print(f"Verified compatible real-10Hz checkpoint at step {payload['step']}")
PY
    TRAIN_ARGS+=(--resume-checkpoint "${OUTPUT_DIR}/adapter_last.pt")
  fi

  echo "[train] condition: ${RGB_HZ}Hz real RGB + every-frame 10Hz LiDAR depth"
  echo "[train] target: 121 genuinely observed ~10Hz RGB frames; no pseudo-RGB"
  echo "[train] split: whole sequences, validation fraction ${VALIDATION_FRACTION}"
  echo "[train] rank=${LORA_RANK}, steps=${STEPS}, output=${OUTPUT_DIR}"
  "${TORCHRUN}" --standalone --nproc_per_node=1 \
    --module multimodal_nvs.training.train_gen3c_lora \
    "${TRAIN_ARGS[@]}" 2>&1 | tee -a "${OUTPUT_DIR}/train.log"
fi
