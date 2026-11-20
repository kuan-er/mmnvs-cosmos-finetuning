#!/usr/bin/env bash
# Overfit Gen3C on one 121-frame clip with genuinely observed 10 Hz RGB/LiDAR.
# Uses a fresh rank-32 LoRA from the original base model; no previous adapter,
# RAFT pseudo-RGB, or 1 Hz experiment is used.
#
# Prepared sequence_0151 has 141 aligned RGB anchors and 143 LiDAR/pose frames.
# The fixed training/validation clip contains the 121 real RGB frames from
# 000001 through 000123 (raw synchronized dropouts leave IDs 000039/000051 absent).
#
# Usage:
#   bash scripts/train/train_sequence_0151_10hz_r32_overfit_h200.sh
#   STAGE=depth bash scripts/train/train_sequence_0151_10hz_r32_overfit_h200.sh
#   STAGE=cache bash scripts/train/train_sequence_0151_10hz_r32_overfit_h200.sh
#   STAGE=train bash scripts/train/train_sequence_0151_10hz_r32_overfit_h200.sh

set -Eeuo pipefail

PROJECT_DIR="${PROJECT_DIR:-/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS}"
SEQUENCE_DIR="${SEQUENCE_DIR:-${PROJECT_DIR}/prepared/bench2drive_10hz_sequence_0151}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/models}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/outputs/sequence_0151_rgb1hz_lidar10hz_lora_r32_overfit_from_base}"

STAGE="${STAGE:-all}"                 # all | depth | cache | train
STEPS="${STEPS:-3000}"               # total target step, not additional steps
RANK="${RANK:-32}"
LR="${LR:-1e-4}"
VALIDATE_EVERY="${VALIDATE_EVERY:-100}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-500}"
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
  all|depth|cache|train) ;;
  *) echo "STAGE must be one of: all, depth, cache, train" >&2; exit 2 ;;
esac

for required in \
  "${PYTHON}" \
  "${TORCHRUN}" \
  "${SEQUENCE_DIR}/prepare_metadata.json" \
  "${SEQUENCE_DIR}/images/000001.jpg" \
  "${SEQUENCE_DIR}/images/000123.jpg" \
  "${SEQUENCE_DIR}/velodyne/000001.bin" \
  "${CHECKPOINT_DIR}/Gen3C-Cosmos-7B/model.pt" \
  "${CHECKPOINT_DIR}/Cosmos-Tokenize1-CV8x8x8-720p/encoder.jit"; do
  if [[ ! -e "${required}" ]]; then
    echo "Missing required path: ${required}" >&2
    exit 1
  fi
done

"${PYTHON}" - "${SEQUENCE_DIR}" <<'PY'
import json
import sys
from pathlib import Path

sequence = Path(sys.argv[1])
metadata = json.loads((sequence / "prepare_metadata.json").read_text())
images = sorted((sequence / "images").glob("*.jpg"))
poses = sorted((sequence / "poses").glob("*.json"))
clip = [path for path in images if 1 <= int(path.stem) <= 123]
if metadata.get("rgb_anchors") != 141 or len(images) != 141 or len(poses) != 143:
    raise SystemExit(
        f"Unexpected prepared data: metadata RGB={metadata.get('rgb_anchors')}, "
        f"images={len(images)}, poses={len(poses)}"
    )
if len(clip) != 121 or clip[0].stem != "000001" or clip[-1].stem != "000123":
    raise SystemExit(f"Expected exactly 121 real RGB frames in 000001..000123, got {len(clip)}")
print("Verified sequence_0151: 121 real 10 Hz RGB targets in fixed clip 000001 -> 000123")
PY

mkdir -p "${OUTPUT_DIR}" "${HF_HOME}" "${XDG_CACHE_HOME}"
cd "${PROJECT_DIR}"
command -v nvidia-smi >/dev/null
nvidia-smi -L

if [[ "${STAGE}" == all || "${STAGE}" == depth ]]; then
  echo "[depth] generate/reuse every aligned LiDAR depth"
  "${PYTHON}" -m multimodal_nvs.data.prepare_lidar_depths \
    --sequence-dir "${SEQUENCE_DIR}" \
    --height 352 --width 640
  if [[ "${STAGE}" == depth ]]; then
    exit 0
  fi
fi

"${PYTHON}" - "${SEQUENCE_DIR}" <<'PY'
import sys
from pathlib import Path

sequence = Path(sys.argv[1])
images = [path for path in sorted((sequence / "images").glob("*.jpg")) if 1 <= int(path.stem) <= 123]
missing = [sequence / "depth" / f"{path.stem}_pred_depth.npy" for path in images
           if not (sequence / "depth" / f"{path.stem}_pred_depth.npy").is_file()]
if missing:
    raise SystemExit(f"Missing {len(missing)} per-frame depths; first={missing[0]}. Run STAGE=depth")
print(f"Verified {len(images)} per-frame LiDAR depths")
PY

TRAIN_ARGS=(
  --sequence-dir "${SEQUENCE_DIR}"
  --checkpoint-dir "${CHECKPOINT_DIR}"
  --output-dir "${OUTPUT_DIR}"
  --frames 121
  --height 352
  --width 640
  --clip-stride 1
  --model-fps 10
  --rgb-hz 1
  --lidar-depth-max 80
  --fixed-clip-start-id 000001
  --fixed-clip-end-id 000123
  --steps "${STEPS}"
  --rank "${RANK}"
  --lr "${LR}"
  --seed 42
  --validate-every "${VALIDATE_EVERY}"
  --checkpoint-every "${CHECKPOINT_EVERY}"
  --validation-fraction 0.30
  --max-validation-clips 1
)

if [[ "${STAGE}" == cache ]]; then
  TRAIN_ARGS+=(--cache-only)
elif [[ -f "${OUTPUT_DIR}/adapter_last.pt" ]]; then
  "${PYTHON}" - "${OUTPUT_DIR}/adapter_last.pt" "${SEQUENCE_DIR}" "${RANK}" <<'PY'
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
    "rgb_hz": 1.0,
    "rank": int(sys.argv[3]),
    "fixed_clip_start_id": "000001",
    "fixed_clip_end_id": "000123",
    "fixed_range_per_interval": False,
}
bad = {key: (args.get(key), value) for key, value in expected.items() if args.get(key) != value}
if bad:
    raise SystemExit(f"Refusing to resume an incompatible checkpoint: {bad}")
print(f"Verified sequence_0151 real-10Hz rank-{sys.argv[3]} checkpoint at step {payload['step']}")
PY
  echo "[train] resume this sequence_0151 rank-${RANK} experiment: ${OUTPUT_DIR}/adapter_last.pt"
  TRAIN_ARGS+=(--resume-checkpoint "${OUTPUT_DIR}/adapter_last.pt")
else
  echo "[train] initialize a fresh rank-${RANK} LoRA from the original Gen3C base model"
fi

echo "[train] sequence/clip: sequence_0151 000001 -> 000123"
echo "[train] target: 121 genuinely observed 10 Hz RGB frames; no RGB interpolation"
echo "[train] train = intentionally identical validation (pure memorization test)"
echo "[train] rank: ${RANK} (rank 32 = 26,607,616 trainable parameters)"
echo "[train] output: ${OUTPUT_DIR}"
"${TORCHRUN}" --standalone --nproc_per_node=1 \
  --module multimodal_nvs.training.train_gen3c_lora \
  "${TRAIN_ARGS[@]}" 2>&1 | tee -a "${OUTPUT_DIR}/train.log"

if [[ "${STAGE}" == all || "${STAGE}" == train ]]; then
  test -s "${OUTPUT_DIR}/adapter_last.pt"
  echo "Training checkpoint: ${OUTPUT_DIR}/adapter_last.pt"
fi
