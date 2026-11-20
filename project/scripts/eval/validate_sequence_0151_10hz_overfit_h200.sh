#!/usr/bin/env bash
# Evaluate the rank-32 sequence_0151 overfit checkpoint on its exact 121-frame
# real-10Hz training window and create model/ground-truth/comparison videos.

set -Eeuo pipefail

PROJECT_DIR="${PROJECT_DIR:-/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/models}"
TRAIN_OUTPUT="${TRAIN_OUTPUT:-${PROJECT_DIR}/outputs/sequence_0151_rgb1hz_lidar10hz_lora_r32_overfit_from_base}"
SEQUENCE_DIR="${SEQUENCE_DIR:-${PROJECT_DIR}/prepared/bench2drive_10hz_sequence_0151}"
NUM_STEPS="${NUM_STEPS:-20}"
HEIGHT="${HEIGHT:-352}"
WIDTH="${WIDTH:-640}"
GUIDANCE="${GUIDANCE:-0.0}"
SEED="${SEED:-1}"
REFERENCE_ONLY="${REFERENCE_ONLY:-0}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

export CUDA_VISIBLE_DEVICES
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export HF_HOME="${HF_HOME:-${PROJECT_DIR}/.hf_cache}"
export HF_HUB_CACHE="${HF_HOME}"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DIFFUSERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${PROJECT_DIR}/.cache}"

PYTHON="${PROJECT_DIR}/.pixi/envs/default/bin/python"
TORCHRUN="${PROJECT_DIR}/.pixi/envs/default/bin/torchrun"
MANIFEST="${TRAIN_OUTPUT}/dataset_manifest.json"
LORA_CHECKPOINT="${LORA_CHECKPOINT:-${TRAIN_OUTPUT}/adapter_best.pt}"
CHECKPOINT_NAME="$(basename "${LORA_CHECKPOINT}" .pt)"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/outputs/bench2drive_10hz_video_eval/sequence_0151_real10hz_r32_${CHECKPOINT_NAME}_${NUM_STEPS}steps_000001_000123}"
FRAME_IDS_FILE="${OUTPUT_DIR}/evaluation_frame_ids.txt"
GENERATED_VIDEO="${OUTPUT_DIR}/generated_10hz.mp4"

for required in \
  "${PYTHON}" \
  "${TORCHRUN}" \
  "${MANIFEST}" \
  "${LORA_CHECKPOINT}" \
  "${TRAIN_OUTPUT}/training_summary.json" \
  "${SEQUENCE_DIR}/depth/000001_pred_depth.npy" \
  "${CHECKPOINT_DIR}/Gen3C-Cosmos-7B/model.pt" \
  "${CHECKPOINT_DIR}/Cosmos-Tokenize1-CV8x8x8-720p/decoder.jit"; do
  if [[ ! -e "${required}" ]]; then
    echo "Missing required path: ${required}" >&2
    exit 1
  fi
done

mkdir -p "${OUTPUT_DIR}" "${HF_HOME}" "${XDG_CACHE_HOME}"

MOGE_MODEL_PATH="$("${PYTHON}" - <<'PY'
from huggingface_hub import hf_hub_download

print(hf_hub_download("Ruicheng/moge-vitl", "model.pt", local_files_only=True))
PY
)"
if [[ ! -s "${MOGE_MODEL_PATH}" ]]; then
  echo "MoGe checkpoint is absent from the shared offline cache: ${MOGE_MODEL_PATH}" >&2
  exit 1
fi
echo "Offline MoGe checkpoint: ${MOGE_MODEL_PATH}"

"${PYTHON}" - "${LORA_CHECKPOINT}" "${MANIFEST}" "${SEQUENCE_DIR}" "${FRAME_IDS_FILE}" <<'PY'
import json
import sys
from pathlib import Path
import torch

checkpoint_path, manifest_path, sequence_dir, ids_path = map(Path, sys.argv[1:])
payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
args = payload.get("args", {})
expected = {
    "sequence_dir": str(sequence_dir),
    "online_trajectory": False,
    "frames": 121,
    "model_fps": 10.0,
    "conditioning_contract": "rgb_anchor_plus_per_frame_lidar_v1",
    "rgb_hz": 1.0,
    "rank": 32,
    "fixed_clip_start_id": "000001",
    "fixed_clip_end_id": "000123",
    "fixed_range_per_interval": False,
}
bad = {key: (args.get(key), value) for key, value in expected.items() if args.get(key) != value}
if bad:
    raise SystemExit(f"Refusing to validate an incompatible checkpoint: {bad}")
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
clips = [clip for clip in manifest["clips"] if clip["split"] == "validation"]
if len(clips) != 1:
    raise SystemExit(f"Expected one validation clip, found {len(clips)}")
ids = clips[0]["ids"]
if len(ids) != 121 or ids[0] != "000001" or ids[-1] != "000123":
    raise SystemExit(f"Unexpected evaluation timeline: {len(ids)} IDs, {ids[0]} -> {ids[-1]}")
for frame_id in ids:
    for relative in (
        f"images/{frame_id}.jpg",
        f"poses/{frame_id}.json",
        f"calib/{frame_id}.txt",
        f"depth/{frame_id}_pred_depth.npy",
    ):
        if not (sequence_dir / relative).is_file():
            raise SystemExit(f"Missing evaluation input: {sequence_dir / relative}")
ids_path.write_text("\n".join(ids) + "\n", encoding="utf-8")
print(
    f"Verified checkpoint step {payload['step']}, rank {args['rank']}; "
    f"exact real-10Hz timeline has {len(ids)} frames"
)
PY

if [[ "${REFERENCE_ONLY}" != 1 ]]; then
  cd "${PROJECT_DIR}"
  command -v nvidia-smi >/dev/null
  nvidia-smi -L
  echo "[generate] ${GENERATED_VIDEO}"
  "${TORCHRUN}" --standalone --nproc_per_node=1 \
    --module multimodal_nvs.inference.run_online_lidar_rgb_nvs \
    --sequence-dir "${SEQUENCE_DIR}" \
    --frame-ids-file "${FRAME_IDS_FILE}" \
    --output-dir "${OUTPUT_DIR}" \
    --output-video-name "$(basename "${GENERATED_VIDEO}")" \
    --height "${HEIGHT}" \
    --width "${WIDTH}" \
    --fps 10 \
    --rgb-hz 1 \
    --lidar-depth-max 80 \
    --rgb-intervals-per-request 1 \
    --checkpoint_dir "${CHECKPOINT_DIR}" \
    --lora-checkpoint "${LORA_CHECKPOINT}" \
    --num_gpus 1 \
    --num_steps "${NUM_STEPS}" \
    --guidance "${GUIDANCE}" \
    --seed "${SEED}" \
    --disable_prompt_encoder \
    --offload_diffusion_transformer \
    --offload_tokenizer \
    --keep-generated-anchors \
    --max-segments 1 \
    --resume 2>&1 | tee -a "${OUTPUT_DIR}/run.log"
elif [[ ! -s "${GENERATED_VIDEO}" ]]; then
  echo "REFERENCE_ONLY=1 but generated video is missing: ${GENERATED_VIDEO}" >&2
  exit 1
fi

if [[ ! -s "${GENERATED_VIDEO}" ]]; then
  echo "Expected generated video was not created: ${GENERATED_VIDEO}" >&2
  exit 1
fi

echo "[reference] real 10Hz ground truth, comparison videos, and metrics"
"${PYTHON}" -m multimodal_nvs.evaluation.make_real10hz_validation_reference \
  --sequence-dir "${SEQUENCE_DIR}" \
  --frame-ids-file "${FRAME_IDS_FILE}" \
  --generated-video "${GENERATED_VIDEO}" \
  --output-dir "${OUTPUT_DIR}/reference" \
  --width "${WIDTH}" \
  --height "${HEIGHT}" \
  --fps 10

echo "Generated video: ${GENERATED_VIDEO}"
echo "Comparison directory: ${OUTPUT_DIR}/reference"
