#!/usr/bin/env bash
# Render the most dynamic 121-frame clip from the new multi-car training run,
# then create ground-truth and side-by-side comparison videos.

set -Eeuo pipefail

PROJECT_DIR="${PROJECT_DIR:-/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS}"
PREP_ROOT="${PREP_ROOT:-${PROJECT_DIR}/prepared/multicar_20261020_real10hz}"
TRAIN_OUTPUT="${TRAIN_OUTPUT:-${PROJECT_DIR}/outputs/multicar_20261020_rgb1hz_lidar10hz_lora_r16}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/models}"
EVAL_ROOT="${EVAL_ROOT:-${PROJECT_DIR}/outputs/multicar_20261020_video_eval}"

# Make absolute-path invocation independent of the caller's working directory.
cd "${PROJECT_DIR}"

SPLIT="${SPLIT:-train}"
CLIP_NAME="${CLIP_NAME:-}"
MIN_ENDPOINT_METERS="${MIN_ENDPOINT_METERS:-0.1}"
LORA_CHECKPOINT="${LORA_CHECKPOINT:-}"
NUM_STEPS="${NUM_STEPS:-20}"
HEIGHT="${HEIGHT:-352}"
WIDTH="${WIDTH:-640}"
GUIDANCE="${GUIDANCE:-0.0}"
SEED="${SEED:-1}"
LIDAR_DEPTH_MAX="${LIDAR_DEPTH_MAX:-10}"
REFERENCE_ONLY="${REFERENCE_ONLY:-0}"
REQUIRE_COMPLETE="${REQUIRE_COMPLETE:-1}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

case "${SPLIT}" in
  train|validation) ;;
  *) echo "SPLIT must be train or validation" >&2; exit 2 ;;
esac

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

if [[ "${REQUIRE_COMPLETE}" == 1 && ! -s "${TRAIN_OUTPUT}/training_summary.json" ]]; then
  echo "Training is not complete: ${TRAIN_OUTPUT}/training_summary.json is absent." >&2
  echo "Wait for completion, or set REQUIRE_COMPLETE=0 for an intermediate checkpoint." >&2
  exit 1
fi

if [[ -z "${LORA_CHECKPOINT}" ]]; then
  if [[ -s "${TRAIN_OUTPUT}/adapter_best.pt" ]]; then
    LORA_CHECKPOINT="${TRAIN_OUTPUT}/adapter_best.pt"
  elif [[ -s "${TRAIN_OUTPUT}/adapter_last.pt" ]]; then
    LORA_CHECKPOINT="${TRAIN_OUTPUT}/adapter_last.pt"
  else
    echo "No adapter_best.pt or adapter_last.pt found under ${TRAIN_OUTPUT}" >&2
    exit 1
  fi
fi
if [[ ! -s "${LORA_CHECKPOINT}" ]]; then
  echo "Missing LoRA checkpoint: ${LORA_CHECKPOINT}" >&2
  exit 1
fi

checkpoint_name="$(basename "${LORA_CHECKPOINT}" .pt)"
train_name="$(basename "${TRAIN_OUTPUT}")"
clip_tag="${CLIP_NAME:-max_motion}"
OUTPUT_DIR="${OUTPUT_DIR:-${EVAL_ROOT}/${train_name}_${SPLIT}_${clip_tag}_${checkpoint_name}_${NUM_STEPS}steps}"
FRAME_IDS_FILE="${OUTPUT_DIR}/evaluation_frame_ids.txt"
SELECTION_JSON="${OUTPUT_DIR}/motion_clip_selection.json"
GENERATED_VIDEO="${OUTPUT_DIR}/generated_10hz.mp4"
mkdir -p "${OUTPUT_DIR}" "${HF_HOME}" "${XDG_CACHE_HOME}"

SELECT_ARGS=(
  --manifest "${MANIFEST}"
  --prepared-root "${PREP_ROOT}"
  --split "${SPLIT}"
  --min-endpoint-meters "${MIN_ENDPOINT_METERS}"
  --fps 10
  --selection-json "${SELECTION_JSON}"
  --frame-ids-file "${FRAME_IDS_FILE}"
)
if [[ -n "${CLIP_NAME}" ]]; then
  SELECT_ARGS+=(--clip-name "${CLIP_NAME}")
fi
"${PYTHON}" -m multimodal_nvs.evaluation.select_motion_clip "${SELECT_ARGS[@]}"

SEQUENCE_NAME="$("${PYTHON}" -c \
  'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["sequence"])' \
  "${SELECTION_JSON}")"
SELECTED_CLIP_NAME="$("${PYTHON}" -c \
  'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["clip_name"])' \
  "${SELECTION_JSON}")"
FIRST_FRAME_ID="$(head -n 1 "${FRAME_IDS_FILE}")"
SEQUENCE_DIR="${PREP_ROOT}/${SEQUENCE_NAME}"

"${PYTHON}" - "${LORA_CHECKPOINT}" "${MANIFEST}" "${PREP_ROOT}" \
  "${SEQUENCE_DIR}" "${FRAME_IDS_FILE}" "${HEIGHT}" "${WIDTH}" "${LIDAR_DEPTH_MAX}" <<'PY'
import json
import sys
from pathlib import Path

import torch

checkpoint_path, manifest_path, prep_root, sequence_dir, ids_path = map(Path, sys.argv[1:6])
height, width = map(int, sys.argv[6:8])
lidar_depth_max = float(sys.argv[8])
payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
train_args = payload.get("args", {})
actual_sequence_dir = Path(str(train_args.get("sequence_dir", ""))).resolve()
expected = {
    "online_trajectory": (train_args.get("online_trajectory"), False),
    "frames": (train_args.get("frames"), 121),
    "model_fps": (train_args.get("model_fps"), 10.0),
    "conditioning_contract": (
        train_args.get("conditioning_contract"),
        "rgb_anchor_plus_per_frame_lidar_v1",
    ),
    "rgb_hz": (train_args.get("rgb_hz"), 1.0),
    "lidar_depth_max": (train_args.get("lidar_depth_max"), lidar_depth_max),
    "height": (train_args.get("height"), height),
    "width": (train_args.get("width"), width),
}
bad = {key: values for key, values in expected.items() if values[0] != values[1]}
valid_sequence_roots = {prep_root.resolve(), sequence_dir.resolve()}
if actual_sequence_dir not in valid_sequence_roots:
    bad["sequence_dir"] = (actual_sequence_dir, sorted(map(str, valid_sequence_roots)))
if bad:
    raise SystemExit(f"Refusing to evaluate an incompatible checkpoint: {bad}")

manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
if manifest.get("frames") != 121 or float(manifest.get("fps", -1)) != 10.0:
    raise SystemExit("Manifest is not the expected 121-frame, 10Hz training manifest")
ids = [line.strip() for line in ids_path.read_text(encoding="utf-8").splitlines() if line.strip()]
if len(ids) != 121:
    raise SystemExit(f"Expected 121 selected frames, found {len(ids)}")
for frame_id in ids:
    for relative in (
        f"images/{frame_id}.jpg",
        f"poses/{frame_id}.json",
        f"calib/{frame_id}.txt",
    ):
        if not (sequence_dir / relative).is_file():
            raise SystemExit(f"Missing evaluation input: {sequence_dir / relative}")
missing_depths = [
    sequence_dir / "depth" / f"{frame_id}_pred_depth.npy"
    for frame_id in ids
    if not (sequence_dir / "depth" / f"{frame_id}_pred_depth.npy").is_file()
]
if missing_depths:
    raise SystemExit(
        f"Missing {len(missing_depths)} per-frame 10Hz LiDAR depths; first={missing_depths[0]}"
    )
print(
    f"Verified checkpoint step {payload.get('step')}, rank {train_args.get('rank')}; "
    f"timeline={ids[0]}..{ids[-1]} ({len(ids)} frames)"
)
PY

if [[ "${REFERENCE_ONLY}" != 1 ]]; then
  MOGE_MODEL_PATH="$("${PYTHON}" - <<'PY'
from huggingface_hub import hf_hub_download

print(hf_hub_download("Ruicheng/moge-vitl", "model.pt", local_files_only=True))
PY
)"
  if [[ ! -s "${MOGE_MODEL_PATH}" ]]; then
    echo "MoGe checkpoint is absent from the shared offline cache: ${MOGE_MODEL_PATH}" >&2
    exit 1
  fi
  command -v nvidia-smi >/dev/null
  nvidia-smi -L
  echo "[generate] clip=${SELECTED_CLIP_NAME}; output=${GENERATED_VIDEO}"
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
    --lidar-depth-max "${LIDAR_DEPTH_MAX}" \
    --rgb-intervals-per-request 1 \
    --window-frames 121 \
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

"${PYTHON}" - "${OUTPUT_DIR}/online_segments.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
segments = json.loads(path.read_text(encoding="utf-8"))
if len(segments) != 1:
    raise SystemExit(f"Expected one sensor-fusion segment, found {len(segments)}")
segment = segments[0]
stats = segment.get("sensor_conditioning") or {}
expected = {
    "conditioning_mode": (segment.get("conditioning_mode"), "chunked-sensor-fusion"),
    "rgb_anchors": (stats.get("rgb_anchors"), 13),
    "lidar_source_frames": (stats.get("lidar_source_frames"), 121),
    "model_lidar_condition_frames": (stats.get("model_lidar_condition_frames"), 121),
}
bad = {key: values for key, values in expected.items() if values[0] != values[1]}
if bad:
    raise SystemExit(f"Sensor-fusion evaluation contract failed: {bad}")
print(
    "Verified evaluation condition: 13 real-RGB anchors, "
    "121 per-frame LiDAR depths, one non-recursive Gen3C request"
)
PY

echo "[reference] create real-10Hz ground truth, comparisons, and metrics"
"${PYTHON}" -m multimodal_nvs.evaluation.make_real10hz_validation_reference \
  --sequence-dir "${SEQUENCE_DIR}" \
  --frame-ids-file "${FRAME_IDS_FILE}" \
  --generated-video "${GENERATED_VIDEO}" \
  --output-dir "${OUTPUT_DIR}/reference" \
  --width "${WIDTH}" \
  --height "${HEIGHT}" \
  --fps 10

echo "Selected clip: ${SELECTED_CLIP_NAME} (${SEQUENCE_NAME}, starts at ${FIRST_FRAME_ID})"
echo "Generated video: ${GENERATED_VIDEO}"
echo "Side-by-side and metrics: ${OUTPUT_DIR}/reference"
