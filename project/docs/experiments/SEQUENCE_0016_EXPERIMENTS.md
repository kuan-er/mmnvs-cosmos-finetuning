# sequence_0016: latency benchmark and Gen3C 7B LoRA (historical)

> The first-frame-depth pipeline described below has been removed. Current
> training and inference require real per-frame LiDAR depth.

Experiment date: 2026-09-09. Run commands from `MultiModalNVS`.

## Data and calibration

Raw input: `../datasets/bench2drive_26_8_12/sequence_0016`.
Prepared input: `prepared/sequence_0016_20260812`.
553 valid LiDAR/pose frames, 54 aligned real RGB anchors. Depth is generated
only at the 54 anchors because chunked inference and this training recipe use
the first anchor's depth. This is not a per-frame 10Hz-depth-conditioned test.

Calibration uses `configs/calibration/bench2drive_20260812_calibration_trial.json`.
Its assumptions are retained: raw translations are millimeters, raw camera
axes are body axes converted to optical axes, distortion is unavailable.
The supplied intrinsics are fx=1920, fy=1080, cx=960, cy=540 at 1920x1080.
Their numerical accuracy is not established by this experiment.

```bash
.pixi/envs/default/bin/python -m multimodal_nvs.data.prepare_bench2drive_sequence \
  --raw-sequence ../datasets/bench2drive_26_8_12/sequence_0016 \
  --output-sequence prepared/sequence_0016_20260812 \
  --calibration-json configs/calibration/bench2drive_20260812_calibration_trial.json
.pixi/envs/default/bin/python -m multimodal_nvs.data.prepare_anchor_depths \
  --sequence-dir prepared/sequence_0016_20260812 --rank 0 --world-size 2
.pixi/envs/default/bin/python -m multimodal_nvs.data.prepare_anchor_depths \
  --sequence-dir prepared/sequence_0016_20260812 --rank 1 --world-size 2
```

The two depth commands may run simultaneously, one worker per GPU.

## Latency definition

For every real RGB interval, interpolate translation linearly and rotation
geodesically to 121 model poses. Generate all 121 frames. Select indices
`round(linspace(0,120,number_of_original_poses))`. No repeated-last-pose padding
is used. Real RGB anchors replace generated anchor frames; shared boundaries
are emitted once.

Measure four consecutive intervals starting at interval 18; discard the first
as warmup. Do not use `--resume`. Report the ratio of total measured time to
the total frame count, not the unweighted mean of interval-wise ratios.

- Request time includes geometry warp, VAE encode/decode, per-request network
  loading/offloading, diffusion, and writing the 121-frame segment MP4.
- Segment time additionally includes source RGB/depth reads, cache seeding,
  pose interpolation, frame selection, and anchor replacement. It excludes
  PNG checkpoint writes and final concatenated MP4 encoding.
- New timeline frames exclude the interval's starting anchor (already emitted).
- Retained generated frames also exclude real RGB replacements.
- Time per internal model frame is only a diagnostic; it is not output latency.
- Startup and raw-data/depth preparation are outside the steady-state timings.
- A chunk returns only after the entire request completes; amortized per-frame
  time does not describe streaming response latency or sensor lookahead.

```bash
.pixi/envs/default/bin/torchrun --standalone --nproc_per_node=2 \
  --module multimodal_nvs.inference.run_online_lidar_rgb_nvs \
  --sequence-dir prepared/sequence_0016_20260812 \
  --output-dir outputs/sequence_0016_latency_1step \
  --height 704 --width 1280 --fps 10 --rgb-hz 1 \
  --conditioning-mode cache-update --cache-update-strategy chunked \
  --checkpoint_dir ../models --num_gpus 2 --num_steps 1 --guidance 1 \
  --disable_prompt_encoder --offload_diffusion_transformer --offload_tokenizer \
  --start-segment 18 --max-segments 4
```

Repeat with `--num_steps 5` and a fresh output directory ending in `5step`.
Both runs use BF16, context parallelism across two GPUs, empty text embeddings,
and the same trajectory intervals. The persistent runner now correctly forwards
`--disable_prompt_encoder` to the pipeline; previously that option was ignored.

```bash
.pixi/envs/default/bin/python -m multimodal_nvs.evaluation.summarize_nvs_latency \
  outputs/sequence_0016_latency_1step/online_segments.json \
  outputs/sequence_0016_latency_5step/online_segments.json \
  --warmup 1 --output outputs/sequence_0016_latency_report.json
```

## Measured latency results

Hardware: two GPUs identified by NVIDIA-SMI as RTX 4090, each reporting
49140 MiB total memory. Measured on this machine with no concurrent training.

| Denoising steps | Mean request (s) | Segment s/new timeline frame | Segment s/retained generated frame |
| --- | ---: | ---: | ---: |
| 1 | 110.7947 | 10.7528 | 11.9049 |
| 5 | 170.4218 | 16.5255 | 18.2961 |

Each row uses three measured intervals after one warmup: 31 new timeline frames,
of which 28 are generated rather than replaced with real RGB. Total segment
times are 333.3363 s and 512.2919 s. Each complete four-interval output is 43
frames at 10 fps. Full metadata: `outputs/sequence_0016_latency_report.json`.
Per-run logs are saved in each benchmark output directory as `run.log`.

## LoRA training recipe

Base checkpoint: `../models/Gen3C-Cosmos-7B/model.pt`, unchanged by training.
Targets are nine consecutive **observed** RGB anchors, at approximately 1Hz.
There is no generated, repeated, or interpolated RGB supervision. The original
GEN3C geometry branch receives the first RGB/depth anchor warped to each pose,
with the unused second buffer encoded as zeros exactly as in inference.

The chronological 75/25 split has no shared RGB frames: eight training clips
(37 unique RGB images) and two validation clips (13 unique RGB images), stride 4.
This is a small scene-adaptation pilot. It is not evidence of 10Hz interpolation
quality, generalization to another sequence, or accurate calibration.

Completed pilot results:

- 100 optimizer steps completed with finite losses and gradients.
- 6,651,904 trainable LoRA parameters; frozen-base weight probe unchanged.
- Fixed-noise held-out denoising loss: 0.5219269 before training,
  0.2197082 at step 100 (57.90% lower). Step 100 is the best evaluated checkpoint.
- Training loop including periodic validation/checkpointing: 100.39 seconds;
  this excludes imports, VAE/warp preprocessing, model loading and initial validation.
- Rank-0 peak allocated GPU memory: 15,481,595,392 bytes (about 14.42 GiB).
- Both `adapter_best.pt` and `adapter_last.pt` were saved (about 77 MiB each,
  including optimizer state). Original 7B checkpoint was not overwritten.
- Validation is on two temporally held-out clips from the same small sequence.
  Their warp coverage is only about 2.5–2.7%, versus about 30–47% for training
  clips, reflecting a difficult geometry/visibility shift. This result does not
  certify geometric accuracy or quality of the original 10Hz interpolation task.

Training uses 352x640, nine pixel frames / two latent frames, actual low RGB
cadence represented by fps=1, rank-8 query/value adapters in self/cross attention,
frozen BF16 base weights, FP32 LoRA weights, AdamW lr=1e-4, and 100 optimizer steps.
Two-GPU data parallelism gives effective batch size 2. Transformer blocks use
activation checkpointing. Only unconditioned temporal latents contribute to the
EDM denoising objective; the first clean conditioning latent is excluded.
VAE chunk duration **and** temporal normalization are set to the short window.

Validation uses held-out real clips, fixed noise seeds and sigma values
0.1/0.5/2.0 before training and every 20 steps. `adapter_best.pt` is written
only when validation improves over the initial base model; `adapter_last.pt`
is always written at the final step. Adapter checkpoints include optimizer
state and configuration, but not the frozen base model.

```bash
.pixi/envs/default/bin/torchrun --standalone --nproc_per_node=2 \
  --module multimodal_nvs.training.train_gen3c_lora \
  --sequence-dir prepared/sequence_0016_20260812 \
  --checkpoint-dir ../models \
  --output-dir outputs/sequence_0016_lora_r8 \
  --frames 9 --height 352 --width 640 --rank 8 --lr 1e-4 \
  --steps 100 --validate-every 20
```

Inspect `dataset_manifest.json`, `training_metrics.json`, and
`training_summary.json` under the training output directory. Training completion
requires finite loss/gradients, nonzero adapter updates and an unchanged frozen
weight probe. Reduced held-out denoising loss alone is not a video quality claim.

To use the adapter in the existing 121-frame inference path, add
`--lora-checkpoint outputs/sequence_0016_lora_r8/adapter_best.pt` to the benchmark
command and choose a fresh output directory. Use `adapter_last.pt` if no best
checkpoint was produced. Adapter content hashes are included in PNG resume
signatures. The 1Hz/9-frame training versus 10Hz/121-frame inference difference
must be evaluated before treating adapted outputs as the new production result.

Reload verification (no optimizer steps):

```bash
.pixi/envs/default/bin/torchrun --standalone --nproc_per_node=2 \
  --module multimodal_nvs.training.train_gen3c_lora \
  --sequence-dir prepared/sequence_0016_20260812 \
  --checkpoint-dir ../models --output-dir outputs/sequence_0016_lora_r8 \
  --frames 9 --height 352 --width 640 --rank 8 \
  --evaluate-adapter outputs/sequence_0016_lora_r8/adapter_best.pt
```

The verification compares fixed-noise loss after reloading with the value stored
at checkpoint time, with tolerance 1e-5, and writes
`adapter_reload_verification.json` only after passing.
