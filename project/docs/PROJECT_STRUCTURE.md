# Project structure

Reusable MultiModalNVS code lives in a Python package, while cluster launchers
and operational documentation have dedicated directories.

```text
multimodal_nvs/
  data/          dataset preparation
  training/      Gen3C LoRA training
  inference/     online LiDAR/RGB generation
  refinement/    geometry warp and single-frame refinement
  evaluation/    reference videos, metrics, and latency summaries
scripts/
  train/         H200 training launchers
  eval/          H200 video-evaluation launchers
configs/
  calibration/   camera/LiDAR calibration JSON files
docs/
  guides/        operational guides
  design/        architecture and design notes
  experiments/   experiment records
local_notes/     ignored local-only notes
```

Run Python entry points as modules from the repository root:

```bash
.pixi/envs/default/bin/python -m multimodal_nvs.data.prepare_bench2drive_sequence --help
.pixi/envs/default/bin/torchrun --standalone --nproc_per_node=1 \
  --module multimodal_nvs.training.train_gen3c_lora --help
```
