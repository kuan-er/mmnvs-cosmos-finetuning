# MultiModalNVS 历史命令行说明（旧条件模式已删除）

> 本文中的 `anchor-cache`、`chunked-preview`、`framewise` 及首帧-depth 命令仅保留作历史
> 记录，当前 runner 不再接受对应参数。当前支持的唯一契约是按 `--rgb-hz` 输入真实 RGB，
> 并为请求内每一帧输入真实 LiDAR depth。multi-car 的有效命令见
> `MULTICAR_20261020_H100_TRAINING.md`。

本文档说明如何用命令行运行 MultiModalNVS。目标输入是 10Hz LiDAR/pose 和 1Hz RGB；但当前经过视频验收的稳定 pipeline 实际使用 10Hz pose，以及每个 1Hz RGB anchor 对应的一张 LiDAR dense depth，生成 10Hz RGB。中间 10Hz LiDAR depth 只在实验性 framewise 模式使用。以下命令默认在仓库目录执行：

```bash
cd /inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS
```

## 1. 使用正确的 pixi 环境

本仓库已经有 `.pixi/envs/default` 环境。不要直接用系统 `python`，否则会遇到 PyTorch、CUDA、megatron-core、transformer-engine 版本不匹配的问题。

推荐直接调用 pixi 环境里的可执行文件：

```bash
.pixi/envs/default/bin/python --version
.pixi/envs/default/bin/python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("gpu count:", torch.cuda.device_count())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(i, torch.cuda.get_device_name(i))
PY
```

在共享存储的推理机器上应看到 2 张 NVIDIA GeForce RTX 4090；当前 CPU 机器只用于准备数据、dry-run 和检查输出。

## 2. 目录约定

原始数据目录：

```bash
RAW_SEQ=/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/datasets/bench2drive_2026_7_30/sequence_0013
```

准备后的 MultiModalNVS 输入目录：

```bash
PREP_SEQ=/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS/prepared/sequence_0013_posefix
```

模型权重目录：

```bash
CKPT_DIR=/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/models
```

输出目录示例：

```bash
OUT_DIR=/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS/outputs/sequence_0013_posefix_chunked
```

## 3. 准备自采数据

原始采集数据不是 MultiModalNVS 直接需要的结构。需要先把时间戳不同步的 `points/`、`poses/`、`images/` 对齐成统一 frame id，并生成：

- `images/`: 每张真实 RGB 对齐到最近且唯一的 LiDAR frame，frame id 间隔通常为 10 或 11
- `poses/`: 在每个 LiDAR 时间戳插值并转换后的 OpenCV camera-to-world pose
- `velodyne/`: 每个有效 10Hz frame 的点云，保留原始编号（本序列从 `000002.bin` 开始）
- `calib/`: 每个 frame 的 KITTI 风格 calib txt
- `depth/`: dense depth 输出目录，下一步生成
- `alignment.csv`: 原始点云、pose、RGB 的时间戳对齐关系
- `prepare_metadata.json`: 准备参数和标定假设

运行：

```bash
.pixi/envs/default/bin/python -m multimodal_nvs.data.prepare_bench2drive_sequence \
  --raw-sequence "$RAW_SEQ" \
  --output-sequence "$PREP_SEQ" \
  --calibration-json configs/calibration/bench2drive_approximate_calibration.json
```

这一步不会修改原始数据，只会写入 `prepared/sequence_0013`。

重要：示例 JSON 仍是假设标定，因为原始数据目录里没有真实相机内参和 LiDAR-to-camera 外参：

- RGB 水平 FOV 假设为 `69` 度
- LiDAR-to-camera 使用 `x-forward` 且平移为零

该外参同时用于点云投影和把 FAST-LIO LiDAR pose 转成 camera pose，避免把 LiDAR 前进误解为相机水平移动。拿到真实标定后只需替换 JSON 中的 `K`、`distortion` 和 `T_camera_lidar`，再重新生成 prepared data、depth 和视频。

真实标定请复制并填写 `configs/calibration/bench2drive_measured_calibration.template.json`；字段定义、正反外参方向、时间偏移符号和校验命令见 `CALIBRATION_GUIDE.md`。

## 4. 生成 dense depth

GEN3C 输入需要每个有效 10Hz frame 的 dense depth：`depth/000002_pred_depth.npy` 等。当前自采点云是 7 列 float32，因此使用 `--points-format vod7`。

目标分辨率使用本次运行的 `704 x 1280`。`calib/*.txt` 中的内参对应原始 `1080 x 1920` RGB；depth predictor 使用 `--intrinsics-source-image-size 1080 1920` 自动缩放到输出分辨率，因此换成真实标定后不需要手工修改 `fx/fy/cx/cy`。

单帧测试命令：

```bash
.pixi/envs/default/bin/python predict_dense_depth.py \
  --points-bin "$PREP_SEQ/velodyne/000002.bin" \
  --calib-txt "$PREP_SEQ/calib/000002.txt" \
  --image-size 704 1280 \
  --points-format vod7 \
  --prediction-model kernel \
  --backend torch \
  --device cuda:0 \
  --intrinsics-source calib \
  --intrinsics-source-image-size 1080 1920 \
  --num-workers 0 \
  --no-progress \
  --output "$PREP_SEQ/depth/000002_pred_depth.npy"
```

全序列双卡生成命令：

```bash
.pixi/envs/default/bin/python - <<'PY' &
from pathlib import Path
from predict_dense_depth import main

seq = Path("/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS/prepared/sequence_0013")
bins = sorted((seq / "velodyne").glob("*.bin"))
for p in bins[0::2]:
    frame = p.stem
    out = seq / "depth" / f"{frame}_pred_depth.npy"
    if out.exists():
        continue
    main([
        "--points-bin", str(p),
        "--calib-txt", str(seq / "calib" / f"{frame}.txt"),
        "--image-size", "704", "1280",
        "--points-format", "vod7",
        "--prediction-model", "kernel",
        "--backend", "torch",
        "--device", "cuda:0",
        "--intrinsics-source", "calib",
        "--intrinsics-source-image-size", "1080", "1920",
        "--num-workers", "0",
        "--no-progress",
        "--output", str(out),
    ])
PY

.pixi/envs/default/bin/python - <<'PY' &
from pathlib import Path
from predict_dense_depth import main

seq = Path("/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS/prepared/sequence_0013")
bins = sorted((seq / "velodyne").glob("*.bin"))
for p in bins[1::2]:
    frame = p.stem
    out = seq / "depth" / f"{frame}_pred_depth.npy"
    if out.exists():
        continue
    main([
        "--points-bin", str(p),
        "--calib-txt", str(seq / "calib" / f"{frame}.txt"),
        "--image-size", "704", "1280",
        "--points-format", "vod7",
        "--prediction-model", "kernel",
        "--backend", "torch",
        "--device", "cuda:1",
        "--intrinsics-source", "calib",
        "--intrinsics-source-image-size", "1080", "1920",
        "--num-workers", "0",
        "--no-progress",
        "--output", str(out),
    ])
PY

wait
```

检查数量：

```bash
find "$PREP_SEQ/depth" -name '*_pred_depth.npy' | wc -l
find "$PREP_SEQ/poses" -name '*.json' | wc -l
find "$PREP_SEQ/images" -name '*.jpg' | wc -l
```

使用修正版时间对齐后，首个超出 pose 时间范围的 LiDAR frame 会被丢弃，具体数量以 `prepare_metadata.json` 为准：

- poses/velodyne: `501`（保留原始 frame id `000002`–`000502`）
- images: 每张时间范围内的真实 RGB 只出现一次
- depth: 应与 poses 数量一致

## 5. 先做 dry-run

dry-run 只检查 timeline、输入文件和分段，不加载 GEN3C 模型。

```bash
.pixi/envs/default/bin/python -m multimodal_nvs.inference.run_online_lidar_rgb_nvs \
  --sequence-dir "$PREP_SEQ" \
  --output-dir outputs/sequence_0013_dryrun \
  --height 704 \
  --width 1280 \
  --fps 10 \
  --rgb-hz 1 \
  --conditioning-mode cache-update \
  --cache-update-strategy chunked \
  --missing-lidar-policy error \
  --dry-run
```

dry-run 应显示不等长 RGB segment，并明确标记 `per-frame_lidar=False`：

- poses/depths 数量一致
- RGB anchor 没有重复源图像
- 每段通常包含 10 或 11 个 10Hz frame

## 6. 跑一个 segment 的 smoke test

实际推理必须使用 `torchrun`，不能直接用 `python`，因为 GEN3C 需要初始化 `torch.distributed`。

以下命令从 RGB/LiDAR 时间差较小的 segment 18 开始跑 3 段，并使用 `--num_steps 1` 检查横移、静止、CUDA 扩展和输出写入：

```bash
.pixi/envs/default/bin/torchrun --standalone --nproc_per_node=2 \
  --module multimodal_nvs.inference.run_online_lidar_rgb_nvs \
  --sequence-dir "$PREP_SEQ" \
  --output-dir outputs/sequence_0013_posefix_smoke \
  --height 704 \
  --width 1280 \
  --fps 10 \
  --rgb-hz 1 \
  --conditioning-mode cache-update \
  --cache-update-strategy chunked \
  --checkpoint_dir "$CKPT_DIR" \
  --num_gpus 2 \
  --num_steps 1 \
  --guidance 1.0 \
  --disable_prompt_encoder \
  --offload_diffusion_transformer \
  --offload_tokenizer \
  --start-segment 18 \
  --max-segments 3 \
  --save_buffer
```

输出文件：

```bash
outputs/sequence_0013_posefix_smoke/online_10hz_rgb1hz.mp4
outputs/sequence_0013_posefix_smoke/online_segments.json
outputs/sequence_0013_posefix_smoke/segments/
```

检查视频：

```bash
.pixi/envs/default/bin/python - <<'PY'
import cv2
p = "outputs/sequence_0013_posefix_smoke/online_10hz_rgb1hz.mp4"
cap = cv2.VideoCapture(p)
print("opened:", cap.isOpened())
print("width:", int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
print("height:", int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
print("fps:", cap.get(cv2.CAP_PROP_FPS))
print("frames:", int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
cap.release()
PY
```

## 7. 跑完整稳定版 Pipeline

这个命令复现 `sequence_0013_posefix_smoke` 已验证的非递归 pipeline，并运行完整 `sequence_0013`。先用 `--num_steps 1` 确认全链路；画质和运动细节会弱于高质量版本。

```bash
.pixi/envs/default/bin/torchrun --standalone --nproc_per_node=2 \
  --module multimodal_nvs.inference.run_online_lidar_rgb_nvs \
  --sequence-dir "$PREP_SEQ" \
  --output-dir outputs/sequence_0013_posefix_chunked \
  --height 704 \
  --width 1280 \
  --fps 10 \
  --rgb-hz 1 \
  --conditioning-mode cache-update \
  --cache-update-strategy chunked \
  --checkpoint_dir "$CKPT_DIR" \
  --num_gpus 2 \
  --num_steps 1 \
  --guidance 1.0 \
  --disable_prompt_encoder \
  --offload_diffusion_transformer \
  --offload_tokenizer
```

最终视频：

```bash
outputs/sequence_0013_posefix_chunked/online_10hz_rgb1hz.mp4
```

chunked 会把一个真实 RGB 间隔的 pose 重采样到模型的 121 帧，再按对应 pose 索引采回 10Hz 输出，不再把末位姿重复 110 次。每段只执行一次 diffusion，不会把中间生成帧递归喂回模型。这正是当前效果最好的路径。限制是段内只使用起始 RGB/LiDAR depth；判断最终结果时仍应查看 `online_10hz_rgb1hz.mp4`。

### 7.1 Framewise 仅用于诊断，不用于最终视频

```bash
.pixi/envs/default/bin/torchrun --standalone --nproc_per_node=2 \
  --module multimodal_nvs.inference.run_online_lidar_rgb_nvs \
  --sequence-dir "$PREP_SEQ" \
  --output-dir outputs/sequence_0013_posefix_framewise \
  --height 704 --width 1280 --fps 10 --rgb-hz 1 \
  --conditioning-mode cache-update \
  --cache-update-strategy framewise \
  --framewise-color-stabilization lab-moments \
  --framewise-color-strength 0.85 \
  --checkpoint_dir "$CKPT_DIR" --num_gpus 2 \
  --num_steps 1 --guidance 1.0 \
  --disable_prompt_encoder --offload_diffusion_transformer --offload_tokenizer \
  --resume
```

framewise 每个 `0.1 s` 的相邻 pose 都运行一次完整 121 帧模型轨迹，只取最后一帧，再把该生成帧同时作为下一轮 diffusion seed 和 Cache3D 纹理。一个 RGB interval 内约递归 10 次。实际 `sequence_0013_posefix_framewise_colorfix` 已确认：LAB colorfix 虽能约束全局颜色统计，但不能恢复纹理、局部对比度和语义细节，视频仍会逐帧变暗并降质。该命令只用于复现实验，不建议跑完整序列；代码默认策略已改为 `chunked`，colorfix 也默认关闭。

## 8. 跑高质量版本

高质量版本把 `--num_steps` 提高，例如 `35`。耗时会显著增加。

```bash
.pixi/envs/default/bin/torchrun --standalone --nproc_per_node=2 \
  --module multimodal_nvs.inference.run_online_lidar_rgb_nvs \
  --sequence-dir "$PREP_SEQ" \
  --output-dir outputs/sequence_0013_posefix_chunked_steps35 \
  --height 704 \
  --width 1280 \
  --fps 10 \
  --rgb-hz 1 \
  --conditioning-mode cache-update \
  --cache-update-strategy chunked \
  --checkpoint_dir "$CKPT_DIR" \
  --num_gpus 2 \
  --num_steps 35 \
  --guidance 1.0 \
  --disable_prompt_encoder \
  --offload_diffusion_transformer \
  --offload_tokenizer
```

输出：

```bash
outputs/sequence_0013_posefix_chunked_steps35/online_10hz_rgb1hz.mp4
```

## 9. 常见问题

### 9.1 为什么不能直接用 python 跑推理

`multimodal_nvs.inference.run_online_lidar_rgb_nvs` 在实际 GEN3C 推理时会初始化分布式环境。直接运行：

```bash
.pixi/envs/default/bin/python -m multimodal_nvs.inference.run_online_lidar_rgb_nvs ...
```

会因为缺少 `RANK`、`WORLD_SIZE` 等环境变量而失败。实际生成时应使用：

```bash
.pixi/envs/default/bin/torchrun --standalone --nproc_per_node=2 --module multimodal_nvs.inference.run_online_lidar_rgb_nvs ...
```

### 9.2 为什么 segments 里很多片段看起来静止

`segments/*.mp4` 是 GEN3C 的 121 帧内部模型窗口。chunked 会从中按目标 pose 索引采样，framewise 只取最后的目标视角；它们不是最终的 10Hz 时间线。请查看最终的：

```bash
outputs/.../online_10hz_rgb1hz.mp4
```

### 9.3 为什么最终视频也可能运动不明显

常见原因：

- `--num_steps 1` 是快速预览，生成运动和细节较弱。
- 10Hz 相邻 pose 位移本来很小，本序列中位数约为 `0.0078m/frame`。
- 当前使用的是假设相机内参和 LiDAR-to-camera 外参，标定不准会削弱几何控制。
- 1Hz RGB anchor 本身变化较慢，模型容易锁住 anchor 外观。

### 9.4 为什么 framewise 会逐帧变暗或对比度过高

framewise 会把第 `t` 帧生成图同时作为第 `t+1` 帧的 diffusion seed 和 3D cache 纹理；单次推理的曝光、色度、局部对比度和纹理误差会在约 10 次递归反馈中累计。每个 0.1 秒 pose step 还被拉伸为一次完整 121 帧生成，时间尺度与模型窗口不匹配。`lab-moments` 只能匹配全局 LAB 均值/标准差，不能恢复已经丢失的细节；提高 `num_steps` 也不消除递归机制。最终视频请使用默认 `chunked`。

### 9.5 如何确认输入数量

```bash
find "$PREP_SEQ/velodyne" -name '*.bin' | wc -l
find "$PREP_SEQ/poses" -name '*.json' | wc -l
find "$PREP_SEQ/depth" -name '*_pred_depth.npy' | wc -l
find "$PREP_SEQ/images" -name '*.jpg' | wc -l
```

### 9.6 如何看输出视频元信息

环境里可能没有 `ffprobe`，可以用 OpenCV：

```bash
.pixi/envs/default/bin/python - <<'PY'
import cv2
p = "outputs/sequence_0013_posefix_chunked/online_10hz_rgb1hz.mp4"
cap = cv2.VideoCapture(p)
print("opened:", cap.isOpened())
print("width:", int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
print("height:", int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
print("fps:", cap.get(cv2.CAP_PROP_FPS))
print("frames:", int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
cap.release()
PY
```

## 10. 一条命令式流程摘要

```bash
cd /inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS

RAW_SEQ=/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/datasets/bench2drive_2026_7_30/sequence_0013
PREP_SEQ=/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS/prepared/sequence_0013_posefix
CKPT_DIR=/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/models

.pixi/envs/default/bin/python -m multimodal_nvs.data.prepare_bench2drive_sequence \
  --raw-sequence "$RAW_SEQ" \
  --output-sequence "$PREP_SEQ" \
  --calibration-json configs/calibration/bench2drive_approximate_calibration.json

# 然后按第 4 节生成所有 dense depth。

.pixi/envs/default/bin/python -m multimodal_nvs.inference.run_online_lidar_rgb_nvs \
  --sequence-dir "$PREP_SEQ" \
  --output-dir outputs/sequence_0013_dryrun \
  --height 704 \
  --width 1280 \
  --fps 10 \
  --rgb-hz 1 \
  --conditioning-mode cache-update \
  --cache-update-strategy chunked \
  --missing-lidar-policy error \
  --dry-run

.pixi/envs/default/bin/torchrun --standalone --nproc_per_node=2 \
  --module multimodal_nvs.inference.run_online_lidar_rgb_nvs \
  --sequence-dir "$PREP_SEQ" \
  --output-dir outputs/sequence_0013_posefix_chunked \
  --height 704 \
  --width 1280 \
  --fps 10 \
  --rgb-hz 1 \
  --conditioning-mode cache-update \
  --cache-update-strategy chunked \
  --checkpoint_dir "$CKPT_DIR" \
  --num_gpus 2 \
  --num_steps 1 \
  --guidance 1.0 \
  --disable_prompt_encoder \
  --offload_diffusion_transformer \
  --offload_tokenizer
```

## 11. 实验性在线 10Hz Warp + Refiner

新增的 `multimodal_nvs.refinement.run_online_warp_refiner` 不调用 Cosmos 121 帧生成器，而是使用最新真实 RGB anchor、最近两张生成 RGB，以及每帧真实 10Hz LiDAR depth/pose 做当前视角 warp，再只修复低置信区域。它与原 GEN3C runner 相互独立。

双 4090 geometry smoke test：

```bash
CUDA_VISIBLE_DEVICES=0,1 .pixi/envs/default/bin/python \
  -m multimodal_nvs.refinement.run_online_warp_refiner \
  --sequence-dir "$PREP_SEQ" \
  --output-dir outputs/sequence_0013_warp_smoke \
  --height 704 --width 1280 --fps 10 \
  --start-frame 000189 --max-frames 12 \
  --warp-device cuda:0 --refiner none --save-debug
```

完整架构、OpenCV/diffusers baseline、自定义 depth-conditioned refiner 接口和训练数据要求见 `docs/design/ONLINE_WARP_REFINER.md`。
