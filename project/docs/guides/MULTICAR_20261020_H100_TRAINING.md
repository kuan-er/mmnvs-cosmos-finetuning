# multi-car 2026-10-20：真实 10Hz RGB 的 H100 训练

## 结论

这批数据应按真实约 10Hz RGB 训练，不使用旧的 1Hz RGB + RAFT 伪监督路径。统一入口是：

```bash
cd /inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS
bash scripts/train/train_multicar_20261020_real10hz_h100.sh
```

默认流程依次恢复 ZIP、生成 prepared 数据、为每个对齐帧生成 depth、缓存 latent，并在单卡
H100 上训练 LoRA。条件输入固定为 1Hz 真实 RGB 与逐帧 10Hz LiDAR depth；10Hz RGB 全部
作为监督 target。

## 数据审计结果

数据源：

```text
/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/datasets/multi-car_scence_test/2026_10_20.zip
```

本地文件的大小 `3619504128` bytes、SHA-256
`a7f4486efc3ea15899c142b8defcb5eae68e74f63ec53341588c18a4d1449cbb`
都与 Hugging Face 远端元数据一致。但远端 ZIP 自身没有 central directory，并在
`sequence_0005/images` 中途结束，不是本地下载不完整。

`extract_multicar_archive.py` 使用 7-Zip 的 local-header 扫描，只恢复并逐文件验证满足
121 帧窗口要求的序列：

| sequence | RGB | LiDAR | pose | RGB 中位周期 |
|---|---:|---:|---:|---:|
| sequence_0000 | 148 | 148 | 148 | 0.100 s |
| sequence_0001 | 150 | 149 | 149 | 0.100 s |
| sequence_0002 | 147 | 147 | 147 | 0.100 s |
| sequence_0003 | 150 | 150 | 150 | 0.100 s |
| sequence_0004 | 148 | 148 | 147 | 0.100 s |

`sequence_0005` 只有 137 个 RGB local entry，没有 LiDAR 和 pose，会被明确排除。原始
`metadata.json` 中 `camera_frequency: 1` 是陈旧字段；文件时间戳证实 RGB 是约 10Hz。
实际恢复目录位于 `datasets/multi-car_scence_test/recovered_sequences`，逐文件验证
已通过。CPU 转换后保留 733 张已对齐 RGB，没有损坏 NPZ 或断链软链接。

## 标定与数据转换

标定文件为：

```text
configs/calibration/multicar_20261020_calibration.json
```

它使用归档内的 `fx=1920, fy=1080, cx=960, cy=540`，并将原始外参平移从毫米转为米、
camera-body 轴转为 OpenCV optical 轴。可恢复序列的 RGB 与最近 LiDAR 已近同步，因此全局
时间偏移设为 `0ms`；不要套用旧 `sequence_0151` 的 `-56ms`。当前 distortion 仍未实测，
正式实验前应抽查点云投影覆盖。

转换后目录：

```text
prepared/multicar_20261020_real10hz/
  sequence_0000/
    images/*.jpg
    poses/*.json
    velodyne/*.bin
    calib/*.txt
    depth/*_pred_depth.npy
    alignment.csv
    prepare_metadata.json
```

## 分阶段运行

在当前 CPU 节点可运行：

```bash
STAGE=extract bash /inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS/scripts/train/train_multicar_20261020_real10hz_h100.sh
STAGE=prepare bash /inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS/scripts/train/train_multicar_20261020_real10hz_h100.sh
```

在共享文件系统的 H100 节点运行：

```bash
STAGE=depth bash /inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS/scripts/train/train_multicar_20261020_real10hz_h100.sh
STAGE=cache bash /inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS/scripts/train/train_multicar_20261020_real10hz_h100.sh
STAGE=train bash /inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS/scripts/train/train_multicar_20261020_real10hz_h100.sh
```

也可以一次执行并保存日志：

```bash
nohup bash /inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS/scripts/train/train_multicar_20261020_real10hz_h100.sh \
  > /inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS/logs/train_multicar_20261020_h100.log 2>&1 &
tail -f /inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS/logs/train_multicar_20261020_h100.log
```

## 默认训练配置

| 项目 | 值 |
|---|---|
| 基础模型 | Gen3C-Cosmos-7B |
| 输入条件 | 1Hz 真实 RGB + 10Hz LiDAR depth |
| 监督目标 | 121 张真实约 10Hz RGB |
| pseudo RGB | 不使用 |
| `model_fps` | 10 |
| 分辨率 | 352×640 |
| LoRA rank | 16 |
| 学习率 | 5e-5 |
| steps | 5000 |
| clip stride | 4 个 RGB 帧 |
| 划分 | 完整 sequence 级 80/20，避免跨序列和相邻帧泄漏 |
| validation | 最多 4 个 clip，每 250 step |
| checkpoint | 每 500 step，另存 best/last |
| 初始化 | 原始 Gen3C base，不加载旧的 1Hz/单序列 adapter |

当前数据在 `seed=42` 下的确定性划分为：

- train：`sequence_0000/0001/0002/0004`，28 个 clip；
- validation：`sequence_0003`，从 8 个可用 clip 中固定抽取 4 个；
- depth 阶段为全部 733 个对齐 RGB/LiDAR 帧生成 depth；缺少任何窗口内 depth 都会拒绝训练。

可用环境变量覆盖，例如：

```bash
LORA_RANK=32 STEPS=8000 LR=3e-5 CLIP_STRIDE=2 \
  bash scripts/train/train_multicar_20261020_real10hz_h100.sh
```

同一 `OUTPUT_DIR` 会自动续训 `adapter_last.pt`，但脚本会先核对关键参数。改变 rank、窗口或
stride 时必须使用新的 `OUTPUT_DIR`，因为 latent manifest 和 checkpoint 不兼容。

## Pipeline 的准确边界

训练目标是 121 张实拍约 10Hz RGB，且使用对应 pose。Gen3C 的两个 geometry buffer 分别
承载“最近一张 1Hz 真实 RGB anchor 的 depth-aware warp”和“当前帧 10Hz metric LiDAR
depth 的三通道编码”。训练和推理共用同一个 condition builder；首帧-only depth、递归
framewise feedback 和缺失 LiDAR 的 hold-last 路径均已删除。

## 训练完成后生成运动片段视频

在 H100 节点进入仓库，运行：

```bash
cd /inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS
bash scripts/eval/validate_multicar_20261020_motion_clip_h100.sh
```

脚本默认从 `train` split 的实际训练 manifest 中选择首尾相机位移最大的 121 帧窗口。当前
数据会选择约 12 秒、净位移约 0.89 m 的运动片段；`validation` split 对应的
`sequence_0003` 近似静止，因此不适合展示运动效果。脚本使用 `adapter_best.pt`，输出纯生成
视频、10Hz RGB 真值、双栏对比、误差三栏视频和逐帧指标。

常用覆盖参数：

```bash
# 更快预览
NUM_STEPS=10 bash scripts/eval/validate_multicar_20261020_motion_clip_h100.sh

# 指定某个 manifest clip
CLIP_NAME=train_sequence_0004_000014_000134 \
  bash scripts/eval/validate_multicar_20261020_motion_clip_h100.sh

# 使用指定 checkpoint
LORA_CHECKPOINT=outputs/multicar_20261020_rgb1hz_lidar10hz_lora_r16/adapter_step_05000.pt \
  bash scripts/eval/validate_multicar_20261020_motion_clip_h100.sh
```

默认输出根目录为 `outputs/multicar_20261020_video_eval/`。这里生成的是与本次 121 帧训练
匹配的完整窗口：每秒读取真实 RGB anchor，每 0.1 秒读取真实 LiDAR depth，并用
`--keep-generated-anchors` 防止真实 RGB 直接覆盖生成结果。

## 仅使用 sequence_0004 训练

如果其他序列质量不足，可使用独立的 seq4 启动脚本。它读取：

```text
/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/datasets/multi-car_scence_test/recovered_sequences/sequence_0004
```

默认使用 seq4 的全部 7 个完整 121 帧滑窗、LoRA rank 128、学习率 `3e-5`。输入条件严格
模拟部署：每 10 帧使用一张真实 RGB（1Hz），每一帧使用对应真实 LiDAR dense depth
（10Hz）；全部 10Hz RGB 只作为监督 target。由于单条序列只有约 146 张对齐 RGB，无法
构造互不重叠的 121 帧 train/validation；validation 是训练窗口的重叠副本，只用于监控拟合
情况，不能作为跨场景泛化指标。

```bash
nohup bash /inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS/scripts/train/train_multicar_sequence_0004_real10hz_h100.sh \
  > /inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS/logs/train_multicar_sequence_0004_h100.log 2>&1 &
```

默认输出目录：

```text
outputs/multicar_20261020_sequence_0004_perframe_lidar_v1_lora_r128
```

新输出目录与旧实验隔离，不能从 `multicar_20261020_sequence_0004_real10hz_lora_r128`
续训。首次运行的 `depth` 阶段会把 seq4 的全部对齐帧补齐为 dense depth。

Gen3C 的两个 geometry buffer 分别承载“最近真实 RGB anchor 的 depth-aware warp”和“当前
帧 metric LiDAR depth 的三通道确定性编码”。后一支不读取中间 10Hz RGB，因此不会把监督
目标泄漏到输入；训练和评测共同调用同一个 condition builder。

脚本每 100 step 更新 `adapter_last.pt`，每 500 step 保存一个不可覆盖的
`adapter_step_*.pt`。中断后用同一命令重启，会自动核对参数并从 `adapter_last.pt` 续训。

### seq4 靠后片段的视频评测

训练完成后运行：

```bash
bash /inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS/scripts/eval/validate_multicar_sequence_0004_late_clip_h100.sh
```

该脚本固定评测 seq4 最靠后的完整窗口 `000026→000146`，共 121 帧、约 12 秒，默认加载
`adapter_best.pt`。模型条件包含 13 张真实 RGB（000026、000036、……、000146）以及
121 张逐帧 LiDAR depth；`--keep-generated-anchors` 只防止 GT 直接覆盖输出，不会移除这些
输入条件。输出包括纯生成视频、10Hz RGB 真值、双栏对比、生成/真值/误差三栏视频，以及
MSE、MAE、PSNR 逐帧指标。默认输出根目录为：

```text
outputs/multicar_20261020_sequence_0004_perframe_lidar_v1_video_eval
```

该窗口属于训练数据，因此结果用于观察拟合质量，不代表未见序列泛化能力。
