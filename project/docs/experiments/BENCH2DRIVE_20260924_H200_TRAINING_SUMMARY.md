# Bench2Drive 2026-09-24 数据与 H200 训练工作总结（历史记录）

> 本文中的首帧-depth、pseudo-RGB 以及已删除的 online10hz 启动脚本只记录过去实验，不能
> 用于当前 pipeline。当前代码强制使用真实 RGB target 与逐帧真实 LiDAR depth。

## 1. 任务目标

项目目标是使用约 10 Hz LiDAR、FAST-LIO 位姿和约 1 Hz RGB，生成 10 Hz RGB。此次工作针对新采集的数据：

```text
/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/datasets/Bench2Drive_Data_26_9_24
```

完成了数据检查、批量 prepared 数据构建、LiDAR anchor depth 生成、单卡 H200 LoRA 训练脚本编写，以及损坏 RGB 文件的容错处理。

## 2. 已阅读的项目上下文

训练方案是在阅读以下两份现有总结后确定的：

```text
local_notes/CONTEXT_SUMMARY.md（本地记录，不提交）
docs/guides/CURRENT_TRAINING_DETAILS.md
```

主要沿用当前 Gen3C-Cosmos-7B 几何条件 LoRA 方案：基础模型冻结，只训练 Transformer full-attention/cross-attention 中 Q/V 投影的 rank-8 LoRA，共 6,651,904 个可训练参数。

## 3. 新数据检查结果

解压后的实际数据位于：

```text
datasets/Bench2Drive_Data_26_9_24/dataset
```

初步检查结果：

- 95 个 `sequence_*` 目录。
- 1,862 张原始 RGB。
- 约 21.6k 帧 LiDAR/pose。
- 元数据标明相机频率仍为 1 Hz，LiDAR 频率为 10 Hz。
- 94 份可见的原始标定文件内容一致。
- 点云文件符合现有代码要求的 `7 × float32` 格式。
- `sequence_0002` 没有 RGB。
- `sequence_0103` 和 `sequence_0143` 分别只有 2、3 张 RGB。
- 默认训练要求每段至少有 9 张 RGB，因此脚本预计使用 92 个有效序列。

由于这批数据仍然只有 1 Hz RGB，它不能提供真实 10 Hz RGB 监督。当前训练是基于真实 1 Hz RGB 的场景外观和几何 LoRA 适配，不应描述为有真实 10 Hz target 的监督训练。

## 4. 标定选择

当前批处理使用：

```text
configs/calibration/bench2drive_20260812_calibration_trial.json
```

原因是新数据中的原始内参和外参文件与此前 2026-08-12 数据一致。该 JSON 已完成：

- 外参平移从毫米转换为米。
- 将原 x-forward camera body 坐标转换为 OpenCV optical 坐标。
- 使用 `fx=1920, fy=1080, cx=960, cy=540`。

该标定仍是 trial 标定，并未经过严格投影验收。拿到实测标定后，应通过 `CALIBRATION_JSON` 指定新文件，并使用新的 `PREP_ROOT` 和 `OUTPUT_DIR`，不能复用已有 depth/latent。

## 5. H200 训练脚本

新增脚本：

```text
scripts/train/train_bench2drive_20260924_h200.sh
```

脚本支持以下阶段：

```text
STAGE=all       # prepare、depth、train 全部执行
STAGE=prepare   # 只生成 prepared 数据
STAGE=depth     # 只生成 RGB anchor depth
STAGE=train     # 只训练
```

默认训练配置：

| 项目 | 设置 |
|---|---|
| GPU | 单卡 H200，`torchrun --nproc_per_node=1` |
| 基础模型 | Gen3C-Cosmos-7B |
| 训练目标 | 连续 9 张真实约 1 Hz RGB |
| 分辨率 | 352×640 |
| LoRA rank | 8 |
| 学习率 | `1e-4` |
| steps | 5,000 |
| clip stride | 4 |
| validation | 每 500 step |
| checkpoint | 每 500 step |
| train/validation | 按完整 sequence 约 80%/20% 划分 |
| 初始化 adapter | `outputs/sequence_0016_lora_r8/adapter_best.pt` |
| 断点续训 | 自动使用输出目录中的 `adapter_last.pt` |

按原始 RGB 数量估算，固定随机种子 42 时约为：

- 74 个训练序列、18 个验证序列。
- 约 256 个训练 clip、56 个验证 clip。

实际数量应以训练输出目录中的 `dataset_manifest.json` 为准，因为 prepare 阶段还会执行时间范围过滤、唯一 RGB anchor 对齐和损坏文件过滤。

## 6. 多序列训练支持

修改了：

```text
multimodal_nvs/training/train_gen3c_lora.py
```

原实现只能读取一个 prepared sequence。如果直接把多个 sequence 的图片拼成一条文件序列，窗口可能跨越两段独立驾驶数据，产生不存在的相机轨迹。

新增逻辑包括：

- `--sequence-dir` 可以指向单个 prepared sequence，也可以指向包含多个 prepared sequence 的根目录。
- 每个训练 clip 保存所属 sequence，不允许跨 sequence 切窗。
- 多序列输入时按完整 sequence 划分 train/validation。
- 固定随机种子保证划分可复现。
- manifest 保存每个 sequence 的 prepared metadata 哈希。
- 不足 9 张有效 RGB 的 sequence 会被记录为 skipped。
- 单序列训练仍保留原有的连续时间 75%/25% 划分行为。
- 移除了验证循环中一次重复的 loss 计算，避免验证开销翻倍。

## 7. 批量 prepare 与 depth 行为

训练脚本会对每个有效原始 sequence 执行：

```bash
.pixi/envs/default/bin/python -m multimodal_nvs.data.prepare_bench2drive_sequence \
  --raw-sequence <raw_sequence> \
  --output-sequence <prepared_sequence> \
  --calibration-json configs/calibration/bench2drive_20260812_calibration_trial.json
```

prepared 数据写入：

```text
prepared/bench2drive_20260924_all/<sequence_name>
```

随后只为真实 RGB anchor 生成 LiDAR dense depth：

```bash
.pixi/envs/default/bin/python -m multimodal_nvs.data.prepare_anchor_depths \
  --sequence-dir <prepared_sequence> \
  --rank 0 --world-size 1
```

脚本具有幂等行为：

- 已存在 `prepare_metadata.json` 的 sequence 会被复用。
- 已存在的 anchor depth 会被跳过。
- 已存在 `adapter_last.pt` 时自动断点续训。

## 8. `sequence_0115` 损坏 RGB 问题

首次批量 prepare 在 `sequence_0115` 中断，错误为：

```text
zipfile.BadZipFile: File is not a zip file
```

检查发现 14 张 RGB 中有 3 张连续损坏：

```text
1970_01_01_08_53_02_675.npz  # 不是有效 ZIP/NPZ
1970_01_01_08_53_03_676.npz  # 不是合法 NPZ 内容
1970_01_01_08_53_04_712.npz  # image.npy CRC-32 错误
```

其余 11 张 RGB 正常，仍满足 9 帧训练窗口要求。

为此修改了：

```text
multimodal_nvs/data/prepare_bench2drive_sequence.py
```

新增行为：

- prepare 开始时逐张读取并验证 RGB NPZ。
- 检查 NPZ 格式、`image` key、CRC、图像形状和 `uint8` 类型。
- 损坏帧会输出明确 warning 并被跳过。
- 损坏文件路径和异常原因写入 `prepare_metadata.json` 的 `invalid_rgb_files`。
- 如果一个 sequence 没有任何有效 RGB，才终止该 sequence 的准备。

修复后已重新完成 `sequence_0115`：

```text
有效 LiDAR/pose 帧：149
有效 RGB anchor：11
无效 RGB：3
```

输出目录：

```text
prepared/bench2drive_20260924_all/sequence_0115
```

不需要删除此前已经完成的 `sequence_0001–0114`。重新运行总脚本会复用已有结果并继续处理后续 sequence。

## 9. 推荐运行命令

在挂载相同共享文件系统的 H200 节点上运行：

```bash
cd /inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS

nohup bash scripts/train/train_bench2drive_20260924_h200.sh \
  >> logs/train_bench2drive_20260924_h200.log 2>&1 &
```

查看进度：

```bash
tail -f logs/train_bench2drive_20260924_h200.log
```

分阶段执行：

```bash
STAGE=prepare bash scripts/train/train_bench2drive_20260924_h200.sh
STAGE=depth bash scripts/train/train_bench2drive_20260924_h200.sh
STAGE=train bash scripts/train/train_bench2drive_20260924_h200.sh
```

从基础模型创建全新 LoRA，而不是使用旧 adapter 初始化：

```bash
INIT_ADAPTER="" bash scripts/train/train_bench2drive_20260924_h200.sh
```

增加总训练步数：

```bash
STEPS=10000 bash scripts/train/train_bench2drive_20260924_h200.sh
```

## 10. 输出位置

默认 prepared 根目录：

```text
prepared/bench2drive_20260924_all
```

默认训练输出：

```text
outputs/bench2drive_20260924_all_lora_r8
```

重点检查：

```text
dataset_manifest.json
training_metrics.json
training_summary.json
adapter_best.pt
adapter_last.pt
adapter_step_*.pt
train.log
```

## 11. 已完成的检查

- `scripts/train/train_bench2drive_20260924_h200.sh` 已通过 `bash -n`。
- training、Bench2Drive preparation 和 anchor-depth 模块已通过 Python 编译检查。
- 多序列 manifest 已验证不会生成跨 sequence clip。
- H200 脚本使用单进程 NCCL/DDP 启动方式。
- Hugging Face 和通用缓存目录已指向项目内可写路径，避免使用不可写的 `/root/.cache`。
- `sequence_0115` 的损坏 RGB 过滤及重新 prepare 已实际运行通过。

## 12. 当前限制

1. 新数据没有真实 10 Hz RGB target，因此当前 LoRA 不能直接学习真实 10 Hz 中间帧监督。
2. 9 张约 1 Hz RGB 的训练时间分布与 121 帧/10 Hz 推理仍存在差异，需要通过最终视频评估。
3. 当前 trial 标定尚未完成严格几何验收，标定误差会直接影响 warp、depth 和训练质量。
4. 当前稳定的 chunked 推理每个 RGB interval 只使用起始 anchor depth，不是段内逐帧融合 10 Hz LiDAR depth。
5. validation loss 改善只代表固定噪声 latent denoising 指标改善，不能替代视频质量和几何一致性验收。

## 13. 训练 checkpoint 视频验证

新增单卡 H200 视频验证脚本：

```text
scripts/eval/validate_bench2drive_ckpt_video_h200.sh
```

默认行为：

- 从 `dataset_manifest.json` 自动选择第一个训练集 sequence（当前为 `sequence_0001`）。
- 优先使用 `adapter_best.pt`，没有 best 时回退到 `adapter_last.pt`。
- 要求存在 `training_summary.json`，避免误把未完成训练的中间权重当成最终结果。
- 使用经过人工验证较稳定的 `chunked` 推理策略。
- 使用单卡 H200、704×1280、10 fps、5 个去噪 step。
- 默认从 `sequence_0001` 的 segment 8 开始生成 10 个 RGB segments，约 10 秒视频。该窗口对应 frame `000088–000190`，10 个 interval 总路径约 0.94 m、累计旋转约 16.1°；原 segment 0 开始的前 7 个 interval 基本静止，因此不再使用。
- 输出 `online_10hz_rgb1hz.mp4` 和 `run.log`。

训练完成后执行：

```bash
bash scripts/eval/validate_bench2drive_ckpt_video_h200.sh
```

生成完整 sequence：

```bash
MAX_SEGMENTS=0 bash scripts/eval/validate_bench2drive_ckpt_video_h200.sh
```

提高生成质量：

```bash
NUM_STEPS=20 MAX_SEGMENTS=10 bash scripts/eval/validate_bench2drive_ckpt_video_h200.sh
```

验证指定训练 sequence 或 checkpoint：

```bash
SEQUENCE_NAME=sequence_0016 \
LORA_CHECKPOINT=/absolute/path/to/adapter_step_05000.pt \
bash scripts/eval/validate_bench2drive_ckpt_video_h200.sh
```

### H200 离线模型缓存

H200 节点无法访问 Hugging Face。验证脚本会强制使用共享缓存：

```text
MultiModalNVS/.hf_cache
```

当前所需的额外 MoGe checkpoint 已存在：

```text
.hf_cache/models--Ruicheng--moge-vitl/
└── snapshots/ad326bfb61facd6c52b5a825bc1e34d7c97d9672/model.pt
```

实际 blob 大小为 1,256,823,446 bytes，SHA-256 为：

```text
da96b09a0485a3c45a5aa455e67743c8b4efc4dd8437c1f2aa93c2b4303d957f
```

脚本显式设置 `HF_HUB_CACHE`、`HUGGINGFACE_HUB_CACHE`、`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1` 和 `DIFFUSERS_OFFLINE=1`。运行前还会用 `local_files_only=True` 检查 MoGe 文件，因此不会在 H200 上尝试联网。

## 14. 10 Hz RGB 伪监督修正（2026-09-26）

旧训练使用 9 张连续真实 RGB，但这些图像实际约为 1 Hz；推理则把每个 1 秒区间扩展成 121 个模型帧，再抽取约 10 帧。旧训练还有 `fps=1`、推理 `fps=10` 的条件不一致。因此，它主要学到的是 1 Hz 图像变化，而不是 10 Hz 连续运动。

对已生成视频做稠密光流统计后，真实 RGB 边界处的中位运动量约为段内生成帧的 19.1 倍，确认了“约每 10 帧才动一次”并非播放器问题。

新增训练脚本：

```text
scripts/train/train_bench2drive_20260924_online10hz_h200.sh
```

修正方案：

- 每个训练 clip 使用 13 张真实 1 Hz RGB，覆盖 12 秒。
- 用双向 RAFT 光流在相邻真实 RGB 之间补 9 张图，形成 121 帧、10 Hz 伪监督。
- 第 0、10、20、…、120 帧保留真实 RGB，插帧不会覆盖真实锚点。
- 同一个窗口中的相机轨迹也重采样为 121 帧，Gen3C 的 FPS 条件设为 10。
- 不加载任何旧 LoRA；直接从原始 `Gen3C-Cosmos-7B/model.pt` 创建全新的 rank-8 LoRA，避免继承错误的 1 Hz 训练结果。
- 新结果写入独立目录 `outputs/bench2drive_20260924_online10hz_raft_lora_r8_from_base`，不会覆盖或读取旧实验 checkpoint。
- 只有该新目录已经生成 `adapter_last.pt` 时才会续训，并且只续训这个 10 Hz 实验自身的状态。
- 验证只固定抽取 16 个 held-out clip，避免 121 帧验证耗时失控。

RAFT 官方权重已预下载至共享存储，H200 不需要联网：

```text
/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/models/torchvision/raft_large_C_T_SKHT_V2-ff5fadd5.pth
```

SHA-256：

```text
ff5fadd56d26b40647388883af1547351ea17868b765c05b27231e72dd16a322
```

在 H200 上运行：

```bash
cd /inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS
bash scripts/train/train_bench2drive_20260924_online10hz_h200.sh
```

也可以先只生成 latent cache，再开始训练：

```bash
STAGE=cache bash scripts/train/train_bench2drive_20260924_online10hz_h200.sh
STAGE=train bash scripts/train/train_bench2drive_20260924_online10hz_h200.sh
```

新模型训练完成后生成运动片段：

```bash
TRAIN_OUTPUT=/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS/outputs/bench2drive_20260924_online10hz_raft_lora_r8_from_base \
RGB_INTERVALS_PER_REQUEST=12 \
bash scripts/eval/validate_bench2drive_ckpt_video_h200.sh
```

验证推理会把最多 12 个连续 1 Hz RGB interval 合并为一次 121 帧请求，不再每隔 1 秒重启一次生成。由于真实 RGB 间隔对应的 pose 数并不总是恰好 10，该方案显著缩小了训练/推理时间尺度差异，但不能视为严格逐帧一致；详细审计见下一节。

注意：RAFT 插帧仍是伪标签，遮挡、新出现区域和大位移可能产生错误。它能显著缓解旧训练的时间尺度错误，但当前实现仍存在下一节列出的窗口和轨迹差异，也不能替代真实同步采集的 10 Hz RGB；最终仍应比较新旧 checkpoint 的视频连续性、锚点处跳变量和感知质量。

## 15. 训练与推理一致性审计（2026-09-26）

### 15.1 结论

当前训练和推理已经在核心模型接口上基本对齐，但**尚未严格一致**。已经对齐的是 121 帧 latent 形状、10 fps 条件、首帧 RGB/depth 条件、Cache3D 几何编码、坐标变换和空文本条件；仍有实际 pose 时间轴、窗口时长、空间分辨率、CFG 和条件帧噪声等差异。

因此，当前配置比旧的“9 帧/1 Hz 训练、121 帧/10 Hz 推理”明显合理，但不能把它描述为完全 inference-matched training。

### 15.2 已经一致的部分

| 项目 | 训练 | 推理 | 结论 |
|---|---|---|---|
| Gen3C 模型帧数 | 121 pixel frames，对应 16 latent frames | 每次请求固定生成 121 pixel frames | 一致 |
| FPS 条件 | `model_fps=10` | `fps=10` | 一致 |
| 视频条件 | 第一个 latent 为条件区域 | 单张起始 RGB 编码为第一个条件 latent | 一致 |
| 几何缓存类型 | `Cache3D_Buffer(frame_buffer_max=2)` | `Cache3D_Buffer`，模型配置 `frame_buffer_max=2` | 一致 |
| 几何种子 | clip 第一张真实 RGB、对应 depth/mask 和 W2C/K | request 第一张真实 RGB、对应 depth/mask 和 W2C/K | 一致 |
| depth 过滤 | `filter_points_threshold=0.05` | `filter_points_threshold=0.05` | 一致 |
| cache 图像噪声 | `noise_aug_strength=0.0` | `noise_aug_strength=0.0` | 一致 |
| 前景 masking | 关闭 | 关闭 | 一致 |
| 位姿坐标约定 | `mapToCamera`、`opencv`、relative、Gen3C world axes | 相同 | 一致；推理相对整段首帧、训练相对 clip 首帧，但 Cache 渲染只依赖相对变换，理论等价 |
| 相机内参 | 对 RGB anchor 的 K 重采样；本数据每个 sequence 的标定完全相同 | request 内重复起始 K | 对当前数据等价 |
| 文本条件 | 直接输入全零 `1×512×1024` embedding | `--disable_prompt_encoder` 使用 DummyT5 全零 embedding | 一致 |
| LoRA 加载 | 原始 Gen3C 基座上创建全新 rank-8 LoRA | 原始基座加载训练输出的同一 LoRA config/state | 一致 |
| RAFT | 仅用于构造训练伪标签 | 推理不使用 RAFT | 这是 teacher/pseudo-label 设计，不属于接口不一致 |

### 15.3 尚未一致的部分

#### 1. 训练和推理使用的 pose 时间轴不同

训练每个 clip 只读取 13 个真实 RGB anchor 对应的 1 Hz pose，再把这 13 个 pose 插值为 121 帧。推理读取该区间内的完整约 10 Hz pose，再将完整 pose 序列重采样为 121 帧。

对 612 个 manifest clip 做了数值比较：

- 正常运动 clip（完整轨迹长度小于 10 m）共 528 个。
- 在这些正常 clip 上，两种轨迹的逐模型帧平移误差中位数约为 0.0038 m。
- 正常 clip 的“单 clip 最大平移误差”的 95 分位约为 0.024 m。
- 旋转误差整体中位数约为 0.20°。

因此正常数据上的稀疏 pose 插值误差不大，但实现仍不是同一条输入轨迹。

#### 2. 12 个 RGB interval 不等于固定 121 个实际 pose

当前训练固定取 13 张 RGB，也就是 12 个 RGB interval，并直接生成 121 个训练帧。实际数据中每个 RGB interval 包含 1–11 个 pose 间隔，中位数为 10，平均为 10.15。

审计结果：

- 612 个训练/验证 clip 的实际 pose 数范围为 99–125。
- 中位数为 123，平均为 122.80。
- 598/612 个 clip 的实际 pose 数大于 121。

推理为了保证一个实际输出 pose 对应一个唯一模型帧，会在达到 121 pose 前结束当前 request。因此 `RGB_INTERVALS_PER_REQUEST=12` 是上限，实际通常只能合并约 10–11 个 interval。训练固定 12 interval、推理动态 10–11 interval，时间窗口并不严格相同。

#### 3. 空间分辨率不同

- 训练：352×640，latent 空间大小 44×80。
- 验证推理：704×1280，latent 空间大小 88×160。

LoRA/DiT 可以跨空间分辨率运行，内参也会按分辨率缩放，但这是分辨率泛化，不是严格一致。若要做严格消融，第一次验证应先使用 352×640；确认时间连续性后再测试 704×1280。

#### 4. 推理额外使用 geometry CFG

训练只优化带 `condition_video_pose` 的条件分支。推理同时计算带几何条件和去掉几何条件的两个分支，并使用：

```text
output = conditional + guidance * (conditional - unconditional)
```

验证脚本当前设置 `guidance=1.0`，因此并不是单纯的 conditional 输出。按当前 Gen3C 实现，`guidance=0.0` 才等于训练时的条件分支。使用 CFG 可以提升几何约束，但属于推理增强而不是严格一致。

#### 5. 条件首 latent 的噪声强度不同

自定义训练 loss 将首 latent 按约 `sigma=0.0001` 的系数预条件，并没有显式加入条件噪声。Gen3C 推理对首条件 latent 使用 `DEFAULT_AUGMENT_SIGMA=0.001` 并加入固定随机噪声。差异较小，但仍是 10 倍 sigma 和“无显式噪声/有显式噪声”的区别。

#### 6. 推理会在生成后替换真实 RGB anchor

训练 target 的第 0、10、20、…、120 帧保留真实 RGB。推理生成整段后，`--replace-real-anchors` 会把所有可用的真实 RGB 直接写回输出视频。这能保证锚点真实性，但若生成帧和真值仍不连续，锚点替换会把跳变暴露出来。该行为应保留用于最终产品输出，但评估模型自身连续性时也应额外生成一版 `--keep-generated-anchors` 视频。

### 15.4 10 Hz LiDAR 的实际使用情况

当前 chunked 训练和推理在这一点上彼此一致，但都没有真正逐帧融合 10 Hz LiDAR depth：

- 每个 121 帧窗口只用起始 RGB anchor 对应的一张 depth 初始化 Cache3D。
- 后续帧使用的是相机 pose 驱动的首帧 RGB/depth 前向 warp。
- 中间 10 Hz LiDAR 主要提供 pose 时间轴；对应的逐帧 depth 没有进入稳定的 chunked request。

从现有 cache 日志看，12 秒长窗口的 warp coverage 会从约 0.51 下降到 0.09，说明只靠首帧 depth 覆盖长时间运动存在明显空洞。因而当前方法更准确的描述是“10 Hz pose + 1 Hz RGB/depth 条件”，而不是完整的“10 Hz LiDAR depth 融合”。

### 15.5 数据位姿异常

一致性审计还发现 84/612 个 clip 的 12 秒轨迹长度超过 10 m，其中部分序列明显不符合车辆运动尺度。例如：

- `sequence_0097` 的某个 12 秒窗口累计路径约 181,800 m。
- 全部 clip 的最大异常路径约 189,957 m。
- 对应的相邻 10 Hz pose 平移可达到约 1,500 m。

这些异常不是训练/推理代码差异，因为两侧都会读取同一批 pose；但它们会同时破坏训练 geometry latent 和推理轨迹，风险高于正常片段中的毫米级插值误差。在正式优化 LoRA 前应先做 pose 速度/位移阈值过滤或修正 pose 单位与坐标来源。

### 15.6 当前新训练状态

审计时共享目录状态为：

```text
outputs/bench2drive_20260924_online10hz_raft_lora_r8_from_base/
├── dataset_manifest.json
├── latents/                  # 当前已生成 53/612 个
└── train.log
```

当前没有 `adapter_best.pt`、`adapter_last.pt`、`training_metrics.json` 或 `training_summary.json`，说明还未进入或完成 LoRA 优化阶段。当前机器无法判断另一台 H200 上的进程是否仍在运行，只能确认共享目录中最近可见的 cache 进度。

### 15.7 审计后的优先级建议

1. 在继续生成全部 latent 前，优先过滤或修正异常 pose sequence。
2. 将训练也改为读取完整 10 Hz pose 时间轴，并采用与推理相同的“最多 121 个实际 pose”窗口定义。
3. 首次验证先使用 352×640、`guidance=0.0`，建立严格一致基线；之后再分别增加 704×1280 和 geometry CFG。
4. 对齐训练与推理的条件 latent augment sigma。
5. 分别输出“替换真实 anchor”和“不替换 anchor”两版视频，独立衡量产品效果与模型自身连续性。
6. 若目标确实是使用 10 Hz LiDAR depth，而不只是 10 Hz pose，需要进一步设计逐帧 depth/cache 更新的训练与推理路径。

## 16. 单序列运动场景过拟合实验（2026-09-27）

### 16.1 序列选择

从至少包含 26 张 RGB、且相邻 pose 平移没有异常跳变的序列中，按 12 秒窗口的平移和旋转幅度筛选后，选择：

```text
sequence_0016
```

该序列的统计：

- 45 张约 1 Hz RGB。
- 464 个约 10 Hz pose。
- 相邻 pose 最大平移约 0.0147 m，没有千米级异常。
- 12 秒窗口平移中位数约 1.236 m。
- 12 秒窗口累计旋转中位数约 127.7°。

因此它不是静止 sequence，并且比之前默认的 `sequence_0001` 有更明显、更持续的视角变化。

### 16.2 独立过拟合训练

新增脚本：

```text
scripts/train/train_sequence_0016_online10hz_overfit_h200.sh
```

默认配置：

- 只读取 `prepared/bench2drive_20260924_all/sequence_0016`。
- 前 31 张 RGB 组成训练部分，可生成 19 个重叠的 121 帧 clip。
- 最后 14 张 RGB 与训练部分不共享 RGB，可生成 2 个 held-out validation clip。
- 121 帧、10 fps、双向 RAFT 伪 RGB、rank-8 LoRA。
- 3000 steps，学习率 `1e-4`，每 100 steps 验证一次。
- 直接从原始 `Gen3C-Cosmos-7B/model.pt` 创建全新 LoRA，不读取任何旧训练 adapter。
- 输出到独立目录：

```text
outputs/sequence_0016_online10hz_raft_overfit_from_base
```

执行：

```bash
cd /inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS
bash scripts/train/train_sequence_0016_online10hz_overfit_h200.sh
```

分开缓存和训练：

```bash
STAGE=cache bash scripts/train/train_sequence_0016_online10hz_overfit_h200.sh
STAGE=train bash scripts/train/train_sequence_0016_online10hz_overfit_h200.sh
```

若输出目录已经存在 `adapter_last.pt`，脚本只允许续训配置完全匹配的 `sequence_0016 / 121 frames / 10 fps / RAFT` checkpoint；任何旧 1 Hz 或其他 sequence 的 checkpoint 都会被拒绝。

### 16.3 训练集内运动窗口验证

新增验证脚本：

```text
scripts/eval/validate_sequence_0016_overfit_h200.sh
```

默认验证窗口：

- `START_SEGMENT=3`、`MAX_SEGMENTS=10`。
- frame `000037→000139`，约 103 个 10 Hz 输出帧。
- 累计平移约 1.012 m。
- 累计旋转约 153.4°。
- 该窗口位于前 31 张 RGB 构成的训练部分中，适合直接检查模型能否记住训练 sequence。

为了尽量减少训练/推理变量，验证默认使用：

- 352×640，与训练分辨率相同。
- `guidance=0.0`，只使用训练时的 conditional 分支。
- 20 个 denoising steps。
- 不替换中间真实 RGB anchor，避免真值写回掩盖模型自身的连续性。

训练完成后执行：

```bash
bash scripts/eval/validate_sequence_0016_overfit_h200.sh
```

如果还要看“写回真实 1 Hz RGB anchor”的产品输出版本：

```bash
REPLACE_REAL_ANCHORS=1 bash scripts/eval/validate_sequence_0016_overfit_h200.sh
```

过拟合是否成功应同时检查：

1. train loss 是否持续显著下降。
2. 训练窗口视频是否连续运动，而不是每 10 帧跳变。
3. 不替换真实 anchor 时，生成帧在 anchor 附近是否仍连续。
4. 两个 held-out clip 的 validation loss；它可以不如 train loss，但不应出现 NaN 或持续爆炸。

### 16.4 352×640 验证 shape 修复（2026-09-27）

第一次运行 `scripts/eval/validate_sequence_0016_overfit_h200.sh` 时出现：

```text
RuntimeError: The size of tensor a (80) must match the size of tensor b (160)
```

原因不是 LoRA checkpoint，而是 Gen3C 推理管线的动态分辨率 bug：

- 352×640 条件图像和 geometry 被正确编码为 44×80 latent。
- `_run_model()` 也计算出了当前请求的 `state_shape=(16,16,44,80)`。
- 但调用 sampler 时错误地传入了模型 checkpoint 默认的 `model.state_shape=(16,16,88,160)`，即 704×1280。
- 条件 latent 的宽度 80 和采样噪声宽度 160 因而发生冲突。

已修改：

```text
GEN3C/cosmos_predict1/diffusion/inference/gen3c_pipeline.py
```

修复内容：

- sampler 改为使用 `get_video_batch()` 针对当前请求计算的 `state_shape`。
- 在采样前显式检查 condition latent、geometry latent 和 request latent 的时空形状；以后若再出现分辨率不一致，会在进入 denoising 前给出明确错误。

失败发生在 denoising 开始前，没有生成可复用的视频帧 checkpoint。修复后直接重新执行即可：

```bash
bash scripts/eval/validate_sequence_0016_overfit_h200.sh
```

### 16.5 原始 RGB 对比视频

数据只包含约 1 Hz 的真实 RGB，因此不存在可直接合成的真实 10 Hz RGB ground truth。新增：

```text
multimodal_nvs/evaluation/make_sequence_0016_validation_reference.py
```

对验证窗口 `000037→000139` 已生成三份参考：

- `observed_rgb_1hz.mp4`：11 张真实 RGB，按 1 fps 播放。
- `observed_rgb_hold_10hz.mp4`：按 103 个 pose/10 fps 对齐，每个时刻保持最近一张真实 RGB，不生成中间像素。
- `generated_vs_observed_hold_10hz.mp4`：左侧为 LoRA 输出，右侧为上述真实 RGB hold reference。

输出目录：

```text
outputs/bench2drive_20260924_video_eval/
sequence_0016_online10hz_raft_overfit_from_base_sequence_0016_adapter_best_20steps_from3_10segments/
reference/
```

三份视频已检查：原始版本为 11 帧/1 fps，hold 和并排版本均为 103 帧/10 fps。hold reference 只是时间对齐可视化，不应被当作真实 10 Hz RGB。

## 17. 直线行驶单序列实验（sequence_0026，2026-09-27）

### 17.1 为什么改选 sequence_0026

对具备单序列 121 帧训练/验证划分所需 RGB 数量的序列，分别检查完整轨迹、前 70% 训练段和后 30% 验证段。`sequence_0026` 的完整轨迹统计为：

- 44 张约 1 Hz RGB、453 个约 10 Hz pose。
- 轨迹长度约 3.66 m，首尾直线位移约 3.47 m，直线效率约 94.9%。
- 相对首尾连线的 95% 横向偏离约 0.040 m，最大偏离约 0.052 m。
- 相机首尾姿态差约 6.7°。
- 前 70% 训练段直线效率约 98.4%，95% 横向偏离约 0.046 m。

同时抽查了 `000010`、`000204`、`000316` 和 `000448` RGB，车辆始终沿同一条直路向前，未出现 `sequence_0016` 那种大幅转向。因此新实验使用 `sequence_0026`；原来的 sequence_0016 输出和 checkpoint 不会被删除，也不会用于初始化新实验。

### 17.2 训练

新增：

```text
scripts/train/train_sequence_0026_online10hz_overfit_h200.sh
```

2026-09-29 根据“整个约 10 秒范围压入一次 121 帧请求仍不能过拟合”的结果，恢复最初的逐 1 秒区间设计。配置与推理保持 121 模型帧、10 fps 条件、352×640：

- 范围仍严格限制为 `000041→000142`，但 11 个真实 RGB anchor 被拆成 10 个相邻 RGB interval。
- 每个约 1 秒 interval 是一个独立训练 clip：两个端点是真实 RGB，其余 119 个模型位置全部由双向 RAFT 生成伪监督。
- 每个 interval 读取端点之间全部 11 或 12 个真实 LiDAR pose，再通过 SE(3) 重采样/插值成 121 个模型 pose；不再把整个 102-pose 范围一次压入 121 帧。
- train 和 validation 都包含相同的 10 个 interval，只测试记忆能力，不衡量泛化。
- geometry 对每个 interval 使用其起始 RGB/depth 初始化 Cache3D，并沿该 interval 的 121 pose 渲染；内参与 chunked 推理一致地在 interval 内重复起点值。
- rank-8 LoRA，3000 steps，学习率 `1e-4`。
- 从原始 `Gen3C-Cosmos-7B/model.pt` 新建 LoRA；绝不加载 sequence_0016 或其他旧 adapter。
- 新的独立输出目录：`outputs/sequence_0026_000041_000142_per1s121_raft_overfit_from_base`。

以下旧目录保留为失败实验记录，但新脚本不会读取或续训其中的 checkpoint：

- `outputs/sequence_0026_online10hz_raft_overfit_from_base`：前 30 张 RGB、18 个滑窗。
- `outputs/sequence_0026_000041_000142_exact_window_raft_overfit_from_base`：把完整约 10 秒/102 pose 一次压入 121 帧；训练到约 2300 step 仍未过拟合。

运行：

```bash
cd /inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS
bash scripts/train/train_sequence_0026_online10hz_overfit_h200.sh
```

### 17.3 同序列验证和插帧输出

新增：

```text
scripts/eval/validate_sequence_0026_overfit_h200.sh
```

验证仍固定使用 `sequence_0026` 的 `000041→000142`，并与训练使用相同的 10 个相邻 RGB interval。每个 interval 单独插值并生成 121 帧，然后只抽取与原始 LiDAR/pose 时间线对应的 11 或 12 帧；拼接时删除相邻 interval 的重复端点，最终得到 `000041→000142` 的 102 帧。训练完成后运行：

```bash
bash scripts/eval/validate_sequence_0026_overfit_h200.sh
```

脚本先生成不写回真实 RGB anchor 的模型视频，然后自动生成：

- 真实约 1 Hz RGB 视频。
- 10 Hz hold-last 时间对齐视频。
- RAFT 10 Hz 插帧视频；这是伪标签，不是真实 10 Hz ground truth。
- 模型输出与 RAFT 插帧的双栏视频。
- 模型输出、RAFT 插帧、真实 RGB hold-last 的三栏视频。

参考生成逻辑已通过通用入口 `multimodal_nvs.evaluation.make_validation_reference` 暴露；默认在 H200 上使用 CUDA RAFT。若只想生成模型视频，可设置 `MAKE_REFERENCES=0`。

不依赖训练 checkpoint 的插帧预览已先行生成到：

```text
outputs/sequence_0026_straight_reference/
```

其中真实 RGB 视频为 11 帧/1 fps，hold-last 和 RAFT 插帧视频均为 102 帧/10 fps、640×352。训练完成后的验证脚本会在正式验证输出目录中重新生成插帧视频，并额外生成与 LoRA 输出严格逐帧对齐的双栏和三栏对比。

若模型视频已经完成、仅参考视频阶段失败，可跳过 Gen3C 重新推理：

```bash
REFERENCE_ONLY=1 bash scripts/eval/validate_sequence_0026_overfit_h200.sh
```

2026-09-28 首次在 H200 上生成参考时发现 `torch.device("cuda")` 没有具体 device index，传给 `torch.cuda.set_device()` 会报错。现已将 CUDA 设备解析为进程当前可见的 `cuda:<index>`；此问题只发生在后处理 RAFT 阶段，不影响已经保存的 Gen3C 模型视频。

修复后已复用旧的 18-clip 实验 `online_10hz_rgb1hz.mp4` 完成全部后处理。该目录中的 RAFT、双栏和三栏视频均为 102 帧/10 fps，并已逐个验证可以解码；三栏视频分辨率为 1920×352。它们只记录旧训练结果；逐 1 秒/121 帧实验完成后，验证脚本会在以 `sequence_0026_000041_000142_per1s121_raft_overfit_from_base` 开头的新目录中生成对应视频。

## 18. sequence_0151 真实 10Hz RGB/LiDAR、rank-32 过拟合（2026-10-04）

新采集数据：

```text
../datasets/Bench2Drive_10Hz/sequence_0151
```

数据审计结果：

- RGB、LiDAR point cloud、FAST-LIO pose、velocity 各 144 帧，时间间隔中位数约 0.1 秒。
- 原始 `metadata.json` 中的 `camera_frequency: 1` 是陈旧字段；实际 RGB 文件时间戳为约 10Hz。
- 三路均存在两处约 0.3 秒的同步缺帧。
- 相机相对对应 LiDAR/pose 的固定时间偏移约为 +56ms；准备时使用 `camera_to_lidar_time_offset_ms=-56`，最终 141 个 RGB anchor 对 LiDAR 的偏移中位数为 0ms，范围约 -5ms 至 +11ms。
- 完整轨迹约 14.7 秒，轨迹长度约 1.21m、首尾位移约 1.17m、直线效率约 96.8%。

标定文件：

```text
configs/calibration/bench2drive_10hz_sequence0151_calibration.json
```

prepared 输出：

```text
prepared/bench2drive_10hz_sequence_0151
```

它包含 143 个 LiDAR/pose 时刻和 141 张对齐 RGB。固定过拟合 clip 为 `000001→000123`，其中恰好有 121 张真实约 10Hz RGB；缺少的 ID `000039/000051` 对应原始采集的同步丢帧。train 与 validation 故意使用同一个 clip。

本实验不启用 `--online-trajectory`，也不使用 RAFT 或线性 RGB 插值。121 个 target 全部是真实 RGB，geometry 使用这些 RGB 对应的 121 个真实 pose；Cache3D 仍只由 clip 首帧 `000001` 的 RGB/depth 初始化。

LoRA rank 从 8 提升到 32：可训练参数从 6,651,904 增加到 26,607,616，约为原来的 4 倍。训练仍从原始 Gen3C base model 开始，不加载此前任何 adapter。脚本与输出目录：

```text
scripts/train/train_sequence_0151_10hz_r32_overfit_h200.sh
outputs/sequence_0151_10hz_realrgb121_lora_r32_overfit_from_base
```

H200 上运行：

```bash
cd /inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS
bash scripts/train/train_sequence_0151_10hz_r32_overfit_h200.sh
```

脚本会先仅为 clip 起点 `000001` 生成训练所需 depth，随后缓存两个相同数据、不同 split 标签的 latent，并默认训练到总 step 3000。也可分别运行 `STAGE=depth`、`STAGE=cache` 和 `STAGE=train`。

TensorBoard 日志位于：

```text
outputs/sequence_0151_10hz_realrgb121_lora_r32_overfit_from_base/tensorboard
```

## 19. sequence_0151 真实 10Hz 视频评测（2026-10-04）

训练完成于 3000 step；baseline validation loss 为 `0.2846138`，step 2900 的
`adapter_best.pt` 为 `0.0358497`，低于 step 3000 的 `0.0400644`，因此视频评测默认使用
`adapter_best.pt`。

评测脚本：

```text
scripts/eval/validate_sequence_0151_10hz_overfit_h200.sh
```

它直接读取训练 `dataset_manifest.json` 的 validation clip，严格复用 121 个真实 RGB/pose ID
（`000001→000123`，不重新加入采集缺失的 `000039/000051`）。推理分辨率、fps、首帧
RGB/depth、pose 和 intrinsics 处理均与训练一致；不使用真实 RGB 替换生成帧。

H200 上运行：

```bash
cd /inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS
bash scripts/eval/validate_sequence_0151_10hz_overfit_h200.sh
```

默认输出目录：

```text
outputs/bench2drive_10hz_video_eval/sequence_0151_real10hz_r32_adapter_best_20steps_000001_000123
```

其中包括模型生成视频、真实 10Hz RGB 视频、双栏对比、生成/真实/绝对误差三栏视频以及
逐帧 MSE、MAE、PSNR。评测使用已有共享离线 MoGe checkpoint，不访问网络。
