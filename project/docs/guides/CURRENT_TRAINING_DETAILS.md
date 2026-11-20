# MultiModalNVS 历史训练与 nuScenes 数据处理细节（已废弃）

> 本文记录旧的首帧-depth / pseudo-RGB 实验，不再对应当前可执行训练入口。当前训练强制
> 使用真实 RGB target、按 `--rgb-hz` 采样的真实 RGB condition，以及每帧真实 LiDAR
> depth；multi-car 当前流程见 `MULTICAR_20261020_H100_TRAINING.md`。

> 快照日期：2026-09-10。本文描述的是当前工作区代码和现有训练产物，重点对应最新的 `outputs/nuscenes_online_trajectory_lora_121` 训练。仓库中这些训练脚本和产物尚未纳入当前 Git 提交，因此后续修改代码后应重新核对本文。

## 1. 当前训练是什么

当前方案在 **Gen3C-Cosmos-7B** 上训练几何条件 LoRA。基础模型权重被冻结，只训练注入扩散 Transformer 注意力层的 LoRA 权重。训练不直接读取图片做在线反向传播，而是先把 RGB 视频目标和 3D warp 条件编码为 VAE latent，保存到 `output_dir/latents/*.pt`，随后反复从这些缓存中随机采样训练。

当前主运行的输入、初始化和输出如下：

| 项目 | 当前值 |
|---|---|
| 基础模型 | `Gen3C-Cosmos-7B/model.pt` |
| tokenizer / VAE | `Cosmos-Tokenize1-CV8x8x8-720p` |
| prepared 数据 | `prepared/nuscenes_cam_front_20scenes_12hz_352` |
| 当前输出目录 | `outputs/nuscenes_online_trajectory_lora_121` |
| 初始化 LoRA | `outputs/nuscenes_cam_front_5scenes_lora_5000/adapter_last.pt` |
| 初始化语义 | `--init-adapter`：只加载旧 LoRA，重新创建 optimizer，并从 step 0 计数 |
| 计划训练步数 | 5,000 |
| 当前指标最后一步 | 1,702 |
| 最近可恢复 checkpoint | `adapter_last.pt`，step 1,700 |
| 当前是否完成 | 否；没有 `training_summary.json`，也没有运行中的训练进程 |

当前 checkpoint 保存的训练参数（另加双 GPU 启动方式）等价于：

```bash
torchrun --standalone --nproc_per_node=2 --module multimodal_nvs.training.train_gen3c_lora \
  --sequence-dir prepared/nuscenes_cam_front_20scenes_12hz_352 \
  --checkpoint-dir ../models \
  --output-dir outputs/nuscenes_online_trajectory_lora_121 \
  --frames 121 \
  --height 352 \
  --width 640 \
  --clip-stride 12 \
  --steps 5000 \
  --rank 8 \
  --lr 1e-4 \
  --seed 42 \
  --validate-every 100 \
  --checkpoint-every 500 \
  --online-trajectory \
  --anchor-stride 12 \
  --init-adapter outputs/nuscenes_cam_front_5scenes_lora_5000/adapter_last.pt
```

`--nproc_per_node=2` 来自训练脚本顶部的双 GPU 设计说明和项目现有的双 GPU 启动方式；checkpoint 本身不保存 `world_size`，所以产物只能严格确认其余参数。脚本必须通过 `torchrun` 启动，因为它无条件初始化 NCCL process group。

## 2. LoRA 配置、位置和参数量

### 2.1 注入位置

LoRA 配置由 `get_fa_ca_qv_lora_config(first_nblocks=len(model.net.blocks), rank=8, scale=1.0)` 生成。Gen3C 共有 28 个 Transformer block，编号 0–27；每个 block 中注入以下四个投影：

- Full Attention（代码中为 `FA`）的 `to_q` 和 `to_v`；
- Cross Attention（代码中为 `CA`）的 `to_q` 和 `to_v`。

没有对 `to_k`、`to_out`、MLP、final layer、VAE/tokenizer 或其他基础模型权重加 LoRA。每个目标线性层旁路增加一个无 bias 的 `down: in_features -> rank` 和 `up: rank -> out_features`，前向结果为：

```text
原线性层输出 + scale × up(down(input))
```

当前 `rank=8`，`scale=1.0`。down 权重以标准差 `1/rank` 的正态分布初始化，up 权重初始化为 0。

### 2.2 精确参数量

当前 adapter 内有 **224 个权重张量、6,651,904 个可训练参数**，全部为 FP32：

| 每个 block 的目标 | down 形状 | up 形状 | 参数量 |
|---|---:|---:|---:|
| FA `to_q` | `[8, 4096]` | `[4096, 8]` | 65,536 |
| FA `to_v` | `[8, 4096]` | `[4096, 8]` | 65,536 |
| CA `to_q` | `[8, 4096]` | `[4096, 8]` | 65,536 |
| CA `to_v` | `[8, 1024]` | `[4096, 8]` | 40,960 |
| 每个 block 合计 |  |  | 237,568 |
| 28 个 block 合计 |  |  | **6,651,904** |

计算式为：

```text
28 × [3 × (4096×8 + 8×4096) + (1024×8 + 8×4096)]
= 6,651,904
```

相对于名义上的 7B 基础模型约为 0.095%。adapter checkpoint 约 77 MiB，因为其中除 FP32 LoRA 权重外还保存 AdamW optimizer 状态、训练参数、LoRA 配置和指标；它不包含基础模型权重。

相关实现见 [`train_gen3c_lora.py`](../../multimodal_nvs/training/train_gen3c_lora.py)、[`lora_config.py`](../../GEN3C/cosmos_predict1/diffusion/training/utils/peft/lora_config.py)、[`peft.py`](../../GEN3C/cosmos_predict1/diffusion/training/utils/peft/peft.py)、[`lora_attn.py`](../../GEN3C/cosmos_predict1/diffusion/training/utils/peft/lora_attn.py) 和 [`lora_net.py`](../../GEN3C/cosmos_predict1/diffusion/training/utils/peft/lora_net.py)。

## 3. Batch、优化器和数值精度

| 项目 | 当前设置 |
|---|---|
| 单卡 batch size | 1 个 clip |
| GPU / DDP 进程数 | 设计和启动方式为 2 |
| 全局 batch size | 2 个 clip/step（双 GPU 时） |
| 梯度累积 | 无 |
| 每个 clip | 121 个 RGB/相机轨迹位置 |
| 输入分辨率 | 352×640 |
| optimizer | AdamW |
| learning rate | 固定 `1e-4`，无 scheduler / warmup |
| Adam betas / eps | PyTorch 默认：`(0.9, 0.999)` / `1e-8` |
| weight decay | `0.01` |
| 梯度裁剪 | global norm `1.0`，并检查非有限值 |
| 随机种子 | 42；Python clip 采样种子为 `42 + DDP rank` |
| 激活检查点 | 28 个 Transformer block 均启用 non-reentrant activation checkpointing |
| 训练前向精度 | 网络输入和条件为 BF16；损失在 FP32 计算 |

这里没有 PyTorch `DataLoader`。每个 DDP rank 都把全部 train/validation latent 缓存载入 CPU 内存，每一步用 Python `random.randrange` 独立随机选择一个训练 clip。各 rank 反向传播后由 DDP 同步梯度；训练日志中的 loss 是各 rank loss 的均值。

## 4. 训练样本如何构造

### 4.1 划分和切窗

当前 prepared 目录有 1,395 帧，按文件名排序后在第 `int(1395×0.75)=1046` 帧处做连续时间切分：

- train：前 1,046 帧；
- validation：后 349 帧；
- 两个 split 不共享 RGB 帧。

开启 `--online-trajectory` 后，每个源窗口读取 `anchor_stride + 1 = 13` 张连续的约 12 Hz 实拍 RGB，窗口步长为 12，因此相邻窗口共享一个端点。当前 manifest 最终得到：

| split | clip 数 |
|---|---:|
| train | 87 |
| validation | 29 |
| 合计 | 116 |

### 4.2 13 张观测帧变成 121 帧模型时间轴

每个 13 帧源窗口会被重采样成 121 个模型位置：

1. 13 张真实 RGB 位于模型索引 `[0, 10, 20, ..., 120]`，这些位置保持原像素值；
2. 中间位置通过相邻真实 RGB 的逐像素线性插值生成 pseudo-RGB；
3. 相机轨迹先从 world-to-camera 反变换为 camera-to-world，平移线性插值、旋转用 Rodrigues 相对旋转插值，再转回 world-to-camera；
4. 相机内参逐元素线性插值。

这相当于用约 1 秒的 13 张 12 Hz 观测组成一个 121 位置的稠密训练窗口。manifest 的 `fps` 以及送入网络的 `fps` 张量均为 1，它不是按 121 Hz 显式标注给网络。

### 4.3 几何条件

只使用窗口第 1 张真实 RGB 和它的 depth 作为 3D cache anchor：

```text
首帧 RGB + 首帧 depth + 首帧相机位姿/内参
                 │
                 ▼
           Cache3D_Buffer
                 │ render_cache(121 个目标相机)
                 ▼
        warped RGB + visibility mask
                 │ Gen3C warped-frame encoder
                 ▼
       geometry latent [1, 64, 16, 44, 80]
```

`Cache3D_Buffer` 当前参数为 `frame_buffer_max=2`、`noise_aug_strength=0`、`filter_points_threshold=0.05`、`foreground_masking=False`。虽然 buffer 上限为 2，构造训练条件时只喂入一个 anchor。

### 4.4 VAE latent 缓存格式

RGB 先从 `[0,1]` 映射到 `[-1,1]`，排列为 `[B,C,T,H,W]=[1,3,121,352,640]`，再由 Cosmos Video VAE 编码。VAE 空间压缩 8 倍、时间压缩 8 倍，因此每个 `.pt` 包含：

```text
target:                 BF16 [1, 16, 16, 44, 80]
geometry:               BF16 [1, 64, 16, 44, 80]
ids:                    13 个真实观测 frame id
observed_model_indices: INT64 [13]，值为 0,10,...,120
split:                  "train" 或 "validation"
```

116 个 latent 文件约占 1001 MiB。缓存按 `manifest[rank::world_size]` 分配给多个 GPU 生成，并用 `prepare_metadata.json` 的 SHA-256 和完整 manifest 防止在同一个输出目录里误用不一致的数据配置。

## 5. Loss 和验证

训练采用 EDM 风格的噪声与预条件：

- 每步采样 `sigma = clamp(exp(N(0,1)×1.2 - 1.2), 0.002, 80)`；
- 对 target latent 加高斯噪声得到 `xt`；
- 用模型的 `sigma_data` 计算 `c_skip`、`c_out`、`c_in`；
- 第一个时间 latent 作为无噪声条件种子，并通过 `condition_video_indicator` / `condition_video_input_mask` 标出；
- text cross-attention embedding 固定为全 0，形状 `[1,512,1024]`，所以当前训练没有文本条件；
- loss 是预测与 EDM target 的均方误差，并排除第一个条件时间 latent。

验证在所有 validation clip 上使用固定的 `sigma ∈ {0.1, 0.5, 2.0}` 和固定 noise seed，取全部 loss 的平均值。启动时先测 baseline，之后每 100 step 验证；验证 loss 变好时写 `adapter_best.pt`，每次验证写 `adapter_last.pt`，每 500 step 另写不可覆盖的里程碑 checkpoint。

当前 121 帧运行的指标为：

| 指标 | 值 |
|---|---:|
| baseline validation loss | 0.3649857971 |
| step 1700 validation loss | **0.2497178180** |
| step 1700 train loss | 0.1274575889 |
| step 1700 grad norm（裁剪前返回值） | 0.0405325331 |
| 指标文件最后一步 | 1702 |
| 最好且最近可恢复的 checkpoint | step 1700 |

注意：这里的 baseline 是加载旧 9 帧 LoRA 后、开始当前 121 帧训练前的验证值，并不是未适配 Gen3C 基础模型的 loss。step 1701–1702 已写入指标，但还未到验证/保存点，所以中断后只能从 step 1700 恢复。

## 6. nuScenes 如何转换成训练目录

入口是 [`prepare_nuscenes_cam_front.py`](../../multimodal_nvs/data/prepare_nuscenes_cam_front.py)，读取 `nuscenes_root/version_dir` 下的以下表：

```text
scene.json
sample.json
sample_data.json
calibrated_sensor.json
ego_pose.json
```

默认 `version_dir=interp_12Hz_trainval`、`scenes=20`、`frames_per_scene=235`、输出尺寸 352×640。当前实际 prepared 产物不是默认规模：它有 1,395 个完整 frame，元数据描述为 scene-0001 至 scene-0005 加部分 scene-0006。

### 6.1 选择和时间对齐传感器数据

脚本沿每个 scene 的 `first_sample_token -> sample.next` 收集该 scene 的 sample token，然后：

1. 选择属于这些 token 的全部 `CAM_FRONT` sample data，按 timestamp 排序并截取前 `frames_per_scene` 项；
2. 选择对应 `LIDAR_TOP` sample data并按 timestamp 排序；
3. 对每张相机图，用绝对时间差选择最近的 LiDAR 帧。

因此相机帧可来自 nuScenes 的 `samples/CAM_FRONT` 或 `sweeps/CAM_FRONT`，图片不会被复制或预先 resize，而是在 prepared 目录中建立指向原始 JPG 的绝对软链接。

### 6.2 位姿和坐标变换

nuScenes 四元数按 `[w,x,y,z]` 读取，再转换给 SciPy 的 `[x,y,z,w]`。对相机和 LiDAR 分别计算：

```text
world_from_camera = world_from_ego(camera_timestamp) @ ego_from_camera
world_from_lidar  = world_from_ego(lidar_timestamp)  @ ego_from_lidar

camera_points = inverse(world_from_camera) @ world_from_lidar @ lidar_points
```

位姿文件写为：

```json
{"mapToCamera": [16 个 world_from_camera 矩阵元素]}
```

这里 key 名 `mapToCamera` 容易误解：实际存储的是 `world_from_camera` / camera-to-world。训练加载器随后对它求逆得到 world-to-camera，再把所有位姿变成相对首帧坐标，并通过固定轴变换将世界坐标转换到 Gen3C 约定。

### 6.3 LiDAR 投影和稠密 depth

`LIDAR_TOP` 文件按 FP32、每点 5 个数读取，只保留 xyz。点变换到相机坐标后，以缩放到 352×640 的相机内参投影：

```text
u = fx × x/z + cx
v = fy × y/z + cy
```

只保留 `z > 0.2` 且投影位于图像范围内的点；同一像素有多个点时保留最近的 z，形成稀疏 z-depth。随后使用二维欧氏距离变换，为每个空像素复制图像平面上最近的有效 LiDAR 投影深度，得到全稠密 `[352,640]` FP32 depth。

这种 nearest fill 不考虑物体边界，会把前景或背景深度跨边缘传播。当前实际 depth 每个像素都大于 0，因此训练加载后的有效 mask 全为 1。

### 6.4 最终目录契约

当前每一类均有 1,395 项，frame id 是跨 scene 连续递增的六位数字：

```text
prepared/nuscenes_cam_front_20scenes_12hz_352/
├── images/000000.jpg                    # 指向原始 nuScenes JPG 的软链接
├── poses/000000.json                    # {"mapToCamera": 4×4 c2w}
├── depth/000000_pred_depth.npy          # FP32 z-depth, [352,640]
├── calib/000000.txt                     # KITTI 风格 P2 行
└── prepare_metadata.json
```

训练加载器要求四个子目录使用相同 stem；缺少首帧 depth、pose 或 calib 都会使对应 clip 失败。

## 7. 当前数据链路中已确认的风险

### 7.1 内参被缩放了两次

转换脚本先把 nuScenes 原始 1600×900 内参缩放到 640×352，再写入 `calib/*.txt`；但 `images/*.jpg` 是尺寸仍为 1600×900 的原图软链接。训练的 `scaled_intrinsics()` 认为 P2 属于原图尺寸，又乘一次 `640/1600` 和 `352/900`。

以 `000000` 为例：

| 内参 | fx | fy | cx | cy |
|---|---:|---:|---:|---:|
| prepared P2 / depth 投影实际使用 | 506.5669 | 495.3098 | 326.5068 | 192.2339 |
| 训练再次缩放后送入 warp | 202.6268 | 193.7212 | 130.6027 | 75.1848 |

因此当前 RGB/depth 像素坐标与训练 warp 使用的 K 不一致。这是现有缓存的真实行为；修复脚本后必须换一个新的 `output_dir` 重新生成全部 latent。

### 7.2 有 5 个窗口跨 scene 边界

prepare 脚本把多个 scene 重编号为一条全局连续序列，manifest 切窗时不读取 scene 边界。原始 nuScenes 表核对出的实际范围为：scene-0001 至 scene-0004 各 235 帧、scene-0005 为 229 帧、当前目录收录 scene-0006 的前 226 帧。对应边界处，以下窗口跨 scene：

```text
train_000228_000240
train_000468_000480
train_000696_000708
train_000936_000948
validation_001166_001178
```

scene 边界处 timestamp 和全局 pose 会跳变，线性插值会产生不存在的相机轨迹。应在 prepare metadata 或独立 index 中保留 scene id，并在每个 scene 内分别切窗。

### 7.3 train/validation 不是 scene-disjoint

当前只在全局帧序列 75% 位置切分；切分点 1046 位于一个 scene 内。因此 train 和 validation 不共享具体 RGB 帧，但可能包含同一驾驶场景中的相邻时间段，验证结果会偏乐观。更严格的评估应按 scene token 分割。

### 7.4 pseudo-RGB 无法在 latent loss 中屏蔽

121 帧目标中只有 13 个位置是真实观测，其余 108 个位置是线性 RGB。由于 VAE 在时间维压缩 8 倍，当前实现没有可直接对应到真实帧位置的 latent 像素 mask，所以 pseudo-RGB 也完整参与 loss。当前训练既学习真实帧，也会学习线性插值的模糊外观。

### 7.5 元数据命名与实际数量不完全一致

目录名包含 `20scenes`，但现有 `prepare_metadata.json` 记录的是 scene-0001 至 scene-0005 加部分 scene-0006，共 1,395 帧。复现实验时应以文件数、metadata 和 `dataset_manifest.json` 为准，不应从目录名推断数据规模。

## 8. 脚本默认值与当前主运行的差异

直接只传三个必需目录参数时，`multimodal_nvs.training.train_gen3c_lora` 默认训练 9 帧窗口、clip stride 4、100 step、每 20 step 验证。当前主运行显式改成 121 帧、stride 12、5,000 step、每 100 step 验证，并从旧的 9 帧 LoRA 初始化。

旧的 `outputs/nuscenes_cam_front_5scenes_lora_5000` 是 9 帧方案：它有 260 个 train clip 和 86 个 validation clip；最近 checkpoint 是 step 3,500，指标继续写到 step 3,527。旧目录中的 `training_summary.json` 仍是早先 500-step 运行遗留内容，不能代表该目录最新 checkpoint。判断训练状态时应优先看 checkpoint 内保存的 `step/args/metrics` 和 `training_metrics.json`。

## 9. 主要证据文件

- 训练入口和默认参数：[`train_gen3c_lora.py`](../../multimodal_nvs/training/train_gen3c_lora.py)
- 当前数据 manifest：[`dataset_manifest.json`](../../outputs/nuscenes_online_trajectory_lora_121/dataset_manifest.json)
- 当前逐步指标：[`training_metrics.json`](../../outputs/nuscenes_online_trajectory_lora_121/training_metrics.json)
- nuScenes 转换：[`prepare_nuscenes_cam_front.py`](../../multimodal_nvs/data/prepare_nuscenes_cam_front.py)
- 当前 prepared 元数据：[`prepare_metadata.json`](../../prepared/nuscenes_cam_front_20scenes_12hz_352/prepare_metadata.json)
- RGB/depth/pose/K 加载和轨迹重采样：[`run_online_lidar_rgb_nvs.py`](../../multimodal_nvs/inference/run_online_lidar_rgb_nvs.py)
- LoRA 配置与注入：[`lora_config.py`](../../GEN3C/cosmos_predict1/diffusion/training/utils/peft/lora_config.py)、[`peft.py`](../../GEN3C/cosmos_predict1/diffusion/training/utils/peft/peft.py)、[`lora_attn.py`](../../GEN3C/cosmos_predict1/diffusion/training/utils/peft/lora_attn.py)
