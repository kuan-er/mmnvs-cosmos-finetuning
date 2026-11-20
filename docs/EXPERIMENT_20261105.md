# MMNVS / Cosmos-7B 训练与推理代码包

整理日期：2026-11-20。此目录用于继续 `data_261103` 实验、检查代码和在新 GPU 节点上运行推理。

## 从哪里开始

- 看训练流程：`experiment/control/workflow.py`。
- 看实际训练目标：`experiment/control/train_lora_core.py` 中的 `loss_on_clip`。
- 继续全量 DiT：`tools/run.py resume`。
- 使用指定 checkpoint 推理：`tools/run.py infer`。
- 生成对比视频、计算指标：`tools/score_inference.py`。
- 看现有结果：`results/`。

这是源码和配置包。模型权重、训练 checkpoint、原始数据、latent 缓存与 Linux/CUDA 环境仍在共享盘。Mac 可以阅读、编辑、校验以及打印运行命令；正式运行需要 GPU 节点。本次整理没有启动训练，也没有重新申请 GPU。

## 目录

```text
project/                         项目工作树中的训练/推理相关源码
  multimodal_nvs/                 数据准备、RGB/LiDAR 条件、训练、在线推理、refinement
  GEN3C/cosmos_predict1/          Cosmos/GEN3C 模型、采样、tokenizer、配置
  Depth-Estimation/              辅助深度估计源码，不含模型权重
  predict_dense_depth.py         稀疏 LiDAR → 稠密深度
  configs/                      标定配置
  scripts/                      项目原有训练/验证脚本
  docs/                         项目说明
experiment/
  control/                      本次实验实际使用的脚本，原样保存
    continuation/               持续训练、checkpoint 保留策略、训练集/测试集评测
  metadata/                     数据划分、批量大小、运行配置、checkpoint 完成标记
environment/                    已有环境的版本记录与历史环境准备脚本
config/runtime.example.json     新入口的路径、GPU 与训练参数
tools/                          可配置的续训、推理、评分入口及代码完整性检查
results/                        已完成实验的结果摘要
provenance/                     来源、Git revision、原文件 SHA-256、整理验证记录
FILES.sha256.json               本目录文件清单与校验值
```

`project/` 是远端工作树的源码快照，包含当时未提交的修改，不等同于纯净 Git checkout。保留了 GEN3C 的 Python 运行代码及许可证；未带 Git 历史、GUI/C++ 可视化工程、展示视频、示例数据、notebook、Depth-Anything 的训练数据清单。它不是完整仓库镜像，也不宣称能离线重建所有第三方 CUDA 依赖。`environment/pip-freeze.txt` 是原始环境记录；`requirements-pinned.txt` 仅提取其中固定版本项，仍需单独处理 editable 包、本地 wheel 和 CUDA 匹配。

## 已有资产与状态

共享工作区：

```text
/inspire/hdd2/project/roboticsystem2/ky26063/mmnvs-workspace
```

实验目录：

```text
/inspire/hdd2/project/roboticsystem2/ky26063/mmnvs-workspace/experiments/data_261103_20261105
```

| 资产 | 工作区内相对路径 |
| --- | --- |
| Python 环境 | `envs/cosmos_dit/bin/python` |
| Gen3C-Cosmos-7B 基础权重 | `models/Gen3C-Cosmos-7B/model.pt` |
| 冻结的视频 VAE | `models/Cosmos-Tokenize1-CV8x8x8-720p/` |
| 原始数据 | `data/data_261103/extracted/dataset/` |
| 处理后的 RGB、位姿、深度 | `experiments/data_261103_20261105/prepared/` |
| latent 缓存 | `experiments/data_261103_20261105/lora/latents/` |
| LoRA 714 步权重 | `experiments/data_261103_20261105/lora/adapter_last.pt` |
| 全量 63 步 | `experiments/data_261103_20261105/full/checkpoints/step_000063/` |
| 验证 loss 最低的 175 步 | `experiments/data_261103_20261105/full_continued_20261106_until_reclaimed/checkpoints/step_000175/` |
| 最后完成的 1805 步 | `experiments/data_261103_20261105/full_continued_20261106_until_reclaimed/checkpoints/step_001805/` |

11 月 6 日已正常停止在全量 1805 步。之后的恢复尝试未启动，用户确认 H100 被回收。`run_resumed_1805.py` 只是当时准备好的脚本，不能作为已续训的证据。11 月 20 日整理时通过 CPU 节点读取了源码、LoRA 权重文件存在性与 175/1805 步完成标记；本次没有重新加载全部 checkpoint 张量。

## 新节点上继续训练

先把整个代码包放到新节点可访问的目录，复制 `config/runtime.example.json` 为自己的配置。`project` 与 `control` 相对配置文件解析；其余共享路径按实际位置调整。不要将例子中的原始输出路径当成新输出目录。

这个入口默认只打印计划，不执行：

```bash
cd /path/to/mmnvs-training-kit-20261120
python3 tools/run.py resume \
  --config config/runtime.example.json \
  --output /inspire/hdd2/project/roboticsystem2/ky26063/mmnvs-workspace/experiments/data_261103_20261105/full_resume_NEW
```

确认节点主机名、资产路径和显卡后，在 GPU 节点本身运行。将 `NEW_GPU_HOSTNAME` 替换为新节点 `hostname` 的实际输出：

```bash
nohup python3 tools/run.py resume \
  --config config/runtime.example.json \
  --output /inspire/hdd2/project/roboticsystem2/ky26063/mmnvs-workspace/experiments/data_261103_20261105/full_resume_NEW \
  --expected-hostname NEW_GPU_HOSTNAME --execute \
  > resume_NEW.log 2>&1 < /dev/null &
```

当前配置保留原训练参数：4 个 FSDP rank、每卡 batch 12、总 batch 48、学习率 `1e-6`、seed 43。恢复模型、AdamW 状态和各 rank RNG，复算验证 loss 并检查优化器 step；首次更新保存一次，之后每 25 步验证并保存。保持无限续训，直到主动停止或节点终止，不根据 loss 自动早停。新目录保留最近两个完整 checkpoint，加上验证 loss 最优 checkpoint；以前的 63/175/1805 步目录不参与清理。

应检查新目录中的 `resume-verification.json`、`status.json`、`latest_checkpoint.json` 和 GPU 进程，不能只凭后台 PID 判断启动成功。不要用这条无限续训命令做冒烟测试。该入口不更新老实验的 `active-continuation.json`，查看新目录即可。

如需从头重跑 LoRA 714 → 全量 63 的完整流程，参考 `experiment/control/workflow.py` 及其 `lora_args` / `full_args`。旧 workflow 含原主机名和绝对目录，需针对新实验独立配置，不能原样重跑覆盖原实验。环境准备脚本也含历史绝对路径；同一共享环境可用时优先复用，不要盲目重建。

## 推理与视频评测

下面先打印第 1805 步在测试集上的推理命令：

```bash
python3 tools/run.py infer \
  --config config/runtime.example.json --gpu 0 --split test \
  --output /inspire/hdd2/project/roboticsystem2/ky26063/mmnvs-workspace/experiments/data_261103_20261105/eval_NEW_test1805
```

实际执行时加上 `--expected-hostname NEW_GPU_HOSTNAME --execute`，长任务使用 `nohup ... > inference.log 2>&1 < /dev/null &`。`--split train` 改为训练集；`--checkpoint /absolute/path/to/step_XXXXXX` 可以使用后续新 checkpoint。输出目录必须尚不存在。

推理沿用已验证评测的条件与采样方式：65 帧、5 FPS、352×640、1 Hz 真实 RGB 锚点、逐帧 LiDAR 条件、35 步采样、seed 42 和 123、guidance 0。测试集计算全部 36 个序列的固定噪声 loss；训练集每个 sequence 选中间的实际训练窗口，共 25 个。生成视频均为按序号均匀选取的 6 个片段，每片段 2 个随机种子，不根据效果挑片。

完成后使用同一 Linux 环境做 CPU 评分：

```bash
/inspire/hdd2/project/roboticsystem2/ky26063/mmnvs-workspace/envs/cosmos_dit/bin/python \
  tools/score_inference.py \
  /inspire/hdd2/project/roboticsystem2/ky26063/mmnvs-workspace/experiments/data_261103_20261105/eval_NEW_test1805
```

输出包含单独生成视频、真实 RGB、VAE 重建、lossless `frames.npy`、`metrics.json` 及 `comparisons/` 下的真实画面/生成画面对比视频。PSNR、SSIM、MAE 只计算非锚点帧。这是 RGB/LiDAR 条件生成；训练集结果不能证明泛化，同域测试序列也不能证明新场景泛化。65 帧窗口可能不覆盖完整转弯，选完整转弯片段需另定评测清单。

## 原始脚本与整理后入口的区别

`experiment/control/` 保持原文件内容，用于追溯实验。其中不少脚本固定了服务器 14、原 H100 hostname、共享目录或旧 checkpoint 名称，不能把它们当成换机器后即开即用的入口。原始测试集、训练集评测脚本仍保留，便于复现对比布局。

`tools/run.py`、`tools/infer_checkpoint.py`、`tools/score_inference.py` 是整理时新增的可配置入口。续训调用原来的 trainer，推理沿用原 evaluator 的采样与 reload 检查；具体差异见 `provenance/adaptations.json`。本次仅做源码校验、语法检查和命令规划检查，没有新 GPU 节点，因此不宣称新增入口已经完成 GPU 端到端验收。

检查还发现原项目辅助命令 `monocular_depth_estimation.py` 的 MoGe 分支存在缩进语法错误；仅在本包修正了缩进，原文件逐字保存在 `provenance/originals/`。远端工作树未修改，历史训练脚本未修改。

完整性检查：

```bash
python3 tools/verify_files.py
```

`provenance/remote-source-files.json` 记录远端原文件 SHA-256，`provenance/local-source-files.json` 记录补入的本地文件；`FILES.sha256.json` 覆盖最终整理包。认证令牌、连接配置和个人账号信息不包含在包内。
