# MMNVS Cosmos Fine-tuning

基于 MultiModalNVS / GEN3C-Cosmos-7B 的 RGB/LiDAR 条件视频生成实验代码，包含数据准备、LoRA、全量 DiT 续训、推理和视频评测。

这是研究协作仓库。模型权重、训练 checkpoint、数据和 CUDA 环境单独存放；本仓库不包含这些大文件。

## 快速开始

```bash
git clone https://github.com/kuan-er/mmnvs-cosmos-finetuning.git
cd mmnvs-cosmos-finetuning
python3 tools/check_repository.py
cp config/runtime.example.json config/runtime.local.json
```

编辑 `config/runtime.local.json`：设置新服务器的 Python、工作区、实验目录和 checkpoint 路径。`project`、`control` 相对配置文件所在目录解析。第三方运行源码已经随仓库保存，不需要 `git submodule update`。

先查看准备执行的命令，默认不会运行 GPU 任务：

```bash
python3 tools/run.py resume --config config/runtime.local.json --output /data/mmnvs-workspace/experiments/full_resume_NEW
python3 tools/run.py infer --config config/runtime.local.json --split test --gpu 0 --output /data/mmnvs-workspace/experiments/eval_NEW
```

在已核实的 Linux GPU 节点上，使用 `--expected-hostname 实际主机名 --execute` 执行。长任务应通过调度器或 `nohup` 启动。`--split train` 用于训练集推理，`--checkpoint /path/to/checkpoint` 可以指定后续 checkpoint。输出目录必须是新目录。

推理完成后，用安装了依赖的环境计算指标并生成对比视频：

```bash
/opt/conda/envs/cosmos_dit/bin/python tools/score_inference.py /data/mmnvs-workspace/experiments/eval_NEW
```

完整资产清单及迁移步骤见 [迁移说明](docs/MIGRATION.md)。历史参数、源平台路径和具体评测流程见 [实验记录](docs/EXPERIMENT_20261105.md)。

## 代码地图

| 目录 / 文件 | 用途 |
| --- | --- |
| `project/multimodal_nvs/` | 数据、条件构建、训练、在线推理、refinement |
| `project/GEN3C/cosmos_predict1/` | GEN3C / Cosmos 模型、采样器、tokenizer 和配置 |
| `project/predict_dense_depth.py` | 稀疏 LiDAR → 稠密深度 |
| `experiment/control/train_lora_core.py` | latent 缓存和 EDM 去噪训练目标 |
| `experiment/control/train_lora.py` | 固定数据划分下的 LoRA 训练 |
| `experiment/control/train_full.py` | 全量 DiT / FSDP 训练 |
| `experiment/control/continuation/` | 续训、checkpoint 管理、历史评测脚本 |
| `tools/run.py` | 可配置的续训 / 推理入口，默认仅输出计划 |
| `tools/infer_checkpoint.py` | 指定 checkpoint 在训练集 / 测试集上推理 |
| `tools/score_inference.py` | PSNR、SSIM、MAE 和对比视频 |
| `experiment/metadata/` | 数据划分、配置、checkpoint 完成标记，不含权重 |
| `environment/` | 环境版本和历史准备脚本 |
| `results/` | 实验结果摘要 |
| `provenance/` | 来源、修改说明和文件校验记录 |

## 当前实验基线

数据集 `SJTU-Ean/data_261103`：25 个训练序列、9 个验证序列、36 个测试序列。先 LoRA 714 个实际 optimizer updates，再全量 DiT 训练至 1805 步。全量阶段使用 4×H100 80GB，每卡 batch 12、总 batch 48、学习率 `1e-6`。

| 全量 DiT | 训练集 PSNR / SSIM | 测试集 PSNR / SSIM |
| --- | --- | --- |
| 175 步 | 17.52 / 0.551 | 15.94 / 0.487 |
| 1805 步 | 19.81 / 0.619 | 16.33 / 0.505 |

生成评测分别使用 6 个固定片段 × 2 个随机种子，仅统计非锚点帧。175 步的验证去噪 loss 更低；1805 步的这批生成指标更高。训练 loss 与生成质量不能等同，同域保留序列也不能证明全新场景泛化。

## 验证范围

本仓库已做文件完整性、Python 语法、历史 checkpoint 保留策略和命令规划检查。已提供 `docs/ci/cpu-checks.yml.example` 作为 GitHub Actions 模板，运行相同的 CPU 检查，不下载模型、不运行训练。当前 GitHub OAuth 授权没有 workflow scope，本次先保留模板；后续取得相应授权再放到 `.github/workflows/checks.yml` 启用。

可配置入口整理后尚未在新 GPU 上完成端到端验收。`experiment/control/` 的原始脚本包含旧平台绝对路径、主机名和实验约束，作为历史版本保存；新节点优先使用 `tools/` 入口。旧脚本不能不经配置就重跑。

## 源码来源

保留上游版权及许可证，详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。本仓库保留了经过实验使用的第三方源码修改，不能将其直接替换成上游最新版。没有为整个混合来源仓库统一套用新的开源许可证。

校验清单 `FILES.sha256.json` 记录当前提交的文件内容。编辑文件后，可用 `python3 tools/update_manifest.py` 更新清单，再运行 `python3 tools/check_repository.py`。
