# 在新算力上接续实验

## 需要独立迁移的资产

GitHub 仓库只保存代码、配置、实验清单和结果摘要。以下资产没有随代码上传，必须在旧存储仍可访问时另行复制，并校验大小和 SHA-256：

1. 最后完整的 `step_001805`：FSDP 模型/优化器分片、`.metadata`、4 个 `rng_rank_*.pt`、`complete.json`。续训必须保留完整目录。
2. 验证 loss 最好的 `step_000175`，供对比；LoRA `adapter_last.pt`，供初始化和历史复现。
3. `dataset_manifest.json`、`lora/dataset_manifest.json`、`lora/latents/`、`prepared/`。数据划分与 checkpoint 中的 manifest SHA-256 必须一致。
4. 原始数据、标定文件及下载来源。基础模型和 VAE 可以按原版本重新获取，也可以独立复制。

旧位置见 `docs/EXPERIMENT_20261105.md`。此文档不表示模型资产已迁移；目前仓库创建只完成了代码备份。

## 建议的新服务器目录

```text
/data/mmnvs-workspace/
  models/Gen3C-Cosmos-7B/model.pt
  models/Cosmos-Tokenize1-CV8x8x8-720p/
  cache/
  data/data_261103/
  experiments/data_261103_20261105/
    dataset_manifest.json
    lora/adapter_last.pt
    lora/dataset_manifest.json
    lora/latents/
    prepared/
    full_continued_20261106_until_reclaimed/checkpoints/step_000175/
    full_continued_20261106_until_reclaimed/checkpoints/step_001805/
```

路径可以改变，修改 `config/runtime.local.json` 即可。`runtime.example.json` 是通用模板；`runtime.chuangzhi.example.json` 仅保留旧平台示例。新服务器不需要旧 broker、server 14 或旧 H100 hostname。

## 环境与运行

- Linux/CUDA、PyTorch、FSDP、GEN3C 依赖需按新 GPU 环境安装。
- `environment/pip-freeze.txt` 是旧环境实测记录，含 editable/local 包引用，不是直接跨平台安装保证。
- `requirements-pinned.txt` 是固定版本项；CUDA、torch、Transformer Engine 等要核对兼容性。
- 原实验使用四张 80 GB H100。当前严格续训入口要求四个 rank、相同 batch/lr/seed 和空闲 GPU；换卡或修改训练配置后需要另做显存及恢复检查。

```bash
cp config/runtime.example.json config/runtime.local.json
# 编辑本地配置，确认 Python、workspace、experiment、checkpoint。
python3 tools/run.py resume --config config/runtime.local.json --output /data/mmnvs-workspace/experiments/full_resume_NEW
```

打印命令不会训练。准备好 GPU 后，增加 `--expected-hostname ACTUAL_GPU_HOST --execute` 并使用调度器或 nohup。该续训配方没有固定步数上限，也不会基于 loss 自动停止；输出目录必须全新，原 checkpoint 保持不变。

启动后核对 `resume-verification.json`：恢复 step、各 rank 优化器 step、RNG 恢复和验证 loss。看到后续 `status.json` 更新及完整 checkpoint 后，才算续训成功。停止时使用训练 worker 的协调 SIGTERM 流程，等待保存完成，避免只杀 torchrun 父进程。

推理使用 `tools/run.py infer`，默认选择固定的 6 个训练或测试片段、每片段 2 个随机种子。评分用 `tools/score_inference.py`。该路径依赖已有 latent 缓存；新数据需要先重新准备 RGB/LiDAR、数据划分和缓存。

## 历史代码边界

历史 `experiment/control/` 和部分 `project/scripts/` 仍含原平台的绝对路径。它们用于追溯已经跑过的实验，不是通用新平台入口。新 `tools/` 路径已改为配置驱动，但还需在新 GPU 上完成真实加载、训练更新、checkpoint 保存/恢复及推理验收。
