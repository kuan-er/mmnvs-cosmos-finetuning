# 10Hz Geometry Warp + Single-Frame Refiner

## 1. 目的与当前状态

这是一条独立于 GEN3C 121 帧生成器的实验 pipeline：

```text
最新真实 RGB anchor + 最近两张生成 RGB
+ 各自对应的 10Hz LiDAR depth / camera pose / K
+ 当前 10Hz LiDAR depth / camera pose / K
→ depth-aware forward warp
→ z-buffer、当前 depth 遮挡检查和置信度融合
→ 只修复 hole/低置信区域的单帧 refiner
→ 当前 10Hz RGB
```

新增文件：

- `multimodal_nvs/refinement/online_warp_refiner.py`：在线有状态 API、GPU geometry warp、历史缓存和 refiner 接口。
- `multimodal_nvs/refinement/run_online_warp_refiner.py`：对 prepared sequence 做离线 replay，模拟在线 10Hz 输入。

原来的 `multimodal_nvs.inference.run_online_lidar_rgb_nvs` 没有被这条 pipeline 修改；GEN3C `chunked` 和实验性 `framewise` 命令仍可照常运行。

当前提供三个 refiner：

- `none`：只看 geometry warp，不填洞。
- `opencv`：OpenCV Telea inpaint 集成基线，不是 diffusion，也不代表最终质量。
- `diffusers`：可加载本地单帧 inpainting diffusion；它没有针对 LiDAR depth 训练，只用于接口验证。

最终版本应通过 `--refiner-plugin` 接入专门训练、蒸馏后的 depth-conditioned 单帧模型。

## 2. 历史缓存与防漂移设计

缓存固定为“一张真实 anchor + 最近两张生成帧”，而不是最近三张生成帧：

1. 收到 1Hz 真实 RGB 时直接输出，不经过 refiner。
2. 真实 RGB 成为新 anchor，清空旧生成历史。
3. 中间 10Hz 帧使用真实 LiDAR depth 保存几何；生成 RGB 只提供纹理。
4. refiner 生成的 hole 区域以低 confidence 写回历史，不能覆盖可靠的真实 warp。
5. 输出合成时，高置信 geometry warp 像素保持不变，refiner 只影响低置信区域。

因此它仍使用生成历史，但不会像旧 framewise 那样把整幅生成图作为下一次 121 帧 diffusion seed。

## 3. 双 4090 Geometry Smoke Test

先不运行 diffusion，只检查 pose、depth warp、遮挡和历史方向：

```bash
cd /inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS

PREP_SEQ=$PWD/prepared/sequence_0013_posefix

CUDA_VISIBLE_DEVICES=0,1 .pixi/envs/default/bin/python \
  -m multimodal_nvs.refinement.run_online_warp_refiner \
  --sequence-dir "$PREP_SEQ" \
  --output-dir outputs/sequence_0013_warp_smoke \
  --height 704 --width 1280 --fps 10 \
  --start-frame 000189 --max-frames 12 \
  --warp-device cuda:0 \
  --refiner none \
  --save-debug
```

主要检查：

```text
outputs/sequence_0013_warp_smoke/online_10hz_warp_refined.mp4
outputs/sequence_0013_warp_smoke/online_warp_metadata.json
outputs/sequence_0013_warp_smoke/debug/*_warp.png
outputs/sequence_0013_warp_smoke/debug/*_confidence.png
outputs/sequence_0013_warp_smoke/debug/*_refine_mask.png
```

`*_warp.png` 应表现为正常向前运动。若静态建筑边缘系统性错位，先修复内外参或时间同步，不要让 diffusion 掩盖几何错误。

## 4. OpenCV 集成基线

```bash
CUDA_VISIBLE_DEVICES=0 .pixi/envs/default/bin/python \
  -m multimodal_nvs.refinement.run_online_warp_refiner \
  --sequence-dir "$PREP_SEQ" \
  --output-dir outputs/sequence_0013_warp_opencv \
  --height 704 --width 1280 --fps 10 \
  --warp-device cuda:0 \
  --refiner opencv
```

OpenCV inpaint 只用于确认“warp → mask → refiner → hard preservation → history”的代码链路。大面积 disocclusion 会模糊或拉伸，不应作为质量结果。

## 5. 通用 Diffusers 接口

准备一个已经下载到共享存储的 inpainting model 后：

```bash
REFINER_MODEL=/path/to/local/inpainting-model

CUDA_VISIBLE_DEVICES=0,1 .pixi/envs/default/bin/python \
  -m multimodal_nvs.refinement.run_online_warp_refiner \
  --sequence-dir "$PREP_SEQ" \
  --output-dir outputs/sequence_0013_warp_diffusers_smoke \
  --height 704 --width 1280 --fps 10 \
  --start-frame 000189 --max-frames 12 \
  --warp-device cuda:0 \
  --refiner diffusers \
  --refiner-model "$REFINER_MODEL" \
  --refiner-device cuda:1 \
  --refiner-steps 4 --refiner-guidance 1.0 \
  --save-debug
```

这条 pipeline 是单进程双设备，不需要 `torchrun`。通用 inpainting model 不读取 current depth，通常也难以达到 100 ms；它只是 single-frame diffusion 的可运行接口基线。

## 6. Depth-Conditioned Plugin 接口

自定义 Python 模块导出 factory：

```python
def create_refiner(args):
    return MyDepthConditionedRefiner(args)

class MyDepthConditionedRefiner:
    def refine(self, condition):
        # condition.fused_rgb: H,W,3 uint8
        # condition.confidence/refinement_mask: H,W
        # condition.current_depth/current_depth_mask: H,W
        # condition.warped_frames: 三个独立 history warp
        return output_rgb_uint8
```

运行：

```bash
.pixi/envs/default/bin/python -m multimodal_nvs.refinement.run_online_warp_refiner \
  --sequence-dir "$PREP_SEQ" \
  --output-dir outputs/sequence_0013_warp_trained_refiner \
  --warp-device cuda:0 \
  --refiner-device cuda:1 \
  --refiner-plugin my_refiner:create_refiner
```

建议模型条件至少包含：

```text
fused RGB                 3 channels
geometry confidence       1 channel
refinement mask           1 channel
normalized current depth  1 channel
current depth valid mask  1 channel
```

若需要保留三个 history 的差异，可再分别编码 `warped_frames[i].image/depth/confidence`，不要先平均成一张图。

## 7. 训练数据要求

现有采集只有约 1Hz RGB，不能监督九张中间 10Hz 输出。训练时需要：

1. 采集或准备 10Hz RGB 真值。
2. 输入端隐藏每秒中间九张 RGB，只暴露 1Hz anchor。
3. 中间 RGB 仅作为 target 计算 loss。
4. 使用真实 10Hz LiDAR depth/pose 构建和部署完全一致的 warp condition。
5. 训练后期使用 scheduled sampling，把部分历史真值替换成模型生成帧。
6. 对历史图增加曝光、模糊、压缩和小位姿扰动，训练 refiner 抵抗递归误差。

推荐保留可靠区域的重建约束，并对 hole 区域使用 diffusion loss、L1/LPIPS 和相邻帧几何一致性损失。

## 8. 在线部署验收

`online_warp_metadata.json` 为每帧记录：

- `latency_ms`：`renderer.step()` 耗时，不包含 MP4 编码。
- `geometry_keep_ratio`：无需 refiner 的可靠像素比例。
- `history_sources`：anchor/生成历史、帧龄和 warp coverage。

在线 10Hz 要求单帧闭环稳定小于 100 ms。建议 GPU0 做 depth/warp，GPU1 做蒸馏后的 2–4 step refiner；如果单帧 diffusion 达不到预算，先使用轻量 feed-forward U-Net，再将 diffusion 作为离线 teacher。

当前近似外参只足以验证运动方向。真实相机内外参、硬件时间同步和 LiDAR deskew 仍是 geometry warp 获得高 coverage、低重影的前提。
