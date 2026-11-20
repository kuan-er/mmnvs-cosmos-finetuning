# 相机—LiDAR 标定填写说明

## 1. 可直接填写的模板

模板文件：

```text
configs/calibration/bench2drive_measured_calibration.template.json
```

拿到标定结果后先复制，不要覆盖模板：

```bash
cp configs/calibration/bench2drive_measured_calibration.template.json \
   configs/calibration/bench2drive_measured_calibration.json
```

将 JSON 中所有 `null` 替换为标定工具输出的数值。

## 2. 字段定义

### 图像尺寸

```json
"image_width": 1920,
"image_height": 1080
```

必须是标定参数对应的原始 RGB 分辨率。改变相机分辨率、裁剪或缩放后不能直接复用未经缩放的内参。

### 相机内参

```json
"camera_model": "pinhole",
"K": [
  [fx, 0.0, cx],
  [0.0, fy, cy],
  [0.0, 0.0, 1.0]
]
```

当前接口支持 pinhole 相机模型。`K` 使用原始 RGB 分辨率下的像素单位。

### 畸变参数

OpenCV/ROS 常见的 plumb-bob 顺序：

```json
"distortion_model": "plumb_bob",
"distortion": [k1, k2, p1, p2, k3]
```

也支持 OpenCV 的 4、5、8、12 或 14 个系数。如果标定输出的图像已经去畸变，可填写：

```json
"distortion_model": "none",
"distortion": []
```

不要把 fisheye/equidistant 的 4 个参数直接填入 plumb-bob；当前准备脚本尚不支持鱼眼模型。

### LiDAR 到相机外参

推荐填写：

```json
"T_camera_lidar": [
  [r00, r01, r02, tx],
  [r10, r11, r12, ty],
  [r20, r21, r22, tz],
  [0.0, 0.0, 0.0, 1.0]
]
```

其定义为列向量左乘：

```text
p_camera = T_camera_lidar × p_lidar
```

- 旋转矩阵必须正交且行列式为 `+1`。
- 平移单位必须为米。
- 矩阵在 JSON 中按行填写。

如果标定软件只输出相反方向：

```text
p_lidar = T_lidar_camera × p_camera
```

可将 JSON 键名改为 `T_lidar_camera`，准备脚本会自动求逆。文件中必须且只能出现 `T_camera_lidar` 或 `T_lidar_camera` 之一。

### 相机时间偏移

```json
"camera_to_lidar_time_offset_ms": 0.0
```

定义为：

```text
用于对齐的相机时间 = 相机文件原始时间 + camera_to_lidar_time_offset_ms
```

示例：同一物理事件的相机时间戳比 LiDAR 晚 20 ms，需要将相机时间向前移动，因此填写 `-20.0`。若已经硬件同步或暂时不知道，填写 `0.0`。

## 3. 仅校验标定文件

下面的命令只检查字段、图像尺寸、内参、畸变长度和 SE(3) 外参，不写 prepared 数据：

```bash
cd /inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS

RAW_SEQ=/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/datasets/bench2drive_2026_7_30/sequence_0013

.pixi/envs/default/bin/python -m multimodal_nvs.data.prepare_bench2drive_sequence \
  --raw-sequence "$RAW_SEQ" \
  --calibration-json configs/calibration/bench2drive_measured_calibration.json \
  --check-calibration
```

模板中的 `null` 未替换时会明确报错。校验成功后会打印统一方向的 `T_camera_lidar`。

## 4. 使用真实标定重新准备数据

不要覆盖当前近似标定的 prepared 目录，先生成新目录以便 A/B 对比：

```bash
RAW_SEQ=/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/datasets/bench2drive_2026_7_30/sequence_0013
PREP_SEQ=/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/sunyulin/MultiModalNVS/prepared/sequence_0013_measured_calib

.pixi/envs/default/bin/python -m multimodal_nvs.data.prepare_bench2drive_sequence \
  --raw-sequence "$RAW_SEQ" \
  --output-sequence "$PREP_SEQ" \
  --calibration-json configs/calibration/bench2drive_measured_calibration.json
```

成功后会额外保存完全解析后的标定快照：

```text
prepared/sequence_0013_measured_calib/calibration_resolved.json
```

## 5. 必须重新生成的内容

替换真实内外参后必须重新生成：

1. `prepared/.../images`：如果存在畸变，将使用真实畸变参数去畸变。
2. `prepared/.../poses`：使用真实 LiDAR↔Camera 外参推导相机位姿。
3. `prepared/.../calib`：写入真实内参和外参。
4. `prepared/.../depth`：点云投影和 dense depth 都依赖真实标定，不能复用近似标定产生的 depth。
5. 最终 chunked/framewise 视频。

生成新 depth 时使用：

```text
--intrinsics-source calib
--intrinsics-source-image-size 1080 1920
```

`predict_dense_depth.py` 会从新 `calib/*.txt` 读取填写的真实 K，并自动从原始 RGB 分辨率缩放到 `--image-size`，无需再次手工填写或计算 `fx/fy/cx/cy`。若真实标定对应的分辨率不是 `1080×1920`，这里应使用 JSON 中的 `image_height image_width`。

## 6. 标定结果验收

仅通过数值校验还不够。正式生成前应将 LiDAR 点投影到 RGB 图像并检查：

- 墙角、路沿、柱子和建筑边缘是否重合。
- 左右方向是否颠倒。
- 近距离物体是否存在固定平移误差。
- 车辆运动时是否出现随速度变化的错位；若有，优先检查时间偏移和点云 deskew。

当前近似标定保留在：

```text
configs/calibration/bench2drive_approximate_calibration.json
```

它只用于没有真实标定时的运动方向验证，不应作为最终数据标定。
