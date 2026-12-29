# DMS 六模型感知与特征提取

当前默认配置与 `test_coco_phone.bat` 一致。支持图片、视频和摄像头，默认并行推理。

| 模型 | 功能 |
| --- | --- |
| YOLOv8m COCO，640 | 人体、手机、杯子、瓶子 |
| seven-m，960 | 香烟、已系和未系安全带 |
| MobileNetV3-Small V1 | 复核手机候选框 |
| YOLOv8n-face | 人脸框 |
| HRNet-W18 WFLW | 面部 98 点、眼口几何特征 |
| HRNet-W32 COCO | 人体 17 点 |

Windows NVIDIA 用户先运行 `install_gpu.bat`，再运行 `.venv/Scripts/python download_weights.py`。双击 `test_coco_phone.bat` 启动 GPU 0 和摄像头 0，同时保存标注视频与逐帧日志。按 Q 或 Esc 结束。如不需要完整录像，运行 `realtime_perception/start_camera.bat --device 0`。

## 默认检测接口

手机先通过 COCO 检测，再用 V1 对扩展后的局部图像复核，手机分数下限为 0.45。视频通常要求连续两帧确认。近期同位置有杯瓶证据时抑制弱手机框，稳定手机短暂丢失一帧后可用高分候选恢复。单图不使用时序。输出的 confidence 仍是 YOLO 分数。复核器不生成新框，也不改写其他物品类别。

`features.jsonl` 的 objects 保留 class_id、label、confidence 和原图像素 xyxy。人体框仍保存在 persons。未检出安全带不能推断未系。stage_ms 中 yolo_objects_ms 对应 COCO，yolo_cigarette_ms 对应香烟和安全带，phone_verifier_ms 对应手机复核。summary.json 中可核对 models、phone_verifier 和 phone_min_conf。

| label | class_id | 默认检测下限 |
|---|---:|---:|
| cell phone | 67 | 0.55 |
| cigarette | 80 | 0.45 |
| cup | 41 | 0.25 |
| bottle | 39 | 0.25 |
| seat_belt | 81 | 0.40 |
| no_seat_belt | 82 | 0.45 |

全局 `--conf` 默认为 0.25，手机另受 `--phone-min-conf` 限制。当前配置仅提取特征，不判断身份或行为。遮挡、手机侧面和瓶底正对镜头仍可能漏检。头部姿态为未标定的近似值。

## 旧版独立香烟模型

训练数据经去重、筛选和单类重映射，来源为 [DrivingMonitoringSystem 的 Phone-using v3](https://universe.roboflow.com/drivingmonitoringsystem/phone-using-dhjqe-ih4ts/dataset/3) 和 [cigarette 的 Cigarette v7](https://universe.roboflow.com/cigarette-c6554/cigarette-ghnlk/dataset/7)，均采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。在保留的 61 张测试图（41 个香烟框）上，mAP@50 为 83.2%，mAP@50:95 为 52.6%。阈值 0.25、IoU 0.5 时检出 31 个，误检 5 个，漏检 10 个。车内视频表现需另行验证。

## Windows NVIDIA GPU 视频测试（当前源码）

本机实测环境为 Windows、Python 3.13 x64、RTX 3060、驱动 610.60。安装需要支持 CUDA 13.2 的 NVIDIA 驱动。

1. 在源码目录运行 `install_gpu.bat`，安装 CUDA 版 PyTorch 并验证 GPU 张量运算。
2. 首次获取模型权重时运行 `.venv/Scripts/python download_weights.py`。
3. 把视频拖到 `benchmark_video.bat`。启动器使用 GPU 0，六模型并行。报告写入 `realtime_perception/outputs/benchmark-*/comparison.json`，其中包含设备名称和 CUDA 版本。

如需 CPU 对照，当前源码提供 `benchmark_video_cpu.bat`。下文的发行压缩包使用其自带的 CPU 启动器。

## 旧版四模型测试包

在 [Releases](https://github.com/Joker-wind/DMS/releases) 下载 `FourModelTest-parallel.zip`，其中包含四个预训练权重。解压后安装 Python 3.12 x64，运行 `install_cpu.bat`。安装依赖需要联网。

把同一段视频拖到 `benchmark_video.bat`，只测四模型并行。默认 CPU、4线程，无窗口、不录制视频，排除前5帧统计。将生成的 `realtime_perception/outputs/benchmark-*/comparison.json` 发回即可。建议使用30秒以上、包含人脸和上半身的视频，各电脑重复三次。

报告包含视频SHA256、软件环境、实际执行帧数、关键点输出帧数、平均及P95耗时。FPS是模型流水线吞吐率，不是摄像头采集帧率或屏幕延迟。漏检可能导致部分模型跳过，比较时也要检查有效输出帧数。

## 从代码启动

仓库自带 YOLOv8m COCO、seven-m、手机复核 V1 和备用香烟权重。download_weights.py 从旧发行包获取人脸、关键点及备用 YOLOv8s 权重。完成 Python 3.12 环境安装后运行：

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python download_weights.py
.venv/Scripts/python realtime_perception/benchmark_video.py "D:/test.mp4"
```

摄像头预览：双击 `realtime_perception/start_camera.bat`，Q或Esc退出。视频测速不访问摄像头。摄像头默认保存首帧预览及特征记录，不录制完整视频，输出目录已忽略。

NVIDIA GPU 测试需另装与驱动匹配的 GPU 版 torch/torchvision，使用 `--device 0`；服务器无显示可用视频测试。CPU与GPU报告分组比较。所有权重路径相对脚本位置解析。

## 调度

先并行运行三套YOLO，等待框结果并关联人脸与人体，再并行运行两套HRNet。同一输出记录对应同一帧。摄像头使用最新帧缓冲，文件视频逐帧处理。单CPU上的并行不保证加速。开发者可用 `--serial` 对照，`--no-body-pose` 关闭人体姿态。

## 来源

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)，通过pip依赖调用，遵循其许可证。
- [YOLO-face 社区权重](https://github.com/akanametov/yolo-face)。
- [HRNet 面部关键点](https://github.com/HRNet/HRNet-Facial-Landmark-Detection)，保留原始版权和MIT许可证。
- [HRNet 人体姿态](https://github.com/leoxiaobin/deep-high-resolution-net.pytorch)，源码保留原始版权标注。
- HRNet演示代码与任务权重由项目提供者的 `HRNet-demo-with-tests.zip` 引入，包内说明权重来源 [MMPose](https://github.com/open-mmlab/mmpose)。不声称为本项目原创训练成果。各权重文件校验值及原始下载记录保留在项目中。

仓库与发行包不包含个人摄像头图片、检测历史、测试视频或虚拟环境。使用说明见 `使用说明.txt`。
