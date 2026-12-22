# event-detector-trt：原生C++ TensorRT推理模块

本模块为现有交通事件检测项目增加独立的TensorRT C++推理后端。原有`event_detector`（ONNX Runtime C++）不修改，作为对照和回退版本保留。

## 1. 当前项目中的数据接口

现有`src/m03_detection/preprocess.py`中的`Stack_Batch_Img`已经生成连续的`float32`数组：

- 输入形状：`[B,3,H,W]`
- 通道顺序：RGB
- 内存布局：NCHW、C-contiguous
- 数值范围：`[0,1]`
- 双路测试尺寸：`[2,3,384,640]`

本模块直接接收该数组，不再执行BGR/RGB转换、HWC/CHW转换或`/255`归一化，避免重复预处理。

当前TensorRT Engine来自原YOLOv10s端到端ONNX图，输出预期为`[B,300,6]`，每行`[x1,y1,x2,y2,confidence,class_id]`。图内NMS已保留，本模块不再执行第二次NMS，也不在C++中做置信度/类别过滤；这些工作仍由现有Python `Model_NMS._filter_onnx()`完成。

## 2. 环境

目标环境：Ubuntu 24.04、Python 3.10、RTX 3070 Ti、CUDA Toolkit 13.1、TensorRT 10.15.1。

假定SDK目录为：

```text
$HOME/opt/tensorrt/TensorRT-10.15.1.29
/usr/local/cuda-13.1
```

需要`g++`、CMake 3.20+、CUDA Toolkit、TensorRT开发包（include/lib）、Python开发头文件、NumPy、pybind11。

## 3. 编译安装

```bash
conda activate event_monitor_py310
cd /path/to/event_detector_trt

export TENSORRT_ROOT="$HOME/opt/tensorrt/TensorRT-10.15.1.29"
export CUDAToolkit_ROOT=/usr/local/cuda-13.1
export PATH="$CUDAToolkit_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$TENSORRT_ROOT/lib:$CUDAToolkit_ROOT/lib64:${LD_LIBRARY_PATH:-}"

python -m pip install numpy pybind11 scikit-build-core
bash tools/build_install.sh
```

注意：不要卸载原有`event_detector`包，也不要把TensorRT模块改名为`_event_detector`。本模块使用独立包名`event_detector_trt`和扩展名`_event_detector_trt`，以免覆盖原ONNX Runtime版本。

## 4. 最小测试

```bash
python examples/smoke_test.py \
  --engine "$HOME/桌面/wang/event_monitor/weights/tensorrt/detect_tunnel_yolov10s_20261103_fp16.engine" \
  --batch 2 --height 384 --width 640
```

通过标准：

- Engine能够成功反序列化；
- 输入名为`images`，输出名为`output0`（以运行时打印为准）；
- 输出形状为`(2,300,6)`；
- 输出为float32且不包含NaN/Inf；
- profile接受`2x3x384x640`。

## 5. 性能测试

```bash
python examples/benchmark.py \
  --engine "$HOME/桌面/wang/event_monitor/weights/tensorrt/detect_tunnel_yolov10s_20261103_fp16.engine" \
  --batch 2 --height 384 --width 640 --warmup 50 --iterations 300
```

脚本会报告：

- Python调用墙钟耗时；
- C++输入缓冲区复制耗时；
- H2D传输耗时；
- TensorRT enqueue主机提交耗时；
- GPU推理耗时；
- D2H传输耗时；
- 输出复制耗时；
- 端到端C++调用总耗时。

## 6. Python调用

```python
import numpy as np
from event_detector_trt import TensorRTDetector

trt = TensorRTDetector(
    engine_path="weights/tensorrt/detect_tunnel_yolov10s_20261103_fp16.engine",
    gpu_id=0,
)

# stack_img_np就是现有Stack_Batch_Img生成的数组，不需要重新转换
assert stack_img_np.dtype == np.float32
assert stack_img_np.ndim == 4
stack_img_np = np.ascontiguousarray(stack_img_np)
pred = trt.infer_batch_raw(stack_img_np)  # [B,300,6] float32
print(trt.last_timing)
```

## 7. 接入现有检测进程时的原则

1. 只替换`Model_NMS`推理进程中的模型前向调用，不动`Stack_Batch_Img`。
2. 不再执行`torch.from_numpy(stack_img).to(self.device)`，因为TensorRT C++会自行完成H2D传输。
3. `pred = trt.infer_batch_raw(stack_img_np)`。
4. 将输出标记为端到端ONNX格式（当前NMS进程用`is_onnx`选择`_filter_onnx`分支），因为TensorRT Engine保留了原ONNX图内NMS，不能再调用普通`non_max_suppression`。
5. 后续的结果过滤、摄像头帧对齐、ByteTrack、事件判断、证据保存、Kafka/HTTP均保持原样。
6. 第一次只在隧道模型路径上验证；如果高速/普通道路摄像头也要切换，必须先为对应`detect_custom_yolov10s_20261104.onnx`生成并验证匹配的TensorRT Engine。

## 8. 重要验证边界

该包针对TensorRT 10.x API编写，使用运行时读取Engine的实际输入/输出类型，因此可兼容FP32或FP16 I/O（内部FP16计算并不等于I/O一定为FP16）。本交付尚未在用户的RTX 3070 Ti目标机上编译；必须完成目标机编译、Engine反序列化、输出对齐和双路视频压力测试后，才能接入生产进程。
