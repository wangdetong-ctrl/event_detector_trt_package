#!/usr/bin/env bash
set -euo pipefail

# Run after activating event_monitor_py310.
export TENSORRT_ROOT="${TENSORRT_ROOT:-$HOME/opt/tensorrt/TensorRT-10.15.1.29}"
export CUDAToolkit_ROOT="${CUDAToolkit_ROOT:-/usr/local/cuda-13.1}"
export PATH="$CUDAToolkit_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$TENSORRT_ROOT/lib:$CUDAToolkit_ROOT/lib64:${LD_LIBRARY_PATH:-}"

python - <<'PY'
import sys
print("Python:", sys.executable)
print("Version:", sys.version)
import numpy, pybind11
print("NumPy:", numpy.__version__)
print("pybind11:", pybind11.__version__)
PY

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DTENSORRT_ROOT="$TENSORRT_ROOT" \
  -DCUDAToolkit_ROOT="$CUDAToolkit_ROOT"
cmake --build build --parallel "$(nproc)"
python -m pip install --no-build-isolation --no-deps .

python - <<'PY'
import event_detector_trt
print("Installed:", event_detector_trt.__file__)
print("Version:", event_detector_trt.__version__)
PY
