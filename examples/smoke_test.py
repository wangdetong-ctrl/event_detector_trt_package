#!/usr/bin/env python3
import argparse
import numpy as np
from event_detector_trt import TensorRTDetector

parser = argparse.ArgumentParser()
parser.add_argument("--engine", required=True)
parser.add_argument("--batch", type=int, default=2)
parser.add_argument("--height", type=int, default=384)
parser.add_argument("--width", type=int, default=640)
parser.add_argument("--gpu-id", type=int, default=0)
args = parser.parse_args()

model = TensorRTDetector(args.engine, args.gpu_id)
x = np.zeros((args.batch, 3, args.height, args.width), dtype=np.float32)
y = model.infer_batch_raw(np.ascontiguousarray(x))
assert y.shape[0] == args.batch and y.ndim == 3 and y.shape[2] == 6, y.shape
assert np.isfinite(y).all(), "TensorRT output contains NaN/Inf"
print("PASS")
print("engine:", model.engine_path)
print("input:", model.input_name, model.input_dtype)
print("output:", model.output_name, model.output_dtype, y.shape)
print("profile:", model.profile_summary)
print("timing:", model.last_timing)
