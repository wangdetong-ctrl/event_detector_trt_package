#!/usr/bin/env python3
import argparse
import statistics
import time

import numpy as np
from event_detector_trt import TensorRTDetector


def percentile(values, p):
    return float(np.percentile(np.asarray(values, dtype=np.float64), p))


def main():
    parser = argparse.ArgumentParser(description="Benchmark native TensorRT detector")
    parser.add_argument("--engine", required=True)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--gpu-id", type=int, default=0)
    args = parser.parse_args()

    detector = TensorRTDetector(args.engine, args.gpu_id)
    x = np.random.random((args.batch, 3, args.height, args.width)).astype(np.float32)
    x = np.ascontiguousarray(x)

    print("Engine:", detector.engine_path)
    print("GPU:", detector.gpu_id)
    print("I/O:", detector.input_name, detector.input_dtype, "->",
          detector.output_name, detector.output_dtype)
    print("Profile:", detector.profile_summary)
    print("Input:", x.shape, x.dtype)

    for _ in range(args.warmup):
        y = detector.infer_batch_raw(x)
    print("Output:", y.shape, y.dtype, "finite:", bool(np.isfinite(y).all()))

    wall_ms = []
    timing_rows = []
    for _ in range(args.iterations):
        t0 = time.perf_counter()
        y = detector.infer_batch_raw(x)
        wall_ms.append((time.perf_counter() - t0) * 1000.0)
        timing_rows.append(detector.last_timing)

    print("\n========== Python-call wall latency ==========")
    print(f"mean={statistics.mean(wall_ms):.4f} ms  "
          f"p50={percentile(wall_ms, 50):.4f} ms  "
          f"p95={percentile(wall_ms, 95):.4f} ms  "
          f"p99={percentile(wall_ms, 99):.4f} ms")
    print(f"images/s={args.batch * 1000.0 / statistics.mean(wall_ms):.2f}")

    keys = ["input_copy_ms", "h2d_ms", "enqueue_ms", "inference_ms",
            "d2h_ms", "output_copy_ms", "total_ms"]
    print("\n========== C++ internal timing ==========")
    for key in keys:
        vals = [float(row[key]) for row in timing_rows]
        print(f"{key:18s} mean={statistics.mean(vals):.4f} ms  "
              f"p50={percentile(vals, 50):.4f} ms  p95={percentile(vals, 95):.4f} ms")


if __name__ == "__main__":
    main()
