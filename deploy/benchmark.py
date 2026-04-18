"""Benchmark INT8 ONNX student on Mac CPU single-thread to simulate edge deployment."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil


def bench(model_path: str, out_path: str, sample_rate: int = 16000,
          clip_sec: float = 3.0, n_warmup: int = 10, n_runs: int = 100):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(model_path, sess_options=opts,
                                providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    rng = np.random.default_rng(0)
    # Student graph expects log-Mel features [B, 80, frames]; 3 s @ hop 160 -> 301 frames.
    n_frames = int(clip_sec * sample_rate) // 160 + 1
    wav = rng.standard_normal((1, 80, n_frames), dtype=np.float32)

    for _ in range(n_warmup):
        sess.run(None, {input_name: wav})

    rss_before = psutil.Process().memory_info().rss

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess.run(None, {input_name: wav})
        times.append(time.perf_counter() - t0)

    rss_peak = psutil.Process().memory_info().rss

    avg = float(np.mean(times))
    std = float(np.std(times))
    rtf = avg / clip_sec
    size_mb = Path(model_path).stat().st_size / 1e6

    result = {
        "model": model_path,
        "size_mb": round(size_mb, 3),
        "avg_latency_sec": round(avg, 4),
        "std_latency_sec": round(std, 4),
        "rtf": round(rtf, 4),
        "peak_rss_mb": round(rss_peak / 1e6, 2),
        "rss_delta_mb": round((rss_peak - rss_before) / 1e6, 2),
        "clip_sec": clip_sec,
        "n_runs": n_runs,
        "threads": 1,
        "provider": "CPUExecutionProvider",
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="results/student_int8.onnx")
    ap.add_argument("--out", default="results/benchmark.json")
    args = ap.parse_args()
    bench(args.model, args.out)
