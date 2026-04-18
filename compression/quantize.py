"""INT8 dynamic quantization of the FP32 ONNX student."""
import argparse
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic


def main(src: str, dst: str):
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(src, dst, weight_type=QuantType.QInt8)
    size_mb = Path(dst).stat().st_size / 1e6
    print(f"[quant] wrote {dst}: {size_mb:.2f} MB")
    if size_mb > 2.0:
        print(f"[quant] WARNING: model > 2 MB — reduce student_channels in config")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="results/student_fp32.onnx")
    ap.add_argument("--dst", default="results/student_int8.onnx")
    args = ap.parse_args()
    main(args.src, args.dst)
