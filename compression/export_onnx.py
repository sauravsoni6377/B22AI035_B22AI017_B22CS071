"""Export the trained MicroTDNN student to FP32 ONNX and verify numerical parity.

The ONNX graph expects precomputed log-Mel features [B, 80, T]. Log-Mel extraction
is delegated to numpy/torchaudio at inference time — embedding torchaudio's STFT
into the ONNX graph triggers a known tracer issue with the reflect-pad + reshape
sequence inside torchaudio.transforms.Spectrogram.
"""
import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import yaml

from svr.models.student import MicroTDNN
from svr.utils import load_checkpoint


def export(checkpoint: str, config: str, out_path: str):
    with open(config) as f:
        cfg = yaml.safe_load(f)
    student = MicroTDNN(n_mels=cfg["n_mels"], channels=cfg["student_channels"],
                        emb_dim=cfg["emb_dim"]).eval()
    load_checkpoint(checkpoint, student, map_location="cpu")

    # 3-second clip at 16 kHz with hop 160 -> ~301 frames
    dummy = torch.randn(1, cfg["n_mels"], 301)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        student, dummy, out_path,
        input_names=["log_mel"], output_names=["embedding"],
        opset_version=17,
        dynamic_axes={"log_mel": {0: "batch", 2: "time"},
                      "embedding": {0: "batch"}},
        dynamo=False,
    )

    with torch.no_grad():
        torch_out = student(dummy).numpy()
    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    onnx_out = sess.run(None, {"log_mel": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(torch_out - onnx_out)))

    print(f"[onnx] exported: {out_path}")
    print(f"[onnx] output shape: {onnx_out.shape}, max |diff| = {max_diff:.2e}")
    assert max_diff < 1e-4, f"ONNX output diverges (max |diff| = {max_diff})"
    print(f"[onnx] size: {Path(out_path).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best.pt")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="results/student_fp32.onnx")
    args = ap.parse_args()
    export(args.checkpoint, args.config, args.out)
