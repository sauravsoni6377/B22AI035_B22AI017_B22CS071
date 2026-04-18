# svr-edge — Lightweight Speaker Verification for Edge Devices

Knowledge distillation from SpeechBrain's ECAPA-TDNN (6.2 M params, ~24 MB)
to a 0.157 M-parameter MicroTDNN student, post-training INT8 quantized to
**0.17 MB**. Target platform: single-thread CPU / edge hardware.

## Results headline

| Model          | Params  | Size (MB) | EER       | RTF (CPU) |
|----------------|---------|-----------|-----------|-----------|
| Teacher ECAPA  | 6.2 M   | ~24       | 1.29 %    | ~0.011    |
| Student FP32   | 0.157 M | 0.63      | 5.04 %    | 0.00043   |
| **Student INT8** | 0.157 M | **0.17** | 7.39 % (3 s) | 0.0015 |

EER measured on a 10,000-pair trial list synthesised from LibriSpeech
test-clean.
## One-command reproduction

Requires Python 3.11 (we use `pyenv install 3.11`) and ~8 GB free disk.

```bash
# 1. Setup
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Verify MPS (Apple Silicon)
python check_env.py

# 3. Download + prepare LibriSpeech (~7 GB)
python data/prepare_librispeech.py

# 4. (optional) Teacher sanity check on the trial list
python -m scripts.eval_teacher

# 5. Train student (bs=12, 8 epochs, ~2.5 h on M-series)
python -m svr.train --run-name full

# 6. Export + quantize
python -m compression.export_onnx
python -m compression.quantize

# 7. Benchmark
python -m deploy.benchmark --model results/student_int8.onnx --out results/benchmark.json
python -m deploy.benchmark --model results/student_fp32.onnx --out results/benchmark_fp32.json

# 8. Responsible AI analyses
python -m analysis.fairness
python -m analysis.explainability
python -m analysis.robustness

# 9. Final comparison table
python -m scripts.make_comparison_table
```

## Layout

```
configs/default.yaml     — all hyperparameters
data/prepare_librispeech.py
svr/                     — features, dataset, models, losses, train, evaluate
compression/             — ONNX export + INT8 dynamic quant
deploy/benchmark.py      — single-thread CPU latency + RTF
analysis/                — fairness, explainability, robustness
scripts/                 — teacher eval, throughput probe, table assembly
results/                 — all artefacts referenced by the report
report/REPORT_DRAFT.md   — draft report to be polished into IEEE format
```

## Notes

- **Dataset choice.** We use LibriSpeech train-clean-100 (251 speakers,
  100 h) instead of VoxCeleb1 because the Oxford VGG approval process
  exceeded the course timeline. All numbers are on LibriSpeech-derived
  trials — not directly comparable to VoxCeleb1-O literature.
- **Teacher on CPU.** SpeechBrain's ECAPA has ops that are not yet
  supported by PyTorch's MPS backend, so it runs on CPU even when the
  student is on MPS. Our empirical throughput sweet spot is `batch_size=12`
  (42 utts/s); above 16 the CPU path cliffs to 1.3 utts/s, so `default.yaml`
  pins `batch_size: 12`.
- **INT8 latency regression.** Dynamic quantization *increases* wall-clock
  latency on this small Conv1D network (4.5 ms vs 1.3 ms FP32) because of
  per-op quant/dequant overhead. The *size* target (< 2 MB) is exceeded
  by 11×, which is the flash-critical metric for microcontrollers.

## Credits
Saurav Soni (B22AI035), Dhruva Kumar Kaushal (B22AI017), Rishi Patel (B22CS071).
Speech Understanding course project, IIT Jodhpur.

Teacher: SpeechBrain `spkrec-ecapa-voxceleb` (Desplanques et al. 2020).
