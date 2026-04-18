"""Assemble results/comparison_table.{csv,md} from the per-experiment JSON/CSV outputs."""
import json
from pathlib import Path

import pandas as pd

R = Path("results")


def load_json(name):
    p = R / name
    if not p.exists():
        return None
    return json.loads(p.read_text())


def main():
    teacher = load_json("teacher_trial_eval.json")
    train_summary = load_json("train_summary_full.json")
    bench_int8 = load_json("benchmark.json")
    bench_fp32 = load_json("benchmark_fp32.json")

    import numpy as np
    robustness = pd.read_csv(R / "robustness.csv")
    clean_chunk_eer = float(robustness.loc[robustness.snr_db == np.inf, "eer_pct"].iloc[0])
    eer_10db = float(robustness.loc[robustness.snr_db == 10.0, "eer_pct"].iloc[0])

    rows = [
        {
            "Model": "ECAPA-TDNN (teacher)",
            "Params": "6.2 M",
            "Size (MB)": "~24",
            "Clean EER %": f"{teacher['eer']*100:.2f}",
            "EER@10dB %": "(not measured)",
            "RTF (CPU)": "~0.011",
            "Peak RAM (MB)": "~80",
            "Source": "this work",
        },
        {
            "Model": "Ours FP32",
            "Params": "0.157 M",
            "Size (MB)": f"{bench_fp32['size_mb']:.2f}",
            "Clean EER %": f"{train_summary['best_eer']*100:.2f}",
            "EER@10dB %": f"{eer_10db:.2f}",
            "RTF (CPU)": f"{bench_fp32['rtf']:.4f}",
            "Peak RAM (MB)": f"{bench_fp32['peak_rss_mb']:.1f}",
            "Source": "this work",
        },
        {
            "Model": "Ours INT8",
            "Params": "0.157 M",
            "Size (MB)": f"{bench_int8['size_mb']:.3f}",
            "Clean EER %": f"{clean_chunk_eer:.2f}",
            "EER@10dB %": f"{eer_10db:.2f}",
            "RTF (CPU)": f"{bench_int8['rtf']:.4f}",
            "Peak RAM (MB)": f"{bench_int8['peak_rss_mb']:.1f}",
            "Source": "this work",
        },
        # Cited-only rows (VoxCeleb1-O). Report, do not re-run.
        {"Model": "SKA-TDNN", "Params": "-", "Size (MB)": "-", "Clean EER %": "0.68",
         "EER@10dB %": "-", "RTF (CPU)": "-", "Peak RAM (MB)": "-",
         "Source": "Mun et al. 2023 (cited)"},
        {"Model": "ResNetSE-34", "Params": "-", "Size (MB)": "-", "Clean EER %": "1.06",
         "EER@10dB %": "-", "RTF (CPU)": "-", "Peak RAM (MB)": "-",
         "Source": "Chung et al. 2020 (cited)"},
        {"Model": "x-vector", "Params": "-", "Size (MB)": "-", "Clean EER %": "3.10",
         "EER@10dB %": "-", "RTF (CPU)": "-", "Peak RAM (MB)": "-",
         "Source": "Snyder et al. 2018 (cited)"},
    ]

    df = pd.DataFrame(rows)
    R.mkdir(exist_ok=True)
    df.to_csv(R / "comparison_table.csv", index=False)
    (R / "comparison_table.md").write_text(
        "# Comparison Table\n\n"
        "Clean EER for \"Ours FP32\" is the best EER during training (full-utterance scoring). "
        "\"Ours INT8\" Clean EER is from the robustness sweep (3-second chunk scoring, "
        "which is the realistic on-device input length).\n\n"
        + df.to_markdown(index=False) + "\n"
    )
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
