"""Per-gender EER on trial pairs using LibriSpeech SPEAKERS.TXT metadata."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from svr.evaluate import compute_eer, _load_wav
from svr.features import LogMel
from svr.models.student import MicroTDNN
from svr.utils import get_device, load_checkpoint
import torch.nn.functional as F


def parse_librispeech_speakers(path: str) -> dict:
    """SPEAKERS.TXT has lines: ID | SEX | SUBSET | MINUTES | NAME."""
    gender = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith(";"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 2:
            continue
        sid, sex = parts[0], parts[1]
        gender[sid] = sex  # "M" or "F"
    return gender


def infer_speaker(wav_path: str) -> str:
    # LibriSpeech: /.../LibriSpeech/test-clean/<speaker>/<chapter>/<file>.flac
    return Path(wav_path).parts[-3]


def main(checkpoint: str, config: str, trials_file: str, speakers_file: str):
    with open(config) as f:
        cfg = yaml.safe_load(f)
    device = get_device()

    student = MicroTDNN(n_mels=cfg["n_mels"], channels=cfg["student_channels"],
                        emb_dim=cfg["emb_dim"]).to(device)
    load_checkpoint(checkpoint, student, map_location=str(device))
    student.eval()
    logmel = LogMel(sample_rate=cfg["sample_rate"], n_fft=512,
                    win_length=cfg["win_length"], hop_length=cfg["hop_length"],
                    n_mels=cfg["n_mels"]).to(device)

    gender = parse_librispeech_speakers(speakers_file)

    trials = []
    utts = set()
    with open(trials_file) as f:
        for line in f:
            lab, a, b = line.strip().split()
            trials.append((int(lab), a, b))
            utts.update([a, b])

    cache = {}
    from tqdm import tqdm
    for u in tqdm(sorted(utts), desc="embed"):
        wav = _load_wav(u, cfg["sample_rate"])
        wt = torch.from_numpy(wav).unsqueeze(0).to(device)
        with torch.no_grad():
            feats = logmel(wt)
            emb = F.normalize(student(feats), dim=-1)
        cache[u] = emb.squeeze(0).cpu().numpy()

    buckets = {"MM": [], "FF": [], "MF": []}
    for lab, a, b in trials:
        ga = gender.get(infer_speaker(a))
        gb = gender.get(infer_speaker(b))
        if ga is None or gb is None:
            continue
        key = "MM" if (ga, gb) == ("M", "M") else "FF" if (ga, gb) == ("F", "F") else "MF"
        buckets[key].append((lab, float(cache[a] @ cache[b])))

    rows = []
    for k, scored in buckets.items():
        if not scored:
            continue
        labels = np.array([s[0] for s in scored])
        scores = np.array([s[1] for s in scored])
        if labels.sum() == 0 or labels.sum() == len(labels):
            continue
        eer = compute_eer(labels, scores)
        rows.append({"group": k, "n_pairs": len(scored), "eer_pct": round(eer * 100, 3)})

    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/fairness.csv", index=False)
    print(df)

    plt.figure(figsize=(5, 3.2))
    plt.bar(df["group"], df["eer_pct"], color=["#3b82f6", "#ef4444", "#10b981"])
    plt.ylabel("EER (%)")
    plt.title("EER by gender pairing (LibriSpeech test-clean)")
    for i, v in enumerate(df["eer_pct"]):
        plt.text(i, v, f"{v:.2f}", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig("results/fairness.png", dpi=150)

    gap = df["eer_pct"].max() - df["eer_pct"].min()
    summary = (
        f"# Fairness analysis\n\n"
        f"Per-group EER on LibriSpeech test-clean trial pairs "
        f"({len(df)} buckets):\n\n"
        f"{df.to_markdown(index=False)}\n\n"
        f"**EER gap (max - min): {gap:.3f} pp**\n"
    )
    Path("results/fairness_summary.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best.pt")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--trials", default="data/manifests/trials.txt")
    ap.add_argument("--speakers", default="data/manifests/speakers.txt")
    args = ap.parse_args()
    main(args.checkpoint, args.config, args.trials, args.speakers)
