"""EER vs SNR sweep using additive white Gaussian noise (MUSAN not required)."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm

from svr.evaluate import _load_wav, compute_eer
from svr.features import LogMel
from svr.models.student import MicroTDNN
from svr.utils import get_device, load_checkpoint


def add_noise(wav: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    if np.isinf(snr_db):
        return wav
    sig_pow = float(np.mean(wav ** 2)) + 1e-12
    noise = rng.standard_normal(wav.shape).astype(wav.dtype)
    noise_pow = float(np.mean(noise ** 2)) + 1e-12
    target_noise_pow = sig_pow / (10 ** (snr_db / 10))
    noise = noise * np.sqrt(target_noise_pow / noise_pow)
    return (wav + noise).astype(wav.dtype)


def embed_all(utts, student, logmel, cfg, device, snr_db, rng):
    cache = {}
    chunk = int(3.0 * cfg["sample_rate"])
    for u in tqdm(utts, desc=f"snr={snr_db}", leave=False):
        wav = _load_wav(u, cfg["sample_rate"]).astype(np.float32)
        if len(wav) < chunk:
            wav = np.pad(wav, (0, chunk - len(wav)))
        wav = wav[:chunk]
        wav = add_noise(wav, snr_db, rng)
        wt = torch.from_numpy(wav).unsqueeze(0).to(device)
        with torch.no_grad():
            emb = F.normalize(student(logmel(wt)), dim=-1)
        cache[u] = emb.squeeze(0).cpu().numpy()
    return cache


def main(checkpoint: str, config: str, trials_file: str):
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

    trials = []
    utts = set()
    with open(trials_file) as f:
        for line in f:
            lab, a, b = line.strip().split()
            trials.append((int(lab), a, b))
            utts.update([a, b])
    utts = sorted(utts)

    results = []
    for snr in [float("inf"), 20.0, 10.0, 5.0, 0.0]:
        rng = np.random.default_rng(0)
        cache = embed_all(utts, student, logmel, cfg, device, snr, rng)
        labels = np.array([t[0] for t in trials])
        scores = np.array([float(cache[a] @ cache[b]) for _, a, b in trials])
        eer = compute_eer(labels, scores)
        results.append({"snr_db": "inf" if np.isinf(snr) else snr,
                        "eer_pct": round(eer * 100, 3)})
        print(f"[robust] snr={snr}: EER = {eer*100:.2f}%")

    df = pd.DataFrame(results)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/robustness.csv", index=False)

    xs = [r["snr_db"] for r in results]
    ys = [r["eer_pct"] for r in results]
    xs_plot = [99 if x == "inf" else x for x in xs]
    order = np.argsort(xs_plot)
    plt.figure(figsize=(5.5, 3.5))
    plt.plot([xs_plot[i] for i in order], [ys[i] for i in order], "o-", color="#ef4444")
    plt.xlabel("SNR (dB)  [99 = clean]")
    plt.ylabel("EER (%)")
    plt.title("Robustness: EER vs SNR (AWGN)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/robustness.png", dpi=150)
    print("[robust] wrote results/robustness.csv + .png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best.pt")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--trials", default="data/manifests/trials.txt")
    args = ap.parse_args()
    main(args.checkpoint, args.config, args.trials)
