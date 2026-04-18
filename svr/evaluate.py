"""EER / minDCF on a trial list using cached embeddings."""
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_curve
from tqdm import tqdm


def compute_eer(labels: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def compute_mindcf(labels: np.ndarray, scores: np.ndarray,
                   p_target: float = 0.01, c_fa: float = 1.0, c_miss: float = 1.0) -> float:
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    dcf = c_miss * fnr * p_target + c_fa * fpr * (1 - p_target)
    c_def = min(c_miss * p_target, c_fa * (1 - p_target))
    return float(dcf.min() / c_def)


def _load_wav(path: str, sample_rate: int = 16000) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != sample_rate:
        import torchaudio
        wav_t = torch.from_numpy(wav).unsqueeze(0)
        wav_t = torchaudio.functional.resample(wav_t, sr, sample_rate)
        wav = wav_t.squeeze(0).numpy()
    return wav


def _embed_one(path: str, model: torch.nn.Module, feature_fn: Optional[Callable],
               device: torch.device) -> np.ndarray:
    """Extract one embedding. If feature_fn is None, model receives raw waveform (teacher)."""
    wav = _load_wav(path)
    wav_t = torch.from_numpy(wav).unsqueeze(0).to(device)
    if feature_fn is None:
        emb = model(wav_t) if callable(model) else model.embed(wav_t)
    else:
        feats = feature_fn(wav_t)
        emb = model(feats)
    emb = F.normalize(emb, dim=-1)
    return emb.squeeze(0).detach().cpu().numpy()


def evaluate_on_trials(model, feature_fn, trials_file: str, device: torch.device,
                       is_teacher: bool = False) -> Tuple[float, float]:
    """Returns (EER, minDCF). model may be an nn.Module (student) or TeacherECAPA wrapper."""
    trials = []
    utts = set()
    with open(trials_file) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 3:
                continue
            label, a, b = int(parts[0]), parts[1], parts[2]
            trials.append((label, a, b))
            utts.update([a, b])

    if hasattr(model, "eval"):
        model.eval()

    cache: Dict[str, np.ndarray] = {}
    for u in tqdm(sorted(utts), desc="extract embeddings"):
        with torch.no_grad():
            if is_teacher:
                wav = _load_wav(u)
                wav_t = torch.from_numpy(wav).unsqueeze(0)
                emb = model.embed(wav_t)
                emb = F.normalize(emb, dim=-1).squeeze(0).cpu().numpy()
            else:
                emb = _embed_one(u, model, feature_fn, device)
        cache[u] = emb

    scores = np.array([float(cache[a] @ cache[b]) for _, a, b in trials])
    labels = np.array([lab for lab, _, _ in trials])

    eer = compute_eer(labels, scores)
    mindcf = compute_mindcf(labels, scores)
    return eer, mindcf


if __name__ == "__main__":
    # Quick sanity test with random scores — EER should be ~50%.
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, size=1000)
    scores = rng.standard_normal(1000)
    print(f"random scores EER  : {compute_eer(labels, scores)*100:.2f}%")
    print(f"random scores minDCF: {compute_mindcf(labels, scores):.3f}")
