"""SpeakerDataset: manifest-driven waveform loader with random/center crop + zero-pad."""
import random
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset


class SpeakerDataset(Dataset):
    """Returns (waveform [T], speaker_index int) from a manifest CSV."""

    def __init__(self, manifest_path: str, chunk_sec: float = 3.0,
                 sample_rate: int = 16000, training: bool = True,
                 speaker_to_idx: Optional[dict] = None):
        self.df = pd.read_csv(manifest_path)
        self.sample_rate = sample_rate
        self.chunk_samples = int(chunk_sec * sample_rate)
        self.training = training

        if speaker_to_idx is None:
            speakers = sorted(self.df["speaker_id"].astype(str).unique())
            self.speaker_to_idx = {s: i for i, s in enumerate(speakers)}
        else:
            self.speaker_to_idx = speaker_to_idx

        self.n_speakers = len(self.speaker_to_idx)

    def __len__(self) -> int:
        return len(self.df)

    def _load(self, path: str) -> np.ndarray:
        wav, sr = sf.read(path, dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != self.sample_rate:
            # Cheap resample via torchaudio is heavier; the LibriSpeech/VoxCeleb corpora
            # are already 16 kHz, so this branch should rarely fire.
            import torchaudio
            wav_t = torch.from_numpy(wav).unsqueeze(0)
            wav_t = torchaudio.functional.resample(wav_t, sr, self.sample_rate)
            wav = wav_t.squeeze(0).numpy()
        return wav

    def _crop_or_pad(self, wav: np.ndarray) -> np.ndarray:
        n = len(wav)
        if n >= self.chunk_samples:
            if self.training:
                start = random.randint(0, n - self.chunk_samples)
            else:
                start = (n - self.chunk_samples) // 2
            return wav[start:start + self.chunk_samples]
        out = np.zeros(self.chunk_samples, dtype=wav.dtype)
        out[:n] = wav
        return out

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[i]
        try:
            wav = self._load(row["wav_path"])
        except Exception as e:
            # fall back to next index on load failure, with a warning
            print(f"[dataset] load failed for {row['wav_path']}: {e}")
            return self.__getitem__((i + 1) % len(self))
        wav = self._crop_or_pad(wav)
        label = self.speaker_to_idx[str(row["speaker_id"])]
        return torch.from_numpy(wav), label


if __name__ == "__main__":
    import sys
    manifest = sys.argv[1] if len(sys.argv) > 1 else "data/manifests/train.csv"
    if not Path(manifest).exists():
        print(f"manifest not found: {manifest} (run data/prepare_librispeech.py first)")
        sys.exit(0)
    ds = SpeakerDataset(manifest, chunk_sec=3.0, training=True)
    print(f"dataset size: {len(ds)}, n_speakers: {ds.n_speakers}")
    wav, label = ds[0]
    print("wav:", wav.shape, "label:", label, "dtype:", wav.dtype)
