"""Log-Mel filterbank extraction and SpecAugment for time/frequency masking."""
import torch
import torch.nn as nn
import torchaudio


class LogMel(nn.Module):
    """Waveform [B, T] @ 16 kHz -> log-Mel [B, n_mels, frames] with per-utt mean normalisation."""

    def __init__(self, sample_rate: int = 16000, n_fft: int = 512,
                 win_length: int = 400, hop_length: int = 160, n_mels: int = 80):
        super().__init__()
        self.melspec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
            power=2.0,
        )
        self.eps = 1e-6

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        mel = self.melspec(wav)                         # [B, n_mels, frames]
        log_mel = torch.log(mel + self.eps)
        log_mel = log_mel - log_mel.mean(dim=-1, keepdim=True)
        return log_mel


class SpecAugment(nn.Module):
    """Frequency + time masking applied only in training mode.

    Frequency masks: up to `freq_max` bins, `n_freq` masks.
    Time masks:      up to `time_max` frames, `n_time` masks.
    """

    def __init__(self, freq_max: int = 15, n_freq: int = 2,
                 time_max: int = 30, n_time: int = 2):
        super().__init__()
        self.freq_max = freq_max
        self.n_freq = n_freq
        self.time_max = time_max
        self.n_time = n_time

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        x = x.clone()
        B, F, T = x.shape
        for b in range(B):
            for _ in range(self.n_freq):
                f = int(torch.randint(0, self.freq_max + 1, (1,)).item())
                if f == 0 or f >= F:
                    continue
                f0 = int(torch.randint(0, F - f, (1,)).item())
                x[b, f0:f0 + f, :] = 0
            for _ in range(self.n_time):
                t = int(torch.randint(0, self.time_max + 1, (1,)).item())
                if t == 0 or t >= T:
                    continue
                t0 = int(torch.randint(0, T - t, (1,)).item())
                x[b, :, t0:t0 + t] = 0
        return x


if __name__ == "__main__":
    logmel = LogMel()
    specaug = SpecAugment()
    wav = torch.randn(4, 16000 * 3)  # 4 clips, 3 s each
    feats = logmel(wav)
    print("log-mel shape:", feats.shape)         # [4, 80, ~301]

    specaug.train()
    aug = specaug(feats)
    print("after specaug:", aug.shape, "zero frac:", (aug == 0).float().mean().item())
    specaug.eval()
    same = specaug(feats)
    print("eval mode equals input:", torch.allclose(same, feats))
