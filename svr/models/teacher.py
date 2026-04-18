"""Frozen ECAPA-TDNN teacher wrapped around SpeechBrain's pretrained checkpoint."""
from typing import Union

import torch

try:
    from speechbrain.inference.speaker import EncoderClassifier
except ImportError:  # speechbrain <1.0 API
    from speechbrain.pretrained import EncoderClassifier


class TeacherECAPA:
    """Wraps speechbrain/spkrec-ecapa-voxceleb. Produces 192-dim embeddings."""

    def __init__(self, device: Union[str, torch.device] = "cpu",
                 savedir: str = "pretrained_models/ecapa"):
        self.device = torch.device(device)
        # ECAPA uses torchaudio ops that are not all MPS-compatible. Run on CPU
        # when requested device is mps; move result tensors later if needed.
        run_device = "cpu" if self.device.type == "mps" else str(self.device)
        self.model = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=savedir,
            run_opts={"device": run_device},
        )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self._run_device = run_device

    @torch.no_grad()
    def embed(self, waveform: torch.Tensor) -> torch.Tensor:
        """waveform: [B, T] at 16 kHz -> embedding [B, 192]."""
        w = waveform.to(self._run_device).float()
        if w.dim() == 1:
            w = w.unsqueeze(0)
        emb = self.model.encode_batch(w)          # [B, 1, 192]
        emb = emb.squeeze(1)                      # [B, 192]
        return emb.to(self.device)


if __name__ == "__main__":
    teacher = TeacherECAPA(device="cpu")
    wav = torch.randn(5, 16000 * 3)
    emb = teacher.embed(wav)
    print("teacher emb shape:", emb.shape)       # [5, 192]
    print("device:", emb.device, "dtype:", emb.dtype)
