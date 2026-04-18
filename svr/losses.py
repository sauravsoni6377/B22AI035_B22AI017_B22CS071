"""AAM-Softmax (ArcFace) classification head and cosine KD loss."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AAMSoftmax(nn.Module):
    """Additive Angular Margin Softmax (ArcFace)."""

    def __init__(self, emb_dim: int, n_speakers: int,
                 margin: float = 0.2, scale: float = 30.0):
        super().__init__()
        self.emb_dim = emb_dim
        self.n_speakers = n_speakers
        self.margin = margin
        self.scale = scale
        self.weight = nn.Parameter(torch.empty(n_speakers, emb_dim))
        nn.init.xavier_normal_(self.weight)

        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, emb: torch.Tensor, labels: torch.Tensor):
        # emb is assumed already L2-normalised
        w = F.normalize(self.weight, dim=1)
        cos = F.linear(emb, w).clamp(-1 + 1e-7, 1 - 1e-7)       # [B, K]
        sin = torch.sqrt(1.0 - cos.pow(2))
        cos_m = cos * self.cos_m - sin * self.sin_m
        # numerical-stable fallback when cos < -cos(margin)
        cos_m = torch.where(cos > self.th, cos_m, cos - self.mm)

        onehot = F.one_hot(labels, num_classes=self.n_speakers).float()
        logits = (onehot * cos_m + (1.0 - onehot) * cos) * self.scale
        loss = F.cross_entropy(logits, labels)
        return loss, logits


def kd_cosine_loss(student_emb: torch.Tensor, teacher_emb: torch.Tensor,
                   projection: nn.Module) -> torch.Tensor:
    """1 - cos( proj(student_128d) , teacher_192d ), averaged over batch."""
    s = projection(student_emb)
    s = F.normalize(s, dim=-1)
    t = F.normalize(teacher_emb, dim=-1)
    cos = (s * t).sum(dim=-1)
    return (1.0 - cos).mean()


if __name__ == "__main__":
    emb = F.normalize(torch.randn(8, 128), dim=-1)
    labels = torch.randint(0, 100, (8,))
    aam = AAMSoftmax(128, 100)
    loss, logits = aam(emb, labels)
    print("aam loss:", loss.item(), "logits:", logits.shape)

    t_emb = F.normalize(torch.randn(8, 192), dim=-1)
    proj = nn.Linear(128, 192)
    kd = kd_cosine_loss(emb, t_emb, proj)
    print("kd loss :", kd.item())
