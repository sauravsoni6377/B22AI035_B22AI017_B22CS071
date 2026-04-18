"""MicroTDNN: 4 dilated TDNN blocks + attentive stats pooling + projection to 128-d."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TDNNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int, dilation: int):
        super().__init__()
        pad = dilation * (kernel - 1) // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel,
                              dilation=dilation, padding=pad)
        self.bn = nn.BatchNorm1d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)))


class AttentiveStatsPool(nn.Module):
    """Attention over time producing concatenated (mean, std) statistics."""

    def __init__(self, channels: int, bottleneck: int = 64):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv1d(channels, bottleneck, kernel_size=1),
            nn.ReLU(),
            nn.BatchNorm1d(bottleneck),
            nn.Conv1d(bottleneck, channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        w = torch.softmax(self.attn(x), dim=-1)            # [B, C, T]
        mu = (w * x).sum(dim=-1)                           # [B, C]
        var = (w * (x - mu.unsqueeze(-1)) ** 2).sum(dim=-1).clamp(min=1e-6)
        sigma = var.sqrt()
        return torch.cat([mu, sigma], dim=-1)              # [B, 2C]


class MicroTDNN(nn.Module):
    """Lightweight speaker encoder: log-Mel [B, 80, T] -> L2-normalised emb [B, 128]."""

    def __init__(self, n_mels: int = 80, channels: int = 96, emb_dim: int = 128):
        super().__init__()
        c = channels
        self.block1 = TDNNBlock(n_mels, c,      kernel=5, dilation=1)
        self.block2 = TDNNBlock(c,      c,      kernel=3, dilation=2)
        self.block3 = TDNNBlock(c,      c,      kernel=3, dilation=3)
        self.block4 = TDNNBlock(c,      c + 32, kernel=1, dilation=1)   # 128
        self.pool = AttentiveStatsPool(c + 32, bottleneck=64)
        self.fc = nn.Linear(2 * (c + 32), emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.block1(x)
        h = self.block2(h)
        h = self.block3(h)
        h = self.block4(h)
        stats = self.pool(h)
        emb = self.fc(stats)
        return F.normalize(emb, p=2, dim=-1)


if __name__ == "__main__":
    m = MicroTDNN()
    x = torch.randn(2, 80, 300)
    y = m(x)
    print("output shape:", y.shape)                                  # [2, 128]
    print("L2 norms    :", y.norm(dim=-1))                           # ~1
    n_params = sum(p.numel() for p in m.parameters())
    print(f"params      : {n_params:,}")                             # aim < 400K
