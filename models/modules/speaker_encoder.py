from typing import Optional

from torch import Tensor, nn

from .masking import normalize_sequence_mask


class Conv1dGLU(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dropout: float):
        super().__init__()
        self.conv = nn.Conv1d(
            channels, 2 * channels, kernel_size, padding=kernel_size // 2
        )
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        value, gate = self.conv(x).chunk(2, dim=1)
        return x + self.dropout(value * self.act(gate))


class ReferenceEncoder(nn.Module):
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        hidden_channels: int = 128,
        kernel_size: int = 5,
        n_attention_heads: int = 2,
        dropout: float = 0.5,
    ):
        super().__init__()
        channels = hidden_channels
        self.spectral = nn.Sequential(
            nn.Linear(input_channels, channels),
            nn.RMSNorm(channels, eps=1e-6),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(channels, channels),
            nn.RMSNorm(channels, eps=1e-6),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.temporal = nn.ModuleList(
            [Conv1dGLU(channels, kernel_size, dropout) for _ in range(2)]
        )
        self.temporal_norm = nn.RMSNorm(channels, eps=1e-6)
        self.slf_attn = nn.MultiheadAttention(
            channels, n_attention_heads, dropout, batch_first=True
        )
        self.norm = nn.RMSNorm(channels, eps=1e-6)
        self.fc = nn.Linear(channels, output_channels)

    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        mask = normalize_sequence_mask(x, mask)
        padding = ~mask
        x = self.spectral(x.masked_fill(padding[..., None], 0))
        x = x.transpose(1, 2).masked_fill(padding[:, None], 0)
        for layer in self.temporal:
            x = layer(x).masked_fill(padding[:, None], 0)
        x = self.temporal_norm(x.transpose(1, 2))
        x, _ = self.slf_attn(x, x, x, key_padding_mask=padding, need_weights=False)
        x = self.fc(self.norm(x)).masked_fill(padding[..., None], 0)
        return x.sum(1) / mask.sum(-1, keepdim=True).clamp_min(1)
