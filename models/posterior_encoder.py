from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import Tensor, nn

from .modules.wavenet import WaveNet, WaveNetConfig


@dataclass
class PosteriorEncoderConfig:
    in_channels: int
    out_channels: int
    hidden_channels: int
    kernel_size: int
    dilation_rate: int
    n_layers: int
    speaker_channels: int = 0
    dropout: float = 0.0


class PosteriorEncoder(nn.Module):
    def __init__(self, config: PosteriorEncoderConfig):
        super().__init__()
        self.config = config
        self.out_channels = config.out_channels

        self.pre = nn.Conv1d(config.in_channels, config.hidden_channels, 1)
        self.enc = WaveNet(
            WaveNetConfig(
                hidden_channels=config.hidden_channels,
                kernel_size=config.kernel_size,
                dilation_rate=config.dilation_rate,
                n_layers=config.n_layers,
                speaker_channels=config.speaker_channels,
                dropout=config.dropout,
            )
        )
        self.proj = nn.Conv1d(config.hidden_channels, 2 * config.out_channels, 1)

    def forward(
        self, x: Tensor, x_lengths: Tensor, speaker_embedding: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        valid = torch.arange(x.size(2), device=x.device).unsqueeze(0) < (
            x_lengths.unsqueeze(1)
        )
        x_mask = valid.unsqueeze(1).to(dtype=x.dtype)
        x = self.pre(x) * x_mask
        x = self.enc(x, x_mask, speaker_embedding=speaker_embedding)
        stats = self.proj(x) * x_mask
        m, logs = stats.split(self.out_channels, dim=1)
        z = (m + torch.randn_like(m) * torch.exp(logs)) * x_mask
        return z, m, logs, x_mask
