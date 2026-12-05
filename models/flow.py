from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn

from .modules.transformer import Transformer, TransformerConfig


@dataclass
class FlowConfig:
    channels: int
    hidden_channels: int = 192
    filter_channels: int = 768
    n_heads: int = 2
    n_layers: int = 4
    n_flows: int = 4
    speaker_channels: int = 0


class ResidualCouplingLayer(nn.Module):
    def __init__(self, config: FlowConfig):
        super().__init__()
        self.config = config
        self.half_channels = config.channels // 2
        self.pre = nn.Conv1d(self.half_channels, config.hidden_channels, 1)
        self.encoder = Transformer(
            TransformerConfig(
                hidden_size=config.hidden_channels,
                num_hidden_layers=config.n_layers,
                num_attention_heads=config.n_heads,
                intermediate_size=config.filter_channels,
                attention_dropout=0.0,
                mlp_dropout=0.0,
                use_adaln_zero=config.speaker_channels > 0,
                conditioning_dim=config.speaker_channels or None,
            )
        )
        self.post = nn.Conv1d(config.hidden_channels, self.half_channels, 1)
        nn.init.zeros_(self.post.weight)
        nn.init.zeros_(self.post.bias)

    def _conditioning(
        self, speaker_embedding: Optional[Tensor]
    ) -> Optional[Tensor]:
        if not self.config.speaker_channels:
            return None
        return speaker_embedding.transpose(1, 2)

    def forward(
        self,
        x: Tensor,
        x_mask: Tensor,
        speaker_embedding: Optional[Tensor] = None,
        reverse: bool = False,
    ) -> Tensor:
        mask = x_mask.to(dtype=torch.bool)
        conditioning = self._conditioning(speaker_embedding)
        fixed, transformed = x.masked_fill(~mask, 0).chunk(2, dim=1)
        h = self.pre(fixed).transpose(1, 2)
        h = self.encoder(h, attention_mask=mask.squeeze(1), conditioning=conditioning)
        shift = self.post(h.transpose(1, 2)).masked_fill(~mask, 0)
        transformed = transformed - shift if reverse else transformed + shift
        return torch.cat((fixed, transformed), dim=1).masked_fill(~mask, 0)


class Flow(nn.Module):
    def __init__(self, config: FlowConfig):
        super().__init__()
        self.config = config
        self.flows = nn.ModuleList(
            [ResidualCouplingLayer(config) for _ in range(config.n_flows)]
        )

    def forward(
        self,
        x: Tensor,
        x_mask: Tensor,
        speaker_embedding: Optional[Tensor] = None,
        reverse: bool = False,
    ) -> Tensor:
        if reverse:
            for flow in reversed(self.flows):
                x = flow(
                    x.flip(1), x_mask, speaker_embedding=speaker_embedding, reverse=True
                )
        else:
            for flow in self.flows:
                x = flow(x, x_mask, speaker_embedding=speaker_embedding).flip(1)
        return x
