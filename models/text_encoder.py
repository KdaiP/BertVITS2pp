from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import Tensor, nn

from .modules.transformer import Transformer, TransformerConfig


@dataclass
class TextEncoderConfig:
    n_vocab: int
    out_channels: int
    hidden_channels: int
    filter_channels: int
    n_heads: int
    n_layers: int
    dropout: float
    bert_channels: int
    speaker_conditioning_layer: int
    speaker_channels: int = 0


class TextEncoder(nn.Module):
    def __init__(self, config: TextEncoderConfig):
        super().__init__()
        self.config = config
        self.out_channels = config.out_channels

        self.phone_emb = nn.Embedding(config.n_vocab, config.hidden_channels)
        self.bert_norm = nn.LayerNorm(config.bert_channels)
        self.bert_proj = nn.Linear(config.bert_channels, config.hidden_channels)
        self.input_proj = nn.Linear(2 * config.hidden_channels, config.hidden_channels)
        self.encoder = Transformer(
            TransformerConfig(
                hidden_size=config.hidden_channels,
                num_hidden_layers=config.n_layers,
                num_attention_heads=config.n_heads,
                intermediate_size=config.filter_channels,
                attention_dropout=config.dropout,
                mlp_dropout=config.dropout,
                speaker_channels=config.speaker_channels,
                speaker_conditioning_layer=config.speaker_conditioning_layer,
            )
        )
        self.proj = nn.Conv1d(
            config.hidden_channels, 2 * config.out_channels, kernel_size=1
        )

    def forward(
        self,
        phone: Tensor,
        phone_lengths: Tensor,
        bert: Tensor,
        speaker_embedding: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        valid = torch.arange(phone.size(1), device=phone.device).unsqueeze(0) < (
            phone_lengths.unsqueeze(1)
        )
        phone = self.phone_emb(phone)
        bert = self.bert_proj(self.bert_norm(bert))
        x = torch.cat((phone, bert), dim=-1)
        x = self.input_proj(x)
        x = self.encoder(
            x, attention_mask=valid, speaker_embedding=speaker_embedding
        ).transpose(1, 2)
        phone_mask = valid.unsqueeze(1).to(dtype=x.dtype)
        stats = self.proj(x) * phone_mask
        m, logs = stats.split(self.out_channels, dim=1)
        return x, m, logs, phone_mask
