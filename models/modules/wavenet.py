from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn.utils.parametrize import remove_parametrizations
from torch.nn.utils.parametrizations import weight_norm


@dataclass
class WaveNetConfig:
    hidden_channels: int
    kernel_size: int
    dilation_rate: int
    n_layers: int
    speaker_channels: int = 0
    dropout: float = 0.0


class WaveNet(nn.Module):
    def __init__(self, config: WaveNetConfig):
        super().__init__()
        self.config = config
        hidden_channels = config.hidden_channels
        kernel_size = config.kernel_size
        dilation_rate = config.dilation_rate
        n_layers = config.n_layers
        speaker_channels = config.speaker_channels
        dropout = config.dropout
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        self.dilation_rate = dilation_rate
        self.n_layers = n_layers
        self.speaker_channels = speaker_channels
        self.dropout = dropout
        self.in_layers = nn.ModuleList()
        self.res_skip_layers = nn.ModuleList()
        self.drop = nn.Dropout(dropout)

        if speaker_channels > 0:
            self.cond_layer = weight_norm(
                nn.Conv1d(speaker_channels, 2 * hidden_channels * n_layers, 1)
            )

        for i in range(n_layers):
            dilation = dilation_rate**i
            self.in_layers.append(
                weight_norm(
                    nn.Conv1d(
                        hidden_channels,
                        2 * hidden_channels,
                        kernel_size,
                        dilation=dilation,
                        padding=(kernel_size - 1) * dilation // 2,
                    )
                )
            )
            out_channels = 2 * hidden_channels if i < n_layers - 1 else hidden_channels
            self.res_skip_layers.append(
                weight_norm(nn.Conv1d(hidden_channels, out_channels, 1))
            )

    def forward(
        self,
        x: Tensor,
        x_mask: Tensor,
        speaker_embedding: Optional[Tensor] = None,
        **kwargs,
    ) -> Tensor:
        output = torch.zeros_like(x)
        if speaker_embedding is not None:
            speaker_embedding = self.cond_layer(speaker_embedding)

        for i, (in_layer, res_skip_layer) in enumerate(
            zip(self.in_layers, self.res_skip_layers)
        ):
            gates = in_layer(x)
            if speaker_embedding is not None:
                offset = i * 2 * self.hidden_channels
                gates = (
                    gates
                    + speaker_embedding[
                        :, offset : offset + 2 * self.hidden_channels, :
                    ]
                )
            tanh_gate, sigmoid_gate = gates.chunk(2, dim=1)
            acts = self.drop(torch.tanh(tanh_gate) * torch.sigmoid(sigmoid_gate))
            res_skip = res_skip_layer(acts)
            if i < self.n_layers - 1:
                residual, skip = res_skip.chunk(2, dim=1)
                x = (x + residual) * x_mask
                output = output + skip
            else:
                output = output + res_skip
        return output * x_mask
