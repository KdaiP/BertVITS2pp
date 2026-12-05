import math
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.utils.parametrizations import weight_norm


def snake_beta(x, alpha, beta):
    return x + (1.0 / (beta + 0.000000001)) * torch.pow(torch.sin(x * alpha), 2)


class SnakeBeta(nn.Module):
    def __init__(self, in_features, alpha=1.0, alpha_trainable=True, alpha_logscale=True):
        super().__init__()
        self.in_features = in_features

        self.alpha_logscale = alpha_logscale
        if self.alpha_logscale:
            self.alpha = nn.Parameter(torch.zeros(1, in_features, 1) * alpha)
            self.beta = nn.Parameter(torch.zeros(1, in_features, 1) * alpha)
        else:
            self.alpha = nn.Parameter(torch.ones(1, in_features, 1) * alpha)
            self.beta = nn.Parameter(torch.ones(1, in_features, 1) * alpha)

        self.alpha.requires_grad = alpha_trainable
        self.beta.requires_grad = alpha_trainable

        self.no_div_by_zero = 0.000000001

    def forward(self, x):
        alpha = self.alpha
        beta = self.beta
        if self.alpha_logscale:
            alpha = torch.exp(alpha)
            beta = torch.exp(beta)
        x = snake_beta(x, alpha, beta)

        return x


def WNConv1d(*args, **kwargs):
    return weight_norm(nn.Conv1d(*args, **kwargs))


def WNConvTranspose1d(*args, **kwargs):
    return weight_norm(nn.ConvTranspose1d(*args, **kwargs))


def get_activation(
    activation: str = 'silu',
    channels: bool = None,
    inplace: bool = True,
) -> nn.Module:
    channels = int(channels)
    if activation == 'silu':
        act = nn.SiLU(inplace=inplace)
    elif activation == 'snake':
        act = SnakeBeta(channels)
    elif activation == 'leakyrelu':
        act = nn.LeakyReLU(negative_slope=0.1, inplace=inplace)
    return act


class ResidualUnit(nn.Module):
    def __init__(self, in_channels, out_channels, dilation, activation):
        super().__init__()

        self.dilation = dilation

        padding = (dilation * (7-1)) // 2

        self.layers = nn.Sequential(
            get_activation(activation, out_channels, inplace=False),
            WNConv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=7, dilation=dilation, padding=padding),
            get_activation(activation, out_channels),
            WNConv1d(in_channels=out_channels, out_channels=out_channels, kernel_size=1)
        )

    def forward(self, x):
        return x + self.layers(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, activation):
        super().__init__()
        self.up = nn.Sequential(
            get_activation(activation, in_channels),
            WNConvTranspose1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
        )

        self.layers = nn.Sequential(
            ResidualUnit(in_channels=out_channels, out_channels=out_channels,
                        dilation=1, activation=activation),
            ResidualUnit(in_channels=out_channels, out_channels=out_channels,
                        dilation=3, activation=activation),
            ResidualUnit(in_channels=out_channels, out_channels=out_channels,
                        dilation=9, activation=activation),
        )

    def forward(self, x):
        x = self.up(x)
        x = self.layers(x)
        return x


@dataclass
class OobleckDecoderConfig:
    out_channels: int = 1
    channels: int = 128
    latent_dim: int = 32
    c_mults: list[int] = field(default_factory=lambda: [1, 2, 4, 8])
    strides: list[int] = field(default_factory=lambda: [2, 4, 8, 8])
    activation: str = 'silu'


class OobleckDecoder(nn.Module):
    def __init__(self, config: OobleckDecoderConfig):
        super().__init__()
        self.config = config
        out_channels = config.out_channels
        channels = config.channels
        latent_dim = config.latent_dim
        c_mults = config.c_mults
        strides = config.strides
        activation = config.activation
        self.out_channels = out_channels

        c_mults = [1] + c_mults

        self.depth = len(c_mults)
        self.conditioning_channels = c_mults[-1] * channels

        layers = [
            WNConv1d(
                in_channels=latent_dim,
                out_channels=self.conditioning_channels,
                kernel_size=7,
                padding=3,
            ),
        ]

        for i in range(self.depth-1, 0, -1):
            layers += [DecoderBlock(
                in_channels=c_mults[i]*channels,
                out_channels=c_mults[i-1]*channels,
                stride=strides[i-1],
                activation=activation,
                )
            ]

        layers += [
            get_activation(activation, c_mults[0] * channels),
            WNConv1d(in_channels=c_mults[0] * channels, out_channels=out_channels, kernel_size=7, padding=3, bias=False)
        ]

        self.layers = nn.Sequential(*layers)

    def forward(self, x: Tensor, conditioning: Optional[Tensor] = None) -> Tensor:
        x = self.layers[0](x)
        if conditioning is not None:
            x = x + conditioning
        for layer in self.layers[1:]:
            x = layer(x)
        return x
