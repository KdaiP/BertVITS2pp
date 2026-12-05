from dataclasses import asdict
from typing import List, Sequence, Tuple

import torch
from torch import Tensor, nn

from .modules.audio_utils import LogMelSpectrogram, MelConfig


class MultiScaleMelSpectrogramLoss(nn.Module):
    def __init__(
        self,
        n_mels: Sequence[int] = (5, 10, 20, 40, 80, 160, 320),
        window_lengths: Sequence[int] = (32, 64, 128, 256, 512, 1024, 2048),
    ) -> None:
        super().__init__()
        assert len(n_mels) == len(window_lengths), (
            "n_mels and window_lengths must have the same length"
        )
        self.mel_transforms = nn.ModuleList(
            self._get_transforms(n_mels, window_lengths)
        )
        self.loss_fn = nn.L1Loss()

    def _get_transforms(
        self, n_mels: Sequence[int], window_lengths: Sequence[int]
    ) -> List[LogMelSpectrogram]:
        transforms = []
        for n_mel, win_length in zip(n_mels, window_lengths):
            config = MelConfig(
                n_mels=n_mel,
                n_fft=win_length,
                win_length=win_length,
                hop_length=win_length // 4,
            )
            transform = LogMelSpectrogram(**asdict(config))
            transforms.append(transform)
        return transforms

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        return sum(
            self.loss_fn(mel_transform(x), mel_transform(y))
            for mel_transform in self.mel_transforms
        )


def feature_loss(
    fmap_r: Sequence[Sequence[Tensor]], fmap_g: Sequence[Sequence[Tensor]]
) -> Tensor:
    loss = 0
    for real_maps, generated_maps in zip(fmap_r, fmap_g):
        for real_map, generated_map in zip(real_maps, generated_maps):
            loss += (real_map - generated_map).abs().mean()

    return loss * 2


def discriminator_loss(
    disc_real_outputs: Sequence[Tensor], disc_generated_outputs: Sequence[Tensor]
) -> Tuple[Tensor, List[Tensor], List[Tensor]]:
    loss = 0
    r_losses = []
    g_losses = []
    for real_output, generated_output in zip(disc_real_outputs, disc_generated_outputs):
        r_loss = (1 - real_output).square().mean()
        g_loss = generated_output.square().mean()
        loss += r_loss + g_loss
        r_losses.append(r_loss.detach())
        g_losses.append(g_loss.detach())

    return loss, r_losses, g_losses


def generator_loss(disc_outputs: Sequence[Tensor]) -> Tuple[Tensor, List[Tensor]]:
    loss = 0
    gen_losses = []
    for generated_output in disc_outputs:
        gen_loss = (1 - generated_output).square().mean()
        gen_losses.append(gen_loss)
        loss += gen_loss

    return loss, gen_losses


def kl_loss(
    z_p: Tensor,
    logs_q: Tensor,
    m_p: Tensor,
    logs_p: Tensor,
    z_mask: Tensor,
) -> Tensor:
    kl = logs_p - logs_q - 0.5
    kl = kl + 0.5 * (z_p - m_p).square() * torch.exp(-2.0 * logs_p)
    return (kl * z_mask).sum() / z_mask.sum()
