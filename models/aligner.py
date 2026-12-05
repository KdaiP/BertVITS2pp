import math
from dataclasses import dataclass
from typing import Tuple

import torch
from torch import Tensor, nn

from .modules.masking import sequence_mask
from .modules.monotonic_align import maximum_path


def durations_from_alignment(alignment: Tensor) -> Tensor:
    return alignment.sum(2)


def alignment_from_durations(
    durations: Tensor, text_mask: Tensor
) -> Tuple[Tensor, Tensor]:
    durations = durations * text_mask
    frame_lengths = durations.sum((1, 2)).clamp_min(1).long()
    frame_mask = (
        sequence_mask(frame_lengths, frame_lengths.max())
        .unsqueeze(1)
        .to(text_mask.dtype)
    )
    ends = durations.cumsum(-1).unsqueeze(2)
    frames = torch.arange(frame_mask.size(2), device=durations.device)[
        None, None, :, None
    ]
    alignment = (frames < ends) & (frames >= ends - durations.unsqueeze(2))
    alignment = (
        alignment.to(text_mask.dtype)
        * frame_mask.unsqueeze(-1)
        * text_mask.unsqueeze(2)
    )
    return alignment, frame_mask


def expand_prior(alignment: Tensor, stats: Tensor) -> Tensor:
    return torch.matmul(stats, alignment.squeeze(1).transpose(1, 2))


def plot_alignment(
    alignment: Tensor,
    save_path=None,
    batch_index: int = 0,
    text_length=None,
    audio_length=None,
    figsize=(10, 4),
):
    from matplotlib.figure import Figure

    data = alignment.detach().float().cpu()
    data = data.reshape(-1, *data.shape[-2:])[batch_index]
    data = data[:audio_length, :text_length].numpy()

    fig = Figure(figsize=figsize, layout="constrained")
    ax = fig.subplots()
    im = ax.imshow(
        data.T, aspect="auto", origin="lower", interpolation="nearest", cmap="viridis"
    )
    ax.set_xlabel("Audio frame")
    ax.set_ylabel("Text token")
    ax.set_title("Alignment")
    fig.colorbar(im, ax=ax)
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    return fig


@dataclass
class AlignerConfig:
    noise_scale_initial: float = 0.01
    noise_scale_decay: float = 2e-6


class Aligner(nn.Module):
    def __init__(self, config: AlignerConfig | None = None):
        super().__init__()
        self.config = config if config is not None else AlignerConfig()

    def noise_scale(self, global_step: int) -> float:
        return max(0.0, self.config.noise_scale_initial
                   - self.config.noise_scale_decay * global_step)

    @torch.no_grad()
    def forward(
        self,
        z_p: Tensor,
        m_p: Tensor,
        logs_p: Tensor,
        x_mask: Tensor,
        y_mask: Tensor,
        *,
        global_step: int = 0,
    ) -> Tensor:
        x_valid = x_mask.to(dtype=torch.bool)
        y_valid = y_mask.to(dtype=torch.bool)

        with torch.autocast(device_type=z_p.device.type, enabled=False):
            z = z_p.float().masked_fill(~y_valid, 0)
            mean = m_p.float().masked_fill(~x_valid, 0)
            logs = logs_p.float().masked_fill(~x_valid, 0)
            inv_var = torch.exp(-2 * logs)
            neg_cent = (-0.5 * math.log(2 * math.pi) - logs).sum(1, keepdim=True)
            neg_cent = neg_cent + torch.matmul(
                -0.5 * z.square().transpose(1, 2), inv_var
            )
            neg_cent = neg_cent + torch.matmul(z.transpose(1, 2), mean * inv_var)
            neg_cent = neg_cent + (-0.5 * mean.square() * inv_var).sum(1, keepdim=True)

        attn_mask = y_valid.unsqueeze(-1) & x_valid.unsqueeze(2)
        noise_scale = self.noise_scale(global_step) if self.training else 0.0
        if noise_scale > 0:
            valid = attn_mask.squeeze(1)
            score_std = neg_cent.masked_select(valid).std(correction=0)
            noise = torch.randn_like(neg_cent) * score_std * noise_scale
            neg_cent = neg_cent + noise.masked_fill(~valid, 0)
        attn = maximum_path(neg_cent, attn_mask.squeeze(1)).unsqueeze(1)
        return attn.to(dtype=z_p.dtype).masked_fill(~attn_mask, 0)
