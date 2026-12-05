from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import Tensor, nn

from .modules.masking import normalize_sequence_mask, sequence_mask
from .modules.speaker_encoder import ReferenceEncoder


@dataclass
class SpeakerEncoderConfig:
    num_speakers: int
    input_channels: int
    output_channels: int
    hidden_channels: int = 128
    kernel_size: int = 5
    n_attention_heads: int = 2
    dropout: float = 0.5
    reference_prob: float = 0.5
    crop_min_frames: int = 100
    crop_max_frames: int = 500


class SpeakerEncoder(nn.Module):
    def __init__(self, config: SpeakerEncoderConfig):
        super().__init__()

        self.config = config
        self.embedding = nn.Embedding(config.num_speakers, config.output_channels)
        self.reference_encoder = ReferenceEncoder(
            input_channels=config.input_channels,
            output_channels=config.output_channels,
            hidden_channels=config.hidden_channels,
            kernel_size=config.kernel_size,
            n_attention_heads=config.n_attention_heads,
            dropout=config.dropout,
        )

    def forward(
        self,
        speaker_id: Tensor,
        reference: Tensor,
        reference_lengths: Optional[Tensor] = None,
    ) -> Tensor:
        speaker = self.embedding(speaker_id)
        if self.training:
            reference, reference_mask = self._prepare_reference(
                reference, reference_lengths
            )
            reference, reference_mask = self.random_crop(reference, reference_mask)
            encoded = self.encode_reference(reference, reference_mask)
            use_reference = (
                torch.rand(speaker_id.shape[0], 1, device=speaker_id.device)
                < self.config.reference_prob
            )
            speaker = torch.where(use_reference, encoded, speaker)
        return speaker.unsqueeze(-1)

    def inference(
        self,
        speaker_id: Optional[Tensor] = None,
        reference: Optional[Tensor] = None,
        reference_lengths: Optional[Tensor] = None,
    ) -> Tensor:
        if reference is not None:
            reference, reference_mask = self._prepare_reference(
                reference, reference_lengths
            )
            speaker = self.encode_reference(reference, reference_mask)
        else:
            speaker = self.embedding(speaker_id)
        return speaker.unsqueeze(-1)

    @staticmethod
    def _prepare_reference(
        reference: Tensor, reference_lengths: Optional[Tensor] = None
    ) -> Tuple[Tensor, Optional[Tensor]]:
        mask = None
        if reference_lengths is not None:
            mask = sequence_mask(
                reference_lengths, reference.size(2)
            )
        return reference.transpose(1, 2), mask

    def random_crop(
        self, x: Tensor, mask: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        mask = normalize_sequence_mask(x, mask)
        batch, frames, channels = x.shape
        lengths = mask.sum(-1)
        lower = lengths.clamp_max(self.config.crop_min_frames)
        upper = lengths.clamp_max(self.config.crop_max_frames)
        crop_lengths = (
            lower + (torch.rand(batch, device=x.device) * (upper - lower + 1)).long()
        )
        starts = (
            torch.rand(batch, device=x.device) * (lengths - crop_lengths + 1)
        ).long()
        offsets = torch.arange(
            min(frames, self.config.crop_max_frames), device=x.device
        )
        indices = (starts[:, None] + offsets).clamp_max(frames - 1)
        cropped = x.gather(1, indices[..., None].expand(-1, -1, channels))
        crop_mask = offsets[None] < crop_lengths[:, None]
        return cropped.masked_fill(~crop_mask[..., None], 0), crop_mask

    def encode_reference(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        return self.reference_encoder(x, mask)
