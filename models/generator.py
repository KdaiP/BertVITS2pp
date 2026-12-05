from dataclasses import dataclass
from typing import Optional

from torch import Tensor, nn

from .modules.stable_audio import OobleckDecoder, OobleckDecoderConfig


@dataclass
class GeneratorConfig(OobleckDecoderConfig):
    speaker_channels: int = 0


class Generator(nn.Module):
    def __init__(self, config: GeneratorConfig):
        super().__init__()
        self.config = config
        self.vocoder = OobleckDecoder(config)
        if config.speaker_channels:
            self.cond = nn.Conv1d(
                config.speaker_channels, self.vocoder.conditioning_channels, 1
            )
        else:
            self.cond = None

    def forward(self, x: Tensor, speaker_embedding: Optional[Tensor] = None) -> Tensor:
        conditioning = None
        if speaker_embedding is not None:
            conditioning = self.cond(speaker_embedding)
        return self.vocoder(x, conditioning=conditioning)
