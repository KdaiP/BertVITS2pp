from dataclasses import dataclass, field
from typing import Optional

import torch
from torch import Tensor, nn

from .aligner import (
    Aligner,
    AlignerConfig,
    alignment_from_durations,
    durations_from_alignment,
    expand_prior,
)
from .duration_predictor import (
    MixedDurationPredictor,
    StochasticDurationPredictorConfig,
)
from .flow import Flow, FlowConfig
from .generator import Generator, GeneratorConfig
from .modules.segment_sampler import sample_segments
from .posterior_encoder import PosteriorEncoder, PosteriorEncoderConfig
from .speaker_encoder import SpeakerEncoder, SpeakerEncoderConfig
from .text_encoder import TextEncoder, TextEncoderConfig


@dataclass
class VITSConfig:
    text_encoder: TextEncoderConfig = field(
        default_factory=lambda: TextEncoderConfig(
            n_vocab=735,
            out_channels=192,
            hidden_channels=192,
            filter_channels=768,
            n_heads=4,
            n_layers=12,
            dropout=0.1,
            bert_channels=1024,
            speaker_conditioning_layer=8,
            speaker_channels=512,
        )
    )
    posterior_encoder: PosteriorEncoderConfig = field(
        default_factory=lambda: PosteriorEncoderConfig(
            in_channels=1025,
            out_channels=192,
            hidden_channels=192,
            kernel_size=5,
            dilation_rate=1,
            n_layers=16,
            speaker_channels=512,
        )
    )
    flow: FlowConfig = field(
        default_factory=lambda: FlowConfig(
            channels=192,
            hidden_channels=192,
            filter_channels=768,
            n_heads=4,
            n_layers=6,
            n_flows=4,
            speaker_channels=512,
        )
    )
    duration_predictor: StochasticDurationPredictorConfig = field(
        default_factory=lambda: StochasticDurationPredictorConfig(
            in_channels=192,
            speaker_channels=512,
        )
    )
    generator: GeneratorConfig = field(
        default_factory=lambda: GeneratorConfig(
            latent_dim=192,
            channels=72,
            c_mults=[1, 2, 4, 8, 16],
            strides=[2, 2, 4, 4, 8],
            speaker_channels=512,
        )
    )
    speaker_encoder: SpeakerEncoderConfig = field(
        default_factory=lambda: SpeakerEncoderConfig(
            num_speakers=850,
            input_channels=1025,
            output_channels=512,
        )
    )
    segment_size: int = 32
    aligner: AlignerConfig = field(default_factory=AlignerConfig)

    def __post_init__(self):
        self.resolve_dimensions()

    def resolve_dimensions(self):
        self.duration_predictor.in_channels = self.text_encoder.hidden_channels

        latent_channels = self.text_encoder.out_channels
        self.posterior_encoder.out_channels = latent_channels
        self.flow.channels = latent_channels
        self.generator.latent_dim = latent_channels

        self.speaker_encoder.input_channels = self.posterior_encoder.in_channels
        for config in (
            self.text_encoder,
            self.posterior_encoder,
            self.flow,
            self.duration_predictor,
            self.generator,
        ):
            config.speaker_channels = self.speaker_encoder.output_channels


class VITSModel(nn.Module):
    def __init__(self, config: VITSConfig):
        super().__init__()
        config.resolve_dimensions()
        self.config = config
        self.segment_size = config.segment_size
        self.enc_p = TextEncoder(config.text_encoder)
        self.enc_q = PosteriorEncoder(config.posterior_encoder)
        self.flow = Flow(config.flow)
        self.dp = MixedDurationPredictor(config.duration_predictor)
        self.dec = Generator(config.generator)
        self.aligner = Aligner(config.aligner)
        self.speaker_encoder = SpeakerEncoder(config.speaker_encoder)

    def forward(
        self,
        phone: Tensor,
        phone_lengths: Tensor,
        bert: Tensor,
        spec: Tensor,
        spec_lengths: Tensor,
        speaker_id: Tensor,
        *,
        global_step: int = 0,
    ):
        g = self.speaker_encoder(speaker_id, spec, spec_lengths)
        x, m_p, logs_p, x_mask = self.enc_p(phone, phone_lengths, bert, g)
        z, m_q, logs_q, spec_mask = self.enc_q(spec, spec_lengths, g)
        z_p = self.flow(z, spec_mask, g)
        attn = self.aligner(z_p, m_p, logs_p, x_mask, spec_mask, global_step=global_step)
        w = durations_from_alignment(attn)
        l_length = self.dp(x, x_mask, w, g)
        m_p, logs_p = expand_prior(attn, m_p), expand_prior(attn, logs_p)
        z_slice, ids_slice, _ = sample_segments(z, spec_lengths, self.segment_size)
        audio = self.dec(z_slice, g)
        return (
            audio,
            l_length,
            attn,
            ids_slice,
            x_mask,
            spec_mask,
            (z, z_p, m_p, logs_p, m_q, logs_q),
        )

    @torch.no_grad()
    def infer(
        self,
        phone: Tensor,
        phone_lengths: Tensor,
        bert: Tensor,
        speaker_id: Optional[Tensor] = None,
        noise_scale: float = 1.0,
        length_scale: float = 1.0,
        noise_scale_w: float = 1.0,
        sdp_ratio: float = 0.5,
        reference: Optional[Tensor] = None,
        reference_lengths: Optional[Tensor] = None,
        *,
        speaker_embedding: Optional[Tensor] = None,
    ):
        g = speaker_embedding
        if g is None:
            g = self.speaker_encoder.inference(speaker_id, reference, reference_lengths)
        x, m_p, logs_p, x_mask = self.enc_p(phone, phone_lengths, bert, g)
        durations = self.dp.predict_durations(
            x,
            x_mask,
            g,
            sdp_ratio=sdp_ratio,
            noise_scale=noise_scale_w,
            length_scale=length_scale,
        )
        attn, spec_mask = alignment_from_durations(durations, x_mask)
        m_p, logs_p = expand_prior(attn, m_p), expand_prior(attn, logs_p)
        z_p = (
            m_p + torch.randn_like(m_p) * torch.exp(logs_p) * noise_scale
        ) * spec_mask
        z = self.flow(z_p, spec_mask, g, reverse=True)
        audio = self.dec(z * spec_mask, g)
        return audio, attn, spec_mask, (z, z_p, m_p, logs_p)
