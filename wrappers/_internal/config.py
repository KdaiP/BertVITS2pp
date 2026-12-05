"""Strict, partial JSON overrides for the project's dataclass configurations."""

from dataclasses import fields, is_dataclass, replace
from math import prod

from models.model import VITSConfig
from models.modules.audio_utils import MelConfig


def update_config(config, values):
    known = {field.name for field in fields(config)}
    unknown = values.keys() - known
    if unknown:
        raise ValueError(f"Unknown {type(config).__name__} settings: {sorted(unknown)}")
    updates = {}
    for name, value in values.items():
        current = getattr(config, name)
        updates[name] = update_config(current, value) if is_dataclass(current) else value
    return replace(config, **updates)


def model_config_from_dict(values):
    return update_config(VITSConfig(), values)


def validate_audio_config(model, audio):
    if audio.sample_rate != 44100:
        raise ValueError("MultiScaleMelSpectrogramLoss currently requires sample_rate=44100")
    if audio.center or audio.pad != (audio.n_fft - audio.hop_length) // 2:
        raise ValueError("Use center=False and pad=(n_fft-hop_length)//2 for frame/audio alignment")
    if audio.n_fft < audio.hop_length or (audio.n_fft - audio.hop_length) % 2:
        raise ValueError("n_fft-hop_length must be a nonnegative even number")
    if not 0 < audio.win_length <= audio.n_fft or audio.hop_length <= 0:
        raise ValueError("Invalid FFT/window/hop lengths")
    if model.posterior_encoder.in_channels != audio.n_fft // 2 + 1:
        raise ValueError("posterior_encoder.in_channels must equal n_fft//2+1")
    if prod(model.generator.strides) != audio.hop_length:
        raise ValueError("The product of generator.strides must equal hop_length")
    if len(model.generator.strides) != len(model.generator.c_mults):
        raise ValueError("generator.strides and c_mults must have equal lengths")
    if model.generator.out_channels != 1 or model.segment_size < 1:
        raise ValueError("Use a mono generator and a positive segment_size (in frames)")
    if model.segment_size * audio.hop_length <= 1024:
        raise ValueError("Audio training segments must exceed 1024 samples for the mel loss")


def audio_config_from_dict(values):
    return MelConfig(**values)
