"""Audio file helpers: decoding, cropping, WAV encoding, loudness and content hashing."""

from __future__ import annotations

import hashlib
import io
import math
import wave as wavelib
from functools import lru_cache
from pathlib import Path

import torch

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aac", ".aiff", ".wma", ".webm"}


def load(source) -> tuple[torch.Tensor, int]:
    from wrappers._internal.io import load_audio

    return load_audio(source if isinstance(source, bytes) else str(source))


def crop(wave: torch.Tensor, rate: int, start: float | None, end: float | None) -> torch.Tensor:
    first = max(0, int(round((start or 0) * rate)))
    last = wave.size(-1) if end is None else min(wave.size(-1), int(round(end * rate)))
    if last <= first:
        raise ValueError("Empty audio selection")
    return wave[..., first:last]


def wav_bytes(wave: torch.Tensor, rate: int) -> bytes:
    data = wave.detach().float().reshape(-1).clamp(-1, 1).mul(32767).round().to(torch.int16).numpy().tobytes()
    buffer = io.BytesIO()
    with wavelib.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(data)
    return buffer.getvalue()


def save_wav(path: Path, wave: torch.Tensor, rate: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(wav_bytes(wave, rate))
    return path


def file_hash(path: Path) -> str:
    stat = Path(path).stat()
    return _file_hash(str(path), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=4096)
def _file_hash(path: str, mtime: int, size: int) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def duration(path: Path) -> float | None:
    stat = Path(path).stat()
    return _duration(str(path), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=65536)
def _duration(path: str, mtime: int, size: int) -> float | None:
    try:
        import av

        with av.open(path) as container:
            stream = container.streams.audio[0]
            if stream.duration is not None and stream.time_base is not None:
                return float(stream.duration * stream.time_base)
            if container.duration is not None:
                return container.duration / 1_000_000
    except Exception:  # noqa: BLE001
        pass
    try:
        wave, rate = load(path)
        return wave.size(-1) / rate
    except Exception:  # noqa: BLE001
        return None


def loudness_normalize(wave: torch.Tensor, rate: int, target_lufs: float = -20.0) -> torch.Tensor:
    """ITU-R BS.1770 loudness via torchaudio; RMS fallback for clips too short to gate."""
    gain_db = None
    try:
        import torchaudio

        if wave.size(-1) >= int(0.4 * rate):
            lufs = float(torchaudio.functional.loudness(wave.reshape(1, -1), rate))
            if math.isfinite(lufs):
                gain_db = target_lufs - lufs
    except Exception:  # noqa: BLE001
        gain_db = None
    if gain_db is None:
        rms = wave.pow(2).mean().sqrt().item()
        if rms <= 1e-6:
            return wave
        gain_db = target_lufs - 20 * math.log10(rms) - 3.0  # rough LUFS≈dBFS_rms-3 for speech
    out = wave * (10 ** (gain_db / 20))
    peak = out.abs().max().item()
    return out / peak * 0.99 if peak > 0.99 else out
