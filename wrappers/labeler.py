"""Silence-based slicing followed by batched Qwen3-ASR transcription."""

import os
import sys
import time
from functools import lru_cache, partial
from pathlib import Path
from uuid import uuid4

import torch
import torchaudio
from tqdm import tqdm

from ._internal.io import (
    LANGUAGES,
    batches,
    load_audio,
    model_directory,
    prefetch,
    report_progress,
    write_json_rows,
)
from ._internal.parallel import gpu_batches, processing_devices
from ._internal.slicer import slice_intervals

_AUDIO = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aac", ".aiff", ".wma"}
_CODES = dict(zip(("zh", "en", "ja", "ko"), LANGUAGES))


def _audio_files(source, output):
    root = source.resolve()
    nested_output = root in output.parents
    directories = [root]
    files = []
    while directories:
        directory = directories.pop()
        in_output = nested_output and directory.is_relative_to(output)
        try:
            entries = os.scandir(directory)
        except OSError:
            continue  # Match rglob's handling of inaccessible directories.
        with entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    directories.append(Path(entry.path))
                    continue
                path = Path(entry.path)
                if path.suffix.lower() not in _AUDIO:
                    continue
                if entry.is_symlink():
                    if not path.is_file() or (nested_output and path.resolve().is_relative_to(output)):
                        continue
                elif in_output or not entry.is_file():
                    continue
                files.append(path)
    files.sort()
    return files


@lru_cache(maxsize=8)
def _asr_resampler(rate, dtype):
    # Match functional.resample's kernel precision when reusing it across clips.
    return torchaudio.transforms.Resample(rate, 16000, dtype=dtype)


@torch.inference_mode()
def _asr_audio(clips):
    return [_asr_resampler(rate, wave.dtype)(wave)[0].numpy() for wave, rate, _ in clips]


def _decode_options(size, batch_size, compile_asr):
    if compile_asr and size == batch_size:
        # Covers a 20 s prompt plus 512 new tokens. Transformers grows the cache for longer inputs.
        return dict(cache_implementation="static", max_cache_len=1024)
    return {}


def _asr_worker(model_path, batch_size, compile_asr, device):
    labeler = BertVITS2ppLabeler(model_path, device=device)

    def transcribe(audio):
        return labeler._generate(audio, **_decode_options(len(audio), batch_size, compile_asr))

    return transcribe


class _Progress:
    """Combined slicing + ASR progress. Both stages run concurrently, so they are reported as one event.

    Events are throttled (the last one is always sent); ``total`` estimates the clip count from the files
    sliced so far until slicing finishes. Without a terminal, a plain summary line is logged periodically
    instead of tqdm bars.
    """

    def __init__(self, on_event, files_total, interval=0.5, log_interval=30.0):
        self.on_event, self.files_total = on_event, files_total
        self.files = self.clips = self.transcribed = self.kept = 0
        self.interval, self.log_interval = interval, log_interval
        self._sent = self._logged = 0.0
        self._log = not sys.stderr.isatty()

    def update(self, *, final=False, **counts):
        for key, value in counts.items():
            setattr(self, key, getattr(self, key) + value)
        now = time.monotonic()
        if self._log and (final or now - self._logged >= self.log_interval):
            self._logged = now
            print(f"[label] files {self.files}/{self.files_total} · clips {self.clips} · "
                  f"transcribed {self.transcribed} · kept {self.kept}", file=sys.stderr, flush=True)
        if self.on_event is None or not (final or now - self._sent >= self.interval):
            return
        self._sent = now
        sliced = self.files >= self.files_total
        if sliced:
            total = self.clips
        elif self.files:
            total = max(self.clips, round(self.clips * self.files_total / self.files))
        else:
            total = None
        report_progress(self.on_event, "label", self.transcribed, total, files=self.files,
                        files_total=self.files_total, clips=self.clips, kept=self.kept, estimated=not sliced)


class BertVITS2ppLabeler:
    _parallel_devices = ()

    def __init__(self, asr_model_path=None, *, device="auto", devices=None):
        selected = processing_devices(device, devices)
        self.device = selected[0]
        path = model_directory(asr_model_path, "Qwen/Qwen3-ASR-0.6B-hf")
        if len(selected) > 1:
            self._parallel_devices = selected
            self._model_path = path.resolve()
            return

        from transformers import AutoModelForMultimodalLM, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(path)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = AutoModelForMultimodalLM.from_pretrained(path, dtype=dtype).to(self.device).eval()

    @torch.inference_mode()
    def _generate(self, audio, **generation_kwargs):
        inputs = self.processor.apply_transcription_request(audio).to(self.device, self.model.dtype, non_blocking=True)
        ids = self.model.generate(**inputs, max_new_tokens=512, **generation_kwargs)
        return self.processor.decode(ids[:, inputs["input_ids"].size(1) :], return_format="parsed")

    def _transcribe(self, clips, **generation_kwargs):
        return self._generate(_asr_audio(clips), **generation_kwargs)

    def _transcribed_clips(self, clips, batch_size, compile_asr, progress):
        inputs = batches(clips, batch_size)
        if self._parallel_devices:
            worker = partial(_asr_worker, self._model_path, batch_size, compile_asr)
            predictions = gpu_batches(self._parallel_devices, worker, inputs, prepare=_asr_audio)
        else:
            predictions = (
                (batch, self._transcribe(batch, **_decode_options(len(batch), batch_size, compile_asr)))
                for batch in inputs
            )
        for batch, results in tqdm(predictions, desc="ASR", unit="batch", disable=None):
            kept = []
            for (wave, rate, speaker), result in zip(batch, results, strict=True):
                language = (result["language"] or "").lower()
                language = _CODES.get(language, language)
                text = result["transcription"].strip()
                if text and language in LANGUAGES:
                    kept.append((wave, rate, speaker, language, text))
            progress.update(transcribed=len(batch), kept=len(kept))
            yield from kept

    def label(
        self,
        audio_sources,
        output_audio_dir,
        output_filelist_path,
        *,
        speaker_id=0,
        max_duration=20.0,
        slice_short_audio=True,
        batch_size=8,
        prefetch_workers=2,
        compile_asr=False,
        on_event=None,
    ):
        if max_duration <= 0:
            raise ValueError("max_duration must be positive")
        if compile_asr and self.device.type != "cuda":
            raise ValueError("compile_asr requires a CUDA device")
        sources = [audio_sources] if isinstance(audio_sources, (str, Path)) else list(audio_sources)
        speakers = [speaker_id] * len(sources) if isinstance(speaker_id, int) else list(speaker_id)
        output = Path(output_audio_dir).resolve()
        files = []
        for source, speaker in zip(sources, speakers, strict=True):
            if type(speaker) is not int or speaker < 0:
                raise ValueError("speaker_id must be a nonnegative integer")
            path = Path(source)
            if not path.exists():
                raise FileNotFoundError(path)
            paths = _audio_files(path, output) if path.is_dir() else [path]
            files.extend((p, speaker) for p in paths)

        def read(item):
            path, speaker = item
            wave, rate = load_audio(path)
            spans = slice_intervals(wave, rate, max_duration, slice_short_audio=slice_short_audio)
            return [(wave[:, start:end], rate, speaker) for start, end in spans]

        progress = _Progress(on_event, len(files))

        def clips():
            progress.update(final=True)
            groups = prefetch(read, files, prefetch_workers)
            for group in tqdm(groups, total=len(files), desc="Slice audio", disable=None):
                progress.update(files=1, clips=len(group))
                yield from group

        def save(item):
            wave, rate, speaker, language, text = item
            path = output / f"{uuid4().hex}.flac"
            torchaudio.save(str(path), wave.contiguous(), rate)
            return dict(audio_path=str(path), text=text, language=language, speaker_id=speaker)

        output.mkdir(parents=True, exist_ok=True)
        labeled = self._transcribed_clips(clips(), batch_size, compile_asr, progress)
        rows = prefetch(save, labeled, prefetch_workers, batch_size=batch_size)
        count = write_json_rows(output_filelist_path, rows)
        progress.update(final=True)
        return count
