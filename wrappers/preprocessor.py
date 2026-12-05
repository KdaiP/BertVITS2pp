"""Build a UTF-8 training manifest and compact per-utterance BERT tensors."""

from collections import Counter
from functools import partial
from math import isfinite
from pathlib import Path
from uuid import uuid4

import torch
from tqdm import tqdm

from ._internal.io import (
    LANGUAGES, batches, json_rows, load_audio, model_directory, prefetch, report_progress, write_json_rows,
)
from ._internal.parallel import gpu_batches, processing_devices
from .frontend import BERT_REPOSITORY, TextFrontend


def _preprocess_worker(model_path, dictionary_path, source, folder, prefetch_workers, duration_range, device):
    processor = BertVITS2ppPreprocessor(model_path, dictionary_path=dictionary_path, device=device)

    def process(batch):
        stats = Counter()
        rows = list(processor._process_rows(batch, source, folder, len(batch), prefetch_workers, duration_range, stats))
        return rows, stats

    return process


class BertVITS2ppPreprocessor:
    def __init__(self, bert_model_path=None, *, dictionary_path=None, device="auto", devices=None):
        self._devices = processing_devices(device, devices)
        if len(self._devices) > 1:
            self._model_path = model_directory(bert_model_path, BERT_REPOSITORY).resolve()
            self._dictionary_path = Path(dictionary_path).resolve() if dictionary_path else None
        else:
            self.frontend = TextFrontend(bert_model_path, self._devices[0], dictionary_path=dictionary_path)

    def preprocess(
        self, input_filelist_path, output_bert_dir, output_filelist_path, *,
        batch_size=32, prefetch_workers=4, min_duration=0.5, max_duration=20.0, on_event=None,
    ):
        """Keep clips within the inclusive duration range in seconds."""
        if not (0 <= min_duration <= max_duration and 0 < max_duration and isfinite(max_duration)):
            raise ValueError("Expected finite durations with 0 <= min_duration <= max_duration and max_duration > 0")
        duration_range = (min_duration, max_duration)
        source = Path(input_filelist_path)
        folder = Path(output_bert_dir).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        stats = Counter(total=0, success=0)
        if prefetch_workers < 1:
            raise ValueError("prefetch_workers must be positive")
        rows = self._output_rows(source, folder, batch_size, prefetch_workers, duration_range, stats, on_event)
        stats["success"] = write_json_rows(output_filelist_path, rows)
        tqdm.write("Preprocess " + ", ".join(f"{k}={v}" for k, v in stats.items()))
        return dict(stats)

    def _output_rows(self, source, folder, batch_size, prefetch_workers, duration_range, stats, on_event):
        records = json_rows(source)
        total = None
        if on_event is not None:
            with source.open(encoding="utf-8") as stream:
                total = sum(1 for line in stream if line.strip())
            report_progress(on_event, "preprocess", 0, total)
        with tqdm(total=total, desc="Preprocess", unit="row") as progress:
            def advance(size):
                progress.update(size)
                report_progress(on_event, "preprocess", stats["total"], total)

            if len(self._devices) == 1:
                yield from self._process_rows(
                    records, source, folder, batch_size, prefetch_workers, duration_range, stats, advance
                )
                return
            worker = partial(
                _preprocess_worker, self._model_path, self._dictionary_path, source, folder,
                prefetch_workers, duration_range,
            )
            for batch, (rows, counts) in gpu_batches(self._devices, worker, batches(records, batch_size)):
                stats.update(counts)
                advance(len(batch))
                yield from rows

    def _process_rows(
        self, records, source, folder, batch_size, prefetch_workers, duration_range, stats, on_batch=None,
    ):
        min_duration, max_duration = duration_range

        def inspect(row):
            if row.get("language") not in LANGUAGES:
                return None, "language"
            if type(row.get("speaker_id")) is not int or row["speaker_id"] < 0:
                return None, "speaker_id"
            if not isinstance(row.get("text"), str) or not row["text"].strip():
                return None, "text"
            try:
                path = (source.parent / row["audio_path"]).resolve()
                wave, rate = load_audio(path)
            except (KeyError, TypeError, OSError, RuntimeError, ValueError):
                return None, "audio"
            duration = wave.size(-1) / rate
            if duration == 0 or not min_duration <= duration <= max_duration:
                return None, "duration"
            return dict(
                audio_path=str(path),
                duration=duration,
                text=row["text"],
                language=row["language"],
                speaker_id=row["speaker_id"],
            ), None

        def save(item):
            row, result = item
            path = folder / f"{uuid4().hex}.pt"
            torch.save(result["bert_features"].contiguous(), path)
            row.update(
                phone_ids=result["phone_ids"],
                bert_word2ph=result["bert_word2ph"],
                bert_path=str(path),
            )
            return row

        items = prefetch(inspect, records, prefetch_workers, batch_size=batch_size)
        encoded = self._encode_rows(items, batch_size, stats, on_batch)
        yield from prefetch(save, encoded, prefetch_workers, batch_size=batch_size)

    def _encode_rows(self, items, batch_size, stats, on_batch):
        for batch in batches(items, batch_size):
            rows, prepared = [], []
            for row, reason in batch:
                stats["total"] += 1
                if reason:
                    stats[reason] += 1
                    continue
                try:
                    features = self.frontend.prepare(row["text"], row["language"])
                except ValueError:
                    stats["alignment"] += 1
                    continue
                rows.append(row)
                prepared.append(features)
            yield from zip(rows, self.frontend.encode_prepared(prepared), strict=True)
            if on_batch is not None:
                on_batch(len(batch))
