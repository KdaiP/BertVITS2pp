"""Shared file, audio and bounded prefetch operations."""

import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from io import BytesIO
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torchaudio

LANGUAGES = ("chinese", "english", "japanese", "korean")
BASE_CHECKPOINT = "pretrained/BertVITS2pp/checkpoint.pt"


def device_for(device):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def model_directory(path, repository):
    default = Path("pretrained") / repository.split("/")[-1]
    directory = Path(path) if path is not None else default
    if path is None and not directory.is_dir() and default.with_name(default.name.lower()).is_dir():
        directory = default.with_name(default.name.lower())
    has_weights = any(directory.glob("*.safetensors")) or any(directory.glob("pytorch_model*.bin"))
    if not has_weights or not (directory / "config.json").is_file():
        from huggingface_hub import snapshot_download

        snapshot_download(repository, local_dir=directory)
    return directory


def load_audio(source):
    audio, rate = torchaudio.load(BytesIO(source) if isinstance(source, bytes) else source)
    return audio[:1], rate


def resample(audio, rate, target):
    return audio if rate == target else torchaudio.functional.resample(audio, rate, target)


def json_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc


@contextmanager
def atomic_path(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json_rows(path, rows):
    """Write a manifest atomically and return its row count."""
    count = 0
    with atomic_path(path) as tmp, tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def report_progress(on_event, stage, completed, total, **details):
    if on_event is not None:
        on_event(dict(event="progress", stage=stage, completed=completed, total=total, **details))


def prefetch(function, iterable, workers, *, batch_size=1):
    """Prefetch at least one batch, returning results in source order."""
    buffer_size = max(batch_size, 2 * workers)
    items = iter(iterable)
    with ThreadPoolExecutor(workers) as pool:
        pending = deque(pool.submit(function, x) for x in islice(items, buffer_size))
        for item in items:
            yield pending.popleft().result()
            pending.append(pool.submit(function, item))
        for future in pending:
            yield future.result()


def batches(iterable, size):
    if size < 1:
        raise ValueError("batch_size must be positive")
    iterator = iter(iterable)
    while batch := list(islice(iterator, size)):
        yield batch
