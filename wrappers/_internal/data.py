"""Map-style speech dataset and deterministic distributed duration buckets."""

import math
import random
import re
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, Sampler
from tqdm import tqdm

from models.modules.audio_utils import SpecExtractor
from .io import LANGUAGES, json_rows, load_audio, resample

_ENGLISH_LETTERS = re.compile(r"[A-Za-zＡ-Ｚａ-ｚ]")


class SpeechDataset(Dataset):
    def __init__(self, manifest, audio, model, *, show_progress=True):
        path = Path(manifest)
        self.audio = audio
        self.spec = SpecExtractor(audio)
        self.rows = []
        self.buckets = defaultdict(list)
        speakers = set()
        mixed_rows = 0
        segment_samples = model.segment_size * audio.hop_length
        for row in tqdm(json_rows(path), desc="Index dataset", disable=not show_progress):
            duration = row["duration"]
            sample_count = duration * audio.sample_rate
            if row["language"] not in LANGUAGES or not math.isfinite(sample_count):
                continue
            samples = round(sample_count)
            if samples <= segment_samples:
                continue
            if row["language"] != "english" and _ENGLISH_LETTERS.search(row["text"]):
                mixed_rows += 1
                continue
            if len(row["phone_ids"]) > samples // audio.hop_length:
                continue
            speaker = row["speaker_id"]
            if type(speaker) is not int or speaker < 0:
                raise ValueError(f"Invalid speaker_id {speaker!r}")
            speakers.add(speaker)
            for field in ("audio_path", "bert_path"):
                row[field] = path.parent / row[field]
            self.buckets[math.ceil(duration / 2)].append(len(self.rows))
            self.rows.append(row)
        if mixed_rows and show_progress:
            tqdm.write(f"Skipped {mixed_rows} non-English samples containing English letters")
        if not speakers:
            raise ValueError("No usable training samples")
        self.num_speakers = max(speakers) + 1
        self.bert_channels = model.text_encoder.bert_channels

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        wave, rate = load_audio(row["audio_path"])
        wave = resample(wave, rate, self.audio.sample_rate)
        phone = torch.tensor(row["phone_ids"], dtype=torch.long)
        counts = torch.tensor(row["bert_word2ph"], dtype=torch.long)
        bert = torch.load(row["bert_path"], map_location="cpu", weights_only=True)
        if (
            bert.shape != (len(counts), self.bert_channels)
            or counts.sum() != len(phone)
            or (counts < 0).any()
        ):
            raise ValueError(f"Invalid BERT alignment in {row['bert_path']}")
        return dict(
            phone=phone,
            bert=bert.float().repeat_interleave(counts, dim=0),
            spec=self.spec(wave)[0],
            audio=wave,
            speaker_id=torch.tensor(row["speaker_id"]),
        )


class BucketSampler(Sampler):
    """Pad within each 2 s bucket, shuffle global batches and shard each across ranks."""

    def __init__(self, buckets, batch_size, rank, world_size, seed):
        self.buckets = buckets
        self.size = batch_size * world_size
        self.rank, self.world_size = rank, world_size
        self.seed = seed
        self.epoch = self.offset = 0

    def __len__(self):
        return sum(math.ceil(len(indices) / self.size) for indices in self.buckets.values())

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        batches = []
        for bucket in self.buckets.values():
            indices = rng.sample(bucket, len(bucket))
            pad = -len(indices) % self.size
            copies, tail = divmod(pad, len(indices))
            indices += indices * copies + indices[:tail]
            batches.extend(
                indices[i + self.rank : i + self.size : self.world_size]
                for i in range(0, len(indices), self.size)
            )
        rng.shuffle(batches)
        yield from batches[self.offset :]


def collate(batch):
    result = {"speaker_id": torch.stack([x["speaker_id"] for x in batch])}
    for key in ("phone", "bert", "spec", "audio"):
        channels_first = key in ("spec", "audio")
        values = [x[key].T if channels_first else x[key] for x in batch]
        padded = pad_sequence(values, batch_first=True)
        result[key] = padded.transpose(1, 2) if channels_first else padded
        if key in ("phone", "spec"):
            result[f"{key}_lengths"] = torch.tensor([len(x) for x in values])
    return result
