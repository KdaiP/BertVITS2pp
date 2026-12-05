"""Shared multilingual text/BERT features for preprocessing and online inference.

The frontend supplies phonemes and alignment; this module owns all model
inference, feature pooling and phone repetition counts. Results contain CPU
float32 tensors. File serialization belongs to the preprocessing caller.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

import torch

from tokenizer.gpt_sovits_tokenizer import (
    GptSovitsTokenizer,
    TextAlignment,
)
from tokenizer.sequence import format_phone_ids

from ._internal.io import LANGUAGES, device_for, json_rows, model_directory

BERT_REPOSITORY = "KdaiP/ModernBERT-CJE-large"


@dataclass
class _PreparedSegment:
    inputs: dict | None
    groups: list[list[int]]
    phone_counts: list[int]


def _pool_tokens(hidden, groups, out):
    # Most units map to one token. Gather those rows in one copy and average only split units.
    first = torch.tensor([tokens[0] for tokens in groups], dtype=torch.long, device=hidden.device)
    torch.index_select(hidden, 0, first, out=out)
    for unit, tokens in enumerate(groups):
        if len(tokens) > 1:
            out[unit] = hidden[tokens].mean(dim=0)


class TextFrontend:
    """G2P and compact ModernBERT features shared by training data and synthesis."""

    def __init__(
        self,
        bert_model_path=None,
        device="auto",
        *,
        dictionary_path=None,
        batch_size=32,
        max_batch_tokens=4096,
    ):
        if batch_size < 1 or max_batch_tokens < 1:
            raise ValueError("Batch size and token budget must be positive")
        from transformers import AutoModel, AutoTokenizer

        self.device = device_for(device)
        model_path = model_directory(bert_model_path, BERT_REPOSITORY)
        self.batch_size = batch_size
        self.max_batch_tokens = max_batch_tokens
        self.frontend = GptSovitsTokenizer(fast_mode=True)
        self.reload_dictionary(dictionary_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
        self.tokenizer.padding_side = "right"
        self.model = (
            AutoModel.from_pretrained(model_path, local_files_only=True).float().eval().to(self.device)
        )
        self.hidden_size = int(self.model.config.hidden_size)

    def reload_dictionary(self, dictionary_path):
        pronunciations = None
        if dictionary_path:
            from tokenizer.gpt_sovits_tokenizer.text.chinese import Pronunciations

            pronunciations = Pronunciations(json_rows(dictionary_path))
        self.frontend.pronunciations = pronunciations

    def _prepare_segment(self, alignment: TextAlignment) -> _PreparedSegment:
        language, text, counts = alignment.language, alignment.bert_text, alignment.word2ph
        if language not in {"zh", "en", "ja"}:
            return _PreparedSegment(None, [[]], [alignment.phone_count])
        if language in {"en", "ja"}:
            counts = counts[1:-1]
        token_spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)] if language == "en" else []
        expected = len(token_spans) if language == "en" else len(text)
        if len(counts) != expected:
            raise ValueError(f"{language} BERT alignment mismatch: {expected} units, {len(counts)} counts")
        if not text:
            return _PreparedSegment(None, [], [])

        encoded = self.tokenizer(
            text, return_offsets_mapping=True, return_special_tokens_mask=True, truncation=False
        )
        offsets = encoded.pop("offset_mapping")
        specials = encoded.pop("special_tokens_mask")
        if len(encoded["input_ids"]) > self.model.config.max_position_embeddings:
            raise ValueError("Text exceeds BERT max_position_embeddings; refusing truncation")
        if language == "en":
            groups, counts = self._english_alignment(token_spans, counts, offsets, specials)
        else:
            groups = [[] for _ in text]
            for index, ((start, end), special) in enumerate(zip(offsets, specials)):
                if not special:
                    for position in range(start, end):
                        groups[position].append(index)
            if any(not indices for indices in groups):
                raise ValueError(f"{language} BERT tokenizer dropped an input character")
        return _PreparedSegment(encoded, groups, counts)

    @staticmethod
    def _english_alignment(token_spans, counts, offsets, specials):
        indices_by_word = [[] for _ in token_spans]
        for index, ((start, end), special) in enumerate(zip(offsets, specials)):
            if special:
                continue
            overlaps = [max(0, min(end, b) - max(start, a)) for a, b in token_spans]
            if not overlaps or not max(overlaps):
                raise ValueError("English BERT token could not be mapped back to frontend tokens")
            indices_by_word[max(range(len(overlaps)), key=overlaps.__getitem__)].append(index)
        subword_counts = [0] * len(offsets)
        for count, indices in zip(counts, indices_by_word):
            if not indices:
                raise ValueError("English BERT tokenizer dropped an input token")
            quotient, remainder = divmod(count, len(indices))
            for position, index in enumerate(indices):
                subword_counts[index] = quotient + (position < remainder)
        indices = [i for i, special in enumerate(specials) if not special]
        return [[i] for i in indices], [subword_counts[i] for i in indices]

    def prepare(self, text, language, *, exclude_languages=()):
        if language not in (*LANGUAGES, "auto"):
            raise ValueError(f"Unsupported language {language!r}")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-null string")
        tokenized = self.frontend.tokenize(
            text,
            language=language,
            exclude_languages=exclude_languages,
            ensure_minimum_phones=False,
            prepare_alignment=True,
        )
        if not tokenized.phones:
            raise ValueError("Text contains no pronounceable tokens")
        segments = [self._prepare_segment(alignment) for alignment in tokenized.alignments]
        counts = [2 * n for segment in segments for n in segment.phone_counts]
        last = max(i for i, count in enumerate(counts) if count)
        counts[last] -= 1
        counts = [1, *counts, 1]
        ids = format_phone_ids(tokenized.phones)
        if sum(counts) != len(ids):
            raise ValueError("Phone/BERT alignment mismatch")
        return segments, {
            "bert_word2ph": counts,
            "phone_ids": ids,
        }

    def encode_batch(self, texts, languages, *, exclude_languages=()):
        """Return rows with compact [units + 2, hidden_size] CPU tensors.

        Chinese/Japanese units are pooled characters; English units are
        subwords with phone counts distributed within each frontend word.
        Repeat rows by ``bert_word2ph`` to obtain [len(phone_ids), hidden_size].
        """
        prepared = [
            self.prepare(text, lang, exclude_languages=exclude_languages)
            for text, lang in zip(texts, languages, strict=True)
        ]
        return self.encode_prepared(prepared)

    def _bert_batches(self, jobs):
        # With lengths sorted, the next segment determines the padded batch width.
        batch = []
        for segment, dest in sorted(jobs, key=lambda job: len(job[0].inputs["input_ids"])):
            width = len(segment.inputs["input_ids"])
            if batch and (len(batch) == self.batch_size or (len(batch) + 1) * width > self.max_batch_tokens):
                yield batch
                batch = []
            batch.append((segment, dest))
        if batch:
            yield batch

    @torch.inference_mode()
    def encode_prepared(self, prepared):
        results, jobs = [], []
        for segments, row in prepared:
            features = torch.zeros(
                len(row["bert_word2ph"]),
                self.hidden_size,
                dtype=torch.float32,
                device="cpu",
            )
            row["bert_features"] = features
            results.append(row)
            offset = 1
            for segment in segments:
                end = offset + len(segment.groups)
                if segment.inputs is not None:
                    jobs.append((segment, features[offset:end]))
                offset = end
        for batch in self._bert_batches(jobs):
            inputs = self.tokenizer.pad([segment.inputs for segment, _ in batch], return_tensors="pt")
            output = self.model(
                **{k: v.to(self.device) for k, v in inputs.items()},
                output_hidden_states=True,
                return_dict=True,
            )
            hidden = output.hidden_states[-3].float().cpu()
            del output
            for states, (segment, dest) in zip(hidden, batch, strict=True):
                _pool_tokens(states, segment.groups, dest)
        return results
