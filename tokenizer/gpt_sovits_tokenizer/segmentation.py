"""Sentence splitting and length limits for the GPT-SoVITS preprocessing API."""

import re
from collections.abc import Iterator

from .text.punctuation import collapse_punctuation

SPLITS = set("，。？！,.?!~:：—…")
_MAX_LENGTH = 510
_SPLIT_CLASS = re.escape("".join(SPLITS))
_SPLIT_MARK = re.compile(rf"[{_SPLIT_CLASS}]")
_WRAP_BREAK = re.compile(rf"[{_SPLIT_CLASS}\s]")
_CUT5_MARKS = ",.;?!、，。？！：…"
_CUT5_BOUNDARY = re.compile(f"(?<=[{re.escape(_CUT5_MARKS)}])")
_WORD = re.compile(r"\w")


def split_big_text(text: str, max_length: int = _MAX_LENGTH) -> list[str]:
    """Prefer punctuation, then whitespace, and hard-wrap an unbroken span."""
    if max_length < 1:
        raise ValueError("max_length must be positive")
    chunks = []
    start = 0
    while start + max_length < len(text):
        limit = start + max_length
        punct_end = space_end = 0
        for mark in _WRAP_BREAK.finditer(text, start, limit):
            if mark[0].isspace():
                space_end = mark.end()
            else:
                punct_end = mark.end()
        end = punct_end or space_end
        if not end:
            # Balance the last two hard-wrapped chunks to avoid a tiny spoken tail.
            remaining = len(text) - start
            size = (remaining + 1) // 2 if remaining <= 2 * max_length else max_length
            end = start + size
        chunks.append(text[start:end])
        start = end
    if start < len(text):
        chunks.append(text[start:])
    return chunks


def _sentences(text: str) -> list[str]:
    text = text.replace("……", "。").replace("——", "，")
    if text[-1] not in SPLITS:
        text += "。"
    sentences = []
    start = 0
    for mark in _SPLIT_MARK.finditer(text):
        sentences.append(text[start : mark.end()])
        start = mark.end()
    return sentences


def _merge_short(parts: list[str], minimum: int, *, tail_minimum: int | None = None) -> list[str]:
    merged = []
    pending = ""
    for part in parts:
        pending += part
        if len(pending) >= minimum:
            merged.append(pending)
            pending = ""
    if pending:
        if merged and (tail_minimum is None or len(pending) < tail_minimum):
            merged[-1] += pending
        else:
            merged.append(pending)
    return merged


def split_text(text: str, method: str = "cut5") -> list[str]:
    """Apply one of the six GPT-SoVITS sentence splitting methods."""
    text = text.strip("\n")
    if not text:
        return []
    if method == "cut0":
        parts = [text]
    elif method == "cut1":
        sentences = _sentences(text)
        parts = ["".join(sentences[i : i + 4]) for i in range(0, len(sentences), 4)]
    elif method == "cut2":
        # Flush above 50 characters. A final group of exactly 50 stands alone.
        parts = _merge_short(_sentences(text), 51, tail_minimum=50)
    elif method == "cut3":
        parts = text.split("。")
    elif method == "cut4":
        parts = re.split(r"(?<!\d)\.(?!\d)", text.strip("."))
    elif method == "cut5":
        parts = [part for part in _CUT5_BOUNDARY.split(text) if part.strip(_CUT5_MARKS)]
    else:
        raise ValueError(f"Unknown split method: {method!r}")
    return [part for item in parts if (part := item.strip())]


def sentence_chunks(text: str, language: str, method: str, minimum: int) -> Iterator[str]:
    text = collapse_punctuation(text.strip("\n"))
    if not text:
        return
    terminal = "." if language == "en" else "。"
    first_mark = _SPLIT_MARK.search(text)
    first = text[: first_mark.start()] if first_mark else text
    if text[0] not in SPLITS and len(first.strip()) < 4:
        text = terminal + text
    for piece in _merge_short(split_text(text, method), minimum):
        if _WORD.search(piece):
            if piece[-1] not in SPLITS:
                piece += terminal
            yield from split_big_text(piece)


__all__ = ["SPLITS", "split_big_text", "split_text"]
