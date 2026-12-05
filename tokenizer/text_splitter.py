from __future__ import annotations

import re
import string
import unicodedata
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Literal

_SENTENCE = frozenset("。！？!?…\n.")
_CLAUSE = frozenset("，,；;：:、—")
_PUNCTUATION = _SENTENCE | _CLAUSE
_TRAILING_PUNCTUATION = _PUNCTUATION - {"\n"}
_INLINE = frozenset(".?!:,;")
_OPENERS = "（([{【《〈「『“‘〔〖［｛"
_CLOSERS = "）)]}】》〉」』”’〕〗］｝"
_BRACKET = re.compile("[" + re.escape(_OPENERS + _CLOSERS + "\"'") + "]")
_ABBREVIATIONS = frozenset(
    "mr mrs ms dr prof sr jr st vs etc inc ltd co corp dept approx gen gov rev sgt capt col lt mt ave "
    "jan feb mar apr jun jul aug sep sept oct nov dec".split()
)
_NUMBERED_ABBREVIATIONS = frozenset("no nos vol fig pp sec".split())
_WORD = r"[A-Za-z]+(?:['’-][A-Za-z]+)*"
_INITIALISM = r"(?:[A-Za-z]\.){2,}"
_LENGTH_PARTS = re.compile(rf"(?P<word>{_INITIALISM}|{_WORD})|[^A-Za-z]+")
_NEXT_WORD = re.compile(rf"[ \t]+{_WORD}\.?")
_NUMBER = r"[+\-−＋－]?(?:[¥￥$€£][ \t]*[+\-−＋－]?)?(?:\d+(?:[.,:/\-．：]\d+)*|\.\d+)"
_NEXT_NUMBER = re.compile(r"[ \t]+" + _NUMBER)
_UNIT = (
    r"(?:[%％‰℃℉]|°[CcFf]"
    r"|(?:kg|mg|km|cm|mm|ml|mL|ms|kHz|MHz|GHz|Hz|MB|GB|TB|kW|kWh|"
    r"USD|CNY|RMB|g|m|l|L|s|h|W|V|A)(?![A-Za-z])"
    r"|千克|公斤|毫克|千米|公里|厘米|毫米|毫升|小时|分钟|摄氏度|华氏度|"
    r"美元|欧元|英镑|元|克|米|升|秒|度|年|月|日|号)"
)
_LINK = (
    r"(?:https?://|www\.)[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]*[A-Za-z0-9/#=&_~%\-]"
    r"|(?<![A-Za-z0-9._%+\-])[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+"
)
_PROTECTED = re.compile(
    rf"{_LINK}"
    r"|\d{2,4}年\d{1,2}月(?:\d{1,2}[日号])?"
    rf"|{_NUMBER}(?:[ \t]*{_UNIT})?"
    rf"|{_INITIALISM}|{_WORD}\.?"
)
_HAN = re.compile(r"[㐀-䶿一-鿿\U00020000-\U0002fa1f]+")
_CHINESE_LANGUAGES = frozenset({"zh", "zh-cn", "chinese", "all_zh", "auto", "mixed",
                                "multilingual", "yue", "all_yue", "auto_yue"})
BoundaryKind = Literal["sentence", "clause", "space", "word", "hard", "end"]
_KIND_NAMES = ("sentence", "clause", "space")


@dataclass(frozen=True)
class TextSegment:
    text: str
    start: int
    end: int
    boundary_kind: BoundaryKind
    forced: bool = False


def _bracket_roles(text: str) -> tuple[set[int], set[int]]:
    openers, closers = set(), set()
    quote_open = {"\"": False, "'": False}
    for match in _BRACKET.finditer(text):
        i = match.start()
        char = match.group()
        if char in "'’" and i and i + 1 < len(text) and text[i - 1].isalpha() and text[i + 1].isalpha():
            continue
        if char in quote_open:
            (closers if quote_open[char] else openers).add(i)
            quote_open[char] = not quote_open[char]
        elif char in _OPENERS:
            openers.add(i)
        else:
            closers.add(i)
    return openers, closers


def _is_abbreviation(word: str, text: str, end: int) -> bool:
    if not word.endswith("."):
        return False
    stem = word[:-1]
    lower = stem.lower()
    return (lower in _ABBREVIATIONS or word.count(".") > 1
            or (len(stem) == 1 and stem.isupper())
            or (lower in _NUMBERED_ABBREVIATIONS and _NEXT_NUMBER.match(text, end) is not None))


def _boundaries(text: str) -> tuple[bytearray, list[int], dict[int, int]]:
    safe = bytearray(b"\x01") * (len(text) + 1)
    abbreviation_ends = set()
    protected_starts = set()
    for match in _PROTECTED.finditer(text):
        start, end = match.span()
        protected_starts.add(start)
        if _is_abbreviation(match.group(), text, end):
            abbreviation_ends.add(end)
            following = _NEXT_WORD.match(text, end) or _NEXT_NUMBER.match(text, end)
            if following:
                end = following.end()
        safe[start + 1:end] = b"\x00" * (end - start - 1)

    openers, closers = _bracket_roles(text)
    for i in openers:
        end = i + 1
        safe[end] = 0
        while end < len(text) and text[end].isspace():
            end += 1
            safe[end] = 0
    for i in closers:
        safe[i] = 0
        while i and text[i - 1].isspace():
            i -= 1
            safe[i] = 0

    kinds = {}
    i = 0
    while i < len(text):
        char = text[i]
        if char in _INLINE and text[i + 1:i + 2].isascii() and text[i + 1:i + 2].isalnum():
            if i and not text[i - 1].isspace():
                safe[i] = 0
            safe[i + 1] = 0
            i += 1
        elif char in _PUNCTUATION:
            end = i + 1
            priority = 0 if char in _SENTENCE else 1
            while end < len(text):
                if text[end] in _TRAILING_PUNCTUATION or end in closers:
                    if text[end] in _SENTENCE:
                        priority = 0
                    end += 1
                elif text[end].isspace() and text[end] != "\n":
                    following = end
                    while following < len(text) and text[following].isspace() and text[following] != "\n":
                        following += 1
                    if following not in closers:
                        break
                    end = following
                else:
                    break
            if i and not text[i - 1].isspace() and char != "\n" and i not in protected_starts:
                safe[i] = 0
            safe[i + 1:end] = b"\x00" * (end - i - 1)
            if safe[end] and end not in abbreviation_ends:
                kinds[end] = priority
            i = end
        elif char.isspace():
            end = i + 1
            while end < len(text) and text[end].isspace() and text[end] != "\n":
                end += 1
            if safe[end] and i not in abbreviation_ends:
                kinds[end] = kinds.get(i, 2)
            i = end
        else:
            i += 1
    kinds = {pos: kind for pos, kind in kinds.items() if safe[pos]}
    return safe, sorted(kinds), kinds


def _chinese_word_offsets(text: str) -> list[int]:
    if not _HAN.search(text):
        return []
    try:
        import jieba
    except ImportError:
        return []
    offsets = []
    for match in _HAN.finditer(text):
        offsets.append(match.start())
        offsets.extend(match.start() + end for _, _, end in jieba.tokenize(match.group(), HMM=False))
    return offsets


def _counts_as_character(char: str) -> bool:
    if char.isalnum():
        return True
    return not (char.isspace() or char in string.punctuation or unicodedata.category(char).startswith("P"))


def _length_offsets(text: str) -> list[int]:
    """Count one unit per English word, or per spoken character elsewhere."""
    offsets = [0]
    for part in _LENGTH_PARTS.finditer(text):
        if part.lastgroup == "word":
            offsets.extend([offsets[-1] + 1] * (part.end() - part.start()))
        else:
            for char in part.group():
                offsets.append(offsets[-1] + _counts_as_character(char))
    return offsets


def _joins(left: str, right: str) -> bool:
    return ((left.isdigit() and right.isdigit())
            or (left.isascii() and right.isascii() and left.isalnum() and right.isalnum()))


def split_text_segments(text: str, max_chars: int = 75, *, language: str = "zh") -> list[TextSegment]:
    base = len(text) - len(text.lstrip())
    text = text.strip()
    if not text:
        return []
    lengths = _length_offsets(text) if 0 < max_chars < len(text) else None
    if lengths is None or lengths[-1] <= max_chars:
        return [TextSegment(text, base, base + len(text), "end")]

    safe, offsets, kinds = _boundaries(text)
    word_offsets = None
    chunks = []
    start, size = 0, len(text)
    total = lengths[-1]
    half = max(1, max_chars // 2)
    min_tail = max(1, max_chars // 4)

    def settles(pos: int) -> bool:
        if total - lengths[pos] <= max_chars:
            return True
        low = bisect_left(lengths, lengths[pos] + half)
        high = bisect_right(lengths, lengths[pos] + max_chars) - 1
        index = bisect_left(offsets, low)
        return index < len(offsets) and offsets[index] <= high

    while total - lengths[start] > max_chars:
        start_length = lengths[start]
        limit = bisect_right(lengths, start_length + max_chars) - 1
        left = bisect_right(offsets, start)
        right = bisect_right(offsets, limit)
        natural = min(
            offsets[left:right],
            key=lambda pos: (0 < total - lengths[pos] < min_tail,
                             lengths[pos] - start_length < half, kinds[pos], -pos),
            default=0,
        )
        if natural and (kinds[natural] == 0 or lengths[natural] - start_length >= half
                        or settles(natural)):
            end, kind = natural, _KIND_NAMES[kinds[natural]]
        else:
            target = start_length + max_chars
            if total - lengths[limit] < min_tail:
                target = (start_length + total + 1) // 2
            preferred = min(limit, bisect_right(lengths, target) - 1)
            if word_offsets is None:
                word_offsets = (_chinese_word_offsets(text)
                                if str(language or "").lower() in _CHINESE_LANGUAGES else [])
            left = bisect_right(word_offsets, start)
            right = bisect_right(word_offsets, limit)
            candidates = [pos for pos in word_offsets[left:right] if safe[pos]]
            kind = "word"
            if not candidates and natural:
                candidates, kind = [natural], _KIND_NAMES[kinds[natural]]
            if not candidates:
                kind = "hard"
                candidates = [pos for pos in range(start + 1, limit + 1) if safe[pos]]
                if not candidates:
                    candidates = [pos for pos in range(start + 1, limit + 1)
                                  if not _joins(text[pos - 1], text[pos])]
            end = min(candidates, key=lambda pos: (abs(lengths[pos] - target), -pos), default=preferred)
        chunk = text[start:end].rstrip()
        if chunk:
            chunks.append(TextSegment(chunk, base + start, base + start + len(chunk), kind, kind == "hard"))
        start = end
        while start < size and text[start].isspace():
            start += 1
    if start < size:
        chunks.append(TextSegment(text[start:], base + start, base + size, "end"))
    return chunks


def split_text(text: str, max_chars: int = 75, *, language: str = "zh") -> list[str]:
    return [segment.text for segment in split_text_segments(text, max_chars, language=language)]
