from __future__ import annotations

import re
import unicodedata
import warnings
from functools import cache

import pyopenjtalk

from .punctuation import CJK_PUNCTUATION, collapse_punctuation

_JAPANESE_CHAR_CLASS = (
    r"A-Za-z\d\u3005\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff"
    r"\U00020000-\U000323af\uff21-\uff3a\uff41-\uff5a"
)
_JAPANESE_CHARACTERS = re.compile(f"[{_JAPANESE_CHAR_CLASS}]")
_TEXT_PARTS_RE = re.compile(f"([^{_JAPANESE_CHAR_CLASS}])")
_HALFWIDTH_KANA_RE = re.compile(r"[\uff66-\uff9f]+")
_KATAKANA_RE = re.compile(r"[ァ-ヺー]+")
_CURRENT_PHONE_RE = re.compile(r"\-(.*?)\+")
_A1_RE = re.compile(r"/A:([0-9\-]+)\+")
_A2_RE = re.compile(r"\+(\d+)\+")
_A3_RE = re.compile(r"\+(\d+)/")
_F1_RE = re.compile(r"/F:(\d+)_")
_QUESTION_RE = re.compile(r"!(\d+)_")
_REP_MAP = {**CJK_PUNCTUATION, "...": "…"}


def _replace_phone(phone: str) -> str:
    return _REP_MAP.get(phone, phone)


class JapanesePronunciationWarning(UserWarning):
    """A lexical span is represented by UNK because its reading is unknown."""


def _normalize_kana(text: str) -> str:
    # Compose dakuten before splitting; otherwise ｶﾞ is split into カ + a mark.
    text = _HALFWIDTH_KANA_RE.sub(lambda match: unicodedata.normalize("NFKC", match.group()), text)
    return unicodedata.normalize("NFC", text)


def text_normalize(text: str) -> str:
    text = _normalize_kana(text)
    # Treat Unicode spaces like ordinary spaces in both G2P and BERT alignment.
    # Otherwise NBSP becomes an UNK phone while BertNormalizer removes it.
    # Keep newlines: the existing punctuation mapping gives them a pause.
    text = "".join(
        "\n"
        if char == "\n"
        else " "
        if char.isspace()
        else ""
        if unicodedata.category(char) in {"Cc", "Cf"}
        else char
        for char in text
    )
    text = text.replace("％", "パーセント")
    return collapse_punctuation(text)


@cache
def _reading_dictionary():
    try:
        from sudachipy import dictionary

        return dictionary.Dictionary(dict="core")
    except ImportError as error:
        raise RuntimeError(
            "Japanese reading completion requires local SudachiPy and "
            "SudachiDict-core; install the tokenizer requirements"
        ) from error


def _missing_reading(item: dict) -> bool:
    # OpenJTalk turns unknown kanji (e.g. 蒔奈) into 読点/、 with zero morae.
    # make_label then silently emits a pause or nothing, never an UNK phone.
    return item["mora_size"] == 0 and any(char.isalnum() for char in item["string"])


def _lexical_gaps(parsed: list[dict]) -> list[str]:
    return [item["string"] for item in parsed if _missing_reading(item)]


def _warn_unresolved(text: str, parsed: list[dict], reason: str = "") -> list[dict]:
    surfaces = list(dict.fromkeys(_lexical_gaps(parsed)))
    warnings.warn(
        f"Unresolved Japanese pronunciation for {', '.join(surfaces)!r} in {text!r}; "
        f"using UNK for these characters" + (f" ({reason})" if reason else ""),
        JapanesePronunciationWarning,
        stacklevel=3,
    )
    return parsed


def _run_frontend(text: str) -> list[dict]:
    parsed = pyopenjtalk.run_frontend(text)
    gaps = _lexical_gaps(parsed)
    if not gaps:
        if not parsed and any(char.isalnum() for char in text):
            return _warn_unresolved(text, [{"string": text, "pron": "", "mora_size": 0}])
        return parsed

    # Pay for detailed source offsets and the second dictionary only on gaps.
    # Offsets refer to the input, not NJD strings (which normalize width/numbers).
    try:
        mapping = pyopenjtalk.g2p_mapping(text)
        # Sudachi tokenizers own mutable buffers. Each analysis gets its own
        # reader while sharing the dictionary.
        reader = _reading_dictionary().create()
    except (ValueError, RuntimeError) as error:
        return _warn_unresolved(text, parsed, str(error))
    gap_positions = {
        position
        for word in mapping
        if any(char.isalnum() for char in word["surface"])
        and ("unk" in word["phonemes"] or word["mora_count"] == 0)
        for position in range(*word["char_span"])
    }
    if not gap_positions:
        return _warn_unresolved(text, parsed, "no source offsets for the missing reading")

    from sudachipy import tokenizer

    best = parsed
    best_missing = sum(len(surface) for surface in gaps)
    for mode in (
        tokenizer.Tokenizer.SplitMode.C,
        tokenizer.Tokenizer.SplitMode.B,
        tokenizer.Tokenizer.SplitMode.A,
    ):
        replacements = []
        for token in reader.tokenize(text, mode):
            start, end = token.begin(), token.end()
            if gap_positions.isdisjoint(range(start, end)):
                continue
            reading = token.reading_form()
            # OOV and per-character guesses can misread fictional names. Only
            # accept dictionary entries, including a full name spanning a gap.
            if (
                token.is_oov()
                or token.part_of_speech()[0] in {"補助記号", "空白"}
                or not _KATAKANA_RE.fullmatch(reading)
            ):
                continue
            if text[start:end] != token.surface():
                continue
            replacements.append((start, end, reading))
        if not replacements:
            continue
        completed = text
        for start, end, reading in reversed(replacements):
            completed = completed[:start] + reading + completed[end:]
        result = pyopenjtalk.run_frontend(completed)
        if not result:
            continue
        missing = sum(map(len, _lexical_gaps(result)))
        if not missing:
            return result
        if missing < best_missing:
            best, best_missing = result, missing
    # Preserve any names that could be completed even when another stays OOV.
    return _warn_unresolved(text, best)


def _frontend_chunks(parsed: list[dict]):
    """Keep unknown spans in order instead of passing them to JPCommon as pauses."""
    known = []
    for item in parsed:
        if _missing_reading(item):
            if known:
                yield known
                known = []
            yield item["string"]
        else:
            known.append(item)
    if known:
        yield known


def _unknown_phones(surface: str) -> list[str]:
    return ["UNK" for char in surface if char.isalnum()]


def _text_parts(text: str) -> list[str]:
    return _TEXT_PARTS_RE.split(_normalize_kana(text).lower())


def _numeric_feature(regex: re.Pattern[str], text: str) -> int:
    match = regex.search(text)
    return -50 if match is None else int(match.group(1))


def _prosody_from_labels(labels: list[str], drop_unvoiced_vowels: bool = True) -> list[str]:
    phones: list[str] = []
    # Adjacent phones share the lookahead for the current mora position.
    a2_values = [_numeric_feature(_A2_RE, label) for label in labels]
    for index, label in enumerate(labels):
        current = _CURRENT_PHONE_RE.search(label)
        if current is None:
            continue
        phone = current.group(1)
        if drop_unvoiced_vowels and phone in "AEIOU":
            phone = phone.lower()
        if phone == "sil":
            if index == len(labels) - 1 and _numeric_feature(_QUESTION_RE, label) == 1:
                phones.append("?")
            continue
        if phone == "pau":
            phones.append("_")
            continue
        phones.append(phone)

        a2 = a2_values[index]
        next_a2 = a2_values[index + 1]
        if next_a2 == 1 and phone in "aeiouAEIOUNcl" and _numeric_feature(_A3_RE, label) == 1:
            # GPT-SoVITS v2 does not include the accent-phrase boundary "#"
            # in its symbol inventory; only rising/falling markers are kept.
            continue
        elif (
            next_a2 == a2 + 1
            and _numeric_feature(_A1_RE, label) == 0
            and a2 != _numeric_feature(_F1_RE, label)
        ):
            phones.append("]")
        elif a2 == 1 and next_a2 == 2:
            phones.append("[")
    return phones


def _analyzed_parts(text: str):
    for part in _text_parts(text):
        if not part or part == " ":
            continue
        if _JAPANESE_CHARACTERS.match(part):
            yield part, list(_frontend_chunks(_run_frontend(part)))
        else:
            yield part, None


def _chunk_phones(chunk: list[dict] | str, with_prosody: bool) -> list[str]:
    if isinstance(chunk, str):
        return _unknown_phones(chunk)
    labels = pyopenjtalk.make_label(chunk)
    if with_prosody:
        return _prosody_from_labels(labels)
    # The plain stream retains OpenJTalk's unvoiced vowels.
    current_phones = (_CURRENT_PHONE_RE.search(label) for label in labels)
    return [match[1] for match in current_phones if match and match[1] != "sil"]


def _g2p(text: str, with_prosody: bool, alignment_pieces: list[tuple[str, int]] | None = None) -> list[str]:
    phones = []
    for part, chunks in _analyzed_parts(text):
        if chunks is None:
            phones.append(_replace_phone(part))
        else:
            for chunk in chunks:
                phones.extend(_chunk_phones(chunk, with_prosody))
        if alignment_pieces is not None:
            alignment_pieces.extend(_part_alignment(part, chunks))
    return phones


def g2p(text: str, with_prosody: bool = True) -> list[str]:
    return _g2p(text, with_prosody)


def g2p_with_alignment(text: str) -> tuple[list[str], str, list[int]]:
    """Use each clause's completed readings for both phones and BERT text."""
    pieces = []
    phones = _g2p(text, with_prosody=True, alignment_pieces=pieces)
    bert_text, counts = _align_phones(text, phones, pieces)
    return phones, bert_text, counts


def _part_alignment(part: str, chunks):
    if chunks is None:
        yield _replace_phone(part), 1
        return
    for chunk in chunks:
        if isinstance(chunk, str):
            yield chunk, len(_unknown_phones(chunk))
            continue
        # Count phones in the same context as G2P, including numeric sandhi.
        for item in pyopenjtalk.make_phoneme_mapping(chunk):
            surface = _replace_phone(item["surface"])
            pronunciation = item["pron"].replace("’", "")
            bert_piece = "".join(_replace_phone(char) for char in pronunciation) or surface
            if bert_piece:
                yield bert_piece, len(item["phonemes"])


def bert_text_and_word2ph(text: str, phones: list[str]) -> tuple[str, list[int]]:
    """Build Bert-VITS2-style Japanese character alignment.

    Bert-VITS2 feeds katakana pronunciation to its character-level Japanese
    DeBERTa and distributes each lexical unit's phones over those characters.
    GPT-SoVITS additionally emits prosody markers, so those markers are attached
    to the nearest pronunciation character while preserving phone count.
    """

    pieces = []
    for part, chunks in _analyzed_parts(text):
        pieces.extend(_part_alignment(part, chunks))
    return _align_phones(text, phones, pieces)


def _align_phones(text: str, phones: list[str], pieces: list[tuple[str, int]]) -> tuple[str, list[int]]:
    bert_text = "".join(piece for piece, _ in pieces)
    if not bert_text:
        fallback = text or ","
        return fallback, [0, *_distribute_phone(len(phones), len(fallback)), 0]

    counts: list[int] = []
    for piece, piece_phone_count in pieces:
        counts.extend(_distribute_phone(piece_phone_count, len(piece)))

    # Each pitch mark extends the preceding base phone. The offsets then map
    # each character's base-phone count directly to its count with prosody.
    ends = [0]
    for phone in phones:
        if phone in {"[", "]"}:
            ends[-1] += 1
        else:
            ends.append(ends[-1] + 1)
    if ends[0] or sum(counts) != len(ends) - 1:
        counts = _distribute_phone(len(phones), len(bert_text))
    else:
        start = 0
        for i, count in enumerate(counts):
            counts[i] = ends[start + count] - ends[start]
            start += count
    return bert_text, [0, *counts, 0]


def _distribute_phone(phone_count: int, token_count: int) -> list[int]:
    quotient, remainder = divmod(phone_count, token_count)
    return [quotient + 1] * remainder + [quotient] * (token_count - remainder)
