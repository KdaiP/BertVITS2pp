from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import SYMBOL_TO_ID

if TYPE_CHECKING:
    from .chinese import Pronunciations


@dataclass(frozen=True, slots=True)
class CleanedText:
    phones: list[str]
    word2ph: list[int] | None
    normalized_text: str
    bert_text: str | None = None


def clean_text_with_bert(
    text: str,
    language: str,
    *,
    prepare_bert: bool = True,
    pronunciations: Pronunciations | None = None,
) -> CleanedText:
    """Normalize a single language span and optionally prepare its BERT units."""
    language = language.removeprefix("all_")
    bert_text = None
    counts = None

    if language == "zh":
        from . import chinese

        # GPT-SoVITS uses one pause type for all commas in a marked span.
        pause = None
        for marker, symbol in (("￥", "SP2"), ("^", "SP3")):
            if marker in text:
                text, pause = text.replace(marker, ","), symbol
                break
        normalized = chinese.text_normalize(text)
        phones, counts = chinese.g2p(normalized, pronunciations)
        if pause:
            phones = [pause if phone == "," else phone for phone in phones]
        bert_text = normalized
    elif language == "yue":
        from . import cantonese

        normalized = cantonese.text_normalize(text)
        phones, counts = cantonese.g2p(normalized)
        bert_text = normalized
    elif language == "en":
        from . import english

        normalized = english.text_normalize(text)
        phones, tokens, token_counts = english.g2p_with_tokens(normalized, include_alignment=prepare_bert)
        if len(phones) < 4:
            phones.insert(0, ",")
            if token_counts:
                token_counts[0] += 1
            elif prepare_bert:
                tokens, token_counts = [","], [1]
        if prepare_bert:
            bert_text = " ".join(tokens)
            counts = [0, *token_counts, 0]
    elif language == "ja":
        from . import japanese

        normalized = japanese.text_normalize(text)
        if prepare_bert:
            phones, bert_text, counts = japanese.g2p_with_alignment(normalized)
        else:
            phones = japanese.g2p(normalized)
    elif language == "ko":
        from . import korean

        normalized = korean.text_normalize(text)
        phones = korean.phones_from_normalized(normalized)
    else:
        raise ValueError(f"Unsupported language: {language!r}")

    phones = [phone if phone in SYMBOL_TO_ID else "UNK" for phone in phones]
    return CleanedText(
        phones, counts if prepare_bert else None, normalized, bert_text if prepare_bert else None
    )


def clean_text(text: str, language: str) -> tuple[list[str], list[int] | None, str]:
    """Return phones, per-unit counts and normalized text."""
    result = clean_text_with_bert(text, language)
    return result.phones, result.word2ph, result.normalized_text
