from __future__ import annotations

from .symbols import symbols

SYMBOL_TO_ID = {symbol: index for index, symbol in enumerate(symbols)}


def cleaned_text_to_sequence(phones: list[str]) -> list[int]:
    """Map GPT-SoVITS v2 phoneme symbols to their stable integer IDs."""

    unknown_id = SYMBOL_TO_ID["UNK"]
    return [SYMBOL_TO_ID.get(phone, unknown_id) for phone in phones]


__all__ = ["SYMBOL_TO_ID", "cleaned_text_to_sequence", "symbols"]

