from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True, slots=True)
class LanguageSegment:
    language: str
    text: str


@dataclass(slots=True)
class TextAlignment:
    """Frontend alignment for one language segment, without model features."""

    language: str
    phone_count: int
    bert_text: str | None
    word2ph: list[int] | None


@dataclass(slots=True)
class TokenizedSegment:
    phones: list[int]
    phone_symbols: list[str]
    norm_text: str
    languages: list[str]
    alignments: list[TextAlignment] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


__all__ = ["LanguageSegment", "TextAlignment", "TokenizedSegment"]
