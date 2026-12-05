from __future__ import annotations

import re
from collections.abc import Collection
from pathlib import Path
from typing import TYPE_CHECKING

from .language import DEFAULT_LANGUAGE_MODEL_PATH, LANGUAGE_MODES, language_mode, segment_text
from .schema import LanguageSegment, TextAlignment, TokenizedSegment
from .segmentation import sentence_chunks
from .text import cleaned_text_to_sequence
from .text.cleaner import clean_text_with_bert

if TYPE_CHECKING:
    from .text.chinese import Pronunciations


class GptSovitsTokenizer:
    """GPT-SoVITS v2 phonemes and optional per-language text alignment.

    Explicit languages bypass detection in fast mode. Automatic modes always
    segment mixed text. Model inference belongs to the shared TextFrontend.
    """

    def __init__(
        self,
        *,
        language_model_path: str | Path = DEFAULT_LANGUAGE_MODEL_PATH,
        fast_mode: bool = False,
        pronunciations: Pronunciations | None = None,
    ) -> None:
        self.language_model_path = Path(language_model_path).expanduser().resolve()
        self.fast_mode = fast_mode
        self.pronunciations = pronunciations

    @staticmethod
    def available_languages() -> tuple[str, ...]:
        return tuple(LANGUAGE_MODES)

    def segment(
        self, text: str, language: str = "auto", *, exclude_languages: Collection[str] = ()
    ) -> list[LanguageSegment]:
        language = language_mode(language).removeprefix("all_")
        if language == "en" or (self.fast_mode and language not in {"auto", "auto_yue"}):
            return [LanguageSegment(language, text)]
        return segment_text(
            text,
            language,
            language_model_path=self.language_model_path,
            exclude_languages=exclude_languages,
        )

    def preprocess(
        self,
        text: str,
        *,
        language: str = "auto",
        exclude_languages: Collection[str] = (),
        split_method: str = "cut5",
        min_segment_length: int = 5,
        prepare_alignment: bool = False,
    ) -> list[TokenizedSegment]:
        language = language_mode(language)
        return [
            self.tokenize(
                piece,
                language=language,
                exclude_languages=exclude_languages,
                prepare_alignment=prepare_alignment,
            )
            for piece in sentence_chunks(text, language, split_method, min_segment_length)
        ]

    def tokenize(
        self,
        text: str,
        *,
        language: str = "auto",
        exclude_languages: Collection[str] = (),
        ensure_minimum_phones: bool = True,
        prepare_alignment: bool = False,
    ) -> TokenizedSegment:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        text = re.sub(r" {2,}", " ", text.strip())
        segments = self.segment(text, language, exclude_languages=exclude_languages)
        result = self._encode(segments, prepare_alignment)
        if ensure_minimum_phones and 0 < len(result.phones) < 6:
            segments = self.segment("." + text, language, exclude_languages=exclude_languages)
            return self._encode(segments, prepare_alignment)
        return result

    def _encode(self, segments: list[LanguageSegment], prepare_alignment: bool) -> TokenizedSegment:
        phones: list[str] = []
        normalized: list[str] = []
        languages: list[str] = []
        alignments: list[TextAlignment] = []
        pronunciations = self.pronunciations
        for segment in segments:
            if not segment.text.strip():
                continue
            cleaned = clean_text_with_bert(
                segment.text,
                segment.language,
                pronunciations=pronunciations,
                prepare_bert=prepare_alignment and segment.language in {"zh", "en", "ja"},
            )
            phones.extend(cleaned.phones)
            normalized.append(cleaned.normalized_text)
            languages.append(segment.language)
            if prepare_alignment:
                alignments.append(
                    TextAlignment(
                        segment.language,
                        len(cleaned.phones),
                        cleaned.bert_text,
                        cleaned.word2ph,
                    )
                )
        return TokenizedSegment(
            cleaned_text_to_sequence(phones), phones, "".join(normalized), languages, alignments
        )


__all__ = ["GptSovitsTokenizer"]
