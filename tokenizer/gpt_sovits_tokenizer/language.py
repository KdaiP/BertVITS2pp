from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

from .lang_segmenter import DEFAULT_LANGUAGE_MODEL_PATH, LangSegmenter, configure_language_detector
from .language_model import local_model_path
from .schema import LanguageSegment

_AUTO_LANGUAGES = ("zh", "en", "ja", "ko")
LANGUAGE_CODES = {
    "zh": "zh",
    "yue": "yue",
    "ja": "ja",
    "ko": "ko",
    "en": "en",
    "chinese": "zh",
    "zh-cn": "zh",
    "english": "en",
    "japanese": "ja",
    "korean": "ko",
}
LANGUAGE_MODES = {
    **{mode: mode for mode in ("auto", "auto_yue", "all_zh", "all_yue", "all_ja", "all_ko")},
    **LANGUAGE_CODES,
    "mixed": "auto",
    "multilingual": "auto",
}


def language_mode(language: str) -> str:
    if not isinstance(language, str):
        raise ValueError("language must be a string")
    try:
        return LANGUAGE_MODES[language.strip().lower()]
    except KeyError:
        raise ValueError(f"Unsupported language {language!r}; choose from {tuple(LANGUAGE_MODES)}") from None


def _auto_candidates(exclude_languages: Collection[str], chinese: str) -> tuple[str, ...]:
    if isinstance(exclude_languages, str):
        exclude_languages = (exclude_languages,)
    try:
        excluded = {LANGUAGE_CODES[name.strip().lower()] for name in exclude_languages}
    except KeyError as error:
        raise ValueError(f"Unknown language to exclude: {error}") from error
    candidates = tuple(
        lang for lang in _AUTO_LANGUAGES if (chinese if lang == "zh" else lang) not in excluded
    )
    if not candidates:
        raise ValueError("Automatic detection needs at least one language")
    return candidates


def segment_text(
    text: str,
    default_language: str | None = None,
    *,
    language_model_path: str | Path = DEFAULT_LANGUAGE_MODEL_PATH,
    exclude_languages: Collection[str] = (),
) -> list[LanguageSegment]:
    """Segment mixed text, optionally excluding languages from automatic detection."""
    candidates = ()
    cantonese = default_language == "auto_yue"
    if default_language in {None, "auto", "auto_yue"}:
        if exclude_languages:
            candidates = _auto_candidates(exclude_languages, "yue" if cantonese else "zh")
        default_language = ""
    elif default_language not in LANGUAGE_CODES.values():
        raise ValueError(f"Unsupported default language: {default_language!r}")

    parts = LangSegmenter.segments(
        text,
        default_language,
        allowed_languages=candidates,
        model_path=Path(language_model_path).expanduser().absolute(),
    )
    if cantonese:
        return [LanguageSegment("yue", part.text) if part.language == "zh" else part for part in parts]
    return parts


class OfflineLanguageDetector:
    """Reuse a local FastText model to segment mixed text."""

    def __init__(self, model_path: str | Path = DEFAULT_LANGUAGE_MODEL_PATH) -> None:
        path = Path(model_path).expanduser().resolve()
        self.model_path = local_model_path() if path == DEFAULT_LANGUAGE_MODEL_PATH else path
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Offline fast-langdetect model not found: {self.model_path}")

    def segment(
        self, text: str, default_language: str | None = None, *, exclude_languages: Collection[str] = ()
    ) -> list[LanguageSegment]:
        return segment_text(
            text,
            default_language,
            language_model_path=self.model_path,
            exclude_languages=exclude_languages,
        )


__all__ = [
    "DEFAULT_LANGUAGE_MODEL_PATH",
    "LangSegmenter",
    "LanguageSegment",
    "OfflineLanguageDetector",
    "configure_language_detector",
    "segment_text",
]
