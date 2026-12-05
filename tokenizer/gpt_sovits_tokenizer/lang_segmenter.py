"""Offline language detection and GPT-SoVITS mixed-script rules."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from functools import cache, lru_cache
from itertools import groupby
from operator import attrgetter
from pathlib import Path
from threading import Lock

from .language_model import default_model_path
from .resource_paths import DEFAULT_LANGUAGE_MODEL_PATH
from .schema import LanguageSegment

_default_model_path = DEFAULT_LANGUAGE_MODEL_PATH
_detector_lock = Lock()

_ASCII_SENTENCE = re.compile(r"""(?=.*[A-Za-z])[A-Za-z .,!?'"-]+""")
_FULL_EN_RE = re.compile(r"^(?=.*[A-Za-z])[\s\u0020-\u007E\u2000-\u206F\u3000-\u303F\uFF00-\uFFEF]+$")
_HAN = (
    r"\u3400-\u4DB5\u4E00-\u9FFF"
    r"\U00020000-\U0002A6DD\U0002A700-\U0002EE5D"
    r"\U00030000-\U0003134A\U00031350-\U000323AF"
)
_KANA = r"\u3041-\u3096\u3099\u309A\u30A1-\u30FA\u30FC"
_HANGUL = r"\u1100-\u11FF\u3130-\u318F\uAC00-\uD7AF"
_SCRIPT_SUFFIX = "0-9、-〜。！？.!?… "
_HAN_RE = re.compile(f"[{_HAN}]")
_CJK_CONTENT = re.compile(f"[{_HAN}{_SCRIPT_SUFFIX}/]")
_JA_RE = re.compile(f"[{_KANA}][{_KANA}{_SCRIPT_SUFFIX}]*")
_KO_RE = re.compile(f"[{_HANGUL}][{_HANGUL}{_SCRIPT_SUFFIX}]*")
_PAUSES = ",.!?，。！？"


def _resolve_model_path(path: Path) -> Path:
    return default_model_path() if path == DEFAULT_LANGUAGE_MODEL_PATH else path


@lru_cache(maxsize=2)
def _offline_detector(path: Path):
    from fast_langdetect import LangDetectConfig, LangDetector

    return LangDetector(LangDetectConfig(custom_model_path=str(path), model="full", max_input_length=None))


def configure_language_detector(model_path: str | Path = DEFAULT_LANGUAGE_MODEL_PATH) -> Path:
    """Select the process default for legacy LangSegmenter and fast_langdetect callers."""
    from fast_langdetect import infer

    global _default_model_path
    path = Path(model_path).expanduser().resolve()
    with _detector_lock:
        path = _resolve_model_path(path)
        infer._default_detector = _offline_detector(path)
        _default_model_path = path
    return path


def _split_script(
    segment: LanguageSegment, language: str, pattern: re.Pattern[str]
) -> Iterator[LanguageSegment]:
    if segment.language == language:
        yield segment
        return
    start = 0
    for match in pattern.finditer(segment.text):
        if start < match.start():
            yield LanguageSegment(segment.language, segment.text[start : match.start()])
        yield LanguageSegment(language, match.group())
        start = match.end()
    if start < len(segment.text):
        yield LanguageSegment(segment.language, segment.text[start:])


def _mixed_script_parts(segment: LanguageSegment) -> Iterator[LanguageSegment]:
    parts = [
        part for span in _split_script(segment, "ja", _JA_RE) for part in _split_script(span, "ko", _KO_RE)
    ]
    # The detector decides single-script spans. Only split embedded kana or hangul.
    if len(parts) <= 1:
        parts = [segment]
    for part in parts:
        if part.language == "x" and _CJK_CONTENT.search(part.text):
            yield LanguageSegment("zh", part.text)
        else:
            yield part


def _merge_neighbors(segments: Iterable[LanguageSegment]) -> Iterator[LanguageSegment]:
    for language, group in groupby(segments, key=attrgetter("language")):
        yield LanguageSegment(language, "".join(part.text for part in group))


def _digit_language(text: str, previous: LanguageSegment | None, following: LanguageSegment | None) -> str:
    if previous is None:
        return following.language if following else "zh"
    if following is None or previous.language == following.language:
        return previous.language
    if previous.text[-1] in _PAUSES:
        return following.language
    if following.text[0] in _PAUSES or text.endswith(("。", ".")):
        return previous.language
    return previous.language if len(previous.text) >= len(following.text) else following.language


def _resolve_digits(segments: list[LanguageSegment]) -> list[LanguageSegment]:
    resolved = []
    for i, part in enumerate(segments):
        previous = resolved[-1] if resolved else None
        language = part.language
        if language == "digit":
            following = segments[i + 1] if i + 1 < len(segments) else None
            language = _digit_language(part.text, previous, following)
        if previous and previous.language == language:
            resolved[-1] = LanguageSegment(language, previous.text + part.text)
        else:
            resolved.append(LanguageSegment(language, part.text))
    return resolved


def _classify_spans(spans, default_language: str) -> Iterator[LanguageSegment]:
    for span in spans:
        if span.lang == "digit":
            yield LanguageSegment(default_language or "digit", span.text)
        elif _FULL_EN_RE.match(span.text):
            yield LanguageSegment("en", span.text)
        elif default_language:
            yield LanguageSegment(default_language, span.text)
        elif span.lang in {"punctuation", "newline"}:
            yield LanguageSegment("x", span.text)
        else:
            yield from _mixed_script_parts(LanguageSegment(span.lang, span.text))


class LangSegmenter:
    DEFAULT_LANG_MAP = {
        "zh": "zh",
        "yue": "zh",
        "wuu": "zh",
        "zh-cn": "zh",
        "zh-tw": "x",
        "ko": "ko",
        "ja": "ja",
        "en": "en",
    }

    @staticmethod
    def set_model_path(model_path: str | Path) -> None:
        configure_language_detector(model_path)

    @classmethod
    @cache
    def _splitter(cls):
        from split_lang import LangSplitter

        return LangSplitter(lang_map=cls.DEFAULT_LANG_MAP, merge_across_digit=False, debug=False)

    @classmethod
    def _detect_allowed(cls, text: str, candidates: tuple[str, ...], detector) -> str:
        if _HAN_RE.search(text):
            candidates = tuple(lang for lang in candidates if lang in {"zh", "ja"}) or candidates
        if len(candidates) > 1:
            for prediction in detector.detect(text, model="full", k=-1):
                language = cls.DEFAULT_LANG_MAP.get(prediction["lang"])
                if language in candidates:
                    return language
        return candidates[0]

    @classmethod
    def segments(
        cls,
        text: str,
        default_lang: str = "",
        *,
        allowed_languages: tuple[str, ...] = (),
        model_path: Path | None = None,
    ) -> list[LanguageSegment]:
        text = text.strip()
        if not text:
            return []
        if len(allowed_languages) == 1:
            return [LanguageSegment(allowed_languages[0], text)]
        if (not allowed_languages or "en" in allowed_languages) and _ASCII_SENTENCE.fullmatch(text):
            return [LanguageSegment("en", text)]

        from fast_langdetect import infer

        # split-lang calls the process default internally. Keep model selection
        # and splitting atomic, then restore the caller's detector.
        with _detector_lock:
            detector = _offline_detector(_resolve_model_path(model_path or _default_model_path))
            previous = infer._default_detector
            infer._default_detector = detector
            try:
                spans = cls._splitter().split_by_lang(text=text)
            finally:
                infer._default_detector = previous
            segments = list(_merge_neighbors(_classify_spans(spans, default_lang)))
            if any(part.language == "digit" for part in segments):
                segments = _resolve_digits(segments)

            # An unknown span inherits the preceding language, or the following
            # one at the start of the text. Isolated punctuation defaults to zh.
            language = segments[1].language if len(segments) > 1 else "zh"
            resolved = []
            for part in segments:
                if part.language != "x":
                    language = part.language
                if allowed_languages and language not in allowed_languages:
                    language = cls._detect_allowed(part.text, allowed_languages, detector)
                resolved.append(LanguageSegment(language, part.text))
            return list(_merge_neighbors(resolved))

    @classmethod
    def get_texts(
        cls, text: str, default_lang: str = "", *, allowed_languages: tuple[str, ...] = ()
    ) -> list[dict[str, str]]:
        return [
            {"lang": part.language, "text": part.text}
            for part in cls.segments(text, default_lang, allowed_languages=allowed_languages)
        ]

    getTexts = get_texts
