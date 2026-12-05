from __future__ import annotations

import logging
import re
from functools import lru_cache

import jieba
import jieba.posseg as psg
from pypinyin import Style, lazy_pinyin

from ..resource_paths import PINYIN_MAP_PATH
from .punctuation import CJK_PUNCTUATION, PUNCTUATION_CLASS, collapse_punctuation
from .symbols import punctuation
from .tone_sandhi import ToneSandhi, finals_tone3
from .zh_normalization import normalize_chinese

jieba.setLogLevel(logging.CRITICAL)

_PINYIN_TO_SYMBOL = {
    pinyin: (initial, final)
    for pinyin, initial, final in map(str.split, PINYIN_MAP_PATH.read_text(encoding="utf-8").splitlines())
}
_SHORT_FINALS = {"uei": "ui", "iou": "iu", "uen": "un"}
_ZERO_INITIAL = {"ing": "ying", "i": "yi", "in": "yin", "u": "wu"}
_GLIDES = {"v": "yu", "i": "y", "u": "w"}
_TONE_MODIFIER = ToneSandhi()
_SENTENCE_PATTERN = re.compile(rf"(?<=[{PUNCTUATION_CLASS}])\s*")
_TRANSLATIONS = str.maketrans(
    {
        **CJK_PUNCTUATION,
        "嗯": "恩",
        "呣": "母",
        "$": ".",
        "/": ",",
        "—": "-",
        "~": "…",
        "～": "…",
    }
)

_MUST_ERHUA = {"小院儿", "胡同儿", "范儿", "老汉儿", "撒欢儿", "寻老礼儿", "妥妥儿", "媳妇儿"}
_NOT_ERHUA = {
    "虐儿",
    "为儿",
    "护儿",
    "瞒儿",
    "救儿",
    "替儿",
    "有儿",
    "一儿",
    "我儿",
    "俺儿",
    "妻儿",
    "拐儿",
    "聋儿",
    "乞儿",
    "患儿",
    "幼儿",
    "孤儿",
    "婴儿",
    "婴幼儿",
    "连体儿",
    "脑瘫儿",
    "流浪儿",
    "体弱儿",
    "混血儿",
    "蜜雪儿",
    "舫儿",
    "祖儿",
    "美儿",
    "应采儿",
    "可儿",
    "侄儿",
    "孙儿",
    "侄孙儿",
    "女儿",
    "男儿",
    "红孩儿",
    "花儿",
    "虫儿",
    "马儿",
    "鸟儿",
    "猪儿",
    "猫儿",
    "狗儿",
    "少儿",
}


def text_normalize(text: str) -> str:
    return collapse_punctuation(normalize_chinese(text, _TRANSLATIONS))


def _apply_erhua(word: str, pos: str, finals: list[str]) -> None:
    if not word.endswith("儿"):
        return
    if finals[-1] == "er1":
        finals[-1] = "er2"
    if word not in _MUST_ERHUA and (word in _NOT_ERHUA or pos in {"a", "j", "nr"}):
        return
    if len(word) > 1 and word[-2:] not in _NOT_ERHUA and finals[-1] in {"er2", "er5"}:
        finals[-1] = "er" + finals[-2][-1]


def _pinyin_to_phones(initial: str, final: str) -> tuple[str, ...]:
    if initial == final:
        return (initial,) if initial in punctuation else ("UNK",)
    if not final or final[-1] not in "12345":
        return ("UNK",)

    stem, tone = final[:-1], final[-1]
    if initial:
        pinyin = initial + _SHORT_FINALS.get(stem, stem)
    else:
        pinyin = _ZERO_INITIAL.get(stem, stem)
        if pinyin and pinyin not in _PINYIN_TO_SYMBOL:
            pinyin = _GLIDES.get(pinyin[0], pinyin[0]) + pinyin[1:]
    mapped = _PINYIN_TO_SYMBOL.get(pinyin)
    if mapped is None:
        return ("UNK",)
    consonant, vowel = mapped
    return consonant, vowel + tone


@lru_cache(maxsize=4096)
def _word_phones(word: str, pos: str) -> tuple[tuple[str, ...], tuple[int, ...]]:
    if word in punctuation:
        return (word,), (1,)
    initials = lazy_pinyin(word, neutral_tone_with_five=True, style=Style.INITIALS, errors=list)
    finals = list(finals_tone3(word))
    # Sandhi and erhua require aligned, tone-bearing syllables. Leave unknown
    # syllables to _pinyin_to_phones so they keep their place in the alignment.
    if len(finals) == len(word) and all(final.endswith(("1", "2", "3", "4", "5")) for final in finals):
        finals = _TONE_MODIFIER.modified_tone(word, pos, finals)
        _apply_erhua(word, pos, finals)
    phones = []
    counts = []
    for initial, final in zip(initials, finals):
        char_phones = _pinyin_to_phones(initial, final)
        phones.extend(char_phones)
        counts.append(len(char_phones))
    return tuple(phones), tuple(counts)


@lru_cache(maxsize=1024)
def _segment_words(clause: str) -> tuple[tuple[str, str], ...]:
    """Reuse Jieba POS analysis and sandhi boundaries across repeated clauses."""
    return tuple(_TONE_MODIFIER.pre_merge_for_modify(list(psg.cut(clause))))


def _default_g2p(text: str) -> tuple[list[str], list[int]]:
    """Convert normalized Mandarin text to GPT-SoVITS v2 phonemes.

    The upstream v2 frontend defaults to a 588 MB G2PW ONNX model.  This
    portable variant uses pypinyin plus GPT-SoVITS tone-sandhi rules instead,
    avoiding a second BERT tokenizer/model and preserving the v2 symbol IDs.
    """

    phones: list[str] = []
    word2ph: list[int] = []

    for segment in _SENTENCE_PATTERN.split(text):
        if not segment.strip():
            continue
        for word, pos in _segment_words(segment):
            if pos == "eng":
                continue
            word_phones, counts = _word_phones(word, pos)
            phones.extend(word_phones)
            word2ph.extend(counts)

    return phones, word2ph


class Pronunciations:
    """Longest phrase wins. Entries apply to normalized Mandarin characters."""

    def __init__(self, entries):
        self.phones = {}
        for entry in entries:
            word, syllables = entry["word"], entry["pinyin"]
            if isinstance(syllables, str):
                syllables = syllables.split()
            if not word or len(word) != len(syllables):
                raise ValueError(f"Expected one pinyin syllable per character in {word!r}")
            phones = []
            for syllable in syllables:
                stem, tone = syllable[:-1].replace("ü", "v"), syllable[-1:]
                if stem not in _PINYIN_TO_SYMBOL or tone not in ("1", "2", "3", "4", "5"):
                    raise ValueError(f"Unknown numbered pinyin {syllable!r} in {word!r}")
                initial, final = _PINYIN_TO_SYMBOL[stem]
                phones.extend([initial, final + tone])
            self.phones[word] = phones
        words = sorted(self.phones, key=len, reverse=True)
        self.pattern = re.compile("|".join(map(re.escape, words))) if words else None


def g2p(text: str, pronunciations: Pronunciations | None = None) -> tuple[list[str], list[int]]:
    if pronunciations is None or pronunciations.pattern is None:
        return _default_g2p(text)
    phones, counts = [], []
    start = 0
    for match in pronunciations.pattern.finditer(text):
        prefix, alignment = _default_g2p(text[start : match.start()])
        word = match.group()
        phones.extend(prefix)
        counts.extend(alignment)
        phones.extend(pronunciations.phones[word])
        counts.extend([2] * len(word))
        start = match.end()
    suffix, alignment = _default_g2p(text[start:])
    phones.extend(suffix)
    counts.extend(alignment)
    return phones, counts
