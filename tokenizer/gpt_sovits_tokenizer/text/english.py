from __future__ import annotations

import json
import re
import unicodedata
from functools import cache, lru_cache
from threading import Lock

from nltk import pos_tag
from nltk.tokenize import TweetTokenizer

from ..resource_paths import ENGLISH_DICT_DIR
from . import SYMBOL_TO_ID
from .en_normalization.expend import expand_number
from .nltk_data import use_bundled_nltk_data
from .punctuation import PUNCTUATION_CLASS

use_bundled_nltk_data()

_CMU_DICT_PATH = ENGLISH_DICT_DIR / "cmudict.rep"
_CMU_DICT_FAST_PATH = ENGLISH_DICT_DIR / "cmudict-fast.rep"
_CMU_DICT_HOT_PATH = ENGLISH_DICT_DIR / "engdict-hot.rep"
_CACHE_PATH = ENGLISH_DICT_DIR / "engdict_cache.json"
_NAME_CACHE_PATH = ENGLISH_DICT_DIR / "namedict_cache.json"

_PUNCTUATION_RUN = re.compile(rf"([{PUNCTUATION_CLASS}\s])[{PUNCTUATION_CLASS}]+")
_TOKENIZE = TweetTokenizer().tokenize
_OOV_INIT_LOCK = Lock()

_PUNCTUATION_TABLE = str.maketrans(
    {
        "；": ",",
        ";": ",",
        "：": ",",
        ":": ",",
        "，": ",",
        '"': "'",
        "’": "'",
        "。": ".",
        "！": "!",
        "？": "?",
    }
)

_HOMOGRAPHS = {
    "read": (["R", "IY1", "D"], ["R", "EH1", "D"], "VBP"),
    "complex": (
        ["K", "AH0", "M", "P", "L", "EH1", "K", "S"],
        ["K", "AA1", "M", "P", "L", "EH0", "K", "S"],
        "JJ",
    ),
}


def _tokens_with_pos(text: str):
    tokens = _TOKENIZE(text)
    # Only homograph pronunciations use POS. Tag their whole sentence so the
    # tagger still sees the words on both sides.
    if any(token.lower() in _HOMOGRAPHS for token in tokens):
        return pos_tag(tokens)
    return ((token, "") for token in tokens)


@cache
def _word_segmenter():
    from wordsegment import Segmenter

    segmenter = Segmenter()
    segmenter.load()
    return segmenter


@lru_cache(maxsize=8192)
def _split_compound(word: str) -> tuple[str, ...]:
    with _OOV_INIT_LOCK:
        segmenter = _word_segmenter()
    return tuple(segmenter.segment(word))


def _read_dictionary() -> dict[str, list[list[str]]]:
    if _CACHE_PATH.exists():
        with _CACHE_PATH.open(encoding="utf-8") as file:
            dictionary = json.load(file)
    else:
        dictionary: dict[str, list[list[str]]] = {}
        with _CMU_DICT_PATH.open(encoding="utf-8", errors="ignore") as file:
            for line_index, line in enumerate(file, start=1):
                if line_index < 57 or "  " not in line:
                    continue
                word, phones = line.strip().split("  ", maxsplit=1)
                dictionary[word.lower()] = [phones.split()]
        with _CMU_DICT_FAST_PATH.open(encoding="utf-8", errors="ignore") as file:
            for line in file:
                fields = line.strip().split()
                if len(fields) > 1:
                    dictionary.setdefault(fields[0].lower(), [fields[1:]])

    with _CMU_DICT_HOT_PATH.open(encoding="utf-8") as file:
        for line in file:
            fields = line.strip().split()
            if len(fields) > 1:
                dictionary[fields[0].lower()] = [fields[1:]]
    return dictionary


def _read_name_dictionary() -> dict[str, list[list[str]]]:
    if not _NAME_CACHE_PATH.exists():
        return {}
    with _NAME_CACHE_PATH.open(encoding="utf-8") as file:
        return json.load(file)


class _OovPredictor:
    """Predict pronunciations with g2p_en's bundled model."""

    def __init__(self) -> None:
        from g2p_en import G2p

        self._model = G2p()

    @lru_cache(maxsize=8192)
    def predict(self, word: str) -> tuple[str, ...]:
        return tuple(self._model.predict(word.lower()))


class EnglishG2P:
    def __init__(self) -> None:
        self.dictionary = _read_dictionary()
        self.name_dictionary = _read_name_dictionary()
        self._oov: _OovPredictor | None = None
        for word in ("ae", "ai", "ar", "ios", "hud", "os"):
            self.dictionary.pop(word, None)

    @property
    def oov(self) -> _OovPredictor:
        with _OOV_INIT_LOCK:
            if self._oov is None:
                self._oov = _OovPredictor()
            return self._oov

    def _lookup_word(self, original: str) -> list[str]:
        word = original.lower()
        if len(word) > 1 and (entries := self.dictionary.get(word)):
            return entries[0].copy()
        if original.istitle() and (entries := self.name_dictionary.get(word)):
            return entries[0].copy()
        if len(word) <= 3:
            phones: list[str] = []
            for char in word:
                if char == "a":
                    phones.append("EY1")
                elif char.isalpha() and char in self.dictionary:
                    phones.extend(self.dictionary[char][0])
                elif not char.isalpha():
                    phones.append(char)
            return phones
        if match := re.fullmatch(r"([a-z]+)('s)", word):
            phones = self._lookup_word(match.group(1))
            if not phones:
                return []
            if phones[-1] in {"P", "T", "K", "F", "TH", "HH"}:
                phones.append("S")
            elif phones[-1] in {"S", "Z", "SH", "ZH", "CH", "JH"}:
                phones.extend(["AH0", "Z"])
            else:
                phones.append("Z")
            return phones

        components = _split_compound(word)
        if len(components) > 1:
            return [phone for component in components for phone in self._lookup_word(component)]
        return list(self.oov.predict(word))

    def __call__(self, text: str) -> list[str]:
        return [phone for token, pos in _tokens_with_pos(text) for phone in self.pronounce_token(token, pos)]

    def pronounce_token(self, original: str, pos: str) -> list[str]:
        word = original.lower()
        if re.search("[a-z]", word) is None:
            return [word]
        if len(word) == 1:
            return ["EY1"] if original == "A" else self._lookup_word(original)
        if word in _HOMOGRAPHS:
            first, second, first_pos = _HOMOGRAPHS[word]
            return list(first if pos.startswith(first_pos) else second)
        return self._lookup_word(original)


@cache
def _get_g2p() -> EnglishG2P:
    return EnglishG2P()


def text_normalize(text: str) -> str:
    text = text.translate(_PUNCTUATION_TABLE)
    if not text.isascii():
        text = unicodedata.normalize("NFD", text)
        text = "".join(char for char in text if unicodedata.category(char) != "Mn")
    text = re.sub(r"(?i)\bi\.e\.", "that is", text)
    text = re.sub(r"(?i)\be\.g\.", "for example", text)
    text = re.sub(r"\$([0-9]+(?:\.[0-9]+)?)", lambda m: m.group(1) + " dollars", text)
    text = re.sub(r"([0-9]+(?:\.[0-9]+)?)%", lambda m: m.group(1) + " percent", text)
    text = re.sub(
        r"([0-9]+)\.([0-9]+)",
        lambda m: m.group(1) + " point " + " ".join(m.group(2)),
        text,
    )
    text = re.sub(r"\b[0-9]+\b", expand_number, text)
    text = re.sub(r"(?<!^)(?<!\s)([A-Z])", r" \1", text)
    text = re.sub(r"[^ A-Za-z'.,?!\-]", "", text)
    text = _PUNCTUATION_RUN.sub(r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def _normalized_phones(phones: list[str]) -> list[str]:
    result: list[str] = []
    for phone in phones:
        if phone == "<unk>":
            result.append("UNK")
        elif phone == "'":
            result.append("-")
        elif phone in SYMBOL_TO_ID:
            result.append(phone)
    return result


def g2p(text: str) -> list[str]:
    phones, _, _ = g2p_with_tokens(text, include_alignment=False)
    return phones


def g2p_with_tokens(
    text: str,
    *,
    include_alignment: bool = True,
) -> tuple[list[str], list[str], list[int]]:
    """Return GPT-SoVITS phones plus per-token phone counts for English BERT."""

    tokens: list[str] = []
    phones: list[str] = []
    phone_counts: list[int] = []
    pronounce = _get_g2p().pronounce_token
    for token, pos in _tokens_with_pos(text):
        token_phones = _normalized_phones(pronounce(token, pos))
        phones.extend(token_phones)
        if include_alignment:
            tokens.append(token)
            phone_counts.append(len(token_phones))
    return phones, tokens, phone_counts
