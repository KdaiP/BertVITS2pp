from __future__ import annotations

import re
from functools import cache

from jamo import h2j, j2hcj

from . import SYMBOL_TO_ID
from .nltk_data import use_bundled_nltk_data
from .punctuation import CJK_PUNCTUATION

_LATIN_TO_HANGUL = {
    "a": "에이",
    "b": "비",
    "c": "시",
    "d": "디",
    "e": "이",
    "f": "에프",
    "g": "지",
    "h": "에이치",
    "i": "아이",
    "j": "제이",
    "k": "케이",
    "l": "엘",
    "m": "엠",
    "n": "엔",
    "o": "오",
    "p": "피",
    "q": "큐",
    "r": "아르",
    "s": "에스",
    "t": "티",
    "u": "유",
    "v": "브이",
    "w": "더블유",
    "x": "엑스",
    "y": "와이",
    "z": "제트",
}
_JAMO_REPLACEMENTS = str.maketrans(
    {
        "ㅘ": "ㅗㅏ",
        "ㅙ": "ㅗㅐ",
        "ㅚ": "ㅗㅣ",
        "ㅝ": "ㅜㅓ",
        "ㅞ": "ㅜㅔ",
        "ㅟ": "ㅜㅣ",
        "ㅢ": "ㅡㅣ",
        "ㅑ": "ㅣㅏ",
        "ㅒ": "ㅣㅐ",
        "ㅕ": "ㅣㅓ",
        "ㅖ": "ㅣㅔ",
        "ㅛ": "ㅣㅗ",
        "ㅠ": "ㅣㅜ",
    }
)
_PUNCTUATION = {**CJK_PUNCTUATION, " ": "空"}


class _MecabAdapter:
    """Expose g2pk2's POS interface using the pip-bundled MeCab library/dictionary."""

    def __init__(self) -> None:
        import MeCab
        import mecab_ko_dic

        self._model = MeCab.Model(mecab_ko_dic.MECAB_ARGS)

    def pos(self, text: str) -> list[tuple[str, str]]:
        # Each tagger owns the nodes it returns and shares the model dictionary.
        tagger = self._model.createTagger()
        node = tagger.parseToNode(text)
        tokens: list[tuple[str, str]] = []
        while node is not None:
            if node.surface:
                tokens.append((node.surface, node.feature.split(",", 1)[0]))
            node = node.next
        return tokens


@cache
def _get_g2p():
    import nltk

    use_bundled_nltk_data()
    # g2pk2 otherwise tries to download cmudict on import.
    nltk.data.find("corpora/cmudict.zip")
    from g2pk2 import G2p

    class _OfflineG2p(G2p):
        def check_mecab(self):
            # Upstream tries to pip-install a different MeCab binding.
            pass

        def get_mecab(self):
            return _MecabAdapter()

    g2p = _OfflineG2p()
    # g2pk2 passes each pattern to re.sub on every utterance. Together its
    # rules exceed Python's regex cache, so keep the compiled table on the G2P.
    g2p.table = [(re.compile(pattern), replacement, rule_ids) for pattern, replacement, rule_ids in g2p.table]
    return g2p


def text_normalize(text: str) -> str:
    # Preserve line breaks as punctuation; normalize NBSP, tabs and other
    # horizontal whitespace so g2pk2 can align POS tags with the original text.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r"([!?.,…\-])\1+", r"\1", text)
    return text


def phones_from_normalized(text: str) -> list[str]:
    if not text.strip():
        return []
    text = "".join(_LATIN_TO_HANGUL.get(char.lower(), char) for char in text)
    pronounced = _get_g2p()(text)
    decomposed = j2hcj(h2j(pronounced)).translate(_JAMO_REPLACEMENTS)
    # GPT-SoVITS correction for 을/를 followed by a word starting with ㄹ.
    decomposed = re.sub(r"(ㅇㅡㄹ|ㄹㅡㄹ) ㄹ", r"\1 ㄴ", decomposed)
    decomposed = re.sub(r"([\u3131-\u3163])$", r"\1.", decomposed)
    return [_PUNCTUATION.get(char, char if char in SYMBOL_TO_ID else "停") for char in decomposed]


def g2p(text: str) -> list[str]:
    return phones_from_normalized(text_normalize(text))
