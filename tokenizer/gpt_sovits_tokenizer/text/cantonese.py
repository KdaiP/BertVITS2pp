from functools import lru_cache

import ToJyutping

from .punctuation import CJK_PUNCTUATION
from .symbols import punctuation
from .zh_normalization import normalize_chinese

# Prefix order is part of the v2 pronunciation scheme.
_INITIALS = (
    "aa aai aak aap aat aau ai au ap at ak a p b e ts t dz d kw k gw g f h l m "
    "ng n s y w c z j ong on ou oi ok o uk ung sp spl spn sil"
).split()
_TRANSLATIONS = str.maketrans({**CJK_PUNCTUATION, "$": ".", "—": "-", "～": "-", "~": "-"})


def text_normalize(text: str) -> str:
    return normalize_chinese(text, _TRANSLATIONS)


@lru_cache(maxsize=4096)
def _syllable_phones(syllable: str) -> tuple[str, ...]:
    stem, tone = syllable[:-1], syllable[-1]
    for initial in _INITIALS:
        if stem.startswith(initial):
            final = stem[len(initial) :] or initial[-1]
            return f"Y{initial}", f"Y{final}{tone}"
    return ("UNK",)


def g2p(text: str) -> tuple[list[str], list[int]]:
    phones = []
    counts = []
    # ToJyutping returns one entry per character. A character such as 兙 has
    # two spoken syllables, both of which belong to the same alignment unit.
    for char, reading in ToJyutping.get_jyutping_list(text):
        start = len(phones)
        if reading:
            for syllable in reading.split():
                phones.extend(_syllable_phones(syllable))
        else:
            phones.append(char if char in punctuation else "UNK")
        counts.append(len(phones) - start)
    return phones, counts
