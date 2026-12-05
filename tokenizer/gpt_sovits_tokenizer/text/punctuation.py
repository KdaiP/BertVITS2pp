import re

from .symbols import punctuation

CJK_PUNCTUATION = {
    "：": ",",
    "；": ",",
    "，": ",",
    "。": ".",
    "！": "!",
    "？": "?",
    "\n": ".",
    "·": ",",
    "、": ",",
}
PUNCTUATION_CLASS = re.escape("".join(punctuation))
_PUNCTUATION_RUN = re.compile(rf"([{PUNCTUATION_CLASS}])[{PUNCTUATION_CLASS}]+")


def collapse_punctuation(text: str) -> str:
    return _PUNCTUATION_RUN.sub(r"\1", text)
