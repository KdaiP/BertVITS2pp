"""Global polyphone dictionary: validation, pypinyin defaults, before/after comparison, hot reload."""

from __future__ import annotations

import re
from functools import lru_cache

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .context import ctx, read_jsonl, write_jsonl

router = APIRouter(prefix="/api/dictionary")


@lru_cache(maxsize=1)
def _tables():
    from tokenizer.gpt_sovits_tokenizer.text.chinese import _PINYIN_TO_SYMBOL

    reverse = {(initial, final): pinyin for pinyin, (initial, final) in _PINYIN_TO_SYMBOL.items()}
    return _PINYIN_TO_SYMBOL, reverse


def phones_to_pinyin(phones: list[str]) -> list[str]:
    _, reverse = _tables()
    out, index = [], 0
    while index < len(phones):
        if index + 1 < len(phones) and phones[index + 1][-1:].isdigit():
            key = (phones[index], phones[index + 1][:-1])
            if key in reverse:
                out.append(reverse[key] + phones[index + 1][-1])
                index += 2
                continue
        out.append(phones[index])
        index += 1
    return out


@lru_cache(maxsize=65536)  # larger than any realistic dictionary, so reloading the page never thrashes it
def _default_cached(word: str) -> tuple[str, ...]:
    from pypinyin import Style, lazy_pinyin
    from tokenizer.gpt_sovits_tokenizer.text.chinese import _default_g2p

    # What the synthesizer says without the dictionary (jieba + pypinyin + tone sandhi), when it aligns per character.
    try:
        phones, counts = _default_g2p(word)
        if len(counts) == len(word):
            out, index = [], 0
            for count in counts:
                out.append(" ".join(phones_to_pinyin(phones[index:index + count])))
                index += count
            return tuple(out)
    except Exception:  # noqa: BLE001 - fall back to plain pypinyin
        pass
    return tuple(lazy_pinyin(word, style=Style.TONE3, neutral_tone_with_five=True, errors=lambda chars: list(chars)))


def default_pinyin(word: str) -> list[str]:
    return list(_default_cached(word))


@lru_cache(maxsize=32768)
def _char_candidates(char: str) -> tuple[str, ...]:
    from pypinyin import Style, pinyin

    readings = pinyin(char, style=Style.TONE3, heteronym=True, neutral_tone_with_five=True, errors="ignore")
    return tuple(dict.fromkeys(r.replace("ü", "v") for r in (readings[0] if readings else [])))


def candidates(word: str) -> list[list[str]]:
    """All known readings per character (default reading first) for the per-character picker."""
    defaults = default_pinyin(word)
    out = []
    for index, char in enumerate(word):
        options = list(_char_candidates(char))
        default = defaults[index] if index < len(defaults) else None
        if default and default in options:
            options.remove(default)
        out.append([default, *options] if default and " " not in default else options)
    return out


_TONE_MARKS = re.compile(r"[āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜńňǹḿ]")
_SPLIT = re.compile(r"[\s,，、;；/|'’]+")  # apostrophes too: xī'ān
_RUN = re.compile(r"[a-zv]+[1-5]")
_MARKED = {mark: (base, tone) for base, marks in {"a": "āáǎà", "e": "ēéěè", "i": "īíǐì", "o": "ōóǒò", "u": "ūúǔù", "v": "ǖǘǚǜ"}.items()
           for tone, mark in enumerate(marks, 1)} | {"ń": ("n", 2), "ň": ("n", 3), "ǹ": ("n", 4), "ḿ": ("m", 2)}


def _split_marked(token: str) -> list[str] | None:
    """Split tone-marked pinyin written together ("chóngqìng", "shénme") into numbered syllables.

    Picks the segmentation into valid syllables with the fewest parts where each part carries at most one tone mark
    (unmarked parts are neutral tone 5). None when no such segmentation exists.
    """
    forward, _ = _tables()
    letters, tones = [], []
    for char in token:
        base, tone = _MARKED.get(char, ("v" if char == "ü" else char, None))
        letters.append(base)
        tones.append(tone)
    text = "".join(letters)
    best: list[list[str] | None] = [[]] + [None] * len(text)
    for start in range(len(text)):
        if best[start] is None:
            continue
        for end in range(start + 1, min(len(text), start + 6) + 1):  # longest syllables: zhuang, chuang, shuang
            marks = [t for t in tones[start:end] if t]
            if text[start:end] in forward and len(marks) <= 1:
                candidate = best[start] + [f"{text[start:end]}{marks[0] if marks else 5}"]
                if best[end] is None or len(candidate) < len(best[end]):
                    best[end] = candidate
    return best[-1]


def parse_pinyin(value: list[str] | str) -> list[str]:
    """Accept "chong2 qing4", "chong2qing4", "chóng qìng", "chóngqìng", "lü4"/"lu:4", full-width digits and separators."""
    from pypinyin.contrib.tone_convert import to_tone3

    tokens = value if isinstance(value, list) else _SPLIT.split(value)
    out = []
    for token in tokens:
        token = token.strip().lower().translate(str.maketrans("１２３４５", "12345")).replace("u:", "v")
        if not token:
            continue
        if _TONE_MARKS.search(token):
            split = _split_marked(token)
            if split:
                out.extend(split)
                continue
            token = to_tone3(token, neutral_tone_with_five=True)
        token = token.replace("ü", "v")
        runs = _RUN.findall(token)
        out.extend(runs if len(runs) > 1 and "".join(runs) == token else [token])
    return out


def validate(entry: dict) -> list[str]:
    forward, _ = _tables()
    errors = []
    word = str(entry.get("word", "")).strip()
    syllables = entry.get("pinyin", [])
    if isinstance(syllables, str):
        syllables = syllables.split()
    if not word:
        errors.append("empty")
    if len(syllables) != len(word):
        errors.append("count")
    for syllable in syllables:
        stem, tone = syllable[:-1].replace("ü", "v"), syllable[-1:]
        if tone not in {"1", "2", "3", "4", "5"}:
            errors.append(f"tone:{syllable}")
        elif stem not in forward:
            errors.append(f"spell:{syllable}")
    return errors


class Entry(BaseModel):
    word: str
    pinyin: list[str] | str


def _normalize(entry: Entry) -> dict:
    return dict(word=entry.word.strip(), pinyin=parse_pinyin(entry.pinyin))


def _describe(row: dict) -> dict:
    return dict(row, default=default_pinyin(row["word"]), candidates=candidates(row["word"]), errors=validate(row))


@router.get("/syllables")
def syllables():
    """Valid toneless pinyin spellings, so the editor can validate numbered pinyin without a round trip."""
    forward, _ = _tables()
    return sorted(forward)


@router.get("")
def get_dictionary():
    rows = read_jsonl(ctx.workspace.dictionary) if ctx.workspace.dictionary.is_file() else []
    return [_describe(dict(word=str(r.get("word", "")), pinyin=r.get("pinyin", []))) for r in rows]


@router.post("/check")
def check(entries: list[Entry]):
    """Normalized pinyin, default reading, per-character candidates and errors for draft entries."""
    return [_describe(_normalize(e)) for e in entries]


@router.put("")
def save(entries: list[Entry]):
    rows = [_normalize(e) for e in entries if e.word.strip()]
    seen, problems = set(), []
    for index, row in enumerate(rows):
        errors = validate(row)
        if row["word"] in seen:
            errors.append("duplicate")
        seen.add(row["word"])
        if errors:
            problems.append(dict(index=index, word=row["word"], errors=errors))
    if problems:
        raise HTTPException(400, dict(message="Invalid dictionary entries", problems=problems))
    from tokenizer.gpt_sovits_tokenizer.text.chinese import Pronunciations

    pronunciations = Pronunciations(rows) if rows else None  # built once, shared by every frontend
    write_jsonl(ctx.workspace.dictionary, rows)
    from .synth import reload_tokenizer_dictionary

    reload_tokenizer_dictionary(pronunciations)
    ctx.pool.reload_dictionary(pronunciations)
    return dict(count=len(rows))


class TestRequest(BaseModel):
    text: str
    entries: list[Entry] | None = None


@router.post("/test")
def test(request: TestRequest):
    """Pinyin per character without and with the dictionary (draft entries if given)."""
    from tokenizer.gpt_sovits_tokenizer.text.chinese import Pronunciations, g2p, text_normalize

    normalized = text_normalize(request.text)
    if request.entries is not None:
        rows = [row for row in (_normalize(e) for e in request.entries if e.word.strip()) if not validate(row)]
    else:
        rows = read_jsonl(ctx.workspace.dictionary) if ctx.workspace.dictionary.is_file() else []
    try:
        pronunciations = Pronunciations(rows) if rows else None
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    def run(pron):
        phones, counts = g2p(normalized, pron)
        units, index = [], 0
        for count in counts:
            units.append(phones_to_pinyin(phones[index:index + count]))
            index += count
        return [" ".join(u) for u in units]

    before, after = run(None), run(pronunciations)
    matches = []
    if pronunciations is not None and pronunciations.pattern is not None:
        matches = [dict(start=m.start(), end=m.end(), word=m.group()) for m in pronunciations.pattern.finditer(normalized)]
    return dict(normalized=normalized, chars=list(normalized), before=before, after=after, matches=matches)
