# by https://github.com/Cosmo-klara
"""English number verbalization and the extended standalone normalizer."""

import re
import unicodedata
from functools import cache, partial


@cache
def _inflect():
    import inflect

    return inflect.engine()


def expand_number(match: re.Match[str]) -> str:
    number = int(match[0])
    engine = _inflect()
    if 1000 < number < 3000:
        if number == 2000:
            return "two thousand"
        if 2000 < number < 2010:
            return "two thousand " + engine.number_to_words(number % 100)
        if number % 100 == 0:
            return engine.number_to_words(number // 100) + " hundred"
        return engine.number_to_words(number, andword="", zero="oh", group=2).replace(", ", " ")
    return engine.number_to_words(number, andword="")


measurement_map = {
    "m": ("meter", "meters"),
    "km": ("kilometer", "kilometers"),
    "km/h": ("kilometer per hour", "kilometers per hour"),
    "ft": ("feet", "feet"),
    "L": ("liter", "liters"),
    "tbsp": ("tablespoon", "tablespoons"),
    "tsp": ("teaspoon", "teaspoons"),
    "h": ("hour", "hours"),
    "min": ("minute", "minutes"),
    "s": ("second", "seconds"),
    "°C": ("degree celsius", "degrees celsius"),
    "°F": ("degree fahrenheit", "degrees fahrenheit"),
}
_OPERAND = r"(?:-?\d+(?:\.\d+)?|\.\d+|[a-zA-Z])[⁰¹²³⁴⁵⁶⁷⁸⁹ˣʸⁿ]*"
RE_ASMD = re.compile(rf"({_OPERAND})\s+([+×÷=-])\s+({_OPERAND})")
asmd_map = {"+": " plus ", "-": " minus ", "×": " times ", "÷": " divided by ", "=": " Equals "}
RE_INTEGER = re.compile(r"(?:^|\s+)-(\d+)")
_MEASUREMENT = re.compile(r"\b(\d+(?:\.\d+)?)(" + "|".join(measurement_map) + r")\b")
_AMOUNT = r"([0-9.,]*[0-9])"


def replace_asmd(match: re.Match[str]) -> str:
    left, operator, right = match.groups()
    return left + asmd_map[operator] + right


def replace_negative_num(match: re.Match[str]) -> str:
    return "negative " + match[1]


def _expand_time(match: re.Match[str]) -> str:
    hour, minute = map(int, match.groups())
    period = "a.m." if hour < 12 else "p.m."
    hour = hour - 12 if hour > 12 else hour
    minutes = _inflect().number_to_words(minute) if minute else "o'clock"
    return f"{_inflect().number_to_words(hour)} {minutes} {period}"


def _expand_measurement(match: re.Match[str]) -> str:
    value, unit = match.groups()
    singular = "." not in value and int(value) == 1
    return value + " " + measurement_map[unit][0 if singular else 1]


def _expand_currency(match: re.Match[str], major: tuple[str, str], minor: tuple[str, str]) -> str:
    amount = match[1]
    if amount.count(".") > 1:
        return f"{amount} {major[1]}"
    whole, _, fraction = amount.partition(".")
    parts = []
    for value, (singular, plural) in ((int(whole or 0), major), (int(fraction.ljust(2, "0")), minor)):
        if value:
            parts.append(f"{value} {singular if value == 1 else plural}")
    return " and ".join(parts) or f"zero {major[1]}"


def _expand_fraction(match: re.Match[str]) -> str:
    numerator, denominator = map(int, match.groups())
    words = _inflect().number_to_words(numerator)
    if denominator == 1:
        return words
    if denominator == 2:
        unit = "half" if numerator == 1 else "halves"
    else:
        unit = _inflect().ordinal(_inflect().number_to_words(denominator))
        if numerator > 1:
            unit += "s"
    return f"{words} {unit}"


_DOLLARS = partial(_expand_currency, major=("dollar", "dollars"), minor=("cent", "cents"))
_POUNDS = partial(_expand_currency, major=("pound", "pounds"), minor=("penny", "pence"))


def normalize(text: str) -> str:
    text = re.sub(r"\b([0-9]+)\. ", lambda m: _inflect().ordinal(m[1]) + ", ", text)
    while RE_ASMD.search(text):
        text = RE_ASMD.sub(replace_asmd, text)
    text = RE_INTEGER.sub(replace_negative_num, text)
    text = re.sub(r"[0-9][0-9,]+[0-9]", lambda m: m[0].replace(",", ""), text)
    text = re.sub(r"\b([01]?[0-9]|2[0-3]):([0-5][0-9])\b", _expand_time, text)
    text = _MEASUREMENT.sub(_expand_measurement, text)
    for sign, expand in (("£", _POUNDS), (r"\$", _DOLLARS)):
        text = re.sub(sign + _AMOUNT, expand, text)
        text = re.sub(_AMOUNT + sign, expand, text)
    text = re.sub(r"([0-9]+)\.(\s*[0-9]+)", lambda m: m[1] + " point " + " ".join(m[2]), text)
    text = re.sub(r"([0-9]+)/([0-9]+)", _expand_fraction, text)
    text = re.sub(r"[0-9]+(?:st|nd|rd|th)", lambda m: _inflect().number_to_words(m[0]), text)
    text = re.sub(r"[0-9]+", expand_number, text)

    text = "".join(char for char in unicodedata.normalize("NFD", text) if unicodedata.category(char) != "Mn")
    text = re.sub(r"[^ A-Za-z'.,?!\-]", "", text.replace("%", " percent"))
    text = re.sub(r"(?i)i\.e\.", "that is", text)
    text = re.sub(r"(?i)e\.g\.", "for example", text)
    return re.sub(r"(?<!^)(?<!\s)([A-Z])", r" \1", text)
