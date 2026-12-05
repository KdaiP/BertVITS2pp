# Copyright (c) 2021 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import re
import unicodedata

from . import chronology, num, phonecode, quantifier
from .char_convert import traditional_to_simplified
from .constants import F2H_ASCII_LETTERS, F2H_DIGITS

_PLAIN_CHINESE = re.compile(r"[\u4e00-\u9fff，。！？、：；,.!?…]+")
_SENTENCE_MARK = re.compile(r"([：、，；。？！,;?!][”’]?)")
_FULL_TO_HALF = {**F2H_ASCII_LETTERS, **F2H_DIGITS, ord("　"): " "}
_NON_ASCII_DIGIT = re.compile(r"(?=[^0-9])\d")
_IGNORED = "—《》【】<>{}()（）#&@“”^_|\\"
_BEFORE_SPLIT = str.maketrans("", "", _IGNORED + " ")
_SPOKEN_SYMBOLS = str.maketrans(
    {
        **dict.fromkeys(_IGNORED, None),
        **dict(zip("①②③④⑤⑥⑦⑧⑨⑩", "一二三四五六七八九十")),
        "/": "每",
        "+": "加",
        "-": "减",
        "×": "乘",
        "÷": "除",
        "=": "等",
        "α": "阿尔法",
        "β": "贝塔",
        "γ": "伽玛",
        "Γ": "伽玛",
        "δ": "德尔塔",
        "Δ": "德尔塔",
        "ε": "艾普西龙",
        "ζ": "捷塔",
        "η": "依塔",
        "θ": "西塔",
        "Θ": "西塔",
        "ι": "艾欧塔",
        "κ": "喀帕",
        "λ": "拉姆达",
        "Λ": "拉姆达",
        "μ": "缪",
        "ν": "拗",
        "ξ": "克西",
        "Ξ": "克西",
        "ο": "欧米克伦",
        "π": "派",
        "Π": "派",
        "ρ": "肉",
        "ς": "西格玛",
        "Σ": "西格玛",
        "σ": "西格玛",
        "τ": "套",
        "υ": "宇普西龙",
        "φ": "服艾",
        "Φ": "服艾",
        "χ": "器",
        "ψ": "普赛",
        "Ψ": "普赛",
        "ω": "欧米伽",
        "Ω": "欧米伽",
    }
)

# Specific expressions must be consumed before the generic number rules.
_DATE_AND_UNIT_RULES = (
    (chronology.RE_DATE, chronology.replace_date),
    (chronology.RE_DATE2, chronology.replace_date2),
    (chronology.RE_TIME_RANGE, chronology.replace_time),
    (chronology.RE_TIME, chronology.replace_time),
    (num.RE_TO_RANGE, num.replace_to_range),
    (quantifier.RE_TEMPERATURE, quantifier.replace_temperature),
)
_NUMBER_RULES = (
    (num.RE_POWER, num.replace_power),
    (num.RE_FRAC, num.replace_frac),
    (num.RE_PERCENTAGE, num.replace_percentage),
    (phonecode.RE_MOBILE_PHONE, phonecode.replace_mobile),
    (phonecode.RE_TELEPHONE, phonecode.replace_phone),
    (phonecode.RE_NATIONAL_UNIFORM_NUMBER, phonecode.replace_phone),
    (num.RE_RANGE, num.replace_range),
    (num.RE_INTEGER, num.replace_negative_num),
    (num.RE_VERSION_NUM, num.replace_version_num),
    (num.RE_DECIMAL_NUM, num.replace_number),
    (num.RE_POSITIVE_QUANTIFIERS, num.replace_positive_quantifier),
    (num.RE_DEFAULT_NUM, num.replace_default_num),
    (num.RE_NUMBER, num.replace_number),
)


class TextNormalizer:
    def normalize_sentence(self, sentence: str) -> str:
        sentence = traditional_to_simplified(sentence)
        if _PLAIN_CHINESE.fullmatch(sentence):
            return sentence
        sentence = sentence.translate(_FULL_TO_HALF)
        sentence = _NON_ASCII_DIGIT.sub(lambda m: str(unicodedata.decimal(m[0])), sentence)

        for pattern, replace in _DATE_AND_UNIT_RULES:
            sentence = pattern.sub(replace, sentence)
        sentence = quantifier.replace_measure(sentence)
        # Adjacent arithmetic operations can share an operand.
        while num.RE_ASMD.search(sentence):
            sentence = num.RE_ASMD.sub(num.replace_asmd, sentence)
        for pattern, replace in _NUMBER_RULES:
            sentence = pattern.sub(replace, sentence)
        return sentence.translate(_SPOKEN_SYMBOLS)

    def normalize(self, text: str) -> list[str]:
        text = _SENTENCE_MARK.sub(r"\1\n", text.translate(_BEFORE_SPLIT)).strip()
        return [self.normalize_sentence(sentence.strip()) for sentence in re.split(r"\n+", text)]
