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
"""
Rules to verbalize numbers into Chinese characters.
https://zh.wikipedia.org/wiki/中文数字#現代中文
"""

import re

DIGITS = dict(zip("0123456789", "零一二三四五六七八九"))
UNITS = {1: "十", 2: "百", 3: "千", 4: "万", 8: "亿"}

COM_QUANTIFIERS = (
    "(处|台|架|枚|趟|幅|平|方|堵|间|床|株|批|项|例|列|篇|栋|注|亩|封|艘|把|目|套|段|人|所|朵|匹|张|座|回|场|"
    "尾|条|个|首|阙|阵|网|炮|顶|丘|棵|只|支|袭|辆|挑|担|颗|壳|窠|曲|墙|群|腔|砣|座|客|贯|扎|捆|刀|令|打|手|"
    "罗|坡|山|岭|江|溪|钟|队|单|双|对|出|口|头|脚|板|跳|枝|件|贴|针|线|管|名|位|身|堂|课|本|页|家|户|层|丝|"
    "毫|厘|分|钱|两|斤|担|铢|石|钧|锱|忽|(千|毫|微)克|毫|厘|(公)分|分|寸|尺|丈|里|寻|常|铺|程|(千|分|厘|毫|"
    "微)米|米|撮|勺|合|升|斗|石|盘|碗|碟|叠|桶|笼|盆|盒|杯|钟|斛|锅|簋|篮|盘|桶|罐|瓶|壶|卮|盏|箩|箱|煲|啖|"
    "袋|钵|年|月|日|季|刻|时|周|天|秒|分|小时|旬|纪|岁|世|更|夜|春|夏|秋|冬|代|伏|辈|丸|泡|粒|颗|幢|堆|条|根|"
    "支|道|面|片|张|颗|块|元|(亿|千万|百万|万|千|百)|(亿|千万|百万|万|千|百|美|)元|(亿|千万|百万|万|千|百|十|"
    ")吨|(亿|千万|百万|万|千|百|)块|角|毛|分)"
)

_DECIMAL = r"\d+(?:\.\d+)?"
_NUMBER = rf"(?:-?{_DECIMAL}|\.\d+)"
_POWER = "⁰¹²³⁴⁵⁶⁷⁸⁹ˣʸⁿ"
_OPERAND = rf"(?:{_NUMBER}|[A-Za-z])[{_POWER}]*"
_UNIT = r"(?:%|°C|℃|度|摄氏度|cm[2²3³]?|db|ds|kg|km|m[2²³3lm]?|s)"

RE_FRAC = re.compile(r"(-?)(\d+)/(\d+)")
RE_PERCENTAGE = re.compile(rf"(-?)({_DECIMAL})%")
RE_INTEGER = re.compile(r"-(\d+)")
RE_DEFAULT_NUM = re.compile(r"\d{3,}")
RE_ASMD = re.compile(rf"({_OPERAND})([+×÷=-])({_OPERAND})")
RE_POWER = re.compile(rf"[{_POWER}]+")
RE_DECIMAL_NUM = re.compile(r"-?\d+\.\d+|\.\d+")
RE_POSITIVE_QUANTIFIERS = re.compile(r"(\d+)([多余几+])?" + COM_QUANTIFIERS)
RE_NUMBER = re.compile(_NUMBER)
RE_RANGE = re.compile(rf"(?<![\d+×÷=-])(-?{_DECIMAL})[-~](-?{_DECIMAL})(?![\d+×÷=-])")
RE_TO_RANGE = re.compile(rf"{_NUMBER}{_UNIT}~{_NUMBER}{_UNIT}")
RE_VERSION_NUM = re.compile(r"\d+(?:\.\d+){2,}")

_OPERATORS = {"+": "加", "-": "减", "×": "乘", "÷": "除", "=": "等于"}
_POWERS = str.maketrans(_POWER, "0123456789xyn")


def replace_frac(match: re.Match[str]) -> str:
    sign, numerator, denominator = match.groups()
    prefix = "负" if sign else ""
    return f"{prefix}{num2str(denominator)}分之{num2str(numerator)}"


def replace_percentage(match: re.Match[str]) -> str:
    sign, percent = match.groups()
    return ("负" if sign else "") + "百分之" + num2str(percent)


def replace_negative_num(match: re.Match[str]) -> str:
    return "负" + num2str(match[1])


def replace_default_num(match: re.Match[str]) -> str:
    return verbalize_digit(match[0], alt_one=True)


def replace_asmd(match: re.Match[str]) -> str:
    left, operator, right = match.groups()
    return left + _OPERATORS[operator] + right


def replace_power(match: re.Match[str]) -> str:
    return "的" + match[0].translate(_POWERS) + "次方"


def replace_positive_quantifier(match: re.Match[str]) -> str:
    number, modifier, unit = match.group(1, 2, 3)
    number = num2str(number)
    modifier = "多" if modifier == "+" else modifier or ""
    return ("两" if number == "二" else number) + modifier + unit


def replace_number(match: re.Match[str]) -> str:
    value = match[0]
    return "负" + num2str(value[1:]) if value.startswith("-") else num2str(value)


def replace_range(match: re.Match[str]) -> str:
    return "到".join(RE_NUMBER.sub(replace_number, value) for value in match.groups())


def replace_to_range(match: re.Match[str]) -> str:
    return match[0].replace("~", "至")


def replace_version_num(match: re.Match[str]) -> str:
    return "点".join(verbalize_digit(part) for part in match[0].split("."))


def _get_value(value: str) -> str:
    digits = value.lstrip("0")
    if not digits:
        return ""
    if len(digits) == 1:
        return ("零" if len(value) > 1 else "") + DIGITS[digits]
    power = next(power for power in reversed(UNITS) if power < len(digits))
    return _get_value(value[:-power]) + UNITS[power] + _get_value(value[-power:])


def verbalize_cardinal(value_string: str) -> str:
    if not value_string:
        return ""
    words = _get_value(value_string.lstrip("0")) or "零"
    return words[1:] if words.startswith("一十") else words


def verbalize_digit(value_string: str, alt_one: bool = False) -> str:
    words = "".join(DIGITS[digit] for digit in value_string)
    return words.replace("一", "幺") if alt_one else words


def num2str(value_string: str) -> str:
    if "." not in value_string:
        return verbalize_cardinal(value_string)
    integer, decimal = value_string.split(".")
    if not decimal:
        return verbalize_cardinal(integer)
    # A run of trailing decimal zeros is pronounced once.
    if decimal.endswith("0"):
        decimal = decimal.rstrip("0") + "0"
    return (verbalize_cardinal(integer) or "零") + "点" + verbalize_digit(decimal)


replace_vrsion_num = replace_version_num
