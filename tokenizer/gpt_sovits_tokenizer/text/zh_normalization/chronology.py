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

from .num import num2str, verbalize_cardinal, verbalize_digit

_CLOCK = r"([01]?[0-9]|2[0-3]):([0-5][0-9])(?::([0-5][0-9]))?"
RE_TIME = re.compile(_CLOCK)
RE_TIME_RANGE = re.compile(rf"{_CLOCK}[~-]{_CLOCK}")


def _clock_words(hour: str, minute: str, second: str | None) -> str:
    result = num2str(hour) + "点"
    if minute == "30":
        result += "半"
    elif minute != "00":
        result += ("零" if minute.startswith("0") else "") + num2str(minute) + "分"
    if second and second != "00":
        result += ("零" if second.startswith("0") else "") + num2str(second) + "秒"
    return result


def replace_time(match: re.Match[str]) -> str:
    fields = match.groups()
    return "至".join(_clock_words(*fields[i : i + 3]) for i in range(0, len(fields), 3))


_MONTH = r"0?[1-9]|1[0-2]"
_DAY = r"0?[1-9]|[12][0-9]|3[01]"
RE_DATE = re.compile(rf"(\d{{4}}|\d{{2}})年(?:({_MONTH})月)?(?:({_DAY})([日号]))?")
RE_DATE2 = re.compile(r"(\d{4})([- /.])(0[1-9]|1[0-2])\2(0[1-9]|[12][0-9]|3[01])")


def replace_date(match: re.Match[str]) -> str:
    year, month, day, suffix = match.groups()
    result = verbalize_digit(year) + "年"
    if month:
        result += verbalize_cardinal(month) + "月"
    if day:
        result += verbalize_cardinal(day) + suffix
    return result


def replace_date2(match: re.Match[str]) -> str:
    year, _, month, day = match.groups()
    return f"{verbalize_digit(year)}年{verbalize_cardinal(month)}月{verbalize_cardinal(day)}日"
