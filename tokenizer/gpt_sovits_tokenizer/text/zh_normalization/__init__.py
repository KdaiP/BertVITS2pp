# Copyright (c) 2020 PaddlePaddle Authors. All Rights Reserved.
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

from ..punctuation import PUNCTUATION_CLASS
from .text_normlization import TextNormalizer

_NORMALIZER = TextNormalizer()
_NON_CHINESE = re.compile(rf"[^\u4e00-\u9fff{PUNCTUATION_CLASS}]+")


def normalize_chinese(text: str, translations: dict[int, str]) -> str:
    """Apply shared number and character rules, then the language's punctuation."""
    return "".join(
        _NON_CHINESE.sub("", sentence.replace("...", "…").translate(translations))
        for sentence in _NORMALIZER.normalize(text)
    )


__all__ = ["TextNormalizer", "normalize_chinese"]
