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
from functools import lru_cache

import jieba
from pypinyin import Style, lazy_pinyin


# These readings cannot all be recovered from pypinyin after word merging
# (e.g. 不 + 记得 -> 不记得). Keep this list explicit: 得 also occurs in
# lexical de2/dei3 words regardless of POS tags.
_NEUTRAL_DE_WORDS = {
    "记得",
    "觉得",
    "舍得",
    "值得",
    "懂得",
    "认得",
    "晓得",
    "变得",
    "见得",
    "未见得",
    "值不值得",
    "舍不得",
    "恨不得",
    "巴不得",
    "怪不得",
    "顾不得",
    "来不得",
    "使不得",
    "了不得",
    "少不得",
    "说不得",
    "由不得",
    "怨不得",
    "要不得",
    "免不得",
    "见不得",
    "乐得",
    "算不得",
    "吃不得",
    "听不得",
    "看不得",
    "动不得",
    "碰不得",
}
# The noun 引得 (an index), for example, must retain de2.
_NEUTRAL_DE_VERBS = {"引得", "捧得", "耐得"}
# Do not infer this from a "z"/"d" tag: 湿地, 木樨地 and 特地 can have
# such tags too. AA地 adverbs are handled separately below.
_NEUTRAL_DI_ADVERBS = {
    "不高兴地",
    "一个劲地",
    "恭敬地",
    "热切地",
    "轻快地",
    "悠闲地",
    "倔强地",
    "倾斜地",
    "含糊地",
    "嘲弄地",
    "嘲讽地",
    "妖娆地",
    "宽大地",
    "寂静地",
    "懒散地",
    "模糊地",
    "沉甸甸地",
    "活泼地",
    "温煦地",
    "狡猾地",
    "着重地",
    "稀疏地",
    "空洞地",
    "简短地",
    "规劝地",
    "诙谐地",
    "隐含地",
    "非凡地",
    "颤抖地",
    "雄赳赳地",
    "真地",
    "似地",
    "起劲地",
    "难过地",
}
_DE_PARTICLE_POS = {"的": {"u", "uj"}, "地": {"u", "uv"}, "得": {"u", "ud"}}


@lru_cache(maxsize=16384)
def finals_tone3(word: str) -> tuple[str, ...]:
    """Cache context-independent pinyin finals used throughout Mandarin G2P."""

    return tuple(
        lazy_pinyin(
            word,
            neutral_tone_with_five=True,
            style=Style.FINALS_TONE3,
            errors=list,
        )
    )


_NEUTRAL_WORDS = frozenset(
    """
麻烦 麻利 鸳鸯 高粱 骨头 骆驼 马虎 首饰 馒头 馄饨 风筝 难为 队伍 阔气 闺女
门道 锄头 铺盖 铃铛 铁匠 钥匙 里脊 里头 部分 那么 道士 造化 迷糊 连累 这么
这个 运气 过去 软和 转悠 踏实 跳蚤 跟头 趔趄 财主 豆腐 讲究 记性 记号 认识
规矩 见识 裁缝 补丁 衣裳 衣服 衙门 街坊 行李 行当 蛤蟆 蘑菇 薄荷 葫芦 葡萄
萝卜 荸荠 苗条 苗头 苍蝇 芝麻 舒服 舒坦 舌头 自在 膏药 脾气 脑袋 脊梁 能耐
胳膊 胭脂 胡萝 胡琴 胡同 聪明 耽误 耽搁 耷拉 耳朵 老爷 老实 老婆 老头 老太
翻腾 罗嗦 罐头 编辑 结实 红火 累赘 糨糊 糊涂 精神 粮食 簸箕 篱笆 算计 算盘
答应 笤帚 笑语 笑话 窟窿 窝囊 窗户 稳当 稀罕 称呼 秧歌 秀气 秀才 福气 祖宗
砚台 码头 石榴 石头 石匠 知识 眼睛 眯缝 眨巴 眉毛 相声 盘算 白净 痢疾 痛快
疟疾 疙瘩 疏忽 畜生 生意 甘蔗 琵琶 琢磨 琉璃 玻璃 玫瑰 玄乎 狐狸 状元 特务
牲口 牙碜 牌楼 爽快 爱人 热闹 烧饼 烟筒 烂糊 点心 炊帚 灯笼 火候 漂亮 滑溜
溜达 温和 清楚 消息 浪头 活泼 比方 正经 欺负 模糊 槟榔 棺材 棒槌 棉花 核桃
栅栏 柴火 架势 枕头 枇杷 机灵 本事 木头 木匠 朋友 月饼 月亮 暖和 明白 时候
新鲜 故事 收拾 收成 提防 挖苦 挑剔 指甲 指头 拾掇 拳头 拨弄 招牌 招呼 抬举
护士 折腾 扫帚 打量 打算 打点 打扮 打听 打发 扎实 扁担 戒指 懒得 意识 意思
情形 悟性 怪物 思量 怎么 念头 念叨 快活 忙活 志气 心思 得罪 张罗 弟兄 开通
应酬 庄稼 干事 帮手 帐篷 希罕 师父 师傅 巴结 巴掌 差事 工夫 岁数 屁股 尾巴
少爷 小气 小伙 将就 对头 对付 寡妇 家伙 客气 实在 官司 学问 学生 字号 嫁妆
媳妇 媒人 婆家 娘家 委屈 姑娘 姐夫 妯娌 妥当 妖精 奴才 女婿 头发 太阳 大爷
大方 大意 大夫 多少 多么 外甥 壮实 地道 地方 在乎 困难 嘴巴 嘱咐 嘟囔 嘀咕
喜欢 喇嘛 喇叭 商量 唾沫 哑巴 哈欠 哆嗦 咳嗽 和尚 告诉 告示 含糊 吓唬 后头
名字 名堂 合同 吆喝 叫唤 口袋 厚道 厉害 千斤 包袱 包涵 匀称 勤快 动静 动弹
功夫 力气 前头 刺猬 刺激 别扭 利落 利索 利害 分析 出息 凑合 凉快 冷战 冤枉
冒失 养活 关系 先生 兄弟 便宜 使唤 佩服 作坊 体面 位置 似的 伙计 休息 什么
人家 亲戚 亲家 交情 云彩 事情 买卖 主意 丫头 丧气 两口 东西 东家 世故 不由
不在 下水 下巴 上头 上司 丈夫 丈人 一辈 那个 菩萨 父亲 母亲 咕噜 邋遢 费用
冤家 甜头 介绍 荒唐 大人 泥鳅 幸福 熟悉 计划 扑腾 蜡烛 姥爷 照顾 喉咙 吉他
弄堂 蚂蚱 凤凰 拖沓 寒碜 糟蹋 倒腾 报复 逻辑 盘缠 喽啰 牢骚 咖喱 扫把 惦记
""".split()
)

_KEEP_TONE_WORDS = frozenset(
    """
男子 女子 分子 原子 量子 莲子 石子 瓜子 电子 人人 虎虎 幺幺 干嘛 学子 哈哈
数数 袅袅 局地 以下 娃哈哈 花花草草 留得 耕地 想想 熙熙 攘攘 卵子 死死 冉冉
恳恳 佼佼 吵吵 打打 考考 整整 莘莘 落地 算子 家家户户 青青
""".split()
)

_PUNCTUATION = "：，；。？！“”‘’':,;.?!"
_Word = tuple[str, str]


class ToneSandhi:
    def _is_neutral_de(self, word: str, pos: str, final: str) -> bool:
        if word in _NEUTRAL_DE_WORDS or (word.startswith("不") and word[1:] in _NEUTRAL_DE_WORDS):
            return True
        if word in _NEUTRAL_DE_VERBS and pos.startswith("v"):
            return True
        if word in _NEUTRAL_DI_ADVERBS and pos in {"z", "d"}:
            return True
        # Jieba keeps common AA地 adverbs in one token (静静地, 悄悄地).
        # POS alone is insufficient: nominal words can also be tagged "z".
        if len(word) == 3 and word[0] == word[1] and word[-1] == "地" and pos == "z":
            return True
        if pos in _DE_PARTICLE_POS.get(word, ()):
            # Preserve an explicitly resolved lexical 的/得 reading (di4,
            # dei3, etc.). 地 needs its vowel corrected as well as its tone.
            return word == "地" or final in {"e2", "e5"}
        return False

    def _neutral_sandhi(self, word: str, pos: str, finals: list[str]) -> list[str]:
        # reduplication words for n. and v. e.g. 奶奶, 试试, 旺旺
        for j, item in enumerate(word):
            if j > 0 and item == word[j - 1] and pos[0] in {"n", "v", "a"} and word not in _KEEP_TONE_WORDS:
                finals[j] = finals[j][:-1] + "5"
        ge_idx = word.find("个")
        if word[-1] in "吧呢哈啊呐噻嘛吖嗨呐哦哒额滴哩哟喽啰耶喔诶":
            finals[-1] = finals[-1][:-1] + "5"
        elif self._is_neutral_de(word, pos, finals[-1]):
            finals[-1] = "e5"
        # e.g. 走了, 看着, 去过
        elif len(word) == 1 and word in "了着过" and pos in {"ul", "uz", "ug"}:
            finals[-1] = finals[-1][:-1] + "5"
        elif len(word) > 1 and word[-1] in "们子" and pos in {"r", "n"} and word not in _KEEP_TONE_WORDS:
            finals[-1] = finals[-1][:-1] + "5"
        # e.g. 桌上, 地下, 家里
        elif len(word) > 1 and word[-1] in "上下里" and pos in {"s", "l", "f"}:
            finals[-1] = finals[-1][:-1] + "5"
        # e.g. 上来, 下去
        elif len(word) > 1 and word[-1] in "来去" and word[-2] in "上下进出回过起开":
            finals[-1] = finals[-1][:-1] + "5"
        # 个做量词
        elif (
            ge_idx >= 1 and (word[ge_idx - 1].isnumeric() or word[ge_idx - 1] in "几有两半多各整每做是")
        ) or word == "个":
            finals[ge_idx] = finals[ge_idx][:-1] + "5"
        elif word in _NEUTRAL_WORDS or word[-2:] in _NEUTRAL_WORDS:
            finals[-1] = finals[-1][:-1] + "5"

        end = 0
        for subword in self._split_word(word):
            end += len(subword)
            if subword in _NEUTRAL_WORDS or subword[-2:] in _NEUTRAL_WORDS:
                finals[end - 1] = finals[end - 1][:-1] + "5"
        return finals

    def _bu_sandhi(self, word: str, finals: list[str]) -> list[str]:
        # e.g. 看不懂
        if len(word) == 3 and word[1] == "不":
            finals[1] = finals[1][:-1] + "5"
        else:
            for i, char in enumerate(word):
                # "不" before tone4 should be bu2, e.g. 不怕
                if char == "不" and i + 1 < len(word) and finals[i + 1][-1] == "4":
                    finals[i] = finals[i][:-1] + "2"
        return finals

    def _yi_sandhi(self, word: str, finals: list[str]) -> list[str]:
        # "一" in number sequences, e.g. 一零零, 二一零
        if "一" in word and all(item.isnumeric() for item in word if item != "一"):
            return finals
        # "一" between reduplication words shold be yi5, e.g. 看一看
        elif len(word) == 3 and word[1] == "一" and word[0] == word[-1]:
            finals[1] = finals[1][:-1] + "5"
        # when "一" is ordinal word, it should be yi1
        elif word.startswith("第一"):
            finals[1] = finals[1][:-1] + "1"
        else:
            for i, char in enumerate(word):
                if char == "一" and i + 1 < len(word):
                    # "一" before tone4 should be yi2, e.g. 一段
                    if finals[i + 1][-1] == "4":
                        finals[i] = finals[i][:-1] + "2"
                    # "一" before non-tone4 should be yi4, e.g. 一天
                    elif word[i + 1] not in _PUNCTUATION:
                        finals[i] = finals[i][:-1] + "4"
        return finals

    @staticmethod
    @lru_cache(maxsize=4096)
    def _split_word(word: str) -> tuple[str, str]:
        shortest = min(jieba.cut_for_search(word), key=len)
        if word.startswith(shortest):
            return shortest, word[len(shortest) :]
        return word[: -len(shortest)], shortest

    def _three_sandhi(self, word: str, finals: list[str]) -> list[str]:
        if len(word) == 2 and self._all_tone_three(finals):
            finals[0] = finals[0][:-1] + "2"
        elif len(word) == 3:
            split = len(self._split_word(word)[0])
            if self._all_tone_three(finals):
                # 蒙古/包 (2+1) and 纸/老虎 (1+2) stress different syllables.
                if split == 2:
                    finals[0] = finals[0][:-1] + "2"
                if split in (1, 2):
                    finals[1] = finals[1][:-1] + "2"
            else:
                left, right = finals[:split], finals[split:]
                for group in (left, right):
                    if len(group) == 2 and self._all_tone_three(group):
                        group[0] = group[0][:-1] + "2"
                if (
                    right
                    and left[-1].endswith("3")
                    and right[0].endswith("3")
                    and not self._all_tone_three(right)
                ):
                    left[-1] = left[-1][:-1] + "2"
                finals = left + right
        elif len(word) == 4:
            # Four-character idioms are pronounced as two pairs.
            for i in (0, 2):
                if self._all_tone_three(finals[i : i + 2]):
                    finals[i] = finals[i][:-1] + "2"
        return finals

    @staticmethod
    def _all_tone_three(finals) -> bool:
        return bool(finals) and all(final.endswith("3") for final in finals)

    def _merge_bu(self, words: list[_Word]) -> list[_Word]:
        merged = []
        pending = False
        for word, pos in words:
            if pending:
                word = "不" + word
            pending = word == "不"
            if not pending:
                merged.append((word, pos))
        if pending:
            merged.append(("不", "d"))
        return merged

    def _merge_yi(self, words: list[_Word]) -> list[_Word]:
        verbs = []
        i = 0
        while i < len(words):
            word, pos = words[i]
            if word == "一" and verbs and i + 1 < len(words):
                previous, previous_pos = verbs[-1]
                if previous_pos == "v" and words[i + 1] == (previous, "v"):
                    verbs[-1] = (previous + "一" + previous, "v")
                    i += 2
                    continue
            verbs.append((word, pos))
            i += 1

        merged = []
        for word, pos in verbs:
            if merged and merged[-1][0] == "一":
                merged[-1] = ("一" + word, merged[-1][1])
            else:
                merged.append((word, pos))
        return merged

    def _merge_third_tones(self, words: list[_Word], *, boundary_only: bool) -> list[_Word]:
        merged = []
        joined_previous = False
        for word, pos in words:
            if merged and not joined_previous:
                previous, previous_pos = merged[-1]
                repeated = len(previous) == 2 and previous[0] == previous[1]
                if len(previous) + len(word) <= 3 and not repeated:
                    left, right = finals_tone3(previous), finals_tone3(word)
                    if boundary_only:
                        join = left[-1].endswith("3") and right[0].endswith("3")
                    else:
                        join = self._all_tone_three(left) and self._all_tone_three(right)
                    if join:
                        merged[-1] = (previous + word, previous_pos)
                        joined_previous = True
                        continue
            merged.append((word, pos))
            joined_previous = False
        return merged

    def _merge_er(self, words: list[_Word]) -> list[_Word]:
        merged = []
        for i, (word, pos) in enumerate(words):
            if i and word == "儿" and words[i - 1][0] != "#":
                previous, previous_pos = merged[-1]
                merged[-1] = (previous + word, previous_pos)
            else:
                merged.append((word, pos))
        return merged

    def _merge_reduplication(self, words: list[_Word]) -> list[_Word]:
        merged = []
        for word, pos in words:
            if merged and word == merged[-1][0]:
                merged[-1] = (word + word, merged[-1][1])
            else:
                merged.append((word, pos))
        return merged

    def _merge_neutral_de(self, words: list[_Word]) -> list[_Word]:
        # Merge known expressions (见 / 不得), keeping lexical 得 in 求 / 而 / 不得.
        merged = []
        for word, pos in words:
            if merged and merged[-1][0] + word in _NEUTRAL_DE_WORDS:
                previous, previous_pos = merged[-1]
                merged[-1] = (previous + word, previous_pos)
            else:
                merged.append((word, pos))
        return merged

    def _disambiguate_di(self, seg: list[_Word]) -> list[_Word]:
        """Protect standalone nominal 地 from jieba's default particle tag."""
        new_seg = []
        for i, (word, pos) in enumerate(seg):
            if word == "地" and pos in _DE_PARTICLE_POS["地"]:
                previous, previous_pos = seg[i - 1] if i else ("", "")
                half = len(previous) // 2
                repeated = bool(half) and (previous[:half] == previous[half:] or previous[-1] == previous[-2])
                # 一块地 / 这片地 / 两公顷地, but 一块一块地搬 must
                # retain the particle. Repeated quantities are merged above.
                land_quantity = (
                    previous_pos in {"m", "q", "r"}
                    and previous.endswith(("块", "亩", "顷", "垧", "片"))
                    and not repeated
                )
                if not previous or previous_pos in {"x", "p", "c", "uj"} or land_quantity:
                    pos = "n"
            new_seg.append((word, pos))
        return new_seg

    def pre_merge_for_modify(self, seg: list[_Word]) -> list[_Word]:
        seg = self._merge_bu(seg)
        seg = self._merge_neutral_de(seg)
        seg = self._merge_yi(seg)
        seg = self._merge_reduplication(seg)
        seg = self._merge_third_tones(seg, boundary_only=False)
        seg = self._merge_third_tones(seg, boundary_only=True)
        seg = self._merge_er(seg)
        return self._disambiguate_di(seg)

    def modified_tone(self, word: str, pos: str, finals: list[str]) -> list[str]:
        finals = self._bu_sandhi(word, finals)
        finals = self._yi_sandhi(word, finals)
        finals = self._neutral_sandhi(word, pos, finals)
        finals = self._three_sandhi(word, finals)
        return finals
