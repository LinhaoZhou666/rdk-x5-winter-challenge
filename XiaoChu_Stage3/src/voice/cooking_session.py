#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""烹饪会话结构化记忆 + 五状态状态机（第八阶段·第一环节）。

设计原则
- 状态独立于聊天历史：即使 LLM 的 10 轮窗口滚过去，菜名、重量、忌口等
  结构化字段仍然保留；
- 用户明确提供的信息才写入：规则抽取只处理「没有X / 不吃X / 对X过敏 /
  五百克X / 再加一个人 / 改做X / 准备好了」这类明确表达，其余保持未知；
- 双轨更新：本模块的规则轨道负责安全与确定性字段（缺失、禁用、过敏、
  重量、人数、阶段迁移）；LLM 在同一轮回复末尾输出 [[STATE]] 补丁，
  用于补充菜品识别等语义信息，规则轨道优先，冲突时以用户原话为准；
- 状态块过滤：StateBlockFilter 保证状态 JSON 不会进入 TTS 播报与聊天历史；
- 未知信息绝不擅自补全（unknown_ingredients 单独维护，summary 中如实标注）。

阶段流转：
    IDLE -> DISH_SELECTION -> INGREDIENT_CONFIRMATION
    INGREDIENT_CONFIRMATION <-> SUBSTITUTION_DISCUSSION（问完回到原阶段）
    INGREDIENT_CONFIRMATION -> READY_FOR_PREPARATION（用户明确确认且已有菜品）
    READY_FOR_PREPARATION -> MAIN_WEIGHING（用户明确说开始备菜）
    MAIN_WEIGHING -> SIDE_WEIGHING -> INGREDIENT_PROCESSING -> MARINATING
    -> SAUCE_PREPARATION -> PREPARATION_CHECK -> READY_FOR_COOKING
    （不适用阶段自动跳过，例如西红柿炒鸡蛋没有腌制）

第九阶段只实现集中备菜与称重指导；正式开火炒菜由第十阶段实现。
"""
from __future__ import annotations

import json
import difflib
import re
import time
from types import SimpleNamespace
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from .recipe import (RECIPE_ALIASES, STAGE_LABEL, UNIT_LABEL, Recipe,
                        load_builtin_recipes, scale_recipe)
except ImportError:  # 直接以脚本方式运行时
    from recipe import (RECIPE_ALIASES, STAGE_LABEL, UNIT_LABEL, Recipe,
                       load_builtin_recipes, scale_recipe)

try:
    from .prep_planner import (COOKING_REQ_RE, CORRECTION_RE, KNOWLEDGE_Q_RE,
                               LEAK_RE, PAUSE_RE, PREP_STAGE_LABEL,
                               PREP_STAGE_ORDER, PrepController,
                               build_prep_plan, load_prep_config)
    from .weight_provider import parse_weight_text
except ImportError:  # 直接以脚本方式运行时
    from prep_planner import (COOKING_REQ_RE, CORRECTION_RE, KNOWLEDGE_Q_RE,
                              DIRECT_COOK_RE, COMPLETED, PENDING,
                              LEAK_RE, PAUSE_RE, PREP_STAGE_LABEL,
                              PREP_STAGE_ORDER, PrepController,
                              build_prep_plan, load_prep_config)
    from weight_provider import parse_weight_text


class Stage(str, Enum):
    """只保留四个业务状态；实际烹饪流程只有 PREPARATION/COOKING/FEEDBACK。"""
    IDLE = "IDLE"
    PREPARATION = "PREPARATION"
    COOKING = "COOKING"
    FEEDBACK = "FEEDBACK"


# 旧版状态文件与调用方可能仍带细分阶段：一律映射到三阶段。
# 细分进度从此只保留在 PrepController 内部，作为参考，不再是交互关卡。
LEGACY_STAGE_MAP = {
    "DISH_SELECTION": Stage.IDLE,
    "INGREDIENT_CONFIRMATION": Stage.PREPARATION,
    "SUBSTITUTION_DISCUSSION": Stage.PREPARATION,
    "READY_FOR_PREPARATION": Stage.PREPARATION,
    "MAIN_WEIGHING": Stage.PREPARATION,
    "SIDE_WEIGHING": Stage.PREPARATION,
    "INGREDIENT_PROCESSING": Stage.PREPARATION,
    "MARINATING": Stage.PREPARATION,
    "SAUCE_PREPARATION": Stage.PREPARATION,
    "SEASONING_PREPARATION": Stage.PREPARATION,
    "PREPARATION_CHECK": Stage.PREPARATION,
    "READY_FOR_COOKING": Stage.PREPARATION,
}

# 关键阶段迁移：只有 PREPARATION -> COOKING 需要用户明确授权。
_ALLOWED = {
    Stage.IDLE: {Stage.PREPARATION},
    Stage.PREPARATION: {Stage.COOKING},
    Stage.COOKING: {Stage.FEEDBACK},
    Stage.FEEDBACK: {Stage.PREPARATION, Stage.COOKING},
}
_PREP_STAGE_SET = frozenset({Stage.PREPARATION})

# 重量来源优先级：估算永远不能覆盖用户口述或实测。
_SOURCE_RANK = {"recipe_default": 0, "estimated_by_count": 1,
                "user_stated": 3, "weighed": 3, "scale": 3}

# 开火授权与完成表达：只做关键授权判定，不承担自然语言理解。
COOK_AUTH_RE = re.compile(
    r"(?:开始|可以|咱们|我们|准备)?(?:炒菜|开火|起锅|下锅|做饭|做菜|烹饪|开炒)"
    r"|(?:炒|做)吧")
COOK_NEG_RE = re.compile(r"先别|不要|别急|不用|还不能|没准备好|等一下|稍等|先不")
COOK_AFFIRM_RE = re.compile(
    r"^(?:可以|行|好|好的|好啊|嗯|没问题|来吧|开始吧|动手吧|开始)[。！!？?，,\s]*$")
COOK_DONE_RE = re.compile(
    r"(?:已经)?(?:炒好|做好|做完|出锅|装盘|盛出来|可以吃了)")

# 反馈标签：确定性归类，原话仍完整保存。
FEEDBACK_TAGS = (("太甜", "偏甜"), ("太咸", "偏咸"), ("太酸", "偏酸"),
                 ("太辣", "偏辣"), ("太淡", "偏淡"), ("太硬", "口感偏硬"),
                 ("太软", "口感偏软"), ("分量不足", "分量不足"),
                 ("火候", "火候不满意"), ("糊了", "火候过头"))


def _weight_number_in_text(grams: float, text: str, name: str = "") -> bool:
    """用户这句话里是否真的出现了这个重量（可要求同时点名该食材）。"""
    text = text or ""
    g = float(grams)
    for m in re.finditer(r"(" + NUM_RE + r")\s*(千克|公斤|克|斤|两|g|G)", text):
        val = parse_number(m.group(1))
        if val is None or abs(val * UNIT_GRAMS[m.group(2)] - g) >= 0.5:
            continue
        if not name:
            return True
        window = text[max(0, m.start() - 10):m.end() + 10]
        nm = _clean_ingredient_token(name)
        if nm and (nm in window or _fix_asr(nm) in window):
            return True
    return False


CN_DIGITS = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
             "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
CN_UNITS = {"十": 10, "百": 100, "千": 1000}
CN_NUM_CHARS = "零一二两三四五六七八九十百千点"
CN_NUM_CLASS = "[" + CN_NUM_CHARS + "]+"
NUM_RE = r"(?:[0-9]+(?:\.[0-9]+)?|" + CN_NUM_CLASS + r")"

UNIT_GRAMS = {"克": 1.0, "g": 1.0, "G": 1.0, "千克": 1000.0,
              "公斤": 1000.0, "斤": 500.0, "两": 50.0}

# 菜品动词前缀（提取菜名）
DISH_VERB_RE = re.compile(
    r"(?:想吃|想做|要做|想做一?道|想吃一?道|"
    r"(?<![不没别少])(?:做|吃)|来个|来一道|来一盘|来盘|来一份)"
    r"(?:一道|一个|一份|一盘|一锅|碗|个)?\s*"
    r"([\u4e00-\u9fa5A-Za-z]{2,12})"
)
DISH_CHANGE_RE = re.compile(
    r"(?:改做|改成做|换成做|换成|改吃|不做了[，, ]*(?:我们)?(?:改)?做?)\s*"
    r"([\u4e00-\u9fa5A-Za-z]{2,12})"
)
DISH_ADD_RE = re.compile(
    r"(?:再做一个|再做一道|另外做一个|另外做一道|再加一个菜|还有一个菜|再做)\s*"
    r"([\u4e00-\u9fa5A-Za-z]{2,12})"
)

METHODS = ["红烧", "清炒", "清蒸", "糖醋", "干煸", "水煮", "凉拌",
           "小炒", "爆炒", "炖", "焖", "煎", "炸", "蒸", "煮", "炒", "烧"]

CONFIRM_RE = re.compile(
    r"(?:准备好了|准备完毕|开始备菜|开始准备|可以开始|咱们开始|我们开始|开始做吧|开始吧)"
)
# 只有明确出现"开始"类表达才立即进入备菜流程；单独一句"准备好了"仍先停在
# READY_FOR_PREPARATION，保留第八阶段已验收的交互节奏。
START_PREP_RE = re.compile(
    r"(?:开始备菜|开始准备|开始做吧|开始吧|咱们开始|我们开始|可以开始)"
)
SUBSTITUTION_RE = re.compile(
    r"(?:代替|替代|替换|能不能不放|可以不放|不放.{1,6}(?:行吗|可以吗|吗)|"
    r"没有.{1,6}(?:用什么|拿什么|怎么办)|能用.{1,8}(?:吗|么))"
)

# 规则轨道：用户明确表达
PATTERNS = {
    "missing": re.compile(r"(?:没有|缺少|缺|没买|用完了|用光了|家里没)\s*(?:有)?\s*"
                          r"([\u4e00-\u9fa5]{1,10})"),
    "available": re.compile(r"(?:还有|家里有|冰箱里有|已经有|(?<![没缺少])有)\s*"
                            r"([\u4e00-\u9fa5]{1,10})"),
    "disliked": re.compile(r"(?:不喜欢吃|不喜欢|不爱吃|讨厌)\s*"
                           r"([\u4e00-\u9fa5]{1,10})"),
    "excluded": re.compile(r"(?:不吃|不要放|别放|不能放|不放|禁止放)\s*"
                           r"([\u4e00-\u9fa5]{1,10})"),
    "allergy": re.compile(r"(?:对)?([\u4e00-\u9fa5]{1,10})过敏"),
    "extra": re.compile(r"(?:再加|加上|额外加|多放点|多加点)\s*"
                        r"([\u4e00-\u9fa5]{1,10})"),
}

# ASR 常见同音/近音误识别（只收高置信度、烹饪语境固定的词）。
# 原始识别文本仍保留在 facts["raw_text"] 与 TurnRecord.asr_text 中。
ASR_FIX = {
    "朱力脊": "猪里脊", "朱里脊": "猪里脊", "猪里机": "猪里脊",
    "猪里肌": "猪里脊", "猪利脊": "猪里脊", "猪力脊": "猪里脊",
    "猪里脊肉": "猪里脊", "猪里肌内": "猪里脊",
    "五花内": "五花肉", "五化肉": "五花肉",
}

# 与菜系无关、不会误伤的固定别名（同一物种的不同叫法）
UNCONDITIONAL_ALIASES = {"番茄": "西红柿", "马铃薯": "土豆"}

# 泛指肉名 → 动物字。只有当前菜品配方的主料能唯一确定时才归一，
# 否则保持用户原话（不把"猪肉"无条件等同"猪里脊"）。
GENERIC_MEAT = {"猪肉": "猪", "里脊": "猪", "牛肉": "牛",
                "羊肉": "羊", "鸡肉": "鸡", "五花肉": "猪"}


def _fix_asr(name: str) -> str:
    name = (name or "").strip()
    return ASR_FIX.get(name, name)


WEIGHT_FWD_RE = re.compile(
    r"([0-9]+(?:\.[0-9]+)?|" + CN_NUM_CLASS + r")\s*"
    r"(千克|公斤|克|斤|两|g|G)\s*(?:的)?\s*"
    r"([\u4e00-\u9fa5]{1,6}?)(?=[，。！？、；\s]|$|和|没有|缺少|还|要|用|改|不)"
)
WEIGHT_REV_RE = re.compile(
    r"([^\d" + CN_NUM_CHARS + r"改成到换调整约概要用买了称]{1,6}?)\s*"
    r"(?:改成|改到|换成|调整为|大约|大概|要|用|准备了|买了|称了|是|有)?\s*"
    r"([0-9]+(?:\.[0-9]+)?|" + CN_NUM_CLASS + r")\s*"
    r"(千克|公斤|克|斤|两|g|G)"
)
SERVINGS_RE = re.compile(
    r"([0-9]+|[一二两三四五六七八九十]+)\s*(?:个)?人"
)

SEP_RE = re.compile(r"[和、，,。；;！!？?\s]+")
STOP_TAIL = "了啦啊呢吧呀嘛哦的"
INGREDIENT_STOP = {"问题", "关系", "时间", "办法", "意思", "事", "什么", "啥",
                   "这个", "那个", "这些", "那些"}

# 查询语气不产生记忆：问句里的「什么/多少/来着」不能变成食材名。
_QUERY_WORDS = ("什么", "啥", "哪些", "哪样", "多少", "几克", "几个", "几种",
                "怎么", "怎样", "如何", "来着", "是不是", "能不能", "可不可以")

# 常见食材词表：只判断「这个名字像不像食材」，不做错别字替换。
_COMMON_INGREDIENTS = {
    "葱", "葱花", "姜", "姜末", "蒜", "蒜末", "香菜", "花生", "花生米", "芝麻",
    "辣椒", "干辣椒", "花椒", "八角", "香叶", "桂皮", "冰糖", "白糖", "红糖",
    "盐", "生抽", "老抽", "酱油", "醋", "香醋", "料酒", "黄酒", "蚝油",
    "豆瓣酱", "甜面酱", "番茄酱", "淀粉", "面粉", "食用油", "香油", "猪油",
    "清水", "水", "鸡蛋", "鸭蛋", "牛奶", "豆腐", "木耳", "香菇", "金针菇",
    "土豆", "西红柿", "番茄", "黄瓜", "茄子", "青椒", "红椒", "洋葱", "胡萝卜",
    "白萝卜", "白菜", "菠菜", "芹菜", "韭菜", "豆芽", "豆角", "玉米", "山药",
    "莲藕", "南瓜", "冬瓜", "苦瓜", "西兰花", "生菜", "猪里脊", "猪肉", "五花肉",
    "牛肉", "牛腩", "羊肉", "鸡肉", "鸡胸肉", "鸡腿", "鸭肉", "鱼", "虾",
    "排骨", "火腿", "腊肉", "培根",
}

_INGREDIENT_BAD = ("什么", "啥", "来着", "多少", "哪些", "怎么", "怎样", "如何",
                   "需要", "准备", "可以", "是否", "一个", "两个", "我们", "你们",
                   "实际上", "其实", "看错", "听错", "称错")


def parse_number(token: str) -> Optional[float]:
    """解析阿拉伯数字或简单中文数字（支持 五百、一百二十五、三 等）。"""
    token = token.strip()
    if not token:
        return None
    try:
        return float(token)
    except ValueError:
        pass
    if "点" in token:
        left, _, right = token.partition("点")
        if not right:
            return None
        base = parse_number(left) if left else 0.0
        if base is None or any(c not in CN_DIGITS for c in right):
            return None
        return base + float("0." + "".join(str(CN_DIGITS[c]) for c in right))
    total, cur = 0, 0
    for ch in token:
        if ch in CN_DIGITS:
            cur = CN_DIGITS[ch]
        elif ch in CN_UNITS:
            total += (cur or 1) * CN_UNITS[ch]
            cur = 0
        else:
            return None
    return float(total + cur)


_NUM_UNIT_RE = re.compile(
    r"^(?:" + NUM_RE + r")\s*(?:千克|公斤|克|斤|两|g|G)\s*(?:的)?")
_CLAUSE_SPLIT_RE = re.compile(
    r"而且|并且|但是|不过|然后|另外|怎么办|怎么弄|咋办|，|,|。|；|;|！|!|？|\?|\s+")
_TOKEN_CUT_RE = re.compile(
    r"而且|并且|还有|以及|但是|不过|然后|另外|，|,|。|；|;|！|!|？|\?|\s+")
_DISH_BAD_WORDS = ("而且", "并且", "还有", "但是", "不过", "以及", "然后",
                   "另外", "没有", "不吃", "不要", "不能", "过敏", "多少",
                   "什么", "可以", "怎么", "一点", "一些")


def _clauses(text: str) -> List[str]:
    """按连接词/标点切分短句：无标点的连续语音也能逐段判定语义。

    "还有X"表示库存，改写成"，有X"保留关键字；"以及"等价于"和"。
    """
    text = re.sub(r"(?<!没)还有", "，有", text or "")
    text = text.replace("以及", "和")
    return [p.strip() for p in _CLAUSE_SPLIT_RE.split(text) if p.strip()]


def _clean_ingredient_token(tok: str) -> str:
    """把抽取到的片段规范成独立食材名；不合法返回空串。

    - 去掉「两百克」这类前置数量与尾部单位；
    - 拒绝仍含数字/数量/否定连接词的整段自然语言；
    - 应用高置信度 ASR 同音纠正。
    """
    tok = (tok or "").strip().strip("，,。.！!？?、；;：:")
    if not tok:
        return ""
    tok = _TOKEN_CUT_RE.split(tok)[0].strip()
    tok = _NUM_UNIT_RE.sub("", tok).strip()
    tok = re.sub(r"(?:千克|公斤|克|斤|两|g|G)$", "", tok).strip("的 ")
    if not (1 <= len(tok) <= 8) or tok in INGREDIENT_STOP:
        return ""
    if re.search(r"[0-9" + CN_NUM_CHARS + r"]", tok):
        return ""
    if any(w in tok for w in ("而且", "并且", "没有", "不吃", "不要",
                              "不能", "过敏", "多少", "可以")):
        return ""
    return _fix_asr(tok)


# 口味偏好词：属于口味要求，绝不当作菜名或食材（第九阶段第五次修订）
TASTE_WORDS = ("甜口", "咸口", "清淡", "重口", "微辣", "不辣", "少油", "少盐",
               "酸甜", "麻辣", "辣")
# 「加多少盐/多少油」里的「少盐/少油」不是口味偏好，用否定后视排除
TASTE_RE = re.compile(
    r"甜口|咸口|清淡|重口|微辣|不辣|(?<!多)少油|(?<!多)少盐|酸甜|麻辣"
    r"|(?:爱吃|想吃|喜欢|能吃|要吃|来点)辣|辣一点")

# 按数量描述食材：三个鸡蛋 / 两个西红柿 / 半根胡萝卜 / 三瓣蒜
# 食材名后必须跟边界（连词/标点/句尾），防止「三个鸡蛋然后两个西红柿」
# 的名字贪婪匹配吞掉后半句
QTY_RE = re.compile(
    r"(半|\d+|[一二两三四五六七八九十]+)\s*(个|根|瓣|只|头|颗|片|条)\s*"
    r"([\u4e00-\u9fa5]{1,6})"
    r"(?=然后|但是|不过|而且|还有|另外|可是|以及"
    r"|[0-9一二两三四五六七八九十]+\s*(?:个|根|瓣|只|头|颗|片|条)"
    r"|[和与跟或的，。！？；、\s]|$)")
CN_NUM = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6,
          "七": 7, "八": 8, "九": 9, "十": 10}
# 每单位估算重量（克）：只作参考，不冒充实测值
EST_UNIT_GRAMS = {"鸡蛋": 50, "西红柿": 150, "番茄": 150, "胡萝卜": 150,
                  "土豆": 120, "洋葱": 150, "青椒": 80, "尖椒": 40,
                  "大蒜": 5, "蒜": 5, "生姜": 20, "姜": 20, "葱": 10}
QTY_NAME_ALIAS = {"蒜": "大蒜"}

BUY_DONE_RE = re.compile(r"(?:材料|食材|菜)[^。！？]{0,6}买齐了?|都买好了?")


def normalize_dish_name(name: str,
                        known_ingredients: Sequence[str] = ()
                        ) -> Tuple[str, float]:
    """菜名语义标准化：别名 → 模糊匹配 → 食材证据。

    返回 (标准名, 置信度)。置信度 0 表示配方库里没有可靠对应，
    调用方应把菜挂起并简短询问用户，而不是直接开做。
    """
    if not name:
        return name, 0.0
    if name in RECIPE_ALIASES:
        return RECIPE_ALIASES[name], 0.95
    try:
        recipes = load_builtin_recipes()
    except Exception:
        recipes = {}
    if name in recipes:
        return name, 0.95
    best, score = "", 0.0
    candidates = list(recipes.keys()) + [
        k for k in RECIPE_ALIASES if k != RECIPE_ALIASES[k]]
    for key in candidates:
        r = difflib.SequenceMatcher(None, name, key).ratio()
        if r > score:
            best, score = key, r
    if best:
        std = RECIPE_ALIASES.get(best, best)
        if std in recipes:
            rec = recipes[std]
            names = {it.name for it in rec.main_ingredients}
            names |= {it.name for it in getattr(rec, "side_ingredients", []) or []}
            ev = 0.0
            for ing in known_ingredients:
                if any(ing in n or n in ing for n in names):
                    ev = 0.1
                    break
            total = score + ev
            # 无食材证据时要求较高相似度，避免「蛋炒饭」误并入西红柿炒鸡蛋
            if total >= 0.7:
                return std, min(0.99, total)
    return name, 0.0


def _valid_dish_name(name: str) -> str:
    """校验菜名候选：拒绝「葱而且没有胡萝卜」这类整段自然语言。"""
    name = _clean_token(name)
    if not name:
        return ""
    name = _TOKEN_CUT_RE.split(name)[0].strip()
    name = re.sub(r"^(?:而且|并且|还有|但是|不过|以及|然后|另外)+", "", name)
    if not (2 <= len(name) <= 10) or name in INGREDIENT_STOP:
        return ""
    if name in TASTE_WORDS:
        return ""
    if any(w in name for w in _DISH_BAD_WORDS):
        return ""
    return name


def _is_query_clause(clause: str) -> bool:
    """判断短句是在询问记忆，而不是陈述事实。

    "我不吃葱" 是陈述；"我刚才说我不吃什么来着" 是查询，不得写入忌口。
    """
    clause = (clause or "").strip()
    if not clause:
        return False
    if clause.endswith(("？", "?", "吗", "呢", "么")):
        return True
    return any(w in clause for w in _QUERY_WORDS)


def _valid_ingredient(tok: str) -> bool:
    """食材名合法性：挡住问句残留、数字重量和过长短语。"""
    tok = (tok or "").strip()
    if not tok or len(tok) > 6:
        return False
    if re.search(r"[0-9０-９]", tok):
        return False
    if any(w in tok for w in _INGREDIENT_BAD):
        return False
    if re.search(r"[吧吗呢啊呀嘛哦么？?！!]", tok):
        return False
    return True


_KNOWN_INGREDIENTS = None


def _known_ingredient_names() -> set:
    """菜谱里出现过的食材 + 常见食材词表。"""
    names = set(_COMMON_INGREDIENTS)
    try:
        for recipe in load_builtin_recipes().values():
            for _, items in recipe.stages():
                for item in items:
                    names.add(_fix_asr(item.name))
    except Exception:  # noqa: BLE001  词表构建失败不影响主流程
        pass
    return names


def is_known_ingredient(name: str) -> bool:
    """名字是否属于已知食材；未知名字只能先作为候选挂起。"""
    global _KNOWN_INGREDIENTS
    if _KNOWN_INGREDIENTS is None:
        _KNOWN_INGREDIENTS = _known_ingredient_names()
    return _fix_asr((name or "").strip()) in _KNOWN_INGREDIENTS


def _clean_token(tok: str) -> str:
    tok = tok.strip().strip("，,。.！!？?、；;：:")
    for suf in ("用完了", "用光了", "买不到", "没了"):
        if tok.endswith(suf):
            tok = tok[: -len(suf)]
    tok = tok.strip(STOP_TAIL)
    return tok.strip()

_WEIGHT_NAME_PREFIX = re.compile(
    r"^(?:其实|实际上|大概|大约|差不多|刚刚|刚才|现在|目前|我|这个|这块|这份|"
    r"那个|那块|称了|称了一下|是|有|还有)+")
_WEIGHT_NAME_SUFFIX = re.compile(
    r"(?:大概是|大约|大概|差不多|左右|实际上|其实|是|有|了)+$")


def _clean_weight_name(tok: str) -> str:
    """重量句中的食材名：剥掉口语状语和系词后再校验。

    "其实猪里脊是三百五十克" 只能得到「猪里脊」；整段状语若被当成
    食材名，重量只会挂起，不会写入正式记忆。
    """
    tok = (tok or "").strip().strip("，,。.！!？?、；;：:")
    for _ in range(3):
        new = _WEIGHT_NAME_PREFIX.sub("", tok)
        new = _WEIGHT_NAME_SUFFIX.sub("", new).strip("的 ")
        if new == tok:
            break
        tok = new
    return _clean_ingredient_token(tok)


def _tokens(text: str, match: re.Match) -> List[str]:
    """把匹配到的短语按连接词拆成多个食材名，过滤无意义词。"""
    tail = text[match.end():match.end() + 10]
    tail = SEP_RE.split(tail)[0] if tail else ""
    raw = match.group(1) if match.groups() else ""
    out = []
    for part in SEP_RE.split(raw + ("和" + tail if tail and "和" in tail else "")):
        tok = _clean_token(part)
        if 1 <= len(tok) <= 8 and tok not in INGREDIENT_STOP:
            out.append(tok)
    if tail and not out and "和" not in raw:
        tok = _clean_token(tail)
        if 1 <= len(tok) <= 8 and tok not in INGREDIENT_STOP:
            out.append(tok)
    return out


@dataclass
class Dish:
    name: str
    method: str = ""
    servings: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "method": self.method,
                "servings": self.servings}


class CookingSession:
    """一次烹饪会话的结构化状态（不跨会话持久化）。"""

    def __init__(self, state_file: Optional[str] = None):
        self.state_file = Path(state_file) if state_file else None
        self.current_stage: Stage = Stage.IDLE
        self.dishes: List[Dish] = []
        self.cooking_method: str = ""
        self.servings: Optional[int] = None
        self.available_ingredients: List[str] = []
        # 口味偏好与按数量记录的食材（估算重量，不冒充实测）
        self.taste_preferences: List[str] = []
        self.ingredient_qty: Dict[str, Dict[str, Any]] = {}
        self._materials_asked = False
        self._dish_confirm_asked = False
        self.cooking_authorized = False
        # 上一轮助手是否明确询问过“要不要开始炒菜”（只用于识别“可以/行”）
        self._assistant_asked_cooking = False
        # 本轮用户是否明确表示已经做完（FEEDBACK 迁移依据）
        self._user_done_now = False
        self.feedback: List[Dict[str, Any]] = []
        self.last_feedback: Optional[Dict[str, Any]] = None
        self.prep_error = ""
        self.missing_ingredients: List[str] = []
        self.unknown_ingredients: List[str] = []
        self.disliked_ingredients: List[str] = []
        self.allergies: List[str] = []
        self.excluded_ingredients: List[str] = []
        self.extra_ingredients: List[str] = []
        self.ingredient_weights: Dict[str, Dict[str, Any]] = {}
        self.substitutions: List[Dict[str, Any]] = []
        self.confirmed_ingredients: List[str] = []
        # 可选辅料：只有明确确认使用的才进入备菜任务
        self.optional_confirmed: List[str] = []
        self.current_step: Optional[int] = None       # 第二环节预留
        self.ready_for_preparation: bool = False
        self._prev_stage: Stage = Stage.PREPARATION
        self._user_confirmed_now: bool = False
        # 配方库：键为标准菜名；缩放计算始终从基准配方重算（见 recipe.py）
        # 未验证候选：规则解析发现但无法确认的食材，不进入正式记忆。
        self.pending_candidates: List[Dict[str, Any]] = []
        self.recipes: Dict[str, Recipe] = load_builtin_recipes()
        # 第九阶段：None = 备菜未开始；PrepController = 进行中
        self.prep: Optional[PrepController] = None
        self.prep_config: Dict[str, Any] = load_prep_config(
            str(Path(__file__).resolve().parents[2] / "config" / "prep.yaml"))

    # ------------------------------------------------------------- 查询
    @property
    def dish_names(self) -> List[str]:
        return [d.name for d in self.dishes]

    # ------------------------------------------------------------- 配方
    def recipe_for(self, dish_name: str) -> Optional[Recipe]:
        """按菜名（含常见别名）查找配方；找不到返回 None。"""
        if not dish_name:
            return None
        std = RECIPE_ALIASES.get(dish_name, dish_name)
        return self.recipes.get(std)

    def _main_weight_for(self, recipe: Recipe) -> Optional[float]:
        """从已确认的食材重量里匹配配方主料的实际重量（双向包含匹配）。"""
        for main in recipe.main_ingredients:
            for key, info in self.ingredient_weights.items():
                grams = info.get("grams") if isinstance(info, dict) else info
                if not grams:
                    continue
                ck, cm = self._canon_for_match(key), self._canon_for_match(main.name)
                if (ck and cm and ck == cm) or key in main.name or main.name in key:
                    return float(grams)
        return None

    def format_recipe(self, dish_name: Optional[str] = None) -> str:
        """输出一道菜的完整配方明细（Python 确定性计算，不经过 LLM）。

        有主料实际重量 → 按实际重量换算；没有 → 输出参考配方并明确标注。
        忌口 / 过敏 / 禁用食材一律剔除，不会重新出现。
        """
        dish = dish_name or (self.dish_names[-1] if self.dish_names else "")
        recipe = self.recipe_for(dish)
        if recipe is None:
            return ""
        return self._scaled_for(recipe).format()

    def wants_full_recipe(self, user_text: str) -> bool:
        """用户是否在主动索取完整配方（且当前菜品有结构化配方）。"""
        text = (user_text or "").strip()
        if not text or not self._FULL_RECIPE_RE.search(text):
            return False
        return any(self.recipe_for(d.name) for d in self.dishes)

    def format_recipe_speech(self, dish_name: Optional[str] = None) -> str:
        """Python 直接生成可朗读的完整配方，数字和单位不经过 LLM。

        只播报调料阶段（腌制/调味汁/炒制/可选），主料与辅料不在这类
        「调料各多少」问题里重复；同一调料跨阶段出现时追加合计，
        便于核对分阶段用量与总量一致。
        """
        names = [dish_name] if dish_name else list(self.dish_names)
        blocks: List[str] = []
        for name in names:
            recipe = self.recipe_for(name)
            if recipe is None:
                continue
            scaled = self._scaled_for(recipe)
            main_name = (recipe.main_ingredients[0].name
                         if recipe.main_ingredients else "主料")
            if scaled.main_weight_used:
                head = (f"{recipe.dish_name}，按{scaled.main_weight_used:g}克"
                        f"{main_name}算。")
            else:
                head = (f"{recipe.dish_name}，按参考配方"
                        f"{recipe.base_main_weight_g:g}克{main_name}、"
                        f"{recipe.base_servings}人份算。")
            parts = [head]
            for stage, _ in recipe.stages():
                if stage in ("main", "optional_ingredient"):
                    continue
                rows = [it for it in scaled.items
                        if it.stage == stage
                        and it.item.name not in scaled.excluded]
                if not rows:
                    continue
                body = "、".join(
                    f"{it.item.name}{it.scaled_amount:g}"
                    f"{UNIT_LABEL.get(it.item.unit, it.item.unit)}"
                    for it in rows)
                parts.append(f"{STAGE_LABEL[stage]}：{body}。")
            multi = [(n, t) for n, t in scaled.totals.items()
                     if len(t.get("by_stage") or {}) > 1]
            if multi:
                body = "、".join(
                    f"{n}{t['amount']:g}"
                    f"{UNIT_LABEL.get(t['unit'], t['unit'])}"
                    for n, t in multi)
                parts.append(f"合计：{body}。")
            blocks.append("".join(parts))
        return "\n".join(blocks)

    def recipes_summary(self) -> str:
        """当前所有菜品的配方文本，注入给 LLM 直接引用。"""
        parts = []
        for name in self.dish_names:
            txt = self.format_recipe(name)
            if txt:
                parts.append(txt)
        return "\n\n".join(parts)

    # --------------------------------------------- 按需注入（v8r2 播报时机）
    _FULL_RECIPE_RE = re.compile(
        r"完整配方|完整用量|所有调料|全部调料|每一样|每样调料|分别需要"
        r"|都需要多少|全部用量|所有用料|全部用料|具体用量|详细说|列一下|清单"
        r"|哪些调料|什么调料|各多少|分别多少|各需要多少"
        r"|一共.{0,8}多少|总共.{0,8}多少|所有.{0,6}多少")
    _FOCUS_KEYS = ("糖", "盐", "醋", "油", "酒", "淀粉", "生粉", "椒",
                   "姜", "蒜", "葱", "酱", "抽", "粉", "水")
    # 只有出现这类询问意图，才认为用户是在问某样东西的用量
    # "那现在胡萝卜呢""白糖呢"这类省略式追问同样属于用量询问
    _QUANTITY_RE = re.compile(r"多少|几(?:克|毫升|勺)|用量|比例|多重|呢")

    def _scaled_for(self, recipe: Recipe):
        """按当前状态（实际重量/人数/忌口）从基准配方重算一次。"""
        weight = self._main_weight_for(recipe)
        excluded = list(dict.fromkeys(
            self.excluded_ingredients + self.allergies))
        return scale_recipe(recipe, main_weight_g=weight,
                            servings=self.servings, excluded=excluded)

    def recipe_index(self) -> str:
        """给 LLM 的配方索引：只说有没有、有没有实际重量，不给任何数字。"""
        if not self.dish_names:
            return ""
        lines = ["【配方库状态】后台已算好完整配方，但只有用户主动问到"
                 "某样东西时才说具体数字："]
        for name in self.dish_names:
            recipe = self.recipe_for(name)
            if recipe is None:
                lines.append(
                    f"- {name}：按你的烹饪常识正常指导即可；需要给用量时"
                    "用“大约、建议”这类自然表达。不要提后台有没有配方，"
                    "也不要要求用户确认菜名。")
                continue
            weight = self._main_weight_for(recipe)
            if weight:
                lines.append(
                    f"- {name}：有内置参考配方（未经实际烹饪验证），"
                    f"主料实际重量 {weight:g} 克，后台已按此换算。")
            else:
                lines.append(
                    f"- {name}：有内置参考配方（未经实际烹饪验证），"
                    "主料重量未知，后台按参考基准备着。")
        return "\n".join(lines)

    def _mentioned_items(self, text: str, scaled) -> List[Any]:
        """找出用户这句话里点名的食材/调料（名称包含 + 常用简称）。"""
        hits = []
        for it in scaled.items:
            name = it.item.name
            if name in text:
                hits.append(it)
                continue
            if any(k in text and k in name for k in self._FOCUS_KEYS):
                hits.append(it)
        return hits

    def format_recipe_focus(self, user_text: str) -> str:
        """按用户这句话决定注入多少配方数字。

        - 用户明确要完整配方 -> 全部明细（不因简洁原则拒绝主动索取）；
        - 用户问到某一两样 -> 只给这几样，禁止顺带播报其他用量；
        - 选菜、报重量、改重量、自由提问 -> 不注入任何数字。
        """
        text = (user_text or "").strip()
        if not text:
            return ""
        if self._FULL_RECIPE_RE.search(text):
            return self.recipes_summary()
        # 没有"多少/几克/用量"这类询问意图（选菜、报重量），不注入任何数字
        if not self._QUANTITY_RE.search(text):
            return ""
        # 问油温、火候、几成热属于温度问题，注入克数没有意义
        if re.search(r"成热|油温|火候|温度", text):
            return ""
        parts = []
        for name in self.dish_names:
            recipe = self.recipe_for(name)
            if recipe is None:
                continue
            # 菜名本身含食材名（"西红柿炒鸡蛋"含"鸡蛋"），先剔除菜名再匹配
            probe = text.replace(name, "")
            if not probe.strip():
                continue
            scaled = self._scaled_for(recipe)
            hits = self._mentioned_items(probe, scaled)
            if not hits:
                continue
            lines = [f"【{name}：用户本次问到的用量（后台已按配方算好）】"]
            for it in hits:
                unit = UNIT_LABEL.get(it.item.unit, it.item.unit)
                lines.append(f"{it.item.name}：{it.scaled_amount:g}{unit}")
            if scaled.reference:
                lines.append("（用户尚未提供主料重量，以上按参考基准换算）")
            lines.append("只回答用户问到的项目，不要顺便播报其他食材或调料。")
            parts.append("\n".join(lines))
        return "\n\n".join(parts)

    # ------------------------------------------------------------- 备菜流程（第九阶段）
    def _prep_targets(self):
        """当前各菜品按最新重量/忌口重算后的任务目标量。"""
        targets = []
        for dish in self.dishes:
            recipe = self.recipe_for(dish.name)
            if recipe is None:
                continue
            scaled = self._scaled_for(recipe)
            for it in scaled.items:
                targets.append((recipe.dish_name, it.stage, it.item.name,
                                it.scaled_amount, it.item.unit))
        return targets

    def start_prep(self, preserve: bool = False) -> Optional[str]:
        """构建集中备菜任务清单并返回第一句指导。

        preserve=True 用于备菜途中新增菜品：保留已完成任务的实际加入量。
        """
        if not self.prep_config.get("enabled", True) or not self.dishes:
            return None
        known: Dict[str, float] = {}
        for key, info in self.ingredient_weights.items():
            grams = info.get("grams") if isinstance(info, dict) else info
            if grams:
                known[key] = float(grams)
        inputs = []
        for dish in self.dishes:
            recipe = self.recipe_for(dish.name)
            if recipe is None:
                continue
            inputs.append((recipe.dish_name, recipe, self._scaled_for(recipe)))
        if not inputs:
            self.prep_error = "没有可用配方，跳过备菜清单，直接由对话指导。"
            return None
        tasks = build_prep_plan(inputs, known_weights=known,
                                missing=self.missing_ingredients,
                                config=self.prep_config,
                                optional_confirmed=self.optional_confirmed)
        if not tasks:
            self.prep_error = "备菜任务生成失败，请检查菜名和材料。"
            return None
        old = self.prep
        controller = PrepController(tasks, config=self.prep_config,
                                    on_weight=self._prep_set_weight,
                                    on_missing=self._prep_add_missing)
        if preserve and old is not None:
            self._prep_merge(old, controller)
        # 开火闸门的数据源：每道菜的配方、缩放用量、尚未解决的食材
        unresolved = list(self.missing_ingredients)
        controller.attach_checklists(
            [(name, recipe, scaled, unresolved)
             for name, recipe, scaled in inputs])
        self.prep = controller
        self.ready_for_preparation = True
        self._sync_prep_stage()
        # 不在这里标记 greeted：同一轮 handle_prep_turn 会返回第一句指导
        return self.prep.initial_speech()

    _OPT_YES_RE = re.compile(r"有|要|用|加|放|来点|来一点|可以|也行")
    _OPT_NO_RE = re.compile(r"没有|没买|不吃|不要|不用|别放|不放|"
                            r"不想要|忌口|过敏|禁止|不能")

    def _optional_names(self) -> List[str]:
        """当前菜品的可选辅料（配方原文名）。"""
        names: List[str] = []
        for dish in self.dishes:
            recipe = self.recipe_for(dish.name)
            if recipe is None:
                continue
            names.extend(it.name for it in recipe.optional_ingredients)
        banned = (self.disliked_ingredients + self.allergies
                  + self.excluded_ingredients)
        return [n for n in dict.fromkeys(names)
                if not any(b and (b in n or n in b) for b in banned)]

    @staticmethod
    def _alias_hit(name: str, text: str) -> bool:
        """「水发黑木耳」也要能被「木耳 / 黑木耳」命中。"""
        if not name or not text:
            return False
        if name in text:
            return True
        bare = name.replace("水发", "").replace("干", "")
        candidates = {bare, bare.replace("黑", ""), bare.replace("黄", "")}
        return any(len(c) >= 2 and c in text for c in candidates)

    def _note_optional_choices(self, clauses: List[str],
                               facts: Dict[str, Any]) -> None:
        """可选辅料三态：确认使用 / 明确没有 / 明确不要。

        只有确认使用的才进入备菜任务；没提到的保持未确认，默认不加，
        也不会为了确认每一种辅料反复反问。
        """
        for name in self._optional_names():
            for clause in clauses:
                if not self._alias_hit(name, clause):
                    continue
                if self._OPT_NO_RE.search(clause):
                    if name not in self.missing_ingredients:
                        self.missing_ingredients.append(name)
                    if name in self.optional_confirmed:
                        self.optional_confirmed.remove(name)
                    facts.setdefault("optional_rejected", []).append(name)
                elif self._OPT_YES_RE.search(clause):
                    if name not in self.optional_confirmed:
                        self.optional_confirmed.append(name)
                    facts.setdefault("optional_confirmed", []).append(name)

    def ingredient_intro(self) -> str:
        """选菜阶段一次性说清的可选辅料。

        备菜任务只从同一个配方数据里生成，保证「介绍过的」
        「用户确认的」「实际备菜的」三者一致，不会突然冒出冬笋。
        """
        names: List[str] = []
        for dish in self.dishes:
            recipe = self.recipe_for(dish.name)
            if recipe is None:
                continue
            scaled = self._scaled_for(recipe)
            names.extend(it.item.name for it in scaled.items
                         if it.stage == "optional_ingredient"
                         and it.item.name not in scaled.excluded)
        # 用户已经表态的不再追问：确认要的已经排进清单，明确没有的不再提
        decided = set(self.optional_confirmed) | set(self.missing_ingredients)
        names = [n for n in dict.fromkeys(names) if n not in decided]
        # 忌口 / 过敏 / 明确禁用：任何环节都不再主动推荐
        banned = (self.disliked_ingredients + self.allergies
                  + self.excluded_ingredients)
        names = [n for n in names
                 if not any(b and (b in n or n in b) for b in banned)]
        if not names:
            return ""
        # 可选辅料默认不进备菜清单，所以这里只说「可以加」
        return ("还可以加" + "、".join(names)
                + "，想加就说一声，我再排进备菜清单。")

    def _supplement_speech(self, supplements: List[Dict[str, Any]]) -> str:
        """已完成食材按新目标量算差额：保留已准备的量，只提示补差。"""
        parts: List[str] = []
        for s in supplements:
            unit = UNIT_LABEL.get(s.get("unit", "g"), s.get("unit", "g"))
            head = (f"{s['ingredient']}之前准备了{s['actual']:g}{unit}，"
                    f"新的目标量是{s['target']:g}{unit}，"
                    f"还差{s['delta']:g}{unit}")
            if s.get("optional"):
                parts.append(head + "，补一点也行，不补也可以。")
            else:
                parts.append(head + "，待会儿补上就行。")
        return "".join(parts)

    def _prep_merge(self, old: PrepController, new: PrepController) -> None:
        old_map = {(t.dish_name, t.stage, t.ingredient, t.kind): t
                   for t in old.tasks if t.status in ("completed", "skipped")}
        for t in new.tasks:
            prev = old_map.get((t.dish_name, t.stage, t.ingredient, t.kind))
            if prev:
                t.status = prev.status
                t.actual_amount = prev.actual_amount
                t.note = prev.note
        new.paused = old.paused

    def _sync_prep_stage(self) -> None:
        """备菜细分进度只同步为参考，不改变三阶段，也不代替用户授权。"""
        if self.prep is None:
            return
        if self.current_stage == Stage.IDLE:
            self.current_stage = Stage.PREPARATION
        # 用户已开始备菜：清单是否走完只作为参考，不再是门槛
        self.ready_for_preparation = True

    def handle_prep_turn(self, text: str) -> Optional[str]:
        """【已停用】旧备菜指令入口，仅供内部任务测试调用。

        对话链路不再调用本方法：普通烹饪对话一律交给 DeepSeek。
        """
        if self.prep is not None and self.prep.finished \
                and LEAK_RE.search(text) and not DIRECT_COOK_RE.search(text):
            # 用户指出有遗漏：退回待办状态，指出缺什么
            self.prep.finished = False
            self.prep.user_confirmed_ready = False
            for task in self.prep.tasks:
                if task.kind == "check" and task.status == COMPLETED:
                    task.status = PENDING
            return "好，我们把漏掉的补上。" + self.prep.requirements_speech()
        if self.prep is None:
            # 流程失控防护：菜没对应到配方时，绝不放任 LLM 指导开火
            if self.dishes and COOKING_REQ_RE.search(text) \
                    and not KNOWLEDGE_Q_RE.search(text):
                msg = "这道菜还没对应到具体配方，先把菜名和材料确认好。"
                if self.dish_names:
                    msg += f"你说的是「{self.dish_names[-1]}」吗？"
                return msg
            return None
        if self.prep.finished:
            if COOKING_REQ_RE.search(text) and not self.prep.can_start_cooking():
                return self.prep.requirements_speech()
            return None
        if not self.prep.greeted:
            self.prep.greeted = True
            # 首句也要尊重控制指令：「开始炒吧」必须被闸门拦下，
            # 不能被「先介绍食材 + 第一句指导」吞掉。
            probe = self.prep.handle_command(text)
            if probe.handled:
                self._sync_prep_stage()
                return probe.speech
            self._sync_prep_stage()
            speech = self.prep.initial_speech()
            intro = self.ingredient_intro()
            return f"{intro}{speech}" if intro else speech
        named = self._named_main_weight(text)
        pause_intent = bool(PAUSE_RE.search(text))
        if named is not None:
            name, grams = named
            cur = self.prep.current()
            same = (cur is not None and cur.kind in ("weigh", "side")
                    and self._canon_for_match(cur.ingredient)
                    == self._canon_for_match(name))
            if same and not pause_intent:
                ok, speech = self.prep.on_reading(
                    SimpleNamespace(value=grams, unit="g"))
                if ok:
                    self._sync_prep_stage()
                    return speech
            # 一句话里同时出现暂停和改重量：两件事都要生效，不能只做第一件
            correction = bool(CORRECTION_RE.search(text))
            supplements = self._commit_weight(name, grams, {}) or []
            if correction:
                # 「我看错了，实际上有300克」是纠正原实际重量，不是追加目标：
                # 已称主料直接改为该实际值，不再提示补加差额。
                self._apply_weight_correction(name, grams)
                supplements = [d for d in supplements
                               if self._canon_for_match(d.get("ingredient", ""))
                               != self._canon_for_match(name)]
            self._sync_prep_stage()
            parts: List[str] = []
            if pause_intent:
                self.prep.paused = True
                parts.append("好，先停一下，刚才这一组保持不动。")
            if correction:
                parts.append(f"好，主料按实际{grams:g}克记，不用补加。")
            else:
                parts.append(f"主料按{grams:g}克重新算，已经备好的不动，"
                             "剩下的按新用量来。")
            parts.append(self._supplement_speech(supplements)
                         if supplements else self.prep.current_speech())
            return "".join(parts)
        reply = self.prep.handle_command(text)
        if reply.handled:
            if reply.action == "cancel":
                self.prep = None
                self.ready_for_preparation = False
                self.current_stage = Stage.PREPARATION
                return reply.speech
            self._sync_prep_stage()
            return reply.speech
        reading = parse_weight_text(text)
        if reading is not None:
            ok, speech = self.prep.on_reading(reading)
            if ok:
                self._sync_prep_stage()
                return speech
        return None

    def _named_main_weight(self, text: str) -> Optional[Tuple[str, float]]:
        """提取句中「主料名 + 重量」，用于备菜途中纠正实际重量。

        只有明确点名当前菜品主料才返回；没有点名的普通读数仍交给当前任务。
        """
        for m in WEIGHT_REV_RE.finditer(text):
            name = _clean_weight_name(m.group(1))
            val = parse_number(m.group(2))
            unit = m.group(3)
            if name and val and unit in UNIT_GRAMS and self._is_dish_main(name):
                return name, val * UNIT_GRAMS[unit]
        for m in WEIGHT_FWD_RE.finditer(text):
            name = _clean_weight_name(m.group(3))
            val = parse_number(m.group(1))
            unit = m.group(2)
            if name and val and unit in UNIT_GRAMS and self._is_dish_main(name):
                return name, val * UNIT_GRAMS[unit]
        return None

    def _apply_weight_correction(self, name: str, grams: float) -> None:
        """纠正已称主料的实际重量：只改实际值，不产生补差提示。"""
        if self.prep is None:
            return
        canon = self._canon_for_match(name)
        for t in self.prep.tasks:
            if t.kind != "weigh":
                continue
            if self._canon_for_match(t.ingredient) != canon:
                continue
            if t.status == "completed":
                t.actual_amount = round(float(grams), 1)
                t.note = f"实际重量已纠正为{grams:g}克"

    def _prep_set_weight(self, dish: str, ingredient: str, grams: float) -> None:
        """称重任务完成后把主料实际重量写回记忆并重算剩余任务。"""
        if self._is_dish_main(ingredient):
            # 统一提交路径：同义名归并到已有重量键，并只重算未完成任务
            self._commit_weight(ingredient, grams, {}, source="weighed")

    def _prep_add_missing(self, dish: str, ingredient: str) -> None:
        if ingredient and ingredient not in self.missing_ingredients:
            self.missing_ingredients.append(ingredient)

    def _prep_replan(self) -> List[Dict[str, Any]]:
        if self.prep is not None and not self.prep.finished:
            return self.prep.replan(self._prep_targets())
        return []

    # ------------------------------------------------------------- 规则解析
    def _accept_dish(self, raw: Any, facts: Dict[str, Any]) -> str:
        """菜名入口统一走语义标准化；口味词一律拒绝。"""
        name = _valid_dish_name(raw) if isinstance(raw, str) else ""
        if not name or name in TASTE_WORDS:
            return ""
        std, conf = normalize_dish_name(name, self.available_ingredients)
        if std != name:
            facts.setdefault("dish_corrected", []).append(
                {"from": name, "to": std})
        if conf == 0.0 and std not in self.recipes:
            facts["dish_uncertain"] = std
        return std

    def materials_overview(self, dish_name: str = "") -> str:
        """材料确认节点用：只报名字，不报克数；忌口/禁用一律剔除。"""
        recipe = self.recipe_for(
            dish_name or (self.dish_names[-1] if self.dishes else ""))
        if recipe is None:
            return ""
        mains = [it.name for it in recipe.main_ingredients
                 if it.name not in self.excluded_ingredients]
        others: List[str] = []
        for _stage, items in recipe.stages():
            for it in items:
                if it.name in mains or it.name in self.excluded_ingredients:
                    continue
                if it.name not in others:
                    others.append(it.name)
        parts = []
        if mains:
            parts.append("主料是" + "、".join(mains))
        if others:
            parts.append("还要用到" + "、".join(others[:8]))
        if not parts:
            return ""
        return "这道菜" + "，".join(parts)

    def ingest(self, text: str) -> Dict[str, Any]:
        """解析一条用户输入，更新状态。返回本轮抽取到的事实（便于测试/日志）。"""
        text = (text or "").strip()
        facts: Dict[str, Any] = {"text": text, "raw_text": text}
        if not text:
            return facts
        self._user_confirmed_now = False
        stage_before = self.current_stage

        # 0) 问句只回答、不记事实；混合句按短句分别处理
        clauses = _clauses(text)
        fact_clauses = [c for c in clauses if not _is_query_clause(c)]
        if len(fact_clauses) != len(clauses):
            facts["query_clauses"] = [c for c in clauses if _is_query_clause(c)]
        if not fact_clauses:
            facts["query_only"] = True
        # 纯查询不产生事实；用占位串让后面的解析器自然空转，阶段逻辑仍可执行
        fact_text = "，".join(fact_clauses) or " "

        # 1) 换菜 / 加菜 / 新菜名
        changed = DISH_CHANGE_RE.search(fact_text)
        added = DISH_ADD_RE.search(fact_text)
        new_dish = None
        if changed:
            new_dish = self._accept_dish(changed.group(1), facts)
            if new_dish:
                self.dishes = [Dish(name=new_dish)]
                facts["dish_replaced"] = new_dish
        elif added:
            name = self._accept_dish(added.group(1), facts)
            if name and name not in self.dish_names:
                self.dishes.append(Dish(name=name))
                facts["dish_added"] = name
        else:
            verb = DISH_VERB_RE.search(fact_text)
            if verb:
                # 只接受能通过校验的菜名，避免把整句自然语言当菜名
                name = self._accept_dish(verb.group(1), facts)
                if name:
                    parts = [p for p in SEP_RE.split(name) if len(p) >= 2]
                    for p in parts:
                        p = self._accept_dish(p, facts)
                        if p and p not in self.dish_names:
                            self.dishes.append(Dish(name=p))
                            facts.setdefault("dish_added", p)
                    new_dish = parts[0] if parts else None

        if facts.get("dish_replaced") and self.prep is not None:
            # 备菜途中换菜：旧任务清单作废，回到用料确认，避免按旧配方继续
            self.prep = None
            self.ready_for_preparation = False
            self.current_stage = Stage.PREPARATION

        # 2) 做法（只标注最新菜品）
        for m in METHODS:
            if m in fact_text and self.dishes:
                self.cooking_method = m
                self.dishes[-1].method = m
                facts["method"] = m
                break

        # 3) 人数
        srv = SERVINGS_RE.search(text)
        if srv:
            n = parse_number(srv.group(1))
            if n:
                add_person = re.search(r"(?:再|多|又|增加|加)\s*(?:一|1)\s*个?人", text)
                if add_person and self.servings:
                    self.servings = int(self.servings + 1)
                    facts["servings"] = self.servings
                elif not re.search(r"(?:每|一)\s*个?人", text):
                    self.servings = int(n)
                    facts["servings"] = self.servings

        # 3.5) 口味偏好：单独记录，不进菜名、不进食材。
        # ASR 常把问句和陈述连在一起（"加多少盐呢我爱吃甜口的"），
        # 子句可能整体被判成查询，因此扫描完整原文；不吃/不要等否定不写入。
        _neg_taste = bool(re.search(
            r"不吃辣|不要辣|不能吃辣|别放辣|不来辣|不吃甜|不要甜|别放甜", text))
        for m in TASTE_RE.finditer(text):
            tok = m.group(0)
            if tok in ("爱吃辣", "想吃辣", "喜欢辣", "能吃辣", "要吃辣",
                       "来点辣", "辣一点"):
                tok = "辣"
            if _neg_taste and tok in ("辣", "甜口", "麻辣", "微辣", "酸甜"):
                continue
            if tok not in self.taste_preferences:
                self.taste_preferences.append(tok)
                facts.setdefault("taste_preferences", []).append(tok)

        # 3.6) 按数量描述食材：记数量、单位、估算重量和计量来源
        for m in QTY_RE.finditer(fact_text):
            q_raw, unit, raw_name = m.group(1), m.group(2), m.group(3)
            name = _clean_ingredient_token(raw_name)
            if not name:
                continue
            name = QTY_NAME_ALIAS.get(name, name)
            if not _valid_ingredient(name):
                continue
            if not (is_known_ingredient(name) or self._recipe_has_ingredient(name)):
                continue
            if q_raw == "半":
                qty = 0.5
            elif q_raw.isdigit():
                qty = float(q_raw)
            elif q_raw in CN_NUM:
                qty = float(CN_NUM[q_raw])
            else:
                continue
            est = EST_UNIT_GRAMS.get(name)
            if name == "大蒜" and unit == "瓣":
                est = 5
            if est is not None:
                est = round(qty * est, 1)
            entry = {"quantity": qty, "quantity_unit": unit,
                     "estimated_weight_g": est, "actual_weight_g": None,
                     "weight_source": "estimated_by_count" if est
                     else "count_only"}
            self.ingredient_qty[name] = entry
            facts.setdefault("quantities", {})[name] = entry
            if name not in self.available_ingredients:
                self.available_ingredients.append(name)
                facts.setdefault("available", []).append(name)

        # 3.7) 「材料买齐了」：把配方里认识的食材补进可用清单
        if BUY_DONE_RE.search(fact_text) and self.dishes:
            for d in self.dishes:
                recipe = self.recipe_for(d.name)
                if recipe is None:
                    continue
                for _stage, items in recipe.stages():
                    for it in items:
                        nm = it.name
                        if nm in self.excluded_ingredients:
                            continue
                        if nm not in self.available_ingredients and (
                                is_known_ingredient(nm)
                                or self._recipe_has_ingredient(nm)):
                            self.available_ingredients.append(nm)
                            facts.setdefault("available", []).append(nm)

        # 4) 重量：先「N单位+食材」，再「食材+N单位」，重叠区间跳过
        spans = []
        for m in WEIGHT_FWD_RE.finditer(fact_text):
            name = _clean_weight_name(m.group(3))
            val = parse_number(m.group(1))
            if not name or not val or val <= 0 or val > 100000:
                continue
            spans.append(m.span())
            self._set_weight(name, val * UNIT_GRAMS[m.group(2)], facts)
        for m in WEIGHT_REV_RE.finditer(fact_text):
            if any(m.start() < e and s < m.end() for s, e in spans):
                continue
            name = _clean_weight_name(m.group(1))
            val = parse_number(m.group(2))
            if not name or not val or val <= 0 or val > 100000:
                continue
            self._set_weight(name, val * UNIT_GRAMS[m.group(3)], facts)

        # 5) 明确的库存/忌口/过敏/禁用/加料
        # 按短句逐段判定："我不吃葱而且没有胡萝卜" 必须拆成两条语义
        for clause in fact_clauses:
            for key, pat in PATTERNS.items():
                for m in pat.finditer(clause):
                    for tok in _tokens(clause, m):
                        if key == "extra" and (tok in ("一个人", "人", "个人")
                                               or tok.endswith("个人")):
                            continue
                        raw_tok = tok
                        tok = _clean_ingredient_token(tok)
                        if not tok:
                            continue
                        if tok != raw_tok.strip():
                            facts.setdefault("normalized", {})[raw_tok] = tok
                        self._record(key, tok, facts)

        # 5.5) 可选辅料：只有明确说「有/加」才排进备菜清单
        if self.dishes:
            self._note_optional_choices(fact_clauses, facts)

        # 5.9) 反馈：上一轮已经进入 FEEDBACK，这句话就是评价，直接落盘
        if stage_before == Stage.FEEDBACK and fact_text.strip():
            entry = self.record_feedback(text)
            if entry:
                facts["feedback"] = entry

        # 6) 关键阶段：开火授权 / 烹饪完成 / 备菜
        if self.current_stage == Stage.COOKING and COOK_DONE_RE.search(text) \
                and not _is_query_clause(text):
            self._user_done_now = True
            self._set_stage(Stage.FEEDBACK, facts)
        else:
            authorized = False
            if self.current_stage == Stage.PREPARATION and self.dishes:
                if _is_query_clause(text) or COOK_NEG_RE.search(text):
                    authorized = False
                elif COOK_AUTH_RE.search(text):
                    authorized = True
                elif self._assistant_asked_cooking and COOK_AFFIRM_RE.match(text):
                    authorized = True
            if authorized:
                self.cooking_authorized = True
                if self._set_stage(Stage.COOKING, facts, authorized=True):
                    facts["cooking_authorized"] = True
                    self._assistant_asked_cooking = False

        if not fact_text.strip() and not SUBSTITUTION_RE.search(text):
            pass
        elif self.current_stage in (Stage.COOKING, Stage.FEEDBACK):
            # 已开火或已进入反馈：普通陈述不得把阶段打回备菜
            pass
        elif CONFIRM_RE.search(text) and self.dishes:
            self.ready_for_preparation = True
            self._user_confirmed_now = True
            self._set_stage(Stage.PREPARATION, facts)
            # 备菜清单只作参考进度，不接管对话、不作为开火前置条件
            if START_PREP_RE.search(text) and self.prep is None:
                if self.start_prep() is not None:
                    facts["prep_started"] = True
        elif SUBSTITUTION_RE.search(text):
            self._set_stage(Stage.PREPARATION, facts)
        elif new_dish or self.dishes:
            self._set_stage(Stage.PREPARATION, facts)
        else:
            self._set_stage(Stage.IDLE, facts)

        self._dedupe()
        return facts

    def _canon_for_match(self, name: str) -> str:
        """匹配用标准名：ASR 纠正 + 固定别名 + 菜品上下文下的泛指肉名。

        只有当前菜品的主料能唯一确定时，才把"猪肉/牛肉"归一到具体部位；
        否则保持原话，避免无条件把所有猪肉当成猪里脊。
        """
        fixed = _fix_asr((name or "").strip())
        name = UNCONDITIONAL_ALIASES.get(fixed, fixed)
        base = GENERIC_MEAT.get(name)
        if not base or not self.dishes:
            return name
        mains: List[str] = []
        for dish in self.dishes:
            recipe = self.recipe_for(dish.name)
            if recipe:
                mains.extend(it.name for it in recipe.main_ingredients)
        hits = [m for m in dict.fromkeys(mains) if base in m]
        return hits[0] if len(hits) == 1 else name

    def _resolve_weight_key(self, name: str) -> str:
        """同一食材的不同叫法归到已有重量键；没有则沿用用户原话。"""
        name = (name or "").strip()
        canon = self._canon_for_match(name)
        for key in self.ingredient_weights:
            if self._canon_for_match(key) == canon:
                return key
        return name

    def _recipe_has_ingredient(self, name: str) -> bool:
        """名字是否出现在当前菜品配方里（含主料/辅料/调料）。"""
        canon = self._canon_for_match(name)
        for dish in self.dishes:
            recipe = self.recipe_for(dish.name)
            if not recipe:
                continue
            for _, items in recipe.stages():
                for item in items:
                    if self._canon_for_match(item.name) == canon:
                        return True
        return False

    def _set_weight(self, name: str, grams: float, facts: Dict) -> None:
        # 同一食材的不同叫法必须落到同一个键：先"猪里脊 200 克"、
        # 后"实际上是 300 克猪肉"应覆盖原值，不能并存两个重量。
        # 保留用户第一次说出的名称，只合并、不强行改名。
        name = _clean_ingredient_token(name)
        if not name or not _valid_ingredient(name):
            return
        if not is_known_ingredient(name) and not self._recipe_has_ingredient(name):
            # 无法确认的名字先挂起，等语义补丁或后续轮次校验
            self._add_pending("weight", name, grams, facts)
            return
        self._commit_weight(name, grams, facts)

    def _commit_weight(self, name: str, grams: float, facts: Dict,
                       source: str = "user_stated") -> List[Dict[str, Any]]:
        name = self._resolve_weight_key(name)
        entry = self.ingredient_weights.get(name, {})
        old_source = str(entry.get("source") or "")
        if old_source and _SOURCE_RANK.get(source, 2) < _SOURCE_RANK.get(old_source, 2):
            # 估算/参考值永远不覆盖用户口述或实测重量
            facts.setdefault("weight_kept", {})[name] = entry.get("grams")
            return []
        entry["grams"] = round(grams, 1)
        entry["source"] = source
        self.ingredient_weights[name] = entry
        if name not in self.available_ingredients:
            self.available_ingredients.append(name)
        facts.setdefault("weights", {})[name] = round(grams, 1)
        # 备菜途中改重量：只重算未完成任务，已完成任务保留实际加入量；
        # 返回已完成任务的补差提示，避免让用户把已经放进去的倒出来重称。
        if self.prep is not None and not self.prep.finished:
            # 用户补充的实际重量同步到称重任务，清单随之刷新，
            # 不再出现「已提供重量却仍要求称重」
            self._sync_prep_weigh(name, grams)
            return self._prep_replan()
        return []

    def _sync_prep_weigh(self, name: str, grams: float) -> None:
        """用户补充实际重量时，补填称重任务缺失的实测值。

        只补 completed 且 actual_amount 为空的任务（如批量确认后补称），
        让检查清单随之刷新；已有实测值不覆盖——物理上已加入的量不变，
        差额由 _prep_replan 重算；pending 任务也不被口头重量自动完成。
        估算重量（按数量换算）不会进入这里，不会被记成实测称重结果。
        """
        if self.prep is None:
            return
        canon = self._canon_for_match(name)
        for t in self.prep.tasks:
            if t.kind != "weigh" or t.status != "completed":
                continue
            if self._canon_for_match(t.ingredient) != canon:
                continue
            if t.actual_amount is not None:
                continue
            t.actual_amount = round(float(grams), 1)
            t.note = f"实际重量{grams:g}克"

    def _add_pending(self, kind: str, name: str, grams, facts: Dict,
                     slot: str = "") -> None:
        """挂起候选事实：不写正式记忆，只留待语义补丁校验。"""
        name = (name or "").strip()
        if not name:
            return
        for cand in self.pending_candidates:
            if cand["kind"] == kind and cand["name"] == name:
                if grams is not None:
                    cand["grams"] = round(float(grams), 1)
                facts.setdefault("pending", []).append(dict(cand))
                return
        cand = {"kind": kind, "name": name,
                "grams": round(float(grams), 1) if grams is not None else None,
                "slot": slot}
        self.pending_candidates.append(cand)
        if len(self.pending_candidates) > 8:
            self.pending_candidates = self.pending_candidates[-8:]
        facts.setdefault("pending", []).append(dict(cand))

    def _record(self, key: str, tok: str, facts: Dict) -> None:
        # 规则抽取与 LLM 补丁统一标准化：同音纠正 + 菜品上下文归一
        tok = _clean_ingredient_token(tok)
        if not tok or not _valid_ingredient(tok):
            return
        # 词表与菜谱都不能确认的名字先挂起，不写正式记忆
        if not is_known_ingredient(tok) and not self._recipe_has_ingredient(tok):
            self._add_pending("ingredient", tok, None, facts, slot=key)
            return
        tok = self._canon_for_match(tok)
        if not tok:
            return
        mapping = {
            "missing": self.missing_ingredients,
            "available": self.available_ingredients,
            "disliked": self.disliked_ingredients,
            "excluded": self.excluded_ingredients,
            "allergy": self.allergies,
            "extra": self.extra_ingredients,
        }
        bucket = mapping[key]
        # 过敏即禁用：同时进入 excluded，确保任何替代方案都不会使用
        if key == "allergy" and tok not in self.excluded_ingredients:
            self.excluded_ingredients.append(tok)
        if tok not in bucket:
            bucket.append(tok)
            facts.setdefault(key, []).append(tok)
        # 「没有X」与「有X」互斥：以最新表达为准
        if key == "missing":
            for b in (self.available_ingredients, self.confirmed_ingredients):
                if tok in b:
                    b.remove(tok)
        if key in ("available", "confirmed"):
            if tok in self.missing_ingredients:
                self.missing_ingredients.remove(tok)

    def _set_stage(self, stage: Stage, facts: Dict,
                   authorized: bool = False) -> bool:
        """关键阶段迁移。COOKING 必须有用户授权，FEEDBACK 必须有完成表达。"""
        if stage == self.current_stage:
            return True
        if stage == Stage.COOKING and not (authorized and self.cooking_authorized):
            facts["stage_rejected"] = stage.value
            return False
        if stage == Stage.FEEDBACK and not self._user_done_now:
            facts["stage_rejected"] = stage.value
            return False
        if stage in _ALLOWED.get(self.current_stage, set()):
            self.current_stage = stage
            facts["stage"] = stage.value
            return True
        facts["stage_rejected"] = stage.value
        return False

    def _dedupe(self) -> None:
        def uniq(seq):
            seen, out = set(), []
            for x in seq:
                if x not in seen:
                    seen.add(x)
                    out.append(x)
            return out
        for attr in ("available_ingredients", "missing_ingredients",
                     "unknown_ingredients", "disliked_ingredients",
                     "allergies", "excluded_ingredients", "extra_ingredients",
                     "confirmed_ingredients"):
            setattr(self, attr, uniq(getattr(self, attr)))

    def _dedupe_weights(self) -> None:
        """按匹配用标准名合并重复重量键（加载/补丁后的安全网）。"""
        merged: Dict[str, Dict[str, Any]] = {}
        for key, info in self.ingredient_weights.items():
            canon = self._canon_for_match(key)
            if any(self._canon_for_match(k) == canon for k in merged):
                continue
            merged[key] = info
        self.ingredient_weights = merged

    def _is_dish_main(self, name: str) -> bool:
        canon = self._canon_for_match(name)
        for dish in self.dishes:
            recipe = self.recipe_for(dish.name)
            if not recipe:
                continue
            for item in recipe.main_ingredients:
                if self._canon_for_match(item.name) == canon:
                    return True
        return False

    def _reconcile_candidates(self, patch: Dict[str, Any],
                              applied: Dict[str, Any]) -> None:
        """用 LLM 语义补丁校验挂起候选。

        只有三条同时满足才归并：候选名不是已知食材、补丁名是当前菜品
        主料、重量一致。同重量不能单独作为合并依据。
        """
        weights = patch.get("weights") or {}
        if not isinstance(weights, dict) or not self.pending_candidates:
            return
        for cand in list(self.pending_candidates):
            if cand.get("kind") != "weight" or not cand.get("grams"):
                continue
            for pname, w in weights.items():
                grams = w.get("grams") if isinstance(w, dict) else w
                if not isinstance(grams, (int, float)):
                    continue
                if abs(float(grams) - float(cand["grams"])) > 0.6:
                    continue
                canon = self._canon_for_match(str(pname))
                if not is_known_ingredient(canon) or not self._is_dish_main(canon):
                    continue
                self._commit_weight(canon, float(grams), {})
                applied.setdefault("resolved_candidates", []).append(
                    {"from": cand["name"], "to": canon,
                     "grams": round(float(grams), 1)})
                for other in list(self.pending_candidates):
                    if other.get("name") == cand["name"]:
                        self.pending_candidates.remove(other)
                break

    # ------------------------------------------------------------- LLM 补丁
    def _weight_justified(self, name: str, grams: float,
                          user_text: str) -> bool:
        """补丁重量必须能在用户这句话里找到依据。"""
        if _weight_number_in_text(grams, user_text, name):
            return True
        # 同重量的挂起候选（ASR 变体）说明这个重量确实是用户说的
        for cand in self.pending_candidates:
            if cand.get("grams") is not None and \
                    abs(float(cand["grams"]) - grams) < 0.5:
                return True
        # 已有同值重量：补丁只是重复确认，不产生新事实
        entry = self.ingredient_weights.get(self._resolve_weight_key(name))
        if entry and abs(float(entry.get("grams", 0)) - grams) < 0.5:
            return True
        return False

    def apply_patch(self, patch: Optional[Dict[str, Any]],
                    user_text: str = "") -> Dict[str, Any]:
        """合并 LLM 输出的 [[STATE]] 增量补丁。规则轨道优先，非法迁移丢弃。

        user_text 用于核对补丁里的重量：模型不得凭空新增用户没说过的数字。
        """
        applied: Dict[str, Any] = {}
        if not isinstance(patch, dict):
            return applied

        # 先用本轮语义补丁校验挂起候选（不增加额外 LLM 请求）
        self._reconcile_candidates(patch, applied)

        for name in patch.get("add_dishes") or []:
            std = self._accept_dish(name, applied) \
                if isinstance(name, str) else ""
            if std and std not in self.dish_names:
                self.dishes.append(Dish(name=std))
                applied.setdefault("add_dishes", []).append(std)
        for name in patch.get("remove_dishes") or []:
            before = len(self.dishes)
            self.dishes = [d for d in self.dishes if d.name != name]
            if len(self.dishes) != before:
                applied.setdefault("remove_dishes", []).append(name)
        if isinstance(patch.get("method"), str) and patch["method"]:
            self.cooking_method = patch["method"]
            if self.dishes:
                self.dishes[-1].method = patch["method"]
            applied["method"] = patch["method"]
        if isinstance(patch.get("servings"), int) and patch["servings"] > 0:
            self.servings = patch["servings"]
            applied["servings"] = self.servings

        field_map = {
            "available": self.available_ingredients,
            "missing": self.missing_ingredients,
            "unknown": self.unknown_ingredients,
            "disliked": self.disliked_ingredients,
            "allergies": self.allergies,
            "excluded": self.excluded_ingredients,
            "extra": self.extra_ingredients,
        }
        for key, bucket in field_map.items():
            for tok in patch.get(key) or []:
                if not isinstance(tok, str):
                    continue
                tok = _clean_ingredient_token(tok)
                if not tok or not _valid_ingredient(tok):
                    continue
                # 补丁里的未知名字同样先挂起，不直接写入正式记忆
                if not is_known_ingredient(tok) and \
                        not self._recipe_has_ingredient(tok):
                    self._add_pending("ingredient", tok, None, applied, slot=key)
                    continue
                if key == "allergies" and tok not in self.excluded_ingredients:
                    self.excluded_ingredients.append(tok)
                if tok not in bucket:
                    bucket.append(tok)
                    applied.setdefault(key, []).append(tok)

        for name, w in (patch.get("weights") or {}).items():
            name = _clean_ingredient_token(str(name))
            if not _valid_ingredient(name):
                continue
            grams = w.get("grams") if isinstance(w, dict) else w
            if not isinstance(grams, (int, float)) or not 0 < grams < 100000:
                continue
            if not self._weight_justified(name, float(grams), user_text):
                # 模型不得凭空增加“真实重量”
                applied.setdefault("rejected_weights", []).append(name)
                continue
            if not is_known_ingredient(name) and \
                    not self._recipe_has_ingredient(name):
                self._add_pending("weight", name, float(grams), applied, slot="patch")
                continue
            name = self._resolve_weight_key(name)
            self._commit_weight(name, float(grams), applied, source="user_stated")
            applied.setdefault("weights", {})[name] = round(float(grams), 1)

        for sub in patch.get("substitutions") or []:
            if not isinstance(sub, dict):
                continue
            src = str(sub.get("from", "")).strip()
            dst = str(sub.get("to", "")).strip()
            if not src or not dst:
                continue
            # 安全闸门：任何替代不得涉及过敏/禁用食材
            if src in self.allergies or dst in self.allergies or \
                    src in self.excluded_ingredients or dst in self.excluded_ingredients:
                applied.setdefault("rejected_substitutions", []).append(sub)
                continue
            self.substitutions.append(dict(sub))
            applied.setdefault("substitutions", []).append(dict(sub))

        for tok in patch.get("confirmed") or []:
            if isinstance(tok, str) and tok.strip() and tok.strip() not in self.confirmed_ingredients:
                self.confirmed_ingredients.append(tok.strip())
                applied.setdefault("confirmed", []).append(tok.strip())

        stage = patch.get("stage")
        if isinstance(stage, str):
            try:
                target = Stage(stage)
            except ValueError:
                target = LEGACY_STAGE_MAP.get(stage)
            if target is not None:
                # 补丁只能提出建议：进入 COOKING 仍要求本轮用户已授权，
                # 进入 FEEDBACK 仍要求本轮用户已表示做完。
                self._set_stage(target, applied, authorized=True)

        self._dedupe()
        return applied

    # ------------------------------------------------------------- 收尾
    def end_turn(self) -> None:
        """一轮结束后调用：重置一次性标志并落盘。"""
        self._user_confirmed_now = False
        self._user_done_now = False
        if not self.dishes:
            self.ready_for_preparation = False
        self._dedupe_weights()
        self.save()

    # ------------------------------------------------------------- 摘要/持久化
    def reply_guard(self):
        """只拦“未经授权就开火/下锅”的执行句，不用清单卡对话。"""
        try:
            from .reply_guard import ReplyStageGuard
        except ImportError:  # 直接运行脚本
            from reply_guard import ReplyStageGuard

        def pending() -> list:
            if self.current_stage == Stage.PREPARATION and not self.cooking_authorized:
                return ["还没得到你的开火确认"]
            return []

        def hint() -> str:
            return "先按备菜进度继续，等用户明确说开始炒菜再开火。"

        return ReplyStageGuard(pending, hint)

    def record_feedback(self, text: str) -> Optional[Dict[str, Any]]:
        """保存本次菜品反馈；调用方在 end_turn 落盘后才算真正记住。"""
        t = (text or "").strip()
        if not t or any(w in t for w in ("再说一遍", "没听清", "什么来着")):
            return None
        tags = [label for kw, label in FEEDBACK_TAGS if kw in t]
        entry = {
            "dish": self.dish_names[-1] if self.dishes else "",
            "text": t,
            "tags": tags,
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self.feedback.append(entry)
        if len(self.feedback) > 50:
            self.feedback = self.feedback[-50:]
        self.last_feedback = entry
        return entry

    def note_assistant_reply(self, text: str) -> None:
        """记录助手是否明确询问过“要不要开始炒菜”，供下一轮“可以/行”识别。"""
        t = (text or "").strip()
        asked = bool(re.search(r"(开始|现在).{0,8}(炒菜|开火|做饭|做菜)", t)) and \
            bool(re.search(r"[？?]|的话|要不要", t))
        self._assistant_asked_cooking = asked

    def summary(self) -> str:
        """注入 system prompt 的紧凑状态摘要（不出现 JSON）。"""
        lines = [f"【当前烹饪会话】阶段：{self.current_stage.value}"]
        if self.current_stage == Stage.PREPARATION:
            lines.append("备菜中：开火前必须得到用户明确同意；普通提问、报重量、"
                         "讨论替换都不算开火授权。")
        elif self.current_stage == Stage.COOKING:
            lines.append("用户已明确同意开火，可以按实际情况指导烹饪。")
        elif self.current_stage == Stage.FEEDBACK:
            lines.append("用户已表示做完/出锅，可以自然询问口味反馈。")

        if self.dishes:
            dish_txt = "；".join(
                f"{d.name}" + (f"（{d.method}）" if d.method else "")
                for d in self.dishes)
            lines.append(f"菜品：{dish_txt}")
        if self.servings:
            lines.append(f"用餐人数：{self.servings}")
        if self.available_ingredients:
            lines.append("已确认可用：" + "、".join(self.available_ingredients))
        if self.taste_preferences:
            lines.append("口味偏好：" + "、".join(self.taste_preferences[-3:])
                         + "（只影响建议，不改已加调料）")
        if self.ingredient_qty:
            parts = [f"{n}×{info['quantity']}{info['quantity_unit']}"
                     for n, info in list(self.ingredient_qty.items())[-4:]]
            lines.append("按数量记录：" + "、".join(parts)
                         + "（估算重量，未实测；不得当成实测值）")
        for name in self.dish_names:
            if self.recipe_for(name) is None:
                lines.append(f"「{name}」没有固定配方数据：按烹饪常识正常指导，"
                             "用量用建议值表达；不要因此拒绝、反问菜名或提及后台限制。")
        if self.missing_ingredients:
            lines.append("缺少：" + "、".join(self.missing_ingredients))
        if self.disliked_ingredients:
            lines.append("不喜欢：" + "、".join(self.disliked_ingredients))
        if self.excluded_ingredients:
            lines.append("本次禁用（含过敏）：" + "、".join(self.excluded_ingredients))
        if self.extra_ingredients:
            lines.append("希望额外添加：" + "、".join(self.extra_ingredients))
        if self.ingredient_weights:
            label = {"user_stated": "用户口述", "weighed": "实际称重",
                     "scale": "电子秤", "estimated_by_count": "按数量估算",
                     "recipe_default": "菜谱参考"}
            wtxt = "、".join(
                f"{k}{v.get('grams', 0):g}克"
                f"（{label.get(v.get('source', ''), '来源未标记')}）"
                for k, v in self.ingredient_weights.items())
            lines.append("已知重量：" + wtxt)
            lines.append("估算值不得冒充实测；用户更正后以最新口述或称重为准。")
        if self.substitutions:
            stxt = "；".join(f"{s.get('from')}→{s.get('to')}"
                            for s in self.substitutions)
            lines.append("已约定的替代：" + stxt)
        if self.prep is not None:
            cur = self.prep.current()
            total = len(self.prep.tasks)
            done = self.prep.done_count()
            lines.append(f"备菜参考进度：{done}/{total}"
                         "（仅供参考，不是用户必须逐项完成的关卡）")
            if cur is not None:
                lines.append(f"参考中的一步：{cur.dish_name or '全部菜品'}·"
                             f"{PREP_STAGE_LABEL.get(cur.stage, cur.stage)}·"
                             f"{cur.ingredient or '检查'}")
            lines.append("备菜清单只帮你安排顺序；用户说不用称重、直接做，"
                         "就按用户说的来。")
        if self.feedback:
            last = self.feedback[-1]
            tags = "、".join(last.get("tags") or [])
            lines.append(f"已保存的最近反馈：{last.get('dish') or ''}"
                         f"（{tags}）：{last.get('text', '')[:40]}")
        done_ok = bool(self.prep is not None and self.prep.can_start_cooking())
        lines.append(f"备菜参考完成度：{'是' if done_ok else '否'}"
                     "（不作为开火前置条件）")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "current_stage": self.current_stage.value,
            "selected_dishes": self.dish_names,
            "dishes": [d.to_dict() for d in self.dishes],
            "cooking_method": self.cooking_method,
            "servings": self.servings,
            "available_ingredients": list(self.available_ingredients),
            "taste_preferences": list(self.taste_preferences),
            "ingredient_qty": dict(self.ingredient_qty),
            "missing_ingredients": list(self.missing_ingredients),
            "unknown_ingredients": list(self.unknown_ingredients),
            "disliked_ingredients": list(self.disliked_ingredients),
            "allergies": list(self.allergies),
            "excluded_ingredients": list(self.excluded_ingredients),
            "extra_ingredients": list(self.extra_ingredients),
            "ingredient_weights": dict(self.ingredient_weights),
            "substitutions": list(self.substitutions),
            "confirmed_ingredients": list(self.confirmed_ingredients),
            "current_step": self.current_step,
            "ready_for_preparation": self.ready_for_preparation,
            "cooking_authorized": self.cooking_authorized,
            "prep_progress": (self.prep.stage if self.prep is not None else ""),
            "feedback": list(self.feedback),
            "last_feedback": self.last_feedback,
            "pending_candidates": [dict(c) for c in self.pending_candidates],
            "prep": self.prep.to_dict() if self.prep is not None else None,
        }

    def save(self) -> None:
        if not self.state_file:
            return
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            self.state_file.write_text(
                json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8")
        except Exception as exc:  # noqa: BLE001  状态落盘失败不影响对话
            print(f"[cooking] 状态保存失败：{exc}")


class StateBlockFilter:
    """从 LLM 流式增量中剥离 [[STATE]]...[[/STATE]] 状态补丁。

    - 状态块之前的文本原样返回给 TTS；
    - 标记可能跨 delta 边界，保留尾部 len(marker)-1 个字符做前缀防护；
    - finish() 返回剩余可见文本与解析出的补丁（JSON 损坏时 patch=None）；
    - 无状态块时行为与直通完全一致（仅末尾 flush 一次）。
    """

    START = "[[STATE]]"
    END = "[[/STATE]]"

    def __init__(self) -> None:
        self._buf = ""
        self._capturing = False
        self._raw = ""
        self._done = False
        self.patch: Optional[Dict[str, Any]] = None
        self.visible = ""

    def feed(self, delta: str) -> str:
        if not delta or self._done:
            return ""
        self._buf += delta
        out = ""
        while True:
            if not self._capturing:
                e = self._buf.find(self.END)
                if e >= 0:
                    # 孤立的结束标记（模型重复输出常见）直接丢弃
                    self._buf = self._buf[:e] + self._buf[e + len(self.END):]
                    continue
            if self._capturing:
                idx = self._buf.find(self.END)
                if idx < 0:
                    # 结束标记可能被切成两段：尾部 len(END)-1 个字符留在 buf 里等下一次
                    keep = len(self.END) - 1
                    if len(self._buf) <= keep:
                        break
                    self._raw += self._buf[:-keep]
                    self._buf = self._buf[-keep:]
                    break
                self._raw += self._buf[:idx]
                self._buf = self._buf[idx + len(self.END):]
                self._capturing = False
                self._done = True
                self._parse()
                out += self._buf
                self._buf = ""
                break
            idx = self._buf.find(self.START)
            if idx >= 0:
                out += self._buf[:idx]
                # 注意：START 之后的文本必须留在 _buf 里继续扫描 END，
                # 不能塞进 _raw，否则跨 chunk 的结束标记永远找不到。
                self._buf = self._buf[idx + len(self.START):]
                self._capturing = True
                continue
            keep = len(self.START) - 1
            if len(self._buf) <= keep:
                break
            out += self._buf[:-keep]
            self._buf = self._buf[-keep:]
            break
        self.visible += out
        return out

    def finish(self) -> Tuple[str, Optional[Dict[str, Any]]]:
        tail = ""
        if self._done:
            tail = self._buf
            self._buf = ""
        elif self._capturing:
            self._raw += self._buf
            self._buf = ""
            self._done = True
            self._parse()
        else:
            tail = self._buf
            self._buf = ""
            self._done = True
        tail = self._sanitize_tail(tail)
        self.visible += tail
        return tail, self.patch

    @staticmethod
    def _sanitize_tail(text: str) -> str:
        """去掉末尾残缺的状态标记（[[ / [[STATE / [[/STATE]] 等），
        避免内部标记进入用户可见回答或 TTS。"""
        if not text:
            return text
        text = text.replace(StateBlockFilter.END, "").replace(
            StateBlockFilter.START, "")
        m = re.search(r"\[\[[^\]]*$", text)
        if m:
            text = text[:m.start()]
        return re.sub(r"\[$", "", text).rstrip()

    def _parse(self) -> None:
        raw = self._raw.strip()
        self._raw = ""
        if not raw:
            return
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                self.patch = data
        except Exception:  # noqa: BLE001 JSON 损坏时丢弃补丁，不影响播报
            self.patch = None


def strip_state_block(text: str) -> Tuple[str, Optional[Dict[str, Any]]]:
    """非流式文本专用：剥离状态块并解析补丁。"""
    flt = StateBlockFilter()
    visible = flt.feed(text or "")
    tail, patch = flt.finish()
    return (visible + tail).strip(), patch


def main() -> int:
    """命令行：查看 / 导出当前烹饪会话状态。
    用法：
      python src/voice/cooking_session.py --state-file output/voice/cooking_state.json
    """
    import argparse
    ap = argparse.ArgumentParser(description="查看当前烹饪会话结构化状态")
    ap.add_argument("--state-file", default="output/voice/cooking_state.json")
    args = ap.parse_args()
    path = Path(args.state_file)
    if not path.exists():
        print(f"[state] 尚无会话状态文件：{path}")
        print("[state] 先在文字交互测试里对话几轮，状态会自动落盘。")
        return 0
    data = json.loads(path.read_text(encoding="utf-8"))
    print(json.dumps(data, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())