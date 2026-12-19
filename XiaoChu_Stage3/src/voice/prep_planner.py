#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第九阶段：集中备菜任务规划与执行控制。

核心原则
- 集中备菜：主料称重 -> 辅料称重 -> 食材处理 -> 腌制 -> 调汁 -> 备菜检查，
  全部在开火前完成；不适用的阶段自动跳过（例如西红柿炒鸡蛋没有腌制）。
- 每次只指导一个动作、一种食材，绝不一次播报完整配方。
- 所有数字来自 recipe.scale_recipe 的确定性计算结果，本模块不发明用量。
- 已完成任务保存实际加入量：用户改重量时只重算未完成任务，
  已经加进锅里的调料不会被新目标值覆盖，也不会被重复添加。
- 忌口 / 过敏 / 缺失食材：不生成任务或直接跳过，并写回会话记忆。

与 cooking_session 的分工
- cooking_session 负责“确认食材、重量、忌口”的事实层；
- 本模块只负责“任务清单 + 当前步骤 + 推进/暂停/回退”的流程层，
  不导入 cooking_session，避免循环依赖。
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import yaml
except ImportError:  # pragma: no cover - 板端 venv 已装 PyYAML
    yaml = None  # type: ignore

from recipe import UNIT_LABEL  # 统一单位中文名：g -> 克, ml -> 毫升

# ---------------------------------------------------------------- 阶段定义
PREP_STAGE_ORDER: Tuple[str, ...] = (
    "MAIN_WEIGHING",
    "SIDE_WEIGHING",
    "INGREDIENT_PROCESSING",
    "MARINATING",
    "SAUCE_PREPARATION",
    "SEASONING_PREPARATION",
    "PREPARATION_CHECK",
)
PREP_STAGE_LABEL = {
    "MAIN_WEIGHING": "主料称重",
    "SIDE_WEIGHING": "辅料称重",
    "INGREDIENT_PROCESSING": "食材处理",
    "MARINATING": "腌制",
    "SAUCE_PREPARATION": "调汁",
    "SEASONING_PREPARATION": "备调料",
    "PREPARATION_CHECK": "备菜检查",
}

# 任务状态
PENDING = "pending"
IN_PROGRESS = "in_progress"
COMPLETED = "completed"
SKIPPED = "skipped"

# 常见食材处理方式：面向厨房新手，给参考尺寸，不写“适当大小”
PROCESS_RULES: Tuple[Tuple[Tuple[str, ...], str], ...] = (
    (("猪里脊", "里脊", "瘦肉"), "顺着纹理切成大约三毫米粗的丝"),
    (("牛腩", "牛肉"), "切成大约三厘米见方的块"),
    (("五花肉",), "切成大约两毫米厚的薄片"),
    (("土豆",), "去皮，切成大约两厘米见方的块，泡在清水里防止变黑"),
    (("胡萝卜",), "去皮，切成大约三毫米粗的丝"),
    (("木耳",), "去根后撕成小朵（泡发在称重前单独做，这里不重复泡）"),
    (("冬笋",), "切成大约三毫米粗的丝"),
    (("西红柿", "番茄"), "去蒂，切成大约两厘米见方的块"),
    (("鸡蛋",), "打进碗里，用筷子充分搅散"),
    (("洋葱",), "剥去外皮，切成大约一厘米宽的丝"),
    (("姜",), "去皮，切成细末"),
    (("蒜",), "剥皮，切成蒜末"),
    (("葱",), "切成葱花"),
)

# 开火前需要提前处理的炒制调料。
# 配方里存的是「目标形态」（姜末、葱花、剁碎的泡椒或豆瓣酱），
# 这里必须还原成「原始食材 + 处理动作」，否则会出现「姜末去皮切成细末」
# 这种把成品当原料的机械表达。
SEASONING_PREP_RULES: Tuple[Tuple[Tuple[str, ...], str], ...] = (
    (("泡椒",), "泡椒剁碎"),
    (("豆瓣酱",), "豆瓣酱直接舀一勺，不用剁"),
    (("姜",), "生姜去皮切成姜末"),
    (("蒜",), "大蒜剥皮切成蒜末"),
    (("葱",), "小葱切成葱花"),
    (("干辣椒",), "干辣椒剪成小段"),
    (("花椒",), "花椒挑去杂质，装小碟备用"),
)

# 需要提前泡发的干货：先泡发，再称沥干后的重量，后续不再重复泡发
SOAK_KEYWORDS: Tuple[str, ...] = ("木耳", "香菇", "银耳", "腐竹", "黄花菜")
SOAK_NOTE = "泡发后沥干水再称"


_ALT_SEP_RE = re.compile(r"或|/|、")

# 炖煮类的小料形态和快炒不同：姜切片、蒜拍扁，不套用「姜末」。
DISH_SEASONING_RULES: Tuple[Tuple[str, Tuple[Tuple[Tuple[str, ...], str], ...]], ...] = (
    ("土豆炖牛肉", (
        (("姜",), "生姜去皮切成片"),
        (("蒜",), "大蒜剥皮拍扁"),
        (("葱",), "小葱切成段"),
    )),
)

def seasoning_prep_rule(name: str, dish: str = "") -> str:
    """炒制调料开火前怎么处理：返回完整口语句子，空串表示不用处理。

    「剁碎的泡椒或豆瓣酱」拆成两种食材分别给动作：
        泡椒剁碎，或者豆瓣酱直接舀一勺，不用剁
    菜品专属规则优先（例如炖牛肉的姜切片）。
    """
    parts = [p.strip() for p in _ALT_SEP_RE.split(name or "") if p.strip()]
    phrases: List[str] = []
    for part in parts:
        speech = ""
        for dish_name, rules in DISH_SEASONING_RULES:
            if _dish_hit(dish, dish_name):
                for keys, cand in rules:
                    if any(k in part for k in keys):
                        speech = cand
                        break
            if speech:
                break
        if speech:
            if speech not in phrases:
                phrases.append(speech)
            continue
        for keys, cand in SEASONING_PREP_RULES:
            if any(k in part for k in keys):
                if cand not in phrases:
                    phrases.append(cand)
                break
    if not phrases:
        return ""
    return "，或者".join(phrases)


def needs_soak(name: str) -> bool:
    """是否需要先泡发再称重（干货类）。"""
    return any(k in (name or "") for k in SOAK_KEYWORDS)


DEFAULT_PROCESS = "清洗干净，切成大小均匀的小块或小段"
DEFAULT_FINISH_TEXT = "食材和调料都准备好了，可以开始做饭了。"
DEFAULT_CHECK_TEXT = ("检查一下：主料、辅料、腌制和调味汁是否都准备好了？"
                      "如果都齐了，就说好了。")

DEFAULT_CONFIG: Dict[str, Any] = {
    "one_item_at_a_time": True,
    "allow_skip_optional": True,
    "default_processing": DEFAULT_PROCESS,
    "finish_text": DEFAULT_FINISH_TEXT,
    "check_text": DEFAULT_CHECK_TEXT,
    "liquid_note": "液体按配方用毫升量，没有量杯时用电子秤需要可靠的密度换算",
    # 可选辅料策略：intro = 只在开场统一介绍的可选辅料范围内生成任务，
    # 绝不临时增加用户没有听到过的辅料（第九阶段修订）
    "optional_policy": "intro",
    # 分组上限（每组任务数上限，不强行凑数）
    "grouping": {
        "enabled": True,
        "main_weighing": 1,
        "side_weighing": 3,
        "ingredient_processing": 3,
        "marinating": 2,
        "sauce_preparation": 2,
        "seasoning_processing": 3,
        "seasoning_preparation": 3,
    },
    # 腌制默认时长（秒）；配方未给出更精确值时使用
    "default_marination_seconds": 600,
    # 开火闸门：检查清单未全部通过时，任何「开火/下锅」请求一律拦截
    "block_cooking_until_ready": True,
    "require_user_confirmation": True,
}

DEFAULT_GROUPING: Dict[str, Any] = dict(DEFAULT_CONFIG["grouping"])


def load_prep_config(path: Optional[str] = None) -> Dict[str, Any]:
    """读取 config/prep.yaml；缺文件或解析失败时退回内置默认值。"""
    cfg = dict(DEFAULT_CONFIG)
    if not path or yaml is None:
        return cfg
    p = Path(path)
    if not p.exists():
        return cfg
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if isinstance(data, dict):
            data = {k: v for k, v in data.items() if v is not None}
            if isinstance(data.get("grouping"), dict):
                grouping = dict(DEFAULT_GROUPING)
                grouping.update(data["grouping"])
                data["grouping"] = grouping
            cfg.update(data)
    except Exception:  # noqa: BLE001  配置坏了不影响备菜主流程
        pass
    return cfg


def _fmt_amount(amount: float, unit: str) -> str:
    return f"{amount:g}{UNIT_LABEL.get(unit, unit)}"


def _match(name: str, candidates: Sequence[str]) -> bool:
    """食材名双向包含匹配（胡萝卜 ~ 胡萝卜丝）。"""
    for c in candidates or ():
        if not c:
            continue
        if name == c or name in c or c in name:
            return True
    return False


# 同一种食材在不同菜里形态不同：胡萝卜在鱼香肉丝切丝，在土豆炖牛肉切块。
# 先查菜品专属规则，再退回通用规则，禁止全局复用同一种切法。
DISH_PROCESS_RULES: Tuple[Tuple[str, Tuple[Tuple[Tuple[str, ...], str], ...]], ...] = (
    ("土豆炖牛肉", (
        (("牛腩", "牛肉"), "切成大约三厘米见方的块"),
        (("土豆",), "去皮，切成大约三厘米见方的滚刀块，泡在清水里防止变黑"),
        (("胡萝卜",), "去皮，切成大约两厘米见方的滚刀块"),
        (("洋葱",), "剥去外皮，切成大约两厘米宽的瓣"),
    )),
    ("西红柿炒鸡蛋", (
        (("西红柿", "番茄"), "去蒂，切成大约两厘米见方的块"),
        (("鸡蛋",), "打进碗里，用筷子充分搅散"),
    )),
)

def _dish_hit(dish: str, dish_name: str) -> bool:
    return bool(dish) and (dish_name in dish or dish in dish_name)

def process_rule(name: str, default: str = DEFAULT_PROCESS, dish: str = "") -> str:
    """按「菜品 + 食材」决定处理方式，避免跨菜复用切法。"""
    for dish_name, rules in DISH_PROCESS_RULES:
        if _dish_hit(dish, dish_name):
            for keys, rule in rules:
                if any(k in name for k in keys):
                    return rule
    for keys, rule in PROCESS_RULES:
        if any(k in name for k in keys):
            return rule
    return default


# ---------------------------------------------------------------- 腌制计时
@dataclass
class MarinadeTimer:
    """一轮腌制的计时状态。

    时钟可注入：测试用模拟时钟推进，真实运行用 time.monotonic。
    只记录「什么时候开始、还要多久」，不负责主动播报（留给后续提醒功能）。
    """

    duration_seconds: int = 600
    start_time: Optional[float] = None
    status: str = "pending"          # pending / running / completed
    clock: Any = None

    def _now(self) -> float:
        return (self.clock or time.monotonic)()

    def start(self) -> None:
        if self.status != "running":
            self.start_time = self._now()
            self.status = "running"

    def elapsed_seconds(self) -> float:
        if self.start_time is None:
            return 0.0
        return max(0.0, self._now() - self.start_time)

    def remaining_seconds(self) -> int:
        if self.status == "pending":
            return int(self.duration_seconds)
        if self.status == "completed":
            return 0
        left = self.duration_seconds - self.elapsed_seconds()
        if left <= 0:
            self.status = "completed"
            return 0
        return int(left + 0.999)     # 向上取整：剩 0.4s 也说还要 1 秒

    @property
    def completed(self) -> bool:
        return self.status == "completed" or self.remaining_seconds() == 0

    def to_dict(self) -> Dict[str, Any]:
        return {"duration_seconds": int(self.duration_seconds),
                "start_time": self.start_time,
                "remaining_seconds": self.remaining_seconds(),
                "status": "completed" if self.completed else self.status}


def _minutes_cn(seconds: int) -> str:
    """把剩余秒数说成人话：八分钟 / 十二分钟 / 一分钟。"""
    digits = "零一二三四五六七八九十"
    total = max(1, int(round(seconds / 60.0)))
    if total <= 10:
        word = digits[total]
    elif total < 20:
        word = "十" + digits[total - 10]
    else:
        word = f"{total}"
    return f"{word}分钟"

# ---------------------------------------------------------------- 任务结构
@dataclass
class PrepTask:
    """一条备菜任务：一个阶段里的一种食材或调料。"""

    task_id: str
    dish_name: str
    stage: str                 # PREP_STAGE_ORDER 之一
    kind: str                  # weigh / side / process / season / check
    ingredient: str
    target_amount: float
    unit: str
    instruction: str
    status: str = PENDING
    optional: bool = False
    dependencies: List[str] = field(default_factory=list)
    actual_amount: Optional[float] = None
    note: str = ""
    recipe_stage: str = ""     # recipe.py 的阶段名：main / optional_ingredient / marinade / sauce
    revisit: bool = False
    solo: bool = False         # True = 单独成组（泡发、备菜检查等复杂操作）
    purpose: str = ""          # 备调料用途：liquid/solid/spice/oil/water
    mode: str = ""             # 准备方式：mix/measure/hand/process（见 usage_mode）
    user_confirmed: bool = False  # 用户口头确认完成；不伪造实际称量值

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "dish_name": self.dish_name,
            "stage": self.stage,
            "kind": self.kind,
            "ingredient": self.ingredient,
            "target_amount": self.target_amount,
            "actual_amount": self.actual_amount,
            "unit": self.unit,
            "instruction": self.instruction,
            "status": self.status,
            "optional": self.optional,
            "dependencies": list(self.dependencies),
            "note": self.note,
            "solo": self.solo,
            "purpose": self.purpose,
            "mode": self.mode,
            "user_confirmed": self.user_confirmed,
        }


def render_instruction(task: PrepTask) -> str:
    """按任务当前字段重建一句可朗读的指导语（数字变化后重新渲染）。"""
    amt = _fmt_amount(task.target_amount, task.unit)
    note = f"（{task.note}）" if task.note else ""
    if task.kind == "weigh":
        return f"先称{amt}{task.ingredient}{note}。"
    if task.kind == "side":
        return f"再称{amt}{task.ingredient}{note}，没有也可以跳过。"
    if task.kind == "process":
        return f"把{task.ingredient}处理一下：{task.note or DEFAULT_PROCESS}。"
    if task.kind == "season":
        if task.stage == "MARINATING":
            return f"把{amt}{task.ingredient}{note}加进主料里，抓匀。"
        if task.ingredient == "清水":
            return f"往碗里加{amt}清水。"
        return f"取一个小碗，先放{amt}{task.ingredient}{note}。"
    if task.kind == "soak":
        return (f"先把{task.ingredient}用温水泡发二十分钟，"
                "泡好后沥干水再称重。")
    if task.kind == "seasoning_prep":
        # note 已经是「原始食材 + 动作」的完整句子，不再拼食材名
        return f"开火前：{task.note}。"
    if task.kind == "measure":
        if task.mode == MODE_HAND:
            return (f"{task.ingredient}不用提前装碗，拿到手边，"
                    f"开火后按{amt}放就行。")
        if task.purpose == "water":
            return f"量好{amt}{task.ingredient}，放在手边备用。"
        return (f"量好{amt}{task.ingredient}{note}，单独放一处，"
                "不要和别的调料混在一起。")
    if task.kind == "check":
        return task.note or DEFAULT_CHECK_TEXT
    return task.instruction


SEASONING_PURPOSES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("water", ("清水", "高汤", "鸡汤", "骨汤")),
    ("oil", ("食用油", "花生油", "菜籽油", "玉米油")),
    ("spice", ("八角", "香叶", "桂皮", "花椒", "干辣椒", "小茴香", "草果")),
    ("liquid", ("生抽", "老抽", "料酒", "香醋", "醋", "蚝油", "香油")),
    ("solid", ("盐", "糖", "冰糖", "白糖", "淀粉", "鸡精", "味精", "胡椒")),
)

def seasoning_purpose(name: str) -> str:
    """调料用途分类：决定分组（不同用途不合并）和盛放方式。"""
    for purpose, words in SEASONING_PURPOSES:
        if any(w in (name or "") for w in words):
            return purpose
    return "other"

# 准备方式（容器语义）
MODE_MIX = "mix"          # 同一时间加入、适合混合：共用容器
MODE_MEASURE = "measure"  # 需要提前精确称量：单独放、不要混
MODE_HAND = "hand"        # 开火后按顺序加入：拿到手边即可，不占碗碟
MODE_PROCESS = "process"  # 需要提前切配处理


def usage_mode(task: "PrepTask") -> str:
    """决定这条任务该用哪种准备方式。

    只有「同一时间加入且适合混合」的才共用容器（调味汁、腌料）；
    生抽/老抽/料酒/食用油这类按顺序下锅的调料，只要求拿到手边。
    """
    if task.kind in ("process", "seasoning_prep"):
        return MODE_PROCESS
    if task.stage in ("SAUCE_PREPARATION", "MARINATING"):
        return MODE_MIX
    if task.stage == "SEASONING_PREPARATION":
        if task.purpose in ("liquid", "oil"):
            return MODE_HAND
        return MODE_MEASURE
    return ""


def _new_task(task_id: str, dish: str, stage: str, kind: str, ingredient: str,
              amount: float, unit: str, **kwargs: Any) -> PrepTask:
    t = PrepTask(task_id=task_id, dish_name=dish, stage=stage, kind=kind,
                 ingredient=ingredient, target_amount=round(amount, 1),
                 unit=unit, instruction="", **kwargs)
    t.mode = usage_mode(t)
    t.instruction = render_instruction(t)
    return t


def build_prep_tasks(dish_name: str, recipe: Any, scaled: Any,
                     known_weights: Optional[Dict[str, float]] = None,
                     missing: Optional[Sequence[str]] = None,
                     config: Optional[Dict[str, Any]] = None,
                     optional_confirmed: Optional[Sequence[str]] = None) -> List[PrepTask]:
    """把一份已经缩放好的配方展开成该菜品的备菜任务。

    - main：主料称重；用户已给过实际重量时直接复用并标记完成。
    - optional_ingredient：只有用户明确确认使用（或有库存）才生成任务；
      没确认的、明确没有的都不进备菜清单。
    - 处理：主料 + 实际要用的辅料，各生成一条处理任务。
    - marinade / sauce：每种调料一条任务（每次只加一种）。
    - cooking / optional_seasoning 不在备菜阶段展开（炒制时才用）。
    """
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(config or {})
    known_weights = known_weights or {}
    missing = list(missing or [])
    optional_confirmed = list(optional_confirmed or [])
    include_all_optional = cfg.get("optional_policy") == "all"
    tasks: List[PrepTask] = []
    seq = 0

    def next_id() -> str:
        nonlocal seq
        seq += 1
        return f"{dish_name}-{seq:02d}"

    main_ids: Dict[str, str] = {}
    usable_for_processing: List[str] = []

    for it in scaled.items:
        if it.stage != "main":
            continue
        name = it.item.name
        if needs_soak(name):
            tasks.append(_new_task(next_id(), dish_name, "MAIN_WEIGHING",
                                   "soak", name, 0.0, "g", note=SOAK_NOTE,
                                   solo=True, recipe_stage="main"))
        known = next((v for k, v in known_weights.items()
                      if k == name or name in k or k in name), None)
        t = _new_task(next_id(), dish_name, "MAIN_WEIGHING", "weigh", name,
                      it.scaled_amount, it.item.unit, note=it.item.note,
                      recipe_stage="main")
        if known:
            t.status = COMPLETED
            t.actual_amount = round(float(known), 1)
            t.note = f"已提供实际重量{known:g}克"
            t.instruction = render_instruction(t)
        elif _match(name, missing):
            t.note = "用户表示没有这份主料，需要先补货或确认替代方案"
            t.instruction = (f"主料{name}暂时没有，先确认是补货还是用别的替代，"
                             "确定后把实际重量告诉我。")
        main_ids[name] = t.task_id
        tasks.append(t)
        usable_for_processing.append(name)

    for it in scaled.items:
        if it.stage != "optional_ingredient":
            continue
        name = it.item.name
        if _match(name, missing):
            continue        # 明确缺失 / 明确不要：不生成任务
        if not include_all_optional and not _match(name, optional_confirmed):
            continue        # 未确认使用：默认不加入正式备菜任务
        if needs_soak(name):
            tasks.append(_new_task(next_id(), dish_name, "SIDE_WEIGHING",
                                   "soak", name, 0.0, "g", note=SOAK_NOTE,
                                   optional=True, solo=True,
                                   recipe_stage="optional_ingredient"))
        side_note = it.item.note
        if needs_soak(name):
            side_note = f"{SOAK_NOTE}，{side_note}" if side_note else SOAK_NOTE
        t = _new_task(next_id(), dish_name, "SIDE_WEIGHING", "side", name,
                      it.scaled_amount, it.item.unit, optional=True,
                      note=side_note, recipe_stage="optional_ingredient")
        usable_for_processing.append(name)
        tasks.append(t)

    # 食材处理：主料 + 实际可用的辅料（切法按菜品决定）
    for name in usable_for_processing:
        rule = process_rule(name, cfg.get("default_processing", DEFAULT_PROCESS),
                            dish=dish_name)
        t = _new_task(next_id(), dish_name, "INGREDIENT_PROCESSING", "process",
                      name, 0.0, "g", note=rule, optional=False)
        if name in main_ids:
            t.dependencies = [main_ids[name]]
        tasks.append(t)

    # 开火前的炒制调料处理（姜末、蒜末、泡椒等）：只处理不称重，
    # 但必须出现在备菜清单里，否则开火时才发现没准备。
    # 开火后才用的调料同样必须提前备好：按用途分组量好、分开摆放，
    # 不把不同烹饪时机的调料提前混在一个碗里。
    for it in scaled.items:
        if it.stage != "cooking":
            continue
        name = it.item.name
        if seasoning_prep_rule(name, dish=dish_name):
            # 姜蒜泡椒这类需要改刀的，走「食材处理」的小料任务
            tasks.append(_new_task(next_id(), dish_name, "INGREDIENT_PROCESSING",
                                   "seasoning_prep", name, it.scaled_amount,
                                   it.item.unit,
                                   note=seasoning_prep_rule(name, dish=dish_name),
                                   recipe_stage="cooking"))
            continue
        tasks.append(_new_task(next_id(), dish_name, "SEASONING_PREPARATION",
                               "measure", name, it.scaled_amount, it.item.unit,
                               note=it.item.note, recipe_stage="cooking",
                               purpose=seasoning_purpose(name)))

    # 腌制 / 调味汁：每种调料一条
    for stage, recipe_stage in (("MARINATING", "marinade"),
                                ("SAUCE_PREPARATION", "sauce")):
        for it in scaled.items:
            if it.stage != recipe_stage:
                continue
            t = _new_task(next_id(), dish_name, stage, "season", it.item.name,
                          it.scaled_amount, it.item.unit, note=it.item.note,
                          recipe_stage=recipe_stage)
            tasks.append(t)

    return tasks


def build_prep_plan(dish_inputs: Sequence[Tuple[str, Any, Any]],
                    known_weights: Optional[Dict[str, float]] = None,
                    missing: Optional[Sequence[str]] = None,
                    config: Optional[Dict[str, Any]] = None,
                    optional_confirmed: Optional[Sequence[str]] = None) -> List[PrepTask]:
    """多菜品统一排程：按阶段归并（先所有主料，再所有辅料……）。

    dish_inputs: [(dish_name, recipe, scaled_recipe), ...]
    """
    per_stage: Dict[str, List[PrepTask]] = {s: [] for s in PREP_STAGE_ORDER}
    for dish_name, recipe, scaled in dish_inputs:
        for t in build_prep_tasks(dish_name, recipe, scaled,
                                  known_weights=known_weights,
                                  missing=missing, config=config,
                                  optional_confirmed=optional_confirmed):
            per_stage[t.stage].append(t)
    ordered: List[PrepTask] = []
    for stage in PREP_STAGE_ORDER:
        ordered.extend(per_stage[stage])
    if not ordered:
        return ordered
    # 全局备菜检查（多菜品共用一条）
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(config or {})
    ordered.append(PrepTask(
        task_id="global-check", dish_name="", stage="PREPARATION_CHECK",
        kind="check", ingredient="", target_amount=0.0, unit="g",
        instruction=cfg.get("check_text", DEFAULT_CHECK_TEXT),
        note=cfg.get("check_text", DEFAULT_CHECK_TEXT),
        dependencies=[t.task_id for t in ordered],
    ))
    return ordered


# ---------------------------------------------------------------- 分组（第九阶段修订）
GROUP_LIMIT_KEYS: Dict[str, str] = {
    "MAIN_WEIGHING": "main_weighing",
    "SIDE_WEIGHING": "side_weighing",
    "INGREDIENT_PROCESSING": "ingredient_processing",
    "MARINATING": "marinating",
    "SAUCE_PREPARATION": "sauce_preparation",
}


@dataclass
class PrepTaskGroup:
    """一组相关备菜任务：后台任务各自独立，前台合并成一次自然语言播报。"""

    group_id: str
    dish_name: str
    stage: str
    task_ids: List[str] = field(default_factory=list)
    status: str = PENDING
    instruction: str = ""
    completed_task_ids: List[str] = field(default_factory=list)
    # 阶段上下文：同一阶段的多组共享「首次 / 中间 / 最后」语义
    container_id: str = ""          # 同一容器（腌制碗 / 调味汁碗）共用一个 id
    is_first_group: bool = False
    is_last_group: bool = False
    stage_started: bool = False
    stage_finished: bool = False
    group_index: int = 0
    group_total: int = 0
    timer_seconds: int = 0          # 需要计时的组（腌制）留给后续计时器

    def to_dict(self) -> Dict[str, Any]:
        return {
            "group_id": self.group_id,
            "dish_name": self.dish_name,
            "stage": self.stage,
            "task_ids": list(self.task_ids),
            "status": self.status,
            "instruction": self.instruction,
            "completed_task_ids": list(self.completed_task_ids),
            "container_id": self.container_id,
            "is_first_group": self.is_first_group,
            "is_last_group": self.is_last_group,
            "stage_started": self.stage_started,
            "stage_finished": self.stage_finished,
            "group_index": self.group_index,
            "group_total": self.group_total,
            "timer_seconds": self.timer_seconds,
        }


def _group_key(task: PrepTask) -> str:
    if task.stage == "INGREDIENT_PROCESSING":
        return ("seasoning_processing" if task.kind == "seasoning_prep"
                else "ingredient_processing")
    if task.stage == "SEASONING_PREPARATION":
        return f"seasoning_{task.purpose or 'other'}"
    return GROUP_LIMIT_KEYS.get(task.stage, task.stage.lower())


def _join_cn(items: Sequence[str]) -> str:
    items = [i for i in items if i]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return "、".join(items[:-1]) + "和" + items[-1]


def build_groups(tasks: Sequence[PrepTask],
                 config: Optional[Dict[str, Any]] = None) -> List[PrepTaskGroup]:
    """按阶段与上限把任务合并成组；关闭分组时一个任务一组。

    只合并同一菜品、同一阶段、同一类操作的任务：主料单独称、
    辅料最多 3 项、切配最多 3 项、腌制最多 2 项、调汁最多 2 项、
    姜蒜泡椒处理最多 3 项；泡发和备菜检查单独成组。
    不同容器（腌制碗 / 调味汁碗）与不同菜品永远不合并。
    """
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(config or {})
    grouping = dict(DEFAULT_GROUPING)
    grouping.update(cfg.get("grouping") or {})
    groups: List[PrepTaskGroup] = []
    if not grouping.get("enabled", True):
        for i, t in enumerate(tasks, 1):
            groups.append(PrepTaskGroup(f"g{i:02d}", t.dish_name, t.stage,
                                        [t.task_id]))
        return _annotate_groups(groups, tasks)
    cur: Optional[PrepTaskGroup] = None
    cur_key = ""
    for t in tasks:
        key = _group_key(t)
        # 备调料按用途细分（液体/固体/香料），细分键没有单独配置时
        # 回落到 seasoning_preparation 的统一上限，避免每组只有 1 项。
        if key in grouping:
            limit = int(grouping.get(key) or 1)
        elif key.startswith("seasoning_"):
            limit = int(grouping.get("seasoning_preparation") or 1)
        else:
            limit = 1
        if t.solo or limit <= 1:
            cur = None
            groups.append(PrepTaskGroup(f"g{len(groups) + 1:02d}",
                                        t.dish_name, t.stage, [t.task_id]))
            continue
        if (cur is not None and cur_key == key
                and cur.dish_name == t.dish_name
                and len(cur.task_ids) < limit):
            cur.task_ids.append(t.task_id)
            continue
        cur = PrepTaskGroup(f"g{len(groups) + 1:02d}", t.dish_name, t.stage,
                            [t.task_id])
        cur_key = key
        groups.append(cur)
    return _annotate_groups(groups, tasks)


def _group_container(task: PrepTask) -> str:
    """同一份调味汁 / 同一轮腌制共用一个容器；其他阶段不需要容器。"""
    if task.stage == "MARINATING":
        return f"{task.dish_name}:marinade"
    if task.stage == "SAUCE_PREPARATION":
        return f"{task.dish_name}:sauce"
    return ""


def _annotate_groups(groups: List[PrepTaskGroup],
                     tasks: Sequence[PrepTask]) -> List[PrepTaskGroup]:
    """补上「阶段内第几组 / 首组 / 末组 / 哪个容器」。

    播报层靠这些标记决定：第一次说「拿一个空碗」，中间说「再加入」，
    最后一组才说「搅拌均匀备用」；腌制同理，只在一轮放完后提示时间。
    """
    task_map = {t.task_id: t for t in tasks}
    by_stage: Dict[Tuple[str, str], List[PrepTaskGroup]] = {}
    for g in groups:
        rows = [task_map[tid] for tid in g.task_ids if tid in task_map]
        if not rows:
            continue
        containers = {_group_container(r) for r in rows}
        container = containers.pop() if len(containers) == 1 else ""
        g.container_id = container or f"{g.dish_name}:{g.stage.lower()}"
        by_stage.setdefault((rows[0].dish_name, g.stage), []).append(g)
    for _key, seq in by_stage.items():
        total = len(seq)
        for i, g in enumerate(seq):
            g.group_index = i
            g.group_total = total
            g.is_first_group = i == 0
            g.is_last_group = i == total - 1
            g.stage_started = g.is_first_group
            g.stage_finished = g.is_last_group
    return groups


def _display_name(task: PrepTask) -> str:
    """播报用食材名：干货写清「泡发后沥干」，避免当成生干货直接下锅。"""
    name = task.ingredient
    if task.kind in ("side", "weigh") and needs_soak(name):
        short = name.replace("水发", "").replace("干", "")
        return f"泡发后沥干的{short}"
    return name


def _amount_item(task: PrepTask) -> str:
    return f"{_fmt_amount(task.target_amount, task.unit)}{_display_name(task)}"


def render_group_instruction(group: PrepTaskGroup,
                             task_map: Dict[str, PrepTask]) -> str:
    """把一组任务渲染成一句自然中文（数字全部来自确定性配方计算）。

    同一阶段的多组共享上下文：
    - 调味汁：首组拿碗，中间「再加入」，末组「最后加入…搅拌均匀备用」
    - 腌制：首组加料，末组才提示抓匀和腌制时间（整轮只提示一次）
    - 称重：两种食材说「分别准备」，不说「一起称出来」
    """
    rows = [task_map[tid] for tid in group.task_ids if tid in task_map]
    pending = [t for t in rows if t.status in (PENDING, IN_PROGRESS)]
    if not pending:
        return ""
    stage = group.stage
    if stage == "SIDE_WEIGHING":
        sides = [t for t in pending if t.kind == "side"]
        if not sides:
            return pending[0].instruction
        if len(sides) == 1:
            return f"准备{_amount_item(sides[0])}。"
        return ("分别准备" + _join_cn([_amount_item(t) for t in sides])
                + "，两份分开称，不要混在一起。")
    if stage == "INGREDIENT_PROCESSING":
        if all(t.kind == "seasoning_prep" for t in pending):
            return "开火前把这些处理好：" + "；".join(t.note for t in pending) + "。"
        return "接着处理：" + "；".join(
            f"{t.ingredient}{t.note}" for t in pending) + "。"
    if stage == "MARINATING":
        items = [_amount_item(t) for t in pending]
        text = ("往主料里加入" if group.is_first_group else "再加入") \
            + _join_cn(items) + "。"
        if group.stage_finished:
            text += ("全部腌料放好后，用手抓匀，腌十分钟左右；"
                     "这段时间可以先做别的。")
        return text
    if stage == "SEASONING_PREPARATION":
        names = _join_cn([t.ingredient for t in pending])
        amounts = _join_cn([_amount_item(t) for t in pending])
        modes = {usage_mode(t) for t in pending}
        if modes == {MODE_HAND}:
            # 生抽 / 老抽 / 料酒 / 食用油：按顺序下锅，不要求额外碗碟
            return (f"把{names}拿到手边，开火后按顺序放；"
                    f"用量是{amounts}，到时候我会提醒。")
        if pending[0].purpose == "water":
            return f"量好{amounts}，放在手边备用。"
        return (f"分别量好{amounts}，各自放一处，用时再取；"
                "先把{0}的量记下来就行。".format(names))
    if stage == "SAUCE_PREPARATION":
        items = [_amount_item(t) for t in pending]
        if group.is_first_group:
            text = "拿一个空碗，加入" + _join_cn(items) + "。"
        elif group.stage_finished:
            text = "最后加入" + _join_cn(items) + "。"
        else:
            text = "再加入" + _join_cn(items) + "。"
        if group.stage_finished:
            text += "用同一双筷子搅拌均匀，这份调味汁就备好了。"
        return text
    return pending[0].instruction


# ---------------------------------------------------------------- 流程控制
PAUSE_RE = re.compile(r"暂停|等一下|先停|稍等|停一下")
RESUME_RE = re.compile(r"^(?:继续|接着|接着来|继续吧|继续做)")
REPEAT_RE = re.compile(r"重复|再说一遍|再说一次|没听清|什么来着|再说一遍|刚才说什么")
PREV_RE = re.compile(r"上一步|上一条|返回上一步|回到上一步")
SKIP_RE = re.compile(r"跳过|这个不要|不用这个|不弄这个|先跳过")
CANCEL_RE = re.compile(r"取消做饭|不做了|重新开始|重来|退出做饭|不备菜了")
MISSING_RE = re.compile(r"我没有|没有这个|家里没有|没有这")
WRONG_RE = re.compile(r"说错了|我刚才说错|记错了|不对，我|纠正一下")
OVER_RE = re.compile(r"放多了|加多了|倒多了")
UNDER_RE = re.compile(r"放少了|加少了|倒少了")
DONE_RE = re.compile(
    r"^(?:好了|好|好的|完成|完成了|可以了|行了|没问题|嗯|下一步|下个|继续|"
    r"继续下一步|弄好了|称好了|处理好了|加好了|放好了|ok|OK|Ok|okay)"
    r"[。！!，,、\s]*$")
# 只是问「接下来做什么」：允许预览下一组，绝不把当前组标记完成
NEXT_RE = re.compile(
    r"^(?:然后呢|之后呢|接下来呢?|再往后|然后做什么|接下来做什么|"
    r"后面呢|下一步呢|接着呢)[？?。！!，,\s]*$")
# 要求开火 / 下锅：必须经过检查清单闸门
COOKING_REQ_RE = re.compile(
    r"开火|起锅|烧油|下锅|焯水|开始炒|开始炖|开始煮|开始做|"
    r"直接炒|直接炖|可以炒了|可以开火")
# 知识型提问（「焯水为什么」「开火有什么讲究」）交给 LLM 讲解，不当成执行指令
KNOWLEDGE_Q_RE = re.compile(
    r"为什么|为啥|怎么|怎样|如何|什么|原理|区别|道理|讲究|作用|好处|吗|呢|？|\?")
# 用户说「有遗漏」：退回待办，指出缺什么，不重跑整个备菜流程
LEAK_RE = re.compile(r"漏|还差|缺了?|少了|忘了")
# 用户主动批量确认（第九阶段第五次修订）：一次确认多个普通任务
BATCH_SCOPE_RES = (
    ("weigh", re.compile(r"(材料|主料|食材)[^。！？]{0,8}(称好|称完|称过)")),
    ("process", re.compile(r"(切好|切完|切配[^。！？]{0,4}(?:完成|好了?))")),
    ("season", re.compile(
        r"(调料|调味汁|腌料|碗汁)[^。！？]{0,8}"
        r"(调好|调完|备好|弄好|准备好|搞好|调匀|拌匀)")),
    ("soak", re.compile(r"泡发[^。！？]{0,4}(?:好|完|上了?)")),
)
BATCH_ALL_RE = re.compile(
    r"(?:这些|全部|所有)[^。！？]{0,6}(?:准备好|弄好|搞定|备好|完成|齐了)"
    r"|已经全部准备好|都准备好了")
BATCH_CUR_RE = re.compile(
    r"(?:这个|这一步|这组|这道)[^。！？]{0,6}(?:提前)?(?:弄好|做好|准备好|搞定|完成)")
START_MARIN_RE = re.compile(r"腌上|开始腌|腌起来了?|抓匀了")
DIRECT_COOK_RE = re.compile(r"直接开始(?:做|炒|炖|做饭|做菜)|直接开火")
# 部分完成语句（「A 好了，B 还没」）不走批量确认，交回逐项解析
NEG_RE = re.compile(r"还没|尚未|没[有好切称调弄腌泡完成备]")
# 重量纠正 vs 目标调整（由 cooking_session 使用）
CORRECTION_RE = re.compile(r"实际上|其实是|看错了|看错|记错了|记错|应该是|原来是")
TARGET_CHANGE_RE = re.compile(r"增加到|加到|调到|改成|改为|调整到|提到")


@dataclass
class PrepReply:
    handled: bool = False
    speech: str = ""
    action: str = ""            # cancel = 取消本次备菜


class PrepController:
    """任务推进器：一次只给一个动作，支持暂停、重复、回退、跳过、改重量。"""

    def __init__(self, tasks: List[PrepTask],
                 config: Optional[Dict[str, Any]] = None,
                 on_weight: Any = None, on_missing: Any = None,
                 clock: Any = None) -> None:
        self.tasks = list(tasks)
        self.config = dict(DEFAULT_CONFIG)
        self.config.update(config or {})
        self.paused = False
        self.finished = False
        self.greeted = False
        self.adjusting: Optional[str] = None   # over / under
        self.timers: List[Dict[str, Any]] = []   # 待启动的计时（腌制等）
        self.task_map: Dict[str, PrepTask] = {t.task_id: t for t in self.tasks}
        self.groups: List[PrepTaskGroup] = build_groups(self.tasks, self.config)
        self.on_weight = on_weight             # (dish, ingredient, grams)
        self.on_missing = on_missing           # (dish, ingredient)
        # 开火前检查清单：来源按菜品保存，状态每次按任务实时重算
        self._checklist_sources: List[Tuple[str, Any, Any, Sequence[str]]] = []
        # 电子秤是辅助功能：用户明确确认后允许按参考用量继续（不伪造实测值）
        self.reference_amounts = False
        self.user_confirmed_ready = False
        # 用户已明确授权进入烹饪阶段（最终确认节点）
        self.cooking_authorized = False
        # 腌制计时：注入时钟便于测试；真实运行用单调时钟
        self.clock = clock or time.monotonic
        self.marinade_timer = MarinadeTimer(
            int(self.config.get("default_marination_seconds", 600) or 600),
            clock=self.clock)

    # ---------------------------------------------------------- 查询
    def current(self) -> Optional[PrepTask]:
        for t in self.tasks:
            if t.status in (PENDING, IN_PROGRESS):
                return t
        return None

    @property
    def stage(self) -> str:
        cur = self.current()
        if cur is not None:
            return cur.stage
        if self._checklist_sources and not self.can_start_cooking():
            return "PREPARATION_CHECK"
        return "READY_FOR_COOKING"

    def done_count(self) -> int:
        return sum(1 for t in self.tasks if t.status in (COMPLETED, SKIPPED))

    def describe(self, task: Optional[PrepTask] = None) -> str:
        task = task or self.current()
        if task is None:
            return self.config.get("finish_text", DEFAULT_FINISH_TEXT)
        text = task.instruction
        if task.revisit:
            text = "刚才这一步已经做过：" + text + " 确认没问题就说好了。"
        return text

    # ---------------------------------------------------------- 分组
    def grouping_enabled(self) -> bool:
        grouping = dict(DEFAULT_GROUPING)
        grouping.update(self.config.get("grouping") or {})
        return bool(grouping.get("enabled", True))

    def current_group(self) -> Optional[PrepTaskGroup]:
        for g in self.groups:
            if any(self.task_map[tid].status in (PENDING, IN_PROGRESS)
                   for tid in g.task_ids if tid in self.task_map):
                return g
        return None

    def group_tasks(self, group: Optional[PrepTaskGroup] = None) -> List[PrepTask]:
        group = group or self.current_group()
        if group is None:
            return []
        return [self.task_map[tid] for tid in group.task_ids
                if tid in self.task_map]

    def check_speech(self) -> str:
        """最后的确认话术按当前菜品实际适用的条件动态生成。"""
        missing = self.unfinished_requirements()
        if not missing:
            return ("食材和调料都准备好了，你再看看有没有遗漏的，"
                    "确认好了我们就开始做饭。")
        return "检查一下，还差：" + "；".join(missing[:4]) + "。齐了就说好了。"

    def group_speech(self) -> str:
        group = self.current_group()
        if group is None:
            return self.config.get("finish_text", DEFAULT_FINISH_TEXT)
        if group.stage == "PREPARATION_CHECK":
            return self.check_speech()
        text = (render_group_instruction(group, self.task_map)
                or self.describe(self.current()))
        rows = self.group_tasks(group)
        done = [t for t in rows if t.status in (COMPLETED, SKIPPED)]
        if done and len(done) < len(rows):
            text = "剩下的：" + text
        if any(t.revisit for t in rows if t.status == IN_PROGRESS):
            text = "回到刚才这一组：" + text
        return text

    def current_speech(self) -> str:
        if self.finished or self.current() is None:
            return self.config.get("finish_text", DEFAULT_FINISH_TEXT)
        return self.group_speech() if self.grouping_enabled() else self.describe()

    def soak_hint(self) -> str:
        """需要提前泡发的食材（如木耳）先提醒，不机械等轮到它才说。

        泡发本身已经是当前组任务时不再重复提醒，避免同一件事说两遍。
        """
        cur_ids = set()
        group = self.current_group()
        if group is not None:
            cur_ids = set(group.task_ids)
        for t in self.tasks:
            if t.status != PENDING or t.kind != "soak":
                continue
            if t.task_id in cur_ids:
                continue
            return (f"先提醒一下：{t.ingredient}需要提前泡发，"
                    "可以先泡上再做别的。")
        return ""

    def initial_speech(self) -> str:
        hint = self.soak_hint()
        speech = self.current_speech()
        return f"{hint}{speech}" if hint else speech

    def greeting(self) -> str:
        self.greeted = True
        return self.initial_speech()

    # ---------------------------------------------------------- 检查清单
    def attach_checklists(self, sources: Sequence[Tuple[str, Any, Any, Any]]
                          ) -> None:
        """挂载清单来源：[(dish, recipe, scaled, unresolved), ...]。

        状态不缓存，每次按任务实时重算，避免任务推进后清单过期。
        """
        self._checklist_sources = list(sources)

    def checklists(self) -> Dict[str, Any]:
        try:
            from .prep_checklist import PreparationChecklist
        except ImportError:
            from prep_checklist import PreparationChecklist
        out: Dict[str, Any] = {}
        for dish, recipe, scaled, unresolved in self._checklist_sources:
            c = PreparationChecklist(dish, recipe, scaled, self.tasks,
                                     unresolved=unresolved,
                                     marinade_timer=self.marinade_timer,
                                     reference_amounts=self.reference_amounts)
            if self.user_confirmed_ready:
                c.set_confirmed(True)
            out[dish] = c
        return out

    def _only_missing_actual_weight(self) -> bool:
        """唯一缺口是主料缺实测重量时，允许按参考用量放行。

        其余任何未完成项存在时返回 False，不会跳过腌制/调汁等必要条件。
        """
        hit = False
        for c in self.checklists().values():
            for item in c.unfinished():
                if item.key == "user_confirmed_ready":
                    continue
                if item.key == "main_weight_confirmed" \
                        and "没有记录实际重量" in item.detail:
                    hit = True
                    continue
                return False
        return hit

    def can_start_cooking(self) -> bool:
        """唯一开火闸门：清单全部完成/不适用，且用户已明确确认。"""
        if not self._checklist_sources:
            return False
        return all(c.can_start_cooking() for c in self.checklists().values())

    def unfinished_requirements(self) -> List[str]:
        out: List[str] = []
        for dish, c in self.checklists().items():
            for item in c.unfinished():
                if item.key == "user_confirmed_ready":
                    out.append("最后确认一下食材和调料都齐了")
                    continue
                detail = f"（{item.detail}）" if item.detail else ""
                out.append(f"{dish}：{item.label}{detail}")
        return out

    def requirements_speech(self) -> str:
        missing = self.unfinished_requirements()
        if not missing:
            return "检查清单都过了，说一声就可以开火。"
        if self.only_marination_pending():
            left = self.marinade_timer.remaining_seconds()
            return ("其他材料都准备好了，肉还需要腌制大约"
                    f"{_minutes_cn(left)}。时间到了我再叫你。")
        head = "还不能开火，还差：" + "；".join(missing[:5]) + "。"
        if len(missing) > 5:
            head += f"另外还有 {len(missing) - 5} 项没完成。"
        cur = self.current()
        if cur is None:
            return head + "先把这些都补齐。"
        return head + self.current_speech()

    def only_marination_pending(self) -> bool:
        """其他都好了，只差腌制时间走完。"""
        if self.marinade_timer.status == "pending" or self.marinade_timer.completed:
            return False
        missing = self.unfinished_requirements()
        # 「最后确认一下」总是挂在未完成列表里，不算实质缺项
        other = [m for m in missing if "最后确认" not in m]
        return bool(other) and all("腌制" in m for m in other)

    def _preview_next(self) -> str:
        """「然后呢 / 再往后」：只预览，不改变任何任务状态。"""
        cur = self.current_group()
        if cur is None:
            return self.requirements_speech()
        text = "现在还是这一组：" + self.group_speech()
        idx = self.groups.index(cur)
        later = None
        for g in self.groups[idx + 1:]:
            if any(self.task_map[t].status in (PENDING, IN_PROGRESS)
                   for t in g.task_ids if t in self.task_map):
                later = g
                break
        if later is None:
            return text + "这组做完就检查备菜是否齐了，齐了才能开火。"
        instr = render_group_instruction(later, self.task_map)
        if not instr:
            return text
        return text + "做完之后是：" + instr

    def _cooking_request(self) -> PrepReply:
        """用户要求开火 / 下锅：清单没过就拦下并说明还缺什么。"""
        if self.can_start_cooking():
            return PrepReply(
                True,
                "食材和调料都备齐了，可以开火。你说一声开始，我就按顺序来。")
        return PrepReply(True, self.requirements_speech())

    def to_dict(self) -> Dict[str, Any]:
        cur = self.current()
        return {
            "paused": self.paused,
            "finished": self.finished,
            "done": self.done_count(),
            "total": len(self.tasks),
            "stage": self.stage,
            "current_task": cur.task_id if cur else None,
            "current_group": (self.current_group().group_id
                              if self.current_group() else None),
            "tasks": [t.to_dict() for t in self.tasks],
            "groups": [g.to_dict() for g in self.groups],
        }

    # ---------------------------------------------------------- 命令
    # ---------------------------------------------------------- 批量确认
    def _batch_complete(self, rows: Sequence[PrepTask]) -> int:
        """把一批任务标记为用户确认完成；实测重量保持为空，不伪造数据。"""
        changed = 0
        for task in rows:
            if task.status in (COMPLETED, SKIPPED):
                continue
            task.status = COMPLETED
            task.revisit = False
            task.user_confirmed = True
            changed += 1
            if task.kind in ("weigh", "side") and task.actual_amount \
                    and self.on_weight:
                self.on_weight(task.dish_name, task.ingredient,
                               task.actual_amount)
        return changed

    def _resync_group_fields(self) -> None:
        """按任务实际状态重算各组的完成字段（批量确认后保持一致）。"""
        for g in self.groups:
            ids = [tid for tid in g.task_ids if tid in self.task_map]
            done = [tid for tid in ids
                    if self.task_map[tid].status in (COMPLETED, SKIPPED)]
            g.completed_task_ids = done
            if done and len(done) == len(ids):
                g.status = COMPLETED
            elif done:
                g.status = IN_PROGRESS
            else:
                g.status = PENDING

    def batch_confirm(self, t: str) -> Optional[PrepReply]:
        """用户主动批量确认：不强制逐项说「好了」。

        含义区分：称好 / 切好 / 调料备好 / 全部备好；
        「这个我提前弄好了」只确认当前组。主料重量没实测时，
        开火前清单仍会要求补称，不会因此放行。
        """
        if not t:
            return None
        if DIRECT_COOK_RE.search(t):
            if self.can_start_cooking():
                self.user_confirmed_ready = True
                self.cooking_authorized = True
                self.finished = True
                return PrepReply(True, "好，已确认可以开火，等你开始做饭。")
            return PrepReply(True, self.requirements_speech())
        if self.finished or NEG_RE.search(t):
            return None
        scopes = [name for name, rex in BATCH_SCOPE_RES if rex.search(t)]
        all_match = bool(BATCH_ALL_RE.search(t))
        cur_only = bool(BATCH_CUR_RE.search(t)) and not scopes and not all_match
        if not scopes and not all_match and not cur_only:
            return None
        if cur_only:
            rows = self.group_tasks()
            if not rows:
                return None
            self._batch_complete(rows)
            self._resync_group_fields()
            return PrepReply(True, self.group_speech())
        if all_match:
            scopes = ["weigh", "process", "season", "soak"]
        rows = []
        for task in self.tasks:
            if task.status in (COMPLETED, SKIPPED):
                continue
            st = task.stage
            hit = (
                ("weigh" in scopes and st in ("MAIN_WEIGHING", "SIDE_WEIGHING"))
                or ("process" in scopes and st == "INGREDIENT_PROCESSING")
                or ("season" in scopes and st in (
                    "SAUCE_PREPARATION", "SEASONING_PREPARATION", "MARINATING"))
                or ("soak" in scopes and task.kind == "soak"))
            if hit:
                rows.append(task)
        if not rows:
            # 普通任务都完成了：明确的批量确认可以顺带通过最终确认节点
            check = next((x for x in self.tasks if x.kind == "check"
                          and x.status in (PENDING, IN_PROGRESS)), None)
            if check is None or any(
                    x.status in (PENDING, IN_PROGRESS) for x in self.tasks
                    if x.kind != "check"):
                return None
            check.status = COMPLETED
            check.revisit = False
            check.user_confirmed = True
            self.user_confirmed_ready = True
            if not self.can_start_cooking() \
                    and self._only_missing_actual_weight():
                self.reference_amounts = True
            if not self.can_start_cooking():
                check.status = PENDING
                self.user_confirmed_ready = False
                return PrepReply(True, self.requirements_speech())
            self.cooking_authorized = True
            self.finished = True
            return PrepReply(True, "好，已确认可以开火，等你开始做饭。")
        self._batch_complete(rows)
        self._resync_group_fields()
        # 腌料被批量确认后，用户明确说开始腌才起计时（不伪造腌制时长）
        mari_left = [x for x in self.tasks if x.stage == "MARINATING"
                     and x.status in (PENDING, IN_PROGRESS)]
        if not mari_left and self.marinade_timer.status == "pending" \
                and START_MARIN_RE.search(t):
            self.marinade_timer.start()
        return PrepReply(True, self.group_speech())

    def handle_command(self, text: str) -> PrepReply:
        t = (text or "").strip()
        if not t:
            return PrepReply(False)

        if CANCEL_RE.search(t):
            return PrepReply(True, "好，这次备菜先取消。想重新开始时告诉我。",
                             action="cancel")

        if PAUSE_RE.search(t):
            self.paused = True
            return PrepReply(True, "好，先停一下，保持当前步骤。要继续就说继续。")

        if RESUME_RE.search(t):
            if self.paused:
                self.paused = False
                return PrepReply(True, "好，接着来。" + self.current_speech())
            return self._complete()

        batch = self.batch_confirm(t)
        if batch is not None:
            return batch

        answer = self.answer_query(t)
        if answer:
            return PrepReply(True, answer)

        if COOKING_REQ_RE.search(t):
            if KNOWLEDGE_Q_RE.search(t) and not PAUSE_RE.search(t):
                return PrepReply(False)      # 只是问原理，交给 LLM 解释
            return self._cooking_request()
        if NEXT_RE.match(t):
            return PrepReply(True, self._preview_next())

        if self.paused:
            # 暂停期间只允许查看、重复、回退；推进类命令一律拒绝
            if REPEAT_RE.search(t):
                return PrepReply(True, self.current_speech())
            if PREV_RE.search(t):
                return self._prev()
            if DONE_RE.match(t) or OVER_RE.search(t) or UNDER_RE.search(t):
                return PrepReply(True, "现在是暂停状态，说继续就可以接着做。")
            return PrepReply(False)

        if REPEAT_RE.search(t):
            return PrepReply(True, self.current_speech())
        if PREV_RE.search(t):
            return self._prev()
        if CANCEL_RE.search(t):
            return PrepReply(True, self.current_speech())
        if WRONG_RE.search(t):
            # 不推进、不改数据：等用户给出正确信息后由事实层更新并重算
            return PrepReply(True, "哪里说错了？告诉我正确的信息，"
                                   "我更新后重新计算剩下的用量。")
        if SKIP_RE.search(t):
            return self._skip(reason="用户要求跳过")
        if MISSING_RE.search(t):
            return self._skip(reason="用户表示没有", record_missing=True)
        if OVER_RE.search(t):
            self.adjusting = "over"
            return PrepReply(True, "多放了多少？告诉我大概的数字，我记下来，"
                                   "后面的同类调料会少放一点。")
        if UNDER_RE.search(t):
            self.adjusting = "under"
            return PrepReply(True, "少了多少？告诉我大概的数字，我记下来。")
        if self.grouping_enabled():
            partial = self._partial_complete(t)
            if partial is not None:
                return partial
        if DONE_RE.match(t):
            if self.grouping_enabled():
                return self._complete_group()
            return self._complete()
        return PrepReply(False)

    # ---------------------------------------------------------- 推进
    def _complete(self) -> PrepReply:
        cur = self.current()
        if cur is None:
            self.finished = True
            return PrepReply(True, self.config.get("finish_text", DEFAULT_FINISH_TEXT))
        if cur.status == IN_PROGRESS and cur.revisit:
            cur.status = COMPLETED
            cur.revisit = False
        else:
            cur.status = COMPLETED
            if cur.actual_amount is None:
                cur.actual_amount = cur.target_amount
        if cur.kind in ("weigh", "side") and cur.actual_amount and self.on_weight:
            self.on_weight(cur.dish_name, cur.ingredient, cur.actual_amount)
        if cur.stage == "MARINATING" and not any(
                t.stage == "MARINATING" and t.status in (PENDING, IN_PROGRESS)
                for t in self.tasks):
            if self.marinade_timer.status == "pending":
                self.marinade_timer.start()
        if cur.kind == "check":
            self.user_confirmed_ready = True
            if not self.can_start_cooking() \
                    and self._only_missing_actual_weight():
                self.reference_amounts = True
            if not self.can_start_cooking():
                cur.status = PENDING
                self.user_confirmed_ready = False
                return PrepReply(True, self.requirements_speech())
            self.cooking_authorized = True
        speech = self.current_speech()
        if self.current() is None:
            self.finished = True
        return PrepReply(True, speech)

    def _complete_group(self) -> PrepReply:
        """整组确认：组内所有未完成任务一起完成。"""
        group = self.current_group()
        if group is None:
            self.finished = True
            return PrepReply(True, self.config.get("finish_text", DEFAULT_FINISH_TEXT))
        for t in self.group_tasks(group):
            if t.status in (COMPLETED, SKIPPED):
                continue
            t.status = COMPLETED
            t.revisit = False
            if t.actual_amount is None and t.kind in ("weigh", "side", "season"):
                t.actual_amount = t.target_amount
            if t.kind in ("weigh", "side") and t.actual_amount and self.on_weight:
                self.on_weight(t.dish_name, t.ingredient, t.actual_amount)
        group.status = COMPLETED
        group.completed_task_ids = list(group.task_ids)
        if group.stage == "PREPARATION_CHECK":
            self.user_confirmed_ready = True
            if not self.can_start_cooking() \
                    and self._only_missing_actual_weight():
                # 电子秤是辅助功能：用户明确确认后按参考用量继续
                self.reference_amounts = True
            if not self.can_start_cooking():
                # 清单没过：检查任务退回待办，继续指出缺什么，不允许验收
                for t in self.group_tasks(group):
                    t.status = PENDING
                group.status = PENDING
                group.completed_task_ids = []
                self.user_confirmed_ready = False
                return PrepReply(True, self.requirements_speech())
            self.cooking_authorized = True
        if group.stage == "MARINATING" and group.stage_finished:
            # 整轮腌料放完才启动一次计时；重复确认不会重置
            if self.marinade_timer.status == "pending":
                self.marinade_timer.start()
            group.timer_seconds = int(self.marinade_timer.duration_seconds)
            self.timers.append({"kind": "marinade",
                                "dish_name": group.dish_name,
                                "seconds": group.timer_seconds,
                                "started_at": None,
                                "task_ids": list(group.task_ids)})
        if self.current() is None:
            self.finished = True
        return PrepReply(True, self.current_speech())

    _NEG_DONE_RE = re.compile(r"还没|没好|没弄|没切|没放|没称|没加|没有|没洗|没处理")
    # 部分完成必须带明确的完成词；只提到食材名（"有猪里脊和胡萝卜"）不算完成，
    # 更不能据此伪造称重值
    _DONE_MARK_RE = re.compile(
        r"好了|好了的|弄好|做好|搞定|完成|切好|称好|备好|放好|调好|腌好|泡好"
        r"|拌匀|剁好|洗好|剥好|加好|量好|焯好|煎好|煮好")
    _ORDINAL_WORDS = {"第一个": 0, "第一项": 0, "头一个": 0,
                      "第二个": 1, "第二项": 1,
                      "第三个": 2, "第三项": 2,
                      "最后一个": -1}

    def _partial_complete(self, text: str) -> Optional[PrepReply]:
        """"胡萝卜切好了，木耳还没切"：只完成点名的子任务。"""
        group = self.current_group()
        if group is None:
            return None
        rows = self.group_tasks(group)
        pending = [t for t in rows if t.status in (PENDING, IN_PROGRESS)]
        if not pending:
            return None
        # 单项组也允许点名确认（"姜末我已经切好了"），不必凑够两项
        hits: List[PrepTask] = []
        for clause in re.split(r"[，,。；;！!]", text or ""):
            clause = clause.strip()
            if not clause:
                continue
            neg = bool(self._NEG_DONE_RE.search(clause))
            if not neg and not self._DONE_MARK_RE.search(clause):
                # 只报名字/报库存（"有猪里脊"）不得当成"完成了"
                continue
            matched = [t for t in pending if t.ingredient and t.ingredient in clause]
            if not matched:
                for word, idx in self._ORDINAL_WORDS.items():
                    if clause.startswith(word):
                        if idx == -1:
                            idx = len(pending) - 1
                        if 0 <= idx < len(pending):
                            matched = [pending[idx]]
                        break
            if not matched or neg:
                continue
            hits.extend(m for m in matched if m not in hits)
        if not hits:
            return None
        for t in hits:
            t.status = COMPLETED
            t.revisit = False
            if t.actual_amount is None and t.kind in ("weigh", "side", "season"):
                t.actual_amount = t.target_amount
            if t.kind in ("weigh", "side") and t.actual_amount and self.on_weight:
                self.on_weight(t.dish_name, t.ingredient, t.actual_amount)
        group.completed_task_ids = [
            tid for tid in group.task_ids
            if tid in self.task_map
            and self.task_map[tid].status in (COMPLETED, SKIPPED)]
        if self.current() is None:
            self.finished = True
        prefix = "好，" + "、".join(t.ingredient for t in hits) + "算做好了。"
        return PrepReply(True, prefix + self.current_speech())

    _QUERY_RE = re.compile(r"多少|几克|几毫升|多重|多粗|多大|几个|要不要|是不是|够不够")
    _QUERY_BLOCK_RE = re.compile(r"替代|替换|换成|不放|能不能|可以吗|怎么做|火候|油温")
    _NAME_HEAD_RE = re.compile(r"^(?:水发|干|鲜|剁碎的|泡好的)+")
    _NAME_TAIL_RE = re.compile(r"(?:末|丝|片|段|花|丁)$")

    @staticmethod
    def _name_in_text(name: str, text: str) -> bool:
        if not name:
            return False
        if name in text:
            return True
        core = PrepController._NAME_TAIL_RE.sub(
            "", PrepController._NAME_HEAD_RE.sub("", name))
        if len(core) >= 2 and core in text:
            return True
        # "糖""醋""盐"这类单字简称：只在名字是两字且末字命中时接受
        return len(name) == 2 and name[-1] in text

    def answer_query(self, text: str) -> str:
        """单项追问只回答这一项，不推进、不重播整组。"""
        t = (text or "").strip()
        if not t or self._QUERY_BLOCK_RE.search(t) or not self._QUERY_RE.search(t):
            return ""
        hits = [x for x in self.tasks if self._name_in_text(x.ingredient, t)]
        if not hits:
            return ""
        if len(hits) > 2:
            exact = [x for x in hits if x.ingredient in t]
            hits = exact or hits[:2]
        parts = []
        for task in hits[:2]:
            if task.kind in ("weigh", "side", "season"):
                line = f"{task.ingredient}是{_fmt_amount(task.target_amount, task.unit)}"
                if task.status in (COMPLETED, SKIPPED) and task.actual_amount:
                    line += (f"，刚才已经用了"
                             f"{_fmt_amount(task.actual_amount, task.unit)}，"
                             "这是之前的用量，不用再加")
                parts.append(line + "。")
            elif task.kind in ("process", "seasoning_prep"):
                parts.append(f"{task.ingredient}：{task.note}。")
        return "".join(parts)

    def _skip(self, reason: str = "", record_missing: bool = False) -> PrepReply:
        cur = self.current()
        if cur is not None and not cur.optional and cur.kind != "check":
            return PrepReply(
                True,
                f"{cur.ingredient}是开火前必须准备好的，不能跳过。"
                "如果确实没有，告诉我，我帮你确认替代方案。")
        if cur.kind == "check":
            return PrepReply(True, "备菜检查不能跳过，齐了才能开火。")
        if cur is None:
            self.finished = True
            return PrepReply(True, self.config.get("finish_text", DEFAULT_FINISH_TEXT))
        cur.status = SKIPPED
        cur.note = reason or "已跳过"
        if record_missing and cur.ingredient and self.on_missing:
            self.on_missing(cur.dish_name, cur.ingredient)
        speech = self.current_speech()
        if self.current() is None:
            self.finished = True
        return PrepReply(True, speech)

    def _prev(self) -> PrepReply:
        cur = self.current()
        if cur is not None and cur.status == IN_PROGRESS and cur.revisit:
            cur.status = COMPLETED
            cur.revisit = False
            cur = self.current()
        idx = self.tasks.index(cur) if cur else len(self.tasks)
        for i in range(idx - 1, -1, -1):
            t = self.tasks[i]
            if t.status in (COMPLETED, SKIPPED):
                t.status = IN_PROGRESS
                t.revisit = True
                return PrepReply(True, "回到上一步。" + self.describe(t))
        return PrepReply(True, "现在就是第一步，没有更早的步骤了。")

    # ---------------------------------------------------------- 重量
    def on_reading(self, reading: Any) -> Tuple[bool, str]:
        """接收一次重量读数；匹配当前任务时完成它。"""
        if self.paused:
            return False, ""
        cur = self.current()
        if cur is None:
            return False, ""
        if cur.kind not in ("weigh", "side", "season"):
            return False, ""
        if cur.unit != reading.unit:
            return True, (f"这一项配方按{UNIT_LABEL.get(cur.unit, cur.unit)}量，"
                          f"你报的是{UNIT_LABEL.get(reading.unit, reading.unit)}，"
                          "请按配方的单位来，避免算错。")
        if self.adjusting:
            delta = float(reading.value)
            base = cur.target_amount
            actual = base + delta if self.adjusting == "over" else max(0.0, base - delta)
            self.adjusting = None
            cur.status = COMPLETED
            cur.actual_amount = round(actual, 1)
            if self.on_weight and cur.kind in ("weigh", "side"):
                self.on_weight(cur.dish_name, cur.ingredient, cur.actual_amount)
            speech = f"记下了，这一项实际是{_fmt_amount(cur.actual_amount, cur.unit)}。"
            return True, speech + self.current_speech()
        cur.status = COMPLETED
        cur.actual_amount = round(float(reading.value), 1)
        if self.on_weight and cur.kind in ("weigh", "side"):
            self.on_weight(cur.dish_name, cur.ingredient, cur.actual_amount)
        speech = self.current_speech()
        if self.current() is None:
            self.finished = True
        return True, speech

    # ---------------------------------------------------------- 重算/合并
    def replan(self, targets: Sequence[Tuple[str, str, str, float, str]]
               ) -> List[Dict[str, Any]]:
        """按新配方更新未完成任务的目标量；已完成任务保留实际加入量。

        targets: [(dish_name, recipe_stage, ingredient, amount, unit), ...]
        返回已完成任务的补差清单：已经准备好的量不重称，只提示还差多少。
        """
        for dish, recipe_stage, ingredient, amount, unit in targets:
            for t in self.tasks:
                if (t.dish_name == dish and t.recipe_stage == recipe_stage
                        and t.ingredient == ingredient):
                    # 已完成的任务也要更新目标量，否则补差永远是 0：
                    # 实际称量值 actual_amount 保留不动，只把「目标」换成新配方的量。
                    t.target_amount = round(float(amount), 1)
                    t.unit = unit
                    if t.status in (PENDING, IN_PROGRESS):
                        t.instruction = render_instruction(t)
        supplements: List[Dict[str, Any]] = []
        for t in self.tasks:
            if t.status != COMPLETED or t.kind not in ("weigh", "side", "season"):
                continue
            if not t.actual_amount:
                continue
            delta = round(t.target_amount - float(t.actual_amount), 1)
            if delta > 0.5:
                supplements.append({
                    "dish_name": t.dish_name,
                    "ingredient": t.ingredient,
                    "unit": t.unit,
                    "actual": float(t.actual_amount),
                    "target": t.target_amount,
                    "delta": delta,
                    "optional": bool(t.optional),
                })
        return supplements

    def merge_preserved(self, new_tasks: List[PrepTask]) -> List[PrepTask]:
        """新增菜品后重建计划时，保留同名同阶段已完成任务的实际量。"""
        old = {(t.dish_name, t.stage, t.ingredient, t.kind): t
               for t in self.tasks if t.status in (COMPLETED, SKIPPED)}
        for t in new_tasks:
            prev = old.get((t.dish_name, t.stage, t.ingredient, t.kind))
            if prev:
                t.status = prev.status
                t.actual_amount = prev.actual_amount
                t.note = prev.note
        return new_tasks


__all__ = [
    "PREP_STAGE_ORDER", "PREP_STAGE_LABEL", "PENDING", "IN_PROGRESS",
    "COMPLETED", "SKIPPED", "PrepTask", "PrepTaskGroup", "PrepReply",
    "PrepController", "build_prep_tasks", "build_prep_plan", "build_groups",
    "render_instruction", "render_group_instruction", "process_rule",
    "seasoning_prep_rule", "needs_soak", "load_prep_config",
    "DEFAULT_CONFIG", "DEFAULT_GROUPING",
]