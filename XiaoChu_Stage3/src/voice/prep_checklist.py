#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第九阶段第三次修订：开火前检查清单（PreparationChecklist）。

设计原则
- 检查清单由「结构化配方 + 实际生成的任务」动态推导，不是写死的固定清单：
  不需要腌制的菜，腌制项就是 not_applicable；不需要碗汁的菜，调汁项同理。
- 清单只回答一个问题：现在能不能开火。它不负责播报顺序，播报仍由
  PrepController 按分组推进。
- 任务完成 ≠ 备菜完成：还必须保证配方里每一个开火前需要的项目
  都能对应到一条任务（完整性校验），否则 blocked。
- 状态区分 pending / in_progress / completed / not_applicable / blocked /
  skipped；skipped 只允许出现在可选任务上，必需任务被跳过一律 blocked。

本模块不导入 cooking_session，避免循环依赖；只依赖任务对象与配方对象。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

try:  # 包内导入
    from .prep_planner import COMPLETED, IN_PROGRESS, PENDING, SKIPPED
except ImportError:  # 直接运行脚本
    from prep_planner import COMPLETED, IN_PROGRESS, PENDING, SKIPPED

# 检查项状态（与需求中的六态一一对应）
PENDING = PENDING
IN_PROGRESS = IN_PROGRESS
COMPLETED = COMPLETED
NOT_APPLICABLE = "not_applicable"
BLOCKED = "blocked"
SKIPPED = SKIPPED

CHECK_LABELS: Dict[str, str] = {
    "main_ingredients_ready": "主料已备齐",
    "main_weight_confirmed": "主料重量已确认",
    "side_ingredients_ready": "需要的辅料已备齐",
    "required_processing_completed": "切配处理已完成",
    "soaking_completed_if_required": "需要泡发的食材已泡发",
    "marinade_prepared_if_required": "腌料已配好",
    "marination_started": "腌制已开始计时",
    "marination_completed_if_required": "腌制已完成",
    "sauce_prepared_if_required": "调味汁已调好",
    "aromatics_prepared": "姜蒜等小料已处理好",
    "spices_prepared": "香料已备好",
    "cooking_seasonings_prepared": "调料已全部备好",
    "required_liquids_prepared": "需要的水或高汤已量好",
    "no_unresolved_required_ingredients": "没有未解决的关键食材",
    "user_confirmed_ready": "用户已确认可以开火",
}

CHECK_ORDER: Sequence[str] = tuple(CHECK_LABELS)

# 固体 / 液体 / 香料判定（用于「同类调料是否都备好」的细分检查项）
SPICE_WORDS = ("八角", "香叶", "桂皮", "花椒", "干辣椒", "小茴香",
               "草果", "丁香", "山奈", "陈皮")
LIQUID_WORDS = ("清水", "水", "高汤", "鸡汤", "骨汤", "啤酒")
SAUCE_LIQUID_WORDS = ("生抽", "老抽", "料酒", "香醋", "醋", "蚝油", "香油")


def _is_liquid_name(name: str) -> bool:
    return any(w in (name or "") for w in LIQUID_WORDS)


def _is_spice_name(name: str) -> bool:
    return any(w in (name or "") for w in SPICE_WORDS)


@dataclass
class CheckItem:
    """一条开火前条件。detail 给人和日志看，参与播报由调用方决定。"""

    key: str
    status: str = PENDING
    detail: str = ""
    task_ids: List[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return CHECK_LABELS.get(self.key, self.key)

    @property
    def satisfied(self) -> bool:
        return self.status in (COMPLETED, NOT_APPLICABLE)

    def to_dict(self) -> Dict[str, Any]:
        return {"key": self.key, "label": self.label, "status": self.status,
                "detail": self.detail, "task_ids": list(self.task_ids)}


def _aggregate(rows: Sequence[Any]) -> tuple:
    """把一组任务压成一个状态；必需任务被跳过视为 blocked。"""
    if not rows:
        return NOT_APPLICABLE, ""
    for st in (PENDING, IN_PROGRESS):
        if any(t.status == st for t in rows):
            return st, ""
    bad = [t for t in rows if t.status == SKIPPED and not t.optional]
    if bad:
        return BLOCKED, "必需任务被跳过：" + "、".join(t.ingredient for t in bad)
    return COMPLETED, ""


def coverage_gaps(recipe: Any, scaled: Any, tasks: Sequence[Any]) -> List[Dict[str, str]]:
    """完整性校验：配方里每个开火前需要的项目，是否都有对应任务。

    未确认的可选辅料不算缺口（本来就不做）；可选调料同理。
    返回 [{"stage":..., "ingredient":...}, ...]，空列表表示覆盖完整。
    """
    dish = getattr(recipe, "dish_name", "")
    have = {(t.recipe_stage, t.ingredient)
            for t in tasks if t.dish_name == dish}
    gaps: List[Dict[str, str]] = []
    for it in getattr(scaled, "items", []):
        stage, name = it.stage, it.item.name
        if stage in ("optional_ingredient", "optional_seasoning"):
            # 可选项目：用户没确认使用就不该有任务，也就不算缺口
            if (stage, name) not in have:
                continue
        if (stage, name) not in have:
            gaps.append({"stage": stage, "ingredient": name})
    return gaps


class PreparationChecklist:
    """一道菜的开火前检查清单。"""

    def __init__(self, dish: str, recipe: Any, scaled: Any,
                 tasks: Sequence[Any],
                 unresolved: Optional[Sequence[str]] = None,
                 marinade_timer: Any = None,
                 reference_amounts: bool = False) -> None:
        self.dish = dish
        self.recipe = recipe
        self.scaled = scaled
        self.tasks = [t for t in tasks if getattr(t, "dish_name", "") == dish]
        self.unresolved = list(unresolved or [])
        # 腌制计时器（MarinadeTimer）；None 时退化为只按任务状态判断
        self.marinade_timer = marinade_timer
        # 电子秤是辅助功能：用户明确确认后允许按参考用量继续（不伪造实测值）
        self.reference_amounts = reference_amounts
        self.gaps = coverage_gaps(recipe, scaled, self.tasks)
        self.items: Dict[str, CheckItem] = {}
        self._build()

    # ------------------------------------------------------------ 构建
    def _by(self, stage: str, kinds: Optional[Sequence[str]] = None) -> List[Any]:
        rows = [t for t in self.tasks if t.stage == stage]
        if kinds:
            rows = [t for t in rows if t.kind in kinds]
        return rows

    def _by_kind(self, kind: str) -> List[Any]:
        return [t for t in self.tasks if t.kind == kind]

    def _add(self, key: str, status: str, detail: str = "",
             rows: Sequence[Any] = ()) -> None:
        self.items[key] = CheckItem(key, status, detail,
                                    [getattr(t, "task_id", "") for t in rows])

    def _add_marination(self, rows: Sequence[Any]) -> None:
        """腌料放好只是原料备齐，腌制必须真的开始并走完时间。

        - 腌料没放完 → 沿用任务聚合状态（pending / in_progress）
        - 放完了但没开始计时 → marination_started 未满足
        - 正在计时 → in_progress，detail 写明还要多久
        - 时间到 → completed
        """
        st, detail = _aggregate(rows)
        timer = self.marinade_timer
        if st not in (COMPLETED,):
            self._add("marination_started", st, detail, rows)
            self._add("marination_completed_if_required", st, detail, rows)
            return
        if timer is None:
            self._add("marination_started", COMPLETED, "", rows)
            self._add("marination_completed_if_required", COMPLETED, "", rows)
            return
        if timer.status == "pending":
            self._add("marination_started", PENDING, "腌料已放好，还没开始计时", rows)
            self._add("marination_completed_if_required", PENDING,
                      "腌料已放好，还没开始计时", rows)
            return
        left = timer.remaining_seconds()
        if left > 0:
            mins = max(1, int(round(left / 60.0)))
            self._add("marination_started", COMPLETED, "", rows)
            self._add("marination_completed_if_required", IN_PROGRESS,
                      f"还需腌制约{mins}分钟", rows)
            return
        self._add("marination_started", COMPLETED, "", rows)
        self._add("marination_completed_if_required", COMPLETED, "", rows)

    def _gaps_for(self, stages: Sequence[str]) -> List[Dict[str, str]]:
        return [g for g in self.gaps if g["stage"] in stages]

    def _build(self) -> None:
        recipe = self.recipe
        has_main = bool(getattr(recipe, "main_ingredients", []))
        main_rows = self._by("MAIN_WEIGHING", ("weigh", "soak"))
        st, detail = _aggregate(main_rows)
        if has_main and not main_rows:
            st, detail = BLOCKED, "配方主料没有对应任务"
        self._add("main_ingredients_ready", st, detail, main_rows)

        weigh_rows = [t for t in main_rows if t.kind == "weigh"]
        missing_actual = [t for t in weigh_rows
                          if t.status == COMPLETED and t.actual_amount is None]
        if not weigh_rows:
            self._add("main_weight_confirmed", NOT_APPLICABLE)
        elif missing_actual and self.reference_amounts:
            # 用户明确确认且没有实测：按默认菜谱比例继续，标记参考用量
            self._add("main_weight_confirmed", COMPLETED,
                      "按参考用量（未实测）", weigh_rows)
        elif missing_actual:
            self._add("main_weight_confirmed", BLOCKED,
                      "已称重但没有记录实际重量", missing_actual)
        else:
            self._add("main_weight_confirmed", *(lambda s: (s, ""))(
                _aggregate(weigh_rows)[0]))

        side_rows = self._by("SIDE_WEIGHING")
        if side_rows:
            self._add("side_ingredients_ready", *_aggregate(side_rows)
                      + (side_rows,))
        else:
            self._add("side_ingredients_ready", NOT_APPLICABLE)

        process_rows = self._by("INGREDIENT_PROCESSING", ("process",))
        self._add("required_processing_completed",
                  *_aggregate(process_rows) + (process_rows,))

        soak_rows = self._by_kind("soak")
        if soak_rows:
            self._add("soaking_completed_if_required",
                      *_aggregate(soak_rows) + (soak_rows,))
        else:
            self._add("soaking_completed_if_required", NOT_APPLICABLE)

        # 腌制 / 调汁：配方有没有这一段决定 not_applicable
        for key, stage, attr in (
                ("marinade_prepared_if_required", "MARINATING", "marinade"),
                ("marination_completed_if_required", "MARINATING", "marinade"),
                ("sauce_prepared_if_required", "SAUCE_PREPARATION", "sauce")):
            if not getattr(recipe, attr, None):
                self._add(key, NOT_APPLICABLE)
                continue
            rows = self._by(stage)
            if not rows:
                self._add(key, BLOCKED, "配方有这一阶段，但没有生成对应任务")
                continue
            if key == "marination_completed_if_required":
                self._add_marination(rows)
            else:
                self._add(key, *_aggregate(rows) + (rows,))

        # 不需要腌制时上面只补了腌料/腌制两项，计时项也要显式标注
        if "marination_started" not in self.items:
            self._add("marination_started", NOT_APPLICABLE)

        aromatics = self._by_kind("seasoning_prep")
        if aromatics:
            self._add("aromatics_prepared", *_aggregate(aromatics) + (aromatics,))
        else:
            self._add("aromatics_prepared", NOT_APPLICABLE)

        spice_rows = [t for t in self._by("SEASONING_PREPARATION")
                      if _is_spice_name(t.ingredient)]
        if not spice_rows:
            spice_rows = [t for t in aromatics if _is_spice_name(t.ingredient)]
        if spice_rows:
            self._add("spices_prepared", *_aggregate(spice_rows) + (spice_rows,))
        else:
            self._add("spices_prepared", NOT_APPLICABLE)

        # 所有「开火后使用的调料」都要有任务：缺一条就 blocked
        cooking_gaps = self._gaps_for(("cooking",))
        rows = self._by("SEASONING_PREPARATION")
        if cooking_gaps:
            self._add("cooking_seasonings_prepared", BLOCKED,
                      "缺少调料备料任务：" + "、".join(
                          g["ingredient"] for g in cooking_gaps), rows)
        elif rows:
            self._add("cooking_seasonings_prepared",
                      *_aggregate(rows) + (rows,))
        else:
            self._add("cooking_seasonings_prepared", NOT_APPLICABLE)

        liquid_rows = [t for t in self.tasks
                       if t.recipe_stage != "optional_ingredient"
                       and _is_liquid_name(t.ingredient)]
        if liquid_rows:
            self._add("required_liquids_prepared",
                      *_aggregate(liquid_rows) + (liquid_rows,))
        else:
            self._add("required_liquids_prepared", NOT_APPLICABLE)

        if self.gaps:
            self._add("no_unresolved_required_ingredients", BLOCKED,
                      "配方项没有对应任务：" + "、".join(
                          f"{g['stage']}:{g['ingredient']}" for g in self.gaps))
        elif self.unresolved:
            self._add("no_unresolved_required_ingredients", BLOCKED,
                      "未解决：" + "、".join(self.unresolved))
        else:
            self._add("no_unresolved_required_ingredients", COMPLETED)

        self._add("user_confirmed_ready", PENDING)

    # ------------------------------------------------------------ 查询
    def set_confirmed(self, yes: bool = True) -> None:
        self.items["user_confirmed_ready"].status = COMPLETED if yes else PENDING

    def unfinished(self) -> List[CheckItem]:
        return [self.items[k] for k in CHECK_ORDER
                if k in self.items and not self.items[k].satisfied]

    def can_start_cooking(self) -> bool:
        return not self.unfinished()

    def summary(self) -> str:
        return "；".join(f"{self.items[k].label}={self.items[k].status}"
                         for k in CHECK_ORDER if k in self.items)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dish": self.dish,
            "can_start_cooking": self.can_start_cooking(),
            "gaps": list(self.gaps),
            "items": [self.items[k].to_dict() for k in CHECK_ORDER
                      if k in self.items],
        }


__all__ = ["PreparationChecklist", "CheckItem", "CHECK_LABELS", "CHECK_ORDER",
           "coverage_gaps", "NOT_APPLICABLE", "BLOCKED"]