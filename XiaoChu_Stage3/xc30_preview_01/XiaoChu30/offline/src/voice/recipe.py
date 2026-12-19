#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第八阶段第一次修订：结构化配方与确定性缩放计算。

设计原则
- 配方数据（Recipe）保存"基准配方"：基准主料重量 + 基准份数；
  任何缩放都从基准配方重新计算，绝不基于上一次结果累乘，
  避免多次改重量产生累计误差（测试 8 锁定这一点）。
- 普通线性比例由 Python 确定性完成，不依赖 LLM 做数学运算。
- 盐、食用油、水等不适合纯线性缩放的调料用独立规则：
  capped（限制在最小/最大范围）、step（按步长取整并夹在范围内）。
- 严格区分单位：克是质量、毫升是体积，1 毫升不默认等于 1 克，
  液体调料一律用毫升，粉/固体一律用克。
- 严格区分"参考配方"（未知主料重量时，明确标注参考主料重量和份数）
  与"按用户实际重量换算"的配方，绝不把参考重量写成用户实际重量。
- source 区分 builtin_reference（内置参考配方，未经实际烹饪验证）/ verified_builtin（确经实际烹饪验证）与 ai_suggested（AI 生成建议）。
- 用户忌口/过敏/禁用的食材在输出阶段被剔除，不会重新出现。

本阶段不联网、不读电子秤；LLM 生成的配方通过 from_dict 接入
（预留接口），并一律标记为 ai_suggested。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

UNIT_MASS = "g"
UNIT_VOL = "ml"
UNIT_LABEL = {UNIT_MASS: "克", UNIT_VOL: "毫升"}

STAGES = ("main", "optional_ingredient", "marinade", "sauce",
          "cooking", "optional_seasoning")
STAGE_LABEL = {
    "main": "主料",
    "optional_ingredient": "辅料（可省略）",
    "marinade": "腌制",
    "sauce": "调味汁",
    "cooking": "炒制调料",
    "optional_seasoning": "可选调料",
}


# ---------------------------------------------------------------- 数据结构
@dataclass
class RecipeItem:
    """配方中的一项食材或调料。amount 为基准量（克或毫升）。"""

    name: str
    amount: float
    unit: str = UNIT_MASS              # 只能是 g 或 ml
    note: str = ""                     # 传统表达，如「少许」「一茶匙」
    scaling: str = "linear"            # linear / fixed / capped / step
    min_amount: float = 0.0            # capped / step 的下限
    max_amount: float = 0.0            # capped / step 的上限（0 = 不限）
    step: float = 0.0                  # step 规则的取整步长

    def scale_amount(self, factor: float) -> float:
        """按缩放因子计算实际用量；factor<=0 视为不缩放。"""
        if self.scaling == "fixed" or factor <= 0 or factor == 1.0:
            amt = self.amount
        else:
            amt = self.amount * factor
        if self.scaling == "capped":
            if self.min_amount > 0:
                amt = max(amt, self.min_amount)
            if self.max_amount > 0:
                amt = min(amt, self.max_amount)
        elif self.scaling == "step":
            if self.step > 0:
                amt = round(amt / self.step) * self.step
            if self.min_amount > 0:
                amt = max(amt, self.min_amount)
            if self.max_amount > 0:
                amt = min(amt, self.max_amount)
        return round(amt + 0.0, 1)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name, "amount": self.amount, "unit": self.unit,
            "note": self.note, "scaling": self.scaling,
            "min_amount": self.min_amount, "max_amount": self.max_amount,
            "step": self.step,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RecipeItem":
        return cls(
            name=str(d["name"]), amount=float(d["amount"]),
            unit=d.get("unit", UNIT_MASS), note=d.get("note", ""),
            scaling=d.get("scaling", "linear"),
            min_amount=float(d.get("min_amount") or 0),
            max_amount=float(d.get("max_amount") or 0),
            step=float(d.get("step") or 0),
        )


@dataclass
class Recipe:
    """一道菜的基准配方。"""

    dish_name: str
    recipe_version: str = "v1"
    base_servings: int = 2
    base_main_weight_g: float = 0.0    # 基准主料重量（克）
    main_ingredients: List[RecipeItem] = field(default_factory=list)
    optional_ingredients: List[RecipeItem] = field(default_factory=list)
    marinade: List[RecipeItem] = field(default_factory=list)
    sauce: List[RecipeItem] = field(default_factory=list)
    cooking_seasonings: List[RecipeItem] = field(default_factory=list)
    optional_seasonings: List[RecipeItem] = field(default_factory=list)
    source: str = "ai_suggested"       # verified_builtin / ai_suggested
    verified: bool = False
    scaling_rules: str = ""            # 非线性调料的规则说明（给人看）

    def stages(self) -> List[tuple]:
        return [
            ("main", self.main_ingredients),
            ("optional_ingredient", self.optional_ingredients),
            ("marinade", self.marinade),
            ("sauce", self.sauce),
            ("cooking", self.cooking_seasonings),
            ("optional_seasoning", self.optional_seasonings),
        ]

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "dish_name": self.dish_name,
            "recipe_version": self.recipe_version,
            "base_servings": self.base_servings,
            "base_main_weight_g": self.base_main_weight_g,
            "source": self.source,
            "verified": self.verified,
            "scaling_rules": self.scaling_rules,
        }
        for stage, items in self.stages():
            out[stage] = [i.to_dict() for i in items]
        return out

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Recipe":
        recipe = cls(
            dish_name=str(d["dish_name"]),
            recipe_version=str(d.get("recipe_version", "v1")),
            base_servings=int(d.get("base_servings") or 2),
            base_main_weight_g=float(d.get("base_main_weight_g") or 0),
            source=str(d.get("source", "ai_suggested")),
            verified=bool(d.get("verified", False)),
            scaling_rules=str(d.get("scaling_rules", "")),
        )
        for stage, _ in recipe.stages():
            for item in d.get(stage) or []:
                recipe._append(stage, RecipeItem.from_dict(item))
        return recipe

    def _append(self, stage: str, item: RecipeItem) -> None:
        getattr(self, stage).append(item)


@dataclass
class ScaledItem:
    stage: str
    item: RecipeItem
    scaled_amount: float

    def line(self, excluded_note: str = "") -> str:
        unit = UNIT_LABEL.get(self.item.unit, self.item.unit)
        note = f"{self.item.note}（约{self.scaled_amount:g}{unit}）" if self.item.note \
            else f"{self.scaled_amount:g}{unit}"
        return f"  {self.item.name} {note}{excluded_note}"


@dataclass
class ScaledRecipe:
    """一次确定性计算的结果（每次都从基准配方重算）。"""

    recipe: Recipe
    reference: bool                    # True = 参考配方（未知实际重量）
    factor: float = 1.0
    main_weight_used: float = 0.0      # 计算使用的主料重量（克）
    servings_used: int = 0
    items: List[ScaledItem] = field(default_factory=list)
    excluded: List[str] = field(default_factory=list)   # 因忌口剔除的食材
    totals: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def format(self) -> str:
        r = self.recipe
        tag = {"verified_builtin": "已验证配方",
               "builtin_reference": "内置参考配方（未经实际烹饪验证）"}.get(
                   r.source, "AI 生成建议配方，请自行确认口味")
        if self.reference:
            head = (f"【{r.dish_name} 参考{tag} {r.recipe_version}】\n"
                    f"参考基准：主料 {r.base_main_weight_g:g} 克、{r.base_servings} 人份"
                    f"（你还没告诉我主料重量，以下为参考量，不是你的实际重量）")
        else:
            head = (f"【{r.dish_name} {tag} {r.recipe_version}】\n"
                    f"按你提供的主料重量 {self.main_weight_used:g} 克换算"
                    f"（基准 {r.base_main_weight_g:g} 克，缩放比例 {self.factor:.2f}，"
                    f"{self.servings_used or r.base_servings} 人份）")
        lines = [head]
        for stage, _ in r.stages():
            rows = [it for it in self.items if it.stage == stage]
            if not rows:
                continue
            lines.append(f"{STAGE_LABEL[stage]}：")
            for it in rows:
                note = ""
                if it.item.name in self.excluded:
                    note = "（已按你的忌口剔除，仅供参考）"
                lines.append(it.line(note))
        if r.scaling_rules:
            lines.append(f"换算规则：{r.scaling_rules}")
        if self.totals:
            lines.append("调料总量（各阶段之和）：")
            for name, t in self.totals.items():
                unit = UNIT_LABEL.get(t["unit"], t["unit"])
                by = "+".join(f"{STAGE_LABEL[s]}{v:g}{unit}"
                              for s, v in t["by_stage"].items())
                lines.append(f"  {name} 合计 {t['amount']:g}{unit}（{by}）")
        if self.excluded:
            lines.append("已剔除：" + "、".join(self.excluded))
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dish_name": self.recipe.dish_name,
            "reference": self.reference,
            "factor": self.factor,
            "main_weight_used_g": self.main_weight_used,
            "servings": self.servings_used or self.recipe.base_servings,
            "items": [
                {"stage": it.stage, "name": it.item.name,
                 "amount": it.scaled_amount, "unit": it.item.unit,
                 "note": it.item.note}
                for it in self.items
            ],
            "excluded": self.excluded,
            "totals": self.totals,
        }


# ---------------------------------------------------------------- 计算
def scale_recipe(
    recipe: Recipe,
    main_weight_g: Optional[float] = None,
    servings: Optional[int] = None,
    excluded: Optional[List[str]] = None,
) -> ScaledRecipe:
    """从基准配方确定性计算一份配方。

    - main_weight_g：用户主料实际重量；缺省时输出参考配方
      （factor 由 servings 推出，否则 1.0）。
    - servings：人数变化时按人数比例缩放（主料重量优先）。
    - excluded：忌口/过敏/禁用名单，命中的食材被剔除并记录。
    每次调用都基于基准配方，重复调用同一输入结果完全一致。
    """
    excluded_set = {e.strip() for e in (excluded or []) if e and e.strip()}

    if main_weight_g and main_weight_g > 0 and recipe.base_main_weight_g > 0:
        factor = main_weight_g / recipe.base_main_weight_g
        reference = False
        used = float(main_weight_g)
    elif servings and servings > 0 and recipe.base_servings > 0:
        factor = servings / recipe.base_servings
        reference = True
        used = recipe.base_main_weight_g * factor
    else:
        factor = 1.0
        reference = True
        used = recipe.base_main_weight_g

    out = ScaledRecipe(recipe=recipe, reference=reference, factor=round(factor, 4),
                       main_weight_used=round(used, 1),
                       servings_used=int(servings or 0))

    for stage, items in recipe.stages():
        for item in items:
            # 忌口按双向包含匹配：葱 -> 葱花，花生 -> 花生油
            hit = next((ex for ex in excluded_set
                        if ex in item.name or item.name in ex), None)
            if hit:
                out.excluded.append(item.name)
                continue
            amt = item.scale_amount(factor)
            out.items.append(ScaledItem(stage=stage, item=item,
                                        scaled_amount=amt))
            # 总量聚合：同名同单位跨阶段求和，记录各阶段分配
            key = f"{item.name}|{item.unit}"
            if key not in out.totals:
                out.totals[key] = {"name": item.name, "unit": item.unit,
                                   "amount": 0.0, "by_stage": {}}
            out.totals[key]["amount"] = round(
                out.totals[key]["amount"] + amt, 1)
            out.totals[key]["by_stage"][stage] = round(
                out.totals[key]["by_stage"].get(stage, 0.0) + amt, 1)

    # 压平 totals 键：name -> {...}
    out.totals = {v["name"]: v for v in out.totals.values()}
    return out


# ---------------------------------------------------------------- 内置配方
def _item(name, amount, unit=UNIT_MASS, note="", scaling="linear",
          min_amount=0.0, max_amount=0.0, step=0.0) -> RecipeItem:
    return RecipeItem(name=name, amount=amount, unit=unit, note=note,
                      scaling=scaling, min_amount=min_amount,
                      max_amount=max_amount, step=step)


def _builtin_pepper_pork() -> Recipe:
    return Recipe(
        dish_name="青椒肉丝", recipe_version="xc16", base_servings=2,
        base_main_weight_g=200, verified=False, source="builtin_reference",
        main_ingredients=[_item("猪里脊",200),_item("青椒",150)],
        optional_ingredients=[_item("姜",3),_item("蒜",5)],
        marinade=[_item("生抽",6,UNIT_VOL),_item("料酒",8,UNIT_VOL),_item("淀粉",4)],
        sauce=[_item("生抽",8,UNIT_VOL),_item("白糖",2),_item("淀粉",3),_item("水",24,UNIT_VOL)],
        cooking_seasonings=[_item("食用油",15,UNIT_VOL)],
        scaling_rules="以猪肉净重为准。总量是各阶段之和，不重复加入。")


def _builtin_yuxiang() -> Recipe:
    r = Recipe(
        dish_name="鱼香肉丝", recipe_version="v1",
        base_servings=2, base_main_weight_g=250,
        source="builtin_reference", verified=False,
        scaling_rules=("盐按 1 克步长取整并限制在 1-3 克；食用油限制在 "
                       "15-60 毫升；其余按主料重量线性换算。"),
    )
    r.main_ingredients = [_item("猪里脊", 250)]
    r.optional_ingredients = [_item("胡萝卜", 50), _item("水发黑木耳", 30),
                              _item("冬笋", 50)]
    r.marinade = [_item("盐", 1, note="少许", scaling="step", step=1,
                        min_amount=1, max_amount=2),
                  _item("料酒", 10, UNIT_VOL),
                  _item("淀粉", 10),
                  _item("清水", 15, UNIT_VOL)]
    r.sauce = [_item("生抽", 15, UNIT_VOL),
               _item("香醋", 15, UNIT_VOL),
               _item("白糖", 20),
               _item("盐", 1, note="少许", scaling="step", step=1,
                     min_amount=1, max_amount=2),
               _item("淀粉", 5),
               _item("清水", 30, UNIT_VOL)]
    r.cooking_seasonings = [_item("食用油", 45, UNIT_VOL, scaling="capped",
                                  min_amount=15, max_amount=60),
                            _item("剁碎的泡椒或豆瓣酱", 20),
                            _item("姜末", 5),
                            _item("蒜末", 10),
                            _item("葱花", 10)]
    r.optional_seasonings = [_item("香油", 3, UNIT_VOL)]
    return r


def _builtin_tomato_egg() -> Recipe:
    r = Recipe(
        dish_name="西红柿炒鸡蛋", recipe_version="v1",
        base_servings=2, base_main_weight_g=220,
        source="builtin_reference", verified=False,
        scaling_rules=("盐按 1 克步长取整并限制在 1-4 克；食用油限制在 "
                       "10-40 毫升；糖按主料重量线性换算。"),
    )
    r.main_ingredients = [_item("鸡蛋", 220, note="约4个")]
    r.optional_ingredients = [_item("西红柿", 300)]
    r.cooking_seasonings = [_item("食用油", 25, UNIT_VOL, scaling="capped",
                                  min_amount=10, max_amount=40),
                            _item("盐", 2, note="少许", scaling="step",
                                  step=1, min_amount=1, max_amount=4),
                            _item("白糖", 5)]
    r.optional_seasonings = [_item("葱花", 8)]
    return r


def _builtin_beef_potato() -> Recipe:
    r = Recipe(
        dish_name="土豆炖牛肉", recipe_version="v1",
        base_servings=3, base_main_weight_g=500,
        source="builtin_reference", verified=False,
        scaling_rules=("盐按 1 克步长取整并限制在 2-8 克；食用油限制在 "
                       "15-50 毫升；炖煮清水限制在 400-1500 毫升；"
                       "八角、香叶按锅量固定不缩放。"),
    )
    r.main_ingredients = [_item("牛腩", 500), _item("土豆", 300)]
    r.optional_ingredients = [_item("胡萝卜", 150), _item("洋葱", 100)]
    r.cooking_seasonings = [
        _item("食用油", 25, UNIT_VOL, scaling="capped",
              min_amount=15, max_amount=50),
        _item("姜", 15), _item("蒜", 10),
        _item("生抽", 20, UNIT_VOL), _item("老抽", 8, UNIT_VOL),
        _item("料酒", 20, UNIT_VOL),
        _item("冰糖", 15), _item("盐", 3, note="少许", scaling="step",
                                 step=1, min_amount=2, max_amount=8),
        _item("八角", 1, note="1颗", scaling="fixed"),
        _item("香叶", 1, note="1片", scaling="fixed"),
        _item("清水", 1000, UNIT_VOL, scaling="capped",
              min_amount=400, max_amount=1500),
    ]
    r.optional_seasonings = []
    return r


def load_builtin_recipes() -> Dict[str, Recipe]:
    """内置配方库：键为菜名，供 CookingSession 按菜匹配。"""
    recipes = {}
    for r in (_builtin_pepper_pork(), _builtin_yuxiang(), _builtin_tomato_egg(), _builtin_beef_potato()):
        recipes[r.dish_name] = r
    return recipes


# 配方常见别名 → 标准菜名（口语里常说的变体）
RECIPE_ALIASES = {
    "鱼香肉丝": "鱼香肉丝", "番茄炒蛋": "西红柿炒鸡蛋",
    "西红柿炒蛋": "西红柿炒鸡蛋", "番茄炒西红柿": "西红柿炒鸡蛋",
    "土豆炖牛肉": "土豆炖牛肉", "牛肉炖土豆": "土豆炖牛肉",
    "土豆烧牛肉": "土豆炖牛肉", "牛腩炖土豆": "土豆炖牛肉",
}