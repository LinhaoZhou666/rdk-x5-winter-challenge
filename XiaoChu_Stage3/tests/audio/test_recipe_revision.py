#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第八阶段第一次修订·本地单元测试（不联网、不调 API、不占音频设备）。

覆盖需求第六节的 10 个场景 + 输入异常处理：
 1. 中文输入异常后程序不退出、提示重输、会话记忆保留
 2. 200克猪里脊的鱼香肉丝配方（确定性换算）
 3. 重量改为 125.5 克后的动态计算
 4. 禁止葱后配方不包含葱花
 5. 没有胡萝卜不错误记录为忌口
 6. 调料分阶段用量与总量一致
 7. 两道菜同时制作时配方互不干扰
 8. 修改主料重量后重复计算结果一致（始终从基准配方重算）
 9. 未知重量时输出明确标注的参考配方
 10. 自由插入问题后不错误跳步

运行：
    cd /home/sunrise/Chinese-Cooking-Assistant
    .venv_voice/bin/python tests/audio/test_recipe_revision.py -v
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "voice"))
sys.path.insert(0, str(ROOT / "tools"))

from cooking_chat import safe_input  # noqa: E402
from cooking_session import CookingSession, Stage  # noqa: E402
from recipe import load_builtin_recipes, scale_recipe  # noqa: E402

_BAD_BYTES = UnicodeDecodeError("utf-8", b"\xe4", 0, 1,
                                "invalid continuation byte")


def _session() -> CookingSession:
    tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
    tmp.close()
    return CookingSession(state_file=tmp.name)


def _by_name(scaled):
    """逐阶段明细（同名调料可能出现在多个阶段，取值为各阶段最后一次）。"""
    return {it.item.name: it.scaled_amount for it in scaled.items}


class TestInputRobustness(unittest.TestCase):
    """需求一：中文输入异常不得导致程序退出。"""

    def test_01_decode_error_prompts_retry(self):
        with patch("builtins.input",
                   side_effect=[_BAD_BYTES, "我想吃鱼香肉丝"]):
            out = safe_input("你> ")
        self.assertEqual(out, "我想吃鱼香肉丝")

    def test_01b_memory_preserved_across_bad_input(self):
        s = _session()
        s.ingest("我想做鱼香肉丝，两百克猪里脊")
        self.assertEqual(s.ingredient_weights["猪里脊"]["grams"], 200)
        with patch("builtins.input", side_effect=[_BAD_BYTES, "我不吃葱"]):
            line = safe_input("你> ")
        s.ingest(line)                       # 会话对象从未被重建
        self.assertEqual(s.ingredient_weights["猪里脊"]["grams"], 200)
        self.assertIn("葱", s.excluded_ingredients)


class TestRecipeScaling(unittest.TestCase):
    """需求三、四：精准用料与确定性缩放。"""

    def _yuxiang_200(self):
        s = _session()
        s.ingest("我想做鱼香肉丝，两百克猪里脊")
        return s, s.recipe_for("鱼香肉丝")

    def test_02_recipe_at_200g(self):
        s, recipe = self._yuxiang_200()
        txt = s.format_recipe()
        self.assertIn("200", txt)
        self.assertIn("缩放比例 0.80", txt)
        scaled = scale_recipe(recipe, main_weight_g=200)
        by = _by_name(scaled)
        self.assertEqual(by["猪里脊"], 200.0)
        self.assertEqual(by["生抽"], 12.0)       # 15 * 0.8
        self.assertEqual(by["香醋"], 12.0)
        self.assertEqual(by["白糖"], 16.0)       # 20 * 0.8
        self.assertEqual(by["食用油"], 36.0)     # 45 * 0.8，cap 60 未触发
        self.assertEqual(by["料酒"], 8.0)        # 毫升是体积，不按克算
        self.assertEqual(scaled.totals["盐"]["amount"], 2.0)  # 腌制1+调味汁1

    def test_03_recipe_at_125_5g(self):
        s = _session()
        s.ingest("我想做鱼香肉丝，一百二十五点五克猪里脊")
        self.assertEqual(s.ingredient_weights["猪里脊"]["grams"], 125.5)
        recipe = s.recipe_for("鱼香肉丝")
        scaled = scale_recipe(recipe, main_weight_g=125.5)
        self.assertAlmostEqual(scaled.factor, 0.502, places=3)
        by = _by_name(scaled)
        self.assertEqual(by["生抽"], 7.5)        # 15 * 0.502 = 7.53 -> 7.5
        self.assertEqual(by["白糖"], 10.0)       # 20 * 0.502 = 10.04
        # 盐：step 规则每阶段取整到 1 克（0.502 -> 1），总量 2 克
        self.assertEqual(scaled.totals["盐"]["amount"], 2.0)
        self.assertEqual(scaled.totals["盐"]["by_stage"]["marinade"], 1.0)
        self.assertEqual(scaled.totals["盐"]["by_stage"]["sauce"], 1.0)

    def test_04_excluded_scallion_removed(self):
        s = _session()
        s.ingest("我想做鱼香肉丝，两百克猪里脊，我不吃葱")
        recipe = s.recipe_for("鱼香肉丝")
        scaled = scale_recipe(recipe, main_weight_g=200,
                              excluded=list(s.excluded_ingredients))
        names = [it.item.name for it in scaled.items]
        self.assertNotIn("葱花", names)
        self.assertIn("葱花", scaled.excluded)
        txt = s.format_recipe()
        self.assertIn("已剔除：葱花", txt)

    def test_05_missing_is_not_disliked(self):
        s = _session()
        s.ingest("我想做土豆炖牛肉，五百克牛腩，没有胡萝卜")
        self.assertIn("胡萝卜", s.missing_ingredients)
        self.assertNotIn("胡萝卜", s.disliked_ingredients)
        self.assertNotIn("胡萝卜", s.excluded_ingredients)
        # 配方里胡萝卜仍在（只是用户暂时没有）
        scaled = scale_recipe(s.recipe_for("土豆炖牛肉"), main_weight_g=500)
        self.assertIn("胡萝卜", _by_name(scaled))

    def test_06_totals_match_stage_sum(self):
        s, recipe = self._yuxiang_200()
        scaled = scale_recipe(recipe, main_weight_g=200)
        for name, t in scaled.totals.items():
            stage_sum = round(sum(t["by_stage"].values()), 1)
            self.assertAlmostEqual(t["amount"], stage_sum, places=1,
                                   msg=f"{name} 总量与分阶段之和不一致")
        salt = scaled.totals["盐"]
        self.assertEqual(salt["amount"], 2.0)          # 腌制1 + 调味汁1
        self.assertEqual(salt["by_stage"]["marinade"], 1.0)
        self.assertEqual(salt["by_stage"]["sauce"], 1.0)

    def test_07_two_dishes_do_not_interfere(self):
        s = _session()
        s.ingest("我想吃土豆炖牛肉，五百克牛腩")
        s.ingest("再做一个西红柿炒鸡蛋")
        beef = s.format_recipe("土豆炖牛肉")
        tomato = s.format_recipe("西红柿炒鸡蛋")
        # 牛肉：有实际重量 → 按实际换算
        self.assertIn("按你提供的主料重量 500 克换算", beef)
        # 西红柿炒鸡蛋：无主料重量 → 参考配方
        self.assertIn("参考", tomato.splitlines()[0])
        self.assertIn("不是你的实际重量", tomato)
        self.assertNotIn("按你提供的主料重量", tomato)
        self.assertNotIn("土豆炖牛肉", tomato)
        self.assertNotIn("西红柿", beef.splitlines()[0])

    def test_08_repeat_calc_identical_from_base(self):
        _, recipe = self._yuxiang_200()
        a = scale_recipe(recipe, main_weight_g=333.3).to_dict()
        b = scale_recipe(recipe, main_weight_g=333.3).to_dict()
        self.assertEqual(a, b)                 # 纯函数：同输入同输出
        # 连续两轮改重量：各自都从 250g 基准重算，无累计误差
        first = scale_recipe(recipe, main_weight_g=200).to_dict()
        second = scale_recipe(recipe, main_weight_g=400).to_dict()
        self.assertNotEqual(first, second)
        base_oil = [i for i in recipe.cooking_seasonings
                    if i.name == "食用油"][0].amount  # 基准 45 毫升
        amounts = lambda d: {i["name"]: i["amount"] for i in d["items"]}
        # 200g：45*0.8=36，未触发 60 上限
        self.assertAlmostEqual(amounts(first)["食用油"],
                               round(base_oil * 0.8, 1), places=1)
        # 400g：45*1.6=72 → capped 规则夹到上限 60 毫升
        self.assertEqual(amounts(second)["食用油"], 60.0)

    def test_09_reference_recipe_labeled(self):
        s = _session()
        s.ingest("我想做鱼香肉丝")
        txt = s.format_recipe()
        self.assertIn("参考", txt.splitlines()[0])
        self.assertIn("250", txt)              # 参考基准重量
        self.assertIn("不是你的实际重量", txt)
        scaled = scale_recipe(s.recipe_for("鱼香肉丝"))
        self.assertTrue(scaled.reference)
        self.assertEqual(scaled.factor, 1.0)
        self.assertEqual(_by_name(scaled)["猪里脊"], 250.0)

    def test_10_free_question_no_stage_jump(self):
        s = _session()
        s.ingest("我想做鱼香肉丝，两百克猪里脊")
        self.assertEqual(s.current_stage, Stage.PREPARATION)
        s.ingest("五成热的油大概是多少度")       # 自由插入的问题
        self.assertEqual(s.current_stage, Stage.PREPARATION)
        s.end_turn()
        self.assertEqual(s.current_stage, Stage.PREPARATION)
        # 插问不丢已确认信息
        self.assertEqual(s.ingredient_weights["猪里脊"]["grams"], 200)
        applied = s.apply_patch({"stage": "COOKING"})
        self.assertIn("stage_rejected", applied)   # 未获用户授权不得开火


class TestRecipeDataIntegrity(unittest.TestCase):
    def test_units_respected(self):
        """液体用毫升、固体用克，绝不默认 1毫升=1克。"""
        recipe = load_builtin_recipes()["鱼香肉丝"]
        liquids = ("料酒", "清水", "生抽", "香醋", "香油", "食用油")
        for item in (recipe.marinade + recipe.sauce
                     + recipe.cooking_seasonings):
            if item.unit == "ml":
                self.assertIn(item.name, liquids)
            else:
                self.assertNotIn(item.name, liquids)

    def test_nonlinear_seasonings_stay_in_range(self):
        """盐 step、油 capped 规则在极端缩放下仍然合理。"""
        recipe = load_builtin_recipes()["鱼香肉丝"]
        tiny = scale_recipe(recipe, main_weight_g=25)      # factor 0.1
        self.assertGreaterEqual(tiny.totals["盐"]["amount"], 2.0)  # min 生效
        huge = scale_recipe(recipe, main_weight_g=2500)    # factor 10
        self.assertEqual(huge.totals["食用油"]["amount"], 60.0)     # cap 生效
        self.assertLessEqual(huge.totals["盐"]["amount"], 4.0)      # max 生效


if __name__ == "__main__":
    unittest.main(verbosity=2)
