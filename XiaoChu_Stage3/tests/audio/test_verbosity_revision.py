#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第八阶段第二次修订·信息播报时机本地测试（不联网、不调 API、不占音频）。

覆盖需求第九节：
 1. 仅选菜时不主动报克数
 2. 提供重量后后台更新但不展开全部配方
 3. 单项用量询问只回答对应项目
 4. 主动要求完整配方时正常提供
 5. 修改重量后后台配方正确更新
 6. 自由提问后不错误进入下一阶段
 7. 状态标记不会泄漏到用户回答（正常/截断/孤立结束标记/单个[）
 8. 无内置配方的菜品如实标注
 9. 内置配方标注诚实（未经实际烹饪验证）

运行：
    cd /home/sunrise/Chinese-Cooking-Assistant
    .venv_voice/bin/python tests/audio/test_verbosity_revision.py -v
"""
from __future__ import annotations

import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "voice"))

from cooking_dialogue import CookingConversation  # noqa: E402
from cooking_session import CookingSession, Stage, StateBlockFilter  # noqa: E402
from recipe import load_builtin_recipes, scale_recipe  # noqa: E402


class _Client:
    """本地替身：不联网，固定回复。"""

    def __init__(self, reply: str = "好的。") -> None:
        self.reply = reply

    def chat(self, messages, **kwargs):
        return SimpleNamespace(text=self.reply, prompt_tokens=0,
                               completion_tokens=0, total_tokens=0,
                               elapsed_s=0.0)


def _conv(reply: str = "好的。"):
    tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
    tmp.close()
    return CookingConversation(
        config_path=str(ROOT / "config" / "llm.yaml"),
        state_file=tmp.name, client=_Client(reply))


def _system_text(msgs) -> str:
    return "\n".join(m["content"] for m in msgs if m["role"] == "system")


class TestInjectionGate(unittest.TestCase):
    def test_01_select_dish_no_numbers(self):
        """仅选菜：上下文里没有克数/毫升数/腌制清单。"""
        c = _conv()
        c.session.ingest("我今天想吃西红柿炒鸡蛋")
        text = _system_text(c.build_messages("我今天想吃西红柿炒鸡蛋"))
        self.assertIn("配方库状态", text)
        for token in ("220克", "300克", "腌制：", "调味汁：", "炒制调料："):
            self.assertNotIn(token, text)
        idx = c.session.recipe_index()
        self.assertIsNone(re.search(r"\d", idx))     # 索引里一个数字都没有
        self.assertEqual(
            c.session.format_recipe_focus("我今天想吃西红柿炒鸡蛋"), "")

    def test_02_weight_updates_state_without_broadcast(self):
        """报重量：结构化记忆更新，但不注入配方明细。"""
        c = _conv()
        c.session.ingest("我想做鱼香肉丝")
        c.session.ingest("我有两百克猪里脊")
        self.assertEqual(c.session.ingredient_weights["猪里脊"]["grams"], 200)
        text = _system_text(c.build_messages("我有两百克猪里脊"))
        self.assertNotIn("白糖：", text)
        self.assertNotIn("生抽：", text)
        self.assertEqual(
            c.session.format_recipe_focus("我有两百克猪里脊"), "")

    def test_03_single_item_only_that_item(self):
        """问糖：只注入白糖，不带其他调料。"""
        c = _conv()
        c.session.ingest("我想做鱼香肉丝，两百克猪里脊")
        text = _system_text(c.build_messages("糖放多少"))
        self.assertIn("白糖：16克", text)          # 20 * 0.8
        self.assertNotIn("生抽：", text)
        self.assertNotIn("腌制：", text)

    def test_04_full_recipe_on_request(self):
        """主动要完整配方：各阶段明细都给。"""
        c = _conv()
        c.session.ingest("我想做鱼香肉丝，两百克猪里脊")
        text = _system_text(c.build_messages("把完整配方告诉我"))
        for token in ("腌制：", "调味汁：", "炒制调料：", "生抽 12毫升"):
            self.assertIn(token, text)

    def test_05_weight_change_recalculates(self):
        """改重量：后台按基准重算（16克 -> 24克）。"""
        c = _conv()
        c.session.ingest("我想做鱼香肉丝，两百克猪里脊")
        self.assertIn("16克", c.session.format_recipe_focus("白糖放多少"))
        c.session.ingest("我有三百克猪里脊")
        self.assertEqual(c.session.ingredient_weights["猪里脊"]["grams"], 300)
        self.assertIn("24克", c.session.format_recipe_focus("白糖放多少"))

    def test_06_free_question_no_stage_jump(self):
        """自由提问不跳阶段，也不注入油量数字。"""
        c = _conv()
        c.session.ingest("我想做鱼香肉丝，两百克猪里脊")
        q = "五成热的油是多少度"
        self.assertEqual(c.session.format_recipe_focus(q), "")
        c.session.ingest(q)
        c.session.end_turn()
        self.assertEqual(c.session.current_stage, Stage.PREPARATION)
        self.assertEqual(c.session.ingredient_weights["猪里脊"]["grams"], 200)


class TestMarkerLeak(unittest.TestCase):
    def test_07_state_marker_never_visible(self):
        # 正常状态块（跨 delta 切分）
        f = StateBlockFilter()
        vis = f.feed("准备两个番茄。")
        vis += f.feed("[[STA")
        vis += f.feed('TE]]{"missing":["鸡蛋"]}')
        vis += f.feed("[[/STATE]]")
        tail, patch = f.finish()
        total = vis + tail
        self.assertNotIn("[[", total)
        self.assertNotIn("STATE", total)
        self.assertIn("准备两个番茄。", total)
        self.assertEqual(patch, {"missing": ["鸡蛋"]})

        # 流被截断在标记中间
        f2 = StateBlockFilter()
        v2 = f2.feed("好的，马上。[[STATE")
        t2, p2 = f2.finish()
        self.assertNotIn("[[", v2 + t2)
        self.assertIn("好的，马上。", v2 + t2)

        # 孤立的结束标记
        f3 = StateBlockFilter()
        v3 = f3.feed("好的。[[/STATE]]")
        t3, _ = f3.finish()
        self.assertEqual((v3 + t3).strip(), "好的。")

        # 末尾单个 "["
        f4 = StateBlockFilter()
        v4 = f4.feed("好的。[")
        t4, _ = f4.finish()
        self.assertEqual((v4 + t4).strip(), "好的。")


class TestRecipeHonesty(unittest.TestCase):
    def test_08_no_builtin_recipe_flagged(self):
        c = _conv()
        c.session.ingest("我想吃宫保鸡丁，三百克鸡胸肉")
        self.assertIsNone(c.session.recipe_for("宫保鸡丁"))
        idx = c.session.recipe_index()
        # 现行契约：不再向 LLM 丢“没有内置配方”这种口径，
        # 而是允许直接用烹饪常识指导，且不要求用户确认菜名。
        self.assertIn("按你的烹饪常识正常指导", idx)
        self.assertNotIn("没有内置配方", idx)
        self.assertIn("不要提后台有没有配方", idx)
        self.assertEqual(c.session.format_recipe_focus("花生放多少"), "")
        text = _system_text(c.build_messages("花生放多少"))
        self.assertIn("按你的烹饪常识正常指导", text)
        self.assertNotIn("没有内置配方", text)

    def test_09_builtin_labels_not_verified(self):
        recipes = load_builtin_recipes()
        for name, r in recipes.items():
            self.assertEqual(r.source, "builtin_reference", name)
            self.assertFalse(r.verified, name)
        txt = scale_recipe(recipes["鱼香肉丝"], main_weight_g=200).format()
        self.assertIn("未经实际烹饪验证", txt)
        self.assertNotIn("已验证配方", txt)


if __name__ == "__main__":
    unittest.main(verbosity=2)