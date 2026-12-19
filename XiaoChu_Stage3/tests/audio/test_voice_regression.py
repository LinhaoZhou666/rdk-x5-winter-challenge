#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第八阶段数据可靠性回归测试：不联网、不调用 API、不涉及音频设备。

锁定四类问题：
1. 六轮真人 ASR 原文回放后的结构化状态（单菜、单重量键、无污染食材）；
2. 无标点中文里「不吃/没有」的语义区分，避免整段话被当成菜名或库存；
3. ASR 同音误识别标准化（朱力脊 -> 猪里脊），保留 raw_text 供调试；
4. 完整配方播报的数字与单位全部来自 Python 计算，状态标记不泄漏。

运行：
    cd /home/sunrise/Chinese-Cooking-Assistant
    .venv_voice/bin/python -m unittest tests.audio.test_voice_regression -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "voice"))

from cooking_session import CookingSession, StateBlockFilter  # noqa: E402

SIX_TURNS = [
    "hello 你好我想吃鱼香肉丝",
    "我现在有两百克朱力脊",
    "我不吃葱而且没有胡萝卜",
    "那我刚才称了一下其实是有三百克猪肉",
    "那我现在需要白糖多少",
    "那我一共要准备哪些调料各多少",
]


def _session() -> CookingSession:
    tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
    tmp.close()
    return CookingSession(state_file=tmp.name)


def _replay(utterances):
    session = _session()
    facts = [session.ingest(u) for u in utterances]
    session.end_turn()
    return session, facts


class TestSixTurnReplay(unittest.TestCase):
    """用本次真人语音的六轮 ASR 原文做离线回放。"""

    @classmethod
    def setUpClass(cls):
        cls.session, cls.facts = _replay(SIX_TURNS)
        cls.state = cls.session.to_dict()

    def test_single_dish(self):
        self.assertEqual(self.state["selected_dishes"], ["鱼香肉丝"])

    def test_single_weight_key_300g(self):
        weights = self.state["ingredient_weights"]
        self.assertEqual(list(weights), ["猪里脊"])
        self.assertEqual(weights["猪里脊"]["grams"], 300.0)

    def test_no_asr_pollution(self):
        dumped = json.dumps(self.state, ensure_ascii=False)
        self.assertNotIn("朱力脊", dumped)
        self.assertNotIn("三百克猪肉", dumped)

    def test_no_weight_inside_ingredient_name(self):
        for name in self.state["ingredient_weights"]:
            self.assertNotIn("克", name)
        for name in self.state["available_ingredients"]:
            self.assertNotIn("克", name)

    def test_excluded_and_missing_are_distinct(self):
        self.assertEqual(self.state["excluded_ingredients"], ["葱"])
        self.assertEqual(self.state["missing_ingredients"], ["胡萝卜"])
        # 没有胡萝卜只表示缺料，不能记成忌口/过敏
        self.assertNotIn("胡萝卜", self.state["excluded_ingredients"])
        self.assertNotIn("胡萝卜", self.state["allergies"])

    def test_stage_unchanged(self):
        self.assertEqual(self.state["current_stage"], "PREPARATION")
        self.assertFalse(self.state["ready_for_preparation"])

    def test_raw_text_preserved(self):
        self.assertEqual(self.facts[1]["raw_text"], "我现在有两百克朱力脊")
        self.assertIn("朱力脊", self.facts[1]["raw_text"])


class TestNoPunctuationSemantics(unittest.TestCase):
    """无标点连续语音：连接词不能把关键词切丢。"""

    def test_negation_sentence_adds_no_dish(self):
        s = _session()
        s.ingest("我不吃葱而且没有胡萝卜")
        self.assertEqual(s.dish_names, [])
        self.assertEqual(s.excluded_ingredients, ["葱"])
        self.assertEqual(s.missing_ingredients, ["胡萝卜"])

    def test_dish_and_negation_in_one_sentence(self):
        s = _session()
        s.ingest("我想吃鱼香肉丝但是我不吃葱")
        self.assertEqual(s.dish_names, ["鱼香肉丝"])
        self.assertEqual(s.excluded_ingredients, ["葱"])

    def test_connector_keeps_inventory(self):
        s = _session()
        s.ingest("我有胡萝卜还有土豆")
        self.assertEqual(sorted(s.available_ingredients), ["土豆", "胡萝卜"])
        s.ingest("我有胡萝卜以及土豆和洋葱")
        self.assertIn("洋葱", s.available_ingredients)


class TestAsrNormalization(unittest.TestCase):
    def test_homophone_corrected_to_recipe_name(self):
        s = _session()
        s.ingest("我想吃鱼香肉丝")
        facts = s.ingest("我现在有两百克朱力脊")
        self.assertEqual(s.ingredient_weights["猪里脊"]["grams"], 200.0)
        self.assertNotIn("朱力脊", s.ingredient_weights)
        self.assertIn("朱力脊", facts["raw_text"])

    def test_weight_change_reuses_same_key(self):
        s = _session()
        s.ingest("我想吃鱼香肉丝")
        s.ingest("我现在有两百克朱力脊")
        s.ingest("其实是有三百克猪肉")
        self.assertEqual(list(s.ingredient_weights), ["猪里脊"])
        self.assertEqual(s.ingredient_weights["猪里脊"]["grams"], 300.0)

    def test_unknown_meat_not_blindly_mapped(self):
        s = _session()
        s.ingest("我有两百克牛肉")
        self.assertIn("牛肉", s.ingredient_weights)
        self.assertNotIn("牛腩", s.ingredient_weights)


class TestRecipeSpeech(unittest.TestCase):
    """完整配方播报：数字与单位必须与 Python 配方一致。"""

    @classmethod
    def setUpClass(cls):
        cls.session, _ = _replay(SIX_TURNS)
        cls.speech = cls.session.format_recipe_speech()

    def test_full_recipe_intent_detected(self):
        self.assertTrue(self.session.wants_full_recipe(SIX_TURNS[-1]))
        self.assertTrue(self.session.wants_full_recipe("把完整配方告诉我"))

    def test_weight_only_does_not_trigger_full_recipe(self):
        self.assertFalse(self.session.wants_full_recipe("我有两百克猪里脊"))

    def test_key_numbers(self):
        self.assertIn("白糖24克", self.speech)
        self.assertIn("香醋18毫升", self.speech)
        self.assertIn("生抽18毫升", self.speech)
        self.assertIn("盐2克", self.speech)
        self.assertIn("淀粉18克", self.speech)
        self.assertIn("清水54毫升", self.speech)

    def test_liquids_use_milliliters(self):
        self.assertIn("料酒12毫升", self.speech)
        self.assertNotIn("生抽18克", self.speech)
        self.assertNotIn("香醋18克", self.speech)

    def test_no_vague_amounts(self):
        for word in ("少许", "适量", "若干", "一勺", "一点"):
            self.assertNotIn(word, self.speech)

    def test_excluded_ingredient_not_spoken(self):
        # 本次已禁葱，配方里的葱花不得再出现
        self.assertNotIn("葱花", self.speech)

    def test_stage_sum_equals_total(self):
        # 腌制盐1 + 调味汁盐1 = 合计盐2；淀粉12+6=18；清水18+36=54
        self.assertIn("盐2克", self.speech)
        self.assertIn("淀粉18克", self.speech)
        self.assertIn("清水54毫升", self.speech)

    def test_multi_dish_scaling_independent(self):
        s = _session()
        for u in ["我想吃鱼香肉丝", "我有两百克猪里脊",
                  "我还想吃土豆炖牛肉", "我有五百克牛腩"]:
            s.ingest(u)
        s.end_turn()
        text = s.format_recipe_speech()
        self.assertIn("按200克猪里脊算", text)
        self.assertIn("按500克牛腩算", text)
        self.assertIn("白糖16克", text)          # 200g 鱼香汁
        self.assertIn("八角1克", text)           # 牛肉配方不受影响


class TestFocusReply(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session, _ = _replay(SIX_TURNS)

    def test_single_item_only(self):
        text = self.session.format_recipe_focus("那我现在需要白糖多少")
        self.assertIn("白糖：24克", text)
        self.assertNotIn("香醋", text)
        self.assertNotIn("淀粉", text)

    def test_unknown_item_returns_empty(self):
        self.assertEqual(self.session.format_recipe_focus("今天天气怎么样"), "")


class TestStateMarkerFilter(unittest.TestCase):
    def test_stream_chunk_split_marker(self):
        flt = StateBlockFilter()
        visible = flt.feed("好的，先准备食材。[[STA")
        visible += flt.feed('TE]]{"stage":"INGREDIENT_CONFIRMATION"}')
        tail, patch = flt.finish()
        visible += tail
        self.assertNotIn("[[", visible)
        self.assertNotIn("STATE", visible)
        self.assertNotIn("{", visible)
        self.assertIn("好的，先准备食材。", visible)
        self.assertEqual(patch["stage"], "INGREDIENT_CONFIRMATION")

    def test_truncated_tail_marker_removed(self):
        flt = StateBlockFilter()
        visible = flt.feed("先切葱姜蒜。[[STA")
        tail, patch = flt.finish()
        visible += tail
        self.assertEqual(visible.strip(), "先切葱姜蒜。")
        self.assertIsNone(patch)

    def test_trailing_single_bracket_removed(self):
        flt = StateBlockFilter()
        visible = flt.feed("加一勺生抽[")
        tail, _ = flt.finish()
        self.assertEqual((visible + tail).strip(), "加一勺生抽")


if __name__ == "__main__":
    unittest.main(verbosity=2)