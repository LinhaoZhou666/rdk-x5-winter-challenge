#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第八阶段语音集成测试：不联网、不调用 API、不加载语音模型。

覆盖本次集成的三个关键点：
1. 同一主料的不同叫法合并成一个重量键（"猪里脊 200 克" → "猪肉 300 克"）；
2. 省略式追问（"那现在胡萝卜呢"）给出后台真实计算值，且不夹带其他项目；
3. 语音链路配置启用 cooking，并复用 CookingConversation（与文字测试同一套）。

运行：
    cd /home/sunrise/Chinese-Cooking-Assistant
    .venv_voice/bin/python -m unittest tests.audio.test_voice_integration -v
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "voice"))

from cooking_session import CookingSession  # noqa: E402


def _session() -> CookingSession:
    tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
    tmp.close()
    return CookingSession(state_file=tmp.name)


def _amounts(s: CookingSession, dish: str) -> dict:
    recipe = s.recipe_for(dish)
    assert recipe is not None
    scaled = s._scaled_for(recipe)
    return {it.item.name: it.scaled_amount for it in scaled.items}


class TestWeightAliasMerge(unittest.TestCase):
    def test_alias_merges_into_one_key(self):
        s = _session()
        s.ingest("我今天想吃鱼香肉丝，两百克猪里脊")
        s.ingest("实际上有三百克猪肉")
        self.assertEqual(list(s.ingredient_weights.keys()), ["猪里脊"])
        self.assertEqual(s.ingredient_weights["猪里脊"]["grams"], 300.0)

    def test_recipe_uses_latest_weight(self):
        s = _session()
        s.ingest("我今天想吃鱼香肉丝，两百克猪里脊")
        self.assertAlmostEqual(_amounts(s, "鱼香肉丝")["胡萝卜"], 40.0, places=1)
        s.ingest("实际上有三百克猪肉")
        amounts = _amounts(s, "鱼香肉丝")
        self.assertAlmostEqual(amounts["胡萝卜"], 60.0, places=1)
        self.assertAlmostEqual(amounts["白糖"], 24.0, places=1)

    def test_tomato_alias(self):
        s = _session()
        s.ingest("我今天想吃西红柿炒鸡蛋，三百克番茄")
        self.assertEqual(list(s.ingredient_weights.keys()), ["番茄"])
        # 再说一次标准名，应合并到同一个键而不是新建
        s.ingest("其实是三百克西红柿")
        self.assertEqual(list(s.ingredient_weights.keys()), ["番茄"])
        self.assertEqual(s.ingredient_weights["番茄"]["grams"], 300.0)


class TestEllipsisQuantity(unittest.TestCase):
    def test_ellipsis_returns_single_item(self):
        s = _session()
        s.ingest("我今天想吃鱼香肉丝，三百克猪里脊")
        focus = s.format_recipe_focus("那现在胡萝卜呢")
        self.assertIn("胡萝卜：60", focus)
        self.assertNotIn("白糖", focus)
        self.assertNotIn("猪里脊", focus)

    def test_plain_selection_injects_nothing(self):
        s = _session()
        s.ingest("我今天想吃鱼香肉丝，三百克猪里脊")
        self.assertEqual(s.format_recipe_focus("我今天想吃鱼香肉丝"), "")
        self.assertEqual(s.format_recipe_focus("我有三百克猪里脊"), "")


class TestVoiceWiring(unittest.TestCase):
    def test_config_enables_cooking_with_separate_state(self):
        cfg = yaml.safe_load(
            (ROOT / "config/voice_assistant.yaml").read_text(encoding="utf-8"))
        cooking = cfg["cooking"]
        self.assertTrue(cooking["enabled"])
        self.assertIn("voice_cooking_state", cooking["state_file"])

    def test_voice_and_text_share_conversation_class(self):
        voice_src = (ROOT / "src/voice/voice_assistant.py").read_text(encoding="utf-8")
        chat_src = (ROOT / "tools/cooking_chat.py").read_text(encoding="utf-8")
        self.assertIn("CookingConversation(", voice_src)
        self.assertIn("CookingConversation", chat_src)


if __name__ == "__main__":
    unittest.main(verbosity=2)