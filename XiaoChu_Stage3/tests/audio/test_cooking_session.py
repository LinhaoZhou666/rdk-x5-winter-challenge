#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第八阶段本地单元测试：不联网、不调用 API、不涉及音频设备。

覆盖需求里的 12 个文字场景，外加：
- [[STATE]] 块在流式增量中被完整剥离（跨 chunk 切断也不漏）；
- 结构化状态作为额外 system 消息注入，超过 10 轮历史也不丢；
- 过敏/禁用食材的替代请求会被安全闸门拒绝。

运行：
    cd /home/sunrise/Chinese-Cooking-Assistant
    .venv_voice/bin/python -m unittest tests.audio.test_cooking_session -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "voice"))

from cooking_dialogue import CookingConversation  # noqa: E402
from cooking_session import (CookingSession, Stage,  # noqa: E402
                             StateBlockFilter, strip_state_block)
from llm_client import ChatResult  # noqa: E402


def _session() -> CookingSession:
    tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
    tmp.close()
    return CookingSession(state_file=tmp.name)


class ScriptedClient:
    """按脚本返回固定文本的假客户端，用于验证管线而不花钱。"""

    model = "scripted-fake"
    url = "local"

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, messages, **kwargs) -> ChatResult:
        self.seen.append(messages)
        text = self.replies.pop(0) if self.replies else "收到。"
        return ChatResult(text=text, elapsed_s=0.01)

    def chat_stream(self, messages, on_delta):
        self.seen.append(messages)
        text = self.replies.pop(0) if self.replies else "收到。"
        for i in range(0, len(text), 5):     # 故意切碎，验证跨 chunk 过滤
            on_delta(text[i:i + 5])
        return SimpleNamespace(text=text, elapsed_s=0.01,
                               prompt_tokens=1, completion_tokens=1,
                               http_status=200)


class FakeSpeaker:
    def __init__(self):
        self.text = ""
        self.begun = 0

    def begin(self):
        self.begun += 1

    def feed_delta(self, delta):
        self.text += delta

    def finish(self):
        return SimpleNamespace(elapsed_s=0.0, sentences=[], first_delta_s=None,
                               first_voice_s=None, first_voice_content_s=None)


class TestCookingScenarios(unittest.TestCase):
    """需求第九节：至少覆盖的 12 个场景（规则 + 补丁轨道，无 API）。"""

    def test_01_beef_potato_500g_missing_carrot(self):
        s = _session()
        s.ingest("我今天想吃土豆炖牛肉，五百克牛腩，没有胡萝卜")
        self.assertEqual(s.dish_names, ["土豆炖牛肉"])
        self.assertEqual(s.ingredient_weights["牛腩"]["grams"], 500)
        self.assertIn("胡萝卜", s.missing_ingredients)
        self.assertEqual(s.current_stage, Stage.PREPARATION)

    def test_02_yuxiang_pork_no_scallion(self):
        s = _session()
        s.ingest("我想做鱼香肉丝，两百克猪肉，我不吃葱")
        self.assertEqual(s.dish_names, ["鱼香肉丝"])
        self.assertEqual(s.ingredient_weights["猪肉"]["grams"], 200)
        self.assertIn("葱", s.excluded_ingredients)
        self.assertNotIn("葱", s.disliked_ingredients)

    def test_03_tomato_egg_missing_tomato(self):
        s = _session()
        s.ingest("我想做西红柿炒鸡蛋，但是缺少西红柿")
        self.assertEqual(s.dish_names, ["西红柿炒鸡蛋"])
        self.assertIn("西红柿", s.missing_ingredients)

    def test_04_two_dishes_same_session(self):
        s = _session()
        s.ingest("我今天想吃土豆炖牛肉")
        s.ingest("再做一个西红柿炒鸡蛋")
        self.assertEqual(len(s.dishes), 2)
        self.assertIn("西红柿炒鸡蛋", s.dish_names)

    def test_05_add_one_diner(self):
        s = _session()
        s.ingest("两个人吃，我想吃土豆炖牛肉")
        self.assertEqual(s.servings, 2)
        s.ingest("再加一个人")
        self.assertEqual(s.servings, 3)

    def test_06_change_dish_midway(self):
        s = _session()
        s.ingest("我想吃土豆炖牛肉")
        s.ingest("算了，改做鱼香肉丝")
        self.assertEqual(s.dish_names, ["鱼香肉丝"])

    def test_07_substitution_keeps_stage_and_blocks_allergy(self):
        s = _session()
        s.ingest("我想做鱼香肉丝，对花生过敏")
        s.ingest("生抽能代替老抽吗")
        self.assertEqual(s.current_stage, Stage.PREPARATION)
        s.end_turn()
        self.assertEqual(s.current_stage, Stage.PREPARATION)

        applied = s.apply_patch({"substitutions": [
            {"from": "花生", "to": "花生油"}]})
        self.assertIn("rejected_substitutions", applied)
        self.assertEqual(s.substitutions, [])

    def test_08_allergy_recorded_and_excluded(self):
        s = _session()
        s.ingest("对花生过敏，不能放花生")
        self.assertIn("花生", s.allergies)
        self.assertIn("花生", s.excluded_ingredients)

    def test_09_correct_weight_no_duplicate(self):
        s = _session()
        s.ingest("我想吃土豆炖牛肉，五百克牛腩")
        s.ingest("牛腩改成三百克")
        self.assertEqual(s.ingredient_weights["牛腩"]["grams"], 300)
        self.assertEqual(len(s.ingredient_weights), 1)

    def test_10_memory_survives_beyond_10_turns(self):
        s = _session()
        s.ingest("我想吃土豆炖牛肉，五百克牛腩，两个人吃")
        for _ in range(12):
            s.ingest("还要注意什么")
        summary = s.summary()
        self.assertIn("土豆炖牛肉", summary)
        self.assertIn("500", summary)
        self.assertIn("2", summary)

    def test_11_patch_cannot_authorize_cooking(self):
        s = _session()
        s.ingest("我想吃土豆炖牛肉")
        # 补丁只能建议阶段，不能代替用户授权进入 COOKING
        applied = s.apply_patch({"stage": "COOKING"})
        self.assertIn("stage_rejected", applied)
        self.assertEqual(s.current_stage, Stage.PREPARATION)
        self.assertFalse(s.cooking_authorized)

    def test_12_confirm_switches_stage(self):
        s = _session()
        s.ingest("我想吃土豆炖牛肉")
        s.ingest("准备好了，开始备菜吧")
        # 第九阶段起：明确说"开始备菜"会直接进入集中备菜（主料称重）；
        # 只说"准备好了"仍停在 READY_FOR_PREPARATION（见第九阶段测试 test_18）。
        self.assertEqual(s.current_stage, Stage.PREPARATION)
        self.assertIsNotNone(s.prep)
        self.assertTrue(s.ready_for_preparation)


class TestStateBlockFilter(unittest.TestCase):
    def test_filter_across_chunks(self):
        f = StateBlockFilter()
        chunks = ["先准备牛腩。[[STA", "TE]]{\"missing\":[\"胡萝卜\"]}[[/STA", "TE]]"]
        visible = "".join(f.feed(c) for c in chunks)
        tail, patch = f.finish()
        self.assertEqual((visible + tail).strip(), "先准备牛腩。")
        self.assertEqual(patch, {"missing": ["胡萝卜"]})

    def test_strip_non_stream(self):
        text, patch = strip_state_block(
            "番茄炒蛋要两个番茄。[[STATE]]{\"weights\":{\"番茄\":{\"grams\":200}}}[[/STATE]]")
        self.assertEqual(text, "番茄炒蛋要两个番茄。")
        self.assertEqual(patch["weights"]["番茄"]["grams"], 200)

    def test_broken_json_dropped(self):
        text, patch = strip_state_block("说话内容[[STATE]]{不是json}[[/STATE]]")
        self.assertEqual(text, "说话内容")
        self.assertIsNone(patch)


class TestCookingConversation(unittest.TestCase):
    def _conv(self, replies):
        tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        tmp.close()
        client = ScriptedClient(replies)
        return CookingConversation(
            config_path=str(ROOT / "config" / "llm.yaml"),
            state_file=tmp.name, client=client), client

    def test_reply_strips_state_and_applies_patch(self):
        conv, _ = self._conv([
            "先准备牛腩。[[STATE]]{\"weights\":{\"牛腩\":{\"grams\":300}},"
            "\"stage\":\"INGREDIENT_CONFIRMATION\"}[[/STATE]]"])
        res = conv.reply("我想吃土豆炖牛肉，三百克牛腩")
        self.assertNotIn("STATE", res.text)
        self.assertNotIn("grams", res.text)
        self.assertEqual(conv.session.ingredient_weights["牛腩"]["grams"], 300)
        # 历史里也不应留下状态块
        self.assertNotIn("STATE", conv.history()[-1]["assistant"])

    def test_state_injected_and_history_trimmed(self):
        replies = ["收到。"] * 12
        conv, client = self._conv(replies)
        for _ in range(12):
            conv.reply("我想吃土豆炖牛肉，五百克牛腩，两个人吃")
        self.assertEqual(conv.turn_count, 10)      # 只保留最近 10 轮

        msgs = conv.build_messages("再问一句")
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[1]["role"], "system")
        self.assertIn("土豆炖牛肉", msgs[1]["content"])
        self.assertIn("500", msgs[1]["content"])
        users = [m for m in msgs if m["role"] == "user"]
        self.assertLessEqual(len(users), 11)       # 10 轮历史 + 当前输入

    def test_stream_filters_state_before_tts(self):
        conv, _ = self._conv([
            "准备两个番茄。[[STATE]]{\"missing\":[\"鸡蛋\"]}[[/STATE]]"])
        speaker = FakeSpeaker()
        res = conv.reply_stream("我想做番茄炒蛋，没有鸡蛋", speaker)
        self.assertNotIn("STATE", speaker.text)
        self.assertNotIn("{", speaker.text)
        self.assertIn("准备两个番茄。", speaker.text)
        self.assertIn("鸡蛋", conv.session.missing_ingredients)
        self.assertEqual(speaker.begun, 1)

    def test_reset_clears_history_and_state(self):
        conv, _ = self._conv(["收到。"])
        conv.reply("我想吃土豆炖牛肉")
        dropped = conv.reset()
        self.assertEqual(dropped, 1)
        self.assertEqual(conv.turn_count, 0)
        self.assertEqual(conv.session.dish_names, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)