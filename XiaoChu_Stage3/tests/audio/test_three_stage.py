#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v10 三阶段验收：场景 A（西红柿炒鸡蛋）、场景 B（鱼香肉丝）。

锁定：
- 正常烹饪对话每一轮都调用 LLM（备菜期不再短路）；
- 不再有 SIDE_WEIGHING 之类逐项关卡，只有四个阶段；
- 问句 / 重复 / “之后呢” 不推进阶段、不授权开火；
- 重量更正后配方重算，偏好与忌口不丢；
- 未授权时开火执行句被拦下，补丁不能自行进入 COOKING；
- 出锅后反馈真实落盘。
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
from cooking_session import CookingSession, Stage  # noqa: E402


class FakeLLM:
    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    def _next(self):
        text = self.script[self.calls] if self.calls < len(self.script) else "嗯。"
        self.calls += 1
        return text

    def chat(self, messages, **kw):
        text = self._next()
        return SimpleNamespace(text=text, elapsed_s=0.01, prompt_tokens=10,
                               completion_tokens=5, total_tokens=15,
                               http_status=200)

    def chat_stream(self, messages, on_delta=None, **kw):
        text = self._next()
        if on_delta:
            for i in range(0, len(text), 4):
                on_delta(text[i:i + 4])
        return SimpleNamespace(text=text, elapsed_s=0.01, prompt_tokens=10,
                               completion_tokens=5, total_tokens=15,
                               http_status=200, first_delta_s=0.01)


class FakeSpeaker:
    def __init__(self):
        self.buf = ""

    def begin(self):
        self.buf = ""

    def feed_delta(self, text):
        self.buf += text

    def finish(self):
        return SimpleNamespace(text=self.buf, first_delta_s=0.01,
                               first_voice_s=0.02, first_voice_content_s=0.02,
                               sentences=[{"text": self.buf}], elapsed_s=0.05)

    def abort(self):
        pass


def make_conv(script):
    tmp = tempfile.mkdtemp(prefix="v10_")
    client = FakeLLM(script)
    conv = CookingConversation(
        state_file=str(Path(tmp) / "state.json"), client=client)
    return conv, FakeSpeaker(), client


def turn(conv, spk, text):
    return conv.reply_stream(text, spk)


class TestThreeStages(unittest.TestCase):
    def test_stage_enum_is_four_states(self):
        self.assertEqual({s.value for s in Stage},
                         {"IDLE", "PREPARATION", "COOKING", "FEEDBACK"})

    def test_scenario_a_tomato_egg(self):
        conv, spk, client = make_conv([
            "准备西红柿、鸡蛋和蒜就够了。",
            "记下了，三个鸡蛋、两个西红柿，不放葱。",
            "先把西红柿切块，蒜切末，鸡蛋打散。",
            "都切好了的话，我们就开始炒。",
            "刚才说到先把鸡蛋炒散盛出来。",
            "接着炒西红柿，出汁后再把鸡蛋倒回去。",
            "不想称重没关系，按三个鸡蛋、两个西红柿做就行。",
            "好，锅烧热倒油，油面晃动就下蛋液。",
            "食用油大约二十毫升，分两次用。",
            "味道怎么样？",
            "记下了，这次偏甜，下次糖减一点。",
        ])
        s = conv.session

        turn(conv, spk, "我今天想吃西红柿炒鸡蛋。")
        self.assertEqual(s.dish_names, ["西红柿炒鸡蛋"])
        self.assertEqual(s.current_stage, Stage.PREPARATION)
        self.assertEqual(client.calls, 1)

        turn(conv, spk, "我有三个鸡蛋两个西红柿，我不喜欢吃葱。")
        self.assertEqual(s.ingredient_qty["鸡蛋"]["quantity"], 3)
        self.assertEqual(s.ingredient_qty["西红柿"]["quantity"], 2)
        self.assertIn("葱", s.disliked_ingredients)
        self.assertEqual(client.calls, 2)

        turn(conv, spk, "材料都准备好了，我们开始备菜吧。")
        self.assertIsNotNone(s.prep)
        self.assertEqual(client.calls, 3, "备菜指令必须调用 LLM")

        # 问句、重复、继续：都不推进阶段，也都要请求 LLM
        for text in ("菜我都切好吗？", "刚才没听清，再说一遍。", "之后呢？"):
            before = s.current_stage
            turn(conv, spk, text)
            self.assertEqual(s.current_stage, before)
        self.assertEqual(client.calls, 6)

        turn(conv, spk, "我不想称重，可以直接做吗？")
        self.assertFalse(s.cooking_authorized)
        self.assertEqual(s.current_stage, Stage.PREPARATION)

        turn(conv, spk, "行了，开始炒菜吧。")
        self.assertEqual(s.current_stage, Stage.COOKING)
        self.assertTrue(s.cooking_authorized)

        turn(conv, spk, "要放多少油？")
        self.assertEqual(s.current_stage, Stage.COOKING)
        msgs = conv.build_messages("要放多少油？")
        joined = "\n".join(m["content"] for m in msgs)
        self.assertIn("食用油", joined)

        turn(conv, spk, "炒好了，已经出锅了。")
        self.assertEqual(s.current_stage, Stage.FEEDBACK)

        turn(conv, spk, "这次有点太甜了。")
        self.assertTrue(s.feedback)
        self.assertEqual(s.feedback[-1]["tags"], ["偏甜"])
        self.assertEqual(s.feedback[-1]["dish"], "西红柿炒鸡蛋")
        saved = json.loads(Path(conv.state_file).read_text(encoding="utf-8"))
        self.assertTrue(saved["feedback"])
        self.assertEqual(saved["feedback"][-1]["tags"], ["偏甜"])

    def test_scenario_b_yuxiang_pork(self):
        conv, spk, client = make_conv([
            "准备猪里脊、木耳、胡萝卜、泡椒、姜和蒜。",
            "两百克猪里脊，记下了。",
            "两百克肉配四十克胡萝卜左右。",
            "好，按三百克猪里脊重新算。",
            "三百克肉配六十克胡萝卜左右。",
            "没有木耳可以用香菇代替，口感会软一点。",
            "记下了，不放葱。",
            "先把肉切丝腌上，胡萝卜切丝，木耳泡发。",
            "鱼香汁用白糖二十四克、醋十五毫升、生抽十二毫升。",
            "刚才说的是白糖和醋。",
        ])
        s = conv.session

        turn(conv, spk, "我想做鱼香肉丝。")
        self.assertEqual(s.dish_names, ["鱼香肉丝"])
        self.assertEqual(client.calls, 1)

        turn(conv, spk, "我有两百克猪里脊。")
        self.assertEqual(s.ingredient_weights["猪里脊"]["grams"], 200)
        self.assertEqual(s.ingredient_weights["猪里脊"]["source"], "user_stated")

        turn(conv, spk, "胡萝卜放多少？")
        self.assertEqual(s.current_stage, Stage.PREPARATION)
        before = _carrot_amount(s)
        self.assertAlmostEqual(before, 40.0, places=1)

        turn(conv, spk, "等一下，我刚才称错了，是三百克猪肉。")
        self.assertEqual(len(s.ingredient_weights), 1)
        self.assertAlmostEqual(s.ingredient_weights["猪里脊"]["grams"], 300.0)
        self.assertAlmostEqual(_carrot_amount(s), 60.0, places=1)

        turn(conv, spk, "那胡萝卜呢？")
        self.assertEqual(client.calls, 5)
        self.assertEqual(s.current_stage, Stage.PREPARATION)

        turn(conv, spk, "我没有木耳怎么办？")
        self.assertIn("木耳", s.missing_ingredients)
        self.assertEqual(s.current_stage, Stage.PREPARATION)

        turn(conv, spk, "我不喜欢吃葱。")
        self.assertIn("葱", s.disliked_ingredients)
        self.assertNotIn("葱", s.available_ingredients)

        turn(conv, spk, "开始备菜吧。")
        self.assertIsNotNone(s.prep)
        self.assertEqual(client.calls, 8)

        turn(conv, spk, "鱼香汁怎么调？")
        msgs = conv.build_messages("鱼香汁怎么调？")
        joined = "\n".join(m["content"] for m in msgs)
        self.assertIn("白糖", joined)
        self.assertEqual(s.current_stage, Stage.PREPARATION)

        turn(conv, spk, "刚才那两种调料再说一遍。")
        self.assertEqual(client.calls, 10)
        self.assertEqual(s.current_stage, Stage.PREPARATION)
        # 偏好、重量、缺料都没有被后续对话冲掉
        self.assertIn("葱", s.disliked_ingredients)
        self.assertIn("木耳", s.missing_ingredients)
        self.assertAlmostEqual(s.ingredient_weights["猪里脊"]["grams"], 300.0)

    def test_unauthorized_fire_sentence_is_blocked(self):
        conv, spk, _ = make_conv([
            "准备西红柿和鸡蛋。",
            "现在开火，倒油下锅吧。",
        ])
        s = conv.session
        turn(conv, spk, "我想吃西红柿炒鸡蛋")
        r = turn(conv, spk, "然后呢")
        self.assertNotIn("倒油下锅", r.text)
        self.assertIn("还不能开火", r.text)
        self.assertEqual(s.current_stage, Stage.PREPARATION)
        self.assertFalse(s.cooking_authorized)

    def test_patch_cannot_self_authorize_cooking(self):
        conv, spk, _ = make_conv([
            "准备西红柿和鸡蛋。",
            '好的。[[STATE]]{"stage":"COOKING"}[[/STATE]]',
        ])
        s = conv.session
        turn(conv, spk, "我想吃西红柿炒鸡蛋")
        r = turn(conv, spk, "可以吗")
        self.assertEqual(r.patch.get("stage_rejected"), "COOKING")
        self.assertEqual(s.current_stage, Stage.PREPARATION)
        self.assertFalse(s.cooking_authorized)

    def test_patch_weight_must_come_from_user(self):
        conv, spk, _ = make_conv([
            "准备猪里脊。",
            '好。[[STATE]]{"weights":{"猪里脊":{"grams":500}}}[[/STATE]]',
        ])
        s = conv.session
        turn(conv, spk, "我想做鱼香肉丝")
        r = turn(conv, spk, "然后呢")
        self.assertIn("rejected_weights", r.patch)
        self.assertNotIn("猪里脊", s.ingredient_weights)


def _carrot_amount(session: CookingSession) -> float:
    recipe = session.recipe_for("鱼香肉丝")
    scaled = session._scaled_for(recipe)
    for item in scaled.items:
        if item.item.name == "胡萝卜":
            return float(item.scaled_amount)
    raise AssertionError("配方里没有胡萝卜")


if __name__ == "__main__":
    unittest.main(verbosity=2)