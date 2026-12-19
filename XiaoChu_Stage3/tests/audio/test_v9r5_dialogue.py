#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第九阶段第五次修订验收测试：真人语音异常场景回放 + 用户批量确认 + 流程失控防护。

全部通过与真人语音相同的流式对话入口 CookingConversation.reply_stream() 驱动，
使用模拟 LLM、模拟 ASR 文本与模拟播放器；不联网、不启动麦克风和摄像头、不调用付费 API。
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

from cooking_dialogue import CookingConversation
from cooking_session import CookingSession, Stage


class FakeLLM:
    """模拟 DeepSeek 客户端：按预设脚本逐轮返回；支持流式增量回调。"""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    def _next(self) -> str:
        text = self.script[self.calls] if self.calls < len(self.script) \
            else "好的。"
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
    """模拟流式播放器：只收集文本，不做真实 TTS/音频。"""

    def __init__(self):
        self.buf = ""
        self.spoken: list = []

    def begin(self):
        self.buf = ""

    def feed_delta(self, s: str):
        self.buf += s

    def finish(self):
        return SimpleNamespace(text=self.buf, first_delta_s=0.01,
                               first_voice_s=0.02,
                               first_voice_content_s=0.02,
                               sentences=[{"text": self.buf}],
                               elapsed_s=0.05)

    def speak_text(self, text: str):
        self.spoken.append(text)
        return SimpleNamespace(text=text, first_delta_s=None,
                               first_voice_s=0.01,
                               first_voice_content_s=0.01,
                               sentences=[{"text": text}],
                               elapsed_s=0.02)


def make_conv(script=(), tmp=None):
    tmp = tmp or tempfile.mkdtemp(prefix="v9r5_")
    client = FakeLLM(script)
    spk = FakeSpeaker()
    conv = CookingConversation(
        state_file=str(Path(tmp) / "state.json"), client=client)
    return conv, spk, client


def stream_turn(conv, spk, text):
    return conv.reply_stream(text, spk)


class TestRealVoiceReplay(unittest.TestCase):
    """完整回放真人语音异常场景（流式入口）。"""

    def test_01_full_replay_three_stage(self):
        conv, spk, client = make_conv([
            "准备西红柿、鸡蛋和蒜就够了。",
            "记下了，需要的时候再问我用量。",
            "先把西红柿洗净切块，蒜切末，再把三个鸡蛋打进碗里搅散。",
            "可以，准备好了就说开始炒菜。",
            "锅烧热，倒食用油，油面开始晃动就下鸡蛋。",
            "味道怎么样？",
        ])
        s = conv.session

        # 1) 选菜：LLM 回答，ASR 误识别被纠正
        r1 = stream_turn(conv, spk, "我今天想吃胸柿炒鸡蛋")
        self.assertEqual(s.dish_names, ["西红柿炒鸡蛋"])
        self.assertFalse(r1.no_llm)
        self.assertNotIn("胸柿", r1.text)

        # 2) 数量 + 忌口
        stream_turn(conv, spk, "我现在有三个鸡蛋，两个西红柿，我不喜欢吃葱")
        self.assertEqual(s.ingredient_qty["鸡蛋"]["quantity"], 3)
        self.assertEqual(s.ingredient_qty["西红柿"]["quantity"], 2)
        self.assertIn("葱", s.disliked_ingredients)

        # 3) 开始备菜：参考任务生成，但阶段仍是 PREPARATION
        r3 = stream_turn(conv, spk, "好，开始备菜吧")
        self.assertIsNotNone(s.prep)
        self.assertEqual(s.current_stage, Stage.PREPARATION)
        self.assertFalse(r3.no_llm)

        # 4) 问句不能当成开火授权
        stream_turn(conv, spk, "我不想称重，可以直接做吗？")
        self.assertFalse(s.cooking_authorized)
        self.assertEqual(s.current_stage, Stage.PREPARATION)

        # 5) 明确授权 → COOKING
        stream_turn(conv, spk, "行了，开始炒菜吧")
        self.assertEqual(s.current_stage, Stage.COOKING)
        self.assertTrue(s.cooking_authorized)
        self.assertEqual(client.calls, 5)

        # 6) 出锅 → FEEDBACK
        stream_turn(conv, spk, "炒好了，已经出锅了")
        self.assertEqual(s.current_stage, Stage.FEEDBACK)

        # 7) 反馈落盘
        stream_turn(conv, spk, "这次有点太甜了")
        self.assertTrue(s.feedback)
        self.assertEqual(s.feedback[-1]["tags"], ["偏甜"])
        self.assertEqual(s.feedback[-1]["dish"], "西红柿炒鸡蛋")

        data = s.to_dict()
        blob = json.dumps(data, ensure_ascii=False)
        self.assertIn("feedback", blob)
        self.assertIn("cooking_authorized", blob)


class TestDishNormalization(unittest.TestCase):
    """菜名语义标准化：规则轨道与 LLM 补丁轨道必须走同一入口。"""

    def test_02_patch_dish_standardized(self):
        s = CookingSession()
        applied = s.apply_patch({"add_dishes": ["胸柿炒鸡蛋"]})
        self.assertEqual(s.dish_names, ["西红柿炒鸡蛋"])
        self.assertTrue(applied.get("dish_corrected"))

    def test_03_taste_never_becomes_dish(self):
        s = CookingSession()
        s.apply_patch({"add_dishes": ["甜口"]})
        self.assertEqual(s.dish_names, [])

    def test_04_low_confidence_not_merged(self):
        from cooking_session import normalize_dish_name
        std, conf = normalize_dish_name("蛋炒饭")
        self.assertEqual(std, "蛋炒饭")
        self.assertEqual(conf, 0.0)


class TestNoRunaway(unittest.TestCase):
    """prep=null 与未最终确认时，任何入口都不得指导开火。"""

    def test_05_unknown_dish_still_answers_with_llm(self):
        conv, spk, client = make_conv(
            ["佛跳墙我这边还没有可靠配方。", "好，那就按你说的来。"])
        s = conv.session
        r1 = stream_turn(conv, spk, "我想吃佛跳墙")
        self.assertIn("佛跳墙", s.dish_names)
        self.assertFalse(r1.no_llm)
        # 用户明确要求开火：尊重用户，不再被本地规则拦下
        r2 = stream_turn(conv, spk, "直接开始炒吧")
        self.assertEqual(client.calls, 2)
        self.assertEqual(s.current_stage, Stage.COOKING)
        self.assertTrue(s.cooking_authorized)

    def test_06_stream_guard_blocks_fire_when_prep_none(self):
        conv, spk, client = make_conv(
            ["佛跳墙我这边还没有配方。",
             "好的，现在起锅烧油，直接开火炒吧。"])
        stream_turn(conv, spk, "我想吃佛跳墙")
        r2 = stream_turn(conv, spk, "然后做什么")
        self.assertNotIn("起锅烧油", r2.stream.text)
        self.assertIn("还不能开火", r2.stream.text)

    def test_07_explicit_cook_mid_prep_authorized(self):
        conv, spk, _ = make_conv(["好的。", "好的。", "好，我们开始炒。"])
        stream_turn(conv, spk, "我想吃鱼香肉丝")
        stream_turn(conv, spk, "有猪里脊和胡萝卜，开始备菜吧")
        s = conv.session
        self.assertIsNotNone(s.prep)
        stream_turn(conv, spk, "直接开始做饭吧")
        # v10：明确的开火表达就是授权，备菜进度不再拦人
        self.assertTrue(s.cooking_authorized)
        self.assertEqual(s.current_stage, Stage.COOKING)


class TestBatchConfirm(unittest.TestCase):
    """用户主动批量确认：范围正确、不伪造实测、不误吞部分完成。"""

    def _prep(self, tmp, utter="我想吃鱼香肉丝，开始备菜吧"):
        conv, spk, _ = make_conv(["好的。"], tmp=tmp)
        stream_turn(conv, spk, "我想吃鱼香肉丝")
        stream_turn(conv, spk, "有猪里脊和胡萝卜，开始备菜吧")
        return conv

    def test_08_process_batch_only_processing(self):
        conv = self._prep(tempfile.mkdtemp())
        s = conv.session
        s.handle_prep_turn("菜已经全部切好了")
        proc = [t for t in s.prep.tasks
                if t.stage == "INGREDIENT_PROCESSING"]
        self.assertTrue(all(t.status == "completed" for t in proc))
        weigh = [t for t in s.prep.tasks
                 if t.stage in ("MAIN_WEIGHING", "SIDE_WEIGHING")]
        self.assertTrue(all(t.status != "completed" for t in weigh))

    def test_09_partial_with_negation_not_swallowed(self):
        conv = self._prep(tempfile.mkdtemp())
        s = conv.session
        # 部分完成只作用于当前组：先推到切配阶段
        for _ in range(8):
            if s.prep.current_group() \
                    and s.prep.current_group().stage == "INGREDIENT_PROCESSING":
                break
            s.handle_prep_turn("好了")
        self.assertEqual(s.prep.current_group().stage,
                         "INGREDIENT_PROCESSING")
        s.handle_prep_turn("胡萝卜切好了，猪里脊还没切")
        done = {t.ingredient: t.status for t in s.prep.tasks
                if t.stage == "INGREDIENT_PROCESSING"}
        self.assertEqual(done.get("胡萝卜"), "completed")
        self.assertEqual(done.get("猪里脊"), "pending")

    def test_10_user_confirmed_no_fake_weight(self):
        conv = self._prep(tempfile.mkdtemp())
        s = conv.session
        s.handle_prep_turn("这些我都准备好了")
        weigh = [t for t in s.prep.tasks
                 if t.stage in ("MAIN_WEIGHING", "SIDE_WEIGHING")]
        self.assertTrue(weigh)
        for t in weigh:
            if t.status == "completed":
                self.assertTrue(t.user_confirmed)
                self.assertFalse(t.actual_amount, "不得伪造实测重量")
        self.assertFalse(s.prep.can_start_cooking())

    def test_11_current_group_only(self):
        conv = self._prep(tempfile.mkdtemp())
        s = conv.session
        g = s.prep.current_group()
        tasks = s.prep.group_tasks(g)
        self.assertTrue(tasks)
        s.handle_prep_turn("这个我提前弄好了")
        self.assertTrue(all(t.status == "completed" for t in tasks))
        rest = [t for t in s.prep.tasks if t not in tasks]
        self.assertTrue(any(t.status != "completed" for t in rest))



class TestReferenceAmounts(unittest.TestCase):
    """电子秤是辅助功能：估算/参考值不冒充实测，也不阻止开火。"""

    BASE = ["好的。"] * 8

    def _start(self):
        conv, spk, client = make_conv(self.BASE)
        s = conv.session
        stream_turn(conv, spk, "我今天想吃西红柿炒鸡蛋")
        return conv, spk, s

    def test_01_estimate_only_ready(self):
        conv, spk, s = self._start()
        stream_turn(conv, spk, "我现在有三个鸡蛋然后两个西红柿")
        stream_turn(conv, spk, "好那我们先开始备菜吧")
        s.handle_prep_turn("这些我都准备好了")
        s.handle_prep_turn("好了")
        self.assertTrue(s.prep.finished)
        self.assertEqual(s.current_stage, Stage.PREPARATION)
        # 没称重也允许用户开火
        s.ingest("行了，开始炒菜吧")
        s.end_turn()
        self.assertEqual(s.current_stage, Stage.COOKING)

    def test_02_actual_weight_refreshes_checklist(self):
        conv, spk, s = self._start()
        stream_turn(conv, spk, "好那我们先开始备菜吧")
        s.handle_prep_turn("这些我都准备好了")
        s.handle_prep_turn("鸡蛋一百五十克")
        hit = [t for t in s.prep.tasks
               if t.kind == "weigh" and t.ingredient == "鸡蛋"]
        self.assertTrue(hit)
        self.assertEqual(hit[0].actual_amount, 150.0)
        reqs = " ".join(s.prep.unfinished_requirements())
        self.assertNotIn("没有记录实际重量", reqs)

    def test_03_no_qty_no_weight_reference_ok(self):
        conv, spk, s = self._start()
        stream_turn(conv, spk, "好那我们先开始备菜吧")
        s.handle_prep_turn("这些我都准备好了")
        self.assertFalse(s.prep.can_start_cooking())
        s.handle_prep_turn("好了")
        weigh = [t for t in s.prep.tasks if t.kind == "weigh"]
        self.assertTrue(all(t.actual_amount is None for t in weigh))
        self.assertEqual(s.ingredient_weights, {})

    def test_04_missing_mention_does_not_advance(self):
        conv, spk, s = self._start()
        stream_turn(conv, spk, "好那我们先开始备菜吧")
        s.handle_prep_turn("这些我都准备好了")
        s.handle_prep_turn("好像还有遗漏")
        self.assertFalse(s.cooking_authorized)
        self.assertEqual(s.current_stage, Stage.PREPARATION)

    def test_05_estimate_never_actual(self):
        conv, spk, s = self._start()
        stream_turn(conv, spk, "我现在有三个鸡蛋然后两个西红柿")
        stream_turn(conv, spk, "好那我们先开始备菜吧")
        q = s.ingredient_qty.get("鸡蛋")
        self.assertIsNotNone(q)
        self.assertEqual(q.get("weight_source"), "estimated_by_count")
        self.assertIsNone(q.get("actual_weight_g"))
        self.assertEqual(q.get("estimated_weight_g"), 150.0)
        self.assertNotIn("鸡蛋", s.ingredient_weights)
        weigh = [t for t in s.prep.tasks if t.kind == "weigh"
                 and t.ingredient == "鸡蛋"]
        if weigh:
            self.assertIsNone(weigh[0].actual_amount)

if __name__ == "__main__":
    unittest.main(verbosity=2)
