#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第八阶段第三次修订回归：候选事实层、查询识别、计时口径。

锁定三件事：
1. 规则解析先产出候选事实，未确认的食材不进入正式记忆；
2. 问句（"我刚才说我不吃什么来着"）不写记忆，混合句只记陈述部分；
3. 本地配方分支不请求 LLM，耗时字段区分 LLM / 本地生成。

运行：
    cd /home/sunrise/Chinese-Cooking-Assistant
    .venv_voice/bin/python -m unittest tests.audio.test_memory_revision -v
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
from cooking_session import CookingSession  # noqa: E402
from voice_assistant import TurnRecord, VoiceAssistant  # noqa: E402

UTTS = [
    "我今天想吃鱼香肉丝",
    "我现在有三百克朱理解",
    "我不吃葱而且没有胡萝卜",
    "那我需要准备哪些调料各多少",
    "我刚才说我不吃什么来着",
]


def _session() -> CookingSession:
    tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
    tmp.close()
    return CookingSession(state_file=tmp.name)


class RecordingClient:
    """记录调用次数：验证正常烹饪对话确实经过 LLM。"""

    model = "recording"
    url = "fake"
    calls = 0

    def chat(self, messages, **kwargs):
        RecordingClient.calls += 1
        return SimpleNamespace(
            text="白糖二十四克，醋十五毫升。", elapsed_s=0.01,
            prompt_tokens=10, completion_tokens=5, total_tokens=15,
            http_status=200)

    def chat_stream(self, messages, on_delta=None, **kwargs):
        RecordingClient.calls += 1
        text = "白糖二十四克，醋十五毫升。"
        if on_delta:
            on_delta(text)
        return SimpleNamespace(
            text=text, elapsed_s=0.01, prompt_tokens=10,
            completion_tokens=5, total_tokens=15, http_status=200,
            first_delta_s=0.01)

class FakeSpeaker:
    def __init__(self):
        self.texts = []
        self.buf = ""

    def begin(self):
        self.buf = ""

    def feed_delta(self, text):
        self.buf += text

    def finish(self):
        self.texts.append(self.buf)
        return SimpleNamespace(
            text=self.buf, elapsed_s=2.0, first_voice_s=0.5,
            first_voice_content_s=0.5, first_delta_s=0.01,
            sentences=[{"duration_s": 1.0}], synth_total_s=1.5,
            playback_backend="none")

    def abort(self):
        pass

    def speak_text(self, text):
        self.texts.append(text)
        return SimpleNamespace(
            elapsed_s=2.0, first_voice_s=0.5, first_voice_content_s=0.5,
            sentences=[{"duration_s": 1.0}], synth_total_s=1.5,
            playback_backend="none")

def _replay(with_patch: bool) -> CookingSession:
    s = _session()
    for i, u in enumerate(UTTS):
        s.ingest(u)
        if with_patch and i == 1:
            s.apply_patch({"weights": {"猪里脊": {"grams": 300}},
                           "available": ["猪里脊"]}, UTTS[1])
    s.end_turn()
    return s


class TestReplayWithPatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session = _replay(True)
        cls.state = cls.session.to_dict()

    def test_expected_state(self):
        self.assertEqual(self.state["selected_dishes"], ["鱼香肉丝"])
        self.assertEqual(self.state["available_ingredients"], ["猪里脊"])
        self.assertEqual(self.state["missing_ingredients"], ["胡萝卜"])
        self.assertEqual(self.state["excluded_ingredients"], ["葱"])
        self.assertEqual(self.state["ingredient_weights"]["猪里脊"]["grams"], 300.0)
        self.assertEqual(self.state["current_stage"], "PREPARATION")

    def test_no_invalid_names_anywhere(self):
        dumped = json.dumps(self.state, ensure_ascii=False)
        self.assertNotIn("朱理解", dumped)
        self.assertNotIn("什么来着", dumped)
        self.assertEqual(self.state["pending_candidates"], [])

    def test_raw_asr_text_preserved(self):
        s = _session()
        s.ingest("我今天想吃鱼香肉丝")
        facts = s.ingest("我现在有三百克朱理解")
        self.assertEqual(facts["raw_text"], "我现在有三百克朱理解")
        self.assertIn("朱理解", facts["raw_text"])
        self.assertTrue(facts.get("pending"))

    def test_candidate_merge_is_recorded(self):
        s = _session()
        s.ingest("我今天想吃鱼香肉丝")
        s.ingest("我现在有三百克朱理解")
        applied = s.apply_patch({"weights": {"猪里脊": {"grams": 300}}},
                                "我现在有三百克朱理解")
        self.assertEqual(applied["resolved_candidates"],
                         [{"from": "朱理解", "to": "猪里脊", "grams": 300.0}])


class TestReplayWithoutPatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session = _replay(False)
        cls.state = cls.session.to_dict()

    def test_formal_memory_stays_clean(self):
        self.assertEqual(self.state["available_ingredients"], [])
        self.assertEqual(self.state["ingredient_weights"], {})
        self.assertEqual(self.state["excluded_ingredients"], ["葱"])
        self.assertEqual(self.state["missing_ingredients"], ["胡萝卜"])

    def test_candidate_is_parked_not_committed(self):
        names = {c["name"] for c in self.state["pending_candidates"]}
        self.assertIn("朱理解", names)
        dumped = json.dumps({k: v for k, v in self.state.items()
                             if k != "pending_candidates"}, ensure_ascii=False)
        self.assertNotIn("朱理解", dumped)

    def test_no_query_words_in_memory(self):
        self.assertNotIn("什么来着", json.dumps(self.state["excluded_ingredients"],
                                                ensure_ascii=False))


class TestQueryVersusStatement(unittest.TestCase):
    QUERIES = [
        "我刚才说我不吃什么来着",
        "我有什么食材",
        "我缺少什么",
        "我刚才说有多少克肉",
        "我不喜欢吃什么",
        "我家里有什么来着",
    ]

    def test_queries_change_nothing(self):
        for q in self.QUERIES:
            with self.subTest(q=q):
                s = _session()
                s.ingest("我想吃鱼香肉丝")
                s.ingest("我不吃葱")
                s.ingest("我有三百克猪里脊")
                before = json.dumps(s.to_dict(), ensure_ascii=False, sort_keys=True)
                facts = s.ingest(q)
                after = json.dumps(s.to_dict(), ensure_ascii=False, sort_keys=True)
                self.assertEqual(before, after)
                self.assertTrue(facts.get("query_only"))

    def test_statements_still_recorded(self):
        s = _session()
        s.ingest("我不吃葱")
        s.ingest("我没有胡萝卜")
        s.ingest("我有三百克猪里脊")
        self.assertEqual(s.excluded_ingredients, ["葱"])
        self.assertEqual(s.missing_ingredients, ["胡萝卜"])
        self.assertEqual(s.ingredient_weights["猪里脊"]["grams"], 300.0)

    def test_mixed_sentence(self):
        s = _session()
        s.ingest("我想吃鱼香肉丝")
        facts = s.ingest("我不吃葱，那我还需要准备什么？")
        self.assertEqual(s.excluded_ingredients, ["葱"])
        self.assertTrue(facts.get("query_clauses"))
        self.assertEqual(s.available_ingredients, [])


class TestMergeSafety(unittest.TestCase):
    def test_patch_weight_for_another_ingredient_rejected(self):
        s = _session()
        s.ingest("我想吃鱼香肉丝")
        s.ingest("我有三百克土豆")
        applied = s.apply_patch({"weights": {"猪里脊": {"grams": 300}}},
                                "我有三百克土豆")
        # 用户说的是土豆，模型不得据此给猪里脊造一个“真实重量”
        self.assertIn("rejected_weights", applied)
        self.assertEqual(s.ingredient_weights["土豆"]["grams"], 300.0)
        self.assertNotIn("猪里脊", s.ingredient_weights)
        self.assertEqual(s.pending_candidates, [])

    def test_no_dish_context_no_merge(self):
        s = _session()
        s.ingest("我现在有三百克朱理解")
        applied = s.apply_patch({"weights": {"猪里脊": {"grams": 300}}},
                                "我现在有三百克朱理解")
        # 没有菜品上下文，不能凭重量把候选归并成猪里脊
        self.assertNotIn("resolved_candidates", applied)
        self.assertEqual({c["name"] for c in s.pending_candidates}, {"朱理解"})
        self.assertEqual(s.ingredient_weights["猪里脊"]["grams"], 300.0)

    def test_different_weight_no_merge(self):
        s = _session()
        s.ingest("我想吃鱼香肉丝")
        s.ingest("我现在有三百克朱理解")
        applied = s.apply_patch({"weights": {"猪里脊": {"grams": 200}}},
                                "我现在有三百克朱理解")
        # 重量不同，不能归并；候选继续挂起
        self.assertNotIn("resolved_candidates", applied)
        self.assertEqual({c["name"] for c in s.pending_candidates}, {"朱理解"})

    def test_invalid_patch_names_rejected(self):
        s = _session()
        applied = s.apply_patch({"excluded": ["什么来着"],
                                 "weights": {"三百克猪肉": 300}},
                                "三百克猪肉")
        # 问句残留不得进入忌口；带重量的名字必须拆成「猪肉」+300
        self.assertEqual(s.excluded_ingredients, [])
        self.assertEqual(list(s.ingredient_weights), ["猪肉"])
        self.assertEqual(s.ingredient_weights["猪肉"]["grams"], 300.0)
        for name in s.ingredient_weights:
            self.assertNotIn("克", name)
        self.assertNotIn("什么来着", applied.get("excluded", []))


class TestLocalTimingFields(unittest.TestCase):
    def _conv(self, session):
        return CookingConversation(
            session=session,
            state_file=str(Path(tempfile.mkstemp(suffix=".json")[1])),
            config_path=str(ROOT / "config" / "llm.yaml"),
            client=RecordingClient())

    def _ready_session(self):
        s = _session()
        s.ingest("我想吃鱼香肉丝")
        s.ingest("我有三百克猪里脊")
        s.end_turn()
        return s

    def test_text_mode_asks_llm_with_recipe_numbers(self):
        RecordingClient.calls = 0
        conv = self._conv(self._ready_session())
        out = conv.reply("那我一共要准备哪些调料各多少")
        self.assertFalse(out.no_llm)
        self.assertEqual(RecordingClient.calls, 1)
        msgs = conv.build_messages("那我一共要准备哪些调料各多少")
        joined = "\n".join(m["content"] for m in msgs)
        self.assertIn("白糖", joined)

    def test_stream_mode_asks_llm(self):
        RecordingClient.calls = 0
        conv = self._conv(self._ready_session())
        sp = FakeSpeaker()
        res = conv.reply_stream("那我一共要准备哪些调料各多少", sp)
        self.assertFalse(res.no_llm)
        self.assertEqual(RecordingClient.calls, 1)
        self.assertTrue(sp.texts)
        self.assertIn("白糖", sp.texts[0])

    def test_log_shows_na_when_no_llm(self):
        rec = TurnRecord(
            turn=1, asr_text="x", reply="y", reply_wav="", speech_s=0.0,
            vad_end_detect_s=0.0, user_end_est_s=0.0, asr_elapsed_s=0.0,
            reply_gen_s=0.01, tts_elapsed_s=2.0, tts_audio_s=3.0,
            play_start_sw_s=0.0, play_elapsed_s=0.0,
            acoustic_start_est_s=0.0, latency_s=0.0, drop_window_s=0.0,
            dropped_samples=0, cpu_pct=0.0, rss_kb=0, temp_c={},
            reply_mode="llm", llm_elapsed_s=0.0,
            local_recipe_s=0.012, llm_called=False)
        text = VoiceAssistant._format_turn(rec)
        self.assertIn("LLM 未请求(N/A)", text)
        self.assertIn("本地配方 0.012s", text)
        self.assertNotIn("LLM 0.00s", text)

    def test_log_still_shows_llm_when_called(self):
        rec = TurnRecord(
            turn=2, asr_text="x", reply="y", reply_wav="", speech_s=0.0,
            vad_end_detect_s=0.0, user_end_est_s=0.0, asr_elapsed_s=0.0,
            reply_gen_s=0.01, tts_elapsed_s=2.0, tts_audio_s=3.0,
            play_start_sw_s=0.0, play_elapsed_s=0.0,
            acoustic_start_est_s=0.0, latency_s=0.0, drop_window_s=0.0,
            dropped_samples=0, cpu_pct=0.0, rss_kb=0, temp_c={},
            reply_mode="llm", llm_elapsed_s=0.64,
            prompt_tokens=120, completion_tokens=30, llm_called=True)
        text = VoiceAssistant._format_turn(rec)
        self.assertIn("LLM 0.64s", text)
        self.assertNotIn("N/A", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)