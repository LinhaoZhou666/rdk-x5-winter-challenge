#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""离线测试：语音助手内连续调料识别模式（不启动摄像头 / 麦克风 / 真实 TTS）。

覆盖：
  - 中英文开启/退出关键词、单次识别不误触发；
  - 同一瓶只播一次、换瓶自动播报、离场 2s 后可重播；
  - 短暂失败不重复、待播报单槽替换、TTL 过期；
  - 语言切换清除旧语言待播报；
  - 播报期间视觉事件仍持续产生；
  - VoiceAssistant._respond / feed 真正路由到新模式；
  - 进入/退出不触碰烹饪会话状态、模式内不调用 LLM；
  - 视觉服务不可用时安全回到普通对话；
  - VisionStream 协议收发与 close。

运行：
    cd /home/sunrise/Chinese-Cooking-Assistant
    .venv_voice/bin/python -m unittest tests.audio.test_seasoning_mode -v
"""

from __future__ import annotations

import collections
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "voice"))

from src.voice.language_state import LanguageState  # noqa: E402
from src.voice.seasoning_mode import SeasoningMode  # noqa: E402
from src.voice.vision_client import VisionStream  # noqa: E402
from src.voice.voice_assistant import VoiceAssistant  # noqa: E402


class Clock:
    def __init__(self) -> None:
        self.t = time.monotonic()

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += float(seconds)


class FakeStream:
    def __init__(self, ok: bool = True) -> None:
        self.ok = ok
        self.opened = False
        self.closed = False
        self.events = []
        self.camera_ready = True

    def open(self) -> bool:
        self.opened = True
        return self.ok

    def poll(self, timeout_s: float = 0.0):
        return self.events.pop(0) if self.events else None

    @property
    def alive(self) -> bool:
        return self.opened and not self.closed

    def close(self) -> None:
        self.closed = True

    def inference(self, key=None, matched=None, latency=90.0, **extra):
        if matched is None:
            matched = key is not None
        ev = {
            "event": "inference",
            "seq": len(self.events) + 1,
            "matched": matched,
            "condiment": key if matched else None,
            "name_en": key or "",
            "name_zh": key or "",
            "confidence": 0.9 if matched else 0.0,
            "ocr_items": [{"text": key or "", "confidence": 0.9}],
            "latency_ms": latency,
            "timing": {"det_ms": 10.0, "rec_ms": 40.0},
            "infer_fps": 5.0,
            "capture_fps": 30.0,
        }
        ev.update(extra)
        self.events.append(ev)
        return ev


class FakeVAD:
    def __init__(self) -> None:
        self.min_silence_ms = 800
        self.sample_rate = 16000
        self.window_size = 1600
        self.pre_roll_ms = 0
        self.segments = []
        self.reset_calls = 0

    def accept(self, _piece) -> None:
        pass

    def pop_segments(self):
        out, self.segments = self.segments, []
        return out

    def reset(self) -> None:
        self.reset_calls += 1


class FakeASR:
    def __init__(self, text: str = "") -> None:
        self.text = text

    def recognize_samples(self, _samples, _sr):
        return SimpleNamespace(text=self.text, elapsed_s=0.01)


class FakeTTS:
    def __init__(self) -> None:
        self.texts = []
        self.lang = "zh"

    def set_language(self, lang: str) -> None:
        self.lang = lang

    def synthesize(self, text: str, out_path=None):
        self.texts.append(text)
        return SimpleNamespace(path="/tmp/fake.wav", elapsed_s=0.01,
                               duration_s=0.01)


class FakeSpeaker:
    def __init__(self, block_event: threading.Event = None,
                 release_event: threading.Event = None) -> None:
        self.spoken = []
        self.started = threading.Event()
        self._block = block_event
        self._release = release_event

    def speak_text(self, text: str) -> None:
        self.spoken.append(text)
        self.started.set()
        if self._block is not None and self._release is not None:
            self._release.wait(3.0)


class FakeMicStream:
    def __init__(self) -> None:
        self.dropped_samples = 0

    def clear(self) -> None:
        pass


class FakeConv:
    def __init__(self, session=None) -> None:
        self.calls = []
        self.session = session

    def reply(self, text):
        self.calls.append(text)
        return SimpleNamespace(text="ok", elapsed_s=0.1, prompt_tokens=1,
                               completion_tokens=1, error_kind="",
                               local_gen_s=0.0, no_llm=False)

    def reply_stream(self, text, speaker):
        self.calls.append(text)
        raise AssertionError("模式测试不应走流式 LLM")


class FakeVisualIntent:
    def __init__(self, result: bool) -> None:
        self.result = result

    def is_visual_query(self, _text, _lang) -> bool:
        return self.result


def make_mode(tmp_path: Path, factory=None, clock: Clock = None,
              lang: str = "zh") -> SeasoningMode:
    mode = SeasoningMode(
        ROOT,
        config_path=str(ROOT / "config" / "continuous_seasoning.yaml"),
        lang=lang,
        stream_factory=factory,
        clock=clock or Clock(),
    )
    mode.log_dir = str(tmp_path / "logs")
    return mode


def make_assistant(mode: SeasoningMode, lang: str = "zh") -> VoiceAssistant:
    a = object.__new__(VoiceAssistant)
    a.reply_mode = "echo"
    a.llm_stream = False
    a.conv = None
    a.visual_intent = None
    a.vision = None
    a.visual_cfg = {"enabled": False}
    a.lang = LanguageState(lang)
    a.asr = FakeASR("")
    a.vad = FakeVAD()
    a.tts = FakeTTS()
    a.speaker = FakeSpeaker()
    a._play = lambda _path: None
    a._sleep = lambda _s: None
    a._drop = threading.Event()
    a.stream = FakeMicStream()
    a._pending_pcm = []
    a._hist = collections.deque(maxlen=100000)
    a._fed_total = 0
    a.turns = []
    a.turn_log = str(Path(tempfile.mkdtemp()) / "turns.jsonl")
    a.guard_ms = 0
    a._t0 = time.monotonic()
    a.sink_latency_s = None
    a.capture_cfg = {}
    a._xc_next = 0
    a.seasoning = mode
    a.empty_reply = "empty"
    a.empty_reply_en = "empty en"
    a.reply_template = "echo {text}"
    a.welcome_text = "welcome"
    return a


def push(mode: SeasoningMode, stream: FakeStream, key, n: int = 5,
         **extra) -> None:
    for _ in range(n):
        stream.inference(key, **extra)
    mode.poll()


class TestIntents(unittest.TestCase):
    def setUp(self) -> None:
        self.mode = make_mode(Path(tempfile.mkdtemp()))
        self.intent = self.mode.intent

    def test_chinese_enter_variants(self):
        texts = [
            "帮我识别一下这些调料。",
            "小厨，帮我看看这些调料",
            "帮我认识一下这些调味料",
            "开始识别调料",
            "开启调料识别",
            "进入调料识别模式",
            "开始连续识别",
            "我想认识一下这些调料",
        ]
        for text in texts:
            with self.subTest(text=text):
                self.assertTrue(self.intent.is_enter(text))

    def test_english_enter_variants(self):
        texts = [
            "Can you help me identify these seasonings?",
            "Help me identify these seasonings.",
            "Can you tell me what these seasonings are?",
            "Let's identify some seasonings.",
            "Start seasoning recognition.",
            "Start identifying seasonings.",
            "Enter seasoning recognition mode.",
            "I want to learn about these seasonings.",
            "Can you help me identify these condiments?",
            "Help me identify these sauces.",
        ]
        for text in texts:
            with self.subTest(text=text):
                self.assertTrue(self.intent.is_enter(text))

    def test_single_shot_questions_not_enter(self):
        for text in ["这是什么调料？", "What is this?",
                     "What is this seasoning?", "帮我看看这个调料"]:
            with self.subTest(text=text):
                self.assertFalse(self.intent.is_enter(text))

    def test_exit_variants(self):
        zh = ["识别结束", "结束识别", "停止识别", "退出识别",
              "退出识别模式", "不用识别了", "好了，谢谢", "好了就这些",
              "就这些了", "可以了谢谢", "返回对话模式"]
        en = ["That's all.", "That's all, thank you.", "That's it.",
              "That's enough.", "Thank you, that's all.",
              "Stop recognition.", "Stop identifying.", "Stop scanning.",
              "Exit recognition mode.", "Exit seasoning recognition.",
              "Go back to normal mode.", "I'm done.", "We're done."]
        for text in zh + en:
            with self.subTest(text=text):
                self.assertTrue(self.intent.is_exit(text))
        self.assertFalse(self.intent.is_exit("What is this?"))


class TestModeController(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.stream = FakeStream()
        self.clock = Clock()
        self.mode = make_mode(self.tmp, factory=lambda _p, _q: self.stream,
                              clock=self.clock)
        self.assertTrue(self.mode.enter("zh")[0])

    def tearDown(self) -> None:
        self.mode.close()

    def take_text(self):
        ann = self.mode.take_announcement()
        if ann:
            self.mode.mark_spoken(ann["condiment"], 0.1, ann["text"])
        return ann

    def test_same_seasoning_announced_once(self):
        push(self.mode, self.stream, "soy_light", 5)
        ann = self.take_text()
        self.assertIsNotNone(ann)
        self.assertEqual(ann["condiment"], "soy_light")
        push(self.mode, self.stream, "soy_light", 5)
        self.assertIsNone(self.take_text())
        self.assertEqual(self.mode.snapshot()["announced"], "soy_light")

    def test_change_seasoning_announces_new_one(self):
        push(self.mode, self.stream, "soy_light", 5)
        self.take_text()
        push(self.mode, self.stream, "soy_dark", 5)
        ann = self.take_text()
        self.assertEqual(ann["condiment"], "soy_dark")
        self.assertIn("老抽", ann["text"])

    def test_remove_then_reinsert_announces_again(self):
        push(self.mode, self.stream, "soy_light", 5)
        self.take_text()
        self.clock.advance(2.5)
        push(self.mode, self.stream, None, 1)
        self.assertIsNone(self.mode.snapshot()["announced"])
        push(self.mode, self.stream, "soy_light", 5)
        ann = self.take_text()
        self.assertEqual(ann["condiment"], "soy_light")

    def test_brief_failure_does_not_repeat(self):
        push(self.mode, self.stream, "soy_light", 5)
        self.take_text()
        push(self.mode, self.stream, None, 2)
        push(self.mode, self.stream, "soy_light", 3)
        self.assertIsNone(self.take_text())

    def test_pending_keeps_only_latest(self):
        push(self.mode, self.stream, "soy_light", 5)
        self.assertEqual(self.mode.scheduler.pending.condiment, "soy_light")
        push(self.mode, self.stream, "soy_dark", 5)
        self.assertEqual(self.mode.scheduler.pending.condiment, "soy_dark")
        ann = self.take_text()
        self.assertEqual(ann["condiment"], "soy_dark")

    def test_pending_expires(self):
        push(self.mode, self.stream, "soy_light", 5)
        self.assertIsNotNone(self.mode.scheduler.pending)
        self.clock.advance(7.0)
        self.mode.tick()
        self.assertIsNone(self.mode.scheduler.pending)
        self.assertIsNone(self.take_text())

    def test_language_switch_clears_pending(self):
        push(self.mode, self.stream, "soy_light", 5)
        self.assertIsNotNone(self.mode.scheduler.pending)
        self.mode.on_language("en")
        self.assertIsNone(self.mode.scheduler.pending)
        push(self.mode, self.stream, "soy_light", 5)
        ann = self.take_text()
        self.assertTrue(ann["text"].startswith("This is light soy sauce"))

    def test_no_inference_watchdog_falls_back(self):
        self.clock.advance(9.0)
        notice = self.mode.tick()
        self.assertEqual(notice, self.mode.unavailable("zh"))
        self.assertFalse(self.mode.active)
        self.assertTrue(self.stream.closed)

    def test_exit_clears_pending_and_stops_stream(self):
        push(self.mode, self.stream, "soy_light", 5)
        self.mode.exit("voice")
        self.assertFalse(self.mode.active)
        self.assertTrue(self.stream.closed)
        self.assertIsNone(self.take_text())

    def test_inference_producer_not_blocked_by_speech(self):
        push(self.mode, self.stream, "soy_light", 5)
        ann = self.mode.take_announcement()
        self.assertIsNotNone(ann)
        produced = {"n": 0}

        def produce():
            for _ in range(20):
                self.stream.inference("soy_light")
                produced["n"] += 1

        t = threading.Thread(target=produce)
        t.start()
        t.join(2.0)
        self.assertEqual(produced["n"], 20)
        self.mode.poll()
        self.assertGreaterEqual(self.mode.inferences_seen, 20)
        self.mode.mark_spoken(ann["condiment"], 0.1, ann["text"])


class TestVoiceRouting(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.stream = FakeStream()
        self.mode = make_mode(self.tmp, factory=lambda _p, _q: self.stream)
        self.a = make_assistant(self.mode, lang="zh")

    def tearDown(self) -> None:
        try:
            self.mode.close()
        except Exception:
            pass

    def speak(self, text: str):
        self.a.asr.text = text
        return self.a._respond([0.0] * 1600, 1.0)

    def test_chinese_enter_routes_to_mode_once(self):
        rec = self.speak("帮我识别一下这些调料。")
        self.assertTrue(self.mode.active)
        self.assertTrue(self.stream.opened)
        self.assertEqual(self.a.tts.texts, [self.mode.greeting("zh")])
        self.assertEqual(rec.reply, self.mode.greeting("zh"))
        self.assertFalse(rec.llm_called)

    def test_english_enter_after_language_switch(self):
        self.speak("Switch to English.")
        self.a.tts.texts.clear()
        self.speak("Can you help me identify these seasonings?")
        self.assertTrue(self.mode.active)
        self.assertEqual(self.mode.lang, "en")
        self.assertEqual(self.a.tts.texts, [self.mode.greeting("en")])

    def test_chinese_exit_routes_and_restores_dialogue(self):
        self.speak("帮我识别一下这些调料。")
        self.a.tts.texts.clear()
        rec = self.speak("识别结束。")
        self.assertFalse(self.mode.active)
        self.assertTrue(self.stream.closed)
        self.assertEqual(self.a.tts.texts, [self.mode.exit_reply("zh")])
        self.assertEqual(rec.reply, self.mode.exit_reply("zh"))
        # 退出后普通对话恢复，不再有调料播报
        self.a.tts.texts.clear()
        rec = self.speak("我想吃西红柿炒鸡蛋")
        self.assertIn("西红柿炒鸡蛋", rec.reply)

    def test_english_exit_routes(self):
        self.speak("Switch to English.")
        self.speak("Help me identify these seasonings.")
        self.a.tts.texts.clear()
        self.speak("That's all, thank you.")
        self.assertFalse(self.mode.active)
        self.assertEqual(self.a.tts.texts, [self.mode.exit_reply("en")])

    def test_language_switch_inside_mode_keeps_mode(self):
        self.speak("帮我识别一下这些调料。")
        push(self.mode, self.stream, "soy_light", 5)
        self.assertIsNotNone(self.mode.scheduler.pending)
        self.a.tts.texts.clear()
        self.speak("Switch to English.")
        self.assertTrue(self.mode.active)
        self.assertEqual(self.mode.lang, "en")
        self.assertIsNone(self.mode.scheduler.pending)
        self.assertEqual(self.a.tts.texts, ["Sure, I'll speak English now."])
        self.assertFalse(self.stream.closed)

    def test_duplicate_enter_does_not_create_second_task(self):
        opens = {"n": 0}

        def factory(path, params):
            opens["n"] += 1
            return self.stream

        mode = make_mode(self.tmp, factory=factory)
        self.a.seasoning = mode
        self.speak("帮我识别一下这些调料")
        self.a.tts.texts.clear()
        self.speak("开始识别调料")
        self.assertEqual(opens["n"], 1)
        self.assertTrue(mode.active)
        self.assertEqual(self.a.tts.texts, [])
        mode.close()

    def test_mode_silent_on_unrelated_speech_and_no_llm(self):
        self.a.reply_mode = "llm"
        self.a.conv = FakeConv()
        self.speak("帮我识别一下这些调料。")
        self.a.tts.texts.clear()
        rec = self.speak("今天天气不错")
        self.assertEqual(rec.reply, "")
        self.assertEqual(self.a.tts.texts, [])
        self.assertEqual(self.a.conv.calls, [])
        self.assertTrue(self.mode.active)
        self.assertFalse(rec.llm_called)

    def test_single_shot_visual_still_routes_to_original_path(self):
        self.a.visual_intent = FakeVisualIntent(True)
        self.a.vision = object()
        self.a.visual_cfg = {"enabled": True}
        self.a._visual_turn = lambda _text: (
            "[视觉识别事实] 识别结果: 生抽", {"fact": True})
        self.a.reply_mode = "llm"
        self.a.conv = FakeConv()
        rec = self.speak("这是什么调料？")
        self.assertFalse(self.mode.active)
        self.assertEqual(self.a.conv.calls, ["[视觉识别事实] 识别结果: 生抽"])
        self.assertEqual(rec.reply, "ok")

    def test_camera_not_ready_falls_back(self):
        self.mode.close()
        bad = FakeStream()
        bad.camera_ready = False
        mode = make_mode(self.tmp, factory=lambda _p, _q: bad)
        self.a.seasoning = mode
        rec = self.speak("帮我识别一下这些调料")
        self.assertFalse(mode.active)
        self.assertEqual(rec.reply, mode.unavailable("zh"))
        self.assertTrue(bad.closed)

    def test_vision_unavailable_falls_back(self):
        self.mode.close()
        bad = FakeStream(ok=False)
        mode = make_mode(self.tmp, factory=lambda _p, _q: bad)
        self.a.seasoning = mode
        rec = self.speak("帮我识别一下这些调料")
        self.assertFalse(mode.active)
        self.assertEqual(rec.reply, mode.unavailable("zh"))
        self.assertFalse(bad.opened and not bad.closed)

    def test_vision_lost_tick_returns_notice_and_exits(self):
        self.speak("帮我识别一下这些调料。")
        self.stream.closed = True
        notice = self.mode.tick()
        self.assertEqual(notice, self.mode.unavailable("zh"))
        self.assertFalse(self.mode.active)

    def test_cooking_state_untouched(self):
        class Stage:
            value = "cooking"

        class Session:
            current_stage = Stage()
            selected_dishes = ["西红柿炒鸡蛋"]
            ingredient_weights = {"番茄": {"grams": 300.0}}

        conv = FakeConv(session=Session())
        self.a.reply_mode = "llm"
        self.a.conv = conv
        before = json.dumps({
            "dishes": conv.session.selected_dishes,
            "weights": conv.session.ingredient_weights,
            "stage": conv.session.current_stage.value,
        }, sort_keys=True)
        self.speak("帮我识别一下这些调料。")
        self.speak("识别结束。")
        after = json.dumps({
            "dishes": conv.session.selected_dishes,
            "weights": conv.session.ingredient_weights,
            "stage": conv.session.current_stage.value,
        }, sort_keys=True)
        self.assertEqual(before, after)
        self.assertEqual(conv.calls, [])

    def test_feed_path_routes_enter(self):
        seg = SimpleNamespace(start=0, samples=[0.0] * 1600)
        self.a.vad.segments = [seg]
        self.a.asr.text = "帮我识别一下这些调料"
        recs = self.a.feed([0.0] * 3200)
        self.assertEqual(len(recs), 1)
        self.assertTrue(self.mode.active)
        self.assertEqual(recs[0].reply, self.mode.greeting("zh"))

    def test_tts_blocked_does_not_stop_vision_events(self):
        self.speak("帮我识别一下这些调料。")
        push(self.mode, self.stream, "soy_light", 5)
        ann = self.mode.take_announcement()
        self.assertIsNotNone(ann)
        block = threading.Event()
        release = threading.Event()
        speaker = FakeSpeaker(block, release)
        self.a.speaker = speaker
        t = threading.Thread(target=lambda: self.a._speak_seasoning_text(ann["text"]))
        t.start()
        self.assertTrue(speaker.started.wait(1.0))
        for _ in range(20):
            self.stream.inference("soy_dark")
        # 主线程被 TTS 阻塞期间，事件仍在进入队列，没有丢帧/停止推理
        self.assertEqual(len(self.stream.events), 20)
        release.set()
        t.join(2.0)
        self.mode.poll()
        self.assertGreaterEqual(self.mode.inferences_seen, 20)
        self.assertFalse(self.a._drop.is_set())
        self.mode.mark_spoken(ann["condiment"], 0.1, ann["text"])

    def test_announcement_uses_same_tts_and_resumes_listening(self):
        self.speak("帮我识别一下这些调料。")
        push(self.mode, self.stream, "soy_light", 5)
        ann = self.mode.take_announcement()
        self.assertIsNotNone(ann)
        self.a._speak_seasoning_announcement(ann)
        self.assertEqual(self.a.speaker.spoken, [ann["text"]])
        self.assertFalse(self.a._drop.is_set())
        self.assertGreaterEqual(self.a.vad.reset_calls, 1)
        self.assertEqual(self.mode.snapshot()["announced"], "soy_light")


class TestVisionStreamProtocol(unittest.TestCase):
    def test_open_poll_close(self):
        tmp = Path(tempfile.mkdtemp())
        sock_path = str(tmp / "vision.sock")
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(sock_path)
        srv.listen(1)
        got = {}
        done = threading.Event()

        def serve():
            conn, _ = srv.accept()
            try:
                buf = b""
                while b"\n" not in buf:
                    buf += conn.recv(4096)
                got["request"] = json.loads(buf.split(b"\n", 1)[0])
                conn.sendall(b'{"ok": true, "event": "started"}\n')
                conn.sendall(b'{"event": "inference", "seq": 1, "matched": true}\n')
                conn.sendall(b'{"event": "inference", "seq": 2, "matched": false}\n')
                conn.settimeout(2.0)
                try:
                    got["cmd"] = conn.recv(4096)
                except socket.timeout:
                    got["cmd"] = b""
            finally:
                conn.close()
                done.set()

        t = threading.Thread(target=serve, daemon=True)
        t.start()
        vs = VisionStream(sock_path, {"max_frame_age_s": 1.0}, timeout_s=3.0)
        self.assertTrue(vs.open())
        self.assertEqual(got["request"]["action"], "stream_start")
        events = []
        deadline = time.monotonic() + 2.0
        while len(events) < 2 and time.monotonic() < deadline:
            ev = vs.poll(0.1)
            if ev:
                events.append(ev)
        self.assertEqual([e.get("seq") for e in events], [1, 2])
        vs.close()
        self.assertFalse(vs.alive)
        self.assertTrue(done.wait(2.0))
        srv.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)