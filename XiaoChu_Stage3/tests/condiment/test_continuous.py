# -*- coding: utf-8 -*-
"""离线单元测试: 连续调料识别 + 自动播报（不启动摄像头 / 麦克风 / 音频设备）。

覆盖:
  - 同一调料不重复播报
  - 更换调料自动播报
  - 移走后重新放入可以再次播报
  - 短暂识别失败不会重复播报
  - 播报期间推理不中断（真实线程并发）
  - 过期待播报结果能够被清除
  - 播报期间只保留最新稳定待播报结果
  - 同一帧不重复推理 / 过期帧丢弃
  - 运行日志与 summary 落盘
  - 原有调料匹配回归（含新增米醋类别）

运行:
  .venv_vis/bin/python -m pytest tests/condiment -q
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from condiment_reader.continuous import (  # noqa: E402
    AnnouncementScheduler,
    PHRASES,
    SeasoningAnnouncer,
    StabilityTracker,
    announce_text,
    greeting_text,
)
from condiment_reader.continuous_runtime import (  # noqa: E402
    ContinuousRunner,
    render_dashboard,
)


# --------------------------------------------------------------------------- #
# 测试桩
# --------------------------------------------------------------------------- #
class AutoFrameSource:
    """按固定间隔不断产生新帧。"""

    def __init__(self, interval_s: float = 0.01, age_s: float = 0.0) -> None:
        self.interval_s = interval_s
        self.age_s = age_s
        self.seq = 0
        self.frames = 0
        self.closed = False
        self._last = 0.0

    def latest(self):
        now = time.monotonic()
        if now - self._last < self.interval_s:
            return None
        self._last = now
        self.seq += 1
        self.frames += 1
        return self.seq, {"seq": self.seq}, self.age_s

    def capture_stats(self):
        return {"frames": self.frames, "fps": None}

    def close(self):
        self.closed = True


class StaticFrameSource:
    """始终返回同一帧序号（用于验证不会重复推理）。"""

    def __init__(self, seq: int = 1, age_s: float = 0.0) -> None:
        self.seq = seq
        self.age_s = age_s
        self.frames = 0
        self.closed = False

    def latest(self):
        return self.seq, {"seq": self.seq}, self.age_s

    def capture_stats(self):
        return {"frames": self.frames, "fps": None}

    def close(self):
        self.closed = True


class CountingSpeaker:
    def __init__(self) -> None:
        self.spoken = []
        self._lock = threading.Lock()

    def speak(self, text: str) -> float:
        with self._lock:
            self.spoken.append(text)
        return 0.0


class BlockingSpeaker(CountingSpeaker):
    """speak 阻塞到 release，用于模拟真实播放期间。"""

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def speak(self, text: str) -> float:
        super().speak(text)
        self.entered.set()
        self.release.wait(10.0)
        return 0.0


class FirstCallBlockingSpeaker(CountingSpeaker):
    """只阻塞第一次播报（模拟启动问候语），之后立即返回。"""

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def speak(self, text: str) -> float:
        with self._lock:
            self.spoken.append(text)
            first = len(self.spoken) == 1
        if first:
            self.entered.set()
            self.release.wait(10.0)
        return 0.0


def make_infer(key="soy_light", matched=True, name_en="light soy sauce",
               name_zh="生抽", text="LIGHT SOY SAUCE"):
    def infer(_frame):
        return {
            "matched": matched,
            "condiment": key if matched else None,
            "name_en": name_en if matched else "",
            "name_zh": name_zh if matched else "",
            "ocr_items": [{"text": text, "confidence": 0.9}] if matched else [],
            "timing": {"det_ms": 30.0, "rec_ms": 20.0},
            "match": {"matched": matched,
                      "confidence": 0.9 if matched else 0.0},
        }
    return infer


def wait_for(predicate, timeout=3.0, interval=0.01):
    end = time.time() + timeout
    while time.time() < end:
        if predicate():
            return True
        time.sleep(interval)
    return False


def make_runner(source, infer, speaker=None, **kwargs):
    params = dict(speak_fn=(speaker.speak if speaker else (lambda t: 0.0)),
                  greeting=False, log_dir=None, poll_s=0.002)
    params.update(kwargs)
    return ContinuousRunner(source, infer, **params)


def simulate(keys, tracker, scheduler, start=0.0, step=0.2):
    """无硬件模拟: 每步一次推理, 播报线程空闲时立即取走待播报。"""
    announced = []
    t = start
    for key in keys:
        result = tracker.observe(key, now=t)
        if result.gap_cleared:
            scheduler.reset()
        scheduler.update(result.confirmed, result.votes, now=t)
        item = scheduler.take(now=t)
        if item is not None:
            announced.append(item.condiment)
            scheduler.mark_done(item.condiment)
        t += step
    return announced, t


# --------------------------------------------------------------------------- #
# 稳定性 / 去重
# --------------------------------------------------------------------------- #
def test_same_condiment_announced_once():
    tracker = StabilityTracker(5, 3, clear_after_s=2.0)
    scheduler = AnnouncementScheduler(pending_ttl_s=6.0)
    announced, _ = simulate(["soy_light"] * 12, tracker, scheduler)
    assert announced == ["soy_light"]


def test_change_condiment_announces_new():
    tracker = StabilityTracker(5, 3, clear_after_s=2.0)
    scheduler = AnnouncementScheduler(pending_ttl_s=6.0)
    announced, _ = simulate(["soy_light"] * 6 + ["soy_dark"] * 6,
                            tracker, scheduler)
    assert announced == ["soy_light", "soy_dark"]


def test_removed_then_replaced_announces_again():
    tracker = StabilityTracker(5, 3, clear_after_s=2.0)
    scheduler = AnnouncementScheduler(pending_ttl_s=6.0)
    # 2s 内 12 个空观察(step=0.2) -> 触发清除; 再放入同一瓶 -> 再次播报
    announced, _ = simulate(["soy_light"] * 5 + [None] * 12 + ["soy_light"] * 5,
                            tracker, scheduler)
    assert announced == ["soy_light", "soy_light"]


def test_brief_failure_does_not_repeat():
    tracker = StabilityTracker(5, 3, clear_after_s=2.0)
    scheduler = AnnouncementScheduler(pending_ttl_s=6.0)
    announced, _ = simulate(["soy_light"] * 5 + [None] * 2 + ["soy_light"] * 3,
                            tracker, scheduler)
    assert announced == ["soy_light"]


def test_expired_pending_cleared_when_seasoning_removed():
    scheduler = AnnouncementScheduler(pending_ttl_s=2.0)
    scheduler.update("soy_light", votes=3, now=0.0)
    scheduler.update("soy_light", votes=3, now=0.1)
    assert scheduler.pending is not None
    assert scheduler.update(None, now=2.2) == "expired"
    assert scheduler.pending is None
    assert scheduler.take(now=2.3) is None


def test_single_confirmation_is_not_enough_to_speak():
    scheduler = AnnouncementScheduler(pending_ttl_s=6.0)
    event = scheduler.update("soy_light", votes=3, now=0.0)
    assert event == ""
    assert scheduler.pending is None
    scheduler.update("soy_light", votes=3, now=0.1)
    assert scheduler.pending is not None


def test_alternating_ocr_keys_do_not_thrash_speech():
    """两瓶/两次读数逐帧交替时, 不应反复播报(防抖)。"""
    tracker = StabilityTracker(5, 3, clear_after_s=2.0)
    scheduler = AnnouncementScheduler(pending_ttl_s=6.0)
    keys = ["soy_light", "soy_dark"] * 10
    announced, _ = simulate(keys, tracker, scheduler)
    assert announced == []


def test_insufficient_votes_stays_silent():
    tracker = StabilityTracker(5, 3, clear_after_s=2.0)
    scheduler = AnnouncementScheduler(pending_ttl_s=6.0)
    announced, _ = simulate(["soy_light", "soy_light"] + [None, None, None],
                            tracker, scheduler)
    assert announced == []


def test_window_and_votes_are_configurable():
    tracker = StabilityTracker(window_size=7, min_votes=5, clear_after_s=2.0)
    result = tracker.observe("cooking_wine", now=0.0)
    assert result.votes == 1 and result.confirmed is None
    for i in range(1, 5):
        result = tracker.observe("cooking_wine", now=i * 0.1)
    assert result.confirmed == "cooking_wine" and result.votes == 5


def test_pending_expires():
    scheduler = AnnouncementScheduler(pending_ttl_s=2.0)
    scheduler.update("soy_light", votes=3, now=0.0)
    scheduler.update("soy_light", votes=3, now=0.1)   # 连续二次确认 -> 入队
    assert scheduler.pending is not None
    event = scheduler.update(None, now=2.5)      # 超过 TTL
    assert event == "expired"
    assert scheduler.pending is None
    assert scheduler.take(now=2.6) is None


def test_latest_stable_result_replaces_older_pending():
    scheduler = AnnouncementScheduler(pending_ttl_s=6.0)
    scheduler.update("soy_light", votes=3, now=0.0)
    scheduler.update("soy_light", votes=3, now=0.1)
    scheduler.update("soy_dark", votes=3, now=0.2)
    event = scheduler.update("soy_dark", votes=3, now=0.3)
    assert event == "replaced"
    item = scheduler.take(now=0.4)
    assert item is not None and item.condiment == "soy_dark"


def test_no_duplicate_pending_while_in_flight():
    scheduler = AnnouncementScheduler(pending_ttl_s=6.0)
    scheduler.update("soy_light", votes=3, now=0.0)
    scheduler.update("soy_light", votes=3, now=0.05)
    item = scheduler.take(now=0.1)
    assert item.condiment == "soy_light"
    scheduler.update("soy_light", votes=5, now=0.2)   # 播报中重复确认
    assert scheduler.pending is None
    scheduler.mark_done("soy_light")
    scheduler.update("soy_light", votes=5, now=0.3)   # 已播报 -> 不重复
    assert scheduler.pending is None


# --------------------------------------------------------------------------- #
# 播报线程与推理并发
# --------------------------------------------------------------------------- #
def test_inference_continues_while_announcing():
    speaker = BlockingSpeaker()
    source = AutoFrameSource(interval_s=0.005)
    runner = make_runner(source, make_infer("soy_light"), speaker)
    try:
        runner.start()
        assert wait_for(lambda: speaker.entered.is_set(), timeout=2.0)
        before = runner.stats.total_inferences
        time.sleep(0.3)
        during = runner.stats.total_inferences
        assert runner.audio_status().startswith("SPEAKING")
        assert during >= before + 3, (before, during)
        assert runner.snapshot()["audio_status"].startswith("SPEAKING")
    finally:
        speaker.release.set()
        runner.stop()
    assert speaker.spoken and "light soy sauce" in speaker.spoken[0]


def test_same_condiment_not_announced_twice_end_to_end():
    speaker = CountingSpeaker()
    source = AutoFrameSource(interval_s=0.005)
    runner = make_runner(source, make_infer("soy_light"), speaker)
    try:
        runner.start()
        assert wait_for(lambda: runner.stats.total_inferences >= 10, timeout=2.0)
        time.sleep(0.2)
    finally:
        runner.stop()
    light = [t for t in speaker.spoken if "light soy sauce" in t]
    assert len(light) == 1


def test_pending_expires_while_greeting_blocks():
    events = []
    speaker = FirstCallBlockingSpeaker()
    source = AutoFrameSource(interval_s=0.005)
    runner = make_runner(source, make_infer("soy_dark", name_en="dark soy sauce"),
                         speaker, greeting=True, pending_ttl_s=0.3,
                         on_event=lambda k, f: events.append(k))
    try:
        runner.start()
        assert wait_for(lambda: speaker.entered.is_set(), timeout=2.0)
        assert wait_for(lambda: runner.scheduler.pending is None
                        and runner.stats.total_inferences >= 6, timeout=1.5)
        assert "announce_pending" in events
        assert "announce_expired" in events
        speaker.release.set()
        assert wait_for(lambda: len(speaker.spoken) >= 2, timeout=2.0)
        time.sleep(0.3)
        # 过期条目被清除, 但调料仍在画面中 -> 播报当前这一瓶(仅一次)
        assert len(speaker.spoken) == 2
        assert "dark soy sauce" in speaker.spoken[1]
    finally:
        speaker.release.set()
        runner.stop()


def test_only_latest_stable_result_is_spoken_after_greeting():
    calls = {"n": 0}
    speaker = FirstCallBlockingSpeaker()

    def scripted_infer(_frame):
        calls["n"] += 1
        key = "soy_light" if calls["n"] <= 4 else "soy_dark"
        name_en = "light soy sauce" if key == "soy_light" else "dark soy sauce"
        return {
            "matched": True, "condiment": key,
            "name_en": name_en, "name_zh": "生抽" if key == "soy_light" else "老抽",
            "ocr_items": [{"text": name_en, "confidence": 0.9}],
            "timing": {"det_ms": 30.0, "rec_ms": 20.0},
            "match": {"matched": True, "confidence": 0.9},
        }

    source = AutoFrameSource(interval_s=0.005)
    runner = make_runner(source, scripted_infer, speaker,
                         greeting=True, pending_ttl_s=10.0)
    try:
        runner.start()
        assert wait_for(lambda: speaker.entered.is_set(), timeout=2.0)
        assert wait_for(lambda: runner.scheduler.pending is not None
                        and runner.scheduler.pending.condiment == "soy_dark",
                        timeout=2.0)
        speaker.release.set()
        assert wait_for(lambda: len(speaker.spoken) >= 2, timeout=2.0)
        time.sleep(0.2)
        assert "dark soy sauce" in speaker.spoken[1]
        assert all("light soy sauce" not in t for t in speaker.spoken[1:])
    finally:
        speaker.release.set()
        runner.stop()


# --------------------------------------------------------------------------- #
# 帧处理
# --------------------------------------------------------------------------- #
def test_same_frame_is_not_inferred_twice():
    runner = make_runner(StaticFrameSource(seq=7), make_infer("soy_light"))
    try:
        runner.start()
        time.sleep(0.25)
    finally:
        runner.stop()
    assert runner.stats.total_inferences == 1


def test_stale_frame_is_dropped():
    runner = make_runner(StaticFrameSource(seq=1, age_s=2.5),
                         make_infer("soy_light"), max_frame_age_s=1.0)
    try:
        runner.start()
        time.sleep(0.2)
    finally:
        runner.stop()
    assert runner.stats.total_inferences == 0
    assert runner.stats.stale_frames == 1


# --------------------------------------------------------------------------- #
# 日志 / 仪表盘
# --------------------------------------------------------------------------- #
def test_session_logs_and_summary_written(tmp_path):
    source = AutoFrameSource(interval_s=0.005)
    runner = make_runner(source, make_infer("soy_light"),
                         CountingSpeaker(), log_dir=str(tmp_path),
                         log_interval_s=0.1)
    try:
        runner.start()
        assert wait_for(lambda: runner.stats.total_inferences >= 5, timeout=2.0)
        time.sleep(0.25)
    finally:
        runner.stop()

    sessions = [p for p in tmp_path.iterdir() if p.is_dir()]
    assert len(sessions) == 1
    session = sessions[0]
    events = [json.loads(line) for line in
              (session / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    kinds = {e["kind"] for e in events}
    assert {"session_start", "inference", "session_stop"} <= kinds
    summary = json.loads((session / "summary.json").read_text(encoding="utf-8"))
    assert summary["total_inferences"] >= 5
    assert summary["duration_s"] >= 0
    assert (session / "dashboard.log").exists()


def test_dashboard_marks_unavailable_metrics_as_na():
    text = render_dashboard({})
    assert "Recognized Text         : N/A" in text
    assert "Detected Seasoning      : N/A" in text
    assert "BPU Usage               : N/A" in text
    assert "CPU Usage               : N/A" in text
    assert "Board Temperature       : N/A" in text
    assert "Actual Inference FPS    : N/A" in text
    assert "Camera Capture FPS      : N/A" in text


def test_dashboard_separates_capture_fps_and_inference_fps():
    text = render_dashboard({"capture_fps": 15.0, "capture_frames": 90,
                            "infer_fps": 7.0, "total_inferences": 42})
    assert "Camera Capture FPS      : 15.0" in text
    assert "Actual Inference FPS    : 7.0" in text


# --------------------------------------------------------------------------- #
# 播报文本
# --------------------------------------------------------------------------- #
def test_greeting_text_exact():
    assert greeting_text("en") == "Sure! Please show me your seasonings one by one."
    assert greeting_text("zh")


@pytest.mark.parametrize("key,needle", [
    ("soy_light", "light soy sauce"),
    ("soy_dark", "dark soy sauce"),
    ("cooking_wine", "cooking wine"),
    ("sesame_oil", "sesame oil"),
    ("rice_vinegar", "rice vinegar"),
])
def test_announce_text_en_covers_supported_classes(key, needle):
    text = announce_text("en", key)
    assert needle in text.lower()
    assert announce_text("zh", key)


def test_announce_text_unknown_class_is_silent():
    assert announce_text("en", "unknown_condiment") == ""


# --------------------------------------------------------------------------- #
# 原有调料匹配回归
# --------------------------------------------------------------------------- #
def test_matcher_regression_existing_classes():
    from condiment_reader.keyword_matcher import CondimentMatcher

    matcher = CondimentMatcher()
    cases = [
        ([{"text": "STSAMEOIL", "confidence": 0.87}], "sesame_oil"),
        ([{"text": "nium LightSoy Sauc", "confidence": 0.8}], "soy_light"),
        ([{"text": "DARK SOY SAUCE", "confidence": 0.9}], "soy_dark"),
        ([{"text": "COOKING WINE", "confidence": 0.9}], "cooking_wine"),
        ([{"text": "米醋", "confidence": 0.9}], "rice_vinegar"),
    ]
    for items, expected in cases:
        assert matcher.match(items)["condiment"] == expected, items


def test_matcher_regression_no_guessing():
    from condiment_reader.keyword_matcher import CondimentMatcher

    matcher = CondimentMatcher()
    assert matcher.match([{"text": "SOY SAUCE", "confidence": 0.95}])["matched"] is False
    assert matcher.match([{"text": "LEE KUM KEE 500ML", "confidence": 0.95}])["matched"] is False
    assert matcher.match([{"text": "DUNCLE", "confidence": 0.82}])["matched"] is False


def test_assist_fallback_use_table_unchanged():
    from condiment_reader.assist import _FALLBACK_USE

    assert {"soy_light", "soy_dark", "sesame_oil", "cooking_wine"} <= set(_FALLBACK_USE)