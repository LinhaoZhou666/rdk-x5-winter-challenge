#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第五阶段离线模拟测试：VAD + ASR + TTS 半双工闭环。

不启动麦克风、不通过音箱出声：
- 用五段真人录音按 100ms 分块模拟麦克风流；
- play_fn 用假播放器（只 sleep 0.3s），真实完成 TTS 合成以便测内存与耗时；
- 在机器人「播放期间」把回复音频灌回队列，模拟最坏情况下的自回声，
  验证丢弃窗口 + VAD reset + 队列清理能阻止回声被识别成用户指令。

用法：.venv_voice/bin/python tests/audio/test_voice_loop.py
"""

from __future__ import annotations

import json
import queue
import sys
import threading
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.voice.asr_engine import load_wav_mono  # noqa: E402
from src.voice.voice_assistant import (  # noqa: E402
    ParecStream, VoiceAssistant, peak_kb, rss_kb, temps,
)

CLIPS = [f"output/asr/live/rec_20261214_173314_0{i}.wav" for i in range(1, 6)]
EXPECTED = [
    "我今天想吃西红柿炒鸡蛋",
    "我现在有一百二十五点五克猪肉",
    "我不喜欢吃葱也不要放香菜",
    "我家里没有生抽可以用老抽代替吗",
    "等一下我刚才没听清楚你再说一遍",
]
REPORT = ROOT / "tests" / "audio" / "voice_loop_benchmark.json"


class FakePlay:
    """假播放器：记录调用、暴露当前播放文件，sleep 模拟播放时长（不出声）。"""

    def __init__(self, sleep_s: float = 0.3):
        self.sleep_s = sleep_s
        self.calls: list = []
        self.last_path: str | None = None

    def __call__(self, path: str) -> None:
        self.calls.append(path)
        self.last_path = path
        time.sleep(self.sleep_s)


def norm(text: str) -> str:
    skip = "，。！？、；：,.!?;: \n\t“”\"'"
    return "".join(ch for ch in text if ch not in skip)


def check(cond: bool, msg: str, failures: list) -> None:
    if cond:
        print(f"  ✓ {msg}")
    else:
        print(f"  ✗ {msg}")
        failures.append(msg)


def main() -> int:
    failures: list = []
    fail_notes: list = []
    t_before = temps()
    print(f"测试前温度：{t_before}")

    play = FakePlay(0.3)
    t_load = time.monotonic()
    asst = VoiceAssistant(play_fn=play, guard_ms=300, reply_mode="echo")
    load_wall = time.monotonic() - t_load
    mem_after_load = {"rss_kb": rss_kb(), "hwm_kb": peak_kb()}
    print(f"三模型加载：{asst.load_s}，进程 {load_wall:.2f}s")
    print(f"加载后内存：RSS {mem_after_load['rss_kb']} kB / HWM {mem_after_load['hwm_kb']} kB")

    # ---------- 欢迎语缓存 ----------
    w1 = asst.ensure_welcome()
    mtime1 = Path(w1["path"]).stat().st_mtime
    w2 = asst.ensure_welcome()
    check(Path(w1["path"]).exists(), f"欢迎语 WAV 已生成：{w1['path']}", failures)
    if w1["cached"]:
        print(f"  - 欢迎语已存在缓存（{w1['duration_s']}s），本次跳过合成")
    else:
        check(w1["elapsed_s"] > 0,
              f"首次合成耗时 {w1['elapsed_s']}s（音频 {w1['duration_s']}s）", failures)
    check(w2["cached"] and Path(w1["path"]).stat().st_mtime == mtime1,
          "二次调用命中缓存（未重新合成、mtime 不变）", failures)

    # ---------- 模拟麦克风流 ----------
    sr = asst.vad.sample_rate
    chunk_n = int(sr * 0.1)  # 100ms
    stream = ParecStream(sr, latency_ms=0, chunk_ms=100, max_chunks=20,
                         drop_event=asst._drop)
    asst.stream = stream          # 复用生产代码的队列/清理逻辑（不 start，不调 parec）
    asst._t0 = time.monotonic()
    asst.turns.clear()

    echo_stats: list = []
    echo_cache: dict = {}

    def push(samples):
        pushed = 0
        for i in range(0, len(samples), chunk_n):
            if asst._drop.is_set():
                return pushed       # 采集线程在此状态只丢弃
            try:
                stream._q.put(samples[i:i + chunk_n], timeout=2)
                pushed += len(samples[i:i + chunk_n])
            except queue.Full:
                return pushed
        return pushed

    done = threading.Event()

    def script() -> None:
        for idx, rel in enumerate(CLIPS):
            samples, _ = load_wav_mono(str(ROOT / rel), sr)
            push(samples)

            # 等机器人开始回答（drop 置位）→ 把它的回复音频灌回队列（最坏情况回声）
            injected = 0
            deadline = time.time() + 12
            while time.time() < deadline:
                if asst._drop.is_set():
                    path = play.last_path
                    if path is None:
                        time.sleep(0.005)
                        continue
                    if path not in echo_cache:
                        echo_cache[path], _ = load_wav_mono(path, sr)
                    echo = echo_cache[path]
                    while asst._drop.is_set():
                        for i in range(0, len(echo), chunk_n):
                            if not asst._drop.is_set():
                                break
                            try:
                                stream._q.put_nowait(echo[i:i + chunk_n])
                                injected += len(echo[i:i + chunk_n])
                            except queue.Full:
                                pass
                            time.sleep(0.001)
                    break
                if len(asst.turns) > idx:
                    break            # 已错过回声窗口
                time.sleep(0.01)
            echo_stats.append(injected)

            # 等这一轮彻底结束
            while len(asst.turns) <= idx and time.time() < deadline + 20:
                time.sleep(0.01)
        done.set()

    th = threading.Thread(target=script, daemon=True)
    th.start()

    t_loop = time.monotonic()
    while not done.is_set() or not stream._q.empty():
        chunk = stream.get(timeout=0.2)
        if chunk is not None:
            asst.feed(chunk)
        if time.monotonic() - t_loop > 150:
            print("✗ 测试超时（150s）")
            failures.append("timeout")
            break
    th.join(timeout=10)
    loop_wall = time.monotonic() - t_loop

    # ---------- 断言 ----------
    print("\n=== 断言 ===")
    check(len(asst.turns) == 5, f"恰好 5 轮交互（实际 {len(asst.turns)}）", failures)
    for i, rec in enumerate(asst.turns):
        exp = EXPECTED[i] if i < len(EXPECTED) else ""
        check(norm(rec.asr_text) == norm(exp),
              f"turn {i+1} 识别正确：{rec.asr_text}", failures)
        check(rec.reply == asst.reply_template.format(text=rec.asr_text),
              f"turn {i+1} 回复模板正确", failures)
        check(rec.latency_s > 0, f"turn {i+1} 说完→回答 {rec.latency_s}s", failures)
    check(sum(1 for x in echo_stats if x > 0) >= 4,
          f"回声注入覆盖 {sum(1 for x in echo_stats if x > 0)}/5 轮（样本 {sum(echo_stats)}）",
          failures)
    check(all("好的，我听到你说" not in r.asr_text for r in asst.turns),
          "没有任何一轮把机器人自己的回复识别成用户语音", failures)

    # ---------- 汇总 ----------
    mem_final = {"rss_kb": rss_kb(), "hwm_kb": peak_kb()}
    t_after = temps()
    lat = [r.latency_s for r in asst.turns]
    print(f"\n交互循环耗时 {loop_wall:.1f}s；内存 RSS {mem_final['rss_kb']} kB / "
          f"HWM {mem_final['hwm_kb']} kB")
    if lat:
        print(f"说完→回答：平均 {sum(lat)/len(lat):.2f}s，范围 {min(lat):.2f}–{max(lat):.2f}s")
    print(f"测试后温度：{t_after}")

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "mode": "offline-simulated (no mic, no speaker)",
        "load_s": asst.load_s,
        "load_wall_s": round(load_wall, 3),
        "mem_after_load": mem_after_load,
        "mem_final": mem_final,
        "welcome": {"cached_first_run": not w1["cached"], "synth_s": w1["elapsed_s"],
                    "audio_s": w1["duration_s"], "second_call_cached": w2["cached"]},
        "turns": [r.as_dict() for r in asst.turns],
        "echo_injected_samples": echo_stats,
        "loop_wall_s": round(loop_wall, 3),
        "temp_before_c": t_before,
        "temp_after_c": t_after,
        "sink_latency_est_s": asst.sink_latency_s,
        "failures": failures,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告：{REPORT}")
    if failures:
        print(f"结果：FAIL（{len(failures)} 项）")
        return 1
    print("结果：PASS（全部断言通过）")
    return 0


if __name__ == "__main__":
    sys.exit(main())