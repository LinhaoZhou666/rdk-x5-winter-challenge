#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""优化前后离线性能对比：整段合成（旧架构） vs 流式分句合成（新架构）。

- 固定中文烹饪文本 15/30/60/100/150 字五档，不经 LLM、不启动麦克风、不出声；
- 旧架构口径：整段合成完成后才开始播放（first_play = 整段 synth 耗时）；
- 新架构口径：第一句就绪即开始播放（first_voice），播放期间继续合成；
- 句间断流估计：按各句 ready_s 与 duration_s 模拟播放推进，统计合成
  跟不上播放的空洞（gap）总时长——真实播放中该空洞就是「句间停顿」；
- 记录 CPU%、RSS/峰值、温度；结果写入 tests/audio/stream_perf_compare.json。

用法：.venv_voice/bin/python tests/audio/stream_perf_compare.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "voice"))

from tts_engine import get_engine        # noqa: E402
from stream_tts import StreamSpeaker     # noqa: E402

OUT_JSON = ROOT / "tests" / "audio" / "stream_perf_compare.json"
TEXTS = {
    "15字": "今天我们来做一道番茄炒蛋吧。",
    "30字": "好的，今天我们来做一道番茄炒蛋。请先准备两个番茄和三个鸡蛋。",
    "60字": ("好的，今天我们来做一道番茄炒蛋。请先准备两个番茄和三个鸡蛋。"
             "锅里倒少许油，油热后先炒鸡蛋，炒至八成熟盛出备用。然后加入番茄翻炒。"),
    "100字": ("好的，今天我们来做一道番茄炒蛋。请先准备两个番茄和三个鸡蛋。"
              "锅里倒少许油，油热后先炒鸡蛋，炒至八成熟盛出备用。然后加入番茄翻炒。"
              "加入少许盐和糖调味，小火煮两分钟，让汤汁变得浓稠一些。最后把鸡蛋倒回锅里。"),
    "150字": ("今天我们来做一道红烧肉。请先准备五花肉五百克，切成三厘米见方的块。"
              "锅里放少许油，加入冰糖小火炒出糖色。把肉块下锅翻炒上色，"
              "加入料酒、生抽和老抽。倒入热水没过肉面，大火烧开后转小火炖四十分钟。"
              "最后开大火收汁，汤汁浓稠就可以出锅了。趁热吃味道最好。"),
}


def temps() -> dict:
    out = {}
    for z in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            out[z.name] = round(int((z / "temp").read_text().strip()) / 1000, 1)
        except Exception:
            pass
    return out


def vm(key: str) -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(key + ":"):
            return int(line.split()[1])
    return 0


def est_gaps(sentences) -> "tuple[float, float]":
    """模拟播放推进，返回（空洞总时长, 最大单次空洞）。"""
    prev_end, total, worst = 0.0, 0.0, 0.0
    for s in sentences:
        start = max(s["ready_s"], prev_end)
        gap = start - prev_end
        total += gap
        worst = max(worst, gap)
        prev_end = start + s["duration_s"]
    return round(total, 3), round(worst, 3)


def main() -> int:
    engine = get_engine(str(ROOT / "config" / "voice.yaml"))
    print(f"[load] TTS {engine.load_time_s:.2f}s sr={engine.sample_rate} "
          f"(num_threads 见 voice.yaml)")
    engine.synthesize("热身。")   # 排除首次推理初始化
    sp = StreamSpeaker(engine, ROOT, {"warm_cache_on_init": False})

    t0 = temps()
    cpu0, wall0 = time.process_time(), time.monotonic()
    rows = []
    for label, text in TEXTS.items():
        # 旧架构：整段合成（播放开始 = 合成结束）
        old = engine.synthesize(text)
        # 新架构：流式分句（不出声，模拟播放推进）
        st = sp.speak_text(text, play=False)
        gap_total, gap_worst = est_gaps(st.sentences)
        row = {
            "label": label, "chars": len(text),
            "audio_s": round(old.duration_s, 2),
            "old": {
                "first_play_s": round(old.elapsed_s, 2),      # 整段合成完才开始播
                "synth_total_s": round(old.elapsed_s, 2),
                "rtf": round(old.rtf, 3),
            },
            "new": {
                "first_voice_s": st.first_voice_s,            # 首句就绪即播
                "first_voice_content_s": st.first_voice_content_s,
                "synth_total_s": round(st.synth_total_s, 2),
                "elapsed_s": st.elapsed_s,
                "sentences": len(st.sentences),
                "gap_total_s": gap_total, "gap_worst_s": gap_worst,
            },
            "improvement_first_voice": round(
                (old.elapsed_s - (st.first_voice_s or 0)) / old.elapsed_s * 100, 1),
        }
        rows.append(row)
        print(f"\n[{label} {row['chars']}字] 音频 {row['audio_s']}s")
        print(f"  旧: 首次播放(=整段合成完) {row['old']['first_play_s']}s "
              f"(RTF {row['old']['rtf']})")
        print(f"  新: 首句就绪 {row['new']['first_voice_s']}s | "
              f"合成总耗时 {row['new']['synth_total_s']}s | "
              f"{row['new']['sentences']} 句 | 句间断流 {gap_total}s（最大 {gap_worst}s）")
        print(f"  首次出声提前 {row['improvement_first_voice']}%")

    cpu_pct = (time.process_time() - cpu0) / (time.monotonic() - wall0) * 100
    report = {
        "num_threads_source": "config/voice.yaml",
        "cpu_pct_total": round(cpu_pct, 1),
        "rss_kb": vm("VmRSS"), "peak_kb": vm("VmHWM"),
        "temp_before": t0, "temp_after": temps(),
        "rows": rows,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nCPU {report['cpu_pct_total']}% | RSS {report['rss_kb']} kB | "
          f"HWM {report['peak_kb']} kB | 温度 {t0 and max(t0.values())}C -> "
          f"{max(report['temp_after'].values())}C")
    print(f"报告：{OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
