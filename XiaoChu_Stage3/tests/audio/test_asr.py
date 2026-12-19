#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tests/audio/test_asr.py — 第一轮自动测试：三段 TTS WAV 直接文件识别。

注意：本测试使用合成语音（TTS 产物）直接读文件识别，
不经过音箱播放->麦克风录音链路。
合成语音准确率不能代表真人麦克风语音的识别准确率，
真人测试将在下一轮单独进行。

输出：
- 逐段：原始文本 vs 识别文本（不做任何规则纠正，保留模型原始输出）
- 相似度（difflib 比率，仅量化观察用，不用于纠错）
- 性能：模型大小/加载耗时/逐段识别耗时/音频时长/RTF/CPU/峰值内存/温度
- 报告写入 tests/audio/asr_benchmark.json
"""

import difflib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.voice.asr_engine import get_engine  # noqa: E402

# TTS 原文（与 tests/audio/test_tts.py 一致）
CASES = [
    {"wav": "output/tts/seg1_greeting.wav",
     "ref": "你好，我是你的智能厨房助手，今天想吃点什么呢？",
     "focus": "问候语"},
    {"wav": "output/tts/seg2_menu.wav",
     "ref": "好的，今天我们来做一道番茄炒蛋。请先准备两个番茄和三个鸡蛋。",
     "focus": "菜名（番茄炒蛋）+ 数量（两个/三个）"},
    {"wav": "output/tts/seg3_weight.wav",
     "ref": "目前已经加入了一百二十五点五克番茄，还需要继续加入七十四点五克。",
     "focus": "小数 + 单位（125.5克 / 74.5克）"},
]

OUT_JSON = Path(__file__).parent / "asr_benchmark.json"


def read_temp():
    out = {}
    for z in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            out[z.name] = {
                "type": (z / "type").read_text().strip(),
                "temp_c": round(int((z / "temp").read_text().strip()) / 1000.0, 1),
            }
        except Exception:
            pass
    return out


def read_proc():
    parts = Path("/proc/self/stat").read_text().split()
    utime, stime = int(parts[13]), int(parts[14])
    proc = {"cpu_ticks": utime + stime, "clk_tck": os.sysconf("SC_CLK_TCK")}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "VmHWM:")):
            key, val, _unit = line.split()
            proc[key.rstrip(":")] = int(val) * 1024
    return proc


def main():
    report = {"note": "合成语音（TTS WAV 直接文件识别），不代表真人麦克风识别准确率",
              "cases": []}

    # ---- 模型大小 ----
    model_path = ROOT / "models/asr/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/model.int8.onnx"
    tokens_path = ROOT / "models/asr/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/tokens.txt"
    sizes = {
        "model_int8_MiB": round(model_path.stat().st_size / 1048576, 1),
        "tokens_KiB": round(tokens_path.stat().st_size / 1024, 1),
    }
    report["model_sizes"] = sizes
    print(f"=== 模型大小：int8 {sizes['model_int8_MiB']} MiB，tokens {sizes['tokens_KiB']} KiB ===")

    temps_before = read_temp()
    report["temp_before"] = temps_before
    print("=== 测试前温度 ===")
    for z, v in temps_before.items():
        print(f"  {z} ({v['type']}): {v['temp_c']} C")

    # ---- 模型加载（首次，只一次）----
    proc0 = read_proc()
    engine = get_engine()
    proc1 = read_proc()
    load_cpu_s = (proc1["cpu_ticks"] - proc0["cpu_ticks"]) / proc1["clk_tck"]
    report["load"] = {"elapsed_s": round(engine.load_time_s, 2),
                      "cpu_time_s": round(load_cpu_s, 2)}
    print(f"=== 模型加载：{engine.load_time_s:.2f}s (CPU 时间 {load_cpu_s:.2f}s) ===")

    # ---- 逐段识别（连续识别，模型已加载）----
    print("=== 逐段识别（合成语音，直接读文件）===")
    peak_hwm = 0
    total_asr = 0.0
    total_audio = 0.0
    for i, case in enumerate(CASES, 1):
        p0 = read_proc()
        result = engine.recognize_file(str(ROOT / case["wav"]))
        p1 = read_proc()
        cpu_s = (p1["cpu_ticks"] - p0["cpu_ticks"]) / p1["clk_tck"]
        avg_cores = cpu_s / result.elapsed_s if result.elapsed_s > 0 else 0
        peak_hwm = max(peak_hwm, p1.get("VmHWM", 0))
        ratio = difflib.SequenceMatcher(None, case["ref"], result.text).ratio()
        total_asr += result.elapsed_s
        total_audio += result.duration_s
        item = {
            "index": i,
            "focus": case["focus"],
            "wav": str(ROOT / case["wav"]),
            "ref": case["ref"],
            "hyp_raw": result.text,          # 模型原始输出，未做任何纠正
            "similarity": round(ratio, 3),
            "elapsed_s": round(result.elapsed_s, 2),
            "duration_s": round(result.duration_s, 2),
            "rtf": round(result.rtf, 3),
            "cpu_time_s": round(cpu_s, 2),
            "avg_cores": round(avg_cores, 2),
            "peak_rss_MiB": round(p1.get("VmHWM", 0) / 1048576, 1),
        }
        report["cases"].append(item)
        print(f"\n--- 第{i}段（关注点：{case['focus']}）---")
        print(f"  原文: {case['ref']}")
        print(f"  识别: {result.text}")
        print(f"  相似度 {ratio:.3f} | 识别 {result.elapsed_s:.2f}s / "
              f"音频 {result.duration_s:.2f}s | RTF {result.rtf:.3f} | "
              f"CPU {cpu_s:.2f}s ({avg_cores:.2f}x) | 峰值 {item['peak_rss_MiB']} MiB")

    report["totals"] = {
        "asr_time_s": round(total_asr, 2),
        "audio_time_s": round(total_audio, 2),
        "overall_rtf": round(total_asr / total_audio, 3) if total_audio else None,
        "peak_rss_MiB": round(peak_hwm / 1048576, 1),
    }
    print(
        f"\n=== 合计：识别 {total_asr:.2f}s / 音频 {total_audio:.2f}s "
        f"-> 总 RTF {report['totals']['overall_rtf']} ==="
    )

    temps_after = read_temp()
    report["temp_after"] = temps_after
    print("=== 测试后温度 ===")
    for z, v in temps_after.items():
        print(f"  {z} ({v['type']}): {v['temp_c']} C")

    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== 报告已写入 {OUT_JSON} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
