#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tests/audio/test_tts.py — 三段中文语音生成 + 性能实测（只测 TTS，不录音）。

实测并报告：
- 模型文件大小（声学模型 + 声码器）
- 模型首次加载时间
- 每段：合成耗时 / 音频实际时长 / RTF / WAV 文件大小
- 进程 CPU 时间与平均占用核数、内存 RSS 及峰值(VmHWM)
- 测试前后 CPU/DDR 温度

结果同时打印并写入 tests/audio/tts_benchmark.json。
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.voice.tts_engine import get_engine  # noqa: E402

TEXTS = [
    "你好，我是你的智能厨房助手，今天想吃点什么呢？",
    "好的，今天我们来做一道番茄炒蛋。请先准备两个番茄和三个鸡蛋。",
    "目前已经加入了一百二十五点五克番茄，还需要继续加入七十四点五克。",
]

OUT_NAMES = ["seg1_greeting.wav", "seg2_menu.wav", "seg3_weight.wav"]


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
    """当前进程 CPU 时间(ticks) 与内存 RSS/峰值。"""
    parts = Path("/proc/self/stat").read_text().split()
    utime, stime = int(parts[13]), int(parts[14])
    proc = {"cpu_ticks": utime + stime, "clk_tck": os.sysconf("SC_CLK_TCK")}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "VmHWM:")):
            key, val, _unit = line.split()
            proc[key.rstrip(":")] = int(val) * 1024
    return proc


def main():
    report = {"texts": TEXTS, "segments": []}

    # ---- 模型文件大小 ----
    model_files = {
        "acoustic_model": ROOT / "models/tts/matcha-icefall-zh-baker/model-steps-3.onnx",
        "vocoder": ROOT / "models/tts/vocos-22khz-univ.onnx",
        "lexicon": ROOT / "models/tts/matcha-icefall-zh-baker/lexicon.txt",
        "tokens": ROOT / "models/tts/matcha-icefall-zh-baker/tokens.txt",
    }
    sizes = {k: {"bytes": p.stat().st_size, "MiB": round(p.stat().st_size / 1048576, 1)}
             for k, p in model_files.items()}
    report["model_sizes"] = sizes
    print("=== 模型文件大小 ===")
    for k, v in sizes.items():
        print(f"  {k:<16} {v['MiB']:>7.1f} MiB")

    temps_before = read_temp()
    report["temp_before"] = temps_before
    print("=== 测试前温度 ===")
    for z, v in temps_before.items():
        print(f"  {z} ({v['type']}): {v['temp_c']} C")

    # ---- 模型加载（首次，只一次）----
    proc0 = read_proc()
    engine = get_engine()
    load_elapsed = engine.load_time_s
    proc1 = read_proc()
    load_cpu_s = (proc1["cpu_ticks"] - proc0["cpu_ticks"]) / proc1["clk_tck"]
    report["load"] = {
        "elapsed_s": round(load_elapsed, 2),
        "cpu_time_s": round(load_cpu_s, 2),
        "sample_rate_hz": engine.sample_rate,
    }
    print(
        f"=== 模型加载：{load_elapsed:.2f}s (CPU 时间 {load_cpu_s:.2f}s)，"
        f"原生采样率 {engine.sample_rate} Hz ==="
    )

    # ---- 逐段合成 ----
    print("=== 逐段合成 ===")
    print(f"  {'段':<4}{'合成耗时':>9}{'音频时长':>9}{'RTF':>8}{'CPU时间':>9}"
          f"{'平均核数':>9}{'RSS峰值':>10}  文件")
    peak_hwm = 0
    total_synth = 0.0
    total_audio = 0.0
    for i, (text, name) in enumerate(zip(TEXTS, OUT_NAMES), 1):
        p0 = read_proc()
        result = engine.synthesize(text, out_path=str(ROOT / "output/tts" / name))
        p1 = read_proc()
        cpu_s = (p1["cpu_ticks"] - p0["cpu_ticks"]) / p1["clk_tck"]
        avg_cores = cpu_s / result.elapsed_s if result.elapsed_s > 0 else 0
        peak_hwm = max(peak_hwm, p1.get("VmHWM", 0))
        wav_size = Path(result.path).stat().st_size
        total_synth += result.elapsed_s
        total_audio += result.duration_s
        seg = {
            "index": i,
            "text": text,
            "wav": result.path,
            "elapsed_s": round(result.elapsed_s, 2),
            "duration_s": round(result.duration_s, 2),
            "rtf": round(result.rtf, 3),
            "cpu_time_s": round(cpu_s, 2),
            "avg_cores": round(avg_cores, 2),
            "peak_rss_MiB": round(p1.get("VmHWM", 0) / 1048576, 1),
            "wav_bytes": wav_size,
            "sample_rate_hz": result.sample_rate,
            "speed": result.speed,
        }
        report["segments"].append(seg)
        print(
            f"  {i:<4}{result.elapsed_s:>8.2f}s{result.duration_s:>8.2f}s"
            f"{result.rtf:>8.3f}{cpu_s:>8.2f}s{avg_cores:>8.2f}x"
            f"{seg['peak_rss_MiB']:>9.1f}M  {Path(result.path).name}"
        )

    report["totals"] = {
        "synth_time_s": round(total_synth, 2),
        "audio_time_s": round(total_audio, 2),
        "overall_rtf": round(total_synth / total_audio, 3) if total_audio else None,
        "peak_rss_MiB": round(peak_hwm / 1048576, 1),
    }
    print(
        f"=== 合计：合成 {total_synth:.2f}s / 音频 {total_audio:.2f}s "
        f"-> 总 RTF {report['totals']['overall_rtf']} ==="
    )

    temps_after = read_temp()
    report["temp_after"] = temps_after
    print("=== 测试后温度 ===")
    for z, v in temps_after.items():
        print(f"  {z} ({v['type']}): {v['temp_c']} C")

    out_json = Path(__file__).parent / "tts_benchmark.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== 报告已写入 {out_json} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
