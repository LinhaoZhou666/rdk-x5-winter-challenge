#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第四阶段离线测试：Silero VAD 切片 + SenseVoice ASR 对比。

用法：
  .venv_voice/bin/python tests/audio/test_vad.py            # 五段真人录音逐段测试
  .venv_voice/bin/python tests/audio/test_vad.py --concat   # 五段拼接成连续对话测试

只读已有录音，不启动麦克风、不启动摄像头、不改任何系统音频配置。
"""

from __future__ import annotations

import difflib
import json
import os
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.voice.asr_engine import get_engine, load_wav_mono  # noqa: E402
from src.voice.vad_engine import get_vad_engine, write_wav_int16  # noqa: E402

CLIPS = [f"output/asr/live/rec_20261214_173314_0{i}.wav" for i in range(1, 6)]
EXPECTED = [
    "我今天想吃西红柿炒鸡蛋",
    "我现在有一百二十五点五克猪肉",
    "我不喜欢吃葱也不要放香菜",
    "我家里没有生抽可以用老抽代替吗",
    "等一下我刚才没听清楚你再说一遍",
]
REPORT = ROOT / "tests" / "audio" / "vad_benchmark.json"
OUT_DIR = ROOT / "output" / "vad"


# ---------------------------------------------------------------- 资源采样
def mem_status() -> dict:
    out = {}
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith(("VmRSS:", "VmHWM:", "VmPeak:")):
                k, v = line.split(":", 1)
                out[k] = v.strip()
    return out


def cpu_seconds() -> float:
    with open("/proc/self/stat", "r", encoding="utf-8") as f:
        parts = f.read().split()
    return (int(parts[13]) + int(parts[14])) / os.sysconf("SC_CLK_TCK")


def temps() -> dict:
    out = {}
    for z in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            out[z.name] = int((z / "temp").read_text().strip()) / 1000.0
        except Exception:
            pass
    return out


def norm(text: str) -> str:
    skip = "，。！？、；：,.!?;: \n\t“”\"'"
    return "".join(ch for ch in text if ch not in skip)


def head_tail_diff(full: str, seg: str):
    """返回 (句首缺失, 句尾缺失) 的近似字符片段。"""
    sm = difflib.SequenceMatcher(None, full, seg)
    head, tail = "", ""
    for tag, i1, i2, _j1, _j2 in sm.get_opcodes():
        if tag in ("delete", "replace"):
            if i1 == 0:
                head += full[i1:i2]
            if i2 == len(full):
                tail += full[i1:i2]
    return head, tail


def wav_duration(path: str) -> float:
    with wave.open(path, "rb") as w:
        return round(w.getnframes() / w.getframerate(), 3)


# ---------------------------------------------------------------- 单段测试
def run_clips(engine) -> list:
    rows = []
    for i, (rel, expected) in enumerate(zip(CLIPS, EXPECTED), 1):
        path = str(ROOT / rel)
        samples, sr = load_wav_mono(path, engine.sample_rate)
        full_s = round(len(samples) / sr, 3)

        c0, t0 = cpu_seconds(), time.monotonic()
        res = engine.process_file(path, run_asr=True, save=True, out_dir=str(OUT_DIR))
        wall = time.monotonic() - t0
        cpu = cpu_seconds() - c0
        segs = res["segments"]

        # 基线：整段 8s 直接识别（含句首句尾静音）
        rb = engine.asr.recognize_samples(samples, sr)
        hd, tl = head_tail_diff(norm(rb.text), norm(segs[0].text)) if segs else ("", "")

        rows.append({
            "clip": Path(rel).name,
            "audio_s": full_s,
            "vad_elapsed_s": res["vad_elapsed_s"],
            "segments": [
                {
                    "vad_start_s": s.vad_start_s, "vad_end_s": s.vad_end_s,
                    "extract_start_s": s.start_s, "extract_end_s": s.end_s,
                    "speech_s": s.speech_s, "text": s.text,
                    "asr_s": s.asr_elapsed_s, "rtf": s.rtf, "wav": s.wav_path,
                } for s in segs
            ],
            "baseline_text": rb.text, "baseline_asr_s": rb.elapsed_s,
            "expected": expected,
            "seg_text": segs[0].text if segs else "",
            "text_unchanged": bool(segs) and norm(segs[0].text) == norm(rb.text),
            "head_lost": hd, "tail_lost": tl,
            "oversplit": max(0, len(segs) - 1),
            "wall_s": round(wall, 3),
            "cpu_s": round(cpu, 3),
            "cpu_pct": round(cpu / wall * 100, 1) if wall > 0 else 0,
            **mem_status(),
        })

        r = rows[-1]
        print(f"\n--- #{i} {r['clip']} 原始 {r['audio_s']}s，VAD {r['vad_elapsed_s']}s ---")
        for s in r["segments"]:
            print(f"  语音 {s['vad_start_s']:.2f}s -> {s['vad_end_s']:.2f}s"
                  f"（提取 {s['extract_start_s']:.2f}-{s['extract_end_s']:.2f}s，"
                  f"{s['speech_s']:.2f}s）")
            print(f"  识别：{s['text']}  ({s['asr_s']}s, RTF {s['rtf']})")
        print(f"  整段基线：{r['baseline_text']}  ({r['baseline_asr_s']}s)")
        print(f"  分句数={len(r['segments'])} 文本一致={r['text_unchanged']}"
              f" 句首缺={r['head_lost']!r} 句尾缺={r['tail_lost']!r}")
        print(f"  CPU {r['cpu_pct']}%（{r['cpu_s']}s） RSS {r['VmRSS']} HWM {r['VmHWM']}")
    return rows


# ---------------------------------------------------------------- 拼接测试
def run_concat(engine) -> dict:
    sr = engine.sample_rate
    gap = [0.0] * int(1.0 * sr)      # 1s 静音间隔
    lead = [0.0] * int(0.3 * sr)
    out = list(lead)
    for rel in CLIPS:
        s, _ = load_wav_mono(str(ROOT / rel), sr)
        out.extend(s)
        out.extend(gap)
    concat_path = OUT_DIR / "concat_5.wav"
    write_wav_int16(concat_path, out, sr)

    c0, t0 = cpu_seconds(), time.monotonic()
    res = engine.process_file(str(concat_path), run_asr=True, save=True, out_dir=str(OUT_DIR))
    wall = time.monotonic() - t0
    cpu = cpu_seconds() - c0
    segs = res["segments"]

    print(f"\n=== 拼接测试：{res['audio_s']}s，VAD {res['vad_elapsed_s']}s，"
          f"检出 {len(segs)} 段（期望 5）===")
    matched = 0
    detail = []
    for i, s in enumerate(segs):
        exp = EXPECTED[i] if i < len(EXPECTED) else ""
        ok = norm(s.text) == norm(exp)
        matched += int(ok)
        detail.append({"index": i + 1, "start_s": s.start_s, "end_s": s.end_s,
                       "text": s.text, "expected": exp, "match": ok})
        print(f"  #{i + 1} {s.start_s:.2f}-{s.end_s:.2f}s -> {s.text}"
              f"  {'✓' if ok else '✗ 期望: ' + exp}")

    return {
        "concat_wav": str(concat_path),
        "audio_s": res["audio_s"],
        "vad_elapsed_s": res["vad_elapsed_s"],
        "segment_count": len(segs),
        "expected_count": 5,
        "matched": matched,
        "detail": detail,
        "wall_s": round(wall, 3),
        "cpu_pct": round(cpu / wall * 100, 1) if wall > 0 else 0,
        **mem_status(),
    }


# ---------------------------------------------------------------- main
def main() -> int:
    do_clips = "--concat-only" not in sys.argv
    do_concat = "--concat" in sys.argv or "--all" in sys.argv

    t_before = temps()
    print(f"测试前温度：{t_before}")
    t_load = time.monotonic()
    engine = get_vad_engine()
    load_s = time.monotonic() - t_load
    print(f"模型加载：VAD {engine.vad_load_s:.2f}s，ASR {engine.asr_load_s:.2f}s，"
          f"合计进程 {load_s:.2f}s")

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "vad_model": engine.cfg["model"],
        "params": {k: engine.cfg[k] for k in (
            "threshold", "min_speech_duration_ms", "min_silence_duration_ms",
            "pre_roll_ms", "max_speech_duration_s", "window_size")},
        "load": {"vad_s": round(engine.vad_load_s, 3),
                 "asr_s": round(engine.asr_load_s, 3),
                 "total_s": round(load_s, 3)},
        "temp_before_c": t_before,
    }
    if do_clips:
        report["clips"] = run_clips(engine)
    if do_concat:
        report["concat"] = run_concat(engine)
    report["temp_after_c"] = temps()
    report["mem_final"] = mem_status()

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告已写入 {REPORT}")
    print(f"测试后温度：{report['temp_after_c']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())