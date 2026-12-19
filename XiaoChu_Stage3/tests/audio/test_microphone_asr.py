#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tests/audio/test_microphone_asr.py — 真人麦克风 ASR 交互测试。

流程：
  启动 -> 只加载一次 ASR 模型 -> 按 Enter 开始 -> 3 秒倒计时
  -> 提示说话、录音 8 秒（可 --seconds 调整）-> 自动停止并识别
  -> 打印原始识别文字 / 识别耗时 / RTF -> 保存录音与结果（不覆盖历史）
  -> 可连续测试，输入 q 退出。

约束：不播放语音、不接入 TTS / LLM、不启摄像头、不改系统音频配置。

无录音自检（不启动 parec、不录音）：
  python tests/audio/test_microphone_asr.py --check        # 只查依赖与设备
  python tests/audio/test_microphone_asr.py --check-load   # 额外加载模型验证
"""

import argparse
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.voice.asr_engine import TARGET_SR, get_engine  # noqa: E402

LIVE_DIR = ROOT / "output" / "asr" / "live"
RESULTS_JSONL = LIVE_DIR / "results.jsonl"


# ---------------------------------------------------------------------- #
def check_only(seconds: float, load_model: bool) -> int:
    """无录音自检：只做只读/本地检查，不启动 parec。"""
    print("=== 无录音自检（不会启动 parec、不会录音）===")
    ok = True

    parec = shutil.which("parec")
    print(f"[1] parec 可执行文件: {parec or '缺失 ❌'}")
    ok = ok and bool(parec)

    try:
        import subprocess

        r = subprocess.run(
            ["pactl", "get-default-source"], capture_output=True, text=True, timeout=5
        )
        src = r.stdout.strip()
        print(f"[2] PulseAudio 默认输入源: {src or '(空) ❌'} (rc={r.returncode})")
        ok = ok and r.returncode == 0 and bool(src)
    except Exception as exc:  # noqa: BLE001
        print(f"[2] 查询默认输入源失败: {exc} ❌")
        ok = False

    total_bytes = int(round(seconds * TARGET_SR)) * 2
    print(f"[3] {seconds:g}s @ {TARGET_SR}Hz 单声道 16bit -> 目标 {total_bytes} 字节")

    try:
        LIVE_DIR.mkdir(parents=True, exist_ok=True)
        probe = LIVE_DIR / ".write_probe"
        probe.write_bytes(b"ok")
        probe.unlink()
        print(f"[4] 输出目录可写: {LIVE_DIR}")
    except Exception as exc:  # noqa: BLE001
        print(f"[4] 输出目录不可写: {exc} ❌")
        ok = False

    print(f"[5] WAV 保存规格: 1ch / 16bit / {TARGET_SR}Hz")

    if load_model:
        t0 = time.monotonic()
        engine = get_engine()
        print(
            f"[6] ASR 模型加载 OK：{engine.load_time_s:.2f}s"
            f"（总墙钟 {time.monotonic() - t0:.2f}s）"
        )
    else:
        print("[6] 模型加载检查：未执行（需要时加 --check-load）")

    print("=== 自检结果:", "通过 ✅" if ok else "存在问题 ❌", "===")
    return 0 if ok else 1


# ---------------------------------------------------------------------- #
def unique_path(directory: Path, stem: str) -> Path:
    """同名文件已存在时追加序号，绝不覆盖历史录音。"""
    path = directory / f"{stem}.wav"
    i = 1
    while path.exists():
        path = directory / f"{stem}_{i}.wav"
        i += 1
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description="真人麦克风 ASR 交互测试")
    ap.add_argument("--seconds", type=float, default=8.0, help="每段录音秒数（默认 8）")
    ap.add_argument("--source", default="", help="指定 PulseAudio 源（默认用系统默认麦克风）")
    ap.add_argument("--check", action="store_true", help="无录音自检（不加载模型）")
    ap.add_argument("--check-load", action="store_true", help="无录音自检并加载模型")
    args = ap.parse_args()

    if args.check or args.check_load:
        return check_only(args.seconds, load_model=args.check_load)

    print("=== 真人麦克风 ASR 测试（SenseVoice-Small INT8，纯 CPU）===")
    engine = get_engine()  # 只加载一次
    print(f"[load] ASR 模型已加载，用时 {engine.load_time_s:.2f}s "
          f"（本进程后续识别不再加载）")
    print(f"[cfg] 录音 {args.seconds:g}s / {TARGET_SR}Hz 单声道 16bit；"
          f"输入源: {args.source or '系统默认麦克风'}")
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[out] 录音与结果目录: {LIVE_DIR}")

    session = datetime.now().strftime("%Y%m%d_%H%M%S")
    index = 0

    while True:
        try:
            cmd = input(f"\n按 Enter 开始录音（q 退出）: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n[exit] 已退出")
            break
        if cmd == "q":
            print("[exit] 已退出")
            break
        if cmd not in ("",):
            print("（直接按 Enter 开始，或输入 q 退出）")
            continue

        index += 1
        try:
            print("倒计时: ", end="", flush=True)
            for s in (3, 2, 1):
                print(f"{s}... ", end="", flush=True)
                time.sleep(1)
            print("\n🎤 请开始说话……", flush=True)

            wav_path = unique_path(LIVE_DIR, f"rec_{session}_{index:02d}")
            rec_t0 = time.monotonic()
            wav = engine.record(
                seconds=args.seconds,
                out_path=str(wav_path),
                source=args.source or None,
            )
            rec_elapsed = time.monotonic() - rec_t0
            print(f"⏹  录音结束（实际 {rec_elapsed:.2f}s），识别中……", flush=True)

            result = engine.recognize_file(wav)
            print(f"\n原始识别: {result.text if result.text else '(空)'}")
            print(f"识别耗时 {result.elapsed_s:.2f}s / 音频 {result.duration_s:.2f}s "
                  f"| RTF {result.rtf:.3f}")
            print(f"录音文件: {wav}")

            record = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "session": session,
                "index": index,
                "wav": str(wav),
                "record_seconds_requested": args.seconds,
                "record_elapsed_s": round(rec_elapsed, 2),
                "audio_duration_s": round(result.duration_s, 2),
                "sample_rate_hz": result.sample_rate,
                "text_raw": result.text,
                "asr_elapsed_s": round(result.elapsed_s, 2),
                "rtf": round(result.rtf, 3),
            }
            with open(RESULTS_JSONL, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"[saved] 结果已追加到 {RESULTS_JSONL}")

        except KeyboardInterrupt:
            print("\n[中断] 已取消本次录音")
        except (RuntimeError, TimeoutError, ValueError, OSError) as exc:
            print(f"\n[error] {exc}")
            print("（本次未保存结果；检查麦克风占用/默认源后可重试）")
        except Exception as exc:  # noqa: BLE001
            print(f"\n[error] 未预期异常: {type(exc).__name__}: {exc}")

    print(f"\n=== 结束：本次共 {index} 段，录音与结果都在 {LIVE_DIR} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())