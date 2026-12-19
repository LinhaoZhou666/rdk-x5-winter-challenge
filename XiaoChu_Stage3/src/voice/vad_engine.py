#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VAD 语音活动检测 + 自动连续识别（sherpa-onnx Silero VAD，纯 CPU）。

两种工作模式：
- 离线：process_file() 对整段 WAV 做 VAD，切出有效语音片段并逐段 ASR；
- 实时：listen() 用独立采集线程读 parec，VAD 判定一句话结束就投入识别队列，
  由工作线程调用 ASR —— 采集与推理解耦，识别过程中不丢下一句。

四个核心参数（config/vad.yaml，独立可调）：
  min_speech_duration_ms   最短有效语音（默认 250ms）
  min_silence_duration_ms  结束静音（默认 800ms）
  pre_roll_ms              句首预留（默认 400ms）
  max_speech_duration_s    单次最长语音（默认 20s）

只保存检测到的有效语音片段，不保存长时间环境录音。
"""

from __future__ import annotations

import argparse
import array
import math
import queue
import shutil
import subprocess
import sys
import threading
import time
import wave
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import yaml

try:
    from .asr_engine import get_engine, load_wav_mono
except ImportError:  # 直接运行本文件时
    from asr_engine import get_engine, load_wav_mono

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "vad.yaml"


@dataclass
class SpeechChunk:
    """一段检测到的有效语音。"""

    index: int
    vad_start_s: float          # VAD 判定起始（未含预留）
    vad_end_s: float            # VAD 判定结束
    start_s: float              # 实际提取起点（含句首预留）
    end_s: float                # 实际提取终点
    speech_s: float             # 提取后的有效语音长度
    samples: List[float] = field(repr=False, default_factory=list)
    text: Optional[str] = None
    asr_elapsed_s: Optional[float] = None
    rtf: Optional[float] = None
    wav_path: Optional[str] = None


def sanitize_samples(samples: List[float], limit: float = 1.0) -> List[float]:
    """清理语音段输出中的非法样本。

    实测 sherpa-onnx 2.0.4 的 SpeechSegment.samples 固定在第 5 个样本
    （索引 4）返回未初始化垃圾值（约 -3.6e32），会让 ASR 梅尔特征溢出成 NaN。
    处理：NaN/Inf/超范围值置 0，其余裁剪到 [-1, 1]；只影响 1/16000 秒。
    """
    out: List[float] = []
    for v in samples:
        if not math.isfinite(v):
            v = 0.0
        elif v > limit:
            v = limit
        elif v < -limit:
            v = -limit
        out.append(float(v))
    return out


def write_wav_int16(dest: Path, samples: List[float], sample_rate: int) -> None:
    """float 样本 -> int16 WAV（片段保存用）。"""
    pcm = array.array("h")
    for s in samples:
        v = -1.0 if s < -1.0 else (1.0 if s > 1.0 else s)
        pcm.append(int(v * 32767))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


class VADEngine:
    """Silero VAD + SenseVoice ASR 封装（两个模型各只加载一次）。"""

    def __init__(self, config_path: Optional[str] = None, load_asr: bool = True):
        import sherpa_onnx

        cfg_path = Path(config_path) if config_path else DEFAULT_CONFIG
        with open(cfg_path, "r", encoding="utf-8") as f:
            full = yaml.safe_load(f)
        self.cfg = full["vad"]
        self.audio_cfg = full.get("audio", {})
        self.stream_cfg = full.get("stream", {})
        self._root = cfg_path.resolve().parents[1]

        def _abs(p) -> str:
            path = Path(str(p).strip())
            return str(path if path.is_absolute() else self._root / path)

        self.sample_rate = int(self.cfg.get("sample_rate", 16000))
        self.window_size = int(self.cfg.get("window_size", 512))
        self.min_speech_ms = int(self.cfg.get("min_speech_duration_ms", 250))
        self.min_silence_ms = int(self.cfg.get("min_silence_duration_ms", 800))
        self.pre_roll_ms = int(self.cfg.get("pre_roll_ms", 400))
        self.max_speech_s = float(self.cfg.get("max_speech_duration_s", 20))
        self.buffer_seconds = int(self.cfg.get("buffer_seconds", 60))

        vc = sherpa_onnx.VadModelConfig()
        vc.silero_vad.model = _abs(self.cfg["model"])
        vc.silero_vad.threshold = float(self.cfg.get("threshold", 0.5))
        vc.silero_vad.min_silence_duration = self.min_silence_ms / 1000.0
        vc.silero_vad.min_speech_duration = self.min_speech_ms / 1000.0
        vc.silero_vad.max_speech_duration = self.max_speech_s
        vc.silero_vad.window_size = self.window_size
        vc.sample_rate = self.sample_rate
        vc.num_threads = int(self.cfg.get("num_threads", 1))
        vc.provider = "cpu"
        vc.debug = bool(self.cfg.get("debug", False))
        self._vad_cfg = vc

        t0 = time.monotonic()
        self._vad = sherpa_onnx.VoiceActivityDetector(
            self._vad_cfg, buffer_size_in_seconds=self.buffer_seconds
        )
        self.vad_load_s = time.monotonic() - t0

        self.asr = get_engine() if load_asr else None
        self.asr_load_s = self.asr.load_time_s if self.asr else 0.0

    # ------------------------------------------------------------------ #
    def _pop_all(self) -> List:
        out = []
        while not self._vad.empty():
            out.append(self._vad.front)
            self._vad.pop()
        return out

    # --- 流式接口（供 voice_assistant 闭环使用）----------------------- #
    def accept(self, samples: List[float]) -> None:
        """流式喂入任意长度样本（内部按 window_size 对齐补零）。"""
        ws = self.window_size
        for i in range(0, len(samples), ws):
            piece = list(samples[i : i + ws])
            if len(piece) < ws:
                piece += [0.0] * (ws - len(piece))
            self._vad.accept_waveform(piece)

    def pop_segments(self) -> List:
        """取出已完成的语音段（sherpa SpeechSegment）。"""
        return self._pop_all()

    def reset(self) -> None:
        """清空 VAD 内部状态（播放结束保护期后调用）。"""
        self._vad.reset()

    def detect(self, samples: List[float], pre_roll_ms: Optional[int] = None) -> List[SpeechChunk]:
        """对整个样本流做 VAD，返回有效语音片段（含句首预留）。"""
        sr, ws = self.sample_rate, self.window_size
        pre = int((self.pre_roll_ms if pre_roll_ms is None else pre_roll_ms) * sr / 1000)
        n = len(samples)
        pad = (-n) % ws
        buf = list(samples) + ([0.0] * pad if pad else [])

        self._vad.reset()
        raws = []
        for i in range(0, len(buf), ws):
            self._vad.accept_waveform(buf[i : i + ws])
            raws.extend(self._pop_all())
        self._vad.flush()
        raws.extend(self._pop_all())

        chunks: List[SpeechChunk] = []
        for idx, seg in enumerate(raws):
            raw_start = int(getattr(seg, "start", 0))
            seg_samples = list(seg.samples)
            raw_end = min(raw_start + len(seg_samples), n)
            p_start = max(0, raw_start - pre)
            padded = sanitize_samples(list(samples[p_start:raw_end]))
            if not padded:
                continue
            chunks.append(
                SpeechChunk(
                    index=idx,
                    vad_start_s=round(raw_start / sr, 3),
                    vad_end_s=round(raw_end / sr, 3),
                    start_s=round(p_start / sr, 3),
                    end_s=round(raw_end / sr, 3),
                    speech_s=round(len(padded) / sr, 3),
                    samples=padded,
                )
            )
        return chunks

    # ------------------------------------------------------------------ #
    def process_file(
        self,
        path: str,
        run_asr: bool = True,
        save: bool = True,
        out_dir: Optional[str] = None,
        pre_roll_ms: Optional[int] = None,
    ) -> Dict:
        """离线处理一个 WAV：VAD 切片 -> （可选）保存片段 -> （可选）逐段 ASR。"""
        samples, _sr = load_wav_mono(str(path), self.sample_rate)
        t0 = time.monotonic()
        chunks = self.detect(samples, pre_roll_ms=pre_roll_ms)
        vad_elapsed = time.monotonic() - t0

        base = Path(path).stem
        out_root = Path(out_dir) if out_dir else self._root / self.audio_cfg.get(
            "output_dir", "output/vad"
        )
        for ch in chunks:
            if save:
                dest = out_root / f"{base}_seg{ch.index + 1:02d}.wav"
                write_wav_int16(dest, ch.samples, self.sample_rate)
                ch.wav_path = str(dest)
            if run_asr and self.asr is not None:
                r = self.asr.recognize_samples(ch.samples, self.sample_rate)
                ch.text = r.text
                ch.asr_elapsed_s = r.elapsed_s
                ch.rtf = r.rtf

        return {
            "path": str(path),
            "audio_s": round(len(samples) / self.sample_rate, 3),
            "vad_elapsed_s": round(vad_elapsed, 3),
            "segments": chunks,
        }

    # ------------------------------------------------------------------ #
    def listen(
        self,
        source: Optional[str] = None,
        on_segment: Optional[Callable[[SpeechChunk], None]] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> List[SpeechChunk]:
        """实时监听：采集线程 -> VAD -> 识别队列 -> 工作线程 ASR（本轮不运行）。

        Ctrl+C 由调用方捕获后设置 stop_event；本函数 finally 中释放 parec。
        """
        if self.asr is None:
            raise RuntimeError("实时监听需要加载 ASR 模型（load_asr=True）")

        parec = shutil.which("parec")
        if not parec:
            raise RuntimeError("找不到 parec，无法采集麦克风")

        sr, ws = self.sample_rate, self.window_size
        latency = int(self.audio_cfg.get("record_latency_msec", 20) or 0)
        cmd = [parec, "--format=s16le", f"--rate={sr}", "--channels=1", "--raw"]
        if latency > 0:
            cmd.append(f"--latency-msec={latency}")
        src = (source or self.audio_cfg.get("record_source", "")).strip()
        if src:
            cmd.append("--device=" + src)

        q: "queue.Queue[Optional[SpeechChunk]]" = queue.Queue(
            maxsize=int(self.stream_cfg.get("asr_queue_size", 8))
        )
        stop = stop_event or threading.Event()
        results: List[SpeechChunk] = []

        def worker() -> None:
            while True:
                item = q.get()
                if item is None:
                    break
                try:
                    r = self.asr.recognize_samples(item.samples, sr)
                    item.text = r.text
                    item.asr_elapsed_s = r.elapsed_s
                    item.rtf = r.rtf
                    if on_segment:
                        on_segment(item)
                except Exception as exc:  # noqa: BLE001
                    item.text = f"<asr error: {exc}>"
                results.append(item)

        th = threading.Thread(target=worker, daemon=True)
        th.start()

        pre = int(self.pre_roll_ms * sr / 1000)
        hist: "deque[float]" = deque(maxlen=int((self.max_speech_s + 2.0) * sr))
        total_fed = 0
        chunk_windows = int(self.stream_cfg.get("chunk_windows", 4))
        seg_index = 0

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            assert proc.stdout is not None
            self._vad.reset()
            while not stop.is_set():
                data = proc.stdout.read(ws * 2 * chunk_windows)
                if not data:
                    break
                pcm = array.array("h")
                pcm.frombytes(data)
                if sys.byteorder == "big":
                    pcm.byteswap()
                samples = [v / 32768.0 for v in pcm]
                hist.extend(samples)
                total_fed += len(samples)

                for i in range(0, len(samples), ws):
                    piece = samples[i : i + ws]
                    if len(piece) < ws:
                        piece = piece + [0.0] * (ws - len(piece))
                    self._vad.accept_waveform(piece)

                for seg in self._pop_all():
                    raw_start = int(getattr(seg, "start", 0))
                    raw_end = raw_start + len(seg.samples)
                    g_start = max(0, raw_start - pre)
                    hist_start = total_fed - len(hist)
                    lo = max(0, g_start - hist_start)
                    hi = min(len(hist), raw_end - hist_start)
                    if hi <= lo:
                        continue
                    snap = list(hist)
                    padded = sanitize_samples(snap[lo:hi])
                    seg_index += 1
                    chunk = SpeechChunk(
                        index=seg_index,
                        vad_start_s=round(raw_start / sr, 3),
                        vad_end_s=round(raw_end / sr, 3),
                        start_s=round(g_start / sr, 3),
                        end_s=round(raw_end / sr, 3),
                        speech_s=round(len(padded) / sr, 3),
                        samples=padded,
                    )
                    if self.audio_cfg.get("save_segments", False):
                        dest = self._root / self.audio_cfg.get(
                            "output_dir", "output/vad"
                        ) / f"live_{int(time.time())}_{seg_index:02d}.wav"
                        write_wav_int16(dest, padded, sr)
                        chunk.wav_path = str(dest)
                    q.put(chunk)  # 解耦：识别在工作线程进行
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        pass
            for pipe in (proc.stdout, proc.stderr):
                try:
                    if pipe is not None:
                        pipe.close()
                except Exception:
                    pass
            q.put(None)
            th.join(timeout=30)
        return results


# ---------------------------------------------------------------------- #
_ENGINE: Optional[VADEngine] = None


def get_vad_engine(config_path: Optional[str] = None,
                   load_asr: bool = True) -> VADEngine:
    """进程内单例：VAD 与 ASR 模型各只加载一次。"""
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = VADEngine(config_path, load_asr=load_asr)
    return _ENGINE


# ---------------------------------------------------------------------- #
def _main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="VAD + 自动连续识别（Silero + SenseVoice）")
    ap.add_argument("wav", nargs="?", help="离线处理的 WAV")
    ap.add_argument("--listen", action="store_true", help="实时麦克风监听（Ctrl+C 退出）")
    ap.add_argument("--source", default=None, help="PulseAudio 源名")
    ap.add_argument("--config", default=None, help="配置文件")
    args = ap.parse_args(argv)

    engine = get_vad_engine(args.config)
    print(f"[load] VAD {engine.vad_load_s:.2f}s | ASR {engine.asr_load_s:.2f}s")

    if args.listen:
        print("[listen] 开始监听，Ctrl+C 退出……", flush=True)

        def on_seg(ch: SpeechChunk) -> None:
            print(f"[{ch.start_s:.2f}-{ch.end_s:.2f}s] {ch.text}", flush=True)

        try:
            engine.listen(source=args.source, on_segment=on_seg)
        except KeyboardInterrupt:
            print("\n[exit] 已停止监听")
        return 0

    if not args.wav:
        ap.error("请提供 WAV，或使用 --listen")
    res = engine.process_file(args.wav)
    print(f"[file] {res['path']} 时长 {res['audio_s']}s，VAD {res['vad_elapsed_s']}s，"
          f"片段 {len(res['segments'])} 个")
    for ch in res["segments"]:
        print(f"  #{ch.index + 1} {ch.start_s:.2f}-{ch.end_s:.2f}s "
              f"({ch.speech_s:.2f}s) -> {ch.text}")
    return 0


if __name__ == "__main__":
    sys.exit(_main())