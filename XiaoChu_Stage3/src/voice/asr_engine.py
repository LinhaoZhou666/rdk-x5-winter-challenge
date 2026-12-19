#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""中文离线 ASR 引擎（sherpa-onnx SenseVoice-Small INT8，纯 CPU）。

设计要点：
- 模型只加载一次：模块级单例 get_engine() 缓存 OfflineRecognizer，连续识别；
- 输入统一 16kHz 单声道：
  * 读 WAV：标准库 wave 解码 + 纯 Python 线性插值重采样（无 numpy/scipy 依赖）；
  * 录音：parec --format=s16le --rate=16000 --channels=1，按字节数精确控时；
- 保留原始识别结果：use_itn=false，不做任何规则纠错或后处理；
- 不接入大语言模型。

用法示例：
    from src.voice.asr_engine import get_engine
    engine = get_engine()
    info = engine.recognize_file("output/tts/seg1_greeting.wav")
    print(info["text"])
"""

from __future__ import annotations

import argparse
import array
import os
import select
import shutil
import subprocess
import sys
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "asr.yaml"

TARGET_SR = 16000
BYTES_PER_SAMPLE = 2  # s16le


@dataclass
class AsrResult:
    """单次识别的结果与耗时统计（text 为模型原始输出）。"""

    path: Optional[str]
    text: str                  # 原始识别文本（未做任何规则纠正）
    duration_s: float          # 音频（重采样后）时长
    elapsed_s: float           # 识别耗时
    rtf: float                 # elapsed_s / duration_s
    sample_rate: int           # 实际送入模型的采样率（恒 16000）
    extra: Dict = field(default_factory=dict)


def resample_linear(samples: List[float], src_rate: int, dst_rate: int) -> List[float]:
    """纯 Python 线性插值重采样（近实时场景够用，非广播级音质）。"""
    if src_rate == dst_rate:
        return samples
    n_in = len(samples)
    n_out = int(round(n_in * dst_rate / src_rate))
    if n_out <= 0 or n_in == 0:
        return []
    ratio = src_rate / dst_rate
    out: List[float] = []
    for i in range(n_out):
        pos = i * ratio
        i0 = int(pos)
        i1 = min(i0 + 1, n_in - 1)
        frac = pos - i0
        out.append(samples[i0] * (1.0 - frac) + samples[i1] * frac)
    return out


def load_wav_mono(path: str, target_rate: int = TARGET_SR) -> tuple:
    """读 WAV -> 单声道 float 列表 [-1,1]，并重采样到目标采样率。"""
    with wave.open(str(path), "rb") as wf:
        nch = wf.getnchannels()
        sr = wf.getframerate()
        width = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())

    if width == 2:
        raw = array.array("h")
        raw.frombytes(frames)
        if sys.byteorder == "big":
            raw.byteswap()
        samples = [v / 32768.0 for v in raw]
    elif width == 4:
        raw = array.array("i")
        raw.frombytes(frames)
        if sys.byteorder == "big":
            raw.byteswap()
        samples = [v / 2147483648.0 for v in raw]
    elif width == 1:
        samples = [(v - 128) / 128.0 for v in frames]
    else:
        raise ValueError(f"不支持的采样位宽: {width * 8} bit")

    if nch > 1:  # 多声道下混为单声道
        samples = [
            sum(samples[i : i + nch]) / nch for i in range(0, len(samples), nch)
        ]
    samples = resample_linear(samples, sr, target_rate)
    return samples, target_rate


class ASREngine:
    """sherpa-onnx SenseVoice 中文识别封装（模型加载一次、连续识别）。"""

    def __init__(self, config_path: Optional[str] = None):
        import sherpa_onnx

        cfg_path = Path(config_path) if config_path else DEFAULT_CONFIG
        with open(cfg_path, "r", encoding="utf-8") as f:
            full_cfg = yaml.safe_load(f)
        self.cfg = full_cfg["asr"]
        self.audio_cfg = full_cfg.get("audio", {})
        self._project_root = cfg_path.resolve().parents[1]

        def _abs(p: str) -> str:
            path = Path(p.strip())
            return str(path if path.is_absolute() else self._project_root / path)

        t0 = time.monotonic()
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=_abs(self.cfg["model"]),
            tokens=_abs(self.cfg["tokens"]),
            num_threads=int(self.cfg.get("num_threads", 3)),
            use_itn=bool(self.cfg.get("use_itn", False)),
            language=str(self.cfg.get("language", "")),
            decoding_method=str(self.cfg.get("decoding_method", "greedy_search")),
            debug=bool(self.cfg.get("debug", False)),
        )
        self.load_time_s = time.monotonic() - t0
        self.target_rate = int(self.audio_cfg.get("target_sample_rate", TARGET_SR))

    # ------------------------------------------------------------------ #
    def recognize_samples(self, samples: List[float], sample_rate: int) -> AsrResult:
        """识别 16kHz 单声道 float 样本（模型一次加载、连续调用）。"""
        t0 = time.monotonic()
        stream = self._recognizer.create_stream()
        stream.accept_waveform(sample_rate, samples)
        self._recognizer.decode_stream(stream)
        elapsed = time.monotonic() - t0
        duration = len(samples) / sample_rate if sample_rate else 0.0
        # 保留原始输出，仅去掉首尾空白
        text = stream.result.text.strip()
        return AsrResult(
            path=None,
            text=text,
            duration_s=duration,
            elapsed_s=elapsed,
            rtf=(elapsed / duration) if duration > 0 else float("inf"),
            sample_rate=sample_rate,
        )

    def recognize_file(self, path: str) -> AsrResult:
        """读取 WAV（任意采样率/声道数）-> 16k 单声道 -> 识别。"""
        src = Path(path)
        if not src.is_absolute():
            src = self._project_root / src
        if not src.exists():
            raise FileNotFoundError(f"WAV 不存在: {src}")
        samples, sr = load_wav_mono(str(src), self.target_rate)
        result = self.recognize_samples(samples, sr)
        result.path = str(src)
        result.extra["src_wav_bytes"] = src.stat().st_size
        return result

    # ------------------------------------------------------------------ #
    def record(
        self,
        seconds: Optional[float] = None,
        out_path: Optional[str] = None,
        source: Optional[str] = None,
        stall_grace_s: float = 5.0,
    ) -> str:
        """精确定时录音 -> 16kHz/单声道/16bit PCM WAV，返回文件路径。

        实现要点：
        - 目标字节数 = round(seconds * rate) * 2（s16le 单声道），读满即停；
        - select 带超时读取并设硬截止 seconds + stall_grace_s，避免无限阻塞；
        - 正常结束用 SIGTERM 优雅释放 parec，2s 未退则 SIGKILL 兜底；
        - 流提前结束（设备异常）或超时（无数据）抛明确异常；
        - 只保存实际读到的完整 PCM 帧，不做任何补齐。
        """
        seconds = float(seconds if seconds is not None
                        else self.audio_cfg.get("record_seconds", 5))
        if seconds <= 0:
            raise ValueError(f"录音时长必须 > 0（收到 {seconds}）")

        rate = self.target_rate
        total_bytes = int(round(seconds * rate)) * BYTES_PER_SAMPLE

        out_dir = self._project_root / self.audio_cfg.get("output_dir", "output/asr")
        dest = Path(out_path) if out_path else out_dir / f"rec_{int(time.time())}.wav"
        dest = dest if dest.is_absolute() else self._project_root / dest
        dest.parent.mkdir(parents=True, exist_ok=True)

        src = (source or self.audio_cfg.get("record_source", "")).strip()
        parec = shutil.which("parec")
        if not parec:
            raise RuntimeError("找不到 parec（pulseaudio-utils 未安装或不在 PATH）")

        cmd: List[str] = [
            parec,
            "--format=s16le",
            "--rate=" + str(rate),
            "--channels=1",
            "--raw",
        ]
        if src:
            cmd.append("--device=" + src)

        # 降低首包延迟：该 PulseAudio 源 configured latency 为 2s（实测），
        # 不指定时 parec 首包要等约 2.34s。此处只改进程参数，不动系统配置。
        latency_ms = int(self.audio_cfg.get("record_latency_msec", 0) or 0)
        if latency_ms > 0:
            cmd.append(f"--latency-msec={latency_ms}")

        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
        except OSError as exc:
            raise RuntimeError(f"启动 parec 失败: {exc}") from exc

        chunks: List[bytes] = []
        got = 0
        deadline = time.monotonic() + seconds + stall_grace_s
        try:
            assert proc.stdout is not None
            while got < total_bytes:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"录音超时：{seconds:.1f}s 内仅收到 {got}/{total_bytes} 字节"
                    )
                ready, _, _ = select.select([proc.stdout], [], [], min(remaining, 0.5))
                if not ready:
                    if proc.poll() is not None:
                        break  # 进程提前退出，按“流提前结束”处理
                    continue
                chunk = os.read(proc.stdout.fileno(), min(8192, total_bytes - got))
                if not chunk:
                    break
                chunks.append(chunk)
                got += len(chunk)
            data = b"".join(chunks)
        finally:
            # 优雅释放 parec：SIGTERM -> 等待 -> SIGKILL 兜底
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        pass
            for pipe in (proc.stdout, proc.stderr):
                try:
                    if pipe is not None:
                        pipe.close()
                except Exception:
                    pass

        if len(data) < total_bytes:
            detail = ""
            if proc.returncode not in (0, -15, -9, None):
                detail = f"，parec 退出码 {proc.returncode}"
            raise RuntimeError(
                f"录音流提前结束：期望 {total_bytes} 字节，实际 {len(data)} 字节"
                f"（约 {len(data) / (rate * BYTES_PER_SAMPLE):.2f}s）{detail}。"
                "请检查麦克风是否被占用或 PulseAudio 默认源是否可用。"
            )

        with wave.open(str(dest), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(BYTES_PER_SAMPLE)
            wf.setframerate(rate)
            wf.writeframes(data[:total_bytes])
        return str(dest)

    def listen(self, seconds: Optional[float] = None, out_path: Optional[str] = None,
               source: Optional[str] = None, keep_wav: bool = True) -> AsrResult:
        """录音并识别。keep_wav=False 时识别后删除临时 WAV。"""
        wav = self.record(seconds=seconds, out_path=out_path, source=source)
        result = self.recognize_file(wav)
        if not keep_wav:
            Path(wav).unlink(missing_ok=True)
        return result


# ---------------------------------------------------------------------- #
_ENGINE: Optional[ASREngine] = None


def get_engine(config_path: Optional[str] = None) -> ASREngine:
    """进程内单例：模型只加载一次，重复调用直接复用。"""
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = ASREngine(config_path)
    return _ENGINE


# ---------------------------------------------------------------------- #
def _main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="中文离线 ASR（SenseVoice-Small INT8）")
    ap.add_argument("wav", nargs="?", help="待识别的 WAV 路径")
    ap.add_argument("--record", type=float, default=None,
                    help="改为录音识别：录音秒数（如 --record 5）")
    ap.add_argument("--out", default=None, help="录音 WAV 保存路径")
    ap.add_argument("--config", default=None, help="配置文件路径")
    args = ap.parse_args(argv)

    engine = get_engine(args.config)
    print(f"[load] 模型加载耗时 {engine.load_time_s:.2f}s")
    if args.record is not None:
        wav = engine.record(seconds=args.record, out_path=args.out)
        print(f"[record] 已录音 {args.record}s -> {wav}")
        result = engine.recognize_file(wav)
    elif args.wav:
        result = engine.recognize_file(args.wav)
    else:
        ap.error("请提供 WAV 路径，或使用 --record 秒数")
    print(
        f"[asr] {result.elapsed_s:.2f}s / 音频 {result.duration_s:.2f}s "
        f"(RTF {result.rtf:.3f}) 原始识别: {result.text}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(_main())

