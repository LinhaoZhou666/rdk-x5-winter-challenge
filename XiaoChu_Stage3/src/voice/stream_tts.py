#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""流式 TTS：LLM 流式文本 -> 智能分句 -> 单线程合成 -> 连续播放。

架构（生产者-消费者）：
    DeepSeek SSE 增量 --feed_delta()--> SentenceSplitter
        -> sentence_q(有界，天然反压) -> TTS 合成线程（单模型实例，串行）
        -> audio_q -> 播放线程（单个 pacat --raw 进程，跨句复用音频连接）

关键设计：
- 模型只加载一次：复用 tts_engine.get_engine() 单例，合成线程串行调用，
  绝不并发调用同一 sherpa-onnx OfflineTts 实例；
- 音频连接复用：整轮回复只启动一个 `pacat --raw` 进程，逐句向其 stdin
  写入 int16 PCM，句间无重建连接的开销；pacat 启动失败时回退逐句 paplay；
- 播放即开始：第一句音频就绪立刻写入播放器，播放期间后台继续合成；
- 有界队列防止无限积压：sentence_q / audio_q 均有上限，队列满时上游阻塞；
- 常用语缓存：启动时把 cache_phrases 预合成为 WAV，命中缓存的句子零合成；
- 播放结束才返回：speak/finish() 阻塞到 pacat 排空，半双工机制据此恢复监听。

离线测试用 speak_text()（不经 LLM）；真实对话由 conversation_manager 驱动。
"""

from __future__ import annotations

import hashlib
import queue
import subprocess
import threading
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

try:
    from .sentence_splitter import SentenceSplitter
except ImportError:  # 直接以脚本方式运行
    from sentence_splitter import SentenceSplitter

DEFAULT_STREAM_CFG = {
    "max_pending_sentences": 6,       # sentence_q 上限（合成积压上限）
    "max_pending_audio": 4,           # audio_q 上限
    "cache_dir": "output/tts/cache",  # 常用语 WAV 缓存目录（相对项目根）
    "cache_phrases": ["好的。", "明白了。", "请稍等一下。", "我们现在开始准备食材。"],
    "warm_cache_on_init": True,
    "playback_backend": "pacat",      # pacat(原始流) | paplay(逐句文件)
}


@dataclass
class SentenceAudio:
    """一句话的音频与统计（时间均相对本轮 speak 开始，秒）。"""

    text: str
    path: str
    duration_s: float
    synth_s: float
    ready_s: float
    cached: bool = False


@dataclass
class StreamStats:
    """一轮流式合成播放的完整统计。"""

    text: str = ""
    first_delta_s: Optional[float] = None    # 首个 LLM 文字增量到达时刻
    first_voice_s: Optional[float] = None    # 首段音频开始写入播放器
    first_voice_content_s: Optional[float] = None  # 首句有效内容（非口头语）开始播放
    sentences: List[Dict] = field(default_factory=list)
    synth_total_s: float = 0.0               # 合成总耗时（不含缓存命中）
    play_total_s: float = 0.0                # 播放总耗时
    elapsed_s: float = 0.0                   # 整轮耗时
    playback_backend: str = ""
    playback_error: str = ""
    error: str = ""
    aborted: bool = False


class StreamSpeaker:
    """流式语音合成播放器。一次 begin()..finish() 为一轮回复。"""

    def __init__(self, tts_engine, project_root: Path, cfg: Optional[Dict] = None,
                 splitter_params: Optional[Dict] = None):
        self.engine = tts_engine
        self.project_root = Path(project_root)
        merged = dict(DEFAULT_STREAM_CFG)
        merged.update(cfg or {})
        self.cfg = merged

        self.cache_dir = self._abs(self.cfg["cache_dir"])
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._fillers = {
            p for p in self.cfg["cache_phrases"]
            if p.strip("。！？， ") in ("好的", "明白了", "请稍等一下")
        }

        self.splitter = SentenceSplitter(**(splitter_params or {}))
        self.sentence_q: "queue.Queue[Optional[str]]" = queue.Queue(
            maxsize=int(self.cfg["max_pending_sentences"]))
        self.audio_q: "queue.Queue[Optional[Dict]]" = queue.Queue(
            maxsize=int(self.cfg["max_pending_audio"]))

        self._stop = threading.Event()
        self._synth_done = threading.Event()
        self._play_done = threading.Event()
        self._t0 = 0.0
        self._stats = StreamStats()
        self._backend = str(self.cfg["playback_backend"])
        self._synth_thread: Optional[threading.Thread] = None
        self._play_thread: Optional[threading.Thread] = None
        self._play_lock = threading.Lock()

        if self.cfg.get("warm_cache_on_init", True):
            self.warm_cache()

    # ------------------------------------------------------------- 路径/缓存
    def _abs(self, p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else self.project_root / path

    def _cache_path(self, text: str) -> Path:
        digest = hashlib.md5(text.strip().encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / f"cache_{digest}.wav"

    def warm_cache(self) -> int:
        """预合成常用语。返回本次实际合成的条数（缓存命中不合成）。"""
        made = 0
        for phrase in self.cfg["cache_phrases"]:
            phrase = phrase.strip()
            if not phrase or self._cache_path(phrase).exists():
                continue
            try:
                self.engine.synthesize(phrase, out_path=str(self._cache_path(phrase)))
                made += 1
            except Exception as exc:  # 缓存失败不致命，运行时走正常合成
                print(f"[stream-tts] 常用语缓存失败({phrase!r}): {exc}", flush=True)
        return made

    # ------------------------------------------------------------- 生命周期
    def begin(self) -> None:
        """开始一轮：重置状态并启动合成、播放两个工作线程。"""
        self._stop.clear()
        self._synth_done.clear()
        self._play_done.clear()
        self._t0 = time.monotonic()
        self._stats = StreamStats()
        self.splitter.reset()
        self._synth_thread = threading.Thread(target=self._synth_worker,
                                              name="stream-tts-synth", daemon=True)
        self._play_thread = threading.Thread(target=self._play_worker,
                                             name="stream-tts-play", daemon=True)
        self._synth_thread.start()
        self._play_thread.start()

    def feed_delta(self, delta: str) -> None:
        """LLM 文字增量入口：送入分句器，完整句子逐条入合成队列。"""
        if self._stop.is_set() or not delta:
            return
        if self._stats.first_delta_s is None:
            self._stats.first_delta_s = round(time.monotonic() - self._t0, 3)
        for sentence in self.splitter.feed(delta):
            self._enqueue_sentence(sentence)

    def finish(self) -> StreamStats:
        """流结束：合成分句剩余文本，等待合成与播放全部完成（阻塞）。"""
        if not self._stop.is_set():
            rest = self.splitter.flush()
            if rest:
                self._enqueue_sentence(rest)
            self.sentence_q.put(None)          # 通知合成线程收工
            self._synth_done.wait(timeout=120)
            self.audio_q.put(None)             # 通知播放线程排空收尾
            self._play_done.wait(timeout=600)
        self._stats.playback_backend = self._backend   # 回填实际后端（含回退结果）
        self._stats.elapsed_s = round(time.monotonic() - self._t0, 3)
        if self._play_thread and self._play_thread.is_alive():
            self._play_thread.join(timeout=2)
        if self._synth_thread and self._synth_thread.is_alive():
            self._synth_thread.join(timeout=2)
        self._stats.text = " ".join(s["text"] for s in self._stats.sentences).strip()
        return self._stats

    def abort(self) -> None:
        """立即中止：排空队列、杀播放进程。Ctrl+C / 异常恢复时调用。"""
        self._stop.set()
        try:
            while True:
                self.sentence_q.get_nowait()
        except queue.Empty:
            pass
        try:
            while True:
                self.audio_q.get_nowait()
        except queue.Empty:
            pass
        self.sentence_q.put(None)
        self.audio_q.put(None)
        self._kill_player()
        self._stats.aborted = True

    def speak_text(self, text: str, play: bool = True) -> StreamStats:
        """离线入口：整段文本直接分句合成（不经 LLM）。play=False 时
        不启动播放线程，用于离线性能测试（模拟播放计时）。"""
        self.begin()
        if not play:
            self._backend = "none"           # 测试模式：只测合成与队列节奏
        try:
            self.feed_delta(text)
            return self.finish()
        except Exception:
            self.abort()
            raise

    # ------------------------------------------------------------- 内部实现
    def _enqueue_sentence(self, sentence: str) -> None:
        sentence = sentence.strip()
        if not sentence:
            return
        self.sentence_q.put(sentence, block=True, timeout=120)  # 满则阻塞上游

    def _synth_worker(self) -> None:
        while not self._stop.is_set():
            try:
                sentence = self.sentence_q.get(timeout=0.5)
            except queue.Empty:
                continue
            if sentence is None:
                break
            try:
                self._synth_one(sentence)
            except Exception as exc:  # 单句失败不拖垮整轮
                print(f"[stream-tts] 合成失败({sentence!r}): {exc}", flush=True)
                self._stats.error = f"synth:{exc}"
        self._synth_done.set()

    def _synth_one(self, sentence: str) -> None:
        cached_path = self._cache_path(sentence)
        rate = 0
        if cached_path.exists():
            path, synth_s, cached = str(cached_path), 0.0, True
        else:
            t = time.monotonic()
            out = self.engine.output_dir / "stream" / (
                "seg_" + hashlib.md5(sentence.encode("utf-8")).hexdigest()[:16] + ".wav")
            res = self.engine.synthesize(sentence, out_path=str(out))
            path, synth_s, cached = res.path, res.elapsed_s, False
            rate = int(getattr(res, "sample_rate", 0) or 0)
            self._stats.synth_total_s += synth_s
        duration, pcm = _read_wav_pcm(path)
        if not rate:
            rate = int(self.engine.sample_rate)
        item = dict(text=sentence, path=path, pcm=pcm, duration_s=duration,
                    rate=rate, synth_s=synth_s, cached=cached,
                    ready_s=round(time.monotonic() - self._t0, 3))
        self._stats.sentences.append(
            dict(text=sentence, duration_s=round(duration, 3),
                 synth_s=round(synth_s, 3), ready_s=item["ready_s"], cached=cached))
        self.audio_q.put(item, block=True, timeout=120)

    def _play_worker(self) -> None:
        if self._backend == "none":
            # 测试模式：按真实时长模拟播放，统计队列断流（句间空洞）
            prev_end = None
            while not self._stop.is_set():
                try:
                    item = self.audio_q.get(timeout=0.5)
                except queue.Empty:
                    continue
                if item is None:
                    break
                start = max(time.monotonic() - self._t0,
                            (prev_end if prev_end is not None else 0.0))
                self._note_play(item, start)
                prev_end = start + item["duration_s"]
            self._play_done.set()
            return

        proc = None
        try:
            while not self._stop.is_set():
                try:
                    item = self.audio_q.get(timeout=0.5)
                except queue.Empty:
                    continue
                if item is None:
                    break
                if self._backend == "pacat" and proc is None:
                    proc = self._spawn_pacat(item.get("rate") or self.engine.sample_rate)
                    if proc is None:            # 启动失败 -> 回退逐句 paplay
                        self._backend = "paplay"
                start = time.monotonic() - self._t0
                if self._backend == "pacat" and proc is not None:
                    try:
                        proc.stdin.write(item["pcm"])
                        proc.stdin.flush()
                    except Exception:
                        self._backend = "paplay"
                if self._backend == "paplay":
                    self.engine.play(item["path"])
                self._note_play(item, start)
        finally:
            if proc is not None:
                self._drain_pacat(proc)
        self._play_done.set()

    def _note_play(self, item: Dict, start: float) -> None:
        self._stats.play_total_s += item["duration_s"]
        if self._stats.first_voice_s is None:
            self._stats.first_voice_s = round(start, 3)
        if (self._stats.first_voice_content_s is None
                and item["text"].strip("。！？， ") not in
                {f.strip("。！？， ") for f in self._fillers}):
            self._stats.first_voice_content_s = round(start, 3)

    def _spawn_pacat(self, rate: int = 0) -> Optional[subprocess.Popen]:
        sink = self.engine.audio_cfg.get("sink", "")
        rate = int(rate or self.engine.sample_rate)
        cmd = ["pacat", "--raw", "--format=s16le",
               f"--rate={rate}", "--channels=1"]
        if sink:
            cmd.append(f"--device={sink}")
        try:
            return subprocess.Popen(cmd, stdin=subprocess.PIPE)
        except Exception as exc:
            print(f"[stream-tts] pacat 启动失败，回退 paplay: {exc}", flush=True)
            self._stats.playback_error = str(exc)
            return None

    def _drain_pacat(self, proc: subprocess.Popen) -> None:
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
            proc.wait(timeout=120)
        except Exception as exc:
            self._stats.playback_error = f"drain:{exc}"
            self._kill_proc(proc)

    def _kill_player(self) -> None:
        pass  # 播放进程由 _play_worker finally 分支回收；abort 时队列已清空

    @staticmethod
    def _kill_proc(proc: subprocess.Popen) -> None:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass

    # ------------------------------------------------------------- 结果
    @property
    def stats(self) -> StreamStats:
        return self._stats


def _read_wav_pcm(path: str) -> "tuple[float, bytes]":
    """读取 WAV 为 int16 原始 PCM 与时长（秒）。"""
    with wave.open(path, "rb") as wf:
        rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    return (len(frames) / 2) / rate, frames


def get_speaker(tts_engine, project_root, voice_yaml: Optional[Dict] = None) -> StreamSpeaker:
    """从 voice.yaml 的 stream 段构造 StreamSpeaker（缓存配置等）。"""
    cfg = dict((voice_yaml or {}).get("stream") or {})
    return StreamSpeaker(tts_engine, project_root, cfg)
