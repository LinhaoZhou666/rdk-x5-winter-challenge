#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VAD + ASR + TTS（+ 可选 DeepSeek 大模型）半双工语音交互闭环。

流程：加载三个模型 → 播放欢迎语 → 监听 → VAD 自动断句 → ASR
      → 回复（llm = DeepSeek 多轮对话 / echo = 模板复述）→ TTS 合成
      → JBL 播放 → 保护期 → 继续监听（无限轮）。

自回声抑制（半双工）：
- 从开始生成回复起置位 _drop：采集线程持续读走 parec 数据并直接丢弃，
  既不进队列也不喂 VAD —— 播放期间不会积压旧音频；
- 播放结束后继续丢弃 guard_ms（默认 300ms），随后 vad.reset()、清空队列，
  才恢复监听。机器人自己的声音不会被识别成用户指令。

耗时分开记录：VAD 结束判定、ASR、回复生成、TTS 合成、软件播放开始、
估算声学出声（软件开始 + sink 配置延迟，非声学实测）。
"""

from __future__ import annotations

import argparse
import array
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
if __package__:
    from . import xc_labels
else:
    import xc_labels
import time
import wave
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import yaml

try:
    from .conversation_manager import ConversationManager
    from .stream_tts import StreamSpeaker
    from .tts_engine import get_engine as get_tts_engine, get_bilingual_engine
    from .language_state import LanguageState, current
    from .vad_engine import VADEngine, sanitize_samples
except ImportError:  # 直接运行本文件时
    from conversation_manager import ConversationManager
    from stream_tts import StreamSpeaker
    from tts_engine import get_engine as get_tts_engine, get_bilingual_engine
    from language_state import LanguageState, current
    from vad_engine import VADEngine, sanitize_samples

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "voice_assistant.yaml"


# ---------------------------------------------------------------- 资源采样
def cpu_seconds() -> float:
    with open("/proc/self/stat", "r", encoding="utf-8") as f:
        parts = f.read().split()
    return (int(parts[13]) + int(parts[14])) / os.sysconf("SC_CLK_TCK")


def _vm_kb(key: str) -> int:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith(key + ":"):
                return int(line.split()[1])
    return 0


def rss_kb() -> int:
    return _vm_kb("VmRSS")


def peak_kb() -> int:
    return _vm_kb("VmHWM")


def temps() -> Dict[str, float]:
    out: Dict[str, float] = {}
    for z in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            out[z.name] = int((z / "temp").read_text().strip()) / 1000.0
        except Exception:
            pass
    return out


# ---------------------------------------------------------------- 数据结构
@dataclass
class TurnRecord:
    """一轮完整交互的时间线与资源指标（时间均为会话相对秒）。"""

    turn: int
    asr_text: str
    reply: str
    reply_wav: str
    speech_s: float
    vad_end_detect_s: float       # VAD 判定「说完了」的时刻
    user_end_est_s: float         # 估算声学说完时刻（VAD 结束 - 结束静音）
    asr_elapsed_s: float
    reply_gen_s: float
    tts_elapsed_s: float
    tts_audio_s: float
    play_start_sw_s: float        # 软件播放开始（paplay 启动前）
    play_elapsed_s: float         # 播放调用阻塞时长
    acoustic_start_est_s: float   # 估算声学出声（+sink 配置延迟）
    latency_s: float              # 说完 → 软件播放开始
    drop_window_s: float          # 本轮的丢弃窗口（含保护期）
    dropped_samples: int          # 窗口内被丢弃的采集样本数
    cpu_pct: float
    rss_kb: int
    temp_c: Dict[str, float]
    # --- 第六阶段新增：大模型指标（echo 模式下保持默认值）---
    reply_mode: str = "echo"
    llm_elapsed_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_error: str = ""
    local_recipe_s: float = 0.0       # 本地确定性生成耗时（无 LLM 请求时）
    llm_called: bool = True           # 本轮是否真的发起了 LLM 请求
    # --- 第七阶段新增：流式指标（非流式/echo 下保持默认值）---
    llm_stream: bool = False
    llm_first_delta_s: float = 0.0     # 首个 LLM 文字增量（相对回复开始）
    first_voice_s: float = 0.0         # 首段音频开始写入播放器（相对回复开始）
    first_voice_content_s: float = 0.0 # 首句有效内容开始播放（相对回复开始）
    tts_audio_total_s: float = 0.0     # 全部句子的音频总时长
    playback_backend: str = ""         # pacat | paplay | none(离线测试)"""
    latency_content_s: float = 0.0     # 说完 → 首句有效内容软件播放
    cooking_stage: str = ""            # 第八阶段：当前烹饪阶段

    def as_dict(self) -> Dict:
        return asdict(self)


class ParecStream:
    """持续采集麦克风：读线程 + 有界队列；drop 置位时只读不存。

    读线程始终把 parec 的数据读走，因此不会在管道里积压旧音频。
    """

    def __init__(
        self,
        sample_rate: int,
        latency_ms: int = 20,
        source: str = "",
        chunk_ms: int = 100,
        max_chunks: int = 20,
        drop_event: Optional[threading.Event] = None,
    ):
        self.sample_rate = sample_rate
        self.chunk_samples = max(1, int(sample_rate * chunk_ms / 1000))
        self.latency_ms = latency_ms
        self.source = source
        self._q: "queue.Queue[List[float]]" = queue.Queue(maxsize=max_chunks)
        self._drop = drop_event or threading.Event()
        self._stop = threading.Event()
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self.dropped_samples = 0

    # -- 采集 ---------------------------------------------------------- #
    def start(self) -> None:
        parec = shutil.which("parec")
        if not parec:
            raise RuntimeError("找不到 parec，无法采集麦克风")
        cmd = [
            parec, "--format=s16le", f"--rate={self.sample_rate}",
            "--channels=1", "--raw",
        ]
        if self.latency_ms > 0:
            cmd.append(f"--latency-msec={self.latency_ms}")
        if self.source:
            cmd.append("--device=" + self.source)
        self._proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        nbytes = self.chunk_samples * 2
        while not self._stop.is_set():
            data = self._proc.stdout.read(nbytes)
            if not data:
                break
            if self._drop.is_set():
                # 半双工：播放/生成期间读走即丢，避免积压
                self.dropped_samples += len(data) // 2
                continue
            pcm = array.array("h")
            pcm.frombytes(data)
            if sys.byteorder == "big":
                pcm.byteswap()
            samples = [v / 32768.0 for v in pcm]
            try:
                self._q.put_nowait(samples)
            except queue.Full:
                self.dropped_samples += len(samples)  # 主线程忙：丢新帧

    # -- 消费 ---------------------------------------------------------- #
    def get(self, timeout: float = 0.5) -> Optional[List[float]]:
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def clear(self) -> None:
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                return

    def stop(self) -> None:
        self._stop.set()
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                try:
                    self._proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
        if self._proc is not None and self._proc.stdout is not None:
            try:
                self._proc.stdout.close()
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=3)


# ---------------------------------------------------------------- 闭环本体
class VoiceAssistant:
    """三模型只加载一次；欢迎语缓存；半双工多轮交互。"""

    def __init__(
        self,
        config_path: Optional[str] = None,
        play_fn: Optional[Callable[[str], None]] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        guard_ms: Optional[int] = None,
        reply_mode: Optional[str] = None,
    ):
        cfg_path = Path(config_path) if config_path else DEFAULT_CONFIG
        with open(cfg_path, "r", encoding="utf-8") as f:
            full = yaml.safe_load(f)
        self._root = cfg_path.resolve().parents[1]
        self.cfg = full.get("assistant", {})
        self.capture_cfg = full.get("capture", {})

        self.welcome_text = self.cfg.get(
            "welcome_text", "你好，我是你的厨房助手，今天想吃什么？"
        )
        self.reply_template = self.cfg.get("reply_template", "好的，我听到你说，{text}")
        self.empty_reply = self.cfg.get("empty_reply", "抱歉，我没有听清，请再说一遍。")
        self.empty_reply_en = self.cfg.get(
            "empty_reply_en", "Sorry, I didn't catch that. Could you say it again?")
        self.welcome_path = self._abs(self.cfg.get("welcome_cache", "output/voice/welcome.wav"))
        self.turn_log = self._abs(self.cfg.get("turn_log", "output/voice/turns.jsonl"))
        self.guard_ms = int(guard_ms if guard_ms is not None else self.cfg.get("guard_ms", 300))

        # 回复模式：llm = DeepSeek 多轮对话；echo = 原模板复述（调试与离线测试用）
        mode = str(reply_mode or self.cfg.get("reply_mode", "echo")).strip().lower()
        self.reply_mode = mode if mode in ("llm", "echo") else "echo"
        self.conv: Optional[ConversationManager] = None
        self.llm_stream = bool(self.cfg.get("llm_stream", True))
        if self.reply_mode == "llm":
            llm_cfg = self._abs(full.get("llm_config", "config/llm.yaml"))
            cooking = full.get("cooking") or {}
            if bool(cooking.get("enabled", False)):
                # 第八阶段：结构化烹饪记忆。默认关闭，开启前语音链路与第七阶段一致。
                try:
                    from .cooking_dialogue import CookingConversation
                except ImportError:
                    from cooking_dialogue import CookingConversation
                self.conv = CookingConversation(
                    config_path=llm_cfg,
                    state_file=str(cooking.get(
                        "state_file", "output/voice/cooking_state.json")),
                )
            else:
                self.conv = ConversationManager(llm_cfg)

        self._play = play_fn or self._default_play
        self._sleep = sleep_fn
        self._drop = threading.Event()
        self._t0 = time.monotonic()
        self.stream: Optional[ParecStream] = None
        self.turns: List[TurnRecord] = []
        self.welcome_synth_s: Optional[float] = None
        self.welcome_cached = False

        # --- 三个模型各加载一次 ---
        t0 = time.monotonic()
        self.vad = VADEngine(self._abs(full.get("vad_config", "config/vad.yaml")))
        self.asr = self.vad.asr                      # VADEngine 内已加载 SenseVoice
        # 全局语言模式：默认中文；切换只改识别/播报语言，不动烹饪会话
        self.lang = current()          # 与对话装配共用同一个单例
        self.tts = get_bilingual_engine(
            self._abs(full.get("tts_config", "config/voice.yaml")))
        self.tts.set_language(self.lang.lang)
        # 流式 TTS：复用同一 TTS 引擎单例（模型只加载一次），启动时预热常用语缓存
        with open(self._abs(full.get("tts_config", "config/voice.yaml")),
                  "r", encoding="utf-8") as _vf:
            _voice_full = yaml.safe_load(_vf) or {}
        self.speaker = StreamSpeaker(self.tts, self._root,
                                     dict(_voice_full.get("stream") or {}))
        self.cache_warmed = self.speaker.cfg.get("warm_cache_on_init", True)
        self.load_s = {
            "vad_s": round(self.vad.vad_load_s, 3),
            "asr_s": round(self.vad.asr_load_s, 3),
            "tts_s": round(self.tts.load_time_s, 3),
            "total_s": round(time.monotonic() - t0, 3),
        }
        self.sink_latency_s = self._sink_latency_s()

        # Finish both TTS loads before the greeting and opening the microphone.
        print("[tts] 正在准备英文语音，请等欢迎语播完。", flush=True)
        en_started = time.monotonic()
        self._preload_en_tts()
        self.load_s["english_s"] = round(time.monotonic() - en_started, 3)
        self.load_s["total_s"] = round(time.monotonic() - t0, 3)

        # 流式对齐缓冲：不足一个 VAD 窗口的尾巴留到下次；历史用于句首预留
        self._pending_pcm: List[float] = []
        self._hist: "deque[float]" = deque(
            maxlen=int((self.vad.max_speech_s + 2.0) * self.vad.sample_rate)
        )
        self._fed_total = 0

        # --- 视觉识别集成（第二阶段）：意图判断 + socket 客户端 ---
        try:
            from vision_client import VisionClient
            from visual_intent import VisualIntent
            with open(self._abs("config/visual_assist.yaml"),
                      "r", encoding="utf-8") as _vf2:
                self.visual_cfg = yaml.safe_load(_vf2) or {}
            self.visual_intent = VisualIntent(self._abs("config/visual_assist.yaml"))
            self.vision = VisionClient(
                self._abs(self.visual_cfg.get("socket", "runtime/vision.sock")),
                timeout_s=float(self.visual_cfg.get("request_timeout_s", 25.0)))
        except Exception as _ve:
            print(f"[visual] 初始化失败，视觉触发停用: {_ve}", flush=True)
            self.visual_cfg = {"enabled": False}
            self.visual_intent = None
            self.vision = None

        # --- 连续调料识别模式（语音助手内，复用视觉服务与同一 TTS）---
        self.seasoning = None
        try:
            try:
                from .seasoning_mode import BottleMode as SeasoningMode
            except ImportError:
                from seasoning_mode import BottleMode as SeasoningMode
            if __package__:
                from .seasoning_mode import BottleMode as SpiceBottle
            else:
                from seasoning_mode import BottleMode as SpiceBottle
            self.seasoning = SpiceBottle(
                self._root,
                config_path=self._abs("config/continuous_seasoning.yaml"),
                lang=self.lang.lang)
            if not getattr(self.seasoning, "enabled", True):
                self.seasoning = None
                print("[seasoning] 配置已关闭", flush=True)
        except Exception as _se:
            print(f"[seasoning] 初始化失败，连续识别停用: {_se}", flush=True)
            self.seasoning = None

    # ------------------------------------------------------------------ #
    def _abs(self, p: str) -> str:
        path = Path(str(p).strip())
        return str(path if path.is_absolute() else self._root / path)

    def _wall(self) -> float:
        return time.monotonic() - self._t0

    def _default_play(self, wav_path: str) -> None:
        self.tts.play(wav_path)

    def _preload_en_tts(self) -> None:
        """同步预载英文 TTS。失败时保留中文主流程。"""
        try:
            t0 = time.monotonic()
            self.tts.engine_for("en")
            print(f"[tts] 英文模型预载完成 {time.monotonic() - t0:.2f}s",
                  flush=True)
        except Exception as exc:      # 英文模型缺失不应拖垮中文主流程
            print(f"[tts] 英文模型预载失败: {exc}", flush=True)

    def _sink_latency_s(self) -> Optional[float]:
        """默认 sink 的配置延迟（估算声学出声用，不是声学实测）。"""
        try:
            default = subprocess.run(
                ["pactl", "get-default-sink"], capture_output=True, text=True, timeout=3
            ).stdout.strip()
            out = subprocess.run(
                ["pactl", "list", "sinks"], capture_output=True, text=True, timeout=3
            ).stdout
            for block in out.split("\n\n"):
                if f"Name: {default}" in block:
                    for line in block.splitlines():
                        if line.strip().startswith("Latency:"):
                            return round(int(line.split()[1]) / 1e6, 3)
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------ #
    def ensure_welcome(self) -> Dict:
        """欢迎语缓存：存在则直接复用，不存在才合成。"""
        dest = Path(self.welcome_path)
        if dest.exists() and dest.stat().st_size > 1000:
            self.welcome_cached = True
            return {
                "path": str(dest),
                "duration_s": self._wav_duration(dest),
                "elapsed_s": 0.0,
                "cached": True,
            }
        r = self.tts.synthesize(self.welcome_text, out_path=str(dest))
        self.welcome_synth_s = r.elapsed_s
        self.welcome_cached = False
        return {
            "path": r.path,
            "duration_s": round(r.duration_s, 3),
            "elapsed_s": round(r.elapsed_s, 3),
            "cached": False,
        }

    @staticmethod
    def _wav_duration(path: Path) -> float:
        with wave.open(str(path), "rb") as w:
            return round(w.getnframes() / w.getframerate(), 3)

    def play_welcome(self) -> Dict:
        info = self.ensure_welcome()
        info["play_start_sw_s"] = round(self._wall(), 3)
        t = time.monotonic()
        self._play(info["path"])
        info["play_elapsed_s"] = round(time.monotonic() - t, 3)
        return info

    # ------------------------------------------------------------------ #
    def feed(self, samples: List[float]) -> List[TurnRecord]:
        """喂入一块麦克风音频；结束一句话则完整处理一轮。

        样本先按 window_size 对齐再喂 VAD（不插零），并保留滚动历史用于
        句首预留：VAD 判定起点通常晚 100~300ms，直接取段会吞掉第一个字。
        """
        if self._drop.is_set() or not samples:
            return []
        ws = self.vad.window_size
        buf = self._pending_pcm + list(samples)
        n_full = len(buf) - (len(buf) % ws)
        for i in range(0, n_full, ws):
            piece = buf[i : i + ws]
            self.vad.accept(piece)
            self._hist.extend(piece)
            self._fed_total += ws
        self._pending_pcm = buf[n_full:]

        done: List[TurnRecord] = []
        pre = int(self.vad.pre_roll_ms * self.vad.sample_rate / 1000)
        for seg in self.vad.pop_segments():
            raw_start = int(getattr(seg, "start", 0))
            raw_end = raw_start + len(seg.samples)
            hist_start = self._fed_total - len(self._hist)
            lo = max(0, raw_start - pre - hist_start)
            hi = min(len(self._hist), raw_end - hist_start)
            if hi <= lo:
                continue
            clean = sanitize_samples(list(self._hist)[lo:hi])
            done.append(self._respond(clean, len(clean) / self.vad.sample_rate))
        return done

    def _xc_due(self):
        xc = getattr(self.conv, "xc", None)
        now = time.monotonic()
        if xc is None or self._drop.is_set() or now < getattr(self, "_xc_next", 0):
            return
        self._xc_next = now + 0.4
        keys, text = xc.due(self.lang.lang == "en")
        if not keys:
            return
        for attr in ("is_speech_detected", "is_speech"):
            flag = getattr(self.vad, attr, None)
            if isinstance(flag, bool) and flag:
                return
        self._drop.set()
        try:
            self.stream.clear()
            print("[timer]", text, flush=True)
            self.speaker.speak_text(text)
            xc.ack(keys)
        except Exception as exc:
            self._xc_next = time.monotonic() + 10
            print("[timer] retry:", type(exc).__name__, flush=True)
        finally:
            self._sleep(self.guard_ms / 1000.0)
            self.vad.reset()
            self._pending_pcm = []
            self._hist.clear()
            self._fed_total = 0
            self.stream.clear()
            self._drop.clear()

    def _respond(self, seg_samples: List[float], speech_s: float) -> TurnRecord:
        # 1) 立刻进入丢弃模式：之后到达的麦克风数据既不进队列也不喂 VAD
        self._drop.set()
        drop_snapshot = self.stream.dropped_samples if self.stream else 0
        if self.stream:
            self.stream.clear()

        t_turn = time.monotonic()
        cpu0 = cpu_seconds()
        wall = self._wall()
        user_end_est = max(0.0, wall - self.vad.min_silence_ms / 1000.0)

        # 2) ASR
        r = self.asr.recognize_samples(seg_samples, self.vad.sample_rate)
        asr_text = (r.text or "").strip()

        # 2.2) 语言切换：只认明确指令；不改动任何烹饪会话状态
        _switch_reply = ""
        _exit_now = (self.seasoning is not None and self.seasoning.active
                     and self.seasoning.intent.is_exit(asr_text))
        _lang_target = None if _exit_now else self.lang.detect_switch(asr_text)
        if _lang_target:
            _prev_lang = self.lang.lang
            self.lang.set(_lang_target)
            try:
                self.tts.set_language(_lang_target)
            except Exception:
                pass
            _switch_reply = LanguageState.confirm(_lang_target)
            print(f"[lang] {_prev_lang} -> {_lang_target}: {_switch_reply}", flush=True)

        # 2.4) 连续调料识别模式：开启/退出优先于单次视觉与 LLM。
        #      - 模式内保留麦克风和逐瓶控制；
        #      - 识别结果不写入烹饪事实，也不调用 DeepSeek；
        #      - 重复开启不会创建第二个识别任务。
        _seasoning_reply = ""
        _seasoning_silent = False
        if self.seasoning is not None:
            try:
                if self.seasoning.active:
                    if _lang_target:
                        self.seasoning.on_language(_lang_target)
                    elif self.seasoning.intent.is_exit(asr_text):
                        print(f"[seasoning] 语音退出: {asr_text}", flush=True)
                        self.seasoning.exit(reason="voice")
                        _seasoning_reply = self.seasoning.exit_reply(self.lang.lang)
                    elif getattr(self.seasoning, "guided", False):
                        _seasoning_reply = self.seasoning.command(asr_text) if asr_text.strip() else ""
                        _seasoning_silent = not bool(_seasoning_reply)
                    else:
                        _cmd = getattr(self.seasoning, "command", None)
                        _seasoning_reply = _cmd(asr_text) if _cmd else ""
                        _seasoning_silent = not _seasoning_reply
                elif (not _lang_target
                      and self.seasoning.intent.is_enter(asr_text)):
                    ok, _why = self.seasoning.enter(self.lang.lang)
                    if ok:
                        print(f"[seasoning] 语音开启: {asr_text}", flush=True)
                        _seasoning_reply = self.seasoning.greeting(self.lang.lang)
                    else:
                        print(f"[seasoning] 开启失败: {_why}", flush=True)
                        _seasoning_reply = self.seasoning.unavailable(self.lang.lang)
            except Exception as _exc:
                print(f"[seasoning] 模式处理异常: {type(_exc).__name__}: {_exc}",
                      flush=True)
                try:
                    self.seasoning.exit(reason="error")
                except Exception:
                    pass
                _seasoning_reply = self.seasoning.unavailable(self.lang.lang)

        # 2.5) 视觉意图：用户请机器人"看"调料时，先走视觉识别流程。
        #      成功: 构造视觉事实文本(问句式, ingest 按查询处理, 不记事实)
        #            作为本轮对话输入, 走标准 LLM 路径播报;
        #      失败: 前几轮提示语在此处直接播报(speak_text 阻塞, 麦克风
        #            处于丢弃模式不会被回收), 最后一轮提示语交由标准播报
        #            路径播放, 避免重复出声。
        _raw_asr = asr_text
        _visual_done = False
        visual_meta = None
        if (self.conv is not None and self.visual_intent is not None
                and not _lang_target
                and not _seasoning_reply
                and not _seasoning_silent
                and self.visual_cfg.get("enabled", True)
                and self.visual_intent.is_visual_query(
                    asr_text, self.lang.lang)):
            print(f"[visual] 关键词命中，触发视觉识别: {asr_text}", flush=True)
            _fact, visual_meta = self._visual_turn(asr_text)
            _visual_done = True
            if _fact:
                if hasattr(self.conv, "xc"):
                    self.conv.xc.visual = visual_meta.get("matched_name") or ""
                    self.conv.xc.visual_source = visual_meta.get("source", "camera")
                    self.conv.xc.visual_query = visual_meta.get("query") or _raw_asr
                asr_text = _fact
            else:
                asr_text = ""      # 走 empty_reply 分支短路, 不调 LLM

        # 3) 回复生成：llm 走 DeepSeek 多轮对话；echo 保留模板复述（调试用）
        #    llm_stream=True 时走流式：SSE 增量 -> 分句 -> 边合成边连续播放
        t_reply = time.monotonic()
        reply_begin_wall = self._wall()
        llm_elapsed = 0.0
        pt = ct = 0
        llm_error = ""
        streaming = False
        sres = None
        res = None
        if _seasoning_reply:
            reply = _seasoning_reply
        elif _seasoning_silent:
            reply = ""
        elif _switch_reply:
            reply = _switch_reply
        elif not asr_text:
            reply = (self.empty_reply_en if self.lang.lang == "en"
                     else self.empty_reply)
        elif (self.reply_mode == "llm" and self.conv is not None
              and self.llm_stream):
            streaming = True
            sres = self.conv.reply_stream(asr_text, self.speaker)  # 内部已兜底
            reply = sres.text
            llm_elapsed, pt, ct = sres.elapsed_s, sres.prompt_tokens, sres.completion_tokens
            llm_error = sres.error_kind
        elif self.reply_mode == "llm" and self.conv is not None:
            res = self.conv.reply(asr_text)      # 内部已兜底，永远不抛异常
            reply = res.text
            llm_elapsed, pt, ct = res.elapsed_s, res.prompt_tokens, res.completion_tokens
            llm_error = res.error_kind
        else:
            reply = self.reply_template.format(text=asr_text)
        reply_gen_s = time.monotonic() - t_reply
        local_gen = 0.0
        llm_called = not (_switch_reply or _seasoning_reply or _seasoning_silent)
        if sres is not None:
            local_gen = float(getattr(sres, "local_gen_s", 0.0) or 0.0)
            llm_called = not bool(getattr(sres, "no_llm", False))
        elif res is not None:
            local_gen = float(getattr(res, "local_gen_s", 0.0) or 0.0)
            llm_called = not bool(getattr(res, "no_llm", False))

        if _visual_done and visual_meta is not None:
            if visual_meta.get("fact"):
                asr_text = _raw_asr      # TurnRecord 记录用户原话
            else:
                asr_text = _raw_asr
                if hasattr(self.conv, "xc"):
                    self.conv.xc.awaiting_label = True
                reply = visual_meta.get("final_reply", "") or reply
                llm_called = False

        if _seasoning_silent:
            # 模式内未命中退出/语言切换：保持安静，不调用 LLM，也不合成语音
            tts_elapsed = 0.0
            tts_audio_total = 0.0
            reply_wav = ""
            play_start_sw = self._wall()
            first_content_s = play_start_sw
            play_elapsed = 0.0
        elif streaming and sres is not None:
            # 4) 流式路径：播放已在 reply_stream 内完成（finish 阻塞到排空）
            st = sres.stream
            tts_elapsed = st.synth_total_s
            tts_audio_total = sum(s["duration_s"] for s in st.sentences)
            play_start_sw = reply_begin_wall + (st.first_voice_s or st.elapsed_s)
            first_content_s = reply_begin_wall + (
                st.first_voice_content_s or st.first_voice_s or st.elapsed_s)
            play_elapsed = max(0.0, st.elapsed_s - (st.first_voice_s or st.elapsed_s))
            reply_wav = ""
        else:
            # 4) TTS 整段合成 + 播放（播放阻塞返回，天然代表播放结束）
            syn = self.tts.synthesize(reply)
            tts_elapsed, tts_audio_total = syn.elapsed_s, syn.duration_s
            reply_wav = syn.path
            play_start_sw = self._wall()
            first_content_s = play_start_sw
            t_play = time.monotonic()
            self._play(syn.path)
            play_elapsed = time.monotonic() - t_play

        # 5) 保护期：继续丢弃，随后清空 VAD 状态与队列，才恢复监听
        self._sleep(self.guard_ms / 1000.0)
        self.vad.reset()
        self._pending_pcm = []
        self._hist.clear()
        self._fed_total = 0
        if self.stream:
            self.stream.clear()
        self._drop.clear()          # 恢复监听
        if self.stream:
            self.stream.clear()     # 清掉恢复瞬间可能残留的一帧

        # 说完 → 首句有效内容（区别于首声：首声可能是短口头语）
        if streaming and sres is not None:
            _first_content_wall = reply_begin_wall + (
                sres.first_voice_content_s or sres.first_voice_s or sres.elapsed_s)
        else:
            _first_content_wall = play_start_sw
        latency_content = max(0.0, _first_content_wall - user_end_est)
        cooking_stage = ""
        if self.conv is not None and hasattr(self.conv, "session"):
            _st = getattr(self.conv.session, "current_stage", "")
            cooking_stage = str(getattr(_st, "value", _st) or "")

        turn_wall = time.monotonic() - t_turn
        cpu_pct = (cpu_seconds() - cpu0) / max(turn_wall, 1e-6) * 100.0
        dropped = (self.stream.dropped_samples - drop_snapshot) if self.stream else 0

        rec = TurnRecord(
            turn=len(self.turns) + 1,
            asr_text=asr_text,
            reply=reply,
            reply_wav=reply_wav,
            speech_s=round(speech_s, 3),
            vad_end_detect_s=round(wall, 3),
            user_end_est_s=round(user_end_est, 3),
            asr_elapsed_s=round(r.elapsed_s, 3),
            reply_gen_s=round(reply_gen_s, 4),
            tts_elapsed_s=round(tts_elapsed, 3),
            tts_audio_s=round(tts_audio_total, 3),
            play_start_sw_s=round(play_start_sw, 3),
            play_elapsed_s=round(play_elapsed, 3),
            acoustic_start_est_s=round(play_start_sw + (self.sink_latency_s or 0.0), 3),
            latency_s=round(play_start_sw - user_end_est, 3),
            latency_content_s=round(latency_content, 3),
            drop_window_s=round(turn_wall, 3),
            dropped_samples=dropped,
            cpu_pct=round(cpu_pct, 1),
            rss_kb=rss_kb(),
            temp_c=temps(),
            reply_mode=self.reply_mode,
            cooking_stage=cooking_stage,
            llm_elapsed_s=round(llm_elapsed, 3),
            local_recipe_s=round(local_gen, 4),
            llm_called=llm_called,
            prompt_tokens=pt,
            completion_tokens=ct,
            llm_error=llm_error,
            llm_stream=streaming,
            llm_first_delta_s=round(
                (sres.first_delta_s or 0.0), 3) if sres is not None else 0.0,
            first_voice_s=round(
                (sres.first_voice_s or 0.0), 3) if sres is not None else 0.0,
            first_voice_content_s=round(
                (sres.first_voice_content_s or 0.0), 3) if sres is not None else 0.0,
            tts_audio_total_s=round(tts_audio_total, 3),
            playback_backend=(sres.stream.playback_backend or "pacat")
                if sres is not None else "paplay",
        )
        if visual_meta is not None:
            rec.visual = visual_meta   # 动态挂载, as_dict 不受影响
        self.turns.append(rec)
        self._log_turn(rec)
        print(self._format_turn(rec), flush=True)

        return rec

    def _log_turn(self, rec: TurnRecord) -> None:
        try:
            Path(self.turn_log).parent.mkdir(parents=True, exist_ok=True)
            with open(self.turn_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec.as_dict(), ensure_ascii=False) + "\n")
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] 写 turn_log 失败：{exc}", flush=True)

    @staticmethod
    def _format_turn(rec: TurnRecord) -> str:
        temp = ", ".join(f"{k} {v:.1f}C" for k, v in rec.temp_c.items())
        llm_line = ""
        if rec.reply_mode == "llm":
            if rec.llm_called:
                llm_line = (
                    f"  LLM {rec.llm_elapsed_s:.2f}s | 输入 {rec.prompt_tokens} tok | "
                    f"输出 {rec.completion_tokens} tok"
                )
                if rec.llm_error:
                    llm_line += f" | 兜底({rec.llm_error})"
            else:
                llm_line = (
                    f"  LLM 未请求(N/A) | 本地配方 {rec.local_recipe_s:.3f}s | "
                    f"输入 0 tok | 输出 0 tok")
            llm_line += "\n"
            if rec.cooking_stage:
                llm_line += f"  烹饪阶段 {rec.cooking_stage}\n"
        stream_line = ""
        if rec.llm_stream:
            stream_line = (
                f"  流式首声 {rec.first_voice_s:.2f}s | 首句内容 {rec.first_voice_content_s:.2f}s | "
                f"LLM首字 {rec.llm_first_delta_s:.2f}s | 后端 {rec.playback_backend}\n"
            )
        return (
            f"\n[turn {rec.turn}] 用户（说完≈{rec.user_end_est_s:.2f}s）：{rec.asr_text}\n"
            f"  回复：{rec.reply}\n"
            f"  VAD结束 {rec.vad_end_detect_s:.2f}s | ASR {rec.asr_elapsed_s:.2f}s | "
            f"生成 {rec.reply_gen_s:.3f}s | TTS {rec.tts_elapsed_s:.2f}s（音频 {rec.tts_audio_s:.2f}s）\n"
            f"  播放(软件) {rec.play_start_sw_s:.2f}s | 估算出声 {rec.acoustic_start_est_s:.2f}s | "
            f"说完→首声 {rec.latency_s:.2f}s | 说完→首句 {rec.latency_content_s:.2f}s\n"
            + stream_line
            + llm_line
            + f"  丢弃窗口 {rec.drop_window_s:.2f}s（{rec.dropped_samples} 样本）| "
            f"CPU {rec.cpu_pct:.1f}% | RSS {rec.rss_kb} kB | {temp}"
        )

    # ------------------------------------------------------------------ #
    # ------------------------------------------------------------------ #
    def _visual_turn(self, user_text: str):
        """语音触发的视觉识别流程（三轮主动引导）。

        返回 (fact_text, meta)：
          成功 -> fact_text 为视觉事实文本（问句式，ingest 按查询处理，
                  不写入烹饪事实），作为本轮对话输入走标准 LLM 路径；
          失败 -> fact_text 为 None，meta["final_reply"] 是尚未播报的
                  收尾提示，由标准播报路径播放，避免重复出声。
        视觉服务无轮次状态，每帧独立识别，跨轮次拼接在结构上不可能。
        """
        cfg = self.visual_cfg
        lang = self.lang.lang
        prompts = (cfg.get("prompts", {}) or {}).get(lang, {}) or {}
        rounds = max(1, int(cfg.get("max_rounds", 3)))
        wait_s = float(cfg.get("adjust_wait_s", 3.0))
        meta = {"query": user_text, "rounds": [], "lang": lang}

        if self.vision is None or not self.vision.ping():
            meta["final_reply"] = (cfg.get("service_down", {}) or {}).get(lang, "")
            meta["service_down"] = True
            print("[visual] 视觉服务不可用", flush=True)
            return None, meta

        for rnd in range(1, rounds + 1):
            res = self.vision.identify()
            if res is None:
                meta["final_reply"] = (cfg.get("service_down", {}) or {}).get(lang, "")
                meta["service_down"] = True
                print("[visual] 视觉服务请求失败", flush=True)
                return None, meta
            res = xc_labels.refine(res)
            # Try a registered photo on the first inconclusive frame. At most one extra capture.
            if not meta.get("ref_checked") and (rnd==rounds or xc_labels.has_photo()):
                if not res.get("matched") and res.get("reason")!="conflicting_label":
                    meta["ref_checked"]=True
                    tick=time.monotonic()
                    res=xc_labels.last_attempt(res)
                    print("[visual] label check %.2fs"%(time.monotonic()-tick),flush=True)
            meta["rounds"].append({
                "source": res.get("source", "camera"),
                "round": rnd,
                "matched": bool(res.get("matched")),
                "condiment": res.get("condiment"),
                "name": res.get("name_zh" if lang == "zh" else "name_en", ""),
                "confidence": res.get("confidence", 0.0),
                "ocr_items": [it.get("text") for it in res.get("ocr_items", [])],
                "elapsed_ms": res.get("elapsed_ms"),
            })
            self._log_visual_round(meta, res)
            if res.get("matched"):
                meta["fact"] = True
                name = res.get("name_zh" if lang == "zh" else "name_en", "")
                ev_texts = " / ".join(
                    (e.get("ocr_text") or "")
                    for e in (res.get("evidence") or [])[:3])
                tmpl = ((cfg.get("fact_template", {}) or {}).get(lang) or "")
                try:
                    fact = tmpl.format(name=name or "?", texts=ev_texts or "—",
                                       conf=float(res.get("confidence") or 0.0),
                                       question=user_text)
                except (KeyError, IndexError, ValueError):
                    fact = (f"[视觉识别事实，仅供参考] 识别结果: {name}"
                            f"（瓶身文字: {ev_texts}）。这符合当前需要吗？"
                            f"用户问题: {user_text}")
                meta["matched_name"] = name
                meta["source"] = res.get("source", "camera")
                return fact, meta
            tip = prompts.get(f"round{rnd}", "")
            if tip and rnd < rounds:
                self.speaker.speak_text(tip)   # 阻塞播完; 麦克风处于丢弃模式
            elif rnd == rounds:
                meta["final_reply"] = ("I could not read the product name. Please tell me the type of seasoning."
                                       if lang == "en" else "我没看清品名，请直接告诉我这瓶是什么调料。")
            if rnd < rounds:
                time.sleep(wait_s)
        return None, meta

    def _log_visual_round(self, meta: dict, res: dict) -> None:
        """每轮识别原文/匹配/耗时 -> logs/visual_turns.jsonl，并打印到终端。"""
        _rnd = len(meta.get("rounds", []))
        _texts = " / ".join(
            str(it.get("text") or "") for it in (res.get("ocr_items") or [])) or "—"
        print(f"[visual] 第{_rnd}轮 新帧 匹配="
              f"{'是' if res.get('matched') else '否'} "
              f"名称={res.get('name_zh') or '—'} "
              f"source={res.get('source','camera')} "
              f"置信度={res.get('confidence') if res.get('source') not in ('photo','reference') else 'N/A'} "
              f"耗时={res.get('elapsed_ms')}ms OCR={_texts}", flush=True)
        try:
            path = self._abs("logs/visual_turns.jsonl")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "query": meta.get("query"),
                    "round": len(meta.get("rounds", [])),
                    "matched": bool(res.get("matched")),
                    "condiment": res.get("condiment"),
                    "source": res.get("source","camera"),
                    "name": res.get("name_zh"),
                    "confidence": res.get("confidence"),
                    "ocr_items": res.get("ocr_items"),
                    "timing": res.get("timing"),
                    "elapsed_ms": res.get("elapsed_ms"),
                }, ensure_ascii=False) + "\n")
        except Exception:
            pass

    # ------------------------------------------------------------------ #
    # 连续调料识别：播报使用同一个 StreamSpeaker；麦克风在播放期间丢弃，
    # 播放结束立刻恢复监听（半双工），视觉推理在视觉服务线程中从不暂停。
    def _speak_seasoning_text(self, text: str):
        if not text:
            return 0.0, True, ""
        self._drop.set()
        if self.stream:
            self.stream.clear()
        t0 = time.monotonic()
        ok = True
        err = ""
        try:
            self.speaker.speak_text(text)
        except Exception as exc:
            ok = False
            err = f"{type(exc).__name__}: {exc}"
            print(f"[seasoning] 播报失败: {err}", flush=True)
        dur = time.monotonic() - t0
        self._sleep(self.guard_ms / 1000.0)
        self.vad.reset()
        self._pending_pcm = []
        self._hist.clear()
        self._fed_total = 0
        if self.stream:
            self.stream.clear()
        self._drop.clear()
        return dur, ok, err

    def _speak_seasoning_announcement(self, ann: dict) -> None:
        text = str(ann.get("text") or "")
        cond = str(ann.get("condiment") or "")
        dur, ok, err = self._speak_seasoning_text(text)
        if ok:
            self.seasoning.mark_spoken(cond, dur, text)
            print(f"[seasoning] 已播报 {cond}（{dur:.2f}s）", flush=True)
        else:
            self.seasoning.mark_failed(cond, err)

    def run(self) -> None:
        print(
            f"[load] VAD {self.load_s['vad_s']}s | ASR {self.load_s['asr_s']}s | "
            f"中文 TTS {self.load_s['tts_s']}s | 英文预载 {self.load_s['english_s']}s | 合计 {self.load_s['total_s']}s",
            flush=True,
        )
        print(f"[mem] 语音模型加载后 RSS {rss_kb()} kB / HWM {peak_kb()} kB", flush=True)
        if self.reply_mode == "llm" and self.conv is not None:
            has_key = self.conv.client.has_key()
            print(f"[mode] llm（{self.conv.client.model} @ {self.conv.client.url}，"
                  f"{'流式分句合成' if self.llm_stream else '整段合成'}，"
                  f"密钥{'已设置' if has_key else '未设置'}）", flush=True)
            if not has_key:
                print("[mode] 未检测到 DEEPSEEK_API_KEY：每轮都会用本地兜底话术。", flush=True)
                print("[mode] 请在本终端 export DEEPSEEK_API_KEY='...' 后重新启动。", flush=True)
        else:
            print("[mode] echo（调试用模板复述，不调用大模型）", flush=True)
        if self.sink_latency_s is not None:
            print(f"[sink] 默认输出配置延迟 ≈ {self.sink_latency_s:.3f}s（估算）", flush=True)

        info = self.play_welcome()
        state = "缓存" if info["cached"] else f"新合成 {info['elapsed_s']:.2f}s"
        print(
            f"[welcome] {state}，音频 {info['duration_s']:.2f}s，"
            f"播放 {info['play_elapsed_s']:.2f}s",
            flush=True,
        )

        self._t0 = time.monotonic()
        self.stream = ParecStream(
            self.vad.sample_rate,
            latency_ms=int(self.capture_cfg.get("latency_msec", 20)),
            source=str(self.capture_cfg.get("source", "")),
            chunk_ms=int(self.capture_cfg.get("chunk_ms", 100)),
            max_chunks=int(self.capture_cfg.get("queue_chunks", 20)),
            drop_event=self._drop,
        )
        self.stream.start()
        print("[listen] 正在监听，说完一句会自动回答；Ctrl+C 退出", flush=True)
        try:
            while True:
                if self.seasoning is not None and self.seasoning.active:
                    busy = False
                    for obj in (self.vad, getattr(self.vad, "vad", None)):
                        for attr in ("is_speech_detected", "is_speech"):
                            value = getattr(obj, attr, False)
                            if callable(value):
                                try:
                                    value = value()
                                except TypeError:
                                    continue
                            if isinstance(value, bool) and value:
                                busy = True
                    if busy:
                        chunk = self.stream.get(timeout=0.1)
                        if chunk is not None:
                            self.feed(chunk)
                        continue
                    _notice = self.seasoning.tick()
                    if _notice:
                        self._speak_seasoning_text(_notice)
                        if hasattr(self.seasoning, "notice_done"):
                            self.seasoning.notice_done()
                    _ann = self.seasoning.take_announcement()
                    if _ann:
                        self._speak_seasoning_announcement(_ann)
                else:
                    self._xc_due()
                chunk = self.stream.get(timeout=0.5)
                if chunk is None:
                    continue
                self.feed(chunk)
        except KeyboardInterrupt:
            print("\n[exit] 收到 Ctrl+C，释放麦克风并退出", flush=True)
        finally:
            if self.seasoning is not None:
                try:
                    self.seasoning.close()
                except Exception:
                    pass
            if self.stream is not None:
                self.stream.stop()
            if hasattr(self.conv, "xc"):
                self.conv.xc.close()
            self._summary()

    def _summary(self) -> None:
        if not self.turns:
            return
        lat = [t.latency_s for t in self.turns]
        print(
            f"[summary] 共 {len(self.turns)} 轮；说完→回答 平均 {sum(lat)/len(lat):.2f}s，"
            f"范围 {min(lat):.2f}–{max(lat):.2f}s；HWM {peak_kb()} kB",
            flush=True,
        )


# ---------------------------------------------------------------------- #
def _main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="VAD+ASR+TTS 半双工语音闭环")
    ap.add_argument("--config", default=None, help="配置文件（默认 config/voice_assistant.yaml）")
    ap.add_argument("--welcome-only", action="store_true", help="只生成/播放欢迎语后退出")
    ap.add_argument("--mode", choices=["llm", "echo"], default=None,
                    help="覆盖配置里的 reply_mode：llm=DeepSeek，echo=模板复述")
    ap.add_argument("--lang", choices=["zh", "en"], default=None,
                    help="启动语言：zh=中文（默认），en=英文")
    args = ap.parse_args(argv)

    if args.lang:
        current().set(args.lang)
    assistant = VoiceAssistant(args.config, reply_mode=args.mode)
    if args.welcome_only:
        info = assistant.play_welcome()
        print(f"[welcome] {info}")
        return 0
    assistant.run()
    return 0


if __name__ == "__main__":
    sys.exit(_main())
