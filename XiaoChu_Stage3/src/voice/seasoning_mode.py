# -*- coding: utf-8 -*-
"""seasoning_mode — 语音助手内的连续调料识别模式（无硬件依赖）。

职责：
  - 中英文语音开启/退出指令匹配（本地规则，不调用 DeepSeek）；
  - 管理到视觉服务的连续推理事件流（复用已加载的 BPU OCR / 相机）；
  - 复用 continuous.py 的 StabilityTracker / AnnouncementScheduler / RunStats，
    实现 5/3 投票、同一瓶只播一次、离场 2s 后可重播、单槽待播报、TTL 过期；
  - 记录带时间戳的 events.jsonl / dashboard.log / summary.json。

TTS 不在这里：播报由 VoiceAssistant 用同一个 StreamSpeaker 执行，
因此不会出现第二个 TTS 进程，也不会抢占麦克风。
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import threading
import time
import unicodedata
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import yaml

try:  # 包内导入 / 直接脚本导入都可用
    from .vision_client import VisionStream
except ImportError:  # pragma: no cover
    from vision_client import VisionStream


# --------------------------------------------------------------------------- #
# 默认文案（与 continuous.py 的调料播报文案保持一致；问候/退出为语音模式专用）
# --------------------------------------------------------------------------- #
DEFAULT_TEXTS: Dict[str, Dict[str, str]] = {
    "greeting": {
        "zh": ("好的！请把调料一瓶一瓶拿给我看，"
               "我会告诉你它们是什么，以及它们的用途。"),
        "en": ("Sure! Please show me the seasonings one by one. "
               "I'll tell you what they are and how to use them."),
    },
    "exit_reply": {
        "zh": "好的，调料识别已结束。",
        "en": "You're welcome! Seasoning recognition has ended.",
    },
    "unavailable": {
        "zh": "调料识别功能暂时不可用，我们先继续正常对话吧。",
        "en": ("Seasoning recognition is not available right now. "
               "Let's go back to our conversation."),
    },
}

DEFAULT_ENTER_ZH = [
    "帮我识别一下这些调料", "帮我识别一下这些调味料",
    "帮我识别这些调料", "帮我识别这些调味料",
    "帮我看看这些调料", "帮我看看这些调味料",
    "帮我认识一下这些调料", "帮我认识一下这些调味料",
    "帮我认一下这些调料", "帮我认一下这些调味料",
    "开始识别调料", "开始识别调味料",
    "开启调料识别", "开启调味料识别",
    "进入调料识别模式", "进入连续识别模式",
    "开始连续识别", "开始连续调料识别",
    "我想认识一下这些调料", "我想认识一下这些调味料",
    "我想认识这些调料", "我想认识这些调味料",
    "识别一下这些调料", "识别一下这些调味料",
]

DEFAULT_ENTER_EN = [
    "can you help me identify these seasonings",
    "help me identify these seasonings",
    "can you tell me what these seasonings are",
    "let s identify some seasonings",
    "start seasoning recognition",
    "start identifying seasonings",
    "enter seasoning recognition mode",
    "i want to learn about these seasonings",
    "can you help me identify these condiments",
    "help me identify these condiments",
    "can you help me identify these sauces",
    "help me identify these sauces",
    "identify these seasonings",
]

DEFAULT_EXIT_ZH = [
    "识别结束", "结束识别", "停止识别", "退出识别", "退出识别模式",
    "不用识别了", "好了谢谢", "好了就这些", "就这些了", "可以了谢谢",
    "返回对话模式",
]

DEFAULT_EXIT_EN = [
    "that s all", "that s it", "that s enough",
    "thank you that s all", "stop recognition", "stop identifying",
    "stop scanning", "exit recognition mode", "exit seasoning recognition",
    "go back to normal mode", "im done", "we re done",
]


def normalize_lang(lang: Optional[str]) -> str:
    return "zh" if str(lang or "").lower().startswith("zh") else "en"


def normalize_text(text: str) -> str:
    """统一大小写/全半角/标点，供中英文关键词匹配。"""
    s = unicodedata.normalize("NFKC", str(text or "")).lower()
    s = s.replace("’", "").replace("‘", "").replace("'", "")
    s = re.sub(r"[^0-9a-z\u4e00-\u9fff]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _compact(s: str) -> str:
    return re.sub(r"\s+", "", s)


_CONTINUOUS_CACHE = {}


def _load_continuous(root: Path):
    """按文件路径加载 continuous.py，绕开 condiment_reader/__init__ 的硬件依赖。"""
    path = Path(root) / "src" / "condiment_reader" / "continuous.py"
    key = str(path.resolve())
    if key in _CONTINUOUS_CACHE:
        return _CONTINUOUS_CACHE[key]
    spec = importlib.util.spec_from_file_location(
        "_seasoning_continuous", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 {path}")
    mod = importlib.util.module_from_spec(spec)
    # dataclasses 在 exec 期间需要能从 sys.modules 找到本模块
    sys.modules["_seasoning_continuous"] = mod
    spec.loader.exec_module(mod)
    _CONTINUOUS_CACHE[key] = mod
    return mod


if __package__:
    from . import xc_spice as spices
else:
    import xc_spice as spices

class SeasoningIntent:
    """本地关键词/规则匹配：进入/退出连续识别模式。"""

    def __init__(self, config_path: Optional[str] = None,
                 voice_cfg: Optional[dict] = None) -> None:
        cfg = voice_cfg
        if cfg is None:
            cfg = {}
            if config_path:
                with open(config_path, "r", encoding="utf-8") as f:
                    full = yaml.safe_load(f) or {}
                cfg = full.get("voice_mode") or {}
        enter = cfg.get("enter_intents") or {}
        exit_ = cfg.get("exit_intents") or {}
        self._enter_zh = [normalize_text(p) for p in
                          (enter.get("zh") or DEFAULT_ENTER_ZH)]
        self._enter_en = [normalize_text(p) for p in
                          (enter.get("en") or DEFAULT_ENTER_EN)]
        self._exit_zh = [normalize_text(p) for p in
                         (exit_.get("zh") or DEFAULT_EXIT_ZH)]
        self._exit_en = [normalize_text(p) for p in
                         (exit_.get("en") or DEFAULT_EXIT_EN)]

    @staticmethod
    def _hit(text: str, patterns: List[str], chinese: bool) -> bool:
        if not text:
            return False
        probe = _compact(text) if chinese else text
        for p in patterns:
            p = _compact(p) if chinese else p
            if p and p in probe:
                return True
        return False

    def is_enter(self, text: str) -> bool:
        if spices.NEG.search(spices.clean(text)):
            return False
        if spices.enter(text):
            return True
        t = normalize_text(text)
        if (self._hit(t, self._enter_zh, True)
                or self._hit(t, self._enter_en, False)):
            return True
        # 容错兜底：允许 ASR 少量换词/漏字，但仍要求“这些 + 调料 + 识别类动词”，
        # 不会把“这是什么调料？”这种单次识别问题误判成连续模式。
        zh = _compact(t)
        if ("这些" in zh
                and any(k in zh for k in ("调料", "调味料", "佐料"))
                and any(v in zh for v in ("识别", "认识", "看看", "认一下"))):
            return True
        if ("identify" in t
                and ("these" in t or "some" in t)
                and any(k in t for k in ("seasoning", "condiment", "sauce"))):
            return True
        return False

    def is_exit(self, text: str) -> bool:
        t = normalize_text(text)
        return (self._hit(t, self._exit_zh, True)
                or self._hit(t, self._exit_en, False))


class SeasoningMode:
    """连续识别模式控制器（不直接发声）。"""

    def __init__(self, root: Path, config_path: Optional[str] = None,
                 lang: str = "en",
                 stream_factory: Optional[Callable[[str, dict], object]] = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.root = Path(root)
        self.config_path = Path(config_path) if config_path else (
            self.root / "config" / "continuous_seasoning.yaml")
        with open(self.config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f) or {}
        vm = self.cfg.get("voice_mode") or {}
        self.enabled = bool(vm.get("enabled", True))
        self.lang = normalize_lang(lang)
        self.intent = SeasoningIntent(str(self.config_path), vm)
        self._texts = {}
        for key, defaults in DEFAULT_TEXTS.items():
            got = (vm.get(key) or {}) if isinstance(vm.get(key), dict) else {}
            self._texts[key] = {
                "zh": got.get("zh") or defaults["zh"],
                "en": got.get("en") or defaults["en"],
            }

        self.window_size = int(self.cfg.get("window_size", 5))
        self.min_votes = int(self.cfg.get("min_votes", 3))
        self.clear_after_s = float(self.cfg.get("clear_after_s", 2.0))
        self.pending_ttl_s = float(self.cfg.get("pending_ttl_s", 6.0))
        self.confirm_hold = int(self.cfg.get("confirm_hold", 2))
        self.max_frame_age_s = float(self.cfg.get("max_frame_age_s", 1.0))
        self.stats_interval_s = float(vm.get("stats_interval_s", 1.0))
        self.log_dir = str(self.root / str(vm.get(
            "log_dir", "logs/seasoning_mode")))
        self.sock_path = str(self.root / str(vm.get(
            "socket", "runtime/vision.sock")))

        self._continuous = _load_continuous(self.root)
        self._stream_factory = stream_factory
        self._clock = clock
        self._lock = threading.RLock()

        self._active = False
        self._stream = None
        self._tracker = None
        self._scheduler = None
        self._stats = None
        self._remote_stats: Dict[str, object] = {}
        self._speaking = False
        self._last_stats_at = 0.0
        self._start_wall = 0.0
        self._t0_mono = 0.0
        self._session_dir: Optional[str] = None
        self._events_fp = None
        self._dashboard_fp = None
        self._announcements: List[dict] = []
        self.inferences_seen = 0
        self._last_inference_at = 0.0

    # ------------------------------------------------------------------ #
    # 文案
    def text(self, key: str, lang: Optional[str] = None) -> str:
        lg = normalize_lang(lang or self.lang)
        return self._texts.get(key, {}).get(lg, "")

    def greeting(self, lang: Optional[str] = None) -> str:
        return self.text("greeting", lang)

    def exit_reply(self, lang: Optional[str] = None) -> str:
        return self.text("exit_reply", lang)

    def unavailable(self, lang: Optional[str] = None) -> str:
        return self.text("unavailable", lang)

    @property
    def active(self) -> bool:
        with self._lock:
            return self._active

    @property
    def scheduler(self):
        return self._scheduler

    @property
    def tracker(self):
        return self._tracker

    @property
    def session_dir(self) -> Optional[str]:
        return self._session_dir

    # ------------------------------------------------------------------ #
    # 生命周期
    def enter(self, lang: Optional[str] = None) -> Tuple[bool, str]:
        """打开连续推理事件流；失败不抛异常，由调用方播报不可用提示。"""
        with self._lock:
            if self._active:
                return True, "already_active"
            if not self.enabled:
                return False, "disabled"
            self.lang = normalize_lang(lang or self.lang)
            c = self._continuous
            self._tracker = c.StabilityTracker(
                window_size=self.window_size, min_votes=self.min_votes,
                clear_after_s=self.clear_after_s)
            self._scheduler = c.AnnouncementScheduler(
                pending_ttl_s=self.pending_ttl_s,
                confirm_hold=self.confirm_hold)
            self._stats = c.RunStats()
            self._remote_stats = {}
            self._announcements = []
            self._speaking = False
            self.inferences_seen = 0
            self._last_inference_at = 0.0

            params = {"max_frame_age_s": self.max_frame_age_s,
                      "guided": getattr(self, "guided", False)}
            try:
                if self._stream_factory is not None:
                    stream = self._stream_factory(self.sock_path, params)
                else:
                    stream = VisionStream(self.sock_path, params)
                ok = bool(stream.open())
            except Exception as exc:
                print(f"[seasoning] 视觉流打开失败: {type(exc).__name__}: {exc}",
                      flush=True)
                ok = False
                stream = None
            if not ok:
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
                self._tracker = self._scheduler = self._stats = None
                return False, "vision_unavailable"
            if not getattr(stream, "camera_ready", True):
                # 视觉服务进程在，但没有相机画面：不要进入“永远沉默”的模式
                try:
                    stream.close()
                except Exception:
                    pass
                self._tracker = self._scheduler = self._stats = None
                return False, "camera_not_ready"

            self._stream = stream
            self._active = True
            self._start_wall = time.time()
            self._t0_mono = self._clock()
            self._last_stats_at = 0.0
            self._open_session_log()
            self._log_event(
                "session_start",
                language=self.lang,
                window_size=self.window_size,
                min_votes=self.min_votes,
                clear_after_s=self.clear_after_s,
                pending_ttl_s=self.pending_ttl_s,
                confirm_hold=self.confirm_hold,
                max_frame_age_s=self.max_frame_age_s,
            )
            print(f"[seasoning] 连续识别已开启 lang={self.lang} "
                  f"log={self._session_dir}", flush=True)
            return True, ""

    def exit(self, reason: str = "voice") -> None:
        with self._lock:
            if not self._active and self._stream is None:
                return
            self._active = False
            self._speaking = False
            stream = self._stream
            self._stream = None
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
            self._log_event("session_stop", reason=reason,
                            total_inferences=(self._stats.total_inferences
                                              if self._stats else 0),
                            total_errors=(self._stats.total_errors
                                          if self._stats else 0))
            self._write_summary(reason)
            if self._scheduler is not None:
                self._scheduler.reset()
            if self._tracker is not None:
                self._tracker.reset()
            self._close_logs()
            print(f"[seasoning] 连续识别已结束 reason={reason}", flush=True)

    def close(self) -> None:
        self.exit(reason="shutdown")

    # ------------------------------------------------------------------ #
    # 事件处理
    def poll(self, limit: int = 500) -> int:
        with self._lock:
            active = self._active
            stream = self._stream
        if not active or stream is None:
            return 0
        n = 0
        while n < limit:
            ev = stream.poll(0.0)
            if ev is None:
                break
            self._handle_event(ev)
            n += 1
        return n

    def _handle_event(self, ev: dict) -> None:
        kind = str(ev.get("event") or "")
        # 视觉服务事件带系统单调时钟；用它而不是“消费事件的时刻”，
        # 避免播报期间积压的事件在播放结束后被算成高 FPS。
        now = float(ev.get("ts_mono") or self._clock())
        if kind == "inference":
            self._last_inference_at = now
            key = ev.get("condiment") if ev.get("matched") else None
            if self._tracker is None or self._scheduler is None:
                return
            result = self._tracker.observe(key, now)
            if getattr(self, "guided", False):
                self._vote(result)
            if result.gap_cleared:
                self._scheduler.reset()
                self._log_event("state_cleared",
                                reason="no_seasoning_for_s",
                                seconds=self.clear_after_s)
            event = None if getattr(self, "guided", False) else self._scheduler.update(
                result.confirmed, result.votes, now)
            if event == "pending":
                self._log_event("announce_pending",
                                condiment=result.confirmed,
                                votes=result.votes)
            elif event == "replaced":
                self._log_event("announce_replaced",
                                condiment=result.confirmed,
                                votes=result.votes)
            elif event == "expired":
                self._log_event("announce_expired")
            items = ev.get("ocr_items") or []
            ocr_text = " | ".join(
                str(it.get("text") or "") for it in items[:4]
                if it.get("text"))
            if self._stats is not None:
                self._stats.record_inference(
                    float(ev.get("latency_ms") or 0.0), key, ocr_text,
                    name_en=ev.get("name_en", "") or "",
                    name_zh=ev.get("name_zh", "") or "",
                    confirmed=result.confirmed, now=now)
            self.inferences_seen += 1
            self._log_event(
                "inference",
                seq=ev.get("seq"),
                attempt_id=ev.get("attempt_id"),
                latency_ms=ev.get("latency_ms"),
                matched=bool(ev.get("matched")),
                condiment=key,
                name_en=ev.get("name_en", ""),
                name_zh=ev.get("name_zh", ""),
                confidence=ev.get("confidence"),
                votes=result.votes,
                confirmed=result.confirmed,
                ocr_text=ocr_text,
                timing=ev.get("timing") or {},
                capture_age_ms=ev.get("capture_age_ms"),
                infer_fps=ev.get("infer_fps"),
                capture_fps=ev.get("capture_fps"),
            )
        elif kind == "stats":
            self._remote_stats.update(ev)
            self._log_event("stats", **ev)
        elif kind == "stale":
            if self._stats is not None:
                self._stats.note_stale()
            self._log_event("stale_frame", **ev)
        elif kind == "error":
            if self._stats is not None:
                self._stats.note_error()
            self._log_event("inference_error", **ev)
        elif kind == "started":
            self._log_event("stream_started", **ev)

    def tick(self) -> Optional[str]:
        """主循环每次调用：收事件、处理过期、打印真实指标。

        返回非 None 表示视觉流意外断开，调用方应播报该提示（模式已自动退出）。
        """
        self.poll()
        with self._lock:
            if not self._active:
                return None
            stream = self._stream
            if stream is not None and not stream.alive:
                text = self.unavailable()
                self.exit(reason="vision_lost")
                return text
        now = self._clock()
        # 相机中途断开 / BPU 无法出结果：没有新的推理事件，安全回退普通对话
        if self._stats is not None:
            stalled = (self._stats.total_inferences > 0
                       and now - self._last_inference_at > 5.0)
            never = (self._stats.total_inferences == 0
                     and now - self._t0_mono > 8.0)
            if stalled or never:
                text = self.unavailable()
                self.exit(reason="no_inference")
                return text
        if self._scheduler is not None and self._scheduler.expire(now):
            self._log_event("announce_expired")
        if now - self._last_stats_at >= self.stats_interval_s:
            self._last_stats_at = now
            snap = self.snapshot(now)
            line = self.format_stats(snap)
            print(line, flush=True)
            self._write_dashboard(line)
        return None

    # ------------------------------------------------------------------ #
    # 播报（由 VoiceAssistant 实际发声）
    def take_announcement(self) -> Optional[dict]:
        with self._lock:
            if not self._active or self._speaking:
                return None
            if self._scheduler is None:
                return None
            item = self._scheduler.take()
            if item is None:
                return None
            text = self._continuous.announce_text(self.lang, item.condiment)
            if not text:
                self._scheduler.mark_failed(item.condiment)
                self._log_event("announce_skipped",
                                condiment=item.condiment,
                                reason="no_phrase")
                return None
            self._speaking = True
            return {
                "condiment": item.condiment,
                "text": text,
                "votes": item.votes,
                "language": self.lang,
            }

    def mark_spoken(self, condiment: str, duration_s: float = 0.0,
                    text: str = "") -> None:
        with self._lock:
            self._speaking = False
            if self._scheduler is not None:
                self._scheduler.mark_done(condiment)
            self._announcements.append({
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                "kind": "condiment",
                "condiment": condiment,
                "text": text,
                "duration_s": round(float(duration_s), 2),
                "language": self.lang,
            })
            self._log_event("announced", condiment=condiment,
                            text=text, duration_s=round(float(duration_s), 2),
                            language=self.lang)

    def mark_failed(self, condiment: str, error: str = "") -> None:
        with self._lock:
            self._speaking = False
            if self._scheduler is not None:
                self._scheduler.mark_failed(condiment)
            self._log_event("announce_error", condiment=condiment,
                            error=error)

    def on_language(self, lang: str) -> None:
        with self._lock:
            self.lang = normalize_lang(lang)
            # 旧语言的待播报内容立即丢弃；已播报去重状态保留
            if self._scheduler is not None:
                clear = getattr(self._scheduler, "clear_pending", None)
                if clear is not None:
                    clear()
            self._log_event("language_changed", language=self.lang)

    # ------------------------------------------------------------------ #
    # 指标
    def snapshot(self, now: Optional[float] = None) -> dict:
        now = self._clock() if now is None else float(now)
        r = self._stats
        sched = self._scheduler
        pending = sched.pending if sched is not None else None
        return {
            "running_s": r.running_s(now) if r is not None else 0.0,
            "running_hms": format_hms(r.running_s(now) if r else 0.0),
            "capture_fps": self._remote_stats.get("capture_fps"),
            "infer_fps": r.infer_fps(now) if r is not None else None,
            "total_inferences": r.total_inferences if r is not None else 0,
            "total_errors": r.total_errors if r is not None else 0,
            "stale_frames": r.stale_frames if r is not None else 0,
            "latency_ms": r.last_latency_ms if r is not None else None,
            "avg_latency_ms": r.avg_latency_ms() if r is not None else None,
            "recognized_text": r.last_ocr_text if r is not None else "",
            "detected_key": r.last_key if r is not None else None,
            "detected_name_en": r.last_name_en if r is not None else "",
            "detected_name_zh": r.last_name_zh if r is not None else "",
            "confirmed": r.last_confirmed if r is not None else None,
            "audio_status": "SPEAKING" if self._speaking else "IDLE",
            "pending": pending.condiment if pending is not None else None,
            "announced": sched.announced if sched is not None else None,
            "bpu_ratio": self._remote_stats.get("bpu_ratio"),
            "bpu_freq_mhz": self._remote_stats.get("bpu_freq_mhz"),
            "cpu_percent": self._remote_stats.get("cpu_percent"),
            "temp_c": self._remote_stats.get("temp_c"),
            "language": self.lang,
        }

    @staticmethod
    def format_stats(snap: dict) -> str:
        def num(v, unit="", digits=1):
            if v is None:
                return "N/A"
            try:
                return f"{float(v):.{digits}f}{unit}"
            except (TypeError, ValueError):
                return "N/A"

        key = snap.get("detected_key")
        name_zh = snap.get("detected_name_zh") or ""
        name_en = snap.get("detected_name_en") or ""
        name = (name_zh if snap.get("language") == "zh" else name_en) or key
        return (
            f"[seasoning] Running Time {snap.get('running_hms') or '00:00:00'} | "
            f"Recognized Text {snap.get('recognized_text') or 'N/A'} | "
            f"Detected Seasoning {name or 'N/A'}\n"
            f"  Inference Latency {num(snap.get('latency_ms'))} ms | "
            f"Actual Inference FPS {num(snap.get('infer_fps'), digits=2)} | "
            f"Total Inference Count {snap.get('total_inferences', 0)}\n"
            f"  Audio Playback {snap.get('audio_status') or 'IDLE'} | "
            f"Camera Capture FPS {num(snap.get('capture_fps'), digits=2)} | "
            f"BPU Usage {num(snap.get('bpu_ratio'), '%')} | "
            f"CPU Usage {num(snap.get('cpu_percent'), '%')} | "
            f"Board Temp {num(snap.get('temp_c'), 'C')}"
        )

    # ------------------------------------------------------------------ #
    # 日志
    def _open_session_log(self) -> None:
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(self._start_wall))
        self._session_dir = os.path.join(
            self.log_dir, f"{stamp}_lang_{self.lang}")
        os.makedirs(self._session_dir, exist_ok=True)
        self._events_fp = open(os.path.join(self._session_dir, "events.jsonl"),
                               "a", encoding="utf-8")
        self._dashboard_fp = open(
            os.path.join(self._session_dir, "dashboard.log"),
            "a", encoding="utf-8")

    def _close_logs(self) -> None:
        for name in ("_events_fp", "_dashboard_fp"):
            fp = getattr(self, name, None)
            if fp is not None:
                try:
                    fp.flush()
                    fp.close()
                except Exception:
                    pass
                setattr(self, name, None)

    def _log_event(self, kind: str, **fields) -> None:
        fp = self._events_fp
        if fp is None:
            return
        now = self._clock()
        payload = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "running_s": round(max(0.0, now - self._t0_mono), 2),
            "kind": kind,
        }
        payload.update(fields)
        try:
            fp.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
            fp.flush()
        except Exception:
            pass

    def _write_dashboard(self, line: str) -> None:
        fp = self._dashboard_fp
        if fp is None:
            return
        try:
            fp.write(time.strftime("%Y-%m-%d %H:%M:%S") + " " + line + "\n")
            fp.flush()
        except Exception:
            pass

    def _write_summary(self, reason: str) -> None:
        if not self._session_dir:
            return
        snap = self.snapshot()
        payload = {
            "started": time.strftime("%Y-%m-%d %H:%M:%S",
                                     time.localtime(self._start_wall)),
            "ended": time.strftime("%Y-%m-%d %H:%M:%S"),
            "duration_s": round(time.time() - self._start_wall, 1)
            if self._start_wall else 0.0,
            "language": self.lang,
            "reason": reason,
            "window_size": self.window_size,
            "min_votes": self.min_votes,
            "clear_after_s": self.clear_after_s,
            "pending_ttl_s": self.pending_ttl_s,
            "confirm_hold": self.confirm_hold,
            "max_frame_age_s": self.max_frame_age_s,
            "total_inferences": snap.get("total_inferences", 0),
            "total_errors": snap.get("total_errors", 0),
            "stale_frames": snap.get("stale_frames", 0),
            "announcements": list(self._announcements),
            "final_snapshot": snap,
        }
        try:
            with open(os.path.join(self._session_dir, "summary.json"),
                      "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
        except Exception:
            pass


def format_hms(seconds: Optional[float]) -> str:
    try:
        total = int(max(0.0, float(seconds or 0.0)))
    except (TypeError, ValueError):
        return "00:00:00"
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"



class BottleMode(SeasoningMode):
    """Voice-controlled rounds. All transitions run on the audio loop."""
    guided = True
    SKIP = ("跳过|跳过这个|这瓶算了|算了吧|不识别了|不识别这个了|换一个|算了下一瓶|那就下一瓶|"
            "skip|skip this one|skip it|forget this one|lets skip this one|never mind|lets move on")
    NEXT = ("这个呢|这个是什么|那这个呢|这一瓶呢|这瓶呢|下一瓶|再看看这个|帮我看看这个|"
            "看一下这个|这个是什么调料|再识别一下|继续识别|换一瓶|那下一瓶呢|那再下一瓶|"
            "这是什么|这是什么调料|那下一瓶是什么|下一瓶是什么|再试一次|"
            "what about this bottle|what about this|what about this one|how about this|how about this one|"
            "whats this|what is this|and this one|what about the next one|next one|"
            "next bottle|lets try another one|can you identify this one|"
            "can you check this one|try this one|try again|what is this one|this one")
    HINTS = (
        ("我没看清标签，可以把瓶子拿近一点吗？",
         "Could you bring the label a little closer?"),
        ("请稍微转一下瓶子，让标签正对着我。",
         "Could you turn the label toward me?"),
        ("抱歉，这瓶我没认出来。我们看看下一瓶吧。",
         "Sorry, I couldn't identify this one. Let's try the next bottle."))

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        opts = self.cfg.get("voice_mode") or {}
        self.window_s = max(1., float(opts.get("attempt_s", 3.)))
        self.adjust_s = max(0., float(opts.get("adjust_s", 2.)))
        self.state = "OFF"
        self.token = self.bottle = self.attempt = self.votes = 0
        self.fault = False
        self.answer = None
        self.outcome = ""
        self.frames = 0

    def greeting(self, lang=None):
        return ("好的，请把第一瓶调料拿给我看。" if (lang or self.lang) == "zh"
                else "Sure! Show me the first bottle.")

    def enter(self, lang=None):
        if self.active:
            return True, "already_active"
        ok, why = super().enter(lang)
        if ok:
            self.bottle = 0
            self.fault = False
            self.state = "WAITING"
            self.begin(True)
        return ok, why

    def _gate(self, token):
        try:
            self._stream.set_attempt(token)
        except (OSError, AttributeError) as exc:
            self.fault = True
            self._log_event("control_error", error=str(exc))

    def finish(self, result):
        if self.state in ("WAITING", "OFF"):
            return
        if self.state == "SCANNING":
            self._gate(0)
        self._log_event("bottle_end", bottle=self.bottle, attempt=self.attempt,
                        result=result, condiment=self.answer,
                        duration_s=round(self._clock()-self.started, 3))
        self.state, self.outcome = "WAITING", result
        self._scheduler.reset()
        self._tracker.reset()
        self.answer = None

    def exit(self, reason="voice"):
        self._spice_last = self._spice_question = None
        if self.active:
            self.finish(reason)
        self.state = "OFF"
        super().exit(reason)

    def begin(self, first=False):
        self._spice_last = self._spice_question = None
        self.finish("replaced")
        self.bottle += 1
        self.started = self._clock()
        self.attempt = self.frames = self.votes = 0
        self.answer = None
        self.outcome = ""
        self.state = "FIRST" if first else "READY"
        self.due = self.started
        self._log_event("bottle_start", bottle=self.bottle)

    def command(self, text):
        return spices.respond(self,text,self._legacy_command)

    def _legacy_command(self, text):
        t = _compact(normalize_text(text))
        t = re.sub(r"^(?:xiaochu|小厨|please|请)", "", t)
        t = re.sub(r"(?:please|谢谢)$", "", t)
        if t and t in {_compact(x) for x in self.SKIP.split("|")}:
            self.finish("skipped")
            self._spice_last = None
            return "好的，我们看下一瓶。" if self.lang == "zh" else "Okay, let's move on."
        if t and t in {_compact(x) for x in self.NEXT.split("|")}:
            self.begin()
        return ""

    def on_language(self, lang):
        super().on_language(lang)
        if self.state == "SCANNING":
            self._gate(0)
            self.attempt -= 1
            self.state = "FIRST"
        elif self.state == "ADJUST":
            self.state = "FIRST"

    def _scan(self, now):
        self.token += 1
        self.attempt += 1
        self.state = "SCANNING"
        self.frames = self.votes = self.seq = 0
        self._scheduler.reset()
        self._tracker = spices.LabelWindow(self._tracker)
        # XC_VOTE_TIME_V2: preserve normal speed, wait longer for slow frames.
        self.normal_due = now + self.window_s
        self.deadline = now + max(self.window_s, 9.0)
        self._gate(self.token)
        self._log_event("scan", bottle=self.bottle, attempt=self.attempt, token=self.token)
        print(f"[bottle {self.bottle}] Identifying... {self.attempt}/3", flush=True)

    def _handle_event(self, ev):
        if ev.get("event") != "inference":
            return super()._handle_event(ev)
        if self.state != "SCANNING" or ev.get("attempt_id") != self.token:
            return
        seq = int(ev.get("seq") or 0)
        stamp = ev.get("ts_mono", self._clock())
        if seq <= self.seq or stamp > self.deadline or self._clock()-stamp > self.max_frame_age_s:
            return
        self.seq = seq
        self.frames += 1
        if ev.get("reason") == "conflict":
            self._tracker.reset()
        super()._handle_event(ev)
        label = ev.get("condiment") if ev.get("matched") else "-"
        print(f"[bottle {self.bottle}] frame={self.frames} candidate={label} votes={self.votes}/{self.min_votes} state={self.state}", flush=True)

    def _vote(self, result):
        self.votes = result.votes
        if result.confirmed and spices.announce(self.lang, result.confirmed):
            self.answer = result.confirmed
            self.state = "FOUND"
            self._gate(0)

    def _lost(self):
        msg = self.unavailable()
        self.exit("vision_lost")
        return msg

    def tick(self):
        if not self.active:
            return
        self.poll()
        if self.fault or not self._stream.alive:
            return self._lost()
        now = self._clock()
        if self.state == "FIRST":
            self.state, self.due = "ADJUST", now+self.adjust_s
        if self.state in ("READY", "ADJUST") and now >= self.due:
            self._scan(now)
            if self.fault:
                return self._lost()
        if self.state == "SCANNING" and (now >= self.deadline or
                (now >= self.normal_due and self.frames >= max(5, self.min_votes))):
            if not self.frames:
                return self._lost()
            # Generic labels can only be confirmed at the end of a scan.
            if now < self.deadline and self.frames == self._tracker.window_size and self._tracker.pending_detail():
                return
            self._vote(self._tracker.result(final=True))
            if self.state == "FOUND":
                return
            self._gate(0)
            self._log_event("miss", bottle=self.bottle, attempt=self.attempt, frames=self.frames)
            msg = self.HINTS[self.attempt-1][int(self.lang == "en")]
            if self.attempt == 3:
                self.finish("failed")
            else:
                self.state = "HINT"
            return msg
        if now-self._last_stats_at >= self.stats_interval_s:
            self._last_stats_at = now
            snap = self.snapshot(now)
            line = (f"[bottle {self.bottle}] {self.state} {self.outcome} "
                    f"attempt={self.attempt}/3 votes={self.votes}/{self.min_votes}\n")
            if self.state == "WAITING":
                line += "Waiting for your next question... votes paused\n"
            r=self._remote_stats
            if "live_s" in r:
                state="LIVE" if now-r["ts_mono"]<=3 else "STALE"
                line+=f"[OCR {state}] {r['live_s']}s | background={r['background']} | max gap={r['longest_gap_s']}s | errors={r['total_errors']}\n"
            line += self.format_stats(snap)
            print(line, flush=True)
            self._write_dashboard(line)

    def snapshot(self, now=None):
        s = super().snapshot(now)
        s.update(bottle=self.bottle, attempt=self.attempt, state=self.state,
                 outcome=self.outcome, votes=self.votes)
        # XC_LIVE_V3. Use service counters including frames outside spoken requests.
        r=self._remote_stats
        if "live_s" in r:
            s.update(total_inferences=r["total_inferences"],infer_fps=r["live_fps"],
                     latency_ms=r["live_ms"],total_errors=r.get("total_errors",0))
            if self._clock()-r["ts_mono"]>3:
                for k in ("infer_fps","latency_ms","bpu_ratio","cpu_percent","temp_c","capture_fps"):
                    s[k]=None
        if not self.frames or self.state in ("FIRST","READY","ADJUST","WAITING"):
            for k in ("recognized_text","detected_key","detected_name_en","detected_name_zh","confirmed"):
                s[k] = None
        return s

    def notice_done(self):
        if self.state == "HINT":
            self.state = "ADJUST"
            self.due = self._clock()+self.adjust_s

    def take_announcement(self):
        if not self.active or self.state != "FOUND":
            return None
        self.state = "SPEAKING"
        print(f"[bottle {self.bottle}] TTS requested: {self.answer}", flush=True)
        self._speaking = True
        return dict(condiment=self.answer, language=self.lang, votes=self.votes,
                    text=spices.announce(self.lang, self.answer))

    def mark_spoken(self, condiment, duration_s=0., text=""):
        super().mark_spoken(condiment, duration_s, text)
        self.finish("success")
        self._spice_last = condiment

    def mark_failed(self, condiment, error=""):
        super().mark_failed(condiment, error)
        self.finish("audio_error")
