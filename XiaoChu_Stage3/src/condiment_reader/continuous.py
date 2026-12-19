# -*- coding: utf-8 -*-
"""continuous.py — 连续调料识别核心逻辑（纯标准库, 无硬件依赖）。

分层:
  StabilityTracker      最近 N 次推理投票, >= M 次同一种调料才确认(默认 5/3)
  AnnouncementScheduler 去重 / 只保留最新待播报 / TTL 过期
  SeasoningAnnouncer    独立播报线程, 单槽待播报, 绝不阻塞推理线程
  RunStats              推理计数 / 延迟 / 实际推理 FPS

本模块只依赖标准库, 离线单测可直接导入(不加载 cv2 / hbm_runtime / rclpy)。
真实 BPU 推理由外部注入的 infer_fn 提供(tools/continuous_seasoning.py 用
CondimentAssist.identify), 因此这里不出现任何伪造识别结果。
"""

from __future__ import annotations

import collections
import threading
import time
from dataclasses import dataclass
from typing import Callable, Deque, Dict, Optional

# --------------------------------------------------------------------------- #
# 本地预设播报文本(不调用任何大语言模型)
# --------------------------------------------------------------------------- #
PHRASES_EN: Dict[str, str] = {
    "greeting": "Sure! Please show me your seasonings one by one.",
    "soy_light": ("This is light soy sauce. It is mainly used for "
                  "seasoning and enhancing flavor."),
    "soy_dark": ("This is dark soy sauce. It is mainly used "
                 "to add color to dishes."),
    "cooking_wine": ("This is cooking wine. It helps reduce "
                     "unwanted odors in meat and seafood."),
    "sesame_oil": ("This is sesame oil. It adds a rich, "
                   "nutty aroma to your dishes."),
    "rice_vinegar": ("This is rice vinegar. It adds a mild "
                     "and pleasant acidity to your dishes."),
}

PHRASES_ZH: Dict[str, str] = {
    "greeting": "好的！请把调料一瓶一瓶拿给我看。",
    "soy_light": "这是生抽，主要用于调味和提鲜。",
    "soy_dark": "这是老抽，主要用于给菜上色。",
    "cooking_wine": "这是料酒，主要用于去除肉类和海鲜的腥味。",
    "sesame_oil": "这是芝麻油，能为菜肴增添浓郁的坚果香气。",
    "rice_vinegar": "这是米醋，能为菜肴增添柔和宜人的酸味。",
}

PHRASES: Dict[str, Dict[str, str]] = {"en": PHRASES_EN, "zh": PHRASES_ZH}


def normalize_lang(lang: Optional[str]) -> str:
    return "zh" if str(lang or "").lower().startswith("zh") else "en"


def greeting_text(lang: str = "en") -> str:
    return PHRASES[normalize_lang(lang)]["greeting"]


def announce_text(lang: str, condiment: str) -> str:
    """返回某调料的本地预设播报文本; 未收录的类别返回空串(保持安静)。"""
    return PHRASES.get(normalize_lang(lang), PHRASES_EN).get(condiment, "")


# --------------------------------------------------------------------------- #
# 稳定性: 最近 N 次推理投票
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TrackerResult:
    confirmed: Optional[str]   # 达到票数的调料 key, 否则 None
    votes: int                 # 该调料在当前窗口中的票数
    gap_cleared: bool          # 本次观察是否因长时间无有效调料而清除了状态


class StabilityTracker:
    """最近 window_size 次推理中, 同一调料 >= min_votes 次才确认。

    - 窗口按"已完成的推理次数"滚动, 每次推理(成功或失败)占一位;
    - 连续 clear_after_s 秒没有任何有效调料 -> 清除状态并上报 gap_cleared,
      允许同一瓶重新播报; 该事件每次空档只上报一次, 避免每帧重复。
    """

    def __init__(self, window_size: int = 5, min_votes: int = 3,
                 clear_after_s: float = 2.0) -> None:
        if window_size < 1:
            raise ValueError("window_size 必须 >= 1")
        if not 1 <= min_votes <= window_size:
            raise ValueError("min_votes 必须满足 1 <= min_votes <= window_size")
        if clear_after_s <= 0:
            raise ValueError("clear_after_s 必须 > 0")
        self.window_size = int(window_size)
        self.min_votes = int(min_votes)
        self.clear_after_s = float(clear_after_s)
        self._window: Deque[Optional[str]] = collections.deque(
            maxlen=self.window_size)
        self._last_evidence_ts: Optional[float] = None
        self._gap_reported = False

    def reset(self) -> None:
        """彻底重置(程序退出或手动清空)。"""
        self._window.clear()
        self._last_evidence_ts = None
        self._gap_reported = False

    def _clear_counts(self) -> None:
        self._window.clear()
        self._last_evidence_ts = None

    def observe(self, condiment: Optional[str],
                now: Optional[float] = None) -> TrackerResult:
        now = time.monotonic() if now is None else float(now)
        gap_cleared = False

        # 先判断"长时间无有效调料"的空档, 再纳入本次观察
        if (self._last_evidence_ts is not None
                and now - self._last_evidence_ts >= self.clear_after_s
                and not self._gap_reported):
            gap_cleared = True
            self._gap_reported = True
            self._clear_counts()

        if condiment:
            self._last_evidence_ts = now
            self._gap_reported = False

        self._window.append(condiment)

        counts: Dict[str, int] = {}
        for key in self._window:
            if key:
                counts[key] = counts.get(key, 0) + 1
        if not counts:
            return TrackerResult(None, 0, gap_cleared)

        best_key, votes = max(counts.items(), key=lambda kv: kv[1])
        confirmed = best_key if votes >= self.min_votes else None
        return TrackerResult(confirmed, votes, gap_cleared)


# --------------------------------------------------------------------------- #
# 播报调度: 去重 + 单槽最新待播报 + TTL 过期
# --------------------------------------------------------------------------- #
@dataclass
class PendingAnnouncement:
    condiment: str
    votes: int
    created_at: float


class AnnouncementScheduler:
    """线程安全的播报调度器。

    规则:
    - 已播报过的调料(announced)在同一"出场周期"内不重复;
    - 新确认的调料进入单槽 pending, 更新的稳定结果覆盖旧 pending(不排队);
    - pending 超过 pending_ttl_s 未被取走则清除(过期待播报结果);
    - 同一调料的 pending 不会因为重复确认而续期, 保证 TTL 生效。
    """

    def __init__(self, pending_ttl_s: float = 6.0,
                 confirm_hold: int = 2) -> None:
        if pending_ttl_s <= 0:
            raise ValueError("pending_ttl_s 必须 > 0")
        if confirm_hold < 1:
            raise ValueError("confirm_hold 必须 >= 1")
        self.pending_ttl_s = float(pending_ttl_s)
        # 连续 confirm_hold 次得到同一确认结果才排队播报(防 OCR 在两瓶间抖动)
        self.confirm_hold = int(confirm_hold)
        self._pending: Optional[PendingAnnouncement] = None
        self._announced: Optional[str] = None
        self._in_flight: Optional[str] = None
        self._last_confirmed: Optional[str] = None
        self._lock = threading.RLock()

    # -- 只读状态 ---------------------------------------------------------- #
    @property
    def announced(self) -> Optional[str]:
        with self._lock:
            return self._announced

    @property
    def pending(self) -> Optional[PendingAnnouncement]:
        with self._lock:
            return self._pending

    @property
    def in_flight(self) -> Optional[str]:
        with self._lock:
            return self._in_flight

    # -- 状态变更 ---------------------------------------------------------- #
    def reset(self) -> None:
        """调料长时间离场: 允许同一瓶再次播报。"""
        with self._lock:
            self._pending = None
            self._announced = None
            self._in_flight = None
            self._last_confirmed = None

    def clear_pending(self) -> None:
        """只丢弃尚未播报的待播报项(语言切换时使用), 保留已播报去重状态。"""
        with self._lock:
            self._pending = None
            self._last_confirmed = None

    def expire(self, now: Optional[float] = None) -> bool:
        """清除过期待播报; 返回是否发生了清除。"""
        now = time.monotonic() if now is None else float(now)
        with self._lock:
            if (self._pending is not None
                    and now - self._pending.created_at > self.pending_ttl_s):
                # 过期即清除这一条待播报; 若调料仍在画面中, 后续确认会生成
                # 新的"最新"待播报, 不会形成积压队列。
                self._pending = None
                self._last_confirmed = None
                return True
            return False

    def update(self, confirmed: Optional[str], votes: int = 0,
               now: Optional[float] = None) -> str:
        """每帧推理后调用; 返回事件名: '' / 'pending' / 'replaced' / 'expired'。"""
        now = time.monotonic() if now is None else float(now)
        event = ""
        with self._lock:
            if self.expire(now):
                event = "expired"
            if not confirmed:
                self._last_confirmed = None
                return event
            # 防抖: 同一确认结果需连续出现 confirm_hold 次(默认 2 次)
            if confirmed != self._last_confirmed:
                self._last_confirmed = confirmed
                return event
            if confirmed == self._announced or confirmed == self._in_flight:
                return event
            if self._pending is None:
                self._pending = PendingAnnouncement(confirmed, int(votes), now)
                return "pending"
            if self._pending.condiment != confirmed:
                self._pending = PendingAnnouncement(confirmed, int(votes), now)
                return "replaced"
            return event

    def take(self, now: Optional[float] = None) -> Optional[PendingAnnouncement]:
        """取走待播报项(置为 in_flight); 无则返回 None。"""
        now = time.monotonic() if now is None else float(now)
        with self._lock:
            self.expire(now)
            if self._pending is None:
                return None
            item = self._pending
            self._pending = None
            self._in_flight = item.condiment
            return item

    def mark_done(self, condiment: str) -> None:
        with self._lock:
            self._announced = condiment
            self._in_flight = None

    def mark_failed(self, condiment: str, dedupe: bool = True) -> None:
        """播报失败: 默认也记为已播报, 避免失败重试造成反复出声。"""
        with self._lock:
            if dedupe:
                self._announced = condiment
            self._in_flight = None


# --------------------------------------------------------------------------- #
# 播报线程: 与推理线程完全解耦
# --------------------------------------------------------------------------- #
class SeasoningAnnouncer:
    """独立播报线程。

    speak_fn(text) 由外部注入(真实 TTS 或测试桩), 阻塞直到播放结束;
    推理线程只调用 submit_system/调度器, 从不 join 播报线程。
    系统提示音(greeting)优先于调料播报。
    """

    def __init__(self, speak_fn: Callable[[str], None],
                 scheduler: AnnouncementScheduler,
                 lang: str = "en",
                 on_event: Optional[Callable[[str, dict], None]] = None,
                 poll_s: float = 0.02) -> None:
        self.speak_fn = speak_fn
        self.scheduler = scheduler
        self.lang = normalize_lang(lang)
        self.on_event = on_event
        self.poll_s = float(poll_s)
        self._system_text: Optional[str] = None
        self._stop = threading.Event()
        self._busy = threading.Event()
        self._lock = threading.Lock()
        self._last_text = ""
        self._last_spoken_at: Optional[float] = None
        self._spoken_count = 0
        self._thread: Optional[threading.Thread] = None

    # -- 生命周期 ---------------------------------------------------------- #
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, name="seasoning-announcer", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        with self._lock:
            self._system_text = None
        if self._thread:
            self._thread.join(timeout=timeout_s)

    def submit_system(self, text: str) -> None:
        with self._lock:
            self._system_text = text

    # -- 状态 -------------------------------------------------------------- #
    @property
    def busy(self) -> bool:
        return self._busy.is_set()

    @property
    def spoken_count(self) -> int:
        return self._spoken_count

    @property
    def last_text(self) -> str:
        return self._last_text

    def status(self) -> str:
        return "SPEAKING" if self.busy else "IDLE"

    # -- 主循环 ------------------------------------------------------------ #
    def _emit(self, kind: str, **fields) -> None:
        if self.on_event:
            try:
                self.on_event(kind, fields)
            except Exception:
                pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            text = None
            kind = ""
            key = ""
            with self._lock:
                if self._system_text:
                    text = self._system_text
                    self._system_text = None
                    kind = "system"
            if text is None:
                item = self.scheduler.take()
                if item is not None:
                    key = item.condiment
                    text = announce_text(self.lang, key)
                    if not text:
                        # 未收录的类别: 静默丢弃, 不伪造文案
                        self.scheduler.mark_failed(key)
                        self._emit("announce_skipped", condiment=key,
                                   reason="no_phrase")
                        continue
                    kind = "condiment"
            if text is None:
                self._stop.wait(self.poll_s)
                continue

            self._busy.set()
            t0 = time.monotonic()
            try:
                self.speak_fn(text)
                ok = True
                err = ""
            except Exception as exc:  # 播报失败不拖垮进程
                ok = False
                err = str(exc)
            finally:
                self._busy.clear()
            dur = time.monotonic() - t0

            if kind == "condiment":
                if ok:
                    self.scheduler.mark_done(key)
                else:
                    self.scheduler.mark_failed(key)
            if ok:
                self._last_text = text
                self._last_spoken_at = time.time()
                self._spoken_count += 1
                self._emit("announced", speech_kind=kind, condiment=key,
                           text=text, duration_s=round(dur, 2))
            else:
                self._emit("announce_error", speech_kind=kind, condiment=key,
                           text=text, error=err)


# --------------------------------------------------------------------------- #
# 运行统计
# --------------------------------------------------------------------------- #
class RunStats:
    """推理计数 / 延迟 / 实际推理 FPS(滚动窗口)。"""

    def __init__(self, fps_window_s: float = 5.0, latency_window: int = 200) -> None:
        self.fps_window_s = float(fps_window_s)
        self.started_mono = time.monotonic()
        self.started_wall = time.time()
        self.total_inferences = 0
        self.total_errors = 0
        self.stale_frames = 0
        self._latencies: Deque[float] = collections.deque(maxlen=latency_window)
        self._infer_times: Deque[float] = collections.deque()
        self.last_latency_ms: Optional[float] = None
        self.last_ocr_text = ""
        self.last_key: Optional[str] = None
        self.last_name_en = ""
        self.last_name_zh = ""
        self.last_confirmed: Optional[str] = None
        self._lock = threading.Lock()

    def running_s(self, now: Optional[float] = None) -> float:
        now = time.monotonic() if now is None else float(now)
        return max(0.0, now - self.started_mono)

    def record_inference(self, latency_ms: float, key: Optional[str],
                         ocr_text: str, name_en: str = "",
                         name_zh: str = "", confirmed: Optional[str] = None,
                         now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else float(now)
        with self._lock:
            self.total_inferences += 1
            self.last_latency_ms = float(latency_ms)
            self._latencies.append(float(latency_ms))
            self._infer_times.append(now)
            self.last_ocr_text = ocr_text
            self.last_key = key
            self.last_name_en = name_en
            self.last_name_zh = name_zh
            self.last_confirmed = confirmed
            cutoff = now - self.fps_window_s
            while self._infer_times and self._infer_times[0] < cutoff:
                self._infer_times.popleft()

    def note_error(self) -> None:
        with self._lock:
            self.total_errors += 1

    def note_stale(self) -> None:
        with self._lock:
            self.stale_frames += 1

    def infer_fps(self, now: Optional[float] = None) -> Optional[float]:
        now = time.monotonic() if now is None else float(now)
        with self._lock:
            times = [t for t in self._infer_times if t >= now - self.fps_window_s]
            if len(times) < 2:
                return None
            span = times[-1] - times[0]
            return (len(times) - 1) / span if span > 0 else None

    def avg_latency_ms(self) -> Optional[float]:
        with self._lock:
            return sum(self._latencies) / len(self._latencies) if self._latencies else None
PHRASES_ZH.setdefault('soy_light', '这是生抽，适合调味提鲜。')
PHRASES_EN.setdefault('soy_light', 'This is light soy sauce. It works well for seasoning stir-fries.')

PHRASES_ZH.setdefault('soy_dark', '这是老抽，适合给菜上色。')
PHRASES_EN.setdefault('soy_dark', 'This is dark soy sauce. It works well for adding color to braised dishes.')

PHRASES_ZH.setdefault('soy_sauce', '这是酱油，适合调味，具体种类还没看清。')
PHRASES_EN.setdefault('soy_sauce', 'This is soy sauce. It works well for seasoning, though I cannot tell which kind.')

PHRASES_ZH.setdefault('cooking_wine', '这是料酒，适合给肉类去腥。')
PHRASES_EN.setdefault('cooking_wine', 'This is cooking wine. It works well for marinating meat.')

PHRASES_ZH.setdefault('sesame_oil', '这是芝麻油，适合出锅前增香。')
PHRASES_EN.setdefault('sesame_oil', 'This is sesame oil. It works well for adding aroma just before serving.')

PHRASES_ZH.setdefault('oyster_sauce', '这是蚝油，适合给炒菜提鲜。')
PHRASES_EN.setdefault('oyster_sauce', 'This is oyster sauce. It works well for adding savory flavor to stir-fries.')

PHRASES_ZH.setdefault('doubanjiang', '这是豆瓣酱，适合炒出酱香。')
PHRASES_EN.setdefault('doubanjiang', 'This is fermented bean paste. It works well for adding rich flavor to stir-fries.')

PHRASES_ZH.setdefault('soybean_paste', '这是黄豆酱，适合蘸菜或炒菜。')
PHRASES_EN.setdefault('soybean_paste', 'This is soybean paste. It works well for dips and stir-fries.')

PHRASES_ZH.setdefault('sweet_bean_sauce', '这是甜面酱，适合做蘸酱。')
PHRASES_EN.setdefault('sweet_bean_sauce', 'This is sweet bean sauce. It works well for dipping.')

PHRASES_ZH.setdefault('aromatic_vinegar', '这是香醋，适合拌凉菜或调蘸汁。')
PHRASES_EN.setdefault('aromatic_vinegar', 'This is Chinese aromatic vinegar. It works well for salad dressings and dipping sauces.')

PHRASES_ZH.setdefault('aged_vinegar', '这是陈醋，适合拌面或调蘸汁。')
PHRASES_EN.setdefault('aged_vinegar', 'This is aged vinegar. It works well for noodles and dipping sauces.')

PHRASES_ZH.setdefault('rice_vinegar', '这是米醋，适合给凉菜增加酸味。')
PHRASES_EN.setdefault('rice_vinegar', 'This is rice vinegar. It works well for adding acidity to cold dishes.')

PHRASES_ZH.setdefault('white_vinegar', '这是白醋，适合给菜肴增酸。')
PHRASES_EN.setdefault('white_vinegar', 'This is white vinegar. It works well for adding acidity without changing the color.')

PHRASES_ZH.setdefault('dumpling_vinegar', '这是饺子醋，适合蘸饺子。')
PHRASES_EN.setdefault('dumpling_vinegar', 'This is dumpling vinegar. It works well for dipping dumplings.')

PHRASES_ZH.setdefault('vinegar', '这是食醋，适合增加酸味，具体种类还没看清。')
PHRASES_EN.setdefault('vinegar', 'This is vinegar. It works well for adding acidity, though I cannot tell which kind.')
