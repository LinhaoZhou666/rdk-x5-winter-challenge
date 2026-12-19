# -*- coding: utf-8 -*-
"""continuous_runtime.py — 连续识别运行时（编排 / 系统指标 / 日志 / TTS 子进程）。

与 continuous.py 的分工:
  continuous.py        纯逻辑(投票、去重、单槽待播报、统计), 可离线单测
  continuous_runtime.py 线程编排、系统指标采集、JSONL 日志、真实 TTS 子进程

设计要点:
  - 采集 / 推理 / 播报 三个线程互相独立; 推理线程从不等待播报线程;
  - 推理线程每轮只取"最新一帧", 用帧序号避免同一帧重复推理;
  - 过期帧(默认 >1s)直接丢弃, 不处理积压画面;
  - 所有指标无法读取时返回 None, 由展示层统一标记为 N/A。
"""

from __future__ import annotations

import glob
import json
import os
import re
import select
import subprocess
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

from condiment_reader.continuous import (
    AnnouncementScheduler,
    RunStats,
    SeasoningAnnouncer,
    StabilityTracker,
    announce_text,
    greeting_text,
)


# --------------------------------------------------------------------------- #
# 展示辅助
# --------------------------------------------------------------------------- #
def fmt_hms(seconds: Optional[float]) -> str:
    if seconds is None:
        return "N/A"
    s = int(max(0, seconds))
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def fmt_num(value: Optional[float], digits: int = 1) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "N/A"


def truncate(text: str, limit: int = 64) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def render_dashboard(snap: dict) -> str:
    """终端 / 日志共用的固定字段仪表盘(全部取自真实运行数据)。"""
    bpu_parts = []
    if snap.get("bpu_freq_mhz") is not None:
        bpu_parts.append(f"{int(snap['bpu_freq_mhz'])} MHz")
    if snap.get("bpu_ratio") is not None:
        bpu_parts.append(f"ratio {snap['bpu_ratio']}%")
    bpu = ", ".join(bpu_parts) if bpu_parts else "N/A"

    detected = "N/A"
    if snap.get("detected_key"):
        detected = (f"{snap['detected_key']} "
                    f"({snap.get('detected_name_en') or '?'})")
        if snap.get("confirmed"):
            detected += f"  [stable: {snap['confirmed']}]"
        elif snap.get("detected_key"):
            detected += "  [pending vote]"

    audio = snap.get("audio_status") or "IDLE"
    if snap.get("audio_detail"):
        audio += f" ({snap['audio_detail']})"

    lines = [
        f" Running Time            : {snap.get('running_hms', 'N/A')}",
        f" Camera Capture FPS      : {fmt_num(snap.get('capture_fps'))}"
        f"   (frames: {snap.get('capture_frames', 0)})",
        f" Actual Inference FPS    : {fmt_num(snap.get('infer_fps'))}"
        f"   (total: {snap.get('total_inferences', 0)})",
        f" Inference Latency (ms)  : {fmt_num(snap.get('latency_ms'))}"
        f"   (avg {fmt_num(snap.get('avg_latency_ms'))})",
        f" Recognized Text         : {truncate(snap.get('recognized_text') or '') or 'N/A'}",
        f" Detected Seasoning      : {detected}",
        f" Audio Playback Status   : {audio}",
        f" BPU Usage               : {bpu}",
        f" CPU Usage               : {fmt_num(snap.get('cpu_percent'))}"
        + (" %" if snap.get("cpu_percent") is not None else ""),
        f" Board Temperature       : {fmt_num(snap.get('temp_c'))}"
        + (" C" if snap.get("temp_c") is not None else ""),
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 系统指标: CPU / 板温 / BPU
# --------------------------------------------------------------------------- #
class SystemMonitor:
    """后台采样 CPU 占用、板温、BPU 频率与占用率。

    - CPU: /proc/stat 两次采样差值
    - 温度: /sys/class/thermal/thermal_zone*/type == thermal-cpu
    - BPU: /sys/class/devfreq/*.bpu/cur_freq + hrut_somstatus 的 ratio 字段
    任一项不可读时为 None(展示层标记 N/A), 绝不编造数值。
    """

    def __init__(self, interval_s: float = 1.0, bpu_interval_s: float = 5.0,
                 thermal_root: str = "/sys/class/thermal",
                 devfreq_root: str = "/sys/class/devfreq",
                 proc_stat: str = "/proc/stat",
                 somstatus_cmd: str = "hrut_somstatus") -> None:
        self.interval_s = float(interval_s)
        self.bpu_interval_s = float(bpu_interval_s)
        self.thermal_root = thermal_root
        self.devfreq_root = devfreq_root
        self.proc_stat = proc_stat
        self.somstatus_cmd = somstatus_cmd
        self._data: Dict[str, Optional[float]] = {
            "cpu_percent": None, "temp_c": None,
            "bpu_freq_mhz": None, "bpu_ratio": None,
        }
        self._prev_cpu: Optional[Tuple[int, int]] = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_bpu = 0.0

    # -- 采样 -------------------------------------------------------------- #
    def _read_cpu_times(self) -> Optional[Tuple[int, int]]:
        try:
            with open(self.proc_stat, "r", encoding="utf-8") as f:
                parts = f.readline().split()
        except OSError:
            return None
        if len(parts) < 5:
            return None
        values = [int(v) for v in parts[1:11]]
        idle = values[3] + (values[4] if len(values) > 4 else 0)
        total = sum(values)
        return total, idle

    def _sample_cpu(self) -> Optional[float]:
        cur = self._read_cpu_times()
        if cur is None:
            return None
        if self._prev_cpu is None:
            self._prev_cpu = cur
            return None
        d_total = cur[0] - self._prev_cpu[0]
        d_idle = cur[1] - self._prev_cpu[1]
        self._prev_cpu = cur
        if d_total <= 0:
            return None
        return round(max(0.0, min(100.0, 100.0 * (d_total - d_idle) / d_total)), 1)

    def _sample_temp(self) -> Optional[float]:
        try:
            zones = sorted(glob.glob(os.path.join(self.thermal_root, "thermal_zone*")))
        except OSError:
            return None
        fallback = None
        for zone in zones:
            try:
                with open(os.path.join(zone, "type"), "r", encoding="utf-8") as f:
                    ztype = f.read().strip()
                with open(os.path.join(zone, "temp"), "r", encoding="utf-8") as f:
                    temp = int(f.read().strip()) / 1000.0
            except (OSError, ValueError):
                continue
            if fallback is None:
                fallback = temp
            if ztype == "thermal-cpu":
                return round(temp, 1)
        return round(fallback, 1) if fallback is not None else None

    def _sample_bpu_freq(self) -> Optional[float]:
        for path in glob.glob(os.path.join(self.devfreq_root, "*.bpu", "cur_freq")):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return round(int(f.read().strip()) / 1e6, 0)
            except (OSError, ValueError):
                continue
        return None

    def _sample_bpu_ratio(self) -> Tuple[Optional[float], Optional[float]]:
        """返回 (cur_mhz, ratio%%) — 来自 hrut_somstatus, 不可用则 (None, None)。"""
        try:
            out = subprocess.run([self.somstatus_cmd], capture_output=True,
                                 text=True, timeout=3.0)
        except (OSError, subprocess.SubprocessError):
            return None, None
        if out.returncode != 0:
            return None, None
        for line in (out.stdout or "").splitlines():
            m = re.match(r"\s*bpu0:\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", line)
            if m:
                return float(m.group(2)), float(m.group(4))
        return None, None

    # -- 生命周期 ---------------------------------------------------------- #
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, name="system-monitor", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=timeout_s)

    def sample(self) -> Dict[str, Optional[float]]:
        with self._lock:
            return dict(self._data)

    def _loop(self) -> None:
        while not self._stop.is_set():
            cpu = self._sample_cpu()
            temp = self._sample_temp()
            with self._lock:
                if cpu is not None:
                    self._data["cpu_percent"] = cpu
                if temp is not None:
                    self._data["temp_c"] = temp
            now = time.monotonic()
            if now - self._last_bpu >= self.bpu_interval_s:
                self._last_bpu = now
                freq, ratio = self._sample_bpu_ratio()
                if freq is None:
                    freq = self._sample_bpu_freq()
                with self._lock:
                    if freq is not None:
                        self._data["bpu_freq_mhz"] = freq
                    if ratio is not None:
                        self._data["bpu_ratio"] = ratio
            self._stop.wait(self.interval_s)


# --------------------------------------------------------------------------- #
# 日志: JSONL 事件 + 仪表盘快照 + 汇总
# --------------------------------------------------------------------------- #
class SessionLogger:
    """带时间戳的会话日志目录: events.jsonl / dashboard.log / summary.json。"""

    def __init__(self, log_dir: str, tag: str = "") -> None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.dir = os.path.join(log_dir, f"{stamp}{('_' + tag) if tag else ''}")
        os.makedirs(self.dir, exist_ok=True)
        self.events_path = os.path.join(self.dir, "events.jsonl")
        self.dashboard_path = os.path.join(self.dir, "dashboard.log")
        self.summary_path = os.path.join(self.dir, "summary.json")
        self._lock = threading.Lock()
        self._events = 0
        self._dash = 0

    def event(self, kind: str, **fields) -> None:
        record = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                  "mono": round(time.monotonic(), 3), "kind": kind}
        record.update(fields)
        try:
            with self._lock, open(self.events_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                self._events += 1
        except OSError:
            pass

    def dashboard(self, snap: dict) -> None:
        block = (f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n"
                 + render_dashboard(snap) + "\n")
        try:
            with self._lock, open(self.dashboard_path, "a", encoding="utf-8") as f:
                f.write(block)
                self._dash += 1
        except OSError:
            pass

    def summary(self, payload: dict) -> str:
        with self._lock:
            data = dict(payload)
            data.setdefault("events", self._events)
            data.setdefault("dashboard_snapshots", self._dash)
            try:
                with open(self.summary_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=1)
            except OSError:
                pass
        return self.summary_path


# --------------------------------------------------------------------------- #
# 真实 TTS 子进程（.venv_voice + BilingualTTS, 支持中/英）
# --------------------------------------------------------------------------- #
_TTS_HELPER = r"""
import os, sys
sys.path.insert(0, "src/voice")
import tts_engine
lang = os.environ.get("SEASONING_TTS_LANG", "en")
engine = tts_engine.get_bilingual_engine()
engine.set_language(lang)
print("[ready]", flush=True)
for line in sys.stdin:
    text = line.strip()
    if not text:
        continue
    try:
        print("[synth]", flush=True)
        res = engine.synthesize(text)
        print("[play] %.2f" % res.duration_s, flush=True)
        engine.play(res.path)
        try:
            os.unlink(res.path)
        except OSError:
            pass
        print("[done] %.2f" % res.duration_s, flush=True)
    except Exception as exc:
        print("[err] %s" % exc, flush=True)
"""


class TTSWorker:
    """常驻 TTS 子进程: .venv_voice 合成+播放, 视觉环境不安装依赖。

    speak() 阻塞到本次播放结束, 但只在播报线程里调用, 不影响推理线程。
    status() 返回真实阶段: LOADING / SYNTHESIZING / PLAYING / IDLE / ERROR。
    """

    def __init__(self, root: str, lang: str = "en",
                 python_bin: Optional[str] = None,
                 timeout_s: float = 180.0) -> None:
        py = python_bin or os.path.join(root, ".venv_voice", "bin", "python")
        if not os.path.exists(py):
            raise FileNotFoundError(f"找不到 {py}")
        env = dict(os.environ)
        env["SEASONING_TTS_LANG"] = "zh" if str(lang).lower().startswith("zh") else "en"
        self.proc = subprocess.Popen(
            [py, "-u", "-c", _TTS_HELPER], cwd=root, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.timeout_s = float(timeout_s)
        self._status = "LOADING"
        self._status_lock = threading.Lock()
        self._ready = False

    def _set_status(self, value: str) -> None:
        with self._status_lock:
            self._status = value

    def status(self) -> str:
        with self._status_lock:
            return self._status

    def _readline(self, timeout: float) -> str:
        end = time.time() + timeout
        while time.time() < end:
            left = max(0.05, end - time.time())
            ready, _, _ = select.select([self.proc.stdout], [], [], left)
            if ready:
                return (self.proc.stdout.readline() or "").strip()
        raise TimeoutError("TTS 子进程响应超时")

    def speak(self, text: str, timeout: Optional[float] = None) -> float:
        if self.proc.poll() is not None:
            self._set_status("ERROR")
            raise RuntimeError("TTS 子进程已退出")
        wait_s = timeout or self.timeout_s
        if not self._ready:
            self._set_status("LOADING")
            line = self._readline(wait_s)
            if line != "[ready]":
                self._set_status("ERROR")
                raise RuntimeError(f"TTS 子进程初始化失败: {line!r}")
            self._ready = True
        self._set_status("SYNTHESIZING")
        self.proc.stdin.write(text.replace("\n", " ") + "\n")
        self.proc.stdin.flush()
        while True:
            line = self._readline(wait_s)
            if line == "[synth]":
                self._set_status("SYNTHESIZING")
            elif line.startswith("[play]"):
                self._set_status("PLAYING")
            elif line.startswith("[done]"):
                self._set_status("IDLE")
                try:
                    return float(line.split()[1])
                except (IndexError, ValueError):
                    return 0.0
            elif line.startswith("[err]") or not line:
                self._set_status("ERROR")
                raise RuntimeError(line or "TTS 无响应")

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()
        self._set_status("IDLE")


class PrintSpeaker:
    """--no-voice / TTS 不可用时的安静兜底: 只打印文本, 不阻塞。"""

    def __init__(self) -> None:
        self.last = ""

    def speak(self, text: str) -> float:
        self.last = text
        print(f"[语音] {text}", flush=True)
        return 0.0

    def status(self) -> str:
        return "IDLE"

    def close(self) -> None:
        pass


# --------------------------------------------------------------------------- #
# 三线程编排
# --------------------------------------------------------------------------- #
class ContinuousRunner:
    """采集(外部注入) / 推理(本线程) / 播报(独立线程) 的编排器。

    frame_source 需实现:
        latest() -> Optional[(seq:int, frame:any, age_s:float)]
        capture_stats() -> {"frames": int, "fps": float|None}
        close() -> None
    infer_fn(frame) -> {"matched": bool, "condiment": str|None,
                        "name_en": str, "name_zh": str, "ocr_items": [...],
                        "elapsed_ms": float}
    """

    def __init__(self, frame_source, infer_fn: Callable[[object], dict],
                 speak_fn: Optional[Callable[[str], float]] = None,
                 lang: str = "en",
                 window_size: int = 5, min_votes: int = 3,
                 clear_after_s: float = 2.0, pending_ttl_s: float = 6.0,
                 confirm_hold: int = 2,
                 max_frame_age_s: float = 1.0, greeting: bool = True,
                 metrics: Optional[SystemMonitor] = None,
                 log_dir: Optional[str] = None,
                 display_interval_s: float = 0.5,
                 log_interval_s: float = 1.0,
                 poll_s: float = 0.005,
                 speaker_status: Optional[Callable[[], str]] = None,
                 on_event: Optional[Callable[[str, dict], None]] = None,
                 closer: Optional[Callable[[], None]] = None,
                 tag: str = "") -> None:
        self.frame_source = frame_source
        self.infer_fn = infer_fn
        self.lang = "zh" if str(lang).lower().startswith("zh") else "en"
        self.max_frame_age_s = float(max_frame_age_s)
        self.display_interval_s = float(display_interval_s)
        self.log_interval_s = float(log_interval_s)
        self.poll_s = float(poll_s)
        self.greeting = bool(greeting)
        self.metrics = metrics
        self.closer = closer
        self.speaker_status = speaker_status
        self.on_event = on_event

        self.stats = RunStats()
        self.tracker = StabilityTracker(
            window_size=window_size, min_votes=min_votes,
            clear_after_s=clear_after_s)
        self.scheduler = AnnouncementScheduler(
            pending_ttl_s=pending_ttl_s, confirm_hold=confirm_hold)
        self._speak_fn = speak_fn or (lambda text: print(f"[语音] {text}"))
        self.announcer = SeasoningAnnouncer(
            self._speak_fn, self.scheduler, lang=self.lang,
            on_event=self._on_announcer_event)
        self.logger = SessionLogger(log_dir, tag=tag) if log_dir else None

        self._stop = threading.Event()
        self._last_seq: Optional[int] = None
        self._infer_thread: Optional[threading.Thread] = None
        self._report_thread: Optional[threading.Thread] = None
        self._started = False
        self._stopped = False
        self._start_wall = time.time()
        self.announcements: List[dict] = []
        self._event_lock = threading.Lock()

    # -- 事件 -------------------------------------------------------------- #
    def _emit(self, kind: str, fields: dict) -> None:
        if self.logger:
            self.logger.event(kind, **fields)
        if self.on_event:
            try:
                self.on_event(kind, fields)
            except Exception:
                pass

    def _on_announcer_event(self, kind: str, fields: dict) -> None:
        if kind == "announced":
            with self._event_lock:
                self.announcements.append({
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "kind": fields.get("speech_kind", ""),
                    "condiment": fields.get("condiment", ""),
                    "text": fields.get("text", ""),
                    "duration_s": fields.get("duration_s", 0),
                })
        self._emit(kind, fields)

    # -- 生命周期 ---------------------------------------------------------- #
    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._stop.clear()
        self._start_wall = time.time()
        if self.logger:
            self._emit("session_start", {
                "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                "language": self.lang,
                "window_size": self.tracker.window_size,
                "min_votes": self.tracker.min_votes,
                "clear_after_s": self.tracker.clear_after_s,
                "pending_ttl_s": self.scheduler.pending_ttl_s,
                "confirm_hold": self.scheduler.confirm_hold,
                "max_frame_age_s": self.max_frame_age_s,
            })
        if self.metrics:
            self.metrics.start()
        self.announcer.start()
        if self.greeting:
            self.announcer.submit_system(greeting_text(self.lang))
            self._emit("greeting", {"text": greeting_text(self.lang)})
        self._infer_thread = threading.Thread(
            target=self._infer_loop, name="continuous-infer", daemon=True)
        self._infer_thread.start()
        self._report_thread = threading.Thread(
            target=self._report_loop, name="continuous-report", daemon=True)
        self._report_thread.start()

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self._stop.set()
        if self._infer_thread:
            self._infer_thread.join(timeout=5.0)
        if self._report_thread:
            self._report_thread.join(timeout=2.0)
        self.announcer.stop()
        if self.metrics:
            self.metrics.stop()
        try:
            self.frame_source.close()
        except Exception:
            pass
        if self.closer:
            try:
                self.closer()
            except Exception:
                pass
        snap = self.snapshot()
        if self.logger:
            self.logger.dashboard(snap)
            self.logger.summary({
                "started": time.strftime("%Y-%m-%d %H:%M:%S",
                                         time.localtime(self._start_wall)),
                "ended": time.strftime("%Y-%m-%d %H:%M:%S"),
                "duration_s": round(time.time() - self._start_wall, 1),
                "language": self.lang,
                "total_inferences": self.stats.total_inferences,
                "total_errors": self.stats.total_errors,
                "stale_frames": self.stats.stale_frames,
                "final_snapshot": snap,
                "announcements": list(self.announcements),
            })
        self._emit("session_stop", {"snapshot": snap})

    def run_forever(self, display_fn: Optional[Callable[[dict], None]] = None,
                    duration_s: float = 0.0) -> None:
        """主线程循环: 刷新仪表盘; duration_s>0 时到时自动退出。"""
        self.start()
        last_display = 0.0
        try:
            while not self._stop.is_set():
                now = time.monotonic()
                if duration_s and now - self.stats.started_mono >= duration_s:
                    self._emit("duration_reached", {"duration_s": duration_s})
                    break
                if display_fn and now - last_display >= self.display_interval_s:
                    display_fn(self.snapshot())
                    last_display = now
                self._stop.wait(0.05)
        finally:
            self.stop()

    # -- 推理线程 ---------------------------------------------------------- #
    def _infer_loop(self) -> None:
        while not self._stop.is_set():
            item = self.frame_source.latest()
            if item is None:
                self._stop.wait(self.poll_s)
                continue
            seq, frame, age = item
            # 同一帧绝不重复推理 / 重复计数
            if self._last_seq is not None and seq <= self._last_seq:
                self._stop.wait(self.poll_s)
                continue
            self._last_seq = seq
            if age is not None and age > self.max_frame_age_s:
                self.stats.note_stale()
                self._emit("stale_frame", {"seq": seq,
                                           "age_ms": round(age * 1000, 1)})
                continue

            t0 = time.perf_counter()
            try:
                res = self.infer_fn(frame)
            except Exception as exc:
                self.stats.note_error()
                self._emit("inference_error", {"seq": seq, "error": str(exc)})
                self._stop.wait(0.05)
                continue
            latency_ms = (time.perf_counter() - t0) * 1000.0

            matched = bool(res.get("matched"))
            key = res.get("condiment") if matched else None
            ocr_text = " | ".join(
                it.get("text", "") for it in res.get("ocr_items", [])[:4]
                if it.get("text"))
            now = time.monotonic()
            result = self.tracker.observe(key, now)
            if result.gap_cleared:
                self.scheduler.reset()
                self.stats.last_confirmed = None
                self._emit("state_cleared", {"reason": "no_seasoning_for_s",
                                             "seconds": self.tracker.clear_after_s})
            event = self.scheduler.update(
                result.confirmed, result.votes, now)
            if event == "pending":
                self._emit("announce_pending", {
                    "condiment": result.confirmed, "votes": result.votes})
            elif event == "replaced":
                self._emit("announce_replaced", {
                    "condiment": result.confirmed, "votes": result.votes})
            elif event == "expired":
                self._emit("announce_expired", {})

            self.stats.record_inference(
                latency_ms, key, ocr_text,
                name_en=res.get("name_en", ""),
                name_zh=res.get("name_zh", ""),
                confirmed=result.confirmed, now=now)
            self._emit("inference", {
                "seq": seq,
                "latency_ms": round(latency_ms, 1),
                "bpu_det_ms": res.get("timing", {}).get("det_ms"),
                "bpu_rec_ms": res.get("timing", {}).get("rec_ms"),
                "condiment": key,
                "confidence": res.get("match", {}).get("confidence"),
                "votes": result.votes,
                "confirmed": result.confirmed,
                "ocr_text": ocr_text,
                "audio": self.audio_status(),
            })

    # -- 周期仪表盘日志 ---------------------------------------------------- #
    def _report_loop(self) -> None:
        if self.logger is None:
            return
        while not self._stop.wait(self.log_interval_s):
            self.logger.dashboard(self.snapshot())

    # -- 状态 -------------------------------------------------------------- #
    def audio_status(self) -> str:
        status = self.announcer.status()
        if status == "SPEAKING" and self.speaker_status:
            detail = self.speaker_status()
            if detail:
                status = f"SPEAKING/{detail}"
        return status

    def snapshot(self) -> dict:
        now = time.monotonic()
        try:
            cap = self.frame_source.capture_stats() or {}
        except Exception:
            cap = {}
        mon = self.metrics.sample() if self.metrics else {}
        pending = self.scheduler.pending
        return {
            "running_s": self.stats.running_s(now),
            "running_hms": fmt_hms(self.stats.running_s(now)),
            "capture_fps": cap.get("fps"),
            "capture_frames": cap.get("frames", 0),
            "infer_fps": self.stats.infer_fps(now),
            "total_inferences": self.stats.total_inferences,
            "total_errors": self.stats.total_errors,
            "stale_frames": self.stats.stale_frames,
            "latency_ms": self.stats.last_latency_ms,
            "avg_latency_ms": self.stats.avg_latency_ms(),
            "recognized_text": self.stats.last_ocr_text,
            "detected_key": self.stats.last_key,
            "detected_name_en": self.stats.last_name_en,
            "detected_name_zh": self.stats.last_name_zh,
            "confirmed": self.stats.last_confirmed,
            "audio_status": self.audio_status(),
            "audio_detail": (truncate(self.announcer.last_text, 48)
                             if self.announcer.last_text else ""),
            "pending": pending.condiment if pending else None,
            "announced": self.scheduler.announced,
            "spoken_count": self.announcer.spoken_count,
            "cpu_percent": mon.get("cpu_percent"),
            "temp_c": mon.get("temp_c"),
            "bpu_freq_mhz": mon.get("bpu_freq_mhz"),
            "bpu_ratio": mon.get("bpu_ratio"),
            "language": self.lang,
        }