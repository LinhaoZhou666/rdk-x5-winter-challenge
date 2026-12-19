#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vision_service — 调料视觉服务进程（.venv_vis + TROS 环境常驻）。

职责：
  - 一次性加载 BPU OCR 引擎并订阅相机（后台 spin，只保留最新帧）；
  - 单次请求 "identify"：抓当前新帧做一次检测+识别（原有功能）；
  - 连续模式 "stream_start"：在这条连接上持续用最新帧做真实 BPU 推理，
    把每次推理结果和系统指标以 JSON 行推给语音助手；
  - 不播报、不碰音频：稳定投票、去重、TTS 全部由语音侧负责；
  - 无轮次状态：每帧独立识别，跨轮次拼接在结构上不可能。

协议（Unix socket, JSON 行）：
  单次请求
    {"action": "identify" | "ping" | "stop"}
  连续请求（连接保持，服务端持续推送）
    {"action": "stream_start", "max_frame_age_s": 1.0}
    -> {"ok": true, "event": "started", ...}
    -> {"event": "inference", "seq": 12, "matched": true, "condiment": "soy_light",
        "name_en": ..., "name_zh": ..., "ocr_items": [...], "timing": {...},
        "latency_ms": 123.4, "capture_age_ms": 88.0, ...}
    -> {"event": "stats", "capture_fps": ..., "infer_fps": ...,
        "bpu_ratio": ..., "cpu_percent": ..., "temp_c": ...}
    -> {"event": "stale" | "error", ...}
    客户端可发送 {"cmd": "stop"} 或直接关闭连接结束本会话。

启动：tools/vision_service.sh start（内部 source TROS 后用 .venv_vis 运行）。
"""

from __future__ import annotations

import collections
import json
import os
import signal
import socket
import sys
import threading
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))
sys.path.insert(0, os.path.join(BASE_DIR, "src", "voice"))

from condiment_reader.assist import CondimentAssist  # noqa: E402
from condiment_reader.continuous_runtime import RunStats, SystemMonitor  # noqa: E402

SOCK_PATH = os.path.join(BASE_DIR, "runtime", "vision.sock")
FRAME_WAIT_S = 3.0


class FrameSource:
    """rclpy 相机订阅：后台 spin + 只保留最新帧（复用已验证实现）。

    连续模式额外记录帧序号与单调时钟，保证：
      - 同一帧绝不重复推理；
      - 永远取最新帧，不处理积压画面；
      - 采集 FPS 与推理 FPS 可以分别统计。
    """

    def __init__(self, assist: CondimentAssist) -> None:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image

        cam = assist.cfg.get("camera", {})
        self.topic = cam.get("topic", "/image_combine_raw")
        self.channel = cam.get("channel", "top")
        self.rotation = cam.get("rotation", "cw90")
        self._lock = threading.Lock()
        self._msg = None
        self._seq = 0
        self._recv_mono = 0.0
        self._frames = 0
        self._recent: collections.deque = collections.deque()
        self._cached_seq = -1
        self._cached_frame = None

        rclpy.init(args=None)
        self.node = Node("condiment_vision_service")
        self.node.create_subscription(
            Image, self.topic, self._on_image, qos_profile_sensor_data)
        self.executor = rclpy.executors.SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self._spin_worker=threading.Thread(target=self.executor.spin, daemon=True)
        self._spin_worker.start()
        self._rclpy = rclpy

    def _on_image(self, msg) -> None:
        now = time.monotonic()
        with self._lock:
            self._msg = msg
            self._seq += 1
            self._recv_mono = now
            self._frames += 1
            self._recent.append(now)
            while self._recent and now - self._recent[0] > 5.0:
                self._recent.popleft()

    def wait_ready(self, timeout_s: float = 8.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self._lock:
                if self._msg is not None:
                    return True
            time.sleep(0.05)
        return False

    def _decode(self, msg):
        import cv2
        import numpy as np

        h, w = msg.height, msg.width
        enc = msg.encoding
        if enc == "nv12":
            yuv = np.frombuffer(bytes(msg.data), np.uint8).reshape(h * 3 // 2, w)
            full = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_NV12)
        elif enc == "bgr8":
            full = np.frombuffer(bytes(msg.data), np.uint8).reshape(h, w, 3).copy()
        elif enc == "rgb8":
            full = np.frombuffer(bytes(msg.data), np.uint8).reshape(h, w, 3)[:, :, ::-1]
        else:
            raise ValueError(f"不支持的图像编码: {enc}")
        mono = full[:h // 2] if self.channel == "top" else full[h // 2:]
        if self.rotation == "cw90":
            mono = cv2.rotate(mono, cv2.ROTATE_90_CLOCKWISE)
        elif self.rotation == "ccw90":
            mono = cv2.rotate(mono, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return mono

    def grab_top_bgr(self, msg=None):
        """返回已校正方向的 TOP 单目 BGR 图；无帧返回 None。"""
        if msg is None:
            with self._lock:
                msg = self._msg
        if msg is None:
            return None
        return self._decode(msg)

    def latest(self):
        """返回 (seq, frame, age_s)；无帧返回 None。

        只有帧序号变化时才解码，避免同一帧反复解码/反复推理。
        """
        with self._lock:
            msg = self._msg
            seq = self._seq
            recv = self._recv_mono
        if msg is None:
            return None
        age = max(0.0, time.monotonic() - recv)
        if seq != self._cached_seq:
            self._cached_frame = self._decode(msg)
            self._cached_seq = seq
        return seq, self._cached_frame, age

    def capture_stats(self) -> dict:
        with self._lock:
            frames = self._frames
            recent = list(self._recent)
        fps = None
        if len(recent) >= 2 and recent[-1] > recent[0]:
            fps = round((len(recent) - 1) / (recent[-1] - recent[0]), 2)
        return {"frames": frames, "fps": fps}

    def grab_fresh(self, after_ts: float):
        """取 after_ts 之后到达的最新帧（保证每轮都是新画面）。"""
        end = time.monotonic() + FRAME_WAIT_S
        while time.monotonic() < end:
            with self._lock:
                recv = self._recv_mono
            if recv > after_ts:
                try:
                    item = self.latest()
                except ValueError as exc:
                    return ("error", str(exc))
                if item is not None:
                    return item[1]
            time.sleep(0.01)
        return None

    def teardown(self) -> None:
        try:
            self.executor.shutdown()
            self._spin_worker.join(timeout=3)
            if self._spin_worker.is_alive():
                print("[vision] spin worker still active",flush=True)
            self.node.destroy_node()
            self._rclpy.try_shutdown()
        except Exception:
            pass


def handle_identify(assist: CondimentAssist, frame_src: FrameSource,
                    infer_lock: threading.Lock) -> dict:
    t0 = time.monotonic()
    got = frame_src.grab_fresh(after_ts=t0)
    if got is None:
        return {"ok": False, "error": "no_frame"}
    if isinstance(got, tuple):
        return {"ok": False, "error": got[1]}
    with infer_lock:
        res = assist.identify(got)
    m = res["match"]
    return {
        "ok": True,
        "matched": bool(m.get("matched")),
        "condiment": m.get("condiment"),
        "name_zh": m.get("name_zh", ""),
        "name_en": m.get("name_en", ""),
        "confidence": m.get("confidence", 0.0),
        "reason": m.get("reason", ""),
        "evidence": m.get("evidence", []),
        "ocr_items": res["ocr_items"],
        "full_shape": res["full_shape"],
        "roi_shape": res["roi_shape"],
        "timing": res["timing"],
        "elapsed_ms": res["elapsed_ms"],
        "capture_age_ms": round((time.monotonic() - t0) * 1000, 1),
    }


class StreamSession:
    """一条 stream_start 连接：持续最新帧推理 + 事件推送。

    稳定性投票/去重/播报都在语音侧，本组件只负责真实推理与指标。
    """

    def __init__(self, conn: socket.socket, assist: CondimentAssist,
                 frame_src: FrameSource, req: dict,
                 infer_lock: threading.Lock) -> None:
        self.conn = conn
        self.assist = assist
        self.frame_src = frame_src
        self.infer_lock = infer_lock
        self.max_frame_age_s = float(req.get("max_frame_age_s", 1.0))
        self._stop = threading.Event()
        self.guided = bool(req.get("guided"))
        self.gate = (0 if self.guided else -1, -1)
        self._send_lock = threading.Lock()
        self._last_seq = None
        self.stats = RunStats()
        self.monitor = SystemMonitor()
        self._started = time.monotonic()

    # -- 通信 ---------------------------------------------------------- #
    def send(self, obj: dict) -> bool:
        try:
            data = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
            with self._send_lock:
                self.conn.sendall(data)
            return True
        except OSError:
            self._stop.set()
            return False

    def _cmd_reader(self) -> None:
        self.conn.settimeout(0.5)
        buf = b""
        while not self._stop.is_set():
            try:
                chunk = self.conn.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if not line:
                    continue
                try:
                    cmd = json.loads(line.decode("utf-8", "replace"))
                except ValueError:
                    continue
                if self.guided and cmd.get("cmd") == "attempt":
                    token = cmd.get("token")
                    if type(token) is int and token >= 0:
                        self.gate = (token, self.frame_src.capture_stats()["frames"])
                    continue
                if str(cmd.get("cmd", "")).lower() in ("stop", "close", "bye"):
                    self._stop.set()
                    return
        self._stop.set()

    def stop(self) -> None:
        self._stop.set()

    # -- 主循环 -------------------------------------------------------- #
    def run(self) -> None:
        cap = self.frame_src.capture_stats()
        self.send({
            "ok": True,
            "event": "started",
            "guided": self.guided,
            # 不调用 latest()：那会消耗/解码首帧，导致真正的首帧没进入推理
            "camera_ready": int(cap.get("frames", 0)) > 0,
            "capture_fps": cap.get("fps"),
            "max_frame_age_s": self.max_frame_age_s,
            "pid": os.getpid(),
        })
        self.monitor.start()
        threading.Thread(target=self._cmd_reader, name="vision-stream-cmd",
                         daemon=True).start()
        last_stats = last_start = 0.0
        first = prev = None
        longest = background = 0
        audit=None
        if self.guided:
            try:
                import tempfile
                folder=os.path.join(BASE_DIR,"logs","xc_live")
                os.makedirs(folder,exist_ok=True)
                audit=tempfile.NamedTemporaryFile(mode="w",encoding="utf8",dir=folder,
                    prefix=time.strftime("%Y%m%d_%H%M%S_"),suffix=".jsonl",delete=False)
                print("[XC LIVE]",audit.name,flush=True)
            except OSError as err:
                print("[XC log]",err,flush=True)
        def record(**fields):
            nonlocal audit
            if audit is not None:
                try:
                    audit.write(json.dumps(fields,ensure_ascii=False)+"\n")
                    audit.flush()
                except OSError as err:
                    print("[XC log]",err,flush=True)
                    audit=None
        try:
            while not self._stop.is_set():
                token, floor = self.gate
                # XC_LIVE_V3. Zero means observe without voting.
                if token == 0 and last_start:
                    delay=0.5-(time.monotonic()-last_start)
                    if delay>0:
                        self._stop.wait(min(delay,0.03))
                        continue
                try:
                    item = self.frame_src.latest()
                except ValueError as exc:
                    self.stats.note_error()
                    self.send({"event": "error", "error": str(exc)})
                    self._stop.wait(0.2)
                    continue
                if item is None:
                    self._stop.wait(0.05)
                    continue
                seq, frame, age = item
                if seq <= floor or (self._last_seq is not None and seq <= self._last_seq):
                    self._stop.wait(0.005)
                    continue
                self._last_seq = seq
                if age > self.max_frame_age_s:
                    self.stats.note_stale()
                    self.send({"event": "stale", "seq": seq,
                               "age_ms": round(age * 1000, 1)})
                    continue

                last_start=time.monotonic()
                t0 = time.perf_counter()
                try:
                    with self.infer_lock:
                        if self.gate[0] != token:
                            continue
                        if self.guided:
                            from condiment_reader.xc_guided_cn import identify
                            res = identify(self, token, frame)
                            if self.gate[0] != token or self._stop.is_set():
                                continue
                        else:
                            res = self.assist.identify(frame)
                except Exception as exc:  # 单帧异常不拖垮会话
                    self.stats.note_error()
                    self.send({"event": "error", "seq": seq,
                               "error": f"{type(exc).__name__}: {exc}"})
                    self._stop.wait(0.05)
                    continue
                latency_ms = (time.perf_counter() - t0) * 1000.0

                match = res.get("match") or {}
                matched = bool(match.get("matched"))
                key = match.get("condiment") if matched else None
                items = [{"text": str(it.get("text", "")),
                          "confidence": float(it.get("confidence", 0.0))}
                         for it in (res.get("ocr_items") or [])]
                ocr_text = " | ".join(it["text"] for it in items[:4]
                                      if it["text"])
                now = time.monotonic()
                self.stats.record_inference(
                    latency_ms, key, ocr_text,
                    name_en=match.get("name_en", ""),
                    name_zh=match.get("name_zh", ""),
                    confirmed=None, now=now)
                cap = self.frame_src.capture_stats()
                if self.guided:
                    if first is None: first=last_start
                    gap=0 if prev is None else now-prev
                    prev=now
                    longest=max(longest,gap)
                    background+=int(token==0)
                    count=self.stats.total_inferences
                    elapsed=max(now-first,0.000001)
                    mon=self.monitor.sample() or {}
                    live=dict(total_inferences=count,background=background,
                        live_s=round(elapsed,2),live_fps=round(count/elapsed,2),
                        live_ms=round(latency_ms,1),longest_gap_s=round(longest,3),
                        bpu_ratio=mon.get("bpu_ratio"),cpu_percent=mon.get("cpu_percent"),
                        temp_c=mon.get("temp_c"),capture_fps=cap.get("fps"),
                        total_errors=self.stats.total_errors)
                    record(event="frame",seq=int(seq),attempt_id=token,start=last_start,end=now,
                           gap_s=round(gap,3),timing=res.get("timing"),**live)
                    if now-last_stats>=0.5 or token:
                        self.send(dict(event="stats",ts_mono=now,**live))
                        last_stats=now
                    if token==0: continue
                self.send({
                    "event": "inference",
                    "seq": seq,
                    "attempt_id": token,
                    "ts_mono": round(now, 3),
                    "matched": matched,
                    "condiment": key,
                    "name_en": match.get("name_en", ""),
                    "name_zh": match.get("name_zh", ""),
                    "confidence": match.get("confidence"),
                    "reason": match.get("reason", ""),
                    "ocr_items": items,
                    "timing": res.get("timing") or {},
                    "latency_ms": round(latency_ms, 1),
                    "capture_age_ms": round(age * 1000, 1),
                    "infer_fps": self.stats.infer_fps(now),
                    "total_inferences": self.stats.total_inferences,
                    "capture_fps": cap.get("fps"),
                })

                if now - last_stats >= 1.0:
                    last_stats = now
                    mon = self.monitor.sample() or {}
                    self.send({
                        "event": "stats",
                        "ts_mono": round(time.monotonic(), 3),
                        "capture_fps": cap.get("fps"),
                        "capture_frames": cap.get("frames", 0),
                        "infer_fps": self.stats.infer_fps(now),
                        "total_inferences": self.stats.total_inferences,
                        "total_errors": self.stats.total_errors,
                        "stale_frames": self.stats.stale_frames,
                        "avg_latency_ms": self.stats.avg_latency_ms(),
                        "bpu_ratio": mon.get("bpu_ratio"),
                        "bpu_freq_mhz": mon.get("bpu_freq_mhz"),
                        "cpu_percent": mon.get("cpu_percent"),
                        "temp_c": mon.get("temp_c"),
                    })
        finally:
            if audit is not None:
                record(event="end",frames=self.stats.total_inferences,background=background,
                       errors=self.stats.total_errors,longest_gap_s=longest,
                       span_s=round(prev-first,3) if prev is not None else 0)
                if audit is not None: audit.close()
            self.monitor.stop()
            self.send({
                "event": "stopped",
                "duration_s": round(time.monotonic() - self._started, 1),
                "total_inferences": self.stats.total_inferences,
                "total_errors": self.stats.total_errors,
                "stale_frames": self.stats.stale_frames,
            })
            try:
                self.conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


def serve() -> int:
    os.makedirs(os.path.dirname(SOCK_PATH), exist_ok=True)
    if os.path.exists(SOCK_PATH):
        try:
            os.unlink(SOCK_PATH)
        except OSError:
            pass

    print("[vision] 加载 OCR 引擎...", flush=True)
    t0 = time.monotonic()
    assist = CondimentAssist(enable_voice=False, enable_llm=False)
    print(f"[vision] OCR 引擎就绪 {time.monotonic() - t0:.1f}s", flush=True)

    print(f"[vision] 连接相机 {assist.cfg.get('camera', {}).get('topic')}...",
          flush=True)
    frame_src = FrameSource(assist)
    ready = frame_src.wait_ready()
    print(f"[vision] 相机{'就绪' if ready else '未收到画面(服务仍可用, 识别会返回 no_frame)'}",
          flush=True)

    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(SOCK_PATH)
    os.chmod(SOCK_PATH, 0o660)
    server.listen(4)
    running = {"flag": True}
    active = {"session": None}
    state_lock = threading.RLock()
    infer_lock = threading.Lock()

    def stop_active() -> None:
        with state_lock:
            sess = active["session"]
            active["session"] = None
        if sess is not None:
            sess.stop()

    def _on_term(*_a) -> None:
        running["flag"] = False
        stop_active()
        try:
            server.close()
        except OSError:
            pass

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)
    print(f"[vision] 服务就绪: {SOCK_PATH}", flush=True)

    def handle_conn(conn: socket.socket) -> None:
        conn.settimeout(60.0)
        sess = None
        try:
            buf = b""
            while b"\n" not in buf:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                buf += chunk
            line = buf.split(b"\n", 1)[0].decode("utf-8", "replace").strip()
            if not line:
                return
            try:
                req = json.loads(line)
            except ValueError:
                conn.sendall(b'{"ok": false, "error": "bad_request"}\n')
                return
            action = req.get("action", "")
            if action == "ping":
                with state_lock:
                    streaming = active["session"] is not None
                cap = frame_src.capture_stats()
                resp = {"ok": True, "service": "condiment_vision",
                        "camera_ready": int(cap.get("frames", 0)) > 0,
                        "streaming": streaming}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
            elif action == "identify":
                resp = handle_identify(assist, frame_src, infer_lock)
                conn.sendall((json.dumps(resp, ensure_ascii=False) + "\n")
                             .encode("utf-8"))
            elif action == "stream_start":
                stop_active()
                sess = StreamSession(conn, assist, frame_src, req, infer_lock)
                with state_lock:
                    active["session"] = sess
                print(f"[vision] 连续流开始 max_age={sess.max_frame_age_s}s",
                      flush=True)
                sess.run()
                print(f"[vision] 连续流结束 推理 {sess.stats.total_inferences} 次",
                      flush=True)
            elif action == "stop":
                resp = {"ok": True, "bye": True}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                running["flag"] = False
                stop_active()
                try:
                    server.close()
                except OSError:
                    pass
            else:
                resp = {"ok": False, "error": "unknown_action"}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
        except Exception as exc:  # 单连接异常不拖垮服务
            try:
                conn.sendall((json.dumps({"ok": False, "error": str(exc)}) + "\n")
                             .encode("utf-8"))
            except OSError:
                pass
        finally:
            with state_lock:
                if active["session"] is sess:
                    active["session"] = None
            if sess is not None:
                sess.stop()
            try:
                conn.close()
            except OSError:
                pass

    try:
        while running["flag"]:
            try:
                conn, _ = server.accept()
            except OSError:
                break
            threading.Thread(target=handle_conn, args=(conn,),
                             name="vision-conn", daemon=True).start()
    finally:
        running["flag"] = False
        stop_active()
        try:
            server.close()
        except OSError:
            pass
        try:
            os.unlink(SOCK_PATH)
        except OSError:
            pass
        with infer_lock:
            frame_src.teardown()
            assist.close()
            if hasattr(assist,"xc_reader"):
                assist.xc_reader=None
        print("[vision] 服务退出", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(serve())
