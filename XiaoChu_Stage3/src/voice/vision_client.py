# -*- coding: utf-8 -*-
"""vision_client — 语音侧(.venv_voice)访问视觉服务的轻量客户端。

标准库 socket + JSON 行协议，无第三方依赖。视觉服务不可用/超时
返回 None / False，由调用方走语音兜底提示，不影响正常对话。

除原有单次 identify 外，新增 VisionStream：
    stream_start 建连后，服务端持续推送每次真实 BPU 推理结果；
    本类只负责收事件、限量排队，稳定投票与播报仍由语音侧控制。
"""

from __future__ import annotations

import json
import os
import queue
import socket
import threading
from typing import Dict, Optional


class VisionClient:
    def __init__(self, sock_path: str, timeout_s: float = 25.0) -> None:
        self.sock_path = sock_path
        self.timeout_s = timeout_s

    def _request(self, payload: dict, timeout_s: float) -> Optional[dict]:
        if not os.path.exists(self.sock_path):
            return None
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(timeout_s)
        try:
            s.connect(self.sock_path)
            s.sendall((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
            buf = b""
            while b"\n" not in buf:
                chunk = s.recv(65536)
                if not chunk:
                    return None
                buf += chunk
            line = buf.split(b"\n", 1)[0].decode("utf-8", "replace").strip()
            if not line:
                return None
            return json.loads(line)
        except (OSError, ValueError):
            return None
        finally:
            try:
                s.close()
            except OSError:
                pass

    def ping(self) -> bool:
        r = self._request({"action": "ping"}, timeout_s=self.timeout_s)
        return bool(r and r.get("ok"))

    def identify(self, timeout_s: Optional[float] = None) -> Optional[dict]:
        """单次识别（服务抓当前最新帧推理一次）。失败返回 None。"""
        r = self._request({"action": "identify"},
                          timeout_s=timeout_s or self.timeout_s)
        if not r or not r.get("ok"):
            return None
        return r


class VisionStream:
    """连续的 vision.sock 事件流（服务端持续推理，客户端只读）。

    - 建连时发送 stream_start，等待 {"ok": true, "event": "started"}；
    - 后台读线程把 JSON 事件放进有界队列；队列满时丢最旧事件，
      保证语音侧永远不会处理积压的旧画面/旧结果；
    - close() 会发送 {"cmd": "stop"} 并关闭 socket，服务端推理循环随之退出。
    """

    def __init__(self, sock_path: str, params: Optional[Dict] = None,
                 timeout_s: float = 8.0, queue_size: int = 512) -> None:
        self.sock_path = sock_path
        self.params = dict(params or {})
        self.timeout_s = float(timeout_s)
        self._q: "queue.Queue[dict]" = queue.Queue(maxsize=max(8, int(queue_size)))
        self._sock: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._closed = threading.Event()
        self._prebuffer = b""
        self.dropped = 0
        self.camera_ready = True

    @property
    def alive(self) -> bool:
        return (self._sock is not None and not self._stop.is_set()
                and not self._closed.is_set())

    def open(self) -> bool:
        if not os.path.exists(self.sock_path):
            return False
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout_s)
        try:
            s.connect(self.sock_path)
            payload = {"action": "stream_start"}
            payload.update(self.params)
            s.sendall((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
            buf = b""
            while b"\n" not in buf:
                chunk = s.recv(65536)
                if not chunk:
                    raise OSError("vision stream closed before ack")
                buf += chunk
            line, rest = buf.split(b"\n", 1)
            ack = json.loads(line.decode("utf-8", "replace"))
            if not ack.get("ok"):
                raise OSError(ack.get("error") or "stream_start rejected")
            if self.params.get("guided") and not ack.get("guided"):
                raise OSError("Restart the updated vision service first")
            s.settimeout(None)
            self._sock = s
            self.camera_ready = bool(ack.get("camera_ready", True))
            self._prebuffer = rest
            self._stop.clear()
            self._closed.clear()
            self._thread = threading.Thread(
                target=self._reader, name="vision-stream", daemon=True)
            self._thread.start()
            return True
        except (OSError, ValueError):
            try:
                s.close()
            except OSError:
                pass
            self._sock = None
            return False

    def set_attempt(self, token: int) -> None:
        if not self.alive:
            raise OSError("Vision stream unavailable")
        msg = {"cmd": "attempt", "token": int(token)}
        self._sock.sendall((json.dumps(msg)+"\n").encode("utf-8"))

    def _push(self, event: dict) -> None:
        try:
            self._q.put_nowait(event)
        except queue.Full:
            # 只保留最新事件：丢掉最旧的一条，绝不阻塞读线程/推理进程
            self.dropped += 1
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(event)
            except queue.Full:
                pass

    def _reader(self) -> None:
        try:
            if self._prebuffer:
                for line in self._prebuffer.split(b"\n"):
                    line = line.strip()
                    if line:
                        self._push(json.loads(line.decode("utf-8", "replace")))
                self._prebuffer = b""
            f = self._sock.makefile("rb")
            for line in f:
                if self._stop.is_set():
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    self._push(json.loads(line.decode("utf-8", "replace")))
                except ValueError:
                    continue
        except (OSError, ValueError, AttributeError):
            pass
        finally:
            self._closed.set()

    def poll(self, timeout_s: float = 0.0) -> Optional[dict]:
        try:
            if timeout_s and timeout_s > 0:
                return self._q.get(timeout=timeout_s)
            return self._q.get_nowait()
        except queue.Empty:
            return None

    def close(self) -> None:
        self._stop.set()
        s = self._sock
        self._sock = None
        if s is not None:
            try:
                s.sendall(b'{"cmd": "stop"}\n')
            except OSError:
                pass
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                s.close()
            except OSError:
                pass
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        self._closed.set()
