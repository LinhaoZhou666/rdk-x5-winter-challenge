# -*- coding: utf-8 -*-
"""离线测试：vision_service 的连续推理流（不启动相机 / 不加载 BPU）。

用 socketpair + 假帧源/假识别器验证：
  - stream_start 后持续推送 inference 事件；
  - 同一帧序号绝不重复推理；
  - 过期帧只上报 stale，不进入识别；
  - 客户端 {"cmd":"stop"} 能结束会话并释放线程。

运行：
    cd /home/sunrise/Chinese-Cooking-Assistant
    .venv_vis/bin/python -m pytest tests/condiment/test_vision_stream.py -q
"""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import condiment_reader.vision_service as vs  # noqa: E402


class FakeMonitor:
    def start(self):
        pass

    def stop(self, timeout_s: float = 2.0):
        pass

    def sample(self):
        return {"cpu_percent": 12.0, "temp_c": 45.0,
                "bpu_ratio": 33.0, "bpu_freq_mhz": 1000.0}


class FakeFrameSource:
    def __init__(self, ages=None):
        self.seq = 0
        self.ages = list(ages or [])
        self.frames = 0

    def latest(self):
        self.seq += 1
        age = self.ages.pop(0) if self.ages else 0.0
        self.frames += 1
        return self.seq, object(), age

    def capture_stats(self):
        return {"frames": self.frames, "fps": 25.0}


class FakeAssist:
    def __init__(self):
        self.calls = 0

    def identify(self, _frame):
        self.calls += 1
        return {
            "match": {"matched": True, "condiment": "soy_light",
                      "name_en": "light soy sauce", "name_zh": "生抽",
                      "confidence": 0.93},
            "ocr_items": [{"text": "PREMIUM LIGHT SOY", "confidence": 0.95}],
            "timing": {"det_ms": 10.0, "rec_ms": 40.0},
        }


def _read_until_stopped(cli, limit=20):
    events = []
    f = cli.makefile("rb")
    cli.settimeout(3.0)
    for _ in range(limit):
        line = f.readline()
        if not line:
            break
        ev = json.loads(line.decode("utf-8"))
        events.append(ev)
        if ev.get("event") == "inference":
            try:
                cli.sendall(b'{"cmd": "stop"}\n')
            except OSError:
                pass
        if ev.get("event") == "stopped":
            break
    return events


def _run(ages=None):
    old_monitor = vs.SystemMonitor
    vs.SystemMonitor = FakeMonitor
    srv, cli = socket.socketpair()
    fs = FakeFrameSource(ages=ages)
    assist = FakeAssist()
    sess = vs.StreamSession(srv, assist, fs, {"max_frame_age_s": 1.0},
                            threading.Lock())
    t = threading.Thread(target=sess.run, daemon=True)
    t.start()
    events = _read_until_stopped(cli)
    t.join(3.0)
    cli.close()
    srv.close()
    vs.SystemMonitor = old_monitor
    return events, assist, fs


def test_stream_emits_unique_inferences_and_stops():
    events, assist, _fs = _run()
    kinds = [e.get("event") for e in events]
    assert "started" in kinds
    assert "inference" in kinds
    assert "stopped" in kinds
    seqs = [e["seq"] for e in events if e.get("event") == "inference"]
    assert len(seqs) == len(set(seqs))
    assert assist.calls >= 1
    inf = next(e for e in events if e.get("event") == "inference")
    assert inf["condiment"] == "soy_light"
    assert inf["ocr_items"][0]["text"] == "PREMIUM LIGHT SOY"
    assert inf["latency_ms"] >= 0


def test_stale_frame_is_not_inferred():
    # 第一帧 age=2s（超过阈值），第二帧 age=0；第一帧只能报 stale
    events, assist, _fs = _run(ages=[2.0, 0.0])
    kinds = [e.get("event") for e in events]
    assert "stale" in kinds
    stale = next(e for e in events if e.get("event") == "stale")
    assert stale["age_ms"] >= 1000
    inf = [e for e in events if e.get("event") == "inference"]
    assert len(inf) >= 1
    # 过期帧的 seq 不应出现在 inference 中
    assert stale["seq"] not in [e["seq"] for e in inf]
    assert assist.calls == len(inf)