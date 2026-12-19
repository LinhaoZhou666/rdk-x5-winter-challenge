#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""continuous_seasoning.py — 连续调料识别 + 自动语音播报（独立启动）。

启动（摄像头模式，默认英文）:
    cd /home/sunrise/Chinese-Cooking-Assistant
    ./camera_service.sh start                 # 相机未启动时才需要
    source /opt/tros/humble/setup.bash
    .venv_vis/bin/python tools/continuous_seasoning.py --lang en

中文模式:
    .venv_vis/bin/python tools/continuous_seasoning.py --lang zh

离线回放（不启动摄像头，用已有图片验证真实 BPU 推理链路）:
    .venv_vis/bin/python tools/continuous_seasoning.py --replay output/condiment/20261216_000035 \
        --duration 10 --no-voice

特性:
    - 自动持续取最新帧，持续执行真实 PP-OCRv3 BPU 推理，无需回车/语音触发；
    - 采集 / 推理 / 播报三线程分离，播报期间推理不中断；
    - 5 次推理中 3 次同一调料才确认；同一瓶只播一次；离场 2s 后允许重播；
    - 待播报结果单槽最新覆盖 + TTL 过期，杜绝语音任务积压；
    - 终端实时仪表盘 + 带时间戳日志（events.jsonl / dashboard.log / summary.json）；
    - Ctrl+C 安全退出，释放相机、BPU 推理与音频子进程。

不调用 DeepSeek；播报文本全部为本地预设。
"""

from __future__ import annotations

import argparse
import collections
import glob
import os
import signal
import sys
import time

import cv2
import numpy as np
import yaml

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from condiment_reader.assist import CondimentAssist  # noqa: E402
from condiment_reader.continuous_runtime import (  # noqa: E402
    ContinuousRunner,
    PrintSpeaker,
    SystemMonitor,
    TTSWorker,
    render_dashboard,
)


# --------------------------------------------------------------------------- #
# 相机: rclpy 订阅，后台 spin，只保留最新帧
# --------------------------------------------------------------------------- #
class RosFrameSource:
    def __init__(self, cam_cfg: dict) -> None:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image

        self._rclpy = rclpy
        self.topic = cam_cfg.get("topic", "/image_combine_raw")
        self.channel = cam_cfg.get("channel", "top")
        self.rotation = cam_cfg.get("rotation", "cw90")
        self._msg = None
        self._seq = 0
        self._recv = 0.0
        self._count = 0
        self._recent = collections.deque()
        self._lock = __import__("threading").Lock()
        self._cached_seq = -1
        self._cached_frame = None
        self._start = time.monotonic()

        rclpy.init(args=None)
        self.node = Node("continuous_seasoning")
        self.node.create_subscription(
            Image, self.topic, self._on_image, qos_profile_sensor_data)
        self.executor = rclpy.executors.SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self._spin = __import__("threading").Thread(
            target=self.executor.spin, daemon=True)
        self._spin.start()

    def _on_image(self, msg) -> None:
        now = time.monotonic()
        with self._lock:
            self._msg = msg
            self._seq += 1
            self._recv = now
            self._count += 1
            self._recent.append(now)
            while self._recent and now - self._recent[0] > 5.0:
                self._recent.popleft()

    def wait_ready(self, timeout_s: float = 8.0) -> bool:
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            with self._lock:
                if self._msg is not None:
                    return True
            time.sleep(0.05)
        return False

    def _decode(self, msg) -> np.ndarray:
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

    def latest(self):
        with self._lock:
            msg, seq, recv = self._msg, self._seq, self._recv
        if msg is None:
            return None
        if seq == self._cached_seq:
            frame = self._cached_frame
        else:
            frame = self._decode(msg)
            self._cached_seq = seq
            self._cached_frame = frame
        return seq, frame, max(0.0, time.monotonic() - recv)

    def capture_stats(self) -> dict:
        with self._lock:
            frames = self._count
            recent = list(self._recent)
        fps = None
        if len(recent) >= 2 and recent[-1] > recent[0]:
            fps = (len(recent) - 1) / (recent[-1] - recent[0])
        return {"frames": frames, "fps": fps}

    def close(self) -> None:
        try:
            self.executor.shutdown()
            self.node.destroy_node()
            self._rclpy.try_shutdown()
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# 离线回放: 循环输出已有图片（真实 BPU 推理, 无需相机）
# --------------------------------------------------------------------------- #
class ReplayFrameSource:
    def __init__(self, image_paths, interval_s: float = 0.15) -> None:
        self.images = [cv2.imread(p) for p in image_paths]
        self.images = [im for im in self.images if im is not None]
        if not self.images:
            raise RuntimeError("回放目录中没有可读图片")
        self.interval_s = float(interval_s)
        self.seq = 0
        self._last = 0.0
        self._times = collections.deque()
        self._start = time.monotonic()

    def latest(self):
        now = time.monotonic()
        if now - self._last < self.interval_s:
            return None
        self._last = now
        idx = self.seq % len(self.images)
        self.seq += 1
        self._times.append(now)
        while self._times and now - self._times[0] > 5.0:
            self._times.popleft()
        return self.seq, self.images[idx], 0.0

    def capture_stats(self) -> dict:
        fps = None
        if len(self._times) >= 2 and self._times[-1] > self._times[0]:
            fps = (len(self._times) - 1) / (self._times[-1] - self._times[0])
        return {"frames": self.seq, "fps": fps}

    def close(self) -> None:
        pass


# --------------------------------------------------------------------------- #
def build_infer(assist: CondimentAssist):
    """把 CondimentAssist.identify(真实 BPU) 适配为 Runner 需要的结构。"""

    def infer(frame):
        res = assist.identify(frame)
        match = res.get("match", {})
        return {
            "matched": bool(match.get("matched")),
            "condiment": match.get("condiment"),
            "name_en": match.get("name_en", ""),
            "name_zh": match.get("name_zh", ""),
            "ocr_items": res.get("ocr_items", []),
            "timing": res.get("timing", {}),
            "match": match,
        }

    return infer


def print_bpu_banner(assist: CondimentAssist) -> None:
    eng = assist.engine
    version = "N/A"
    try:
        import hbm_runtime
        version = getattr(hbm_runtime, "__version__", "N/A")
    except Exception:
        pass
    print("[BPU] hbm_runtime =", version)
    print(f"[BPU] det 模型 = {eng.cfg.det_model_path} "
          f"({eng.det_input_w}x{eng.det_input_h} NV12)")
    print(f"[BPU] rec 模型 = {eng.cfg.rec_model_path} (48x320 RGB)")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="连续调料识别 + 自动语音播报（独立启动）")
    ap.add_argument("--lang", choices=["en", "zh"], default=None,
                    help="播报语言（默认读配置，缺省 en）")
    ap.add_argument("--config", default=os.path.join(
        BASE_DIR, "config", "continuous_seasoning.yaml"))
    ap.add_argument("--no-voice", action="store_true", help="只打印不播报")
    ap.add_argument("--no-greeting", action="store_true", help="跳过启动问候语")
    ap.add_argument("--duration", type=float, default=0.0,
                    help="运行指定秒数后自动退出（0=直到 Ctrl+C）")
    ap.add_argument("--replay", default="",
                    help="离线回放图片目录（不启动摄像头，验证 BPU 链路）")
    ap.add_argument("--replay-interval", type=float, default=0.15)
    ap.add_argument("--no-display", action="store_true", help="不刷新终端仪表盘")
    ap.add_argument("--no-metrics", action="store_true",
                    help="不采集 CPU/温度/BPU（全部显示 N/A）")
    ap.add_argument("--tag", default="", help="日志目录后缀")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    lang = (args.lang or cfg.get("language", "en")).lower()
    lang = "zh" if lang.startswith("zh") else "en"

    # 1) 真实 BPU OCR 引擎（复用现有 CondimentAssist: ROI + 匹配）
    t0 = time.perf_counter()
    assist = CondimentAssist(
        config_path=os.path.join(BASE_DIR, cfg.get("assist_config",
                                                   "config/condiment_assist.yaml")),
        language=lang, enable_voice=False, enable_llm=False)
    init_s = time.perf_counter() - t0
    print(f"[引擎] PP-OCRv3 det+rec 加载完成 {init_s:.1f}s | 语言={lang} "
          f"| ROI={assist.roi}")
    print_bpu_banner(assist)

    # 2) 播报（本地 TTS 子进程，支持中/英）
    if args.no_voice:
        speaker = PrintSpeaker()
        print("[语音] --no-voice：只打印播报文本")
    else:
        try:
            speaker = TTSWorker(BASE_DIR, lang=lang)
            print("[语音] TTS 子进程已启动（首次合成需加载模型，约 15s）")
        except Exception as exc:
            speaker = PrintSpeaker()
            print(f"[语音] TTS 不可用，退回只打印: {exc}")

    # 3) 帧源: 相机 或 离线回放
    if args.replay:
        paths = []
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            paths += glob.glob(os.path.join(args.replay, ext))
        # 回放时优先使用原始帧，排除带标注的 result/vis 图
        raw = [p for p in paths
               if "result" not in os.path.basename(p).lower()
               and "comparison" not in os.path.basename(p).lower()]
        paths = raw or paths
        paths.sort()
        if not paths:
            print(f"[错误] 回放目录没有图片: {args.replay}")
            return 2
        source = ReplayFrameSource(paths, args.replay_interval)
        print(f"[采集] 离线回放 {len(paths)} 张图片, 间隔 {args.replay_interval}s")
    else:
        cam = assist.cfg.get("camera", {})
        source = RosFrameSource(cam)
        print(f"[采集] 订阅 {cam.get('topic')} 通道={cam.get('channel')} "
              f"旋转={cam.get('rotation')}")
        if not source.wait_ready(8.0):
            print("[错误] 8s 内未收到相机画面，请先执行 ./camera_service.sh start")
            source.close()
            speaker.close()
            assist.close()
            return 2

    # 4) 系统指标
    metrics = None
    if not args.no_metrics:
        mcfg = cfg.get("metrics", {})
        metrics = SystemMonitor(
            interval_s=float(mcfg.get("interval_s", 1.0)),
            bpu_interval_s=float(mcfg.get("bpu_interval_s", 5.0)))

    log_root = os.path.join(BASE_DIR, cfg.get("log_dir", "logs/continuous_seasoning"))
    runner = ContinuousRunner(
        source, build_infer(assist),
        speak_fn=speaker.speak, lang=lang,
        window_size=int(cfg.get("window_size", 5)),
        min_votes=int(cfg.get("min_votes", 3)),
        clear_after_s=float(cfg.get("clear_after_s", 2.0)),
        pending_ttl_s=float(cfg.get("pending_ttl_s", 6.0)),
        confirm_hold=int(cfg.get("confirm_hold", 2)),
        max_frame_age_s=float(cfg.get("max_frame_age_s", 1.0)),
        greeting=bool(cfg.get("greeting", True)) and not args.no_greeting,
        metrics=metrics, log_dir=log_root,
        display_interval_s=float(cfg.get("display_interval_s", 0.5)),
        log_interval_s=float(cfg.get("log_interval_s", 1.0)),
        speaker_status=getattr(speaker, "status", None),
        closer=lambda: (speaker.close(), assist.close()),
        tag=args.tag or f"lang_{lang}")

    print(f"[配置] 投票 {runner.tracker.window_size}/{runner.tracker.min_votes} "
          f"| 清除 {runner.tracker.clear_after_s}s | 待播报 TTL "
          f"{runner.scheduler.pending_ttl_s}s | 连续确认 "
          f"{runner.scheduler.confirm_hold} 次 | 过期帧阈值 {runner.max_frame_age_s}s")
    print(f"[日志] {runner.logger.dir}")
    print("[提示] Ctrl+C 安全退出并释放摄像头 / 推理 / 音频资源")

    header = "=" * 24 + " Continuous Seasoning Recognition " + "=" * 24

    def display(snap):
        if args.no_display:
            return
        if sys.stdout.isatty():
            print("\033[H\033[2J", end="")
        print(header)
        print(render_dashboard(snap))
        print("-" * 88)
        print(f" log: {runner.logger.dir}")

    def _on_term(*_a):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _on_term)

    try:
        runner.run_forever(display, duration_s=args.duration)
    except KeyboardInterrupt:
        print("\n[退出] 收到 Ctrl+C，正在释放摄像头 / 推理 / 音频资源...")
    finally:
        runner.stop()

    snap = runner.snapshot()
    print(f"[统计] 运行 {snap['running_hms']} | 推理 {snap['total_inferences']} 次 "
          f"| 实际推理 FPS {snap['infer_fps'] or 'N/A'} "
          f"| 播报 {snap['spoken_count']} 次 | 错误 {snap['total_errors']}")
    print(f"[日志] events.jsonl    : {runner.logger.events_path}")
    print(f"[日志] dashboard.log   : {runner.logger.dashboard_path}")
    print(f"[日志] summary.json    : {runner.logger.summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())