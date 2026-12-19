#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""condiment_assist.py — 调料主动识别（三轮语音引导）。

离线验证（不启动摄像头/不播报/不调 LLM）:
    .venv_vis/bin/python tools/condiment_assist.py --offline

摄像头模式（需 camera_service.sh 已在运行，不重复启动摄像头）:
    source /opt/tros/humble/setup.bash
    .venv_vis/bin/python tools/condiment_assist.py            # 中文
    .venv_vis/bin/python tools/condiment_assist.py --lang en  # 英文
    .venv_vis/bin/python tools/condiment_assist.py --no-voice # 只打印不播报

按回车触发一次识别：之后自动采集新画面，最多三轮，无需再按回车。
识别成功即结束并回答；三轮失败提示用户直接口述。q 退出。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from condiment_reader.assist import CondimentAssist  # noqa: E402

TEST_DIRS = ["20261215_235927", "20261216_000027", "20261216_000035",
             "20261216_000056", "20261216_000102"]


def nv12_to_bgr(data: bytes, w: int, h: int) -> np.ndarray:
    yuv = np.frombuffer(data, dtype=np.uint8).reshape(h * 3 // 2, w)
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_NV12)


def run_offline(assist: CondimentAssist, dirs, image_path: str = "") -> int:
    tasks = ([image_path] if image_path else
             [os.path.join(BASE_DIR, "output", "condiment", d, "raw.jpg") for d in dirs])
    out_root = os.path.join(BASE_DIR, "output", "condiment", "offline_5tests")
    os.makedirs(out_root, exist_ok=True)
    report = {}
    for i, path in enumerate(tasks, 1):
        img = cv2.imread(path)
        if img is None:
            print(f"[{i}] 无法读取 {path}")
            continue
        res = assist.identify(img)
        m = res["match"]
        name = f"Test {i} {os.path.basename(os.path.dirname(path))}"
        print(f"\n--- {name} | 全图 {res['full_shape'][0]}x{res['full_shape'][1]} "
              f"ROI {res['roi_shape'][0]}x{res['roi_shape'][1]} ---")
        print(f"  检测 {res['timing'].get('det_ms', 0):.0f}ms | 识别 {res['timing'].get('rec_ms', 0):.0f}ms"
              f" | 合计 {res['elapsed_ms']:.0f}ms | 框 {res['num_boxes']} | 有效文本 {len(res['ocr_items'])}")
        for it in res["ocr_items"]:
            print(f"    {it['confidence']:.2f} {it['text']!r}")
        print(f"  => {m['condiment']} {m['name_zh']} conf={m['confidence']} ({m['reason']})")
        report[name] = {"file": path, "ocr_items": res["ocr_items"], "match": m,
                        "timing": res["timing"], "elapsed_ms": res["elapsed_ms"],
                        "full_shape": res["full_shape"], "roi_shape": res["roi_shape"]}
        cv2.imwrite(os.path.join(out_root, f"test{i}_roi.jpg"), res["roi_image"])
    with open(os.path.join(out_root, "assist_roi_match.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"\n[保存] {os.path.join(out_root, 'assist_roi_match.json')}")
    return 0


def run_camera(assist: CondimentAssist):
    import threading
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    cam = assist.cfg.get("camera", {})
    topic = cam.get("topic", "/image_combine_raw")
    channel = cam.get("channel", "top")
    rotation = cam.get("rotation", "cw90")

    rclpy.init(args=None)
    node = Node("condiment_assist")
    latest = {"msg": None, "recv": 0.0, "count": 0}

    def on_image(msg):
        latest["msg"] = msg
        latest["recv"] = time.time()
        latest["count"] += 1

    node.create_subscription(Image, topic, on_image, qos_profile_sensor_data)
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()

    print(f"[摄像头] 订阅 {topic} (通道={channel}, 旋转={rotation})，等待画面...")
    deadline = time.time() + 5.0
    while latest["msg"] is None and time.time() < deadline:
        time.sleep(0.05)
    if latest["msg"] is None:
        print("[错误] 5 秒内未收到画面，请先启动 camera_service.sh")
        executor.shutdown(); node.destroy_node(); rclpy.try_shutdown()
        return 2

    def to_top(msg):
        h, w = msg.height, msg.width
        if msg.encoding == "nv12":
            full = nv12_to_bgr(bytes(msg.data), w, h)
        elif msg.encoding == "bgr8":
            full = np.frombuffer(bytes(msg.data), np.uint8).reshape(h, w, 3)
        elif msg.encoding == "rgb8":
            full = np.frombuffer(bytes(msg.data), np.uint8).reshape(h, w, 3)[:, :, ::-1]
        else:
            raise ValueError(f"不支持的图像编码: {msg.encoding}")
        mono = full[:h // 2] if channel == "top" else full[h // 2:]
        if rotation == "cw90":
            mono = cv2.rotate(mono, cv2.ROTATE_90_CLOCKWISE)
        elif rotation == "ccw90":
            mono = cv2.rotate(mono, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return mono

    def capture():
        """返回调用之后到达的最新帧（保证每轮都是新画面）。"""
        t0 = time.time()
        end = t0 + 3.0
        while time.time() < end:
            if latest["recv"] > t0:
                try:
                    return to_top(latest["msg"])
                except ValueError as exc:
                    print(f"[错误] {exc}")
                    return None
            time.sleep(0.01)
        return None

    assist.prewarm()   # 后台加载 TTS, 用户按回车时已就绪
    print("[使用方法] 把调料瓶标签正对摄像头，按回车开始一次识别（之后自动三轮）；q 退出\n")
    try:
        while rclpy.ok():
            try:
                line = input("回车开始识别 / q 退出 > ").strip().lower()
            except EOFError:
                break
            if line == "q":
                break
            out_dir = os.path.join(BASE_DIR, "output", "condiment", "assist",
                                   time.strftime("%Y%m%d_%H%M%S"))
            session = assist.run(capture, save_dir=out_dir)
            print("[本次结果] 成功" if session["success"] else "[本次结果] 未识别出调料")
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown(); node.destroy_node(); rclpy.try_shutdown()
        print("[退出] 调料识别结束")


def main() -> int:
    ap = argparse.ArgumentParser(description="调料主动识别（三轮语音引导）")
    ap.add_argument("--offline", action="store_true", help="用五张历史 raw.jpg 离线验证")
    ap.add_argument("--image", default="", help="只验证指定图片")
    ap.add_argument("--lang", default="", choices=["", "zh", "en"], help="提示语语言")
    ap.add_argument("--no-voice", action="store_true", help="不播报，只打印")
    ap.add_argument("--no-llm", action="store_true", help="不调用 DeepSeek，用本地说明")
    ap.add_argument("--rounds", type=int, default=0, help="覆盖最大轮次")
    ap.add_argument("--config", default=os.path.join(BASE_DIR, "config", "condiment_assist.yaml"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    assist = CondimentAssist(config_path=args.config,
                             language=args.lang or None,
                             enable_voice=not args.no_voice,
                             enable_llm=not args.no_llm)
    if args.rounds:
        assist.max_rounds = max(1, args.rounds)
    print(f"[引擎] 初始化 {1000 * (time.perf_counter() - t0):.0f} ms | 语言={assist.language} "
          f"| 轮次={assist.max_rounds} | ROI={assist.roi}")

    try:
        if args.offline or args.image:
            return run_offline(assist, TEST_DIRS, args.image)
        return run_camera(assist)
    finally:
        assist.close()


if __name__ == "__main__":
    sys.exit(main())
