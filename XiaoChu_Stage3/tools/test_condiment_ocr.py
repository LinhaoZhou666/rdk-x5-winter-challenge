#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_condiment_ocr.py — 调料 OCR 独立测试工具（第一阶段）。

两种模式:

1) 离线模式（官方测试图 / 任意图片）:
   .venv_vis/bin/python tools/test_condiment_ocr.py --offline test_data/paddleocr_test.jpg

2) 摄像头模式（Enter 触发单次识别，复用已运行的 mipi_cam 预览链路，
   不重复启动摄像头进程）:
   source /opt/tros/humble/setup.bash
   cd /home/sunrise/Chinese-Cooking-Assistant
   .venv_vis/bin/python tools/test_condiment_ocr.py
   - 按回车: 抓取当前画面 -> 提取 TOP 单目 -> 顺时针旋转 90 度 -> 检测+识别
   - 输出识别文字、置信度、检测框位置、各阶段耗时
   - 保存原图与带框结果图到 output/condiment/<时间戳>/
   - 输入 q 或 Ctrl+C 退出

BPU/CPU 分工见 src/condiment_reader/ocr_engine.py 模块注释。
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))
sys.path.insert(0, os.path.join(BASE_DIR, "tools"))

from condiment_reader.ocr_engine import build_engine_from_config, load_config  # noqa: E402

CONFIG_PATH = os.path.join(BASE_DIR, "config", "condiment_ocr.yaml")


def build_engine():
    cfg = load_config(CONFIG_PATH)
    return build_engine_from_config(cfg, base_dir=BASE_DIR), cfg


def save_results(image: np.ndarray, results: list, timing: dict, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    raw_path = os.path.join(out_dir, "raw.jpg")
    cv2.imwrite(raw_path, image)
    vis = image.copy()
    for r in results:
        box = np.array(r["box"], dtype=np.int32)
        cv2.polylines(vis, [box.reshape(-1, 1, 2)], True, (0, 200, 0), 2)
        p = box.reshape(-1, 2)
        x, y = int(p[:, 0].min()), int(p[:, 1].min())
        label = f"{r['text']} {r['confidence']:.2f}"
        cv2.putText(vis, label, (x, max(12, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    vis_path = os.path.join(out_dir, "result.jpg")
    cv2.imwrite(vis_path, vis)
    return raw_path, vis_path


def print_report(results: list, timing: dict):
    print("-" * 62)
    print(f"检测框数量: {timing['num_boxes']} | "
          f"检测(BPU) {timing['det_ms']:.1f} ms | "
          f"识别(BPU) {timing['rec_ms']:.1f} ms | "
          f"合计 {timing['total_ms']:.1f} ms")
    if not results:
        print("(未检测到文字区域)")
    for i, r in enumerate(results):
        p = np.array(r["box"]).reshape(-1, 2)
        xy = f"({p[:,0].min()},{p[:,1].min()})-({p[:,0].max()},{p[:,1].max()})"
        print(f"  [{i}] 置信度 {r['confidence']:.3f} | 框 {xy} | 文字: {r['text']!r}")
    print("-" * 62)


def run_offline(engine, image_path: str, out_root: str):
    image = cv2.imread(image_path)
    if image is None:
        print(f"[错误] 无法读取图片: {image_path}")
        sys.exit(1)
    print(f"[离线] 图片: {image_path} ({image.shape[1]}x{image.shape[0]})")
    results, timing = engine.predict(image)
    print_report(results, timing)
    name = os.path.splitext(os.path.basename(image_path))[0]
    raw_path, vis_path = save_results(image, results, timing,
                                      os.path.join(out_root, f"offline_{name}"))
    print(f"[保存] 原图: {raw_path}")
    print(f"[保存] 结果图: {vis_path}")


def nv12_to_bgr(data: bytes, w: int, h: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    yuv = buf.reshape(h * 3 // 2, w)
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_NV12)


def run_camera(engine, cfg: dict):
    import threading
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    cam_cfg = cfg["camera"]
    topic = cam_cfg.get("topic", "/image_combine_raw")
    channel = cam_cfg.get("channel", "top")
    rotation = cam_cfg.get("rotation", "cw90")
    out_root = os.path.join(BASE_DIR, cfg.get("output_dir", "output/condiment"))

    rclpy.init(args=None)
    node = Node("condiment_ocr_test")

    latest = {"msg": None, "recv": 0.0, "count": 0}

    def on_image(msg):
        latest["msg"] = msg
        latest["recv"] = time.time()   # 到达时刻(墙钟), 用于新鲜度判断
        latest["count"] += 1

    # QoS 使用 sensor_data(best_effort), 与 mipi_cam 图像发布端兼容
    node.create_subscription(Image, topic, on_image, qos_profile_sensor_data)

    # 后台线程持续 spin: input() 等待期间订阅仍在收帧, 只保留最新帧
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    print(f"[摄像头] 订阅 {topic} (通道={channel}, 旋转={rotation}, QoS=sensor_data)")
    print("[摄像头] 等待画面...")
    deadline = time.time() + 5.0
    while latest["msg"] is None and time.time() < deadline:
        time.sleep(0.05)
    if latest["msg"] is None:
        print("[错误] 5 秒内未收到画面, 请确认 camera_service.sh 已启动")
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
        return

    def wait_fresh(timeout=3.0):
        """按回车后等待一帧在按键时刻之后到达的画面, 避免使用缓存旧帧。"""
        press_time = time.time()
        end_t = press_time + timeout
        while time.time() < end_t:
            if latest["recv"] > press_time:
                return latest["msg"]
            time.sleep(0.01)
        return None

    def grab_top_bgr(msg):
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

    print("\n[使用方法] 把调料瓶标签正对摄像头，按回车识别一次；输入 q 回车或 Ctrl+C 退出\n")
    try:
        while rclpy.ok():
            try:
                line = input("按回车识别 / q 退出 > ").strip().lower()
            except EOFError:
                break
            if line == "q":
                break
            msg = wait_fresh()
            if msg is None:
                print("[警告] 3 秒内没有新帧到达, 跳过本次")
                continue
            age_ms = (time.time() - latest["recv"]) * 1000
            try:
                mono = grab_top_bgr(msg)
            except ValueError as e:
                print(f"[错误] {e}")
                continue
            print(f"[识别] 帧序号={latest['count']} 帧龄={age_ms:.0f}ms "
                  f"单目尺寸={mono.shape[1]}x{mono.shape[0]}")
            results, timing = engine.predict(mono)
            print_report(results, timing)
            ts = time.strftime("%Y%m%d_%H%M%S")
            out_dir = os.path.join(out_root, ts)
            raw_path, vis_path = save_results(mono, results, timing, out_dir)
            print(f"[保存] {raw_path}")
            print(f"[保存] {vis_path}\n")
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
        print("[退出] 测试结束")


def main():
    parser = argparse.ArgumentParser(description="调料 OCR 测试工具")
    parser.add_argument("--offline", metavar="IMAGE", help="离线识别指定图片")
    parser.add_argument("--config", default=CONFIG_PATH, help="配置文件路径")
    args = parser.parse_args()
    config_path = args.config

    t0 = time.perf_counter()
    cfg = load_config(config_path)
    engine = build_engine_from_config(cfg, base_dir=BASE_DIR)
    init_ms = (time.perf_counter() - t0) * 1000
    print(f"[引擎] 模型初始化完成, 耗时 {init_ms:.0f} ms (之后复用, 不重复加载)")

    if args.offline:
        out_root = os.path.join(BASE_DIR, cfg.get("output_dir", "output/condiment"))
        run_offline(engine, args.offline, out_root)
    else:
        run_camera(engine, cfg)


if __name__ == "__main__":
    main()
