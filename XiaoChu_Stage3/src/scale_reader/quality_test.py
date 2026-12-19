#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================
scale_reader / quality_test.py   （多帧图像质量测试）
================================================================

目的：同一 ROI（config/roi.yaml 固定坐标）连续采 12 帧，
      量化亮度、清晰度、饱和与闪烁，判断数字笔画是否稳定可读。

流程（严格按需求）：
  1. 等显示屏亮起（同一判据，最多 120 秒）
  2. 确认亮屏后再等 3 秒（避开开机/初始化）
  3. 每 0.3 秒取 1 帧 ROI，共 12 帧
  4. 逐帧统计：灰度均值、灰度标准差、Laplacian 方差、
     高亮饱和像素占比，另附暗像素占比与蓝差
  5. 输出：12 张彩色 ROI + 12 张灰度 ROI 原图、
     metrics.json、彩色 3列×4行 2× 拼接图、灰度同布局拼接图

复用 camera_capture.py 的零拷贝读取/半幅转换/灰度提取/旋转，
复用 roi_extractor.py 的配置加载与亮屏判据。
不改摄像头参数、不改 ROI、不改系统配置。

运行：
    source /opt/tros/humble/setup.bash
    cd /home/sunrise/Chinese-Cooking-Assistant
    python3 src/scale_reader/quality_test.py
"""

import os
import sys
import json
import time
import argparse

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import (QoSProfile, ReliabilityPolicy,
                       DurabilityPolicy, HistoryPolicy)
from sensor_msgs.msg import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera_capture import (msg_read_zerocopy, nv12_half_to_bgr,   # noqa: E402
                            nv12_y_top_gray, rotate_ccw)
from roi_extractor import (load_roi_cfg, roi_stats_from_nv12,      # noqa: E402
                           blue_stats, is_blue_on)

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ================================================================
# 单帧指标
# ================================================================
def frame_metrics(color_roi: np.ndarray, gray_roi: np.ndarray,
                  st: dict) -> dict:
    """
    灰度均值/标准差：反映整体亮度与明暗对比；
    Laplacian 方差：二阶导数响应，越大边缘越锐（清晰度参考）；
    饱和占比：任一通道 ≥245 的像素比例（背光过曝风险）；
    暗像素占比：灰度 <60 的比例，近似数字笔画覆盖量。
    """
    lap = cv2.Laplacian(gray_roi, cv2.CV_64F)
    return {
        'gray_mean': round(float(gray_roi.mean()), 2),
        'gray_std': round(float(gray_roi.std()), 2),
        'lap_var': round(float(lap.var()), 2),
        'sat_pct': round(float((color_roi.max(axis=2) >= 245).mean() * 100), 2),
        'dark_pct': round(float((gray_roi < 60).mean() * 100), 2),
        'blue_delta': round(float(st['blue_delta']), 2),
        'brightness': round(float(st['brightness']), 2),
    }


# ================================================================
# 拼接图：3 列 × 4 行，2 倍放大，编号 + 指标标签
# ================================================================
def build_montage(images, labels, out_path, colormode):
    """
    images: 12 张同尺寸 ROI（彩色 3 通道 或 灰度 1 通道）
    每格 = 顶部 26px 标签条 + 2× 放大图。
    """
    PAD, LBL = 8, 26
    th, tw = images[0].shape[:2]
    cw, ch = tw * 2, th * 2
    cols, rows = 3, 4
    canvas = np.full((PAD + rows * (LBL + ch + PAD),
                      PAD + cols * (cw + PAD), 3), 30, dtype=np.uint8)
    for k, img in enumerate(images):
        r, c = divmod(k, cols)
        x = PAD + c * (cw + PAD)
        y = PAD + r * (LBL + ch + PAD)
        big = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_NEAREST)
        big = big if colormode == 'color' else cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(canvas, (x, y), (x + cw, y + LBL), (15, 15, 15), -1)
        cv2.putText(canvas, labels[k], (x + 6, y + 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        canvas[y + LBL:y + LBL + ch, x:x + cw] = big
    cv2.imwrite(out_path, canvas)
    return canvas.shape


# ================================================================
# ROS 节点
# ================================================================
class QualityTestNode(Node):

    def __init__(self, cfg, frames, interval, settle, out_dir):
        super().__init__('scale_reader_quality_test')
        self.cfg, self.frames = cfg, frames
        self.interval, self.settle = interval, settle
        self.out_dir = out_dir
        self.state = 'wait'            # wait → settle → capture
        self.hits = 0
        self.t_start = time.time()
        self.t_confirm = None
        self.t_last_cap = 0.0
        self.records = []
        self.done = False

        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         durability=DurabilityPolicy.VOLATILE,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
        self.sub = self.create_subscription(
            Image, '/image_combine_raw', self.on_image, qos)
        self.get_logger().info(
            f"ROI=({cfg['x1']},{cfg['y1']})-({cfg['x2']},{cfg['y2']}) | "
            f"等亮屏≤{cfg['det']['wait_timeout_s']:.0f}s → 稳定 {settle}s → "
            f"每 {interval}s 取 {frames} 帧")

    def on_image(self, msg: Image):
        if self.done or msg.encoding != 'nv12':
            return
        buf = msg_read_zerocopy(msg)
        st = roi_stats_from_nv12(buf, self.cfg)

        if self.state == 'wait':
            self.hits = self.hits + 1 if is_blue_on(st, self.cfg['det']) else 0
            if self.hits >= self.cfg['det']['consecutive_frames']:
                self.t_confirm = time.time()
                self.state = 'settle'
                self.get_logger().info(
                    f"亮屏确认（蓝差 {st['blue_delta']:+.1f}），稳定等待 {self.settle}s")
            elif time.time() - self.t_start > self.cfg['det']['wait_timeout_s']:
                self.get_logger().error("超时 120s：显示屏未亮，测试终止，无有效数据。")
                self.done = True
                raise SystemExit(2)
            return

        if self.state == 'settle':
            if time.time() - self.t_confirm >= self.settle:
                self.state = 'capture'
                self.t_last_cap = 0.0
                self.get_logger().info("稳定期结束，开始采集 ROI 帧")
            return

        # ---- capture ----
        now = time.time()
        if now - self.t_last_cap < self.interval:
            return
        if not is_blue_on(st, self.cfg['det']):
            self.get_logger().warning(
                f"采集中检测到熄屏（蓝差 {st['blue_delta']:+.1f}），本帧跳过")
            return

        color_full = rotate_ccw(nv12_half_to_bgr(buf), 90)
        gray_full = rotate_ccw(nv12_y_top_gray(buf), 90)
        x1, x2, y1, y2 = self.cfg['x1'], self.cfg['x2'], self.cfg['y1'], self.cfg['y2']
        color_roi = color_full[y1:y2, x1:x2].copy()
        gray_roi = gray_full[y1:y2, x1:x2].copy()

        idx = len(self.records) + 1
        cv2.imwrite(os.path.join(self.out_dir, f'roi_color_{idx:02d}.png'), color_roi)
        cv2.imwrite(os.path.join(self.out_dir, f'roi_gray_{idx:02d}.png'), gray_roi)

        m = frame_metrics(color_roi, gray_roi, blue_stats(color_roi))
        m['index'] = idx
        m['t'] = round(now - self.t_confirm, 3)
        m['dt'] = round(now - self.t_last_cap, 3) if self.t_last_cap else 0.0
        self.records.append(m)
        self.t_last_cap = now
        self.get_logger().info(
            f"#{idx:02d} t={m['t']:5.2f}s 亮度={m['gray_mean']:6.1f} "
            f"std={m['gray_std']:5.1f} Lap={m['lap_var']:8.1f} "
            f"饱和={m['sat_pct']:4.1f}% 暗={m['dark_pct']:4.1f}%")

        if len(self.records) >= self.frames:
            self.finish()

    # ---------------- 汇总 ----------------
    def finish(self):
        self.done = True
        rec = self.records
        arr = lambda k: np.array([r[k] for r in rec])       # noqa: E731

        gray_imgs = [cv2.imread(os.path.join(self.out_dir, f'roi_gray_{i:02d}.png'),
                                cv2.IMREAD_GRAYSCALE) for i in range(1, len(rec) + 1)]
        color_imgs = [cv2.imread(os.path.join(self.out_dir, f'roi_color_{i:02d}.png'),
                                 cv2.IMREAD_COLOR) for i in range(1, len(rec) + 1)]

        # 帧间差异（闪烁/抖动）：相邻帧灰度 ROI 的平均绝对差
        diffs = [float(np.abs(gray_imgs[i].astype(np.int16)
                              - gray_imgs[i - 1].astype(np.int16)).mean())
                 for i in range(1, len(gray_imgs))]

        summary = {
            'frames': len(rec),
            'interval_target_s': self.interval,
            'interval_actual_avg_s': round(float(np.mean(arr('dt')[1:])), 3),
            'gray_mean': {'min': float(arr('gray_mean').min()),
                          'max': float(arr('gray_mean').max()),
                          'mean': round(float(arr('gray_mean').mean()), 2),
                          'range': round(float(arr('gray_mean').ptp()), 2)},
            'gray_std': {'min': float(arr('gray_std').min()),
                         'max': float(arr('gray_std').max()),
                         'mean': round(float(arr('gray_std').mean()), 2)},
            'lap_var': {'min': float(arr('lap_var').min()),
                        'max': float(arr('lap_var').max()),
                        'mean': round(float(arr('lap_var').mean()), 2),
                        'median': float(np.median(arr('lap_var')))},
            'sat_pct': {'max': float(arr('sat_pct').max()),
                        'mean': round(float(arr('sat_pct').mean()), 2)},
            'dark_pct': {'mean': round(float(arr('dark_pct').mean()), 2),
                         'range': round(float(arr('dark_pct').ptp()), 2)},
            'frame_diff': {'mean': round(float(np.mean(diffs)), 2),
                           'max': round(float(np.max(diffs)), 2)},
        }
        with open(os.path.join(self.out_dir, 'metrics.json'), 'w') as f:
            json.dump({'frames': rec, 'summary': summary}, f,
                      ensure_ascii=False, indent=2)

        labels = [f"#{r['index']:02d} L={r['gray_mean']:.0f} SD={r['gray_std']:.0f} "
                  f"Lap={r['lap_var']:.0f}" for r in rec]
        cshape = build_montage(color_imgs, labels,
                               os.path.join(self.out_dir, 'quality_color_montage.png'),
                               'color')
        gshape = build_montage(gray_imgs, labels,
                               os.path.join(self.out_dir, 'quality_gray_montage.png'),
                               'gray')

        s = summary
        self.get_logger().info("=" * 56)
        self.get_logger().info("多帧质量测试结果（12 帧）")
        self.get_logger().info(
            f"亮度   : {s['gray_mean']['min']:.1f}–{s['gray_mean']['max']:.1f} "
            f"(均值 {s['gray_mean']['mean']}, 极差 {s['gray_mean']['range']})")
        self.get_logger().info(
            f"对比度 : std {s['gray_std']['min']:.1f}–{s['gray_std']['max']:.1f} "
            f"(均值 {s['gray_std']['mean']})")
        self.get_logger().info(
            f"清晰度 : Lap方差 {s['lap_var']['min']:.0f}–{s['lap_var']['max']:.0f} "
            f"(均值 {s['lap_var']['mean']}, 中位数 {s['lap_var']['median']:.0f})")
        self.get_logger().info(
            f"饱和   : 平均 {s['sat_pct']['mean']}%，最高 {s['sat_pct']['max']}%")
        self.get_logger().info(
            f"暗像素 : 平均 {s['dark_pct']['mean']}%，极差 {s['dark_pct']['range']}%")
        self.get_logger().info(
            f"帧间差 : 平均 {s['frame_diff']['mean']}，最大 {s['frame_diff']['max']}")
        self.get_logger().info(f"彩色拼接: {cshape} | 灰度拼接: {gshape}")
        raise SystemExit(0)


def main():
    ap = argparse.ArgumentParser(description='多帧 ROI 图像质量测试')
    ap.add_argument('--config', default=os.path.join(PROJECT_ROOT, 'config', 'roi.yaml'))
    ap.add_argument('--frames', type=int, default=12)
    ap.add_argument('--interval', type=float, default=0.3)
    ap.add_argument('--settle', type=float, default=3.0)
    args = ap.parse_args()

    cfg = load_roi_cfg(args.config)
    out_dir = os.path.join(PROJECT_ROOT, 'tests', 'images', 'quality')
    os.makedirs(out_dir, exist_ok=True)

    rclpy.init()
    node = QualityTestNode(cfg, args.frames, args.interval, args.settle, out_dir)
    try:
        rclpy.spin(node)
    except (SystemExit, KeyboardInterrupt):
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        print("程序退出；摄像头后台服务未受影响。")


if __name__ == '__main__':
    main()