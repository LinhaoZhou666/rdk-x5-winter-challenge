#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================
scale_reader / roi_extractor.py   （第三阶段：ROI 提取与效果验证）
================================================================

ROI 坐标以 config/roi.yaml 为准，**不**根据蓝色分布自动扩缩。
上层自动校准曾把托盘上的蓝色反光误判为显示屏，导致红框混入
杯底、右侧截断数字；因此本版只做"人工给定坐标 + 同帧重裁"。

两种用法：
  1. 实时采集：等显示屏亮起（最多 120 秒，连续 3 帧确认），
     取同一帧保存：
        raw_frame_color.png   未标注的完整彩色原图（1088×1280）
        raw_frame_gray.png    未标注的完整灰度原图
        roi_full_annotated.png 完整彩色 + 红色 ROI 框
        roi_color.png          ROI 彩色裁剪（原始分辨率）
        roi_gray.png           ROI 灰度裁剪（原始分辨率）
        roi_gray_3x.png        ROI 灰度 3 倍放大（最近邻）
        roi_comparison.png     拼接对比图
  2. --from-raw：用已保存的 raw_frame_*.png 按当前 roi.yaml 重新
     裁剪，画面与上次完全一致（避免不同时间画面干扰）。

    source /opt/tros/humble/setup.bash
    cd /home/sunrise/Chinese-Cooking-Assistant
    python3 src/scale_reader/roi_extractor.py              # 实时采集
    python3 src/scale_reader/roi_extractor.py --from-raw   # 同帧重裁

只做 ROI 提取；不做透视校正/二值化/OCR/模型。不改摄像头服务。
"""

import os
import sys
import argparse
import time

import cv2
import yaml
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import (QoSProfile, ReliabilityPolicy,
                       DurabilityPolicy, HistoryPolicy)
from sensor_msgs.msg import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera_capture import (msg_read_zerocopy, nv12_half_to_bgr,   # noqa: E402
                            nv12_y_top_gray, rotate_ccw)

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ================================================================
# 配置
# ================================================================
def load_roi_cfg(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f) or {}
    roi = cfg.get('roi') or {}
    det = cfg.get('detection') or {}
    out = cfg.get('output_dir', 'tests/images/roi')
    if not os.path.isabs(out):
        out = os.path.join(PROJECT_ROOT, out)
    x1, x2 = int(roi['x_min']), int(roi['x_max'])
    y1, y2 = int(roi['y_min']), int(roi['y_max'])
    if not (x1 < x2 and y1 < y2):
        raise ValueError(f"ROI 坐标非法: {roi}")
    return {'x1': x1, 'x2': x2, 'y1': y1, 'y2': y2,
            'det': {'blue_delta_min': float(det.get('blue_delta_min', 25.0)),
                    'brightness_min': float(det.get('brightness_min', 40.0)),
                    'consecutive_frames': int(det.get('consecutive_frames', 3)),
                    'wait_timeout_s': float(det.get('wait_timeout_s', 120)),
                    'report_interval_s': float(det.get('report_interval_s', 2.0))},
            'out_dir': out}


# ================================================================
# ROI 与 NV12 坐标映射（轻量亮屏检测用）
# ================================================================
def roi_stats_from_nv12(buf: np.ndarray, roi: dict) -> dict:
    """
    只取 ROI 对应的小块 NV12 转 BGR，用于每帧亮屏检测（约 0.1ms）。

    旋转 90° 逆时针后，旋转图 (x_r, y_r) 对应 TOP 源图：
        src_row = x_r,  src_col = 1279 - y_r
    故 ROI x 区间 → 源图行区间，ROI y 区间 → 源图列区间。

    NV12 约束：UV 平面每字节列与像素列一一对应（U、V 交错），
    子块 UV 列宽必须与 Y 相同；cvtColor 要求块宽偶数、总高为 3 的倍数。
    """
    rows, w = buf.shape
    H = rows * 2 // 3
    r1, r2 = roi['x1'], roi['x2']
    c1, c2 = w - roi['y2'], w - roi['y1']
    if (r2 - r1) % 2:
        r2 += 1
    if (c2 - c1) % 2:
        if c2 < w:
            c2 += 1
        else:
            c1 -= 1
    y_blk = np.ascontiguousarray(buf[r1:r2, c1:c2])
    uv_blk = np.ascontiguousarray(buf[H + r1 // 2: H + r2 // 2, c1:c2])
    small = np.vstack([y_blk, uv_blk])
    bgr = cv2.cvtColor(small, cv2.COLOR_YUV2BGR_NV12)
    return blue_stats(bgr)


def blue_stats(bgr: np.ndarray) -> dict:
    b = float(bgr[:, :, 0].mean())
    g = float(bgr[:, :, 1].mean())
    r = float(bgr[:, :, 2].mean())
    return {'b': b, 'g': g, 'r': r,
            'brightness': (b + g + r) / 3.0,
            'blue_delta': b - (g + r) / 2.0}


def is_blue_on(st: dict, det: dict) -> bool:
    return (st['blue_delta'] >= det['blue_delta_min']
            and st['brightness'] >= det['brightness_min'])


# ================================================================
# ROI 质量量化检查（只报告，不调整坐标）
# ================================================================
def analyze_roi(full_color: np.ndarray, roi: dict) -> dict:
    """
    客观指标，辅助人工判断：
      - 边缘延续性：ROI 外侧 8px 与内侧 8px 的蓝差/亮度对比。
        外侧仍很亮、蓝差接近内侧 → 显示屏很可能被框切断。
      - 过曝：ROI 内任一通道 ≥245 的像素比例。
      - 强反光：ROI 内亮度 ≥200 的像素比例。
    """
    x1, x2, y1, y2 = roi['x1'], roi['x2'], roi['y1'], roi['y2']
    f = full_color.astype(np.int16)
    b, g, r = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    delta = b - (g + r) // 2
    bright = (b + g + r) / 3.0
    H, W = delta.shape

    def edge(name):
        s = 8
        if name == 'top':
            inn = delta[max(0, y1):y1 + s, x1:x2].mean()
            out = delta[max(0, y1 - s):y1, x1:x2].mean()
        elif name == 'bottom':
            inn = delta[y2 - s:y2, x1:x2].mean()
            out = delta[y2:min(H, y2 + s), x1:x2].mean()
        elif name == 'left':
            inn = delta[y1:y2, max(0, x1):x1 + s].mean()
            out = delta[y1:y2, max(0, x1 - s):x1].mean()
        else:
            inn = delta[y1:y2, x2 - s:x2].mean()
            out = delta[y1:y2, x2:min(W, x2 + s)].mean()
        return float(inn), float(out)

    res = {'edges': {}, 'roi': {}}
    for n in ('top', 'bottom', 'left', 'right'):
        inn, out = edge(n)
        res['edges'][n] = {'inside': round(inn, 1), 'outside': round(out, 1),
                           'continue_ratio': round(out / max(inn, 1.0), 2)}

    roi_d = delta[y1:y2, x1:x2]
    roi_bri = bright[y1:y2, x1:x2]
    roi_any = full_color[y1:y2, x1:x2].max(axis=2)
    res['roi'] = {
        'size': (x2 - x1, y2 - y1),
        'blue_delta': round(float(roi_d.mean()), 1),
        'brightness': round(float(roi_bri.mean()), 1),
        'overexposed_pct': round(float((roi_any >= 245).mean() * 100), 1),
        'specular_pct': round(float((roi_bri >= 200).mean() * 100), 1),
        'dark_pct': round(float((roi_bri <= 60).mean() * 100), 1),
    }
    return res


def log_analysis(log, a: dict):
    r = a['roi']
    log.info(f"ROI {r['size'][0]}x{r['size'][1]} | 蓝差 {r['blue_delta']} | "
             f"亮度 {r['brightness']} | 过曝 {r['overexposed_pct']}% | "
             f"强反光 {r['specular_pct']}% | 暗像素 {r['dark_pct']}%")
    for n, e in a['edges'].items():
        log.info(f"  边缘 {n:6s}: 内侧蓝差 {e['inside']:5.1f} 外侧 {e['outside']:5.1f} "
                 f"延续比 {e['continue_ratio']:.2f}"
                 f"{'  ← 疑似被切断' if e['continue_ratio'] > 0.75 and e['outside'] > 30 else ''}")


# ================================================================
# 输出与拼接
# ================================================================
def put_label(img, text, org=(8, 30), color=(0, 255, 0), scale=0.9):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, 2, cv2.LINE_AA)


def save_raw_frames(full_color, gray, out_dir) -> dict:
    """保存未标注原图，便于以后按任意 ROI 同帧重裁。"""
    os.makedirs(out_dir, exist_ok=True)
    p1 = os.path.join(out_dir, 'raw_frame_color.png')
    p2 = os.path.join(out_dir, 'raw_frame_gray.png')
    cv2.imwrite(p1, full_color)
    cv2.imwrite(p2, gray)
    return {'raw_color': p1, 'raw_gray': p2}


def build_outputs(full_color, gray, roi, out_dir) -> dict:
    """
    从同一帧生成 4 张图 + 1 张拼接对比图。

    拼接画布规则（修正版）：左右两栏各自按内容定尺寸，
    画布高度取两栏较大者，**3× 灰度图始终按原尺寸 1080×510 显示**，
    不再因为画布高度不够而被缩小。
    """
    os.makedirs(out_dir, exist_ok=True)
    x1, x2, y1, y2 = roi['x1'], roi['x2'], roi['y1'], roi['y2']

    annotated = full_color.copy()
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 4)

    roi_color = full_color[y1:y2, x1:x2].copy()
    roi_gray = gray[y1:y2, x1:x2].copy()
    roi_gray_3x = cv2.resize(roi_gray, None, fx=3, fy=3,
                             interpolation=cv2.INTER_NEAREST)
    roi_color_3x = cv2.resize(roi_color, None, fx=3, fy=3,
                              interpolation=cv2.INTER_NEAREST)

    paths = {
        'full': os.path.join(out_dir, 'roi_full_annotated.png'),
        'color': os.path.join(out_dir, 'roi_color.png'),
        'gray': os.path.join(out_dir, 'roi_gray.png'),
        'color3x': os.path.join(out_dir, 'roi_color_3x.png'),
        'gray3x': os.path.join(out_dir, 'roi_gray_3x.png'),
    }
    cv2.imwrite(paths['full'], annotated)
    cv2.imwrite(paths['color'], roi_color)
    cv2.imwrite(paths['gray'], roi_gray)
    cv2.imwrite(paths['color3x'], roi_color_3x)
    cv2.imwrite(paths['gray3x'], roi_gray_3x)

    # ---------- 拼接画布 ----------
    PAD = 16
    LEFT_H = 900                       # 左栏完整画面高度
    sc = LEFT_H / annotated.shape[0]
    left = cv2.resize(annotated, None, fx=sc, fy=sc,
                      interpolation=cv2.INTER_AREA)
    LBL = 34                            # 每条标签占用高度
    right_w = max(roi_gray_3x.shape[1], roi_color_3x.shape[1])
    right_h = LBL + roi_color_3x.shape[0] + PAD + LBL + roi_gray_3x.shape[0]
    canvas_h = max(left.shape[0], right_h) + PAD
    canvas_w = PAD * 3 + left.shape[1] + right_w
    canvas = np.full((canvas_h, canvas_w, 3), 28, dtype=np.uint8)

    canvas[PAD:PAD + left.shape[0], PAD:PAD + left.shape[1]] = left
    put_label(canvas, f'TOP full + ROI ({x2-x1}x{y2-y1})', (PAD + 6, 26))

    cx = PAD * 2 + left.shape[1]
    y = 2
    put_label(canvas, 'ROI COLOR x3 (full size)', (cx + 4, y + 26))
    y += LBL
    canvas[y:y + roi_color_3x.shape[0],
           cx:cx + roi_color_3x.shape[1]] = roi_color_3x
    y += roi_color_3x.shape[0] + PAD
    put_label(canvas, 'ROI GRAY x3 (full size)', (cx + 4, y + 26))
    y += LBL
    canvas[y:y + roi_gray_3x.shape[0], cx:cx + roi_gray_3x.shape[1]] = \
        cv2.cvtColor(roi_gray_3x, cv2.COLOR_GRAY2BGR)

    paths['comparison'] = os.path.join(out_dir, 'roi_comparison.png')
    cv2.imwrite(paths['comparison'], canvas)
    return paths


# ================================================================
# ROS 节点
# ================================================================
class RoiExtractorNode(Node):

    def __init__(self, cfg: dict, probe: bool):
        super().__init__('scale_reader_roi_extractor')
        self.cfg = cfg
        self.probe = probe
        self.t_start = time.time()
        self.t_last_report = 0.0
        self.hits = 0
        self.frames = 0
        self.done = False

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST, depth=1)
        self.sub = self.create_subscription(
            Image, '/image_combine_raw', self.on_image, qos)
        self.get_logger().info(
            f"{'PROBE' if probe else '等待亮屏'} | ROI=({cfg['x1']},{cfg['y1']})"
            f"-({cfg['x2']},{cfg['y2']}) | 超时 {cfg['det']['wait_timeout_s']:.0f}s "
            f"| 固定坐标（不自动扩缩）")

    def on_image(self, msg: Image):
        if self.done:
            return
        if msg.encoding != 'nv12':
            self.get_logger().error(f"编码异常: {msg.encoding}")
            return
        self.frames += 1
        buf = msg_read_zerocopy(msg)

        if self.probe:
            self._probe(buf)
            return

        st = roi_stats_from_nv12(buf, self.cfg)
        on = is_blue_on(st, self.cfg['det'])
        self.hits = self.hits + 1 if on else 0

        now = time.time()
        if now - self.t_last_report >= self.cfg['det']['report_interval_s'] or self.hits:
            self.t_last_report = now
            self.get_logger().info(
                f"[{now - self.t_start:5.1f}s] B={st['b']:.0f} G={st['g']:.0f} "
                f"R={st['r']:.0f} 亮={st['brightness']:.0f} 蓝差={st['blue_delta']:+.1f} "
                f"连续命中={self.hits}/{self.cfg['det']['consecutive_frames']}")

        if now - self.t_start > self.cfg['det']['wait_timeout_s']:
            self.get_logger().error(
                f"超时 {self.cfg['det']['wait_timeout_s']:.0f}s：未检测到蓝色背光，"
                f"本次不产生有效结果。请确认电子秤已开机/未熄屏。")
            self.done = True
            raise SystemExit(2)

        if self.hits >= self.cfg['det']['consecutive_frames']:
            self._capture(buf, st)
            self.done = True
            raise SystemExit(0)

    def _capture(self, buf, st):
        t0 = time.perf_counter()
        full_color = rotate_ccw(nv12_half_to_bgr(buf), 90)
        gray = rotate_ccw(nv12_y_top_gray(buf), 90)
        t_proc = (time.perf_counter() - t0) * 1000
        raw = save_raw_frames(full_color, gray, self.cfg['out_dir'])
        paths = build_outputs(full_color, gray, self.cfg, self.cfg['out_dir'])
        a = analyze_roi(full_color, self.cfg)

        self.get_logger().info(
            f"亮屏确认（连续 {self.hits} 帧，蓝差 {st['blue_delta']:+.1f}，"
            f"亮度 {st['brightness']:.0f}），已取图 {t_proc:.1f}ms")
        log_analysis(self.get_logger(), a)
        for k, v in {**raw, **paths}.items():
            self.get_logger().info(f"  {k}: {v}")

    def _probe(self, buf):
        """校准辅助：显示配置 ROI 与蓝色区域参考框，不修改坐标。"""
        full = rotate_ccw(nv12_half_to_bgr(buf), 90)
        small = cv2.resize(full, None, fx=0.25, fy=0.25,
                           interpolation=cv2.INTER_AREA)
        b, g, r = (small[:, :, 0].astype(np.int16),
                   small[:, :, 1].astype(np.int16),
                   small[:, :, 2].astype(np.int16))
        mask = ((b - (g + r) // 2) >= 60) & ((b + g + r) / 3 >= 60)
        m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN,
                             np.ones((3, 3), np.uint8))
        ys, xs = np.nonzero(m)
        st = roi_stats_from_nv12(buf, self.cfg)
        self.get_logger().info(
            f"ROI 内: B={st['b']:.0f} G={st['g']:.0f} R={st['r']:.0f} "
            f"亮={st['brightness']:.0f} 蓝差={st['blue_delta']:+.1f}")
        canvas = full.copy()
        cv2.rectangle(canvas, (self.cfg['x1'], self.cfg['y1']),
                      (self.cfg['x2'], self.cfg['y2']), (0, 0, 255), 4)
        if len(xs) >= 20:
            cv2.rectangle(canvas, (int(xs.min()) * 4, int(ys.min()) * 4),
                          (int(xs.max()) * 4 + 4, int(ys.max()) * 4 + 4),
                          (0, 255, 0), 3)
            self.get_logger().info(
                f"蓝色参考框(仅展示): ({int(xs.min())*4},{int(ys.min())*4})-"
                f"({int(xs.max())*4+4},{int(ys.max())*4+4})")
        os.makedirs(self.cfg['out_dir'], exist_ok=True)
        p = os.path.join(self.cfg['out_dir'], 'roi_probe.png')
        cv2.imwrite(p, canvas)
        self.get_logger().info(f"probe 图: {p}")
        self.done = True
        raise SystemExit(0)


# ================================================================
def main():
    ap = argparse.ArgumentParser(description='电子秤显示屏 ROI 提取')
    ap.add_argument('--config', default=os.path.join(
        PROJECT_ROOT, 'config', 'roi.yaml'))
    ap.add_argument('--probe', action='store_true', help='校准视图，不改坐标')
    ap.add_argument('--from-raw', action='store_true',
                    help='用已保存的 raw_frame_*.png 按当前 ROI 同帧重裁')
    args = ap.parse_args()

    cfg = load_roi_cfg(args.config)

    # ---------- 同帧重裁 ----------
    if args.from_raw:
        pc = os.path.join(cfg['out_dir'], 'raw_frame_color.png')
        pg = os.path.join(cfg['out_dir'], 'raw_frame_gray.png')
        if not (os.path.exists(pc) and os.path.exists(pg)):
            print(f"缺少未标注原图: {pc} / {pg}\n请先运行一次实时采集。")
            raise SystemExit(1)
        full = cv2.imread(pc, cv2.IMREAD_COLOR)
        gray = cv2.imread(pg, cv2.IMREAD_GRAYSCALE)
        a = analyze_roi(full, cfg)
        paths = build_outputs(full, gray, cfg, cfg['out_dir'])
        print(f"同一帧重裁完成，ROI=({cfg['x1']},{cfg['y1']})-"
              f"({cfg['x2']},{cfg['y2']})")
        r = a['roi']
        print(f"ROI {r['size'][0]}x{r['size'][1]} | 蓝差 {r['blue_delta']} | "
              f"亮度 {r['brightness']} | 过曝 {r['overexposed_pct']}% | "
              f"强反光 {r['specular_pct']}% | 暗像素 {r['dark_pct']}%")
        for n, e in a['edges'].items():
            print(f"  边缘 {n:6s}: 内 {e['inside']:5.1f} 外 {e['outside']:5.1f} "
                  f"延续比 {e['continue_ratio']:.2f}")
        for k, v in paths.items():
            print(f"  {k}: {v}")
        raise SystemExit(0)

    # ---------- 实时采集 ----------
    rclpy.init()
    node = RoiExtractorNode(cfg, args.probe)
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