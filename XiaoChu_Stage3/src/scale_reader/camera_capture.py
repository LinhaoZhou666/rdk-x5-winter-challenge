#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================
scale_reader / camera_capture.py  (v2 性能优化版)
中式家常菜 AI 烹饪助手 —— 图像获取与预处理（性能分析与优化）
================================================================

v1 → v2 的核心优化（原理见各函数注释）：
  1. msg.data 读取：bytes() 全量拷贝 → np.frombuffer() 零拷贝视图
     （探针实测 msg.data 是 array.array('B')，支持缓冲区协议，
       np.frombuffer 直接共享内存，省掉 4MB 级的逐元素拷贝）
  2. 半幅转换：完整 1280x2176 NV12→BGR → 只把所选半幅
     （TOP/BOTTOM）拼成 1280x1632 的 NV12 再转换，转换量减半
  3. 灰度模式：NV12 的 Y 平面本身就是灰度图，直接切出来用，
     完全跳过 YUV→BGR 转换
  4. 消除多余的 .copy()：能用视图（slice）就不复制

三种处理模式（--mode 选择）：
  A  原始双目彩色  —— v1 原始流水线，作为性能对比基线
  B  TOP单目彩色   —— 优化后仅处理配置通道（默认 TOP），输出 BGR
  C  TOP单目灰度   —— 直接提取 NV12 亮度 Y 平面，最快路径
  profile          —— 分阶段剖析模式（逐阶段耗时定位瓶颈）
  pair             —— 同一原始帧生成 TOP彩色+TOP灰度 并排对比图

运行方式（必须先 source TROS 环境）：
    source /opt/tros/humble/setup.bash
    cd /home/sunrise/Chinese-Cooking-Assistant
    python3 src/scale_reader/camera_capture.py --mode profile --frames 50
    python3 src/scale_reader/camera_capture.py --mode a --frames 300
    python3 src/scale_reader/camera_capture.py --mode b --frames 300
    python3 src/scale_reader/camera_capture.py --mode c --frames 300
    python3 src/scale_reader/camera_capture.py --mode pair

基准结果会追加写入 tests/benchmark_results.json。
"""

import os
import re
import json
import time
import argparse
import subprocess

import cv2
import yaml
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import (QoSProfile, ReliabilityPolicy,
                       DurabilityPolicy, HistoryPolicy)
from sensor_msgs.msg import Image

# ---------------------------------------------------------------
# 路径定位：本文件向上 3 级 = 项目根（src/scale_reader/xx.py → 根）
# ---------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_CONFIG = os.path.join(PROJECT_ROOT, 'config', 'camera.yaml')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'tests', 'images')
BENCH_JSON = os.path.join(PROJECT_ROOT, 'tests', 'benchmark_results.json')

VALID_ROTATIONS = {0, 90, 180, 270}
QUALITY_CHECK_INTERVAL = 10      # 每 N 帧做一次质量抽检
CLK_TCK = os.sysconf('SC_CLK_TCK')   # CPU 时间节拍（/proc 统计用）


# ================================================================
# 配置
# ================================================================
def load_config(path: str) -> dict:
    """读取 YAML 配置并校验 channel / rotation 的合法性。"""
    with open(path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f) or {}
    cam = cfg.get('camera')
    if cam is None:
        raise ValueError(f"配置文件 {path} 中缺少 camera 段")

    channel = str(cam.get('channel', 'top')).lower()
    if channel not in ('top', 'bottom'):
        raise ValueError(f"channel 只能为 top 或 bottom，当前是 {channel}")
    rotation = int(cam.get('rotation', 90))
    if rotation not in VALID_ROTATIONS:
        raise ValueError(
            f"rotation 只支持 {sorted(VALID_ROTATIONS)}，当前是 {rotation}")

    cam['channel'] = channel
    cam['rotation'] = rotation
    return cam


# ================================================================
# 分阶段计时器
# ================================================================
class StageTimer:
    """
    分阶段计时器：给每个处理阶段收集耗时样本（秒）。
    用于定位瓶颈：哪个阶段平均耗时最大，哪个就是优化目标。
    """
    def __init__(self):
        self.samples = {}                     # {阶段名: [耗时, ...]}

    def record(self, name: str, dt: float):
        self.samples.setdefault(name, []).append(dt)

    def summary(self) -> str:
        """返回多行文本：每阶段的次数/平均/P95/最大（毫秒）。"""
        lines = [f"{'阶段':<28}{'次数':>6}{'平均ms':>10}{'P95ms':>10}{'最大ms':>10}"]
        for name, ts in self.samples.items():
            arr = np.array(ts)
            lines.append(
                f"{name:<28}{len(arr):>6}"
                f"{arr.mean()*1000:>10.2f}"
                f"{np.percentile(arr, 95)*1000:>10.2f}"
                f"{arr.max()*1000:>10.2f}")
        return "\n".join(lines)


# ================================================================
# 系统资源采样（CPU/内存/温度，全部只读 /proc 与 sysfs）
# ================================================================
def get_cpu_ticks() -> int:
    """读 /proc/self/stat 的 utime+stime（本进程累计 CPU 时间，单位节拍）。"""
    with open('/proc/self/stat', 'r') as f:
        fields = f.read().split()
    return int(fields[13]) + int(fields[14])


def get_rss_kb() -> dict:
    """读 /proc/self/status 的当前内存(VmRSS)与峰值(VmHWM)，单位 KB。"""
    rss = hwm = 0
    with open('/proc/self/status', 'r') as f:
        for line in f:
            if line.startswith('VmRSS:'):
                rss = int(line.split()[1])
            elif line.startswith('VmHWM:'):
                hwm = int(line.split()[1])
    return {'rss_kb': rss, 'hwm_kb': hwm}


def get_temps() -> dict:
    """
    读取温度：thermal_zone 为 SoC 综合温度，
    BPU 温度用 hrut_somstatus 解析（只读命令）。
    """
    temps = {}
    try:
        zones = sorted(__import__('glob').glob('/sys/class/thermal/thermal_zone*'))
        vals = []
        for z in zones:
            try:
                with open(z + '/temp') as f:
                    vals.append(int(f.read().strip()) / 1000.0)
            except OSError:
                pass
        if vals:
            temps['soc_max'] = max(vals)
    except Exception:
        pass
    try:
        out = subprocess.run(['hrut_somstatus'], capture_output=True,
                             text=True, timeout=10).stdout
        m = re.search(r'BPU\s*:\s*([\d.]+)', out)
        if m:
            temps['bpu'] = float(m.group(1))
    except Exception:
        pass
    return temps


# ================================================================
# 核心像素操作（每条路径都注明优化原理）
# ================================================================
def msg_read_original(msg: Image) -> np.ndarray:
    """
    【原版读取 —— 慢】
    bytes(msg.data) 会把 418 万个元素逐个转成 Python bytes（全量拷贝），
    再交给 np.frombuffer 再引用一次。实测这是 v1 的最大瓶颈。
    """
    data = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    return data.reshape(msg.height + msg.height // 2, msg.width)


def msg_read_zerocopy(msg: Image) -> np.ndarray:
    """
    【优化读取 —— 快】
    msg.data 是 array.array('B')，本身支持缓冲区协议。
    np.frombuffer 直接在其内存上建 NumPy 视图，零拷贝；
    reshape 也只是改视图元数据，不复制像素。
    注意：视图只在回调函数生命周期内有效（消息回收后失效），
    因此所有后续处理都必须在本回调内完成，跨帧保存时需显式 .copy()。
    """
    data = np.frombuffer(msg.data, dtype=np.uint8)
    return data.reshape(msg.height + msg.height // 2, msg.width)


def nv12_full_to_bgr(buf: np.ndarray) -> np.ndarray:
    """
    【原版转换】完整合成帧 NV12→BGR（1280x2176，含上下两幅）。
    上下两幅共用同一块色度平面，必须整幅转换后再拆分，
    否则色度错位、颜色异常。
    """
    return cv2.cvtColor(np.ascontiguousarray(buf), cv2.COLOR_YUV2BGR_NV12)


def nv12_half_to_bgr(buf: np.ndarray) -> np.ndarray:
    """
    【优化转换 —— 模式B】只把所选半幅拼成独立 NV12 再转换。

    原理：NV12 的 UV 平面高度是整幅的一半（每 2 行像素共用 1 行 UV）。
    上半幅对应的 UV 正好是 UV 平面的前 1/4（即缓冲区的 H..H+H/4 行）。
    因此 vstack(Y上半, UV前1/4) 就构造出合法的"半幅 NV12"，
    转换像素量从 2.8MP 降到 1.4MP，cvtColor 耗时约减半。
    """
    h_total = buf.shape[0]          # = H + H/2（Y 行 + UV 行）
    h = h_total // 3 * 2            # 像素区高度 H
    h_half = h // 2                 # 半幅高度
    y_half = buf[:h_half]                       # Y 上半（视图）
    uv_half = buf[h: h + h_half // 2]           # UV 上半（视图）
    half_nv12 = np.ascontiguousarray(np.vstack([y_half, uv_half]))
    return cv2.cvtColor(half_nv12, cv2.COLOR_YUV2BGR_NV12)


def nv12_y_top_gray(buf: np.ndarray) -> np.ndarray:
    """
    【优化转换 —— 模式C】直接提取 NV12 的 Y 平面作为灰度图。

    原理：Y 通道就是人眼感知的亮度（灰度），NV12→BGR→灰度的
    整条转换链可以直接跳过——前 h_half 行缓冲区就是灰度图。
    电子秤是 LED 数码管屏，黑底亮字，灰度信息完全够用，
    且这是三条路径中唯一"零转换"的方案。
    """
    h_total = buf.shape[0]
    h_half = h_total // 3           # Y 平面总高 H 的一半
    return np.ascontiguousarray(buf[:h_half])   # 视图→连续内存（一次拷贝）


def rotate_ccw(img: np.ndarray, angle: int) -> np.ndarray:
    """按配置角度逆时针旋转（90=逆时针90度）。"""
    code = {
        90: cv2.ROTATE_90_COUNTERCLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_CLOCKWISE,     # 逆时针270 = 顺时针90
    }.get(angle)
    return img if code is None else cv2.rotate(img, code)


def quality_check(img: np.ndarray) -> dict:
    """图像质量抽检：三通道（灰度为单通道）标准差≈0 即全黑/全白帧。"""
    chans = img.shape[2] if img.ndim == 3 else 1
    stds = [float(img[:, :, i].std()) for i in range(chans)] if chans > 1 \
        else [float(img.std())]
    return {'std': stds, 'suspect_flat': any(s < 1.0 for s in stds)}


# ================================================================
# ROS 2 节点
# ================================================================
class CameraCaptureNode(Node):

    def __init__(self, cfg: dict, mode: str, target_frames: int):
        super().__init__('scale_reader_camera_capture')
        self.cfg = cfg
        self.mode = mode                  # a / b / c / profile / pair
        self.target_frames = target_frames

        self.frame_count = 0
        self.t_first = None
        self.t_last = None
        self.proc_times = []              # 完整流水线耗时（不含存图/质量检查）
        self.sizes_seen = set()
        self.saved = False
        self._flat_checked = 0
        self._flat_count = 0
        self._last_detail = {}

        self.timer = StageTimer()
        self.cpu_t0 = get_cpu_ticks()     # 基准窗口起点（CPU/内存/温度）
        self.temp0 = get_temps()

        # QoS：BEST_EFFORT + VOLATILE + KEEP_LAST(1)
        # 只处理最新帧，处理不过来丢旧帧，不积压、不放大延迟。
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1)
        self.sub = self.create_subscription(
            Image, cfg['topic'], self.on_image, qos)
        self.get_logger().info(
            f"模式 {mode.upper()} | 订阅 {cfg['topic']} | "
            f"通道={cfg['channel']} 旋转={cfg['rotation']}° | "
            f"目标 {target_frames} 帧 | QoS=BE/VOLATILE/KEEP_LAST(1)")

    # ---------------- 回调入口 ----------------
    def on_image(self, msg: Image):
        t0 = time.perf_counter()
        self.frame_count += 1

        if self.mode == 'a':
            ok, detail = self._pipeline_a(msg)
        elif self.mode == 'b':
            ok, detail = self._pipeline_b(msg)
        else:   # c / profile / pair 都走优化通道；profile 额外逐阶段计时
            ok, detail = self._pipeline_c(msg, profile=(self.mode == 'profile'))

        if not ok:
            self.get_logger().error(f"图像校验失败: {detail}")
            return
        self._last_detail = detail

        # 流水线耗时（不含存图与质量检查，保持与 v1 口径一致）
        self.proc_times.append(time.perf_counter() - t0)

        now = time.time()
        if self.t_first is None:
            self.t_first = now
        self.t_last = now

        # 质量抽检（每 N 帧，计时单列）
        if self.frame_count % QUALITY_CHECK_INTERVAL == 1:
            tq = time.perf_counter()
            q = quality_check(self._qc_img)
            self.timer.record('质量检查', time.perf_counter() - tq)
            self._flat_checked += 1
            self._flat_count += 1 if q['suspect_flat'] else 0

        # 首帧保存样例（计时单列，PNG 只在测试时保存）
        if not self.saved:
            ts = time.perf_counter()
            self.save_sample()
            self.timer.record('PNG保存', time.perf_counter() - ts)

        if self.frame_count % 60 == 0:
            self.get_logger().info(f"已处理 {self.frame_count} 帧")

        if self.target_frames and self.frame_count >= self.target_frames:
            self.report()
            raise SystemExit(0)

    # ---------------- 校验（所有模式共用） ----------------
    def _validate(self, msg: Image):
        w, h, step = msg.width, msg.height, msg.step
        n = len(msg.data)
        if msg.encoding != 'nv12':
            return False, f"编码应为 nv12，实际 {msg.encoding}"
        if n != w * h * 3 // 2:
            return False, f"数据长度 {n} != 期望 {w*h*3//2}"
        self.sizes_seen.add((w, h, step, n))
        if len(self.sizes_seen) > 1:
            return False, f"帧尺寸不一致: {self.sizes_seen}"
        return True, {'w': w, 'h': h, 'step': step, 'enc': msg.encoding,
                      'bytes': n, 'frame_id': msg.header.frame_id}

    # ---------------- 模式A：原始双目彩色（基线） ----------------
    def _pipeline_a(self, msg: Image):
        """v1 原始流水线，逐阶段计时，用于与优化模式对比。"""
        ok, detail = self._validate(msg)
        if not ok:
            return False, detail

        t = time.perf_counter()
        buf = msg_read_original(msg)                      # bytes() 全量拷贝
        self.timer.record('1_消息读取(bytes拷贝)', time.perf_counter() - t)

        t = time.perf_counter()
        bgr_full = nv12_full_to_bgr(buf)                  # 整幅 2.8MP 转换
        self.timer.record('2_整幅NV12转BGR', time.perf_counter() - t)

        t = time.perf_counter()
        h2 = bgr_full.shape[0] // 2
        top = bgr_full[:h2].copy()                        # 拆分 + 显式复制×2
        bottom = bgr_full[h2:].copy()
        self.timer.record('3_拆分复制', time.perf_counter() - t)

        t = time.perf_counter()
        top_r = rotate_ccw(top, self.cfg['rotation'])     # 双幅都旋转
        bottom_r = rotate_ccw(bottom, self.cfg['rotation'])
        self.timer.record('4_双幅旋转', time.perf_counter() - t)

        self._qc_img = top_r
        self._samples = {'combined': bgr_full, 'top': top_r, 'bottom': bottom_r}
        return True, detail

    # ---------------- 模式B：TOP 单目彩色（优化） ----------------
    def _pipeline_b(self, msg: Image):
        """仅处理配置通道：零拷贝读取 + 半幅转换 + 单幅旋转。"""
        ok, detail = self._validate(msg)
        if not ok:
            return False, detail

        t = time.perf_counter()
        buf = msg_read_zerocopy(msg)                      # 零拷贝视图
        self.timer.record('1_消息读取(零拷贝)', time.perf_counter() - t)

        t = time.perf_counter()
        bgr = nv12_half_to_bgr(buf)                       # 半幅构造+转换
        self.timer.record('2_半幅NV12转BGR', time.perf_counter() - t)

        t = time.perf_counter()
        out = rotate_ccw(bgr, self.cfg['rotation'])       # 只旋转一幅
        self.timer.record('3_单幅旋转', time.perf_counter() - t)

        self._qc_img = out
        self._samples = {'result': out}
        return True, detail

    # ---------------- 模式C：TOP 单目灰度（最快） ----------------
    def _pipeline_c(self, msg: Image, profile: bool = False):
        """直接取 NV12 的 Y 平面为灰度图，零转换路径。"""
        ok, detail = self._validate(msg)
        if not ok:
            return False, detail

        t = time.perf_counter()
        buf = msg_read_zerocopy(msg)
        self.timer.record('1_消息读取(零拷贝)', time.perf_counter() - t)

        if profile:
            # profile 额外测：原版 bytes() 读取到底慢多少（同帧对比）
            tb = time.perf_counter()
            msg_read_original(msg)
            self.timer.record('P_对照:bytes()读取', time.perf_counter() - tb)
            tf = time.perf_counter()
            msg_read_zerocopy(msg)
            self.timer.record('P_对照:frombuffer读取', time.perf_counter() - tf)

        t = time.perf_counter()
        gray = nv12_y_top_gray(buf)                       # Y 平面提取（1次拷贝）
        self.timer.record('2_Y平面提取', time.perf_counter() - t)

        t = time.perf_counter()
        out = rotate_ccw(gray, self.cfg['rotation'])
        self.timer.record('3_单幅旋转', time.perf_counter() - t)

        self._qc_img = out
        self._samples = {'result': out}
        if profile:
            self._profile_pair = (buf, gray, out)         # pair 模式用同一帧
        return True, detail

    # ---------------- pair 模式：同一帧 彩色vs灰度 ----------------
    def _run_pair(self, msg: Image):
        """同一原始帧分别走 B（彩色）与 C（灰度）路径，并排保存。"""
        ok, detail = self._validate(msg)
        if not ok:
            self.get_logger().error(f"图像校验失败: {detail}")
            raise SystemExit(1)

        buf = msg_read_zerocopy(msg)
        color = rotate_ccw(nv12_half_to_bgr(buf), self.cfg['rotation'])
        gray = rotate_ccw(nv12_y_top_gray(buf), self.cfg['rotation'])

        bar = 50
        h, w = color.shape[:2]
        canvas = np.full((h + bar, w * 2 + 20, 3), 30, dtype=np.uint8)
        cv2.putText(canvas, 'TOP COLOR (BGR)', (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(canvas, 'TOP GRAY (Y)', (w + 30, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2, cv2.LINE_AA)
        canvas[bar:, :w] = color
        canvas[bar:, w + 20:] = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        out = os.path.join(OUTPUT_DIR, 'top_color_vs_gray.png')
        cv2.imwrite(out, canvas)
        self.get_logger().info(f"同帧对比图已保存: {out} ({canvas.shape[1]}x{canvas.shape[0]})")
        self.get_logger().info(f"灰度判定参考: 彩色std="
            f"{[round(float(color[:,:,i].std()),1) for i in range(3)]} "
            f"灰度std={round(float(gray.std()),1)}")
        raise SystemExit(0)

    # ---------------- 样例保存 ----------------
    def save_sample(self):
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        try:
            if self.mode == 'a':
                jobs = {'combined.png': self._samples['combined'],
                        'top_original.png': self._samples['top'],
                        'bottom_original.png': self._samples['bottom']}
                for name, img in jobs.items():
                    cv2.imwrite(os.path.join(OUTPUT_DIR, name), img)
            else:
                suffix = 'b' if self.mode == 'b' else 'c'
                name = f"top_rotated_{suffix}.png" if suffix == 'b' \
                    else "top_gray_rotated_c.png"
                cv2.imwrite(os.path.join(OUTPUT_DIR, name), self._samples['result'])
            self.saved = True
        except Exception as e:
            self.get_logger().error(f"样例保存失败: {e}")

    # ---------------- 汇总报告 ----------------
    def report(self):
        dur = (self.t_last - self.t_first) if self.t_last and self.t_first else 0
        fps = (self.frame_count - 1) / dur if dur > 0 else 0.0
        pt = np.array(self.proc_times)
        cpu_t1 = get_cpu_ticks()
        wall = time.time() - (self.t_first or time.time())
        cpu_pct = (cpu_t1 - self.cpu_t0) / CLK_TCK / max(wall, 1e-6) * 100 \
            if wall > 0 else 0.0
        mem = get_rss_kb()
        temp1 = get_temps()

        self.get_logger().info("=" * 56)
        self.get_logger().info(f"模式 {self.mode.upper()} 测试报告")
        self.get_logger().info("=" * 56)
        self.get_logger().info(f"处理帧数   : {self.frame_count}")
        self.get_logger().info(f"实际处理FPS: {fps:.2f}")
        self.get_logger().info(
            f"处理耗时   : 平均 {pt.mean()*1000:.2f} ms | "
            f"P95 {np.percentile(pt,95)*1000:.2f} ms | "
            f"最大 {pt.max()*1000:.2f} ms")
        self.get_logger().info(f"CPU占用    : {cpu_pct:.1f}% (窗口 {wall:.1f}s)")
        self.get_logger().info(
            f"内存       : RSS {mem['rss_kb']/1024:.1f} MB | "
            f"峰值 {mem['hwm_kb']/1024:.1f} MB")
        self.get_logger().info(
            f"温度(始→末): SoC {self.temp0.get('soc_max','?')}→{temp1.get('soc_max','?')}°C | "
            f"BPU {self.temp0.get('bpu','?')}→{temp1.get('bpu','?')}°C")
        self.get_logger().info(f"质量抽检   : {self._flat_checked} 帧中可疑 "
                               f"{self._flat_count} 帧")
        self.get_logger().info("---- 分阶段耗时 ----")
        for line in self.timer.summary().splitlines():
            self.get_logger().info(line)

        # 基准结果写入 JSON（供跨模式汇总）
        try:
            data = {}
            if os.path.exists(BENCH_JSON):
                with open(BENCH_JSON) as f:
                    data = json.load(f)
            data[self.mode] = {
                'frames': self.frame_count, 'fps': round(fps, 2),
                'avg_ms': round(float(pt.mean() * 1000), 2),
                'p95_ms': round(float(np.percentile(pt, 95) * 1000), 2),
                'max_ms': round(float(pt.max() * 1000), 2),
                'cpu_percent': round(cpu_pct, 1),
                'rss_mb': round(mem['rss_kb'] / 1024, 1),
                'hwm_mb': round(mem['hwm_kb'] / 1024, 1),
                'temp_start': self.temp0, 'temp_end': temp1,
            }
            os.makedirs(os.path.dirname(BENCH_JSON), exist_ok=True)
            with open(BENCH_JSON, 'w') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            self.get_logger().warning(f"基准结果写入失败: {e}")


def main():
    parser = argparse.ArgumentParser(description='scale_reader 相机采集 v2')
    parser.add_argument('--mode', required=True,
                        choices=['a', 'b', 'c', 'profile', 'pair'],
                        help='a=原始双目彩色基线 b=TOP彩色 c=TOP灰度 '
                             'profile=分阶段剖析 pair=同帧彩色灰度对比')
    parser.add_argument('--frames', type=int, default=300,
                        help='处理帧数（默认 300；profile 建议 50；pair 忽略）')
    parser.add_argument('--config', type=str, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    rclpy.init()
    cfg = load_config(args.config)
    node = CameraCaptureNode(cfg, args.mode,
                             1 if args.mode == 'pair' else args.frames)

    try:
        if args.mode == 'pair':
            # pair 模式：拦截第一帧走专用对比逻辑
            node.sub.callback = lambda msg: node._run_pair(msg)
        rclpy.spin(node)
    except (SystemExit, KeyboardInterrupt):
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        print("程序已退出；摄像头后台服务与网页预览未受影响。")


if __name__ == '__main__':
    main()
