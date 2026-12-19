#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================
scale_reader / channel_analysis.py   （颜色通道与数字对比度分析）
================================================================

目的：判断"数字模糊"能否靠选通道 + 增强对比度改善。

输入（不重新采集、不动 ROI/相机参数）：
    tests/images/quality/roi_color_01..12.png
    tests/images/quality/roi_gray_01..12.png   （NV12 的真实 Y 平面）

对每帧拆出 4 个单通道：
    Y = roi_gray（亮度，近似人眼感知）
    R / G / B = 彩色 ROI 的三通道

每个通道做 3 个版本：
    原始 / 百分位线性拉伸(P2–P98) / CLAHE(局部自适应直方图均衡)

统计区域：只取"实测发光屏体内部"（连通域外接框内缩 3px），
避免黑色边框、按钮、秤体拉低/拉偏统计；展示仍用完整 ROI。

局部笔画对比度（比整图 std 更贴近清晰度）：
    bg = 31×31 中值滤波 ≈ 局部背景亮度
    stroke = bg − ch > 25 的像素（数字笔画核心）
    contrast = stroke 像素上 (bg − ch) 的均值
    rel      = contrast / 局部背景均值（相对对比度，消除通道亮度差）
这个指标衡量"笔画比它周围背景暗多少"，正是 OCR 能否切开笔画的关键。

输出：tests/images/channel_analysis/
    fXX_{Y,R,G,B}_{orig,stretch,clahe}.png   每帧每通道每处理
    montage_3x.png                            5 行 × 3 列、每格 3×
    metrics.json                              逐帧指标 + 12 帧汇总
不覆盖 tests/images/quality/ 下的原始图片。

运行：
    source /opt/tros/humble/setup.bash
    cd /home/sunrise/Chinese-Cooking-Assistant
    python3 src/scale_reader/channel_analysis.py
"""

import os
import sys
import json
import glob

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from roi_extractor import load_roi_cfg            # noqa: E402

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC_DIR = os.path.join(PROJECT_ROOT, 'tests', 'images', 'quality')
OUT_DIR = os.path.join(PROJECT_ROOT, 'tests', 'images', 'channel_analysis')

CHANNELS = ('Y', 'R', 'G', 'B')
METHODS = ('orig', 'stretch', 'clahe')


# ================================================================
# 屏体内部掩膜
# ================================================================
def display_bbox(color_roi: np.ndarray, shrink: int = 3):
    """
    从彩色 ROI 自动找发光屏外接框：B 通道高阈值 → 开运算 →
    最大连通域。返回相对 ROI 的 (x1,y1,x2,y2)，四周内缩 shrink。
    找不到时退化为整幅 ROI（并在日志中提示）。
    """
    b = color_roi[:, :, 0]
    mask = (b >= 120).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n < 2:
        h, w = color_roi.shape[:2]
        return 0, 0, w, h, False
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, a = st[i]
    if a < 0.05 * mask.size:
        H, W = color_roi.shape[:2]
        return 0, 0, W, H, False
    x1, y1 = int(x) + shrink, int(y) + shrink
    x2, y2 = int(x) + int(w) - shrink, int(y) + int(h) - shrink
    return x1, y1, x2, y2, True


# ================================================================
# 增强方法
# ================================================================
def stretch_p2p98(ch: np.ndarray, mask_region) -> np.ndarray:
    """
    百分位线性拉伸：用屏体内部像素的 P2 / P98 作为黑/白点，
    映射到 0–255。统计只用内部区域，避免黑边框把 P2 拉到 0。
    """
    x1, y1, x2, y2 = mask_region
    ref = ch[y1:y2, x1:x2]
    lo, hi = np.percentile(ref, 2.0), np.percentile(ref, 98.0)
    if hi - lo < 1e-6:
        return ch.copy()
    out = (ch.astype(np.float32) - lo) * (255.0 / (hi - lo))
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_clahe(ch: np.ndarray, clip=2.0, tiles=8) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=clip,
                           tileGridSize=(tiles, tiles)).apply(ch)


# ================================================================
# 指标
# ================================================================
def channel_metrics(ch: np.ndarray, region) -> dict:
    """
    只统计屏体内部：
      mean/p5/p50/p95  亮度分布
      sat255           像素值 ==255 的真实比例
      局部笔画对比度：bg(31×31 中值) − ch，取 >25 的笔画核心
    """
    x1, y1, x2, y2 = region
    ref = ch[y1:y2, x1:x2].astype(np.float32)
    bg = cv2.medianBlur(ch, 31)[y1:y2, x1:x2].astype(np.float32)
    diff = bg - ref
    stroke = diff > 25
    n_stroke = int(stroke.sum())
    contrast = float(diff[stroke].mean()) if n_stroke else 0.0
    bg_mean = float(bg.mean()) or 1.0
    return {
        'mean': round(float(ref.mean()), 2),
        'p5': round(float(np.percentile(ref, 5)), 1),
        'p50': round(float(np.percentile(ref, 50)), 1),
        'p95': round(float(np.percentile(ref, 95)), 1),
        'std': round(float(ref.std()), 2),
        'sat255_pct': round(float((ref >= 255).mean() * 100), 2),
        'stroke_pct': round(float(n_stroke / ref.size * 100), 2),
        'stroke_contrast': round(contrast, 2),
        'stroke_rel': round(float(contrast / bg_mean), 3),
    }


def lap_var(img: np.ndarray, region) -> float:
    x1, y1, x2, y2 = region
    return float(cv2.Laplacian(img[y1:y2, x1:x2], cv2.CV_64F).var())


# ================================================================
# 拼接图
# ================================================================
def build_montage(rows, cols, cells, out_path, scale=3):
    """
    rows: 行标题（含 COLOR 行）
    cols: 列标题（ORIGINAL / STRETCH / CLAHE）
    cells: {(row_idx, col_idx): 单通道 uint8 图 或 None}
    每格 3× 放大，INTER_NEAREST，画布按内容定尺寸，绝不压缩。
    """
    PAD, LBL, TLBL = 8, 26, 30
    th, tw = next(iter(cells.values())).shape[:2]
    cw, chh = tw * scale, th * scale
    W = PAD + len(cols) * (cw + PAD)
    H = TLBL + PAD + len(rows) * (LBL + chh + PAD)
    canvas = np.full((H, W, 3), 30, dtype=np.uint8)
    for j, cname in enumerate(cols):
        x = PAD + j * (cw + PAD)
        cv2.putText(canvas, cname, (x + 4, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    for i, rname in enumerate(rows):
        y = TLBL + PAD + i * (LBL + chh + PAD)
        cv2.putText(canvas, rname, (2, y + 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(canvas, rname, (6, y + 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
        for j in range(len(cols)):
            img = cells.get((i, j))
            if img is None:
                continue
            x = PAD + j * (cw + PAD)
            big = cv2.resize(img, (cw, chh), interpolation=cv2.INTER_NEAREST)
            big = big if big.ndim == 3 else cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
            canvas[y + LBL:y + LBL + chh, x:x + cw] = big
    cv2.imwrite(out_path, canvas)
    return canvas.shape


# ================================================================
def main():
    cfg = load_roi_cfg(os.path.join(PROJECT_ROOT, 'config', 'roi.yaml'))
    os.makedirs(OUT_DIR, exist_ok=True)

    color_paths = sorted(glob.glob(os.path.join(SRC_DIR, 'roi_color_*.png')))
    gray_paths = sorted(glob.glob(os.path.join(SRC_DIR, 'roi_gray_*.png')))
    n = min(len(color_paths), len(gray_paths))
    print(f"找到 {n} 组 ROI（彩色 {len(color_paths)} / 灰度 {len(gray_paths)}）")
    if n == 0:
        raise SystemExit("没有可用的 ROI 图片，请先运行 quality_test.py")

    # 屏体内部区域：用第 1 帧确定，全部帧共用（相机固定）
    c0 = cv2.imread(color_paths[0], cv2.IMREAD_COLOR)
    rx1, ry1, rx2, ry2, ok = display_bbox(c0)
    print(f"屏体内部统计区(相对 ROI): ({rx1},{ry1})-({rx2},{ry2}) "
          f"{'自动检测' if ok else '退化为整幅 ROI'}")
    region = (rx1, ry1, rx2, ry2)

    per_frame = []
    best = {'lap': -1, 'idx': 0}

    for k in range(n):
        color = cv2.imread(color_paths[k], cv2.IMREAD_COLOR)
        gray = cv2.imread(gray_paths[k], cv2.IMREAD_GRAYSCALE)
        if color is None or gray is None:
            print(f"跳过损坏文件: {color_paths[k]}")
            continue
        chans = {'Y': gray,
                 'R': color[:, :, 2],
                 'G': color[:, :, 1],
                 'B': color[:, :, 0]}
        rec = {'frame': k + 1, 'channels': {}}
        for name, ch in chans.items():
            rec['channels'][name] = channel_metrics(ch, region)
            rec['channels'][name]['lap_var'] = round(lap_var(ch, region), 1)
            cv2.imwrite(os.path.join(OUT_DIR, f"f{k+1:02d}_{name}_orig.png"), ch)
            cv2.imwrite(os.path.join(OUT_DIR, f"f{k+1:02d}_{name}_stretch.png"),
                        stretch_p2p98(ch, region))
            cv2.imwrite(os.path.join(OUT_DIR, f"f{k+1:02d}_{name}_clahe.png"),
                        apply_clahe(ch))
        per_frame.append(rec)
        lv = rec['channels']['Y']['lap_var']
        if lv > best['lap']:
            best = {'lap': lv, 'idx': k}

    # ---------------- 12 帧汇总 ----------------
    summary = {}
    for name in CHANNELS:
        keys = ('mean', 'std', 'sat255_pct', 'stroke_contrast',
                'stroke_rel', 'stroke_pct', 'lap_var')
        s = {}
        for key in keys:
            vals = np.array([r['channels'][name][key] for r in per_frame])
            s[key] = {'mean': round(float(vals.mean()), 3),
                      'std': round(float(vals.std()), 4),
                      'min': round(float(vals.min()), 3),
                      'max': round(float(vals.max()), 3)}
        summary[name] = s

    with open(os.path.join(OUT_DIR, 'metrics.json'), 'w') as f:
        json.dump({'region_in_roi': {'x1': rx1, 'y1': ry1, 'x2': rx2, 'y2': ry2},
                   'frames': per_frame, 'summary': summary},
                  f, ensure_ascii=False, indent=2)

    # ---------------- 打印汇总 ----------------
    print("\n通道  亮度均值  P5/P50/P95        255占比  笔画占比  笔画对比  相对对比  Lap")
    for name in CHANNELS:
        s = summary[name]
        print(f"{name:3s}  {s['mean']['mean']:7.1f}  "
              f"{s['std']['min']:5.1f}-{s['std']['max']:5.1f}  "
              f"{s['sat255_pct']['mean']:7.2f}%  {s['stroke_pct']['mean']:7.2f}%  "
              f"{s['stroke_contrast']['mean']:8.2f}  {s['stroke_rel']['mean']:8.3f}  "
              f"{s['lap_var']['mean']:8.1f}")
    print("12 帧稳定性（标准差，越小越稳）:")
    for name in CHANNELS:
        s = summary[name]
        print(f"  {name}: 亮度σ={s['mean']['std']:.3f} 对比σ={s['stroke_contrast']['std']:.3f} "
              f"Lapσ={s['lap_var']['std']:.2f}")

    # ---------------- 拼接图（用最清晰的一帧）----------------
    k = best['idx']
    color = cv2.imread(color_paths[k], cv2.IMREAD_COLOR)
    gray = cv2.imread(gray_paths[k], cv2.IMREAD_GRAYSCALE)
    chans = {'Y': gray, 'R': color[:, :, 2], 'G': color[:, :, 1], 'B': color[:, :, 0]}
    rows = ['COLOR', 'Y', 'R', 'G', 'B']
    cols = ['ORIGINAL', 'P2-P98 STRETCH', 'CLAHE']
    cells = {(0, 0): color}
    for i, name in enumerate(CHANNELS, start=1):
        ch = chans[name]
        cells[(i, 0)] = ch
        cells[(i, 1)] = stretch_p2p98(ch, region)
        cells[(i, 2)] = apply_clahe(ch)
    shape = build_montage(rows, cols, cells,
                          os.path.join(OUT_DIR, 'montage_3x.png'))
    print(f"\n拼接图: {os.path.join(OUT_DIR, 'montage_3x.png')} {shape} "
          f"(使用第 {k+1} 帧，Y 通道 Lap 最高)")

    # 推荐结论（基于数据，不含主观猜测）
    rel = {n_: summary[n_]['stroke_rel']['mean'] for n_ in CHANNELS}
    best_ch = max(rel, key=rel.get)
    print(f"相对笔画对比度排序: " +
          " > ".join(f"{c}({rel[c]:.3f})" for c in sorted(rel, key=rel.get, reverse=True)))
    print(f"推荐通道: {best_ch}")


if __name__ == '__main__':
    main()