#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================
scale_reader / perspective_corrector.py   （第四阶段 · v2 人工四边形）
================================================================

本版改动（相对 v1 minAreaRect 版）：
    1) 完全不再自动检测屏体。角点只从 config/perspective.yaml 读取，
       增加 calibration: manual 显式声明，杜绝再退回 minAreaRect。
    2) 输出尺寸改为 auto：由「外扩后四边形对边平均长度」推导，
       不再手工填死 205×50（1.28° 与 1.72° 的梯形拉伸会被放大）。
    3) 同时生成 margin=4px 与 margin=8px 两版，人工对比底部笔画。
    4) 新增「校正后屏体左/右边缘垂直度」度量：
       v1 只能用眼睛判断右侧还歪不歪，本版直接给出斜率角度。

为什么是梯形而不是旋转矩形（v1 的根因）：
    真实屏体上下边倾斜 2.05° / 11.21°，相差 9°；
    minAreaRect 只有直角，只能给出一个旋转矩形，
    右上角自然被推到电子秤外壳上，右侧必然残留倾斜。

两个核心 OpenCV 函数：
    1) cv2.getPerspectiveTransform(src, dst)
       4 点 → 4 点，解 3×3 单应矩阵 H（8 个自由度，4 点恰好定解）。
       点序必须一致：左上、右上、右下、左下。
    2) cv2.warpPerspective(img, H, (w, h), flags=INTER_CUBIC)
       反向映射重采样，无空洞。插值选三次，保住七段管笔画边缘。

工程约束：
    - 同一帧的彩色、Y 灰度、R 通道必须共用同一个 H，否则通道错位；
    - 固定机位，H 只算一次，12 帧复用（本阶段要验证的正是这点）；
    - 不重新采集、不改 ROI、不改相机参数、不覆盖 v1 的输出文件。

输出（tests/images/perspective/v2_*）：
    v2_warp_color_m4.png / m8.png      校正后彩色
    v2_warp_y_m4.png / m8.png          校正后 Y 灰度
    v2_warp_y_clahe_m4.png / m8.png    Y + CLAHE
    v2_warp_r_clahe_m4.png             R + CLAHE
    v2_montage_compare_3x.png          七格对比图（全英文标注）
    v2_montage_12f_clahe_3x.png        12 帧稳定性对比
    v2_metrics.json                    逐帧指标

运行：
    python3 src/scale_reader/perspective_corrector.py
"""

import os
import sys
import json
import glob

import cv2
import numpy as np
import yaml

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

INTERP = {'cubic': cv2.INTER_CUBIC, 'linear': cv2.INTER_LINEAR,
          'nearest': cv2.INTER_NEAREST}

TAG = 'v2'


# ================================================================
# 配置
# ================================================================
def load_perspective_cfg(path: str) -> dict:
    """
    读取 perspective.yaml。

    角点顺序固定「左上 → 右上 → 右下 → 左下」。顺序错一位，
    单应矩阵就会把画面翻转或镜像，这是透视校正最常见的坑，
    所以这里不做任何自动重排（自动重排会掩盖人工标定的错误）。
    """
    with open(path, 'r') as f:
        cfg = yaml.safe_load(f)

    if str(cfg.get('calibration', 'manual')).lower() != 'manual':
        raise SystemExit('本版只接受 calibration: manual（人工标定）')

    c = cfg['corners']
    src = np.array([c['top_left'], c['top_right'],
                    c['bottom_right'], c['bottom_left']], dtype=np.float32)
    if src.shape != (4, 2):
        raise SystemExit('corners 必须是 4 个 [x, y] 点')
    cfg['src_quad'] = src
    return cfg


def offset_quad(pts: np.ndarray, margin: float) -> np.ndarray:
    """
    按「每条边沿外法线平移 margin 像素」做斜接（miter）外扩。

    为什么不用「从质心沿射线推角点」：
        射线方向是角点对角线，上下边实际只前移约 1.3px，
        而数字底行笔画本就贴边，等于没留余量。
        按边平移才能保证四条边各自的余量都恰好等于 margin。

    实现：每条边求单位外法线（用质心判断朝外方向），
          得到 4 条偏移后的直线，相邻两线求交点 = 新顶点。
          交点法就是斜接，顶点会沿角平分线外移，
          锐角角点（本图右下角约 60°）会外移得多一些，这是正确的。
    """
    ctr = pts.mean(axis=0)
    n = len(pts)
    lines = []
    for i in range(n):
        p0, p1 = pts[i], pts[(i + 1) % n]
        e = p1 - p0
        e = e / np.linalg.norm(e)
        nrm = np.array([e[1], -e[0]], dtype=np.float64)
        mid = (p0 + p1) / 2.0
        if float(np.dot(nrm, mid - ctr)) < 0:      # 法线必须指向四边形外
            nrm = -nrm
        lines.append((p0 + nrm * margin, e))

    out = []
    for i in range(n):
        a1, d1 = lines[(i - 1) % n]
        a2, d2 = lines[i]
        A = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]], dtype=np.float64)
        b = (a2 - a1).astype(np.float64)
        t = np.linalg.solve(A, b)
        out.append(a1 + t[0] * d1)
    return np.array(out, dtype=np.float32)


def quad_side_lengths(q: np.ndarray):
    """返回 (上, 右, 下, 左) 四条边长，用于推导不拉伸的输出尺寸。"""
    d = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
    return d  # top, right, bottom, left


def resolve_output_size(expanded: np.ndarray, cfg_size):
    """
    output_size 为 auto 时：宽 = (上边 + 下边)/2，高 = (左边 + 右边)/2。
    用对边平均值而不是取某一条边，避免梯形被单向拉伸。
    """
    top, right, bottom, left = quad_side_lengths(expanded)
    w = int(round((top + bottom) / 2.0))
    h = int(round((left + right) / 2.0))
    if cfg_size in (None, 'auto', 'AUTO'):
        return (max(w, 8), max(h, 4))
    return (int(cfg_size[0]), int(cfg_size[1]))


def build_matrix(src_quad: np.ndarray, size):
    """
    getPerspectiveTransform：源四边形 → 目标矩形。
    目标点用 (w-1, h-1)，让整幅结果落在像素网格内不丢边界。
    """
    w, h = int(size[0]), int(size[1])
    dst = np.array([[0, 0], [w - 1, 0],
                    [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    return cv2.getPerspectiveTransform(src_quad, dst), dst


# ================================================================
# 度量：校正后屏体边缘垂直度 + 数字笔画边距
# ================================================================
def panel_mask(bgr: np.ndarray) -> np.ndarray:
    """
    屏体掩膜：蓝色背光强、且明显偏蓝（B-R 大）。
    校正后经过三次插值，边缘会软化，阈值比原始 ROI 略放宽
    （235/100 → 205/70），并用 3×3 闭运算补断点。
    """
    b = bgr[:, :, 0].astype(np.int16)
    g = bgr[:, :, 1].astype(np.int16)
    r = bgr[:, :, 2].astype(np.int16)
    m = ((b >= 205) & (b - r >= 70) & (b - g >= 20)).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def edge_verticality(bgr: np.ndarray) -> dict:
    """
    校正的最终验收：屏体左、右边缘应当接近垂直（0°）。

    做法：逐行取掩膜的最左/最右像素，拟合 x = a*y + b，
          斜率 a 转角度 atan(a) 就是边缘相对垂直方向的偏角。

    行筛选（关键，踩过坑）：
        只保留「亮区几乎铺满整幅宽度」的行（亮像素数 >= 60% 宽，
        且 max-min >= 85% 宽）。否则屏体上/下沿还没铺满的短行会被
        当成边缘，max-x 从 53 直接跳到 192，斜率被拉成 43° 的假值
        —— 那是测量 bug，不是真实倾斜。
    """
    m = panel_mask(bgr)
    H, W = m.shape[:2]
    res = {'left_deg': float('nan'), 'right_deg': float('nan'),
           'left_rows': 0, 'right_rows': 0, 'edge_x': {}}
    _ys, _ = np.nonzero(m)
    if _ys.size == 0:
        return res
    # 去掉屏体上下各 4px：圆角与外沿倒角会把斜率的端点拉偏（实测差 1°）
    y_lo, y_hi = int(_ys.min()) + 4, int(_ys.max()) - 4
    for name in ('left', 'right'):
        ys, xs, xmed = [], [], []
        for y in range(y_lo, y_hi + 1):
            row = np.nonzero(m[y])[0]
            if row.size >= 0.60 * W and (row.max() - row.min()) >= 0.85 * W:
                ys.append(y)
                xs.append(row.min() if name == 'left' else row.max())
        if len(ys) < 10:
            continue
        ys = np.array(ys, dtype=np.float64)
        xs = np.array(xs, dtype=np.float64)
        a, _ = np.polyfit(ys, xs, 1)
        res[name + '_deg'] = float(np.degrees(np.arctan(a)))
        res[name + '_rows'] = int(len(ys))
        res['edge_x'][name] = float(np.median(xs))
    return res


def stroke_margins(bgr: np.ndarray, gray: np.ndarray) -> dict:
    """
    数字笔画定位 + 到屏体边缘的距离，用来判断笔画是否被截断。

    为什么必须限定在屏体掩膜内部（踩过的坑）：
        屏体亮边到外侧暗背景的过渡带，本身就是一个「比邻域暗」的
        阶跃，直接在全图做背景中值差分，会把这圈边框当成笔画，
        得到的边距恒为 3px（正是图像边框裁剪量），毫无意义。
        因此先用蓝色屏幕掩膜划出屏体，再腐蚀 1px 只看内部。

    阈值为什么只有 6：
        本设备屏体亮底约 246，数字笔画最暗处只比周围暗 8–15 级；
        阈值取 18 一个笔画都抓不到，看起来像「没有数字」。
        取 6 后用面积 >= 15 过滤噪点。
    """
    H, W = gray.shape[:2]
    pm = panel_mask(bgr)
    n, lab, st, _ = cv2.connectedComponentsWithStats(pm, 8)
    if n < 2:
        return {'comps': 0, 'panel': None, 'digit': None,
                'to_panel': None, 'to_image': None}

    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    panel = (lab == i).astype(np.uint8)
    px, py, pw, ph = (int(st[i, cv2.CC_STAT_LEFT]), int(st[i, cv2.CC_STAT_TOP]),
                      int(st[i, cv2.CC_STAT_WIDTH]), int(st[i, cv2.CC_STAT_HEIGHT]))
    inner = cv2.erode(panel, np.ones((3, 3), np.uint8))

    bg = cv2.medianBlur(gray, 31).astype(np.int16)
    sm = (((bg - gray.astype(np.int16)) > 6) & (inner > 0)).astype(np.uint8)

    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(sm, 8)
    keep = np.zeros_like(sm)
    comps = 0
    for j in range(1, n2):
        if int(st2[j, cv2.CC_STAT_AREA]) >= 15:
            keep[lab2 == j] = 1
            comps += 1
    ys, xs = np.nonzero(keep)
    if ys.size == 0:
        return {'comps': 0, 'panel': [px, py, pw, ph], 'digit': None,
                'to_panel': None, 'to_image': None}

    dx0, dy0, dx1, dy1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    return {'comps': comps,
            'panel': [px, py, pw, ph],
            'digit': [dx0, dy0, dx1, dy1],
            'to_panel': {'l': dx0 - px, 'r': px + pw - 1 - dx1,
                         't': dy0 - py, 'b': py + ph - 1 - dy1},
            'to_image': {'l': dx0, 'r': W - 1 - dx1,
                         't': dy0, 'b': H - 1 - dy1}}


def stroke_residual(gray: np.ndarray, gain: int = 6) -> np.ndarray:
    """
    诊断用：把「比邻域暗」的残差放大 gain 倍。
    屏内数字只比亮底暗 8–15 级，原图上几乎看不见；
    放大后可直接肉眼检查笔画是否完整、底部是否被切。
    注意：仅用于人工验证，不属于正式处理流程。
    """
    bg = cv2.medianBlur(gray, 31).astype(np.int16)
    d = np.clip(bg - gray.astype(np.int16), 0, 48)
    return np.clip(d * gain, 0, 255).astype(np.uint8)


def apply_clahe(gray: np.ndarray, clip=2.0, tiles=8) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(gray)


# ================================================================
# 绘图
# ================================================================
def put_quad(img: np.ndarray, quad: np.ndarray, color=(0, 0, 255)) -> np.ndarray:
    """在 ROI 上画四边形与四个角点（标注 LT/RT/RB/LB，全英文）。"""
    out = img.copy()
    pts = np.round(quad).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(out, [pts], True, color, 1, cv2.LINE_AA)
    names = ['LT', 'RT', 'RB', 'LB']
    for i, (x, y) in enumerate(quad):
        cv2.circle(out, (int(round(x)), int(round(y))), 3, (0, 255, 255),
                   -1, cv2.LINE_AA)
        tx = min(max(int(round(x)) + 4, 2), out.shape[1] - 24)
        ty = min(max(int(round(y)) - 4, 11), out.shape[0] - 4)
        cv2.putText(out, names[i], (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def build_montage(rows, scale, out_path, pad=10, label_h=24, title_h=30,
                  title=None):
    """
    rows: [[(label, img), ...], ...]
    每格独立放大 scale 倍，列宽/行高取该列/该行的最大值，
    画布据此撑开 —— 绝不为塞进画布而缩小任何子图（v1 的 3× 图过小
    就是被固定画布压掉的）。图像缩放用最近邻，保证像素边界锐利。
    """
    cells_all = []
    for row in rows:
        cells = []
        for label, img in row:
            bgr = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            h, w = bgr.shape[:2]
            cells.append((label, cv2.resize(bgr, (w * scale, h * scale),
                                            interpolation=cv2.INTER_NEAREST)))
        cells_all.append(cells)

    ncol = max(len(r) for r in cells_all)
    col_w = [0] * ncol
    for r in cells_all:
        for j, (_, im) in enumerate(r):
            col_w[j] = max(col_w[j], im.shape[1])
    row_h = [max(im.shape[0] for _, im in r) for r in cells_all]

    W = pad + sum(c + pad for c in col_w)
    H = title_h + pad + sum(hh + label_h + pad for hh in row_h)
    canvas = np.full((H, W, 3), 30, dtype=np.uint8)
    if title:
        cv2.putText(canvas, title, (pad, 21), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255), 1, cv2.LINE_AA)
    y = title_h + pad
    for i, cells in enumerate(cells_all):
        x = pad
        for j, (label, im) in enumerate(cells):
            cv2.putText(canvas, label, (x + 2, y + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 0), 1,
                        cv2.LINE_AA)
            yy = y + label_h
            canvas[yy:yy + im.shape[0], x:x + im.shape[1]] = im
            x += col_w[j] + pad
        y += row_h[i] + label_h + pad
    cv2.imwrite(out_path, canvas)
    return canvas.shape


# ================================================================
def main():
    cfg = load_perspective_cfg(
        os.path.join(PROJECT_ROOT, 'config', 'perspective.yaml'))
    in_dir = os.path.join(PROJECT_ROOT, cfg['input_dir'])
    out_dir = os.path.join(PROJECT_ROOT, cfg['output_dir'])
    os.makedirs(out_dir, exist_ok=True)

    interp = INTERP.get(str(cfg.get('interpolation', 'cubic')), cv2.INTER_CUBIC)
    raw = cfg['src_quad']
    margins = cfg.get('margin_test_px') or [cfg.get('margin_px', 0)]
    margins = sorted({int(m) for m in margins} | {int(cfg.get('margin_px', 0))})

    print('=== 人工四边形（ROI 内坐标）===')
    for nm, p in zip(['LT', 'RT', 'RB', 'LB'], raw):
        print(f'  {nm}: ({p[0]:.0f}, {p[1]:.0f})')
    tl, tr, br, bl = raw
    top_deg = np.degrees(np.arctan2(tr[1] - tl[1], tr[0] - tl[0]))
    bot_deg = np.degrees(np.arctan2(br[1] - bl[1], br[0] - bl[0]))
    lft_deg = np.degrees(np.arctan2(bl[0] - tl[0], bl[1] - tl[1]))
    rgt_deg = np.degrees(np.arctan2(br[0] - tr[0], br[1] - tr[1]))
    print(f'上边倾斜 {top_deg:+.2f}° / 下边倾斜 {bot_deg:+.2f}° '
          f'(差 {abs(top_deg - bot_deg):.2f}° → 梯形，不是旋转矩形)')
    print(f'左边相对垂直 {lft_deg:+.2f}° / 右边相对垂直 {rgt_deg:+.2f}°')

    # ---- 为每个 margin 生成矩阵 ----
    mats = {}
    print('\n=== 外扩与矩阵 ===')
    for m in margins:
        q = offset_quad(raw, float(m))
        size = resolve_output_size(q, cfg.get('output_size', 'auto'))
        M, dst = build_matrix(q, size)
        mats[m] = {'quad': q, 'size': size, 'M': M, 'dst': dst}
        print(f'margin {m}px: 外扩后 {np.round(q, 1).tolist()}')
        print(f'          输出 {size[0]}×{size[1]}  '
              f'H=[[{M[0,0]:+.3f} {M[0,1]:+.3f} {M[0,2]:+.2f}] ...]')

    color_paths = sorted(glob.glob(os.path.join(in_dir, 'roi_color_*.png')))
    gray_paths = sorted(glob.glob(os.path.join(in_dir, 'roi_gray_*.png')))
    n = min(len(color_paths), len(gray_paths))
    if n == 0:
        raise SystemExit('找不到 ROI 图片，请先运行 quality_test.py')
    print(f'\n处理 {n} 帧（彩色 / Y 灰度 / R 通道共用同一 H）')

    primary = int(cfg.get('margin_px', margins[0]))
    frames = []
    for k in range(n):
        color = cv2.imread(color_paths[k], cv2.IMREAD_COLOR)
        gray = cv2.imread(gray_paths[k], cv2.IMREAD_GRAYSCALE)
        if color is None or gray is None:
            print(f'跳过损坏文件: {color_paths[k]}')
            continue

        rec = {'frame': k + 1}
        for m in margins:
            M = mats[m]['M']
            size = mats[m]['size']
            wc = cv2.warpPerspective(color, M, size, flags=interp,
                                     borderMode=cv2.BORDER_REPLICATE)
            wg = cv2.warpPerspective(gray, M, size, flags=interp,
                                     borderMode=cv2.BORDER_REPLICATE)
            vert = edge_verticality(wc)
            sm = stroke_margins(wc, wg)
            rec[f'm{m}'] = {'vert': vert, 'stroke': sm,
                            'lap_y': round(float(cv2.Laplacian(wg, cv2.CV_64F).var()), 1),
                            'mean_y': round(float(wg.mean()), 1)}
            if m == primary:
                cv2.imwrite(os.path.join(out_dir, f'{TAG}_warp_gray_f{k+1:02d}.png'), wg)
                cv2.imwrite(os.path.join(out_dir, f'{TAG}_warp_y_clahe_f{k+1:02d}.png'),
                            apply_clahe(wg))

        p = rec[f'm{primary}']
        tp = p['stroke'].get('to_panel') or {}
        print(f"f{k+1:02d} | 边缘垂直 L{p['vert']['left_deg']:+.2f}° "
              f"R{p['vert']['right_deg']:+.2f}° | 笔画 {p['stroke']['comps']:2d} 块 "
              f"| 到屏体边 T{tp.get('t')} B{tp.get('b')} "
              f"L{tp.get('l')} R{tp.get('r')} | LapY {p['lap_y']:7.1f}")
        frames.append(rec)

    # ---- 选最清晰一帧做七格对比 ----
    best = max(frames, key=lambda r: r[f'm{primary}']['lap_y'])
    k = best['frame'] - 1
    color = cv2.imread(color_paths[k], cv2.IMREAD_COLOR)
    gray = cv2.imread(gray_paths[k], cv2.IMREAD_GRAYSCALE)

    warps = {}
    for m in margins:
        M, size = mats[m]['M'], mats[m]['size']
        warps[m] = {
            'color': cv2.warpPerspective(color, M, size, flags=interp,
                                         borderMode=cv2.BORDER_REPLICATE),
            'gray': cv2.warpPerspective(gray, M, size, flags=interp,
                                        borderMode=cv2.BORDER_REPLICATE),
        }

    annotated = put_quad(color, raw, (0, 0, 255))
    for m in margins:                     # 同时把两版外扩轮廓画细一点示意
        if m == primary:
            continue
        pts = np.round(mats[m]['quad']).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(annotated, [pts], True, (0, 255, 255), 1, cv2.LINE_AA)

    prev_path = os.path.join(PROJECT_ROOT, cfg.get(
        'previous_version_color', 'tests/images/perspective/c_warp_color.png'))
    prev = cv2.imread(prev_path, cv2.IMREAD_COLOR)

    # 保存各版本原图（v2 前缀，不覆盖 v1）
    for m in margins:
        cv2.imwrite(os.path.join(out_dir, f'{TAG}_warp_color_m{m}.png'), warps[m]['color'])
        cv2.imwrite(os.path.join(out_dir, f'{TAG}_warp_y_m{m}.png'), warps[m]['gray'])
        cv2.imwrite(os.path.join(out_dir, f'{TAG}_warp_y_clahe_m{m}.png'),
                    apply_clahe(warps[m]['gray']))
        cv2.imwrite(os.path.join(out_dir, f'{TAG}_warp_r_clahe_m{m}.png'),
                    apply_clahe(warps[m]['color'][:, :, 2]))
    cv2.imwrite(os.path.join(out_dir, f'{TAG}_a_roi.png'), color)
    cv2.imwrite(os.path.join(out_dir, f'{TAG}_b_quad.png'), annotated)

    rows = [
        [('A original color ROI 280x112', color),
         ('B manual quad (red) + 8px outline (yellow)', annotated)],
        [(f'PREV v1 minAreaRect {prev.shape[1]}x{prev.shape[0]}' if prev is not None
          else 'PREV v1 missing', prev if prev is not None else np.zeros((50, 205, 3), np.uint8)),
         (f'NEW {margins[0]}px margin', warps[margins[0]]['color'])],
        [(f'NEW {margins[-1]}px margin', warps[margins[-1]]['color']),
         (f'{margins[0]}px Y + CLAHE', apply_clahe(warps[margins[0]]['gray']))],
        [(f'{margins[0]}px R + CLAHE', apply_clahe(warps[margins[0]]['color'][:, :, 2])),
         (f'{margins[-1]}px Y + CLAHE', apply_clahe(warps[margins[-1]]['gray']))],
    ]
    res_img = stroke_residual(warps[margins[0]]['gray'], 6)
    ov = warps[margins[0]]['color'].copy()
    st0 = best[f'm{primary}']['stroke']
    if st0.get('panel'):
        px, py, pw, ph = st0['panel']
        cv2.rectangle(ov, (px, py), (px + pw - 1, py + ph - 1), (0, 255, 0), 1)
    if st0.get('digit'):
        dx0, dy0, dx1, dy1 = st0['digit']
        cv2.rectangle(ov, (dx0, dy0), (dx1, dy1), (0, 0, 255), 1)
    rows.append([('DIAG stroke residual x6 (verify only)', res_img),
                 ('DIAG panel(green) / digit(red) bbox', ov)])

    shape = build_montage(rows, 3, os.path.join(out_dir, f'{TAG}_montage_compare_3x.png'),
                          title=f'Perspective v2 manual quad - frame {best["frame"]:02d} - 3x')
    print(f'\n七格对比图: {TAG}_montage_compare_3x.png {shape[1]}x{shape[0]}')

    # ---- 12 帧稳定性 ----
    rows12 = []
    for i in range(0, n, 4):
        rows12.append([(f'f{j+1:02d}',
                        cv2.imread(os.path.join(out_dir, f'{TAG}_warp_y_clahe_f{j+1:02d}.png'),
                                   cv2.IMREAD_GRAYSCALE))
                       for j in range(i, min(i + 4, n))])
    shape2 = build_montage(rows12, 3, os.path.join(out_dir, f'{TAG}_montage_12f_clahe_3x.png'),
                           title=f'12 frames warped Y+CLAHE ({primary}px, same H) - 3x')
    print(f'12 帧对比图: {TAG}_montage_12f_clahe_3x.png {shape2[1]}x{shape2[0]}')

    # ---- 汇总 ----
    def rng(key, sub):
        vals = [r[f'm{primary}'][key][sub] for r in frames]
        vals = [v for v in vals if not np.isnan(v)]
        return {'mean': round(float(np.mean(vals)), 2),
                'min': round(float(np.min(vals)), 2),
                'max': round(float(np.max(vals)), 2)} if vals else None

    prev_vert = edge_verticality(prev) if prev is not None else None
    summary = {
        'config': {'corners': raw.astype(int).tolist(), 'margins': margins,
                   'primary_margin': primary,
                   'output_size': {str(m): list(mats[m]['size']) for m in margins},
                   'H_primary': np.round(mats[primary]['M'], 6).tolist()},
        'source_trapezoid_deg': {'top': round(float(top_deg), 2),
                                 'bottom': round(float(bot_deg), 2),
                                 'left_vs_vertical': round(float(lft_deg), 2),
                                 'right_vs_vertical': round(float(rgt_deg), 2)},
        'prev_v1_edge_deg': prev_vert,
        'new_edge_deg': {'left': rng('vert', 'left_deg'),
                         'right': rng('vert', 'right_deg')},
        'stroke_to_panel_min_px': {k: min(r[f'm{primary}']['stroke']['to_panel'][k]
                                          for r in frames)
                                   for k in ('l', 'r', 't', 'b')},
        'stroke_to_panel_min_px_m8': ({k: min(r['m8']['stroke']['to_panel'][k]
                                             for r in frames)
                                       for k in ('l', 'r', 't', 'b')}
                                      if 8 in mats else None),
        'stroke_to_image_min_px': {k: min(r[f'm{primary}']['stroke']['to_image'][k]
                                          for r in frames)
                                   for k in ('l', 'r', 't', 'b')},
        'frames': frames,
    }
    with open(os.path.join(out_dir, f'{TAG}_metrics.json'), 'w') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print('\n=== 汇总 ===')
    if prev_vert:
        print(f"v1(minAreaRect) 屏体边缘: 左 {prev_vert['left_deg']:+.2f}° "
              f"右 {prev_vert['right_deg']:+.2f}°")
    print(f"v2({primary}px) 屏体边缘 12 帧均值: 左 {summary['new_edge_deg']['left']['mean']:+.2f}° "
          f"右 {summary['new_edge_deg']['right']['mean']:+.2f}°")
    print(f"笔画到屏体边最小距离 {primary}px: {summary['stroke_to_panel_min_px']}")
    print(f"笔画到画布边最小距离 {primary}px: {summary['stroke_to_image_min_px']}")
    if summary['stroke_to_panel_min_px_m8']:
        print(f"笔画到屏体边最小距离 8px: {summary['stroke_to_panel_min_px_m8']}")
    print(f'输出目录: {out_dir}')


if __name__ == '__main__':
    sys.exit(main())