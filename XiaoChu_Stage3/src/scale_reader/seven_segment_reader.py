#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================
scale_reader / seven_segment_reader.py   （第六阶段：七段数字识别）
================================================================

目标：把电子秤屏体图读成「数字序列 + 重量候选值」，
      识别不确定时明确输出 uncertain，绝不猜测、绝不自动补位。

输入（全部离线，不重新采集）：
    tests/images/quality/roi_color_01..12.png / roi_gray_01..12.png
    透视矩阵：config/perspective.yaml（人工四边形 + 4px 外扩，第四阶段）
    二值化参数：config/binarization.yaml 的 D 方案（第五阶段）
    本阶段参数：config/seven_segment.yaml
    计量约束：config/measurement.yaml（unit=g, decimal_places=1）

整条流水线：
    ROI → 透视校正(198×60) → 逐行鲁棒背景 → 残差图
        → 槽位定位（右对齐、位距 31.83px）
        → 每位 7 段采样 → 每位自适应阈值 → 七段编码匹配
        → 数字序列 → /10^decimal_places → 重量候选

为什么要「逐行」背景，而不是第五阶段的二维 medianBlur：
    屏体下沿 y48–53 有一条全宽亮度阶跃（B 通道 240→129）。
    二维中值窗口跨越该阶跃时，会把阶跃当成背景，
    导致下沿整片残差虚高 13 级以上，d 段永远判成「有笔画」。
    逐行 60 分位背景只看同一行的横向分布，纵向阶跃天然被消掉。

为什么要「每位自适应」阈值：
    四个数字位的亮度差很大：第 4 位（最左）右侧竖壁残差只有
    第 2 位同位置的 1/3（实测 6.4 vs 21.4）。用全局阈值必然把
    暗位整位判成「无笔画」。所以以该位 7 段的最大均值为基准。

运行：
    python3 src/scale_reader/seven_segment_reader.py            # 全部 12 帧
    python3 src/scale_reader/seven_segment_reader.py --dump     # 打印段数值
    python3 src/scale_reader/seven_segment_reader.py --frames 3 # 只跑前 3 帧
输出：
    tests/images/seven_segment/montage_f01..12.png   A–F 六联对比图(4x)
    tests/images/seven_segment/results.json          每帧完整明细
"""

import os
import sys
import json
import glob
import time
import argparse

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from perspective_corrector import (        # noqa: E402
    load_perspective_cfg, offset_quad, resolve_output_size, build_matrix)
from binarizer import odd, binarize, panel_inner   # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(HERE))

# 七段名称固定顺序：a 上, b 右上, c 右下, d 下, e 左下, f 左上, g 中
SEG_NAMES = ['a', 'b', 'c', 'd', 'e', 'f', 'g']

# 标准七段编码表（0–9）。集合里有的段 = 该数字点亮该段。
CODES = {
    0: set('abcdef'),
    1: set('bc'),
    2: set('abdeg'),
    3: set('abcdg'),
    4: set('bcfg'),
    5: set('acdfg'),
    6: set('acdefg'),
    7: set('abc'),
    8: set('abcdefg'),
    9: set('abcdfg'),
}


# ================================================================
# 配置与几何
# ================================================================
def load_configs():
    """读三份配置：本阶段参数、二值化参数、计量约束。"""
    cfg = yaml.safe_load(open(os.path.join(
        PROJECT_ROOT, 'config', 'seven_segment.yaml')))
    bcfg = yaml.safe_load(open(os.path.join(
        PROJECT_ROOT, 'config', 'binarization.yaml')))
    mcfg = yaml.safe_load(open(os.path.join(
        PROJECT_ROOT, cfg['measurement_config'])))
    return cfg, bcfg, mcfg


def build_warper(cfg):
    """
    复用第四阶段的人工标定：4 个角点按边法线外扩 margin_px，
    再用 getPerspectiveTransform 映射到矩形。整个项目只有这一处
    产生透视矩阵，后续所有阶段共用，保证坐标可复现。
    """
    pcfg = load_perspective_cfg(os.path.join(
        PROJECT_ROOT, cfg['perspective_config']))
    quad = offset_quad(pcfg['src_quad'], float(cfg['margin_px']))
    size = resolve_output_size(quad, pcfg.get('output_size', 'auto'))
    M, _ = build_matrix(quad, size)
    interp = {'cubic': cv2.INTER_CUBIC, 'linear': cv2.INTER_LINEAR}[cfg['interp']]
    return M, size, interp


def warp_pair(color, gray, M, size, interp):
    """彩色与灰度必须用同一个矩阵、同一个插值，否则通道会错位。"""
    wc = cv2.warpPerspective(color, M, size, flags=interp,
                             borderMode=cv2.BORDER_REPLICATE)
    wg = cv2.warpPerspective(gray, M, size, flags=interp,
                             borderMode=cv2.BORDER_REPLICATE)
    return wc, wg


def row_residual(gray, pct):
    """
    逐行鲁棒背景 + 残差。
        bg[y] = 第 y 行的 pct 分位灰度（数字笔画只占行内一小部分，
                所以中位/60 分位仍然是背景亮度）
        res   = bg[y] - gray[y, x]，负数截断为 0
    返回 float32，数值就是「比本行背景暗多少级」。
    """
    bg = np.percentile(gray, pct, axis=1).astype(np.int16)
    return np.clip(bg[:, None] - gray.astype(np.int16), 0, None).astype(np.float32), bg


def bg_mask(bgr, pcfg):
    """
    背景估计专用屏体掩膜（方案 B）。

    与 panel_inner 的唯一区别：bottom_cut_px 强制为 0。
    原因：panel_inner 的底切是为「二值化」服务的——屏体下沿有全宽
    亮度阶跃，留着会在二值图里产生一条假横线。但数字底横恰好落在
    y44–52，背景估计必须能看到这些行；否则这些行只能退回整行分位，
    两侧外壳又把 60 分位拉低，底横残差被压到 1–3 级而消失。
    掩膜本身仍是「蓝色背光」判据，所以外壳、托盘、按钮天然被排除。
    """
    p = dict(pcfg)
    p['bottom_cut_px'] = 0
    return panel_inner(bgr, p, 1)


def masked_row_residual(gray, bgr, pcfg, pct, min_px=40):
    """
    方案 B：逐行鲁棒背景，但只统计屏体内部像素。

    原实现 np.percentile(gray, pct, axis=1) 用的是整行 —— 包括屏体
    左右两侧的外壳和黑色边框。它们是深色，会把该行 60 分位整体拉低，
    于是背景偏低、同一行里笔画的残差被压缩。

    改法：每行只在掩膜内取分位；掩膜内像素不足 min_px 的行
    （屏体外，如 y0–6 / y53+）才退回整行分位，并记录 src 便于审计。

    返回 (res, bg, mask, src)
        res  : bg[y] - gray[y,x]，负数截断为 0
        src  : 1=掩膜内分位, 0=退回整行分位
    """
    m = bg_mask(bgr, pcfg)
    h = gray.shape[0]
    bg = np.zeros(h, np.float32)
    src = np.zeros(h, np.uint8)
    fallback = np.percentile(gray, pct, axis=1).astype(np.float32)
    for y in range(h):
        rm = m[y] > 0
        if int(rm.sum()) >= int(min_px):
            bg[y] = float(np.percentile(gray[y][rm], pct))
            src[y] = 1
        else:
            bg[y] = fallback[y]
    res = np.clip(bg[:, None] - gray.astype(np.int16), 0, None).astype(np.float32)
    return res, bg, m, src


def slot_cells(layout, img_w):
    """
    按「最右位中心 + 位距」向左铺槽位。

    为什么锚在右边：电子秤是右对齐显示。若锚在左边，
    换一个位数不同的重量（如 845.0 → 45.0）时，
    所有槽位会整体错位一格，全部读错。

    返回 [ {idx, cx, x0, x1}, ... ]，idx=0 是最右位。
    """
    cells = []
    hw = float(layout['slot_half_width'])
    pitch = float(layout['pitch'])
    anchor = float(layout['anchor_center_x'])
    for i in range(int(layout['max_slots'])):
        cx = anchor - i * pitch
        x0 = max(0, int(round(cx - hw)))
        x1 = min(img_w, int(round(cx + hw)))
        if x1 - x0 < 8:
            continue
        cells.append(dict(idx=i, cx=cx, x0=x0, x1=x1))
    return cells


# ================================================================
# 槽位 / 段 测量
# ================================================================
def slot_ink(res, cell, band, th=3.0, extra=0):
    """
    统计一个槽位内的「墨迹」：
        ink    : 残差 >= th 的像素个数，用于判断槽位是空位还是有内容
        bbox   : 墨迹的外接框 (y0, y1, x0, x1)，用于判断是数字还是符号
    空位（如两位数重量左边的空槽）ink 会是个位数。
    """
    by0, by1 = band
    # occupancy 检测可以比采样槽更宽：左端那个符号位并不是按位距对齐的
    # （实测符号中心 x54，格心 x46，偏右 8px），槽宽不够会整个漏掉。
    x0 = max(0, cell['x0'] - int(extra))
    x1 = min(res.shape[1], cell['x1'] + int(extra))
    sub = res[by0:by1, x0:x1]
    m = sub >= th
    n = int(m.sum())
    if n == 0:
        return 0, None
    ys, xs = np.nonzero(m)
    bbox = (int(ys.min()) + by0, int(ys.max()) + by0 + 1,
            int(xs.min()) + x0, int(xs.max()) + x0 + 1)
    return n, bbox


def segment_values(res, cell, band, segdefs):
    """
    在某位槽内按七段相对矩形采样。

    返回值每段包含：
        mean : 采样区内平均残差（= 比本行背景暗多少级），
               这是「笔画强度」的直接度量，也是最终判定依据
        p75  : 75 分位残差，用于观察段内是否只有半截笔画
        rect : 绝对像素坐标，供可视化画框

    为什么用均值而不是白色像素占比：
        笔画只有 3–6px 粗，二值化在弱段上极易漏检；
        残差均值保留了「弱但连续」的笔画信息（实测弱段 3–7 级）。
    """
    by0, by1 = band
    H = by1 - by0
    W = cell['x1'] - cell['x0']
    out = {}
    for name in SEG_NAMES:
        rx0, rx1, ry0, ry1 = segdefs[name]
        sx0 = cell['x0'] + int(round(rx0 * W))
        sx1 = cell['x0'] + int(round(rx1 * W))
        sy0 = by0 + int(round(ry0 * H))
        sy1 = by0 + int(round(ry1 * H))
        sx1 = max(sx1, sx0 + 1)
        sy1 = max(sy1, sy0 + 1)
        blk = res[sy0:sy1, sx0:sx1]
        out[name] = dict(mean=float(blk.mean()),
                         p75=float(np.percentile(blk, 75)),
                         rect=(sx0, sy0, sx1, sy1))
    return out


def classify_segments(vals, th, gap_cfg):
    """
    段判定：用「7 段数值自身的最大间隙」把亮/暗切开，而不是固定比例阈值。

    为什么必须这样：
        实测亮段强度随笔画厚度剧烈变化 —— 顶横 a 厚 8px、均值 14–17；
        中横 g 只有 5px、底横 d 只有 3px，均值只有 8–9。
        光学晕染（约 4px）会把细段摊平，峰值永远上不去。
        若用 0.5*max 的固定相对阈值，g/d 会被系统性判成 off，
        这不是笔画缺失，是「细段响应低」的测量偏差。

    最大间隙法的依据：
        同一数字内，亮段之间差异只有 1–2 级，亮/暗之间有明显断层 4–6 级。
        只有断层显著（gap/spread >= min_split_ratio）才切分；
        切不动说明 7 段亮度接近 —— 全亮（如 8）或全暗，不再硬分。

    返回 (states, mx, info)，info 里保留 spread/gap/ratio/split 便于审计。
    """
    names = SEG_NAMES
    v = np.array([vals[n]['mean'] for n in names], dtype=float)
    mx = float(v.max())
    spread = float(v.max() - v.min())
    states = {n: 'unk' for n in names}
    info = dict(spread=round(spread, 2), max=round(mx, 2),
                gap=0.0, ratio=0.0, split=None, mode='')

    if mx < float(th['abs_min_on']):
        info['mode'] = 'below_abs_min'
        return states, mx, info

    sv = np.sort(v)
    d = np.diff(sv)
    if sv.size == 0 or (d.size and spread < float(gap_cfg['min_spread'])):
        if sv[0] >= float(gap_cfg['all_on_min']):
            for n in names:
                states[n] = 'on'
            info['mode'] = 'flat_all_on'
        else:
            info['mode'] = 'flat_no_contrast'
        return states, mx, info

    k = int(np.argmax(d))
    g = float(d[k])
    ratio = g / max(spread, 1e-6)
    info.update(gap=round(g, 2), ratio=round(ratio, 3))

    if ratio < float(gap_cfg['min_split_ratio']):
        if sv[0] >= float(gap_cfg['all_on_min']):
            for n in names:
                states[n] = 'on'
            info['mode'] = 'no_split_all_on'
        else:
            info['mode'] = 'no_split_ambiguous'
        return states, mx, info

    split = 0.5 * (float(sv[k]) + float(sv[k + 1]))
    bm = float(gap_cfg['boundary_margin'])
    for i, n in enumerate(names):
        if v[i] > split + bm:
            states[n] = 'on'
        elif v[i] < split - bm:
            states[n] = 'off'
        else:
            states[n] = 'unk'
    info['mode'] = 'split'
    info['split'] = round(split, 2)
    return states, mx, info


def match_digit(states, mcfg):
    """
    拿 7 段状态去比对 0–9 编码表。

    判据：统计「矛盾段数」v
        on  但编码表里没有   → 矛盾（多出笔画）
        off 但编码表里有     → 矛盾（缺笔画）
        unk                   → 不计矛盾，但降低置信度

    v 最小的候选就是最佳匹配。关键规则：
        - 若有两个数字的 v 并列最小 → 判 ambiguous，不猜
        - 若 v > max_violations       → 判 no_match
        - 若 conf < min_confidence    → 判 low_conf
    三种情况一律返回 None，由上层输出 uncertain。
    """
    cands = []
    for d, code in CODES.items():
        v = 0
        u = 0
        for s in SEG_NAMES:
            st = states[s]
            if st == 'unk':
                u += 1
                continue
            has = s in code
            if st == 'on' and not has:
                v += 1
            elif st == 'off' and has:
                v += 1
        cands.append((d, v, u))
    cands.sort(key=lambda c: (c[1], c[2]))
    best_v = cands[0][1]
    tied = [c for c in cands if c[1] == best_v]
    brief = [dict(digit=c[0], violations=c[1], unknown=c[2]) for c in cands[:4]]

    if len(tied) > 1:
        return dict(digit=None, conf=0.0, reason='ambiguous', cands=brief)
    d, v, u = tied[0]
    conf = 1.0 - v / 7.0 - float(mcfg['unknown_penalty']) * u
    conf = float(max(0.0, min(1.0, conf)))
    if v > int(mcfg['max_violations']):
        return dict(digit=None, conf=conf, reason='no_match', cands=brief)
    if conf < float(mcfg['min_confidence']):
        return dict(digit=None, conf=conf, reason='low_conf', cands=brief)
    return dict(digit=d, conf=conf, reason='ok', cands=brief)


# ================================================================
# 单帧识别
# ================================================================
def read_frame(color, gray, M, size, interp, cfg, bcfg, mcfg):
    """
    一帧的完整识别。返回可直接 json 序列化的 dict。
    """
    t0 = time.perf_counter()
    wc, wg = warp_pair(color, gray, M, size, interp)

    bg_cfg = cfg['background']
    bg_pct = float(bg_cfg['percentile'])
    bg_mode = str(bg_cfg.get('mode', 'row_percentile'))
    if bg_mode == 'masked_row_percentile':
        # 方案 B：只在屏体掩膜内取逐行分位，外壳不参与
        res, bg, bgm, bgsrc = masked_row_residual(
            wg, wc, bcfg['panel'], bg_pct,
            int(bg_cfg.get('min_mask_px', 40)))
    else:
        res, bg = row_residual(wg, bg_pct)
        bgm, bgsrc = None, None

    # 第五阶段 D 方案二值图：只用于可视化与笔画覆盖率，不参与段判定
    inner = panel_inner(wc, bcfg['panel'], 1)
    bc = cfg['binarize']
    binimg = binarize(wg, inner, bc['method'], {'k': bc['k'], 'th': bc['th']}, 1)
    binimg = binimg * (inner > 0).astype(np.uint8)

    layout = cfg['layout']
    band = (int(layout['band_top']), int(layout['band_bottom']))
    band_h = band[1] - band[0]
    hmin = band_h * float(layout['digit_min_height_ratio'])

    slots = []
    for cell in slot_cells(layout, size[0]):
        ink, bbox = slot_ink(res, cell, band,
                             extra=int(layout.get('occupancy_extra_px', 0)))
        item = dict(idx=cell['idx'], cx=round(cell['cx'], 2),
                    box=[cell['x0'], band[0], cell['x1'], band[1]],
                    ink=ink, bbox=bbox, kind='empty')
        if ink >= int(layout['min_slot_ink']) and bbox is not None:
            h = bbox[1] - bbox[0]
            item['height'] = h
            # 几何判据：高度明显矮于数字 → 符号（如左端那个 14px 的簇）
            if h < hmin:
                item['kind'] = 'symbol'
                item['note'] = ('height %dpx < %.1fpx threshold -> not a '
                                'seven-segment digit' % (h, hmin))
            else:
                item['kind'] = 'digit'
                vals = segment_values(res, cell, band, cfg['segments'])
                states, mx, sinfo = classify_segments(
                    vals, cfg['seg_threshold'], cfg['seg_gap'])
                mt = match_digit(states, cfg['match'])
                item['segments'] = {
                    n: dict(mean=round(vals[n]['mean'], 2),
                            p75=round(vals[n]['p75'], 2),
                            state=states[n],
                            rect=vals[n]['rect'])
                    for n in SEG_NAMES}
                item['seg_max'] = round(mx, 2)
                item['seg_split'] = sinfo
                item['state'] = ''.join('1' if states[n] == 'on' else
                                        ('?' if states[n] == 'unk' else '0')
                                        for n in SEG_NAMES)
                item.update(match=mt)
        slots.append(item)

    # ---------- 组装数字序列（从右往左的 idx 反转为左→右） ----------
    digits = sorted([s for s in slots if s['kind'] == 'digit'],
                    key=lambda s: -s['idx'])
    symbols = [s for s in slots if s['kind'] == 'symbol']

    reasons = []
    seq = ''
    confs = []
    for s in digits:
        mt = s.get('match', {})
        if mt.get('digit') is None:
            reasons.append('slot%d_%s' % (s['idx'], mt.get('reason', 'unknown')))
        else:
            seq += str(mt['digit'])
            confs.append(mt['conf'])

    # 中间空槽 = 中间漏了一位（例如只认出 4 位中的 3 位）
    idxs = [s['idx'] for s in digits]
    if idxs:
        expect = list(range(min(idxs), max(idxs) + 1))
        missing = [i for i in expect if i not in idxs]
        if missing:
            reasons.append('missing_slot_%s' % ','.join(map(str, missing)))
    # 最左槽位（max_slots-1）出现数字 → 左边可能还有被屏体边缘截掉的位
    if digits and max(idxs) >= int(layout['max_slots']) - 1:
        reasons.append('possible_leading_digit_cut')
    if not digits:
        reasons.append('no_digit')

    # ---------- 重量候选 ----------
    dec = int(mcfg.get('decimal_places', 1))
    status = 'ok' if (not reasons and seq) else 'uncertain'
    if status == 'ok':
        weight = int(seq) / (10.0 ** dec)
        if weight < float(mcfg.get('min_weight_g', 0.0)):
            status = 'uncertain'
            reasons.append('weight_below_min')
    else:
        weight = None

    dt = (time.perf_counter() - t0) * 1000.0

    return dict(
        status=status,
        reasons=reasons,
        sequence=seq or None,
        unit=mcfg.get('unit', 'g'),
        decimal_places=dec,
        weight=weight,
        min_confidence=(round(min(confs), 3) if confs else None),
        slots=[{k: v for k, v in s.items() if k != 'segments'} for s in slots],
        segments={str(s['idx']): s.get('segments') for s in digits},
        symbols=[dict(idx=s['idx'], bbox=s['bbox'], height=s.get('height'))
                 for s in symbols],
        ms=round(dt, 2),
        _viz=dict(wc=wc, wg=wg, res=res, binimg=binimg, slots=slots),
    )


# ================================================================
# 可视化
# ================================================================
C_ON = (0, 220, 0)        # 绿：检测到笔画
C_OFF = (0, 0, 230)       # 红：没有笔画
C_UNK = (0, 210, 235)     # 黄：不确定
C_DIG = (0, 255, 0)       # 绿框：数字位
C_SYM = (0, 140, 255)     # 橙框：符号位
C_TXT = (255, 255, 255)


def to_bgr(img):
    return img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def cellimg(img, label, W, H):
    """把一个面板缩放到统一格子内（保持比例、留黑边、左上角英文标题）。"""
    img = to_bgr(img)
    ih, iw = img.shape[:2]
    s = min(W / iw, (H - 30) / ih)
    nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
    out = np.full((H, W, 3), 26, np.uint8)
    itp = cv2.INTER_NEAREST if s >= 2 else cv2.INTER_CUBIC
    r = cv2.resize(img, (nw, nh), interpolation=itp)
    y = 30 + (H - 30 - nh) // 2
    x = (W - nw) // 2
    out[y:y + nh, x:x + nw] = r
    cv2.putText(out, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def viz_slots(bin_bgr, frame, sc):
    """面板 D：每个候选数字/符号单独框出来。"""
    out = cv2.resize(bin_bgr, None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST)
    for s in frame['slots']:
        if s['kind'] == 'empty':
            continue
        x0, y0, x1, y1 = s['box']
        col = C_DIG if s['kind'] == 'digit' else C_SYM
        cv2.rectangle(out, (x0 * sc, y0 * sc), (x1 * sc, y1 * sc), col, 2)
        tag = ('d%d' % s['idx']) if s['kind'] == 'digit' else 'SYM'
        cv2.putText(out, tag, (x0 * sc + 2, y0 * sc - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        if s['kind'] == 'symbol':
            cv2.putText(out, '%dpx' % s.get('height', 0),
                        (x0 * sc + 2, (y1 + 1) * sc - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    return out


def viz_segments(bin_bgr, frame, sc):
    """面板 E：每位数字的 7 段采样区，绿=有笔画 红=无 黄=不确定。"""
    out = cv2.resize(bin_bgr, None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST)
    for s in frame['slots']:
        if s['kind'] != 'digit':
            continue
        segs = s.get('segments')
        if not segs:
            continue
        for name in SEG_NAMES:
            r = segs[name]['rect']
            col = {'on': C_ON, 'off': C_OFF, 'unk': C_UNK}[segs[name]['state']]
            cv2.rectangle(out, (r[0] * sc, r[1] * sc),
                          (r[2] * sc, r[3] * sc), col, 1)
            cv2.putText(out, name, (r[0] * sc + 1, r[1] * sc + 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, col, 1, cv2.LINE_AA)
        x0, y0, x1, y1 = s['box']
        cv2.putText(out, 'd%d %s' % (s['idx'], s['state']),
                    (x0 * sc + 2, (y1 * sc) + 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def viz_result(frame, W, H):
    """面板 F：最终结果文字板（全英文，避免中文字体缺失乱码）。"""
    out = np.full((H, W, 3), 18, np.uint8)
    lines = [
        ('SEQUENCE  %s' % (frame['sequence'] or '--'),
         (0, 255, 0) if frame['status'] == 'ok' else (0, 165, 255)),
        ('STATUS    %s' % frame['status'].upper(),
         (0, 255, 0) if frame['status'] == 'ok' else (0, 0, 230)),
        ('WEIGHT    %s' % ('%.1f %s' % (frame['weight'], frame['unit'])
                           if frame['weight'] is not None else 'n/a'),
         C_TXT),
        ('MIN CONF  %s' % ('%.2f' % frame['min_confidence']
                           if frame['min_confidence'] is not None else 'n/a'),
         C_TXT),
        ('REASON    %s' % (','.join(frame['reasons']) or '-'), C_TXT),
        ('TIME      %.2f ms' % frame['ms'], C_TXT),
    ]
    y = 40
    for txt, col in lines:
        cv2.putText(out, txt, (12, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, col, 1, cv2.LINE_AA)
        y += 30
    # 每位数字的段状态串
    y += 4
    for s in frame['slots']:
        if s['kind'] != 'digit':
            continue
        cv2.putText(out, 'd%d  %s  %s' % (s['idx'], s['state'],
                                          'digit=%s conf=%.2f (%s)' % (
                                              s['match']['digit'],
                                              s['match']['conf'],
                                              s['match']['reason'])),
                    (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_TXT, 1, cv2.LINE_AA)
        y += 24
        if y > H - 10:
            break
    return out


def build_montage(frame, size, sc):
    """A–F 六联图：2 列 × 3 行。"""
    W, H = 760, 300
    v = frame['_viz']
    bin_bgr = cv2.cvtColor(v['binimg'], cv2.COLOR_GRAY2BGR)
    panels = [
        cellimg(v['wc'], 'A  raw ROI (color)', W, H),
        cellimg(v['wg'], 'B  warped Y (198x60)', W, H),
        cellimg(bin_bgr, 'C  binarized D (k31 th3)', W, H),
        cellimg(viz_slots(bin_bgr, frame, sc), 'D  digit slots', W, H),
        cellimg(viz_segments(bin_bgr, frame, sc), 'E  7-seg sampling (G=on R=off Y=unk)', W, H),
        viz_result(frame, W, H),
    ]
    gap = 8
    rows = [np.hstack([panels[0], np.full((H, gap, 3), 0, np.uint8), panels[1]]),
            np.hstack([panels[2], np.full((H, gap, 3), 0, np.uint8), panels[3]]),
            np.hstack([panels[4], np.full((H, gap, 3), 0, np.uint8), panels[5]])]
    return np.vstack([rows[0], np.zeros((gap, rows[0].shape[1], 3), np.uint8),
                      rows[1], np.zeros((gap, rows[0].shape[1], 3), np.uint8),
                      rows[2]])


# ================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', type=int, default=0)
    ap.add_argument('--dump', action='store_true')
    ap.add_argument('--bg', choices=['row', 'masked'], default=None,
                    help='row=原整行分位  masked=方案B掩膜内分位')
    ap.add_argument('--band-bottom', type=int, default=None,
                    help='覆盖 layout.band_bottom（48/50/52/54 对照实验）')
    ap.add_argument('--out', default=None, help='输出目录（相对项目根或绝对路径）')
    ap.add_argument('--no-viz', action='store_true', help='不写对比图，只出数据')
    args = ap.parse_args()

    cfg, bcfg, mcfg = load_configs()
    # ---- 实验覆盖：只在命令行显式给出时生效，配置文件仍是唯一默认值 ----
    if args.bg:
        cfg['background']['mode'] = ('masked_row_percentile'
                                     if args.bg == 'masked' else 'row_percentile')
    if args.band_bottom:
        cfg['layout']['band_bottom'] = int(args.band_bottom)
    if args.out:
        cfg['output_dir'] = args.out
    M, size, interp = build_warper(cfg)

    in_dir = os.path.join(PROJECT_ROOT, cfg['input_dir'])
    out_dir = os.path.join(PROJECT_ROOT, cfg['output_dir'])
    os.makedirs(out_dir, exist_ok=True)

    colors = sorted(glob.glob(os.path.join(in_dir, 'roi_color_*.png')))
    grays = sorted(glob.glob(os.path.join(in_dir, 'roi_gray_*.png')))
    n = min(len(colors), len(grays), int(cfg['frames']))
    if args.frames:
        n = min(n, args.frames)
    print('输入 %d 帧，校正输出 %dx%d，位距 %.2fpx，锚点 x=%.1f'
          % (n, size[0], size[1], float(cfg['layout']['pitch']),
             float(cfg['layout']['anchor_center_x'])))

    results = []
    sc = int(cfg['draw_scale'])
    for i in range(n):
        color = cv2.imread(colors[i], cv2.IMREAD_COLOR)
        gray = cv2.imread(grays[i], cv2.IMREAD_GRAYSCALE)
        fr = read_frame(color, gray, M, size, interp, cfg, bcfg, mcfg)
        fr['frame'] = i + 1
        if not args.no_viz:
            mont = build_montage(fr, size, sc)
            cv2.imwrite(os.path.join(out_dir, 'montage_f%02d.png' % (i + 1)), mont)

        if args.dump:
            print('\n--- frame %02d ---' % (i + 1))
            for s in fr['_viz']['slots']:
                if s['kind'] == 'empty':
                    continue
                if s['kind'] == 'digit':
                    segs = s['segments']
                    print(' slot%d [%s] ink=%d h=%d state=%s seg=%s' % (
                        s['idx'], s['kind'], s['ink'], s.get('height', 0),
                        s['state'],
                        ' '.join('%s=%.1f' % (k, segs[k]['mean']) for k in SEG_NAMES)))
                    print('        split=%s' % (s.get('seg_split'),))
                    print('        match=%s conf=%.2f %s' % (
                        s['match']['digit'], s['match']['conf'], s['match']['reason']))
                else:
                    print(' slot%d [%s] ink=%d h=%d %s' % (
                        s['idx'], s['kind'], s['ink'], s.get('height', 0),
                        s.get('note', '')))

        clean = {k: v for k, v in fr.items() if not k.startswith('_')}
        results.append(clean)
        print('f%02d  seq=%-5s status=%-9s weight=%-8s conf=%-5s %5.2fms  %s'
              % (i + 1, fr['sequence'] or '--', fr['status'],
                 ('%.1f' % fr['weight']) if fr['weight'] is not None else '--',
                 ('%.2f' % fr['min_confidence']) if fr['min_confidence'] else '--',
                 fr['ms'], ','.join(fr['reasons']) or ''))

    # ---------- 一致性统计（不是准确率：没有人工真值标签） ----------
    ok = [r for r in results if r['status'] == 'ok']
    seqs = {}
    for r in ok:
        seqs[r['sequence']] = seqs.get(r['sequence'], 0) + 1
    seg_agree = {}
    for idx in sorted({s['idx'] for r in results for s in r['slots']
                       if s['kind'] == 'digit'}):
        per = []
        for r in results:
            for s in r['slots']:
                if s['kind'] == 'digit' and s['idx'] == idx:
                    per.append(s['state'])
        if per:
            vals = {}
            for p in per:
                vals[p] = vals.get(p, 0) + 1
            top = max(vals.values())
            seg_agree[str(idx)] = dict(frames=len(per), modal=top,
                                       ratio=round(top / len(per), 3),
                                       patterns=vals)

    summary = dict(
        frames=n,
        ok_frames=len(ok),
        uncertain_frames=n - len(ok),
        sequence_votes=seqs,
        per_slot_state_agreement=seg_agree,
        note=('consistency only; no ground-truth weight labels were used, '
              'so this must NOT be reported as accuracy'),
        timing_ms=dict(mean=round(float(np.mean([r['ms'] for r in results])), 2),
                       p95=round(float(np.percentile([r['ms'] for r in results], 95)), 2),
                       max=round(float(np.max([r['ms'] for r in results])), 2)),
    )
    with open(os.path.join(out_dir, 'results.json'), 'w') as f:
        json.dump(dict(summary=summary, frames=results), f, indent=1, ensure_ascii=False)

    print('\n=== 12 帧一致性（无真值标签，不能叫准确率）===')
    print('ok %d / %d, uncertain %d' % (len(ok), n, n - len(ok)))
    print('序列投票:', seqs if seqs else 'none')
    for k, v in seg_agree.items():
        print('  slot%s 段状态一致度 %d/%d = %.1f%%  %s'
              % (k, v['modal'], v['frames'], 100 * v['ratio'], v['patterns']))
    print('耗时 mean %.2fms p95 %.2fms max %.2fms'
          % (summary['timing_ms']['mean'], summary['timing_ms']['p95'],
             summary['timing_ms']['max']))
    print('输出:', out_dir)


if __name__ == '__main__':
    main()