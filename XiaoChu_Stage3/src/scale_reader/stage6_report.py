#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================
scale_reader / stage6_report.py   （第六阶段修正：A–H 证据图）
================================================================

目的：把「方案 B 前后」的差异做成可复核的图，供人工判断，
      不参与识别判定，也不改变任何标定参数。

输出：
    tests/images/seven_segment/v2/montage_f01..12.png   A–H 八联图
    tests/images/seven_segment/v2/avg_residual_6x.png    12 帧平均残差(6x)

八个面板（全英文标注，避免中文乱码）：
    A 原始彩色 ROI
    B 透视校正灰度
    C 原背景模型残差（整行 60 分位）
    D 新背景模型残差（屏体掩膜内 60 分位）
    E 新二值化结果（D 方案 k31 th3）
    F 槽位分割
    G 七段采样框 + 实际数值
    H 最终候选与判定依据
"""
import os
import sys
import glob
import json

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from perspective_corrector import (          # noqa: E402
    load_perspective_cfg, offset_quad, resolve_output_size, build_matrix)
from binarizer import panel_inner, binarize  # noqa: E402
import seven_segment_reader as R             # noqa: E402

PROJECT_ROOT = R.PROJECT_ROOT
C_ON = (0, 220, 0)
C_OFF = (0, 0, 230)
C_UNK = (0, 200, 230)
C_BOX = (0, 255, 255)


def to_bgr(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img.copy()


def cellimg(img, label, W, H):
    """把一个面板缩放到统一格子内（保持比例、留黑边、左上角英文标题）。"""
    img = to_bgr(img)
    ih, iw = img.shape[:2]
    s = min(W / iw, (H - 34) / ih)
    nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
    out = np.full((H, W, 3), 26, np.uint8)
    itp = cv2.INTER_NEAREST if s >= 2 else cv2.INTER_CUBIC
    r = cv2.resize(img, (nw, nh), interpolation=itp)
    y = 34 + (H - 34 - nh) // 2
    x = (W - nw) // 2
    out[y:y + nh, x:x + nw] = r
    cv2.putText(out, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.52, C_BOX, 1, cv2.LINE_AA)
    return out


def res_color(res, vmax=40.0):
    """
    残差图：伪彩。残差=0 是背景（黑），越大越亮。
    固定上限 40 级，保证 12 帧之间颜色可直接比较，不随每帧最大值缩放。
    """
    v = np.clip(res * (255.0 / vmax), 0, 255).astype(np.uint8)
    return cv2.applyColorMap(v, cv2.COLORMAP_INFERNO)


def scale_nn(img, sc):
    return cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST)


def panel_slots(gray, frame, sc):
    """F：槽位分割（在灰度图上画槽框，标 idx）。"""
    out = scale_nn(to_bgr(gray), sc)
    for s in frame['slots']:
        x0, y0, x1, y1 = s['box']
        col = (0, 255, 0) if s['kind'] == 'digit' else (
            (0, 140, 255) if s['kind'] == 'symbol' else (90, 90, 90))
        cv2.rectangle(out, (x0 * sc, y0 * sc), (x1 * sc, y1 * sc), col, 1)
        tag = ('s%d' % s['idx']) if s['kind'] != 'symbol' else 'SYM'
        cv2.putText(out, tag, (x0 * sc + 1, y0 * sc - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
    return out


def panel_segments(gray, frame, sc):
    """G：七段采样框 + 每段实际均值（绿=on 红=off 黄=unk）。"""
    out = scale_nn(to_bgr(gray), sc)
    for s in frame['slots']:
        # 只有判为 digit 的槽才有 segments（symbol/empty 没有段结构）
        if s['kind'] != 'digit' or 'segments' not in s:
            continue
        for name in R.SEG_NAMES:
            seg = s['segments'][name]
            x0, y0, x1, y1 = seg['rect']
            st = s['state'][R.SEG_NAMES.index(name)]
            col = C_ON if st == '1' else (C_OFF if st == '0' else C_UNK)
            cv2.rectangle(out, (x0 * sc, y0 * sc), ((x1) * sc - 1, (y1) * sc - 1),
                          col, 1)
            cv2.putText(out, '%s%.0f' % (name, seg['mean']),
                        (x0 * sc, y0 * sc + 7), cv2.FONT_HERSHEY_SIMPLEX,
                        0.26, col, 1, cv2.LINE_AA)
    return out


def panel_result(frame, W, H):
    """H：文字板——每位状态、匹配结果、整帧结论。"""
    out = np.full((H, W, 3), 26, np.uint8)
    cv2.putText(out, 'H  decision', (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.52, C_BOX, 1, cv2.LINE_AA)
    y = 52
    for s in frame['slots']:
        if s['kind'] == 'empty':
            continue
        if s['kind'] == 'symbol':
            txt = 's%d SYMBOL h=%dpx (not a 7-seg digit)' % (
                s['idx'], s.get('height', 0))
            col = (0, 140, 255)
        else:
            m = s['match']
            txt = 's%d %s -> %s conf=%.2f %s' % (
                s['idx'], s['state'],
                str(m['digit']) if m['digit'] is not None else '-',
                m['conf'], m['reason'])
            col = C_ON if m['reason'] == 'ok' else C_OFF
        cv2.putText(out, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, col, 1, cv2.LINE_AA)
        y += 24
    y += 6
    seq = frame['sequence'] or '--'
    for line, col in [
            ('sequence: %s' % seq, (255, 255, 255)),
            ('status  : %s' % frame['status'],
             C_ON if frame['status'] == 'ok' else C_OFF),
            ('weight  : %s' % (('%.1f g' % frame['weight'])
                               if frame['weight'] is not None else 'refused'),
             (255, 255, 255)),
            ('reason  : %s' % (','.join(frame['reasons']) or '-'), (200, 200, 200))]:
        cv2.putText(out, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.44, col, 1, cv2.LINE_AA)
        y += 26
    return out


def montage(frame, res_old, res_new, binimg, wc, wg, sc=4):
    W, H = 700, 290
    gray3 = to_bgr(wg)
    panels = [
        cellimg(wc, 'A  raw ROI (color)', W, H),
        cellimg(gray3, 'B  warped Y 198x60', W, H),
        cellimg(res_color(res_old), 'C  residual OLD bg (whole row p60)', W, H),
        cellimg(res_color(res_new), 'D  residual NEW bg (panel-mask p60)', W, H),
        cellimg(cv2.cvtColor(binimg * 255, cv2.COLOR_GRAY2BGR),
                'E  binarized D (k31 th3)', W, H),
        cellimg(panel_slots(wg, frame, sc), 'F  slot segmentation', W, H),
        cellimg(panel_segments(wg, frame, sc), 'G  seg boxes + values', W, H),
        panel_result(frame, W, H),
    ]
    gap = 6
    rows = []
    for i in range(0, 8, 2):
        rows.append(np.hstack([panels[i], np.zeros((H, gap, 3), np.uint8),
                               panels[i + 1]]))
    out = rows[0]
    for r in rows[1:]:
        # 行间分隔条：必须是 (gap, 宽度, 3)，不是 (H, gap, 3)
        out = np.vstack([out, np.zeros((gap, out.shape[1], 3), np.uint8), r])
    return out


def avg_residual(colors, grays, M, size, interp, pct, out_path, sc=6):
    """
    12 帧平均残差图（放大 6 倍）。

    为什么要平均：单帧残差里笔画只有 8–15 级，噪声和 JPEG 伪影会盖住
    细段；12 帧是同一静态场景，平均后噪声按 1/sqrt(12) 衰减，
    能看清真实的笔画位置——这是判断「段框是否压对笔画」的唯一可靠依据。
    """
    acc = None
    for c, g in zip(colors, grays):
        wc, wg = R.warp_pair(c, g, M, size, interp)
        r, _ = R.row_residual(wg, pct)
        acc = r if acc is None else acc + r
    acc /= float(len(colors))
    img = res_color(acc)
    img = scale_nn(img, sc)
    # 叠加 5 行网格刻度，便于读坐标
    for y in range(0, acc.shape[0], 5):
        yy = y * sc
        cv2.line(img, (0, yy), (8, yy), (0, 255, 255), 1)
        cv2.putText(img, str(y), (10, yy + 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.32, (0, 255, 255), 1, cv2.LINE_AA)
    for x in range(0, acc.shape[1], 10):
        xx = x * sc
        cv2.line(img, (xx, 0), (xx, 8), (0, 255, 255), 1)
        cv2.putText(img, str(x), (xx, 34), cv2.FONT_HERSHEY_SIMPLEX,
                    0.30, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, img)
    return acc


def main():
    cfg, bcfg, mcfg = R.load_configs()
    M, size, interp = R.build_warper(cfg)
    in_dir = os.path.join(PROJECT_ROOT, cfg['input_dir'])
    out_dir = os.path.join(PROJECT_ROOT, cfg['output_dir'], 'v2')
    os.makedirs(out_dir, exist_ok=True)

    colors = [cv2.imread(p, cv2.IMREAD_COLOR) for p in
              sorted(glob.glob(os.path.join(in_dir, 'roi_color_*.png')))]
    grays = [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in
             sorted(glob.glob(os.path.join(in_dir, 'roi_gray_*.png')))]
    n = min(len(colors), len(grays), int(cfg['frames']))
    pct = float(cfg['background']['percentile'])
    bc = cfg['binarize']
    sc = int(cfg['draw_scale'])

    results = []
    for i in range(n):
        c, g = colors[i], grays[i]
        wc, wg = R.warp_pair(c, g, M, size, interp)
        r_old, _ = R.row_residual(wg, pct)
        r_new, _, _, _ = R.masked_row_residual(wg, wc, bcfg['panel'], pct)
        inner = panel_inner(wc, bcfg['panel'], 1)
        binimg = binarize(wg, inner, bc['method'],
                          {'k': bc['k'], 'th': bc['th']}, 1)
        binimg = binimg * (inner > 0).astype(np.uint8)

        fr = R.read_frame(c, g, M, size, interp, cfg, bcfg, mcfg)
        fr['frame'] = i + 1
        cv2.imwrite(os.path.join(out_dir, 'montage_f%02d.png' % (i + 1)),
                    montage(fr, r_old, r_new, binimg, wc, wg, sc))
        results.append({k: v for k, v in fr.items() if not k.startswith('_')})
        print('f%02d seq=%-5s %-9s %5.1fms  %s' % (
            i + 1, fr['sequence'] or '--', fr['status'], fr['ms'],
            ','.join(fr['reasons']) or ''))

    acc = avg_residual(colors, grays, M, size, interp, pct,
                       os.path.join(out_dir, 'avg_residual_6x.png'))
    with open(os.path.join(out_dir, 'results_v2.json'), 'w') as f:
        json.dump(dict(frames=results,
                       avg_residual=dict(shape=list(acc.shape),
                                         vmax=40.0)), f, indent=1)
    print('输出: %s' % out_dir)


if __name__ == '__main__':
    main()