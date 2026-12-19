#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================
scale_reader / binarizer.py    （第五阶段：笔画提取与二值化）
================================================================

目标：把透视校正后的电子秤屏体，转成「黑底白字」的二值图，
      为后续七段数码管识别做准备（本阶段不做 OCR / 分类）。

输入（不重新采集）：
    tests/images/quality/roi_color_01..12.png / roi_gray_01..12.png
    透视矩阵来自 config/perspective.yaml（人工四边形 + 4px 外扩）

六类方法：
    A  Otsu(Y)                    全局阈值，作为基线对照
    B  CLAHE + Otsu(Y)            先局部增强再全局阈值
    C  adaptiveThreshold(GAUSSIAN) 逐像素局部均值 - C
    D  medianBlur 估背景 - 原图    局部背景差分（最贴合本设备的物理模型）
    D2 MORPH_CLOSE 估背景 - 原图   滚动球近似
    E  BlackHat 形态学 + 阈值      闭运算 - 原图，等价于「比邻域暗的细节」
    F  R 通道 + 局部背景差分       蓝背光下红通道对暗笔画最敏感

为什么阈值只用 4–6（而不是常见的 20–40）：
    实测屏体亮底 Y≈246，数字笔画只比周围暗 6–19 级，
    其中左侧竖笔 13–19、右侧段 3–7；屏内平滑区噪声 p99=2。
    按常规阈值一个笔画都抓不到 —— 这是本阶段最重要的参数事实。

评测（不看白像素数量选型）：
    强参考 ref_hi = 残差 >= 8 的确定笔画；弱参考 ref_lo >= 3。
    cov_hi  强笔画覆盖率   —— 笔画主体是否完整
    cov_lo  弱笔画覆盖率   —— 最淡的右侧段是否被抓住
    leak    泄漏率         —— 白色像素中「离真实笔画 1px 以外」的占比
    comps / small          —— 连通域个数与碎点个数（判断粘连与噪声）
    再配合 ASCII 逐像素目视确认「断裂 / 粘连」。

运行：
    python3 src/scale_reader/binarizer.py
输出：
    tests/images/binarization/sweep/            各参数组合的单帧结果
    tests/images/binarization/montage_methods_compare.png   六类方法 1x vs 4x
    tests/images/binarization/montage_final_12f.png         最优两种 × 12 帧
    tests/images/binarization/metrics.json
"""

import os
import sys
import json
import glob
import time

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from perspective_corrector import (       # noqa: E402
    load_perspective_cfg, offset_quad, resolve_output_size, build_matrix,
    apply_clahe, build_montage)

PROJECT_ROOT = os.path.dirname(os.path.dirname(HERE))
DISPLAY_MULT = 4          # 拼图里所有格子统一显示为 4x，便于同尺寸比较


# ================================================================
# 基础工具
# ================================================================
def odd(n) -> int:
    """滤波窗口必须是奇数，否则 OpenCV 直接报错。"""
    n = int(round(n))
    return n if n % 2 == 1 else n + 1


def warp_pair(color, gray, M, size, interp):
    """彩色与灰度共用同一个 H（错开会导致通道错位，第四阶段已验证）。"""
    wc = cv2.warpPerspective(color, M, size, flags=interp,
                             borderMode=cv2.BORDER_REPLICATE)
    wg = cv2.warpPerspective(gray, M, size, flags=interp,
                             borderMode=cv2.BORDER_REPLICATE)
    return wc, wg


def upscale(img, factor, interp=cv2.INTER_CUBIC):
    if factor == 1:
        return img
    h, w = img.shape[:2]
    return cv2.resize(img, (w * factor, h * factor), interpolation=interp)


def panel_inner(bgr, pcfg, scale) -> np.ndarray:
    """
    屏体「可处理区域」掩膜（0/1）。

    三步排除干扰：
        1) 蓝色背光掩膜 → 只保留屏体本体，外壳、托盘、按钮天然被排除；
        2) 腐蚀 erode_px → 去掉屏体边缘 2px 过渡带（那里是渐晕，
           任何局部阈值都会在那里产生一圈假笔画）；
        3) 底边再切 bottom_cut_px → 实测 y51–53 有一条全宽亮度阶跃
           （屏体下沿到外壳），不切掉会得到一条横贯的白色实线。
    数字笔画最低到 y≈50，切 4px 后仍有安全余量，不会伤到笔画。
    """
    b = bgr[:, :, 0].astype(np.int16)
    g = bgr[:, :, 1].astype(np.int16)
    r = bgr[:, :, 2].astype(np.int16)
    m = ((b >= pcfg['b_min']) & ((b - r) >= pcfg['br_min'])
         & ((b - g) >= pcfg['bg_min'])).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return np.zeros_like(m)
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    panel = (lab == i).astype(np.uint8)

    er = int(round(pcfg['erode_px'] * scale))
    if er > 0:
        panel = cv2.erode(panel, np.ones((2 * er + 1, 2 * er + 1), np.uint8))

    ys, xs = np.nonzero(panel)
    if ys.size == 0:
        return np.zeros_like(m)
    ylo = int(ys.min()) + int(round(pcfg['top_cut_px'] * scale))
    yhi = int(ys.max()) - int(round(pcfg['bottom_cut_px'] * scale))
    xlo = int(xs.min()) + int(round(pcfg['side_cut_px'] * scale))
    xhi = int(xs.max()) - int(round(pcfg['side_cut_px'] * scale))

    out = np.zeros_like(panel)
    out[ylo:yhi + 1, xlo:xhi + 1] = panel[ylo:yhi + 1, xlo:xhi + 1]
    return out


def otsu_masked(img: np.ndarray, mask: np.ndarray) -> int:
    """
    只在掩膜内统计直方图求 Otsu 阈值。

    为什么不直接用 cv2.threshold(..., OTSU)：整幅 198×60 里屏体只占
    中间一块，四周是接近 30 的黑色外壳，直方图会被双峰化，
    Otsu 会把阈值推到 100 左右，结果把整个屏体判成「白」。
    掩膜内求值才是本设备该有的口径。
    """
    hist = cv2.calcHist([img], [0], mask, [256], [0, 256]).ravel()
    tot = hist.sum()
    if tot <= 0:
        return 128
    p = hist.astype(np.float64) / tot
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    denom[denom <= 1e-12] = 1e-12
    sigma = (mu_t * omega - mu) ** 2 / denom
    return int(np.argmax(sigma))


# ================================================================
# 六类二值化
# ================================================================
def binarize(ch: np.ndarray, inner: np.ndarray, method: str, p: dict,
             scale: float) -> np.ndarray:
    """
    ch     : 该方法的输入通道（Y 或 R）
    inner  : 屏体内部掩膜（与 ch 同尺寸）
    返回    : uint8 0/255，0=背景（黑），255=笔画（白）
    所有 k/block 参数按 scale 换算，阈值（灰度级）不换算。
    """
    K = lambda v: odd(v * scale)          # noqa: E731

    if method == 'A_otsu':
        th = otsu_masked(ch, inner)
        bw = (ch < th)

    elif method == 'B_clahe_otsu':
        eq = apply_clahe(ch, float(p.get('clip', 2.0)), int(p.get('tiles', 8)))
        th = otsu_masked(eq, inner)
        bw = (eq < th)

    elif method == 'C_adapt_gauss':
        # THRESH_BINARY_INV：比局部均值暗 C 的像素置 255 → 白笔画
        t = cv2.adaptiveThreshold(ch, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, K(p['block']),
                                  float(p['c']))
        bw = (t > 0)

    elif method == 'D_bgdiff_median':
        # 中值滤波去掉笔画（笔画宽 4–7px，窗口 15+ 一定被填平）→ 纯背景
        bg = cv2.medianBlur(ch, K(p['k']))
        bw = (cv2.subtract(bg, ch) > float(p['th']))

    elif method == 'D2_bgdiff_close':
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (K(p['k']), K(p['k'])))
        bg = cv2.morphologyEx(ch, cv2.MORPH_CLOSE, ker)
        bw = (cv2.subtract(bg, ch) > float(p['th']))

    elif method == 'E_blackhat':
        ker = cv2.getStructuringElement(cv2.MORPH_RECT, (K(p['k']), K(p['k'])))
        bh = cv2.morphologyEx(ch, cv2.MORPH_BLACKHAT, ker)
        bw = (bh > float(p['th']))

    elif method == 'F_r_bgdiff':
        bg = cv2.medianBlur(ch, K(p['k']))
        bw = (cv2.subtract(bg, ch) > float(p['th']))

    else:
        raise ValueError('unknown method: ' + method)

    bw = bw.astype(np.uint8) * (inner > 0).astype(np.uint8)
    return (bw * 255).astype(np.uint8)


def make_channel(bgr_s, gray_s, which):
    """
    取通道。传入的图必须【已经】按 scale 放大过 —— 这里不再放大，
    否则 4x 会被放大两次（踩过的坑：960×3168 与掩膜尺寸不符）。
    Y 用相机原始灰度通道，R 用彩色图第 3 分量。
    """
    return gray_s if which == 'Y' else bgr_s[:, :, 2]


# ================================================================
# 评测
# ================================================================
def stroke_ref(gray_s: np.ndarray, inner: np.ndarray, k: int):
    """
    参考笔画图：局部背景（中值）减原图。
    这不是「真值」，而是「所有可能笔画的超集」：
        ref_hi 用大残差（>=8）当作确定笔画；
        ref_lo 用小残差（>=3）当作可能存在笔画（含最淡的右侧段）。
    用它衡量各方法「抓到多少」「乱报多少」，比数白像素可靠得多。
    """
    bg = cv2.medianBlur(gray_s, odd(31 * (gray_s.shape[1] / 198.0)))
    d = cv2.subtract(bg, gray_s)
    d = d * (inner > 0)
    return d


def evaluate(bw: np.ndarray, d: np.ndarray, ev: dict) -> dict:
    w = bw > 0
    ref_lo = (d >= ev['ref_lo'])
    ref_hi = (d >= ev['ref_hi'])
    if ref_lo.sum() == 0:
        return dict(white=int(w.sum()), comps=0, small=0,
                    cov_hi=0.0, cov_lo=0.0, leak=0.0, largest=0)
    dil = cv2.dilate(ref_lo.astype(np.uint8),
                     np.ones((2 * int(ev['dilate_px']) + 1,) * 2, np.uint8)) > 0
    cov_hi = float((w & ref_hi).sum()) / max(1, int(ref_hi.sum()))
    cov_lo = float((w & ref_lo).sum()) / max(1, int(ref_lo.sum()))
    leak = float((w & ~dil).sum()) / max(1, int(w.sum()))

    n, lab, st, _ = cv2.connectedComponentsWithStats((w * 255).astype(np.uint8), 8)
    areas = [int(st[i, cv2.CC_STAT_AREA]) for i in range(1, n)]
    big = [a for a in areas if a >= int(ev['min_area'])]
    return dict(white=int(w.sum()), comps=len(big),
                small=len(areas) - len(big),
                cov_hi=round(cov_hi, 3), cov_lo=round(cov_lo, 3),
                leak=round(leak, 4),
                largest=int(max(areas)) if areas else 0)


def score_of(m: dict) -> float:
    """
    选型打分：强笔画覆盖最重要，其次弱笔画，再惩罚泄漏。
    刻意不给「白像素数量」任何权重（数量多 ≠ 笔画完整）。
    """
    return 0.45 * m['cov_hi'] + 0.25 * m['cov_lo'] + 0.30 * (1.0 - m['leak'])


def ascii_art(bw, x0, x1, y0, y1, step=2) -> str:
    """把二值结果打成字符画，用来目视检查断裂/粘连（2px 一格）。"""
    h, w = bw.shape[:2]
    x1, y1 = min(x1, w), min(y1, h)      # 防止 4x 时超出图像宽度（空切片告警）
    out = []
    for y in range(y0, y1, step):
        line = ''
        for x in range(x0, x1, step):
            blk = bw[y:y + step, x:x + step]
            r = float((blk > 0).mean()) if blk.size else 0.0
            line += '#' if r > 0.6 else ('+' if r > 0.25 else '.')
        out.append(line)
    return '\n'.join(out)


def display(bw_or_img) -> np.ndarray:
    """统一显示尺寸：1x 结果放大 4 倍（最近邻，保留像素边界）。"""
    h, w = bw_or_img.shape[:2]
    if (h, w) == (60 * DISPLAY_MULT, 198 * DISPLAY_MULT):
        return bw_or_img
    return cv2.resize(bw_or_img, (w * DISPLAY_MULT, h * DISPLAY_MULT),
                      interpolation=cv2.INTER_NEAREST)


def to_bgr(img):
    return img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


# ================================================================
def main():
    cfg_path = os.path.join(PROJECT_ROOT, 'config', 'binarization.yaml')
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    pcfg = yaml.safe_load(open(os.path.join(
        PROJECT_ROOT, cfg['perspective_config'])))
    src_quad = np.array([pcfg['corners']['top_left'], pcfg['corners']['top_right'],
                         pcfg['corners']['bottom_right'], pcfg['corners']['bottom_left']],
                        dtype=np.float32)
    quad = offset_quad(src_quad, float(cfg['margin_px']))
    size = resolve_output_size(quad, pcfg.get('output_size', 'auto'))
    M, _ = build_matrix(quad, size)
    interp = {'cubic': cv2.INTER_CUBIC, 'linear': cv2.INTER_LINEAR}[cfg['interp']]

    in_dir = os.path.join(PROJECT_ROOT, cfg['input_dir'])
    out_dir = os.path.join(PROJECT_ROOT, cfg['output_dir'])
    sweep_dir = os.path.join(out_dir, 'sweep')
    os.makedirs(sweep_dir, exist_ok=True)

    colors = sorted(glob.glob(os.path.join(in_dir, 'roi_color_*.png')))
    grays = sorted(glob.glob(os.path.join(in_dir, 'roi_gray_*.png')))
    n = min(len(colors), len(grays), int(cfg.get('frames', 12)))
    print(f'输入 {n} 帧，校正输出 {size[0]}×{size[1]}，margin {cfg["margin_px"]}px')

    # ---------- 准备第一帧（多尺度） ----------
    c0 = cv2.imread(colors[0], cv2.IMREAD_COLOR)
    g0 = cv2.imread(grays[0], cv2.IMREAD_GRAYSCALE)
    wc, wg = warp_pair(c0, g0, M, size, interp)

    scales = [int(s) for s in cfg['upscale']]
    prepared = {}
    for s in scales:
        cs = upscale(wc, s, interp)
        gs = upscale(wg, s, interp)
        inner = panel_inner(cs, cfg['panel'], s)
        d = stroke_ref(gs, inner, 31)
        prepared[s] = dict(color=cs, gray=gs, inner=inner, ref=d)

    ev = cfg['eval']

    # ---------- 扫描全部参数组合 ----------
    results, timings = [], {}
    print('\n=== 参数扫描（帧 01）===')
    print('method                scale  params            white  comps small  cov_hi cov_lo  leak  score   ms')
    for method, mconf in cfg['methods'].items():
        for p in (mconf.get('params') or [{}]):
            for s in scales:
                prep = prepared[s]
                ch = make_channel(prep['color'], prep['gray'], mconf['channel'])
                t0 = time.perf_counter()
                bw = binarize(ch, prep['inner'], method, p, s)
                dt = (time.perf_counter() - t0) * 1000.0
                for _ in range(5):        # 预热再取均值
                    binarize(ch, prep['inner'], method, p, s)
                tt = []
                for _ in range(20):
                    t1 = time.perf_counter()
                    binarize(ch, prep['inner'], method, p, s)
                    tt.append((time.perf_counter() - t1) * 1000.0)
                dt = float(np.mean(tt))

                m = evaluate(bw, prep['ref'], ev)
                sc = score_of(m)
                tag = f'{method}_{"_".join(f"{k}{v}" for k, v in p.items()) or "def"}_{s}x'
                cv2.imwrite(os.path.join(sweep_dir, tag + '.png'), bw)
                results.append(dict(method=method, params=p, scale=s, tag=tag,
                                    ms=round(dt, 3), score=round(sc, 3), **m))
                print(f'{method:20s} {s}x    {str(p):18s} {m["white"]:5d} {m["comps"]:5d} '
                      f'{m["small"]:5d}  {m["cov_hi"]:.3f}  {m["cov_lo"]:.3f} '
                      f'{m["leak"]:.4f}  {sc:.3f} {dt:6.2f}')

    # ---------- 每类方法选最优参数（1x / 4x 各一个） ----------
    best = {}
    for method in cfg['methods']:
        for s in scales:
            pool = [r for r in results if r['method'] == method and r['scale'] == s]
            if pool:
                best[(method, s)] = max(pool, key=lambda r: r['score'])

    print('\n=== 各方法最优参数 ===')
    for (method, s), r in best.items():
        print(f'{method:20s} {s}x  {str(r["params"]):18s} score={r["score"]:.3f} '
              f'cov_hi={r["cov_hi"]:.3f} cov_lo={r["cov_lo"]:.3f} '
              f'leak={r["leak"]:.4f} comps={r["comps"]} small={r["small"]} '
              f'ms={r["ms"]:.2f}')

    # ---------- 六类方法对比拼图 ----------
    prep1 = prepared[1]
    # 背景差分可视化（放大 8 倍便于观察）
    vis_diff = np.clip(prep1['ref'].astype(np.int16) * 8, 0, 255).astype(np.uint8)
    rows = [[('A color ROI (warped)', to_bgr(prep1['color'])),
             ('B Y gray', to_bgr(prep1['gray'])),
             ('C Y + CLAHE', to_bgr(apply_clahe(prep1['gray'], 2.0, 8))),
             ('D stroke residual x8', to_bgr(vis_diff))]]
    for method in cfg['methods']:
        cells = []
        for s in scales:
            r = best.get((method, s))
            if r is None:
                continue
            img = cv2.imread(os.path.join(sweep_dir, r['tag'] + '.png'),
                             cv2.IMREAD_GRAYSCALE)
            cells.append((f'{method} {s}x {r["params"]}: '
                          f'cov{r["cov_hi"]:.2f}/leak{r["leak"]:.3f}', img))
        rows.append(cells)

    p1 = os.path.join(out_dir, 'montage_methods_compare.png')
    shape = build_montage(rows, 1, p1,
                          title='Stage5 binarization - frame 01 - 1x vs 4x (all cells shown at 4x)')
    print(f'\n方法对比图: {p1} {shape[1]}x{shape[0]}')

    # ---------- 选最优两种方法 ----------
    # 只在不同「方法族」之间比较，避免同一族两个参数占满名额
    fam_best = {}
    for (method, s), r in best.items():
        if method not in fam_best or r['score'] > fam_best[method]['score']:
            fam_best[method] = r
    ranked = sorted(fam_best.values(), key=lambda r: r['score'], reverse=True)
    top2 = ranked[:2]
    print('\n=== 候选两种方法 ===')
    for r in top2:
        print(f'  {r["method"]} {r["scale"]}x {r["params"]} score={r["score"]:.3f} '
              f'cov_hi={r["cov_hi"]:.3f} cov_lo={r["cov_lo"]:.3f} '
              f'leak={r["leak"]:.4f} comps={r["comps"]} small={r["small"]}')

    # ---------- 最优两种 × 12 帧 ----------
    stab = {}
    rows12 = []
    for r in top2:
        method, p, s = r['method'], r['params'], r['scale']
        ious, times, cells = [], [], []
        prev = None
        for k in range(n):
            ck = cv2.imread(colors[k], cv2.IMREAD_COLOR)
            gk = cv2.imread(grays[k], cv2.IMREAD_GRAYSCALE)
            wck, wgk = warp_pair(ck, gk, M, size, interp)
            cs = upscale(wck, s, interp)
            gs = upscale(wgk, s, interp)
            inner = panel_inner(cs, cfg['panel'], s)
            ch = make_channel(cs, gs, cfg['methods'][method]['channel'])

            t1 = time.perf_counter()
            bw = binarize(ch, inner, method, p, s)
            times.append((time.perf_counter() - t1) * 1000.0)

            if prev is not None:
                a, b = bw > 0, prev > 0
                u = (a | b).sum()
                ious.append(float((a & b).sum()) / max(1, int(u)))
            prev = bw

            out = os.path.join(out_dir, f'{method}_{s}x_f{k+1:02d}.png')
            cv2.imwrite(out, bw)
            cells.append((f'f{k+1:02d}', bw))
        # 每方法 2 行 × 6 列
        for i in range(0, n, 6):
            rows12.append([(f'{method} {s}x ' + lb if j == 0 else lb, im)
                           for j, (lb, im) in enumerate(cells[i:i + 6])])
        stab[method] = dict(scale=s, params=p,
                            ms_mean=round(float(np.mean(times)), 2),
                            ms_p95=round(float(np.percentile(times, 95)), 2),
                            iou_mean=round(float(np.mean(ious)), 4) if ious else None,
                            iou_min=round(float(np.min(ious)), 4) if ious else None)

    p12 = os.path.join(out_dir, 'montage_final_12f.png')
    shape12 = build_montage(rows12, 1, p12,
                            title='Stage5 selected methods - 12 frames (static display, same H)')
    print(f'12 帧对比图: {p12} {shape12[1]}x{shape12[0]}')

    # ---------- 目视字符画（供人工核对断裂/粘连） ----------
    print('\n=== 字符画（# 笔画 / + 边缘 / . 空）帧01，区域 x40–200 y18–52 ===')
    for r in top2:
        bw = cv2.imread(os.path.join(out_dir, f'{r["method"]}_{r["scale"]}x_f01.png'),
                        cv2.IMREAD_GRAYSCALE)
        step = 2 if r['scale'] == 1 else 8
        print(f'\n--- {r["method"]} {r["scale"]}x {r["params"]} ---')
        print(ascii_art(bw, 40 * r['scale'], 200 * r['scale'],
                        18 * r['scale'], 52 * r['scale'], step))

    # ---------- 落盘 ----------
    summary = dict(
        config=dict(size=list(size), margin_px=cfg['margin_px'],
                    upscale=scales, panel=cfg['panel']),
        best_per_method=[r for r in best.values()],
        top2=[dict(method=r['method'], scale=r['scale'], params=r['params'],
                   score=r['score'], **{k: r[k] for k in
                                        ('white', 'comps', 'small', 'cov_hi',
                                         'cov_lo', 'leak', 'largest', 'ms')})
              for r in top2],
        stability=stab,
        all_runs=results)
    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f'\n指标: {os.path.join(out_dir, "metrics.json")}')


if __name__ == '__main__':
    main()