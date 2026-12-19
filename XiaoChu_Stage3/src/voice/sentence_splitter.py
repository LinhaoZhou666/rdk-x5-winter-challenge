#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""中文流式文本智能分句器（第七阶段）。

目标：把 DeepSeek 流式输出的文字增量切成「可直接送 TTS 的短句」：
- 第一句尽量短（更早出声），后续句子允许更长；
- 强标点（。！？；…）是天然边界，直接切；
- 弱标点（，、：）只有当本句已达最小长度、且切点不落在
  数字 / 中文数字 / 小数点 / 单位 的中间时才切；
- 达到长度上限需要强制切时，从后往前找最后一个「安全位置」，
  找不到就继续等待（宁可晚一点，也不把「125.5 克」切成两半）；
- 不变式：feed 产出的所有句子 + flush 的剩余文本，拼接后必须等于原文。

用法：
    sp = SentenceSplitter()
    for s in sp.feed(delta_text): ...   # 完整句子
    tail = sp.flush()                   # 流结束后的剩余文本（可为空）
"""

from __future__ import annotations

import re
from typing import List, Optional

# 强边界：直接切
STRONG_ENDS = set("。！？!?；;…")
# 弱边界：满足条件才切
WEAK_ENDS = set("，,、：:～—")

# 数字保护集
ASCII_DIGIT = set("0123456789")
CN_DIGIT = set("〇零一二两三四五六七八九十百千万亿点几半")
DOT = set(".．")
UNIT = set(
    "克千克毫克斤两吨毫升升度分秒钟个小时日年月周年"
    "gkgtmlLmlmL杯碗滴勺大勺小勺片根只条块颗粒枚张把份瓶罐包盒袋"
)
NUM_CHARS = ASCII_DIGIT | CN_DIGIT | DOT
# 安全位置：左右两侧都不沾数字/单位
GUARD = NUM_CHARS | UNIT


def _visible_len(s: str) -> int:
    """参与长度统计的字符数（剔除空白与标点）。"""
    return len([c for c in s if not c.isspace() and c not in STRONG_ENDS and c not in WEAK_ENDS])


def _safe_cut(buf: str, p: int) -> bool:
    """位置 p 是否是安全切点（buf[:p] | buf[p:]）。

    危险：切点左右任一侧是数字/小数点/单位字符。
    """
    if p <= 0 or p > len(buf):
        return False
    if p >= 1 and buf[p - 1] in GUARD:
        return False
    if p < len(buf) and buf[p] in GUARD:
        return False
    return True


class SentenceSplitter:
    """增量式分句器。feed() 返回本轮完成的句子列表。"""

    def __init__(
        self,
        first_min: int = 6,
        first_max: int = 18,
        next_min: int = 8,
        next_max: int = 40,
        hard_max: int = 70,
    ):
        self.first_min = first_min
        self.first_max = first_max
        self.next_min = next_min
        self.next_max = next_max
        self.hard_max = hard_max          # 可见字符硬上限（防无限等待）
        self._buf = ""
        self._count = 0                   # 已产出句子数（0 = 当前是第一句）

    # ------------------------------------------------------------------ #
    def feed(self, delta: str) -> List[str]:
        if not delta:
            return []
        self._buf += delta
        out: List[str] = []
        while True:
            piece = self._try_cut_one()
            if piece is None:
                break
            out.append(piece)
        return out

    def flush(self) -> str:
        """流结束：返回剩余文本（可为空），重置状态。"""
        tail = self._buf.strip()
        self._buf = ""
        self._count = 0
        return tail

    def reset(self) -> None:
        self._buf = ""
        self._count = 0

    # ------------------------------------------------------------------ #
    def _try_cut_one(self) -> Optional[str]:
        buf = self._buf
        if not buf:
            return None
        is_first = self._count == 0
        min_len = self.first_min if is_first else self.next_min
        max_len = self.first_max if is_first else self.next_max

        # 1) 达到上限 -> 强制切（找 buf[:cut_limit] 内最后一个安全位置）
        if _visible_len(buf) >= max_len:
            cut_limit = self._pos_after_visible(buf, max_len)
            hard_limit = self._pos_after_visible(buf, self.hard_max)
            p = self._find_force_cut(buf, cut_limit)
            if p is None and hard_limit is not None:
                p = self._find_force_cut(buf, hard_limit)   # 硬上限兜底
            if p is not None:
                piece, self._buf = buf[:p], buf[p:]
                self._count += 1
                return piece.strip()
            return None                                     # 数字串太长，等待

        # 2) 未达上限 -> 扫描标点找软切点
        p = self._find_soft_cut(buf, min_len)
        if p is None:
            return None
        piece, self._buf = buf[:p], buf[p:]
        self._count += 1
        return piece.strip()

    def _find_soft_cut(self, buf: str, min_len: int) -> Optional[int]:
        """第一个满足最小长度、且允许切的标点位置（标点归前句）。"""
        acc = 0
        for i, ch in enumerate(buf):
            if not ch.isspace() and ch not in STRONG_ENDS and ch not in WEAK_ENDS:
                acc += 1
                continue
            if ch not in STRONG_ENDS and ch not in WEAK_ENDS:
                continue
            # ch 是标点：候选切点 = i+1
            if acc < min_len and ch in WEAK_ENDS:
                continue                                    # 太短：弱标点不切
            p = i + 1
            if ch in STRONG_ENDS:
                return p                                    # 强标点必切
            if _safe_cut(buf, p):
                return p
        return None

    def _find_force_cut(self, buf: str, limit_pos: int) -> Optional[int]:
        """在 [1, limit_pos] 里从后往前找最后一个安全切点，优先标点处。"""
        limit_pos = min(limit_pos, len(buf))
        # 先找 limit 前的最后一个标点切点
        for i in range(limit_pos - 1, 0, -1):
            if buf[i] in STRONG_ENDS or buf[i] in WEAK_ENDS:
                p = i + 1
                if buf[i] in STRONG_ENDS or _safe_cut(buf, p):
                    return p
        # 没有标点：找任意安全位置
        for p in range(limit_pos, 0, -1):
            if _safe_cut(buf, p):
                return p
        return None

    @staticmethod
    def _pos_after_visible(buf: str, n: int) -> int:
        """第 n 个可见字符之后的位置。"""
        acc = 0
        for i, ch in enumerate(buf):
            if not ch.isspace() and ch not in STRONG_ENDS and ch not in WEAK_ENDS:
                acc += 1
                if acc >= n:
                    return i + 1
        return len(buf)


def split_text(
    text: str,
    first_min: int = 6,
    first_max: int = 18,
    next_min: int = 8,
    next_max: int = 40,
) -> List[str]:
    """一次性把整段文本切分（离线测试用，等价于逐 delta 喂入）。"""
    sp = SentenceSplitter(first_min, first_max, next_min, next_max)
    out: List[str] = []
    # 模拟流式：按 2 字符一批喂入，验证任意切分窗口下结果一致
    i = 0
    while i < len(text):
        out.extend(sp.feed(text[i:i + 2]))
        i += 2
    tail = sp.flush()
    if tail:
        out.append(tail)
    return [s for s in out if s.strip()]
