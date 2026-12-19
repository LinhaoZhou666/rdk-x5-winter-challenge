#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sentence_splitter 离线单元测试（无网络、无模型、无音频）。

硬约束：
1. 拼接完整性：所有句子 + flush 剩余 == 原文（无空白文本）；
2. 数字保护：任何句子边界不落在 数字/小数点/单位 的中间。

运行：
    cd /home/sunrise/Chinese-Cooking-Assistant
    .venv_voice/bin/python tests/audio/test_splitter.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.voice.sentence_splitter import (  # noqa: E402
    SentenceSplitter,
    split_text,
    UNIT,
    NUM_CHARS,
)

_passed = 0
_failed = 0


def check(name: str, fn) -> None:
    global _passed, _failed
    try:
        fn()
        _passed += 1
        print(f"  PASS  {name}")
    except AssertionError as exc:
        _failed += 1
        print(f"  FAIL  {name}: {exc}")
    except Exception as exc:  # noqa: BLE001
        _failed += 1
        print(f"  ERROR {name}: {type(exc).__name__}: {exc}")


def assert_invariant(text: str, pieces, window=None):
    joined = "".join(pieces)
    assert joined == text, (
        f"拼接不一致！\n  原文: {text!r}\n  拼接: {joined!r}\n  片段: {pieces}"
        + (f"\n  窗口: {window}" if window else "")
    )


def assert_num_safe(pieces):
    for piece in pieces:
        s = piece.strip()
        # 句首/句尾不得是「半个数字串/半个单位」：句尾为数字且下一片段以单位开头等
        if s and s[-1] in NUM_CHARS:
            raise AssertionError(f"片段以数字结尾（疑似切断数字）：{s!r}")
        if s and s[0] in UNIT and pieces.index(piece) > 0:
            prev = pieces[pieces.index(piece) - 1].strip()
            if prev and prev[-1] in NUM_CHARS | UNIT:
                raise AssertionError(f"疑似把「数字+单位」切开：{prev!r} | {s!r}")


# ------------------------------------------------------------------ 用例
def test_simple_strong_punct():
    text = "好的。明白了。请稍等一下。"
    pieces = split_text(text)
    assert pieces == ["好的。", "明白了。", "请稍等一下。"], pieces
    assert_invariant(text, pieces)


def test_cn_decimal_protected():
    text = "目前已经加入了一百二十五点五克番茄，还需要继续加入七十四点五克。"
    pieces = split_text(text)
    assert_invariant(text, pieces)
    assert_num_safe(pieces)
    # 逗号处切（可见字符 17 < first_max 18）
    assert pieces[0].endswith("番茄，"), pieces[0]
    assert "七十四点五克" in pieces[1], pieces


def test_ascii_decimal_protected():
    text = "先往锅里加入125.5克番茄，再把火力调到中火。"
    pieces = split_text(text)
    assert_invariant(text, pieces)
    assert_num_safe(pieces)
    assert pieces[0].endswith("番茄，"), pieces


def test_comma_after_unit_is_safe_cut():
    """「125.5度，」在逗号后切：数字+单位完整保留在前句，属安全边界。"""
    text = "温度设定为125.5度，火力中等。"
    pieces = split_text(text)
    assert pieces == ["温度设定为125.5度，", "火力中等。"], pieces
    assert_invariant(text, pieces)
    assert_num_safe(pieces)


def test_force_cut_never_splits_number_unit():
    """无标点长文本含「一百二十五点五克」：强制切分不得切进数字/单位串。"""
    text = ("请现在往台面上的电子秤碗里慢慢加入一百二十五点五克面粉"
            "然后再加入五克细盐用筷子搅拌均匀之后盖上保鲜膜静置十分钟")
    pieces = split_text(text)
    assert_invariant(text, pieces)
    assert_num_safe(pieces)
    whole = [q for q in pieces if "一百二十五点五克" in q]
    assert whole, f"数量+单位被切断：{pieces}"


def test_no_punctuation_flush():
    text = "今天天气不错我们出去散步顺便买点菜"
    pieces = split_text(text)
    assert pieces == [text], pieces
    assert_invariant(text, pieces)


def test_long_no_punct_force_cut():
    text = ("请把炉灶火力调整到中火然后等待大约五分钟直到汤汁变得"
            "浓稠适中再加入少许盐调味即可出锅装盘慢慢享用")
    pieces = split_text(text)
    assert len(pieces) >= 2, pieces
    assert_invariant(text, pieces)
    assert_num_safe(pieces)
    # 第一段不超过 first_max 太多（允许硬上限兜底略超）
    assert len(pieces[0]) <= 24, f"第一段太长：{pieces[0]!r}"


def test_first_sentence_short_priority():
    text = "好的，我们现在开始准备食材，先把两个番茄洗干净。"
    pieces = split_text(text)
    assert_invariant(text, pieces)
    assert pieces[0].startswith("好的，"), pieces[0]
    # 第一段不该在「好的，」就切（太短），应到食材后的逗号
    assert len(pieces[0]) > 6, pieces[0]


def test_incremental_window_consistency():
    """任意 delta 窗口（1/2/3/5/7 字符）分句结果一致。"""
    text = "先把油倒进锅里烧热，然后放入三个鸡蛋快速翻炒，最后加入盐和葱花。"
    base = split_text(text)
    for w in (1, 3, 5, 7):
        sp = SentenceSplitter()
        out = []
        i = 0
        while i < len(text):
            out.extend(sp.feed(text[i:i + w]))
            i += w
        tail = sp.flush()
        if tail:
            out.append(tail)
        out = [s for s in out if s.strip()]
        assert out == base, f"窗口 {w} 结果不一致：{out} vs {base}"


def test_multi_sentence_in_one_delta():
    """一个 delta 里含多句 -> 一次 feed 全部产出。"""
    sp = SentenceSplitter()
    out = sp.feed("好的。现在洗菜。然后切番茄。")
    assert out == ["好的。", "现在洗菜。", "然后切番茄。"], out
    assert sp.flush() == ""


def test_real_cooking_script():
    """真实烹饪播报文本（第六阶段场景）：多句、含数量单位。"""
    text = ("好的，我们现在开始准备食材。"
            "请先准备两个番茄和三个鸡蛋，"
            "大约需要一百二十五点五克番茄。"
            "锅里倒少许油，油热后先炒鸡蛋，"
            "炒至八成熟盛出备用。")
    pieces = split_text(text)
    assert_invariant(text, pieces)
    assert_num_safe(pieces)
    assert len(pieces) >= 5, pieces
    print(f"        分句示例：{pieces}")


def test_reset():
    sp = SentenceSplitter()
    sp.feed("未完成的句子")
    sp.reset()
    assert sp.flush() == ""


def main() -> int:
    print("=== sentence_splitter 离线单元测试 ===")
    tests = [
        ("强标点基础分句", test_simple_strong_punct),
        ("中文小数保护", test_cn_decimal_protected),
        ("ASCII 小数保护", test_ascii_decimal_protected),
        ("单位后逗号安全切分", test_comma_after_unit_is_safe_cut),
        ("强制切分数字保护", test_force_cut_never_splits_number_unit),
        ("无标点 flush 完整", test_no_punctuation_flush),
        ("长文本强制切分", test_long_no_punct_force_cut),
        ("第一句短优先", test_first_sentence_short_priority),
        ("任意窗口一致性", test_incremental_window_consistency),
        ("单 delta 多句", test_multi_sentence_in_one_delta),
        ("真实烹饪文本", test_real_cooking_script),
        ("reset 清空", test_reset),
    ]
    for name, fn in tests:
        check(name, fn)
    print(f"\n结果：{_passed} 通过，{_failed} 失败，共 {_passed + _failed} 项")
    return 0 if _failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())