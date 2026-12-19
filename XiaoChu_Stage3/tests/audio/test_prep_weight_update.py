#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第九阶段回归：重量句食材名清洗与备菜途中主料改重。

锁定两个真实故障：
1. "其实猪里脊是三百五十克" 曾被解析成食材「其实猪里脊是」，重量挂起；
2. 备菜途中改主料重量曾不触发重算，后续调料仍按旧重量播报。

本测试不联网、不开麦克风、不启动摄像头、不调用付费 API。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "voice"))

from cooking_session import CookingSession  # noqa: E402
from prep_planner import COMPLETED, PENDING  # noqa: E402


def say(session: CookingSession, text: str):
    """模拟一轮真实交互：先解析事实，再走备菜流程。"""
    session.ingest(text)
    out = session.handle_prep_turn(text)
    session.end_turn()
    return out


def session_with_dish(weight: str = "我有三百克猪里脊") -> CookingSession:
    s = CookingSession()
    say(s, "我想做鱼香肉丝")
    say(s, weight)
    say(s, "有胡萝卜、木耳和冬笋")   # 可选辅料默认不加入，需先确认
    return s


class TestWeightParsing(unittest.TestCase):
    def test_reverse_named_weight_commits(self):
        s = CookingSession()
        say(s, "我想做鱼香肉丝")
        s.ingest("其实猪里脊是三百五十克")
        self.assertEqual(s.pending_candidates, [])
        self.assertEqual(list(s.ingredient_weights), ["猪里脊"])
        self.assertEqual(s.ingredient_weights["猪里脊"]["grams"], 350.0)

    def test_forward_named_weight_commits(self):
        s = CookingSession()
        say(s, "我想做鱼香肉丝")
        s.ingest("猪里脊改到350克")
        self.assertEqual(s.ingredient_weights["猪里脊"]["grams"], 350.0)

    def test_no_phrase_fragment_as_ingredient(self):
        s = CookingSession()
        s.ingest("其实猪里脊是三百五十克")
        names = list(s.ingredient_weights) + [c["name"] for c in s.pending_candidates]
        self.assertNotIn("其实猪里脊是", names)
        self.assertFalse(any("其实" in n or n.endswith("是") for n in names))


class TestMidPrepCorrection(unittest.TestCase):
    def test_pending_task_replanned(self):
        s = session_with_dish()
        say(s, "开始备菜吧")
        say(s, "好了")  # 完成主料称重，进入辅料
        cur = s.prep.current()
        self.assertEqual(cur.ingredient, "水发黑木耳")
        old = cur.target_amount

        reply = say(s, "其实猪里脊是三百五十克")
        self.assertIn("350", reply)
        self.assertEqual(s.ingredient_weights["猪里脊"]["grams"], 350.0)
        cur = s.prep.current()
        self.assertEqual(cur.status, PENDING)
        self.assertGreater(cur.target_amount, old)  # 300g→350g 应放大

        marinade = {t.ingredient: t for t in s.prep.tasks
                    if t.recipe_stage == "marinade" and t.status == PENDING}
        self.assertEqual(marinade["料酒"].target_amount, 14.0)
        sauce = {t.ingredient: t for t in s.prep.tasks
                 if t.recipe_stage == "sauce" and t.status == PENDING}
        self.assertEqual(sauce["白糖"].target_amount, 28.0)

    def test_correction_does_not_complete_current_side(self):
        s = session_with_dish()
        say(s, "开始备菜吧")
        say(s, "好了")
        cur = s.prep.current()
        say(s, "其实猪里脊是三百五十克")
        self.assertIs(s.prep.current(), cur)
        self.assertEqual(cur.status, PENDING)
        self.assertIsNone(cur.actual_amount)

    def test_completed_main_weight_preserved(self):
        s = session_with_dish()
        say(s, "开始备菜吧")
        main = next(t for t in s.prep.tasks if t.kind == "weigh")
        before = main.actual_amount
        self.assertEqual(before, 300.0)
        say(s, "其实猪里脊是三百五十克")
        self.assertEqual(main.status, COMPLETED)
        self.assertEqual(main.actual_amount, 300.0)  # 已称过的实际值不覆盖

    def test_unnamed_reading_still_completes_current(self):
        """不提食材名的重量句，应完成当前正在称量的那一项。

        第九阶段加入「泡发」独立任务后，胡萝卜之后紧跟泡发组，
        本用例先走完泡发，再验证无名重量句落在真正的称量任务上。
        """
        s = session_with_dish()
        say(s, "开始备菜吧")
        say(s, "好了")                       # 完成胡萝卜
        soak = s.prep.current()
        self.assertEqual(soak.kind, "soak")  # 泡发在称重之前
        self.assertEqual(soak.target_amount, 0.0)
        say(s, "好了")                       # 完成泡发
        cur = s.prep.current()
        self.assertNotEqual(cur.kind, "soak")
        target = cur.target_amount
        self.assertGreater(target, 0.0)
        say(s, f"{target:g}克")
        self.assertEqual(cur.status, COMPLETED)
        self.assertEqual(cur.actual_amount, target)


if __name__ == "__main__":
    unittest.main(verbosity=2)