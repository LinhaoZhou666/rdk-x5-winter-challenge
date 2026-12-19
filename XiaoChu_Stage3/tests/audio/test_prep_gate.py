#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第九阶段第三次修订验收测试：开火闸门、检查清单与流程控制权。

全部通过 CookingSession 的真实入口驱动，不直接调用内部 Planner 造假完成。
不联网、不启动麦克风/摄像头、不调用付费 API。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "voice"))

from cooking_session import CookingSession, Stage  # noqa: E402
from prep_checklist import PreparationChecklist  # noqa: E402


def say(s: CookingSession, text: str):
    s.ingest(text)
    out = s.handle_prep_turn(text)
    s.end_turn()
    return out


def start(s: CookingSession, *facts: str) -> str:
    for f in facts:
        s.ingest(f)
        s.end_turn()
    s.ingest("开始备菜吧")
    s.end_turn()
    out = say(s, "开始备菜吧")
    assert s.prep is not None
    return out


def finish_all(s: CookingSession, max_turns: int = 40) -> str:
    """反复确认「好了」，直到备菜结束（或不再推进）。"""
    last = ""
    for _ in range(max_turns):
        if s.prep is None:
            break
        before = len([t for t in s.prep.tasks if t.status == "completed"])
        last = say(s, "好了") or ""
        after = len([t for t in s.prep.tasks if t.status == "completed"])
        if s.prep.finished and after == before:
            break
        if before == after:
            # 卡在腌制计时上时，把开始时间往前拨，模拟时间流逝
            timer = getattr(s.prep, "marinade_timer", None)
            if timer is not None and timer.status == "running" and not timer.completed:
                timer.start_time -= (timer.duration_seconds + 1)
    return last


class TestCookingGate(unittest.TestCase):
    """开火闸门与检查清单。"""

    def test_01_cooking_request_is_authorization_not_gate(self):
        s = CookingSession()
        start(s, "我今天想吃鱼香肉丝，有胡萝卜和木耳")
        s.ingest("开始炒吧")
        s.end_turn()
        # v10：明确说开始炒就是授权，不再被备菜清单拦住
        self.assertTrue(s.cooking_authorized)
        self.assertEqual(s.current_stage, Stage.COOKING)

    def test_02_preview_does_not_advance(self):
        s = CookingSession()
        start(s, "我今天想吃鱼香肉丝，有胡萝卜和木耳")
        tid = s.prep.current().task_id
        out = say(s, "然后呢")
        self.assertIn("现在还是这一组", out)
        self.assertEqual(s.prep.current().task_id, tid)
        self.assertEqual(s.prep.current().status, "pending")

    def test_03_explicit_fire_mid_marinade_allowed(self):
        s = CookingSession()
        start(s, "我今天想吃鱼香肉丝，有胡萝卜和木耳", "我有250克猪里脊")
        # 腌制还没完成，但用户明确要求开火：尊重用户，不拿清单拦人
        s.ingest("直接开火")
        s.end_turn()
        self.assertTrue(s.cooking_authorized)
        self.assertEqual(s.current_stage, Stage.COOKING)

    def test_04_skip_required_seasoning_refused(self):
        s = CookingSession()
        start(s, "我今天想吃鱼香肉丝，有胡萝卜和木耳", "我有250克猪里脊")
        # 找到第一条必需调料任务并把它设为当前
        for _ in range(30):
            cur = s.prep.current()
            if cur is not None and cur.kind == "season":
                break
            say(s, "好了")
        cur = s.prep.current()
        self.assertIsNotNone(cur)
        out = say(s, "这个跳过吧")
        self.assertIn("不能跳过", out)
        self.assertEqual(s.prep.current().status, "pending")

    def test_05_repeated_next_never_advances(self):
        s = CookingSession()
        start(s, "我今天想吃鱼香肉丝，有胡萝卜和木耳")
        tid = s.prep.current().task_id
        for text in ("再往后", "之后呢", "接下来呢", "然后呢"):
            out = say(s, text)
            self.assertIn("现在还是这一组", out)
        self.assertEqual(s.prep.current().task_id, tid)
        self.assertEqual(s.prep.current().status, "pending")

    def test_06_deleted_seasoning_task_is_detected(self):
        s = CookingSession()
        start(s, "我今天想吃土豆炖牛肉，有土豆和胡萝卜")
        # 人为删掉一条必需调料任务，模拟任务列表本身不完整
        victim = next(t for t in s.prep.tasks if t.ingredient == "生抽")
        s.prep.tasks.remove(victim)
        s.prep.task_map.pop(victim.task_id, None)
        gaps = [g["ingredient"] for g in
                list(s.prep.checklists().values())[0].gaps]
        self.assertIn("生抽", gaps)
        self.assertFalse(s.prep.can_start_cooking())

    def test_07_no_onion_when_disliked(self):
        s = CookingSession()
        start(s, "我今天想吃土豆炖牛肉，有土豆和胡萝卜，我不喜欢洋葱")
        names = {t.ingredient for t in s.prep.tasks}
        self.assertNotIn("洋葱", names)
        self.assertNotIn("洋葱", s.ingredient_intro())

    def test_08_carrot_cut_differs_by_dish(self):
        s1 = CookingSession()
        start(s1, "我今天想吃鱼香肉丝，有胡萝卜和木耳")
        t1 = next(t for t in s1.prep.tasks if t.ingredient == "胡萝卜"
                  and t.kind == "process")
        s2 = CookingSession()
        start(s2, "我今天想吃土豆炖牛肉，有土豆和胡萝卜")
        t2 = next(t for t in s2.prep.tasks if t.ingredient == "胡萝卜"
                  and t.kind == "process")
        self.assertIn("丝", t1.note)
        self.assertIn("块", t2.note)
        self.assertNotEqual(t1.note, t2.note)

    def test_09_checklist_is_reference_not_gate(self):
        s = CookingSession()
        start(s, "我今天想吃鱼香肉丝，有胡萝卜和木耳", "我有250克猪里脊")
        finish_all(s)
        self.assertTrue(s.prep.finished, "备菜参考进度应走完")
        # 清单完成与否都只是参考，阶段仍是 PREPARATION
        self.assertEqual(s.current_stage, Stage.PREPARATION)
        s.ingest("现在开始炒菜吧")
        s.end_turn()
        self.assertEqual(s.current_stage, Stage.COOKING)

    def test_10_unfinished_list_matches_checklist(self):
        s = CookingSession()
        start(s, "我今天想吃鱼香肉丝，有胡萝卜和木耳")
        c = list(s.prep.checklists().values())[0]
        pending = [i.label for i in c.unfinished()]
        speech = s.prep.requirements_speech()
        for label in pending[:3]:
            self.assertIn(label, speech)


class TestRecipeCompleteness(unittest.TestCase):
    """配方驱动的任务完整性：不能因为没腌制/没碗汁就漏掉调料。"""

    def test_11_spices_and_liquids_present(self):
        s = CookingSession()
        start(s, "我今天想吃土豆炖牛肉，有土豆和胡萝卜")
        names = {t.ingredient for t in s.prep.tasks}
        for need in ("八角", "香叶", "生抽", "老抽", "料酒", "冰糖",
                     "食用油", "清水", "姜", "蒜"):
            self.assertIn(need, names)
        stages = {t.stage for t in s.prep.tasks}
        self.assertIn("SEASONING_PREPARATION", stages)

    def test_12_tomato_egg_has_no_marinade_but_has_aromatics(self):
        s = CookingSession()
        start(s, "我今天想吃西红柿炒鸡蛋")
        stages = {t.stage for t in s.prep.tasks}
        self.assertNotIn("MARINATING", stages)
        names = {t.ingredient for t in s.prep.tasks}
        self.assertIn("鸡蛋", names)
        for need in ("盐", "白糖", "食用油"):
            self.assertIn(need, names)
        # 葱花属于可选调料，用户没确认就不进备菜清单
        self.assertNotIn("葱花", names)
        c = list(s.prep.checklists().values())[0]
        self.assertEqual(c.items["marinade_prepared_if_required"].status,
                         "not_applicable")
        self.assertEqual(c.items["marination_completed_if_required"].status,
                         "not_applicable")

    def test_13_coverage_gap_does_not_block_user(self):
        s = CookingSession()
        start(s, "我今天想吃西红柿炒鸡蛋")
        victim = next(t for t in s.prep.tasks
                      if t.stage == "SEASONING_PREPARATION")
        s.prep.tasks.remove(victim)
        s.prep.task_map.pop(victim.task_id, None)
        finish_all(s)
        self.assertFalse(s.prep.can_start_cooking())
        # 清单有缺口也不阻止用户明确开火
        s.ingest("行了，开始炒菜吧")
        s.end_turn()
        self.assertEqual(s.current_stage, Stage.COOKING)


class TestWeightCorrection(unittest.TestCase):
    """主料重量纠正与补差。"""

    def test_14_pause_and_weight_fix_together(self):
        s = CookingSession()
        start(s, "我今天想吃鱼香肉丝，有胡萝卜和木耳")
        out = say(s, "等一下，我刚才看错了，猪里脊实际上是三百克")
        self.assertIn("停一下", out)
        self.assertTrue(s.prep.paused)
        self.assertAlmostEqual(s.ingredient_weights["猪里脊"]["grams"], 300.0)
        self.assertNotIn("里脊实际上", s.ingredient_weights)
        self.assertEqual(s.prep.current().status, "pending")

    def test_15_correction_keeps_done_amount_and_reports_side_delta(self):
        s = CookingSession()
        start(s, "我今天想吃鱼香肉丝，有胡萝卜和木耳")
        say(s, "好了")                      # 主料 250g
        say(s, "好了")                      # 胡萝卜 50g
        out = say(s, "我看错了，猪里脊实际上是三百克")
        self.assertIn("不用补加", out)
        self.assertNotIn("猪里脊之前准备了", out)
        self.assertIn("胡萝卜之前准备了50克", out)
        self.assertIn("还差10克", out)
        self.assertAlmostEqual(s.ingredient_weights["猪里脊"]["grams"], 300.0)
        carrot = [t for t in s.prep.tasks
                  if t.ingredient == "胡萝卜" and t.kind == "side"][0]
        self.assertAlmostEqual(carrot.actual_amount, 50.0)


if __name__ == "__main__":
    unittest.main()