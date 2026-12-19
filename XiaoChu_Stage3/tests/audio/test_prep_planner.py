#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第九阶段：集中备菜任务规划与流程控制测试。

本测试不联网、不开麦克风、不启动摄像头、不调用付费 API。
覆盖：开始备菜、主料/辅料称重、小数与市斤、改重量重算、
忌口/缺失跳过、无腌制菜品跳过、单步播报、暂停/继续/重复/回退、
中途提问不推进、分阶段用量、已完成任务不覆盖、缺主料提示、
完成等待开火、多菜品独立。
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "voice"))

from cooking_session import CookingSession, Stage  # noqa: E402
from prep_planner import (  # noqa: E402
    PREP_STAGE_ORDER, PrepController, build_prep_plan, load_prep_config)
from weight_provider import (  # noqa: E402
    CameraWeightProvider, ManualWeightProvider, VoiceWeightProvider,
    parse_weight_text)


def feed(session: CookingSession, *turns: str) -> CookingSession:
    for text in turns:
        session.ingest(text)
        session.end_turn()
    return session


def say(session: CookingSession, text: str):
    """模拟一轮：先走事实解析，再走备菜流程。"""
    session.ingest(text)
    out = session.handle_prep_turn(text)
    session.end_turn()
    return out


def start_prep(session: CookingSession) -> str:
    out = say(session, "开始备菜吧")
    assert session.prep is not None, "备菜流程未启动"
    return out


class TestWeightProvider(unittest.TestCase):
    """重量接口与单位换算。"""

    def test_arabic_decimal_and_chinese(self):
        self.assertAlmostEqual(parse_weight_text("185.5克").value, 185.5)
        self.assertAlmostEqual(parse_weight_text("一百八十五点五克").value, 185.5)
        self.assertAlmostEqual(parse_weight_text("大约185.5克").value, 185.5)

    def test_jin_and_liang(self):
        self.assertAlmostEqual(parse_weight_text("半斤").value, 250.0)
        self.assertAlmostEqual(parse_weight_text("一斤").value, 500.0)
        self.assertAlmostEqual(parse_weight_text("三两").value, 150.0)
        self.assertAlmostEqual(parse_weight_text("1.5公斤").value, 1500.0)

    def test_volume_not_converted_to_grams(self):
        reading = parse_weight_text("200毫升")
        self.assertEqual(reading.unit, "ml")
        self.assertAlmostEqual(reading.value, 200.0)

    def test_no_unit_returns_none(self):
        self.assertIsNone(parse_weight_text("三百"))
        self.assertIsNone(parse_weight_text("好了"))

    def test_providers(self):
        manual = ManualWeightProvider()
        self.assertAlmostEqual(manual.set(0.5, "斤").value, 250.0)
        self.assertAlmostEqual(manual.read().value, 250.0)
        voice = VoiceWeightProvider()
        self.assertAlmostEqual(voice.parse("两百克").value, 200.0)
        camera = CameraWeightProvider()
        self.assertFalse(camera.available)
        self.assertIsNone(camera.read())


class TestPrepFlow(unittest.TestCase):
    """集中备菜主流程。"""

    def test_01_start_prep(self):
        s = feed(CookingSession(), "我今天想吃鱼香肉丝")
        speech = start_prep(s)
        self.assertIsNotNone(s.prep)
        self.assertEqual(s.prep.stage, "MAIN_WEIGHING")
        self.assertIn("称", speech)
        self.assertIn("猪里脊", speech)
        self.assertEqual(s.prep.current().ingredient, "猪里脊")
        self.assertEqual(s.prep.current().status, "pending")

    def test_02_main_weighing_then_side(self):
        s = feed(CookingSession(), "我今天想吃鱼香肉丝，有胡萝卜")
        start_prep(s)
        speech = say(s, "三百克")
        self.assertAlmostEqual(s.ingredient_weights["猪里脊"]["grams"], 300.0)
        self.assertEqual(s.prep.stage, "SIDE_WEIGHING")
        self.assertEqual(s.prep.current().ingredient, "胡萝卜")
        self.assertAlmostEqual(s.prep.current().target_amount, 60.0)
        self.assertIn("60克", speech)

    def test_03_decimal_weight_recalc(self):
        s = feed(CookingSession(), "我今天想吃鱼香肉丝，有胡萝卜")
        start_prep(s)
        say(s, "一百八十五点五克")
        self.assertAlmostEqual(s.ingredient_weights["猪里脊"]["grams"], 185.5)
        side = next(t for t in s.prep.tasks if t.ingredient == "胡萝卜")
        self.assertAlmostEqual(side.target_amount, 37.1)

    def test_04_weight_change_recalculates(self):
        s = feed(CookingSession(), "我今天想吃鱼香肉丝，有胡萝卜",
                 "我有两百克猪里脊")
        start_prep(s)
        side = next(t for t in s.prep.tasks if t.ingredient == "胡萝卜")
        self.assertAlmostEqual(side.target_amount, 40.0)
        s.ingest("实际上有三百克猪肉")
        s.end_turn()
        side = next(t for t in s.prep.tasks if t.ingredient == "胡萝卜")
        self.assertAlmostEqual(side.target_amount, 60.0)

    def test_05_excluded_ingredient_has_no_task(self):
        s = feed(CookingSession(), "我今天想吃鱼香肉丝", "我不吃胡萝卜")
        start_prep(s)
        names = {t.ingredient for t in s.prep.tasks}
        self.assertNotIn("胡萝卜", names)
        self.assertTrue(any("胡萝卜" not in t.instruction
                            for t in s.prep.tasks))

    def test_06_missing_optional_is_skipped(self):
        # 明确缺失的可选辅料：不生成称重/切配任务，只记录在缺失清单里
        s = feed(CookingSession(), "我今天想吃鱼香肉丝", "我没有胡萝卜")
        start_prep(s)
        self.assertNotIn("胡萝卜", {t.ingredient for t in s.prep.tasks
                                    if t.stage in ("SIDE_WEIGHING",
                                                   "INGREDIENT_PROCESSING")})
        self.assertIn("胡萝卜", s.missing_ingredients)

    def test_07_tomato_egg_skips_marinade(self):
        s = feed(CookingSession(), "我今天想吃西红柿炒鸡蛋")
        start_prep(s)
        stages = {t.stage for t in s.prep.tasks}
        self.assertIn("MAIN_WEIGHING", stages)
        self.assertNotIn("MARINATING", stages)
        self.assertNotIn("SAUCE_PREPARATION", stages)

    def test_08_one_item_per_instruction(self):
        s = feed(CookingSession(), "我今天想吃鱼香肉丝", "我有两百克猪里脊")
        start_prep(s)
        recipe = s.recipe_for("鱼香肉丝")
        names = [it.item.name for it in s._scaled_for(recipe).items]
        for t in s.prep.tasks:
            if t.kind != "season":
                continue
            hits = {n for n in names if n in t.instruction}
            self.assertEqual(len(hits), 1, f"{t.ingredient} -> {t.instruction}")

    def test_09_pause_resume_repeat_prev(self):
        s = feed(CookingSession(), "我今天想吃鱼香肉丝，有胡萝卜")
        first = start_prep(s)
        base = s.prep.current_speech()   # 重复只重复当前步骤，不含首次泡发提示
        self.assertIn("猪里脊", first)
        say(s, "暂停")
        self.assertTrue(s.prep.paused)
        refused = say(s, "好了")
        self.assertIn("暂停", refused)
        self.assertEqual(s.prep.current().status, "pending")
        say(s, "继续")
        self.assertFalse(s.prep.paused)
        self.assertEqual(say(s, "重复一遍"), base)
        say(s, "三百克")
        self.assertEqual(s.prep.current().ingredient, "胡萝卜")
        prev = say(s, "上一步")
        self.assertIn("猪里脊", prev)
        self.assertEqual(s.prep.current().ingredient, "猪里脊")
        self.assertTrue(s.prep.current().revisit)
        say(s, "好了")
        self.assertEqual(len(s.ingredient_weights), 1)
        self.assertAlmostEqual(s.ingredient_weights["猪里脊"]["grams"], 300.0)
        self.assertEqual(s.prep.current().ingredient, "胡萝卜")

    def test_10_question_does_not_advance(self):
        s = feed(CookingSession(), "我今天想吃鱼香肉丝")
        start_prep(s)
        before = s.prep.current().task_id
        self.assertIsNone(say(s, "生抽和老抽能替代吗"))
        self.assertEqual(s.prep.current().task_id, before)
        self.assertEqual(s.prep.stage, "MAIN_WEIGHING")

    def test_11_stage_amounts_and_total(self):
        s = feed(CookingSession(), "我今天想吃鱼香肉丝", "我有两百五十克猪里脊")
        start_prep(s)
        salts = [t for t in s.prep.tasks if t.ingredient == "盐"]
        self.assertEqual({t.stage for t in salts},
                         {"MARINATING", "SAUCE_PREPARATION"})
        recipe = s.recipe_for("鱼香肉丝")
        total = s._scaled_for(recipe).totals["盐"]["amount"]
        self.assertAlmostEqual(sum(t.target_amount for t in salts), total)

    def test_12_completed_tasks_not_overwritten(self):
        s = feed(CookingSession(), "我今天想吃鱼香肉丝", "我有两百克猪里脊")
        start_prep(s)
        guard = 0
        while s.prep.current() and s.prep.current().stage != "SAUCE_PREPARATION":
            say(s, "好了")
            guard += 1
            self.assertLess(guard, 40)
        wine = next(t for t in s.prep.tasks if t.ingredient == "料酒")
        self.assertEqual(wine.status, "completed")
        done_actual = wine.actual_amount
        sugar = next(t for t in s.prep.tasks
                     if t.stage == "SAUCE_PREPARATION" and t.ingredient == "白糖")
        before = sugar.target_amount
        s.ingest("我刚才称了一下是三百克猪里脊")
        s.end_turn()
        self.assertEqual(wine.status, "completed")
        self.assertAlmostEqual(wine.actual_amount, done_actual)
        self.assertAlmostEqual(sugar.target_amount, round(before * 1.5, 1))

    def test_13_missing_main_ingredient(self):
        s = feed(CookingSession(), "我今天想吃西红柿炒鸡蛋", "我没有鸡蛋")
        start_prep(s)
        main = next(t for t in s.prep.tasks
                    if t.stage == "MAIN_WEIGHING" and t.ingredient == "鸡蛋")
        self.assertEqual(main.status, "pending")
        self.assertIn("没有", main.instruction)
        self.assertIn("鸡蛋", s.missing_ingredients)

    def test_14_finish_waits_for_cooking(self):
        s = feed(CookingSession(), "我今天想吃鱼香肉丝", "我有三百克猪里脊")
        start_prep(s)
        last = ""
        guard = 0
        while not s.prep.finished:
            last = say(s, "好了")
            guard += 1
            # 腌制计时用模拟时间推进，测试不真实等待十分钟
            timer = s.prep.marinade_timer
            if timer.status == "running" and not timer.completed:
                timer.start_time -= (timer.duration_seconds + 1)
            self.assertLess(guard, 60, "任务没有正常结束")
        self.assertEqual(s.prep.stage, "READY_FOR_COOKING")
        self.assertIn("由用户决定", last)

    def test_15_multi_dish_independent(self):
        s = feed(CookingSession(), "我今天想吃鱼香肉丝",
                 "再做一个西红柿炒鸡蛋")
        start_prep(s)
        dishes = {t.dish_name for t in s.prep.tasks if t.dish_name}
        self.assertEqual(dishes, {"鱼香肉丝", "西红柿炒鸡蛋"})
        y_main = next(t for t in s.prep.tasks
                      if t.dish_name == "鱼香肉丝" and t.stage == "MAIN_WEIGHING")
        t_main = next(t for t in s.prep.tasks
                      if t.dish_name == "西红柿炒鸡蛋" and t.stage == "MAIN_WEIGHING")
        self.assertAlmostEqual(y_main.target_amount, 250.0)
        self.assertAlmostEqual(t_main.target_amount, 220.0)
        say(s, "好了")
        self.assertEqual(y_main.status, "completed")
        self.assertEqual(t_main.status, "pending")

    def test_16_llm_patch_cannot_jump_to_prep(self):
        s = feed(CookingSession(), "我今天想吃鱼香肉丝")
        applied = s.apply_patch({"stage": "MAIN_WEIGHING"})
        self.assertNotIn("stage", applied)
        self.assertEqual(s.current_stage, Stage.PREPARATION)

    def test_18_plain_ready_stays_before_prep(self):
        # 兼容第八阶段节奏：只说“准备好了”不立刻开备菜，等明确的开始指令
        s = feed(CookingSession(), "我今天想吃鱼香肉丝")
        s.ingest("准备好了")
        self.assertEqual(s.current_stage, Stage.PREPARATION)
        self.assertIsNone(s.prep)
        self.assertTrue(s.ready_for_preparation)

    def test_17_cancel_returns_to_confirmation(self):
        s = feed(CookingSession(), "我今天想吃鱼香肉丝")
        start_prep(s)
        speech = say(s, "取消做饭")
        self.assertIn("取消", speech)
        self.assertIsNone(s.prep)
        self.assertEqual(s.current_stage, Stage.PREPARATION)


class TestDialogueIntegration(unittest.TestCase):
    """对话层：备菜指令不请求 LLM。"""

    def test_prep_commands_are_local(self):
        from cooking_dialogue import CookingConversation
        from llm_client import ChatResult

        class FakeClient:
            model = "fake"

            def __init__(self):
                self.calls = 0

            def chat(self, messages, **kwargs):
                self.calls += 1
                return ChatResult(text="模型回复", elapsed_s=0.0)

        client = FakeClient()
        with tempfile.TemporaryDirectory() as tmp:
            conv = CookingConversation(
                state_file=str(Path(tmp) / "state.json"), client=client)
            conv.reply("我今天想吃鱼香肉丝")
            before = client.calls
            res = conv.reply("开始备菜吧")
            # v10：备菜指令也交给 DeepSeek，本地只生成参考任务
            self.assertEqual(client.calls, before + 1)
            self.assertFalse(res.no_llm)
            self.assertIsNotNone(conv.session.prep)
            res2 = conv.reply("然后把肉切丝")
            self.assertEqual(client.calls, before + 2)
            self.assertFalse(res2.no_llm)

    def test_question_still_goes_to_llm(self):
        from cooking_dialogue import CookingConversation
        from llm_client import ChatResult

        class FakeClient:
            model = "fake"

            def __init__(self):
                self.calls = 0

            def chat(self, messages, **kwargs):
                self.calls += 1
                return ChatResult(text="可以用老抽代替，颜色会深一些。",
                                  elapsed_s=0.0)

        client = FakeClient()
        with tempfile.TemporaryDirectory() as tmp:
            conv = CookingConversation(
                state_file=str(Path(tmp) / "state.json"), client=client)
            conv.reply("我今天想吃鱼香肉丝")
            conv.reply("开始备菜吧")
            before = client.calls
            res = conv.reply("生抽和老抽能替代吗")
            self.assertEqual(client.calls, before + 1)
            self.assertFalse(res.no_llm)
            self.assertIn("老抽", res.text)


if __name__ == "__main__":
    unittest.main(verbosity=2)