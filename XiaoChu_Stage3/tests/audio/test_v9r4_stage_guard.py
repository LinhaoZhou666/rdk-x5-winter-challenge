#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第九阶段第四次修订回归：回复闸门、腌制计时、容器语义、动态检查提示。

全部离线运行：不开麦克风、不联网、不调用付费 API、不真实等待十分钟。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "voice"))

from cooking_dialogue import _FilteringSpeaker  # noqa: E402
from cooking_session import CookingSession  # noqa: E402
from reply_guard import ReplyStageGuard  # noqa: E402


class FakeClock:
    """模拟时钟：测试里手动推进，不真实等待。"""

    def __init__(self, start: float = 1000.0) -> None:
        self.t = float(start)

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += float(seconds)


def say(s: CookingSession, text: str):
    s.ingest(text)
    out = s.handle_prep_turn(text)
    s.end_turn()
    return out


def setup_session(dish: str, lines, clock: FakeClock | None = None) -> CookingSession:
    s = CookingSession()
    say(s, f"我想做{dish}")
    for line in lines:
        say(s, line)
    say(s, "开始备菜吧")
    if clock is not None:
        s.prep.clock = clock
        s.prep.marinade_timer.clock = clock
    return s


def fish_flavor(clock: FakeClock | None = None) -> CookingSession:
    return setup_session(
        "鱼香肉丝",
        ["我有两百克猪里脊", "有胡萝卜和木耳", "不吃葱"],
        clock=clock)


def beef_potato(clock: FakeClock | None = None) -> CookingSession:
    return setup_session(
        "土豆炖牛肉",
        ["我有五百克牛腩", "有土豆和胡萝卜", "不喜欢洋葱"],
        clock=clock)


def tomato_egg(clock: FakeClock | None = None) -> CookingSession:
    return setup_session("西红柿炒鸡蛋", ["我有三个鸡蛋"], clock=clock)


def walk(s: CookingSession, max_turns: int = 120) -> int:
    """逐组「好了」推进，直到没有当前组或不再推进。返回推进次数。"""
    turns = 0
    for _ in range(max_turns):
        if s.prep.current_group() is None:
            break
        before = s.prep.done_count()
        say(s, "好了")
        turns += 1
        if s.prep.done_count() == before and s.prep.current_group() is not None:
            if "can_start" in str(s.prep.stage):
                break
            # 清单卡住（如腌制未完成）也停止，交给测试检查
            if s.prep.paused:
                break
            if s.prep.stage == "PREPARATION_CHECK":
                break
    return turns


class FakeInner:
    """最小播放器：只记录收到的文本，验证句子是逐句进播放器的。"""

    def __init__(self) -> None:
        self.begun = False
        self.chunks = []

    def begin(self) -> None:
        self.begun = True

    def feed_delta(self, text: str) -> None:
        self.chunks.append(text)

    def finish(self) -> str:
        return "".join(self.chunks)

    def abort(self) -> None:
        pass

    @property
    def text(self) -> str:
        return "".join(self.chunks)


class TestReplyGuardText(unittest.TestCase):
    def test_01_direct_fire_instruction_is_replaced(self):
        """模型直接说「现在开火」→ 换成当前未完成项的引导。"""
        s = fish_flavor()
        guard = s.reply_guard()
        self.assertTrue(guard.active())
        out = guard.guard_text("现在开火吧，把锅烧热倒油。")
        self.assertNotIn("开火吧", out)
        self.assertIn("现在还不能开火", out)
        self.assertGreaterEqual(guard.blocked_count, 1)

    def test_02_stream_sentences_checked_before_playout(self):
        """流式：提前开火的句子在进入播放器之前被拦下。"""
        s = fish_flavor()
        inner = FakeInner()
        wrapper = _FilteringSpeaker(inner, guard=s.reply_guard())
        wrapper.begin()
        for delta in ("先别急，", "现在把锅烧热，", "然后下锅翻炒两分钟。", "马上开火。"):
            wrapper.feed_delta(delta)
        wrapper.finish()
        text = inner.text
        self.assertNotIn("下锅翻炒两分钟", text)
        self.assertNotIn("马上开火", text)
        self.assertIn("现在还不能开火", text)
        # 讲解类内容按句保留
        self.assertIn("先别急", text)

    def test_03_explaining_blanching_is_allowed(self):
        """用户问原理：允许出现「焯水」「开火」等词，不做关键词封杀。"""
        s = fish_flavor()
        guard = s.reply_guard()
        sentence = "焯水就是把肉放进开水里烫一下，目的是去血水，等备菜都齐了再做。"
        self.assertEqual(guard.guard_sentence(sentence), sentence)
        self.assertEqual(guard.blocked_count, 0)
        sentence2 = "开火前一般要先热锅，这是为了防止粘锅。"
        self.assertEqual(guard.guard_sentence(sentence2), sentence2)

    def test_04_guard_inactive_without_prep(self):
        """还没进入备菜：闸门不生效，普通回答原样通过。"""
        guard = ReplyStageGuard(lambda: [], lambda: "")
        self.assertFalse(guard.active())
        self.assertEqual(guard.guard_text("现在开火吧。"), "现在开火吧。")


class TestMarinationTimer(unittest.TestCase):
    def test_05_remaining_time_after_two_minutes(self):
        """腌料放完自动起计；两分钟后查询还能算出剩余时间。"""
        clock = FakeClock()
        s = fish_flavor(clock)
        walk(s)
        timer = s.prep.marinade_timer
        self.assertEqual(timer.status, "running", "腌料放完应自动开始计时")
        clock.advance(120)
        left = timer.remaining_seconds()
        self.assertTrue(470 <= left <= 480, f"剩余 {left}s 不合理")
        speech = s.prep.requirements_speech()
        self.assertIn("大约八分钟", speech)

    def test_06_cannot_start_cooking_while_marinating(self):
        """腌制时间没走完 → 开火请求被拦下，状态不推进。"""
        clock = FakeClock()
        s = fish_flavor(clock)
        walk(s)
        self.assertFalse(s.prep.can_start_cooking())
        before = s.prep.done_count()
        reply = s.prep.handle_command("开火")
        self.assertTrue(reply.handled)
        self.assertIn("腌制", reply.speech)
        self.assertFalse(s.prep.can_start_cooking())
        self.assertEqual(s.prep.done_count(), before)

    def test_07_after_timer_completes_checklist_passes(self):
        """时间到了以后确认一次就能通过清单。"""
        clock = FakeClock()
        s = fish_flavor(clock)
        walk(s)
        self.assertFalse(s.prep.can_start_cooking())
        clock.advance(601)
        say(s, "好了")
        self.assertTrue(s.prep.can_start_cooking(), s.prep.requirements_speech())
        self.assertEqual(s.prep.stage, "READY_FOR_COOKING")

    def test_08_dish_without_marinade_not_blocked(self):
        """不需要腌制的菜：腌制项 not_applicable，计时器不启动也不拦人。"""
        for factory in (beef_potato, tomato_egg):
            s = factory(FakeClock())
            walk(s)
            items = {}
            for _dish, c in s.prep.checklists().items():
                items.update({i.key: i for i in c.items.values()})
            st = items["marination_completed_if_required"].status
            self.assertEqual(st, "not_applicable")
            self.assertEqual(s.prep.marinade_timer.status, "pending")
            self.assertEqual(
                items["marination_started"].status, "not_applicable")


class TestContainerModes(unittest.TestCase):
    def test_09_sauce_uses_one_container(self):
        """一份调味汁共用容器，且只提示一次拿碗。"""
        s = fish_flavor()
        sauce = [t for t in s.prep.tasks if t.stage == "SAUCE_PREPARATION"]
        self.assertTrue(sauce)
        self.assertEqual({t.mode for t in sauce}, {"mix"})
        groups = [g for g in s.prep.groups if g.stage == "SAUCE_PREPARATION"]
        self.assertEqual(len({g.container_id for g in groups}), 1)
        firsts = [g for g in groups if g.is_first_group]
        self.assertEqual(len(firsts), 1)
        from prep_planner import render_group_instruction
        text = render_group_instruction(firsts[0], s.prep.task_map)
        self.assertIn("拿一个空碗", text)

    def test_10_sequential_seasonings_not_forced_into_bowls(self):
        """生抽/老抽/料酒：放手边即可，不要求提前混在一个碗里。"""
        s = beef_potato()
        hand = [t for t in s.prep.tasks
                if t.stage == "SEASONING_PREPARATION" and t.purpose == "liquid"]
        self.assertTrue(hand)
        self.assertEqual({t.mode for t in hand}, {"hand"})
        for t in hand:
            self.assertNotIn("小碗", t.instruction)
            self.assertIn("手边", t.instruction)

    def test_11_marinade_shares_one_container(self):
        s = fish_flavor()
        mari = [t for t in s.prep.tasks if t.stage == "MARINATING"]
        self.assertTrue(mari)
        self.assertEqual({t.mode for t in mari}, {"mix"})
        groups = [g for g in s.prep.groups if g.stage == "MARINATING"]
        self.assertEqual(len({g.container_id for g in groups}), 1)


class TestDynamicCheckSpeech(unittest.TestCase):
    def test_12_check_speech_matches_dish(self):
        """检查话术按菜品适用条件生成：炖菜不问腌制和调味汁。"""
        beef = beef_potato(FakeClock())
        walk(beef)
        text = beef.prep.check_speech()
        self.assertNotIn("腌制", text)
        self.assertNotIn("调味汁", text)

        tomato = tomato_egg(FakeClock())
        walk(tomato)
        text2 = tomato.prep.check_speech()
        self.assertNotIn("腌制", text2)

        fish = fish_flavor(FakeClock())
        walk(fish)
        text3 = fish.prep.check_speech()
        self.assertIn("腌制", text3)


if __name__ == "__main__":
    unittest.main(verbosity=2)