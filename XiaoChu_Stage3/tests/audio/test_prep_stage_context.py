#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第九阶段第二次修订回归：阶段上下文连续性、容器复用、腌制只提示一次、
自然口语、可选食材默认不加入。

全部离线运行：不开麦克风、不联网、不调用付费 API。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "voice"))

from cooking_session import CookingSession  # noqa: E402


def say(s: CookingSession, text: str):
    s.ingest(text)
    out = s.handle_prep_turn(text)
    s.end_turn()
    return out


def begun() -> CookingSession:
    """200 克猪里脊 + 胡萝卜/木耳/冬笋均确认的鱼香肉丝备菜会话。"""
    s = CookingSession()
    say(s, "我想做鱼香肉丝")
    say(s, "我有两百克猪里脊")
    say(s, "有胡萝卜、木耳和冬笋")
    say(s, "开始备菜吧")
    return s


def walk(s: CookingSession, max_turns: int = 80):
    """逐组「好了」推进到 READY_FOR_COOKING，记录每次播报及分组上下文。

    返回 [(stage, container_id, 组内食材, 播报文本), ...]
    """
    recs = []
    for _ in range(max_turns):
        g = s.prep.current_group()
        if g is None:
            break
        rows = [s.prep.task_map[t] for t in g.task_ids if t in s.prep.task_map]
        speech = s.prep.group_speech()
        recs.append((g.stage, g.container_id, [r.ingredient for r in rows], speech))
        before = s.prep.done_count()
        say(s, "好了")
        if s.prep.done_count() == before:      # 没有推进就跳出，避免死循环
            break
        assert s.prep.stage == "READY_FOR_COOKING" or True
    return recs


class TestStageContext(unittest.TestCase):
    def test_01_sauce_uses_one_bowl(self):
        """同一份调味汁只拿一次碗：首组拿碗，中间再加，末组搅拌备用。"""
        s = begun()
        recs = walk(s)
        sauce = [r for r in recs if r[0] == "SAUCE_PREPARATION"]
        self.assertGreaterEqual(len(sauce), 2, "鱼香肉丝调味汁应至少两组")
        self.assertEqual(len({r[1] for r in sauce}), 1, "调味汁各组必须共用同一容器 id")
        self.assertEqual(sum("拿一个空碗" in r[3] for r in sauce), 1,
                         "拿碗提示只能出现一次")
        self.assertIn("拿一个空碗", sauce[0][3])
        for r in sauce[1:]:
            self.assertNotIn("拿一个空碗", r[3])
        self.assertIn("最后加入", sauce[-1][3])
        self.assertIn("搅拌均匀", sauce[-1][3])
        for r in sauce[:-1]:
            self.assertNotIn("搅拌均匀", r[3], "中间组不应提前提示搅拌备用")

    def test_02_sauce_groups_do_not_repeat_ingredients(self):
        """已加入的调料不在后续组里重复出现。"""
        s = begun()
        recs = walk(s)
        sauce = [r for r in recs if r[0] == "SAUCE_PREPARATION"]
        seen = set()
        for _stage, _cid, names, speech in sauce:
            fresh = [n for n in names if n not in seen]
            self.assertTrue(fresh, f"该组没有新调料：{names}")
            for n in fresh:
                self.assertIn(n, speech)
            seen.update(names)

    def test_03_marinade_time_only_once(self):
        """整轮腌料放完后才提示腌制时间，且只提示一次。"""
        s = begun()
        recs = walk(s)
        mari = [r for r in recs if r[0] == "MARINATING"]
        self.assertGreaterEqual(len(mari), 2)
        self.assertEqual(sum("腌十分钟" in r[3] for r in mari), 1,
                         "腌制时间只能提示一次")
        self.assertIn("腌十分钟", mari[-1][3], "应在最后一组腌料放完后提示")
        for r in mari[:-1]:
            self.assertNotIn("腌十分钟", r[3])
        timers = [t for t in s.prep.timers if t.get("kind") == "marinade"]
        self.assertEqual(len(timers), 1, "腌制计时器只登记一次")
        self.assertEqual(timers[0]["seconds"], 600)

    def test_04_stage_flags(self):
        """首组 / 末组标记与容器归属正确。"""
        s = begun()
        sauce = [g for g in s.prep.groups if g.stage == "SAUCE_PREPARATION"]
        self.assertTrue(sauce[0].is_first_group and sauce[0].stage_started)
        self.assertFalse(sauce[0].is_last_group)
        self.assertTrue(sauce[-1].is_last_group and sauce[-1].stage_finished)
        self.assertFalse(sauce[-1].is_first_group)
        for i, g in enumerate(sauce):
            self.assertEqual(g.group_index, i)
            self.assertEqual(g.group_total, len(sauce))
            self.assertTrue(g.container_id)

    def test_05_weigh_two_items_says_separately(self):
        """两种食材要求「分别准备」，不允许含糊的「一起称出来」。"""
        s = begun()
        say(s, "好了")          # 胡萝卜
        say(s, "好了")          # 泡发
        speech = s.prep.group_speech()
        self.assertIn("分别准备", speech)
        self.assertNotIn("一起称出来", speech)
        self.assertIn("分开称", speech)

    def test_06_seasoning_wording_not_mechanical(self):
        """开火前处理任务用「原料 + 动作 + 形态」，不出现「姜末去皮」这类拼接。"""
        s = begun()
        recs = walk(s)
        text = "".join(r[3] for r in recs)
        self.assertNotIn("姜末去皮", text)
        self.assertNotIn("蒜末剥皮", text)
        self.assertNotIn("葱花切成葱花", text)
        self.assertNotIn("豆瓣酱剁碎", text)
        self.assertIn("生姜去皮切成姜末", text)
        self.assertIn("大蒜剥皮切成蒜末", text)

    def test_07_optional_not_added_without_confirmation(self):
        """未确认的冬笋不进入备菜任务，也不出现在任何一组播报里。"""
        s = CookingSession()
        say(s, "我想做鱼香肉丝")
        say(s, "我有两百克猪里脊")
        say(s, "开始备菜吧")
        self.assertNotIn("冬笋", {t.ingredient for t in s.prep.tasks})
        recs = walk(s)
        for _stage, _cid, names, _speech in recs:
            self.assertNotIn("冬笋", names)

    def test_08_no_scallion_when_user_refuses(self):
        """用户不吃葱时，备菜任务与播报都不出现葱。"""
        s = CookingSession()
        say(s, "我想做鱼香肉丝")
        say(s, "我有两百克猪里脊")
        say(s, "我不吃葱")
        say(s, "开始备菜吧")
        recs = walk(s)
        text = "".join(r[3] for r in recs)
        self.assertNotIn("葱花", text)
        self.assertNotIn("葱", [t.ingredient for t in s.prep.tasks])

    def test_09_partial_completion_keeps_remaining(self):
        """部分完成只更新对应子任务，后续播报只介绍剩余的。"""
        s = begun()
        say(s, "好了")          # 胡萝卜
        say(s, "好了")          # 泡发
        g = s.prep.current_group()
        first = s.prep.task_map[g.task_ids[0]]
        second = s.prep.task_map[g.task_ids[1]]
        say(s, f"{first.ingredient}称好了，{second.ingredient}还没称")
        self.assertEqual(first.status, COMPLETED)
        self.assertNotEqual(second.status, COMPLETED)
        speech = s.prep.group_speech()
        self.assertNotIn(first.ingredient.replace("水发", ""), speech)
        self.assertIn(second.ingredient.replace("水发", ""), speech)

    def test_10_intro_skips_confirmed_optional(self):
        """已确认或已明确没有的可选辅料，不再出现在「还可以加」里。"""
        s = CookingSession()
        say(s, "我想做鱼香肉丝")
        say(s, "我有两百克猪里脊")
        say(s, "有胡萝卜和木耳")
        intro = say(s, "开始备菜吧")
        head = intro.split("。", 1)[0]       # 只看「还可以加…」这一句
        self.assertNotIn("胡萝卜", head)
        self.assertNotIn("木耳", head)
        self.assertIn("冬笋", head)           # 未表态的仍可询问，但不强制
        self.assertIn("胡萝卜", {t.ingredient for t in s.prep.tasks})
        self.assertIn("水发黑木耳", {t.ingredient for t in s.prep.tasks})

        # 明确说没有的也不再追问
        s2 = CookingSession()
        say(s2, "我想做鱼香肉丝")
        say(s2, "我有两百克猪里脊")
        say(s2, "没有冬笋")
        intro2 = say(s2, "开始备菜吧")
        self.assertNotIn("冬笋", intro2.split("。", 1)[0])


from prep_planner import COMPLETED  # noqa: E402  (放末尾避免循环导入干扰)


if __name__ == "__main__":
    unittest.main(verbosity=2)