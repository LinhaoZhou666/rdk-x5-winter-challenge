#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第九阶段回归：分组式备菜、整组/部分确认、暂停与改重、补差、泡发顺序。

覆盖需求中的 15 条测试点；全部离线运行，不开麦克风、不联网、不调用付费 API。
断言只使用确定性配方计算出来的结构信息（组内任务、状态、目标量），
不依赖某一句自然语言的具体措辞（除少量已锁定的行为短语）。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "voice"))

from cooking_session import CookingSession  # noqa: E402
from prep_planner import COMPLETED, PENDING, SKIPPED  # noqa: E402


def say(s: CookingSession, text: str):
    """模拟一轮真实交互：先解析事实，再走备菜流程。"""
    s.ingest(text)
    out = s.handle_prep_turn(text)
    s.end_turn()
    return out


def begun(grouping=None, weight: str = "我有两百克猪里脊",
          dishes=("我想做鱼香肉丝",)) -> CookingSession:
    """建一次已进入备菜的会话；可指定分组配置。"""
    s = CookingSession()
    for d in dishes:
        say(s, d)
    if weight:
        say(s, weight)
    say(s, "有胡萝卜、木耳和冬笋")      # 可选辅料需明确确认才进清单
    if grouping is not None:
        s.prep_config["grouping"] = grouping
    say(s, "开始备菜吧")
    return s


def at_processing(s: CookingSession) -> None:
    """推进到「切配」第一组：胡萝卜称完、泡发完、木耳+冬笋称完。"""
    say(s, "好了")   # 胡萝卜
    say(s, "好了")   # 泡发
    say(s, "好了")   # 木耳 + 冬笋


class TestGrouping(unittest.TestCase):
    def test_01_two_side_items_share_one_group(self):
        """辅料称重每次 2～3 项，合并成一句播报。"""
        s = begun()
        say(s, "好了")           # 胡萝卜单独一组
        say(s, "好了")           # 泡发单独一组
        g = s.prep.current_group()
        self.assertEqual(len(g.task_ids), 2)
        speech = s.prep.group_speech()
        for tid in g.task_ids:
            name = s.prep.task_map[tid].ingredient
            self.assertIn(name.replace("水发", ""), speech)   # 播报用「泡发后沥干的黑木耳」
        self.assertIn("分别准备", speech)
        self.assertNotIn("一起称出来", speech)

    def test_02_three_processing_tasks_share_one_group(self):
        """切丝/切片类任务每组合并 3 项。"""
        s = begun()
        at_processing(s)
        g = s.prep.current_group()
        self.assertEqual(len(g.task_ids), 3)
        speech = s.prep.group_speech()
        for tid in g.task_ids:
            self.assertIn(s.prep.task_map[tid].ingredient, speech)

    def test_03_sauce_group_has_at_most_two(self):
        """调味汁每次最多两种调料。"""
        s = begun()
        sauce_groups = [g for g in s.prep.groups if g.stage == "SAUCE_PREPARATION"]
        self.assertTrue(sauce_groups)
        for g in sauce_groups:
            self.assertLessEqual(len(g.task_ids), 2)
        total = sum(len(g.task_ids) for g in sauce_groups)
        self.assertEqual(total, 6)   # 生抽/香醋/白糖/盐/淀粉/清水

    def test_04_done_completes_whole_group(self):
        """说「好了」完成当前整组，而不是只完成第一项。"""
        s = begun()
        say(s, "好了")
        say(s, "好了")
        g = s.prep.current_group()
        self.assertEqual(len(g.task_ids), 2)
        say(s, "好了")
        for tid in g.task_ids:
            self.assertEqual(s.prep.task_map[tid].status, COMPLETED)
        self.assertEqual(g.status, COMPLETED)

    def test_05_partial_completion_keeps_rest(self):
        """「A 好了，B 还没」只完成点名的子任务。"""
        s = begun()
        at_processing(s)
        g = s.prep.current_group()
        tasks = s.prep.group_tasks(g)
        first, second = tasks[0], tasks[1]
        reply = say(s, f"{first.ingredient}切好了，{second.ingredient}还没切")
        self.assertEqual(first.status, COMPLETED)
        self.assertEqual(second.status, PENDING)
        self.assertEqual(g.status, PENDING)
        self.assertIn(second.ingredient, reply)   # 只介绍剩下的

    def test_06_repeat_does_not_advance(self):
        """「再说一遍」只重播，不改状态、不推进。"""
        s = begun()
        at_processing(s)
        g = s.prep.current_group()
        before = [(t.task_id, t.status) for t in s.prep.tasks]
        speech = s.prep.current_speech()
        reply = say(s, "再说一遍")
        self.assertEqual(reply, speech)
        self.assertEqual(s.prep.current_group().group_id, g.group_id)
        self.assertEqual([(t.task_id, t.status) for t in s.prep.tasks], before)

    def test_07_single_query_does_not_advance(self):
        """单项追问只回答，不推进步骤、不重播整组。"""
        s = begun()
        at_processing(s)
        cur = s.prep.current()
        gid = s.prep.current_group().group_id
        reply = say(s, "白糖放多少？")
        self.assertIn("克", reply)
        self.assertNotIn("接着处理", reply)          # 没有重播整组
        self.assertIs(s.prep.current(), cur)
        self.assertEqual(s.prep.current_group().group_id, gid)

    def test_08_pause_and_weight_correction_together(self):
        """一句话同时含暂停与改重量：两件事都要生效。"""
        s = begun()
        at_processing(s)
        cur = s.prep.current()
        reply = say(s, "等一下，我刚才看错了，猪里脊实际上是三百克")
        self.assertTrue(s.prep.paused)
        self.assertIn("停", reply)
        self.assertIn("300", reply)
        self.assertEqual(s.ingredient_weights["猪里脊"]["grams"], 300.0)
        self.assertEqual(cur.status, PENDING)        # 不推进当前任务
        self.assertNotIn("里脊实际上", "".join(s.ingredient_weights))

    def test_09_completed_ingredient_yields_delta(self):
        """已准备的食材保留实际量，按新目标量算补差。"""
        s = begun()
        say(s, "好了")                                # 胡萝卜 40g 完成
        carrot = next(t for t in s.prep.tasks
                      if t.ingredient == "胡萝卜" and t.stage == "SIDE_WEIGHING")
        self.assertEqual(carrot.actual_amount, 40.0)
        reply = say(s, "猪里脊其实是三百克")            # 200g → 300g
        self.assertEqual(carrot.actual_amount, 40.0)   # 实际量不被覆盖
        self.assertEqual(carrot.target_amount, 60.0)  # 目标量按新配方
        self.assertIn("还差20克", reply)               # 只提示补差

    def test_10_unconfirmed_optional_not_forced(self):
        """可选辅料默认不进备菜清单：没确认不加，说没有也不加。"""
        s = CookingSession()
        say(s, "我想做鱼香肉丝")
        say(s, "我有两百克猪里脊")
        say(s, "家里没有冬笋")
        intro = say(s, "开始备菜吧")
        names = {t.ingredient for t in s.prep.tasks}
        self.assertNotIn("冬笋", names)        # 明确没有
        self.assertNotIn("胡萝卜", names)      # 没提过 = 未确认，默认不加
        self.assertNotIn("水发黑木耳", names)
        self.assertNotIn("冬笋", intro.split("。", 1)[0])   # 明确没有的不再追问

        # 用户确认之后才排进清单
        s2 = CookingSession()
        say(s2, "我想做鱼香肉丝")
        say(s2, "我有两百克猪里脊")
        say(s2, "再加点冬笋")
        say(s2, "开始备菜吧")
        self.assertIn("冬笋", {t.ingredient for t in s2.prep.tasks})

    def test_11_seasoning_prep_tasks_present_before_cooking(self):
        """开火前的姜、蒜、泡椒、葱花准备任务不能缺。"""
        s = begun()
        names = {t.ingredient for t in s.prep.tasks if t.kind == "seasoning_prep"}
        for required in ("姜末", "蒜末", "葱花"):
            self.assertIn(required, names)
        self.assertTrue(any("泡椒" in n for n in names))
        stages = [t.stage for t in s.prep.tasks]
        last_processing = max(i for i, st in enumerate(stages)
                              if st == "INGREDIENT_PROCESSING")
        first_marinade = min(i for i, st in enumerate(stages)
                             if st == "MARINATING")
        self.assertLess(last_processing, first_marinade)

    def test_12_soak_before_weigh_and_not_repeated(self):
        """木耳先泡发、再称沥水重量，后续不重复要求泡发。"""
        s = begun()
        tasks = s.prep.tasks
        soak = [t for t in tasks if t.kind == "soak" and t.ingredient == "水发黑木耳"]
        self.assertEqual(len(soak), 1)
        side = next(t for t in tasks
                    if t.ingredient == "水发黑木耳" and t.kind == "side")
        self.assertLess(tasks.index(soak[0]), tasks.index(side))
        self.assertLess(tasks.index(soak[0]), tasks.index(side))

    def test_13_no_cross_dish_or_cross_container_merge(self):
        """不同菜品、不同阶段（腌料碗 / 调味汁碗）不合并。"""
        s = begun(weight="我有两百克猪里脊",
                  dishes=("我想做鱼香肉丝", "再做一个西红柿炒鸡蛋"))
        self.assertEqual(len(s.dish_names), 2)
        for g in s.prep.groups:
            tasks = s.prep.group_tasks(g)
            dishes = {t.dish_name for t in tasks}
            self.assertEqual(len(dishes), 1, f"{g.group_id} 混了菜品: {dishes}")
            stages = {t.stage for t in tasks}
            self.assertEqual(len(stages), 1, f"{g.group_id} 混了阶段: {stages}")

    def test_14_grouping_disabled_restores_one_by_one(self):
        """关闭分组后回到逐项指导，旧流程仍可用。"""
        s = begun(grouping={"enabled": False})
        for g in s.prep.groups:
            self.assertEqual(len(g.task_ids), 1)
        done_before = s.prep.done_count()
        say(s, "好了")
        self.assertEqual(s.prep.done_count(), done_before + 1)

    def test_15_query_then_continue_keeps_progress(self):
        """临时提问后能接着原进度，不跳步。"""
        s = begun()
        at_processing(s)
        gid = s.prep.current_group().group_id
        say(s, "白糖放多少？")
        self.assertEqual(s.prep.current_group().group_id, gid)
        say(s, "好了")
        self.assertNotEqual(s.prep.current_group().group_id, gid)


if __name__ == "__main__":
    unittest.main(verbosity=2)