#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_visual_integration.py — 第二阶段离线集成测试。

无摄像头、无声音播放、无持续推理：
  - 意图判断: 视觉询问触发 / 日常烹饪对话不触发（中英）
  - 防误推进: 视觉事实文本 ingest 后烹饪状态零变化
  - 三轮引导: 成功(不播提示) / 三次失败(只播前两条, 收尾提示不重复) / 服务不可用
  - 换瓶: 两次识别会话独立, 无跨轮拼接
  - 进度保留: 视觉交互前后 session.summary 一致
运行: .venv_voice/bin/python tools/test_visual_integration.py
"""
from __future__ import annotations

import json
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))
sys.path.insert(0, os.path.join(BASE, "src", "voice"))

import yaml
from visual_intent import VisualIntent
from cooking_session import CookingSession
from cooking_dialogue import CookingConversation

PASS = FAIL = 0


def check(label: str, cond: bool, extra: str = "") -> None:
    global PASS, FAIL
    tag = "PASS" if cond else "FAIL"
    if cond:
        PASS += 1
    else:
        FAIL += 1
    print(f"[{tag}] {label}" + (f"  ({extra})" if extra and not cond else ""))


CFG_PATH = os.path.join(BASE, "config", "visual_assist.yaml")
with open(CFG_PATH, "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f) or {}

# ---------------------------------------------------------------- 1 意图
intent = VisualIntent(CFG_PATH)
zh_on = ["小厨，帮我看看这是什么。", "这瓶是什么调料？", "我拿的这个对吗？",
         "帮我检查一下这个。", "这瓶可以用吗？", "那这瓶呢？", "再看看这个。",
         "这瓶对吗？", "看一下这个"]
zh_off = ["接下来该切土豆丝了", "再放一点盐", "菜谱里要多少克生抽",
          "开火吧", "我吃不了辣", "番茄炒蛋怎么做", "再加一个人", "好了没问题"]
for t in zh_on:
    check(f"触发: {t}", intent.is_visual_query(t, "zh"))
for t in zh_off:
    check(f"不触发: {t}", not intent.is_visual_query(t, "zh"))
check("en 触发: what is this", intent.is_visual_query("what is this", "en"))
check("en 触发: is this the right one", intent.is_visual_query("is this the right one", "en"))
check("en 不触发: add some salt", not intent.is_visual_query("add some salt", "en"))

# ------------------------------------------------- 2 防误推进 (ingest)
STATE = os.path.join(BASE, "output", "test_visual_session_state.json")
if os.path.exists(STATE):
    os.unlink(STATE)
s = CookingSession(state_file=STATE)
s.ingest("我想做西红柿炒鸡蛋")
summary_before = s.summary()
stage_before = s.current_stage

fact_tpl = (CFG.get("fact_template", {}) or {}).get("zh", "")
fact = fact_tpl.format(name="老抽", texts="DUNKLE / SOJASAUCE",
                       conf=0.83, question="这瓶对吗？")
facts = s.ingest(fact)
nontrivial = {k: v for k, v in facts.items()
              if k not in ("text", "raw_text", "query_clauses", "query_only")}
check("视觉事实不写入烹饪事实", not nontrivial, json.dumps(nontrivial, ensure_ascii=False))
check("阶段未推进", s.current_stage == stage_before,
      f"{stage_before} -> {s.current_stage}")
check("结构化状态摘要不变", s.summary() == summary_before)

# 生抽/老抽不得互相顶替：明说拿的是老抽，不得当作已加入生抽
s.ingest("我想吃土豆炖牛肉")
b2 = s.summary()
s.ingest(fact_tpl.format(name="生抽", texts="Premium Light Soy", conf=0.9,
                         question="这个可以用吗？"))
check("识别生抽不改变已确认状态", s.summary() == b2)

# ------------------------------------------------ 3 三轮引导 (_visual_turn)
from voice_assistant import VoiceAssistant  # noqa: E402


class FakeSpeaker:
    def __init__(self):
        self.spoken = []

    def speak_text(self, text, **kw):
        self.spoken.append(text)


class FakeVision:
    def __init__(self, results, ping_ok=True):
        self.results = list(results)
        self.ping_ok = ping_ok

    def ping(self):
        return self.ping_ok

    def identify(self):
        return self.results.pop(0) if self.results else {"ok": False, "error": "no_frame"}


def make_assistant(vision):
    a = VoiceAssistant.__new__(VoiceAssistant)
    a.visual_cfg = CFG
    a._abs = lambda p: p if os.path.isabs(p) else os.path.join(BASE, p)
    a.speaker = FakeSpeaker()
    a.vision = vision
    return a


def res(matched=False, condiment=None, name_zh="", conf=0.0, evidence=None):
    return {"ok": True, "matched": matched, "condiment": condiment,
            "name_zh": name_zh, "name_en": name_zh,
            "confidence": conf,
            "evidence": evidence or [],
            "ocr_items": [{"text": "x", "confidence": conf}],
            "timing": {"det_ms": 30, "rec_ms": 60}, "elapsed_ms": 100}


# 3a 成功: 不播任何提示, 事实文本包含防误推进声明
a = make_assistant(FakeVision([res(True, "soy_dark", "老抽", 0.83,
                                      [{"ocr_text": "DUNKLE"},
                                       {"ocr_text": "SOJASAUCE"}])]))
fact, meta = a._visual_turn("这瓶对吗？")
check("识别成功返回视觉事实", bool(fact) and "老抽" in fact)
check("事实含不推进声明", "不要推进" in fact and "不代表我已经把任何调料加入" in fact)
check("事实引用用户原话", "这瓶对吗" in fact)
check("成功轮不播重试提示", a.speaker.spoken == [], str(a.speaker.spoken))
check("meta 记录一轮", len(meta["rounds"]) == 1 and meta["rounds"][0]["condiment"] == "soy_dark")

# 3b 三次失败: 只播前两条提示, 第三条为收尾(未播), 避免重复
a = make_assistant(FakeVision([res(), res(), res()]))
fact, meta = a._visual_turn("看看这是什么")
p = (CFG["prompts"]["zh"]["round1"], CFG["prompts"]["zh"]["round2"],
     CFG["prompts"]["zh"]["round3"])
check("三轮失败 fact 为空", fact is None)
check("前两轮已播报", a.speaker.spoken == [p[0], p[1]], str(a.speaker.spoken))
check("第三轮提示交由标准路径", meta.get("final_reply") == p[2])

# 3c 服务不可用: 直接收尾提示
a = make_assistant(FakeVision([], ping_ok=False))
fact, meta = a._visual_turn("这是什么")
check("服务不可用返回收尾提示", fact is None
      and meta.get("final_reply") == CFG["service_down"]["zh"])

# 3d 换瓶: 两次会话独立, 无跨轮拼接
a = make_assistant(FakeVision([res(True, "soy_light", "生抽", 0.88,
                                    [{"ocr_text": "LightSoy Sauc"}]),
                               res(True, "sesame_oil", "芝麻油", 0.86,
                                   [{"ocr_text": "STSAMEOIL"}])]))
f1, m1 = a._visual_turn("这是什么")
f2, m2 = a._visual_turn("那这瓶呢")
check("第一次识别生抽", f1 and "生抽" in f1 and len(m1["rounds"]) == 1)
check("第二次识别芝麻油", f2 and "芝麻油" in f2 and len(m2["rounds"]) == 1)
check("换瓶后不残留第一瓶证据", "LightSoy" not in f2 and "生抽" not in f2)

# -------------------------------------------- 4 对话集成(无密钥走兜底)
STATE2 = os.path.join(BASE, "output", "test_visual_conv_state.json")
if os.path.exists(STATE2):
    os.unlink(STATE2)
from llm_client import DeepSeekClient  # noqa: E402
conv = CookingConversation(state_file=STATE2,
                           config_path=os.path.join(BASE, "config", "llm.yaml"))
conv.session.ingest("我想做西红柿炒鸡蛋")
s_before = conv.session.summary()
r = conv.reply(fact)
check("视觉事实进入对话(无密钥兜底)", bool(r.text))
check("兜底不崩溃且非空", isinstance(r.text, str) and len(r.text) > 0)
check("对话后烹饪进度保留", conv.session.summary() == s_before)

# 三次失败后正常对话不受影响
r2 = conv.reply("接下来做什么")
check("失败轮之后正常对话可用", bool(r2.text))

# ------------------------------------------------------- 5 原有测试回归
print("\n--- 原有单元测试(抽样回归) ---")
import subprocess
suites = ["tests/audio/test_cooking_session.py",
          "tests/audio/test_v9r5_dialogue.py",
          "tests/audio/test_memory_revision.py",
          "tests/audio/test_recipe_revision.py"]
for t in suites:
    proc = subprocess.run([os.path.join(BASE, ".venv_voice/bin/python"), t],
                          capture_output=True, text=True, cwd=BASE, timeout=600)
    tail = (proc.stdout or proc.stderr).strip().splitlines()
    tail = " | ".join(x for x in tail[-2:] if x)
    ok = proc.returncode == 0
    check(f"原有测试 {os.path.basename(t)}", ok, tail[:120])

print(f"\n=== 结果: PASS {PASS} / FAIL {FAIL} ===")
sys.exit(1 if FAIL else 0)
