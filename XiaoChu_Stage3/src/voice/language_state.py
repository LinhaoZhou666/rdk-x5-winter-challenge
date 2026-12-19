# -*- coding: utf-8 -*-
"""language_state — 全局语言模式（中文 / 英文）与明确切换指令识别。

设计要点：
- 默认中文；只响应明确指令，不根据每句话自动猜语言，避免频繁误切换；
- 切换只改变识别/播报/回答语言，绝不触碰烹饪会话（菜品、食材重量、阶段、历史）；
- 中英两种模式下都能识别两种语言的切换指令。
"""
from __future__ import annotations

import re
import sys as _sys
import threading
from typing import Optional

DEFAULT = "zh"
SUPPORTED = ("zh", "en")

# 切换成功后的即时确认（用目标语言）
CONFIRM = {
    "zh": "好的，已切换到中文。",
    "en": "Sure, I'll speak English now.",
}

# 明确指令：中文「切换到英语/英文/中文」，英文「switch to english / chinese」
_ZH_TO_EN = re.compile(r"切换(?:到|成|至)?\s*(?:英语|英文)(?:模式)?")
_ZH_TO_ZH = re.compile(r"切换(?:到|成|至)?\s*(?:中文|汉语)(?:模式)?")
_EN_TO_EN = re.compile(r"switch\s+to\s+(?:english|en)(?:\s+mode)?\b")
_EN_TO_ZH = re.compile(r"switch\s+to\s+(?:chinese|mandarin|zh)(?:\s+mode)?\b")


def _norm(text: str) -> str:
    return (text or "").strip().lower()


class LanguageState:
    """线程安全的全局语言模式。"""

    def __init__(self, lang: str = DEFAULT) -> None:
        self._lang = lang if lang in SUPPORTED else DEFAULT
        self._lock = threading.Lock()

    @property
    def lang(self) -> str:
        return self._lang

    def set(self, lang: str) -> str:
        if lang not in SUPPORTED:
            return self._lang
        with self._lock:
            self._lang = lang
        return self._lang

    @staticmethod
    def detect_switch(text: str) -> Optional[str]:
        """命中明确切换指令时返回目标语言，否则 None。"""
        t = _norm(text)
        if not t:
            return None
        if _EN_TO_EN.search(t) or _ZH_TO_EN.search(t):
            return "en"
        if _EN_TO_ZH.search(t) or _ZH_TO_ZH.search(t):
            return "zh"
        return None

    @staticmethod
    def confirm(lang: str) -> str:
        return CONFIRM.get(lang, CONFIRM[DEFAULT])


# 每轮注入 system 的语言约束（不写进 system_prompt.txt，切换即时生效）
_DIRECTIVE = {
    "zh": (
        "【当前语言：中文】用简体中文口语回答，普通问题一到两句话。"
        "用户用英文说菜名或调料名时，按中文习惯说法作答。"
    ),
    "en": (
        "[Current language: English] Reply in natural, concise spoken English. "
        "Keep ordinary answers to one or two short sentences. Use everyday English "
        "cooking terms, and name Chinese dishes and condiments the way English "
        "speakers do, e.g. light soy sauce (生抽), dark soy sauce (老抽), "
        "sesame oil (芝麻油), Chinese cooking wine (料酒), "
        "stir-fried shredded pork with green peppers (青椒肉丝). "
        "Do not mix unnecessary Chinese into English replies; include the Chinese "
        "name only when the user asks for it."
    ),
}


def language_directive(lang: str) -> str:
    return _DIRECTIVE.get(lang, _DIRECTIVE[DEFAULT])


# 同一进程里本文件可能被两条路径各执行一次（脚本入口的 "language_state"
# 与包内导入的 "src.voice.language_state"），会各自生成一份语言状态：
# 语音切了英文，对话装配却仍读中文。这里让后加载的那条路径直接复用
# 先加载的模块对象，两条路径永远指向同一个 _GLOBAL。
_ALIASES = ("language_state", "src.voice.language_state", "voice.language_state")


def _loaded_copy():
    me = _sys.modules.get(__name__)
    for alias in _ALIASES:
        mod = _sys.modules.get(alias)
        if mod is not None and mod is not me and hasattr(mod, "_GLOBAL"):
            return mod
    return None


_prev = _loaded_copy()
if _prev is not None:
    _sys.modules[__name__] = _prev      # 本次导入也返回那份已加载的模块
    _GLOBAL = _prev._GLOBAL
else:
    # 进程内单例：语音主循环、对话装配共用同一份语言状态
    _GLOBAL = LanguageState()
    for _a in _ALIASES:
        _sys.modules.setdefault(_a, _sys.modules[__name__])


def current() -> LanguageState:
    return _GLOBAL