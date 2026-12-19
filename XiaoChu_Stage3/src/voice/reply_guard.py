#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第九阶段第四次修订：LLM 回复的阶段约束（回复闸门）。

设计原则
- 只拦「立刻执行」的操作指令，不按关键词一刀切：
  讲原理、解释原因、预览后续步骤都允许说，甚至允许出现「开火」「焯水」这些词。
- 判定依据三件事同时成立：出现执行动作 + 祈使语气 + 没有「以后/等…再」这类
  未来或讲解标记。任何一条不成立就放行。
- 流式场景必须在句子进入播放器之前校验；复用 SentenceSplitter 分句，
  不额外请求大模型，延迟只有正则匹配的微秒级开销。
- 被拦下时用当前真实未完成项生成一句简短引导，不重复、不啰嗦。
"""
from __future__ import annotations

import re
from typing import Any, List, Optional

# 执行动作：真正会改变锅里状态的动作
EXEC_VERBS = (
    "开火", "点火", "打火", "起锅", "下锅", "焯水", "焯一下", "翻炒", "翻面",
    "爆香", "煸炒", "煎", "炸", "炖", "焖", "收汁", "盛出", "装盘",
    "烧热", "热锅", "倒油", "放油", "加油", "转小火", "转大火", "转中火",
    "关火", "盖盖", "上汽", "水开", "油热",
)

# 祈使/立即语气：现在就要做的口吻
IMMEDIATE_CUES = (
    "现在", "马上", "立刻", "直接", "这就", "先来", "可以开始", "就开始",
    "开始吧", "动手", "把锅", "锅烧", "起锅",
)

# 未来/讲解标记：出现这些词说明不是「马上执行」
SOFT_MARKERS = (
    "以后", "之后", "等", "待", "下一步", "接下来会", "到时候", "完成后",
    "准备好了再", "最后才", "再开始", "稍后", "一会儿", "先别", "不要",
    "不能", "还没", "暂时不", "原理", "为什么", "是因为", "叫做", "称为",
    "一般", "通常", "如果", "需要", "适合", "注意", "技巧", "区别",
    "作用是", "目的是", "步骤是", "顺序是", "会先", "一般会", "理论上",
    "说明", "指的是", "指的是把", "意思是",
)

# 中文里常见的「把…下锅」结构
PUT_PATTERN = re.compile(r"(把|将|往)[^。！？]{0,20}(" +
                         "|".join(re.escape(v) for v in EXEC_VERBS) + ")")


def _has_any(text: str, words) -> bool:
    return any(w in text for w in words)


class ReplyStageGuard:
    """一轮回复的闸门：备菜未完成时过滤「立刻开火」类句子。

    pending_provider 返回当前未完成项的中文短句列表；
    current_hint 返回当前应该在做什么（例如「先称250克猪里脊」）。
    """

    def __init__(self, pending_provider, current_hint=None) -> None:
        self._pending = pending_provider
        self._hint = current_hint
        self.blocked_count = 0
        self._said_guidance = False
        self.replaced: List[str] = []

    # ------------------------------------------------------------ 判定
    def active(self) -> bool:
        """只有「备菜中且清单没过」才需要约束回复内容。"""
        try:
            pending = list(self._pending() or [])
        except Exception:
            return False
        return bool(pending)

    @staticmethod
    def is_execution(sentence: str) -> bool:
        """判断一句话是不是「立即执行」指令（而非讲解/预览）。"""
        s = (sentence or "").strip()
        if not s:
            return False
        if not _has_any(s, EXEC_VERBS) and not PUT_PATTERN.search(s):
            return False
        # 讲解或未来时态：放行
        if _has_any(s, SOFT_MARKERS):
            return False
        # 否定句：放行（「先不要开火」本身是正确引导）
        if re.search(r"(不|别|先别|不要)\s*[^。！？]{0,4}(" +
                     "|".join(re.escape(v) for v in EXEC_VERBS) + ")", s):
            return False
        # 疑问句：用户在问，不是模型在下指令
        if s.endswith(("？", "?")):
            return False
        # 强祈使：现在/马上/直接把… + 执行动作
        if _has_any(s, IMMEDIATE_CUES) or PUT_PATTERN.search(s):
            return True
        # 无标记的短句「开火。」「焯水两分钟。」也按指令处理
        return len(s) <= 20

    # ------------------------------------------------------------ 引导语
    def guidance(self) -> str:
        """用当前真实未完成项生成一句简短引导（整轮只说一次）。"""
        pending = list(self._pending() or [])
        if not pending:
            return ""
        head = "现在还不能开火，" + "；".join(pending[:3]) + "。"
        hint = ""
        if self._hint is not None:
            try:
                hint = (self._hint() or "").strip()
            except Exception:
                hint = ""
        if hint:
            head += hint if hint.endswith("。") else hint + "。"
        return head

    # ------------------------------------------------------------ 文本闸门
    def guard_text(self, text: str) -> str:
        """非流式：整段按句过滤。"""
        if not text or not self.active():
            return text
        out: List[str] = []
        for sentence in re.split(r"(?<=[。！？!?])", text):
            guarded = self.guard_sentence(sentence)
            if guarded:
                out.append(guarded)
        return "".join(out).strip()

    def guard_sentence(self, sentence: str) -> Optional[str]:
        """流式：一句话进播放器之前调用。返回 None 表示这句不要播。"""
        if not sentence:
            return sentence
        if not self.active():
            return sentence
        if not self.is_execution(sentence):
            return sentence
        self.blocked_count += 1
        self.replaced.append(sentence.strip())
        if self._said_guidance:
            return None              # 已经给过引导，后面的执行指令直接丢弃
        self._said_guidance = True
        return self.guidance()


__all__ = ["ReplyStageGuard", "EXEC_VERBS", "SOFT_MARKERS"]