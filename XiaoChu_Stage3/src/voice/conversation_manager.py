#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""会话级短期记忆 + 大模型调用的编排层。

职责
- 独立持有 system prompt（来自 config/system_prompt.txt，不与对话历史混在一起）；
- 保留最近 N 轮完整对话（默认 10 轮），并额外按字符上限裁剪，防止上下文爆炸；
- 把「system + 历史 + 当前用户输入」组装成 messages；
- 调用 DeepSeekClient；成功才把这一轮写入历史（失败不污染上下文）；
- 任何异常都转成本地兜底话术，绝不向外抛。

第七阶段新增 reply_stream()：SSE 流式回复 -> 分句 -> 边合成边播放
（由传入的 StreamSpeaker 承担 TTS 与播放），历史记录语义与 reply() 一致。

本阶段不持久化对话内容：历史只存在进程内存里，退出即丢失。
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import yaml

try:
    from .llm_client import DeepSeekClient, LLMError
except ImportError:  # 直接运行本文件时
    from llm_client import DeepSeekClient, LLMError

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "llm.yaml"


@dataclass
class Turn:
    user: str
    assistant: str


@dataclass
class ReplyResult:
    """一轮回复的结果与指标。fallback=True 表示走的是本地兜底话术。"""

    text: str
    elapsed_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    error_kind: str = ""
    http_status: Optional[int] = None
    fallback: bool = False
    local_gen_s: float = 0.0      # 本地确定性生成耗时（无 LLM 请求时）
    no_llm: bool = False          # True = 本轮未请求大模型


@dataclass
class StreamReplyResult:
    """流式一轮回复的结果（时间均为相对本轮开始，秒）。"""

    text: str
    elapsed_s: float = 0.0
    first_delta_s: Optional[float] = None        # 首个 LLM 文字增量
    first_voice_s: Optional[float] = None        # 首段音频开始播放
    first_voice_content_s: Optional[float] = None  # 首句有效内容开始播放
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error_kind: str = ""
    http_status: Optional[int] = None
    fallback: bool = False
    local_gen_s: float = 0.0                      # 本地确定性生成耗时
    no_llm: bool = False                          # True = 本轮未请求大模型
    stream: Any = None                            # StreamSpeaker.StreamStats 原始统计
    sentences: List[Dict] = field(default_factory=list)


class ConversationManager:
    """多轮对话：system prompt + 最近 N 轮历史。"""

    def __init__(
        self,
        config_path: Optional[str] = None,
        client: Optional[DeepSeekClient] = None,
    ):
        cfg_path = Path(config_path) if config_path else DEFAULT_CONFIG
        self._root = cfg_path.resolve().parents[1]
        with open(cfg_path, "r", encoding="utf-8") as f:
            full = yaml.safe_load(f) or {}
        conv: Dict[str, Any] = full.get("conversation", {}) or {}

        self.history_turns = max(1, int(conv.get("history_turns", 10)))
        self.max_history_chars = max(200, int(conv.get("max_history_chars", 4000)))
        self.fallbacks: Dict[str, str] = dict(conv.get("fallbacks") or {})

        prompt_rel = str(conv.get("system_prompt_file", "config/system_prompt.txt"))
        prompt_path = Path(prompt_rel)
        if not prompt_path.is_absolute():
            prompt_path = self._root / prompt_path
        self.system_prompt = prompt_path.read_text(encoding="utf-8").strip()

        self.client = client or DeepSeekClient(str(cfg_path))
        self._turns: Deque[Turn] = deque(maxlen=self.history_turns)
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.request_count = 0
        self.error_count = 0

    # ---------------------------------------------------------------- 历史
    @property
    def turn_count(self) -> int:
        return len(self._turns)

    def history(self) -> List[Dict[str, str]]:
        out: List[Dict[str, str]] = []
        for t in self._turns:
            out.append({"user": t.user, "assistant": t.assistant})
        return out

    def clear(self) -> int:
        """清空对话历史，保留 system prompt。返回被清掉的轮数。"""
        n = len(self._turns)
        self._turns.clear()
        return n

    # ---------------------------------------------------------------- 组装
    @staticmethod
    def _chars(messages: List[Dict[str, str]]) -> int:
        return sum(len(m.get("content", "")) for m in messages)

    def build_messages(self, user_text: str) -> List[Dict[str, str]]:
        """system + 历史（从最旧开始按字符上限裁剪）+ 当前输入。"""
        pairs = list(self._turns)
        while True:
            msgs: List[Dict[str, str]] = [
                {"role": "system", "content": self.system_prompt}
            ]
            for t in pairs:
                msgs.append({"role": "user", "content": t.user})
                msgs.append({"role": "assistant", "content": t.assistant})
            msgs.append({"role": "user", "content": user_text})
            if self._chars(msgs) <= self.max_history_chars or not pairs:
                return msgs
            pairs.pop(0)          # 超限：丢掉最旧的一轮再试

    # ---------------------------------------------------------------- 回复
    def fallback_for(self, kind: str) -> str:
        return self.fallbacks.get(kind) or self.fallbacks.get(
            "bad_response", "抱歉，我没听清，你再说一遍。"
        )

    def reply(self, user_text: str) -> ReplyResult:
        """一轮问答。任何异常都返回兜底话术，不抛异常。"""
        user_text = (user_text or "").strip()
        if not user_text:
            return ReplyResult(text=self.fallback_for("empty_input"), fallback=True,
                               error_kind="empty_input")

        messages = self.build_messages(user_text)
        t0 = time.monotonic()
        try:
            result = self.client.chat(messages)
        except LLMError as exc:
            self.error_count += 1
            return ReplyResult(
                text=self.fallback_for(exc.kind),
                elapsed_s=round(time.monotonic() - t0, 3),
                error_kind=exc.kind,
                http_status=exc.status,
                fallback=True,
            )

        self._turns.append(Turn(user=user_text, assistant=result.text))
        self.total_prompt_tokens += result.prompt_tokens
        self.total_completion_tokens += result.completion_tokens
        self.request_count += 1
        return ReplyResult(
            text=result.text,
            elapsed_s=result.elapsed_s,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            total_tokens=result.total_tokens,
            http_status=result.http_status,
        )

    def reply_stream(self, user_text: str, speaker) -> StreamReplyResult:
        """流式一轮：SSE 增量 -> 分句 -> TTS -> 连续播放（speaker 内部完成）。

        异常语义与 reply() 一致：
        - 空输入 / LLM 失败 -> 本地兜底话术照常播放，不向外抛；
        - 流中断但已有部分句子播出 -> 继续播完已产出内容并追加兜底收尾；
        - 仅在成功时把本轮写入历史（失败不污染上下文）。
        """
        user_text = (user_text or "").strip()
        speaker.begin()
        t0 = time.monotonic()

        if not user_text:
            text = self.fallback_for("empty_input")
            speaker.feed_delta(text)
            stats = speaker.finish()
            return StreamReplyResult(
                text=text, elapsed_s=stats.elapsed_s, fallback=True,
                error_kind="empty_input", stream=stats,
                sentences=list(stats.sentences),
            )

        messages = self.build_messages(user_text)
        pt = ct = 0
        error_kind, http_status, fallback = "", None, False
        full_text = ""
        try:
            result = self.client.chat_stream(messages, on_delta=speaker.feed_delta)
            full_text = result.text
            pt, ct = result.prompt_tokens, result.completion_tokens
            self.request_count += 1
            self.total_prompt_tokens += pt
            self.total_completion_tokens += ct
        except LLMError as exc:
            self.error_count += 1
            error_kind, http_status, fallback = exc.kind, exc.status, True
            speaker.feed_delta(self.fallback_for(exc.kind))

        stats = speaker.finish()
        if not full_text.strip():
            full_text = " ".join(s["text"] for s in stats.sentences).strip()
        if fallback:
            # 失败轮不写入历史；full_text 已含兜底话术
            return StreamReplyResult(
                text=full_text,
                elapsed_s=round(time.monotonic() - t0, 3),
                first_delta_s=stats.first_delta_s,
                first_voice_s=stats.first_voice_s,
                first_voice_content_s=stats.first_voice_content_s,
                prompt_tokens=pt, completion_tokens=ct,
                error_kind=error_kind, http_status=http_status, fallback=True,
                stream=stats, sentences=list(stats.sentences),
            )

        self._turns.append(Turn(user=user_text, assistant=full_text))
        return StreamReplyResult(
            text=full_text,
            elapsed_s=round(time.monotonic() - t0, 3),
            first_delta_s=stats.first_delta_s,
            first_voice_s=stats.first_voice_s,
            first_voice_content_s=stats.first_voice_content_s,
            prompt_tokens=pt, completion_tokens=ct,
            http_status=getattr(result, "http_status", None) if full_text else None,
            stream=stats, sentences=list(stats.sentences),
        )

    # ---------------------------------------------------------------- 统计
    def stats(self) -> Dict[str, Any]:
        return {
            "turns_kept": len(self._turns),
            "history_turns_limit": self.history_turns,
            "requests": self.request_count,
            "errors": self.error_count,
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
        }
