#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第八阶段：烹饪会话编排层（结构化记忆 + 状态块隔离）。

设计原则
- 不改动第七阶段已验证的 ConversationManager：只做子类扩展，
  默认参数下原有语音链路行为完全一致；
- 规则轨道先跑（CookingSession.ingest），把确定的事实立刻落进状态；
  LLM 只负责语言表达和补充规则抓不到的语义，避免把记忆交给聊天历史；
- 每轮把结构化状态摘要作为额外 system 消息注入，历史超过 10 轮也不会丢；
- LLM 回复末尾的 [[STATE]] JSON 由 StateBlockFilter 剥离，
  永远不会进入 TTS，也永远不会出现在文字测试的打印内容里；
- 补丁统一走 CookingSession.apply_patch 的安全闸门（非法阶段迁移、
  过敏/禁用食材的替代都会被拒绝）。

用法（文字测试，不启动麦克风）：
    python tools/cooking_chat.py
语音链路：把 ConversationManager 换成 CookingConversation 即可，
reply()/reply_stream() 签名保持一致。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional

try:  # 包内导入
    from .cooking_session import (CookingSession, StateBlockFilter,
                                  strip_state_block)
    from .conversation_manager import (ConversationManager, ReplyResult,
                                       StreamReplyResult)
    from .llm_client import LLMError
    from .sentence_splitter import SentenceSplitter
except ImportError:  # 直接运行脚本
    from cooking_session import (CookingSession, StateBlockFilter,
                                 strip_state_block)
    from conversation_manager import (ConversationManager, ReplyResult,
                                      StreamReplyResult)
    from llm_client import LLMError
    from sentence_splitter import SentenceSplitter

DEFAULT_STATE_FILE = "output/voice/cooking_state.json"


class _FilteringSpeaker:
    """包在真实 StreamSpeaker 外面，把 [[STATE]] 块从增量流里剥掉。

    ConversationManager.reply_stream() 只依赖 begin/feed_delta/finish，
    因此这个包装器不需要改动任何已验收代码。
    """

    def __init__(self, inner: Any, guard: Any = None,
                 post_text: str = "") -> None:
        self.inner = inner
        self.flt = StateBlockFilter()
        self.patch: Optional[Dict[str, Any]] = None
        # 阶段闸门：在句子进入播放器之前校验，不额外请求大模型
        self.guard = guard
        self.splitter = SentenceSplitter()
        # 材料确认节点的追问：主回答播完后接着播（同一轮，不加 LLM 请求）
        self.post_text = post_text
        self.guarded: list = []

    # -- 代理 ---------------------------------------------------------
    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    # -- 协议 ---------------------------------------------------------
    def begin(self) -> None:
        self.flt = StateBlockFilter()
        self.patch = None
        self.splitter = SentenceSplitter()
        self.guarded = []
        self.inner.begin()

    def _emit(self, text: str) -> None:
        """按句过闸门：被拦下的句子换成当前未完成项引导。"""
        if not text:
            return
        if self.guard is None or not self.guard.active():
            self.guarded.append(text)
            self.inner.feed_delta(text)
            return
        for sentence in self.splitter.feed(text):
            out = self.guard.guard_sentence(sentence)
            if out:
                self.guarded.append(out)
                self.inner.feed_delta(out)

    def feed_delta(self, delta: str) -> None:
        visible = self.flt.feed(delta or "")
        self._emit(visible)

    def finish(self) -> Any:
        tail, patch = self.flt.finish()
        if tail:
            self._emit(tail)
            if self.guard is not None and self.guard.active():
                rest = self.splitter.flush()
                if rest:
                    out = self.guard.guard_sentence(rest)
                    if out:
                        self.inner.feed_delta(out)
            else:
                self.splitter.flush()
        if self.post_text:
            self.guarded.append(self.post_text)
            self.inner.feed_delta(self.post_text)
            self.post_text = ""
        self.patch = patch
        return self.inner.finish()

    def abort(self) -> None:
        if hasattr(self.inner, "abort"):
            self.inner.abort()


class CookingConversation(ConversationManager):
    """多轮对话 + 烹饪结构化状态。接口与 ConversationManager 兼容。"""

    def __init__(
        self,
        session: Optional[CookingSession] = None,
        state_file: str = DEFAULT_STATE_FILE,
        config_path: Optional[str] = None,
        client: Any = None,
    ) -> None:
        super().__init__(config_path=config_path, client=client)
        state_path = Path(state_file)
        if not state_path.is_absolute():
            state_path = self._root / state_path
        self.state_file = state_path
        self.session = session or CookingSession(state_file=str(state_path))
        try:
            from .xc_guide import Guide
        except ImportError:
            from xc_guide import Guide
        self.xc = Guide(state_path.with_suffix(".xc16.sqlite3"))


    # ------------------------------------------------------------ 组装
    def build_messages(self, user_text: str):
        """在 system prompt 之后插入结构化状态，优先级高于聊天历史。"""
        msgs = super().build_messages(user_text)
        try:
            from .language_state import current as _cur, language_directive
        except ImportError:
            from language_state import current as _cur, language_directive
        msgs.insert(1, {"role": "system",
                        "content": language_directive(_cur().lang)})
        state = self.session.summary()
        if state:
            msgs.insert(1, {
                "role": "system",
                "content": (state + "\n\n以上是本轮之前已经确认的结构化状态，"
                            "优先级高于聊天历史。不要重复询问已确认的信息，"
                            "不要把这整段内容读出来。"),
            })
        pos = 2 if state else 1
        idx = self.session.recipe_index()
        if idx:
            msgs.insert(pos, {
                "role": "system",
                "content": (
                    idx + "\n\n播报纪律：用户只是选菜、报重量、改重量时，"
                    "不要主动报任何克数、毫升数或调料清单；只有用户明确问到"
                    "某样东西才给那一项的数值，问到完整配方才给全部。"),
            })
            pos += 1
        focus = self.session.format_recipe_focus(user_text)
        if focus:
            msgs.insert(pos, {
                "role": "system",
                "content": ("以下是用户本次问到范围的配方数值，由 Python 确定性"
                            "换算，直接引用，不要重新计算，不要扩展成完整清单：\n"
                            + focus),
            })
        msgs.insert(1, {"role":"system", "content": self.xc.directive(_cur().lang == "en")})
        if __package__:
            from .xc_labels import quantity_directive
        else:
            from xc_labels import quantity_directive
        amount_hint = quantity_directive(user_text, _cur().lang == "en")
        if amount_hint:
            msgs.insert(1, {"role":"system", "content": amount_hint})
        return msgs

    # ------------------------------------------------------------ 非流式
    def _xc_reply(self, user_text, speaker=None):
        from types import SimpleNamespace
        try:
            from .language_state import current
        except ImportError:
            from language_state import current
        try:
            from .xc_semantics import Interpreter
        except ImportError:
            from xc_semantics import Interpreter
        start = time.monotonic()
        parser = Interpreter(self.client)
        text = self.xc.turn(user_text, current().lang == "en", self.session, parser)
        if parser.called:
            self.request_count += 1
            self.total_prompt_tokens += parser.prompt_tokens
            self.total_completion_tokens += parser.completion_tokens
            print(f"[nlu] DeepSeek route={parser.route} elapsed={parser.elapsed:.2f}s "
                  f"error={parser.error or '-'}", flush=True)
        if text is None:
            return None
        local = max(0.0, time.monotonic() - start - parser.elapsed)
        self.xc.last = text
        self.session.note_assistant_reply(text)
        self.session.end_turn()
        self._turns.append(_turn(user_text, text))
        fields = dict(text=text, elapsed_s=parser.elapsed, local_gen_s=local, no_llm=not parser.called,
                      prompt_tokens=parser.prompt_tokens, completion_tokens=parser.completion_tokens,
                      total_tokens=parser.prompt_tokens+parser.completion_tokens, nlu_route=parser.route,
                      first_delta_s=0.0, first_voice_s=0.0, first_voice_content_s=0.0,
                      error_kind=parser.error, http_status=None if parser.error else 200,
                      fallback=bool(parser.error), facts=self.xc.facts,
                      patch={}, state_summary=self.session.summary(),
                      guard_blocked=0, guard_replaced=[], confirm_suffix="")
        if speaker is None:
            result = ReplyResult(text=text, elapsed_s=0.0)
            for k, v in fields.items():
                setattr(result, k, v)
            return result
        speaker.begin()
        try:
            speaker.feed_delta(text)
            stats = speaker.finish()
        except BaseException:
            if hasattr(speaker, "abort"):
                speaker.abort()
            raise
        fields.update(stream=stats, sentences=getattr(stats, "sentences", []),
                      first_voice_s=getattr(stats, "first_voice_s", 0.0),
                      first_voice_content_s=getattr(stats, "first_voice_content_s", 0.0))
        return SimpleNamespace(**fields)

    def reply(self, user_text: str) -> ReplyResult:
        """文字模式一轮：规则抽取 -> LLM -> 状态块剥离 -> 补丁合并。"""
        user_text = (user_text or "").strip()
        if not user_text:
            return ReplyResult(text=self.fallback_for("empty_input"),
                               fallback=True, error_kind="empty_input")

        local = self._xc_reply(user_text)
        if local is not None:
            return local
        facts = self.session.ingest(user_text)
        self.xc.sync(self.session)
        # 正常烹饪对话一律交给 DeepSeek：不再有备菜指令短路、
        # 也不再用本地模板代替“完整配方”这类自然语言请求。
        messages = self.build_messages(user_text)
        t0 = time.monotonic()
        try:
            result = self.client.chat(messages)
        except LLMError as exc:
            self.error_count += 1
            self.session.end_turn()
            out = ReplyResult(
                text=self.fallback_for(exc.kind),
                elapsed_s=round(time.monotonic() - t0, 3),
                error_kind=exc.kind, http_status=exc.status, fallback=True,
            )
            out.facts = facts
            out.patch = {}
            out.state_summary = self.session.summary()
            return out

        visible, patch = strip_state_block(result.text)
        # 备菜未完成时，先把「立刻开火」类句子换成当前未完成项引导
        guard = self.session.reply_guard()
        if guard.active():
            visible = guard.guard_text(visible)
        applied = self.session.apply_patch(patch, user_text)
        self.xc.sync(self.session)
        self.session.note_assistant_reply(visible)
        self.session.end_turn()

        # 历史里只存"能朗读的文本"，避免状态 JSON 反过来污染后续上下文
        self._turns.append(_turn(user_text, visible))
        self.total_prompt_tokens += result.prompt_tokens
        self.total_completion_tokens += result.completion_tokens
        self.request_count += 1

        out = ReplyResult(
            text=visible,
            elapsed_s=result.elapsed_s,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            total_tokens=result.total_tokens,
            http_status=getattr(result, "http_status", 200),
        )
        out.facts = facts
        out.patch = applied
        out.state_summary = self.session.summary()
        suffix = self._confirm_suffix(facts, applied)
        if suffix:
            visible = visible.rstrip() + suffix
        out.guard_blocked = guard.blocked_count
        out.guard_replaced = list(guard.replaced)
        out.confirm_suffix = suffix
        return out

    def _confirm_suffix(self, facts: Dict[str, Any],
                        applied: Dict[str, Any]) -> str:
        """材料确认节点：刚选完菜、还没开始备菜时自然追问一次。

        - 本地没有配方 → 正常指导，不追问菜名（交给 DeepSeek 的常识）；
        - 用户已明确表示开始备菜 / 已问过 → 不重复追问。
        """
        s = self.session
        try:
            from .cooking_session import Stage
        except ImportError:
            from cooking_session import Stage
        if s.ready_for_preparation:
            return ""
        if s.current_stage != Stage.PREPARATION or not s.dishes:
            return ""
        merged = dict(facts or {})
        merged.update(applied or {})
        # 本地无配方不再追加任何提示语：交给 DeepSeek 用烹饪常识自然指导。
        # dish_uncertain 仅留作调试事实，不播报、不要求用户确认菜名。
        # 材料介绍与“要不要开始备菜”交给 DeepSeek 按上下文自然决定
        return ""

    # ------------------------------------------------------------ 流式
    def reply_stream(self, user_text: str, speaker: Any):
        """语音模式一轮：状态块边流边剥离，补丁在播放结束后合并。"""
        user_text = (user_text or "").strip()
        local = self._xc_reply(user_text, speaker)
        if local is not None:
            return local
        facts = self.session.ingest(user_text)
        self.xc.sync(self.session)
        # 流式链路同样每轮都调用 DeepSeek，不再走本地备菜模板。
        suffix = self._confirm_suffix(facts, {})
        wrapper = _FilteringSpeaker(speaker, guard=self.session.reply_guard(),
                                    post_text=suffix)

        result = super().reply_stream(user_text, wrapper)

        applied = self.session.apply_patch(wrapper.patch, user_text)
        self.xc.sync(self.session)
        visible = ("".join(wrapper.guarded) or wrapper.flt.visible or "").strip()
        self.session.note_assistant_reply(visible)
        if visible:
            result.text = visible
            # super() 写入的是带状态块的原文，这里替换成可朗读文本
            for turn in reversed(self._turns):
                if turn.user == user_text:
                    turn.assistant = visible
                    break
        self.session.end_turn()

        # 附带字段（dataclass 未声明，动态挂载，不影响既有读取方）
        result.facts = facts
        result.patch = applied
        result.state_summary = self.session.summary()
        if wrapper.guard is not None:
            result.guard_blocked = wrapper.guard.blocked_count
            result.guard_replaced = list(wrapper.guard.replaced)
        return result

    # ------------------------------------------------------------ 辅助
    def reset(self) -> int:
        """清空对话历史与烹饪状态（保留 system prompt 与模型配置）。"""
        self.xc.reset()
        dropped = self.clear()
        self.session = CookingSession(state_file=str(self.state_file))
        return dropped

    def state(self) -> Dict[str, Any]:
        return self.session.to_dict()


def _turn(user: str, assistant: str):
    """延迟导入 Turn，兼容两种导入路径。"""
    try:
        from .conversation_manager import Turn
    except ImportError:
        from conversation_manager import Turn
    return Turn(user=user, assistant=assistant)