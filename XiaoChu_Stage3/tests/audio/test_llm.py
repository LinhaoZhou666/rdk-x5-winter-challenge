#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""llm_client / conversation_manager 的离线单元测试。

关键原则：所有用例都通过注入的假 transport 完成，**不发任何真实网络请求**，
因此不会产生任何 API 费用。只有 --live 才会打一次真实请求（默认不执行）。

运行：
    cd /home/sunrise/Chinese-Cooking-Assistant
    .venv_voice/bin/python tests/audio/test_llm.py

覆盖：
- messages 组装顺序、历史裁剪（轮数 + 字符）、清空
- 正常回复与 token 解析
- 401 / 402 / 429 / 5xx / 空回复 / 非法 JSON / 超时 / 网络错误 的分类
- 异常时回落到本地兜底话术，且程序不崩
- 失败的一轮不写入历史；成功的一轮才写入
- 密钥不出现在任何异常文本或日志字段里
"""

from __future__ import annotations

import json
import os
import socket
import sys
import urllib.error
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.voice.llm_client import DeepSeekClient, LLMError  # noqa: E402
from src.voice.conversation_manager import ConversationManager  # noqa: E402

FAKE_KEY = "sk-THIS-IS-A-FAKE-TEST-KEY-0000"
CONFIG = str(PROJECT_ROOT / "config" / "llm.yaml")

_passed = 0
_failed = 0


def check(name: str, fn) -> None:
    global _passed, _failed
    try:
        fn()
        _passed += 1
        print(f"  PASS  {name}")
    except AssertionError as exc:
        _failed += 1
        print(f"  FAIL  {name}: {exc}")
    except Exception as exc:  # noqa: BLE001
        _failed += 1
        print(f"  ERROR {name}: {type(exc).__name__}: {exc}")


# ------------------------------------------------------------------ 假传输
def transport_ok(text: str = "先准备两个番茄和三个鸡蛋，家里有葱吗？",
                 pt: int = 120, ct: int = 20):
    def _t(req, timeout):
        body = {
            "id": "fake",
            "model": "deepseek-flash",
            "choices": [{"message": {"role": "assistant", "content": text},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct,
                      "total_tokens": pt + ct},
        }
        return 200, json.dumps(body, ensure_ascii=False).encode("utf-8")
    return _t


def transport_status(status: int, message: str = "boom"):
    def _t(req, timeout):
        body = {"error": {"message": message, "type": "test"}}
        return status, json.dumps(body, ensure_ascii=False).encode("utf-8")
    return _t


def transport_raw(raw: bytes, status: int = 200):
    def _t(req, timeout):
        return status, raw
    return _t


def transport_timeout(req, timeout):
    raise socket.timeout("simulated timeout")


def transport_network(req, timeout):
    raise urllib.error.URLError("simulated dns failure")


def make_client(transport) -> DeepSeekClient:
    c = DeepSeekClient(CONFIG, transport=transport)
    c.max_retries = 0            # 测试里不等待重试退避
    c.retry_backoff_s = 0.0
    return c


def make_manager(transport) -> ConversationManager:
    return ConversationManager(CONFIG, client=make_client(transport))


# ------------------------------------------------------------------ 用例
def test_config_and_prompt():
    m = make_manager(transport_ok())
    assert m.client.model == "deepseek-flash", m.client.model
    assert m.client.url == "https://api.deepseek.com/chat/completions", m.client.url
    assert m.client.thinking == {"type": "disabled"}, m.client.thinking
    assert m.history_turns == 10, m.history_turns
    assert "厨房助手" in m.system_prompt
    assert "摄像头" in m.system_prompt and "重量" in m.system_prompt


def test_messages_order():
    m = make_manager(transport_ok())
    msgs = m.build_messages("我想吃番茄炒蛋")
    assert msgs[0]["role"] == "system", msgs[0]
    assert msgs[-1] == {"role": "user", "content": "我想吃番茄炒蛋"}, msgs[-1]
    assert len(msgs) == 2, f"空历史应为 system+user 共 2 条，实际 {len(msgs)}"


def test_history_append_and_order():
    m = make_manager(transport_ok("第一句回答"))
    m.reply("第一句")
    m2 = ConversationManager(CONFIG, client=make_client(transport_ok("第二句回答")))
    m2.reply("第一句")
    m2.reply("第二句")
    msgs = m2.build_messages("第三句")
    roles = [x["role"] for x in msgs]
    assert roles == ["system", "user", "assistant", "user",
                     "assistant", "user"], roles
    assert msgs[2]["content"] == "第二句回答", msgs[2]


def test_history_limit_10_turns():
    m = make_manager(transport_ok())
    for i in range(12):
        m.reply(f"第{i}句")
    assert m.turn_count == 10, m.turn_count
    msgs = m.build_messages("最后")
    assert len(msgs) == 1 + 10 * 2 + 1, len(msgs)
    assert msgs[1]["content"] == "第2句", msgs[1]["content"]   # 12 轮保留 10 轮：第 0、1 句被裁掉
    assert msgs[-1]["content"] == "最后"


def test_history_char_limit():
    m = make_manager(transport_ok("很长" * 200))   # 每轮回答 400 字
    m.max_history_chars = 1200
    for i in range(6):
        m.reply(f"问{i}")
    msgs = m.build_messages("现在")
    total = sum(len(x["content"]) for x in msgs)
    assert total <= 1200 + len(m.system_prompt) or len(msgs) <= 3, total
    assert msgs[0]["role"] == "system"


def test_clear():
    m = make_manager(transport_ok())
    m.reply("一句")
    m.reply("两句")
    assert m.clear() == 2
    assert m.turn_count == 0
    assert len(m.build_messages("新问题")) == 2


def test_success_parse_and_tokens():
    m = make_manager(transport_ok("家里有葱吗？", pt=88, ct=12))
    r = m.reply("我想做番茄炒蛋")
    assert r.text == "家里有葱吗？", r.text
    assert not r.fallback
    assert r.prompt_tokens == 88 and r.completion_tokens == 12, r
    assert r.total_tokens == 100, r.total_tokens
    assert m.turn_count == 1


def test_payload_fields():
    seen = {}

    def _t(req, timeout):
        seen["payload"] = json.loads(req.data.decode("utf-8"))
        seen["headers"] = dict(req.headers)
        return transport_ok()(req, timeout)

    m = make_manager(_t)
    m.reply("你好")
    p = seen["payload"]
    assert p["model"] == "deepseek-flash", p
    assert p["stream"] is False, p
    assert p["thinking"] == {"type": "disabled"}, p
    assert p["messages"][0]["role"] == "system", p["messages"][0]
    assert p["max_tokens"] > 0, p
    auth = {k.lower(): v for k, v in seen["headers"].items()}["authorization"]
    assert auth == f"Bearer {FAKE_KEY}", "Authorization 头格式不对"
    print(f"        payload keys = {sorted(p.keys())}")


def test_status_mapping():
    cases = [
        (401, "auth"), (402, "payment"), (429, "rate_limit"),
        (500, "server"), (503, "server"), (400, "bad_response"),
    ]
    for status, kind in cases:
        m = make_manager(transport_status(status, f"err{status}"))
        r = m.reply("测试")
        assert r.fallback, f"{status} 应回落兜底"
        assert r.error_kind == kind, f"{status} -> {r.error_kind} != {kind}"
        assert r.http_status == status, r.http_status
        assert r.text and len(r.text) > 4, r.text
        assert m.turn_count == 0, "失败的一轮不应写入历史"


def test_timeout_and_network():
    for tr, kind in [(transport_timeout, "timeout"), (transport_network, "network")]:
        m = make_manager(tr)
        r = m.reply("测试")
        assert r.fallback and r.error_kind == kind, (r.error_kind, kind)
        assert m.turn_count == 0


def test_empty_reply():
    body = {"choices": [{"message": {"content": "   "}, "finish_reason": "stop"}]}
    m = make_manager(transport_raw(json.dumps(body).encode()))
    r = m.reply("测试")
    assert r.fallback and r.error_kind == "empty_reply", r


def test_bad_json():
    m = make_manager(transport_raw(b"<html>502 Bad Gateway</html>"))
    r = m.reply("测试")
    assert r.fallback and r.error_kind == "bad_response", r


def test_empty_input():
    m = make_manager(transport_ok())
    for bad in ("", "   ", "\n\t "):
        r = m.reply(bad)
        assert r.fallback and r.error_kind == "empty_input", repr(bad)
    assert m.turn_count == 0


def test_key_never_leaks():
    """密钥不得出现在异常文本、结果文本、stats 里。"""
    m = make_manager(transport_status(401, f"invalid key {FAKE_KEY}"))
    r = m.reply("测试")
    blob = json.dumps(
        {"reply": r.text, "err": r.error_kind, "stats": m.stats()},
        ensure_ascii=False,
    )
    assert FAKE_KEY not in blob, "回复/统计里出现了密钥"
    try:
        raise LLMError("auth", f"echo {FAKE_KEY}")
    except LLMError as exc:
        assert FAKE_KEY not in str(exc), "异常文本里出现了密钥"
        assert "***" in exc.detail, exc.detail


def test_client_no_key():
    saved = os.environ.pop("DEEPSEEK_API_KEY", None)
    try:
        c = make_client(transport_ok())
        assert c.has_key() is False
        try:
            c.chat([{"role": "user", "content": "hi"}])
            raise AssertionError("缺密钥时应抛 LLMError")
        except LLMError as exc:
            assert exc.kind == "missing_key", exc.kind
    finally:
        if saved is not None:
            os.environ["DEEPSEEK_API_KEY"] = saved


def main() -> int:
    os.environ["DEEPSEEK_API_KEY"] = FAKE_KEY   # 进程内强制假值，绝不触碰真实密钥
    print("=== llm_client / conversation_manager 离线测试（不发真实请求）===")
    tests = [
        ("配置与 system prompt", test_config_and_prompt),
        ("messages 顺序", test_messages_order),
        ("历史追加与顺序", test_history_append_and_order),
        ("历史 10 轮上限", test_history_limit_10_turns),
        ("历史字符上限", test_history_char_limit),
        ("清空历史", test_clear),
        ("正常回复与 token", test_success_parse_and_tokens),
        ("请求体字段", test_payload_fields),
        ("HTTP 状态分类", test_status_mapping),
        ("超时与网络错误", test_timeout_and_network),
        ("空回复", test_empty_reply),
        ("非法 JSON", test_bad_json),
        ("空输入", test_empty_input),
        ("密钥不外泄", test_key_never_leaks),
        ("缺密钥", test_client_no_key),
    ]
    for name, fn in tests:
        check(name, fn)

    print(f"\n结果：{_passed} 通过，{_failed} 失败，共 {_passed + _failed} 项")
    if _failed == 0:
        print("无真实 API 调用，费用为 0。")
    return 0 if _failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())