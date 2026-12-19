#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第八阶段文字交互测试：只打字，不启动麦克风、不播放语音。

用法：
    cd /home/sunrise/Chinese-Cooking-Assistant
    .venv_voice/bin/python tools/cooking_chat.py              # 真实 DeepSeek
    .venv_voice/bin/python tools/cooking_chat.py --offline    # 不调用 API，只验证管线

进入后直接输入中文对话；命令：
    /state   查看当前结构化烹饪状态（JSON）
    /summary 查看给模型看的状态摘要（纯文本）
    /prep    查看集中备菜任务板（第九阶段）
    /clear   清空对话历史和烹饪状态
    /help    帮助
    q        退出

密钥只从环境变量 DEEPSEEK_API_KEY 读取，程序不会打印、保存或记录它。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "voice"))

from cooking_dialogue import CookingConversation  # noqa: E402
from llm_client import ChatResult, DeepSeekClient  # noqa: E402


class OfflineClient:
    """--offline 的确定性替身：不联网，只验证规则、状态与渲染管线。"""

    model = "offline-fake"
    url = "local"

    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages, **kwargs) -> ChatResult:
        self.calls += 1
        last = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last = m.get("content", "")
                break
        text = f"离线模式：我听到了「{last}」，当前只验证状态管线。"
        return ChatResult(text=text, elapsed_s=0.0)


def safe_input(prompt: str = "") -> str:
    """安全读取一行终端输入。

    中文输入在某些终端编码组合（如 GBK 字节流进入 UTF-8 stdin）下，
    input() 会抛 UnicodeDecodeError。这里捕获后提示重新输入：
    程序不退出、烹饪会话记忆与对话历史全部保留。
    无法解码的字节序列本身不可能被还原成原文，因此不猜测、
    不静默丢弃，明确要求用户重新输入。
    """
    while True:
        try:
            return input(prompt).strip()
        except UnicodeDecodeError:
            sys.stdout.write("（上一条输入无法按当前终端编码解码，请重新输入）\n")
            sys.stdout.flush()
            continue


def _print_state(conv: CookingConversation) -> None:
    import json
    print(json.dumps(conv.state(), ensure_ascii=False, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser(description="第八阶段烹饪助手文字交互测试")
    ap.add_argument("--offline", action="store_true",
                    help="不调用 DeepSeek，只用本地替身验证管线")
    ap.add_argument("--llm-config", default="config/llm.yaml")
    ap.add_argument("--state-file", default="output/voice/cooking_state.json")
    ap.add_argument("--show-state", action="store_true",
                    help="每轮结束打印结构化状态摘要")
    ap.add_argument("--max-turns", type=int, default=0,
                    help="最多对话轮数（0=不限）")
    args = ap.parse_args()

    client = OfflineClient() if args.offline else None
    if not args.offline and not DeepSeekClient.has_key():
        print("未检测到环境变量 DEEPSEEK_API_KEY。")
        print("请在你已经 export 过密钥的终端里运行，或先用 --offline 验证管线。")
        print("  export DEEPSEEK_API_KEY='...'   # 不要贴到聊天里")
        return 2

    conv = CookingConversation(
        config_path=str(ROOT / args.llm_config),
        state_file=args.state_file,
        client=client,
    )
    print("=" * 60)
    print("中式家常菜 AI 烹饪助手 · 文字交互测试（第八阶段第一环节）")
    print(f"模式：{'offline（不调用 API）' if args.offline else 'DeepSeek ' + conv.client.model}")
    print("命令：/state /summary /prep /recipe /clear /help  q 退出")
    print("=" * 60)

    turns = 0
    while True:
        try:
            line = safe_input("\n你> ")
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            return 0
        if not line:
            continue
        low = line.lower()
        if low in ("q", "quit", "exit"):
            print("再见。")
            return 0
        if low == "/help":
            print("/state 结构化状态 JSON；/summary 模型看到的状态摘要；"
                  "/prep 备菜任务板；/clear 清空历史与状态；q 退出。")
            continue
        if low == "/state":
            _print_state(conv)
            continue
        if low == "/summary":
            print(conv.session.summary() or "（当前没有已确认的状态）")
            continue
        if low == "/prep":
            prep = conv.session.prep
            if prep is None:
                print("（备菜尚未开始。先确认用料，然后说“开始备菜吧”。）")
            else:
                import json
                print(json.dumps(prep.to_dict(), ensure_ascii=False, indent=2))
            continue
        if low == "/recipe":
            arg = line[7:].strip() if line.lower().startswith("/recipe") else ""
            txt = conv.session.format_recipe(arg or None)
            print(txt or ("（这道菜没有内置配方。AI 在对话里给的用量属于估计建议，"
                          "不会写入配方库，也不会被标注为已验证配方。）"))
            continue
        if low == "/clear":
            n = conv.reset()
            print(f"已清空：{n} 轮对话 + 烹饪状态。")
            continue

        t0 = time.monotonic()
        res = conv.reply(line)
        wall = time.monotonic() - t0
        print(f"小厨> {res.text}")
        print(f"  [耗时 {res.elapsed_s:.2f}s / 墙钟 {wall:.2f}s | "
              f"tokens {res.prompt_tokens}+{res.completion_tokens}"
              f"{' | 本地兜底' if res.fallback else ''}]")
        if getattr(res, "patch", None):
            print(f"  [状态补丁] {res.patch}")
        if args.show_state:
            print(conv.session.summary())

        turns += 1
        if args.max_turns and turns >= args.max_turns:
            print("\n达到 --max-turns，退出。")
            return 0


if __name__ == "__main__":
    sys.exit(main())