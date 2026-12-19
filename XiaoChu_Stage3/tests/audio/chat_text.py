#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""纯文字多轮对话测试程序（不碰麦克风、不碰音箱、不碰摄像头）。

用途：在启动真人语音闭环之前，先验证「上下文记忆 + 大模型回复」是否正常。

用法（在你手动打开、且已 export DEEPSEEK_API_KEY 的终端里）：
    cd /home/sunrise/Chinese-Cooking-Assistant
    .venv_voice/bin/python tests/audio/chat_text.py

命令：
    /clear    清空对话历史（保留 system prompt）
    /history  查看当前保留的历史轮数
    /stats    查看 token 与错误统计
    /quit     退出（也可 Ctrl+C / Ctrl+D）

注意：每输入一条消息 = 一次真实的付费 API 请求。别拿它做批量压测。
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.voice.conversation_manager import ConversationManager  # noqa: E402


def _hr() -> None:
    print("-" * 58)


def main() -> int:
    print("=== 文字多轮对话测试（DeepSeek）===")
    mgr = ConversationManager()
    print(f"[config] model={mgr.client.model}  url={mgr.client.url}")
    print(f"[config] 思考模式={mgr.client.thinking}  历史上限={mgr.history_turns} 轮")
    if not mgr.client.has_key():
        print("[key] 未检测到环境变量 DEEPSEEK_API_KEY。")
        print("      请在你手动打开的终端里先执行：")
        print("        export DEEPSEEK_API_KEY='你的key'")
        print("      再重新运行本程序。本程序不会去寻找或读取任何密钥文件。")
        return 2
    print("[key] 已检测到 DEEPSEEK_API_KEY（不显示内容）")
    print("输入内容开始对话；/clear /history /stats /quit 为命令。")
    _hr()

    while True:
        try:
            line = input("你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[exit] 再见")
            return 0

        if not line:
            continue
        if line in ("/quit", "/exit", "/q"):
            print("[exit] 再见")
            return 0
        if line == "/clear":
            n = mgr.clear()
            print(f"[clear] 已清空 {n} 轮历史（system prompt 保留）")
            continue
        if line == "/history":
            print(f"[history] 当前保留 {mgr.turn_count}/{mgr.history_turns} 轮")
            for i, t in enumerate(mgr.history(), 1):
                print(f"  {i}. 用户：{t['user']}")
                print(f"     助手：{t['assistant']}")
            continue
        if line == "/stats":
            s = mgr.stats()
            print(f"[stats] 请求 {s['requests']} 次，错误 {s['errors']} 次，"
                  f"输入 {s['prompt_tokens']} tok，输出 {s['completion_tokens']} tok，"
                  f"合计 {s['total_tokens']} tok")
            continue

        r = mgr.reply(line)
        if r.fallback:
            print(f"助手（兜底/{r.error_kind}）> {r.text}")
        else:
            print(f"助手 > {r.text}")
        print(f"       [耗时 {r.elapsed_s:.2f}s | 输入 {r.prompt_tokens} tok | "
              f"输出 {r.completion_tokens} tok | 历史 {mgr.turn_count} 轮]")
        _hr()


if __name__ == "__main__":
    sys.exit(main())