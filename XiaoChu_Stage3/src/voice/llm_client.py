#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DeepSeek 大模型客户端 —— 纯 Python 标准库实现（无第三方依赖）。

设计要点
- 只用 urllib.request + json + ssl，不引入 requests/openai 等框架；
- 密钥只在发请求的瞬间从环境变量 DEEPSEEK_API_KEY 读取，不落盘、不打印、
  不写入日志；异常信息统一经 _redact() 兜底抹除；
- 所有失败归一化为 LLMError(kind=...)，由上层用本地提示语兜底，
  绝不让语音闭环崩溃。

错误分类 kind：
    missing_key / network / timeout / auth / payment /
    rate_limit / server / bad_response / empty_reply

自检（不产生推理费用）：
    python -m src.voice.llm_client --check      # 只看配置与密钥是否存在
    python -m src.voice.llm_client --models     # GET /models，免费，列出可用模型
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "llm.yaml"
ENV_KEY = "DEEPSEEK_API_KEY"

# 传输函数签名：(Request, timeout) -> (status_code, body_bytes)
Transport = Callable[[urllib.request.Request, float], Tuple[int, bytes]]


def _redact(text: str) -> str:
    """兜底：若文本里混入了密钥，替换掉。正常路径不会走到这里。"""
    key = os.environ.get(ENV_KEY, "").strip()
    if key and key in text:
        text = text.replace(key, "***")
    return text


class LLMError(Exception):
    """所有大模型调用失败的统一出口。detail 不含密钥。"""

    def __init__(self, kind: str, detail: str = "", status: Optional[int] = None):
        self.kind = kind
        self.status = status
        self.detail = _redact(str(detail))[:300]
        super().__init__(f"{kind}: {self.detail}")


@dataclass
class ChatResult:
    text: str
    elapsed_s: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model: str = ""
    finish_reason: str = ""
    http_status: int = 200


@dataclass
class StreamResult:
    """流式对话的统计。时间戳均相对「请求发出」时刻（秒）。"""

    text: str
    elapsed_s: float                     # 请求发出 -> 流结束
    first_delta_s: Optional[float] = None  # 首个文字增量到达时刻
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model: str = ""
    finish_reason: str = ""
    http_status: int = 200


def _urlopen_transport(req: urllib.request.Request, timeout: float) -> Tuple[int, bytes]:
    """默认传输：HTTPError 也当成正常响应返回，由上层统一分类。"""
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:          # 4xx/5xx：读 body 供定位
        try:
            return int(exc.code), exc.read()
        finally:
            exc.close()


def _extract_error_text(raw: str) -> str:
    """把 API 的错误响应压成一行短描述。"""
    try:
        data = json.loads(raw)
        err = data.get("error") or {}
        msg = err.get("message") if isinstance(err, dict) else None
        if msg:
            return str(msg)[:200]
    except Exception:
        pass
    return raw.strip()[:200] or "(空响应)"


class DeepSeekClient:
    """DeepSeek 对话客户端；配置来自 config/llm.yaml。"""

    _STATUS_KIND = {401: "auth", 402: "payment", 429: "rate_limit"}

    def __init__(
        self,
        config_path: Optional[str] = None,
        transport: Optional[Transport] = None,
    ):
        cfg_path = Path(config_path) if config_path else DEFAULT_CONFIG
        with open(cfg_path, "r", encoding="utf-8") as f:
            full = yaml.safe_load(f) or {}
        cfg: Dict[str, Any] = full.get("llm", {}) or {}

        self.base_url = str(cfg.get("base_url", "https://api.deepseek.com")).rstrip("/")
        self.endpoint = str(cfg.get("endpoint", "/chat/completions"))
        self.model = str(cfg.get("model", "deepseek-flash"))
        self.timeout_s = float(cfg.get("timeout_s", 20.0))
        self.max_tokens = int(cfg.get("max_tokens", 200))
        self.temperature = float(cfg.get("temperature", 0.7))
        self.thinking = cfg.get("thinking")          # 原样透传，如 {"type": "disabled"}
        self.max_retries = max(0, int(cfg.get("max_retries", 1)))
        self.retry_backoff_s = float(cfg.get("retry_backoff_s", 0.8))
        # 流式时请求 usage 统计（DeepSeek 支持 stream_options.include_usage）
        self.stream_options = bool(cfg.get("stream_options", True))
        self._transport: Transport = transport or _urlopen_transport

    # ---------------------------------------------------------------- 基础
    @property
    def url(self) -> str:
        return self.base_url + self.endpoint

    @staticmethod
    def has_key() -> bool:
        """只回答有没有，从不返回值本身。"""
        return bool(os.environ.get(ENV_KEY, "").strip())

    def _key(self) -> str:
        key = os.environ.get(ENV_KEY, "").strip()
        if not key:
            raise LLMError("missing_key", f"环境变量 {ENV_KEY} 未设置")
        return key

    # ---------------------------------------------------------------- 发送
    def _send(self, req: urllib.request.Request, timeout: float) -> Tuple[int, bytes]:
        attempts = self.max_retries + 1
        last: Optional[LLMError] = None
        for i in range(attempts):
            try:
                return self._transport(req, timeout)
            except socket.timeout as exc:
                last = LLMError("timeout", f"请求超时 {timeout:.1f}s: {exc}")
            except urllib.error.URLError as exc:
                reason = getattr(exc, "reason", exc)
                if isinstance(reason, socket.timeout):
                    last = LLMError("timeout", f"连接超时 {timeout:.1f}s")
                else:
                    last = LLMError("network", f"网络错误: {reason}")
            except OSError as exc:
                last = LLMError("network", f"网络错误: {exc}")
            if i + 1 < attempts:
                time.sleep(self.retry_backoff_s)
        raise last or LLMError("network", "未知网络错误")

    # ---------------------------------------------------------------- 对话
    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout_s: Optional[float] = None,
    ) -> ChatResult:
        """一次非流式对话请求。失败抛 LLMError。"""
        key = self._key()
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
        }
        if self.thinking:
            payload["thinking"] = self.thinking

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {key}",
            },
        )
        timeout = self.timeout_s if timeout_s is None else timeout_s
        t0 = time.monotonic()
        status, raw = self._send(req, timeout)
        elapsed = time.monotonic() - t0
        return self._parse(status, raw, elapsed)

    def _parse(self, status: int, raw: bytes, elapsed: float) -> ChatResult:
        text_body = raw.decode("utf-8", "replace") if raw else ""

        if status >= 400:
            kind = self._STATUS_KIND.get(status)
            if kind is None:
                kind = "server" if status >= 500 else "bad_response"
            raise LLMError(kind, f"HTTP {status}: {_extract_error_text(text_body)}", status)

        try:
            data = json.loads(text_body)
        except Exception as exc:  # noqa: BLE001
            raise LLMError("bad_response", f"响应不是合法 JSON: {exc}", status)

        choices = data.get("choices") or []
        if not choices:
            raise LLMError("bad_response", "响应缺少 choices", status)
        choice = choices[0] or {}
        message = choice.get("message") or {}
        content = (message.get("content") or "").strip()
        if not content:
            raise LLMError("empty_reply", "模型返回空内容", status)

        usage = data.get("usage") or {}
        return ChatResult(
            text=content,
            elapsed_s=round(elapsed, 3),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            total_tokens=int(usage.get("total_tokens") or 0),
            model=str(data.get("model") or self.model),
            finish_reason=str(choice.get("finish_reason") or ""),
            http_status=status,
        )

    # ---------------------------------------------------------------- 流式
    def _open_stream(self, req: urllib.request.Request, timeout: float,
                     stream_transport=None):
        """打开 SSE 流。HTTP 错误在此统一分类。"""
        try:
            if stream_transport is not None:
                return stream_transport(req, timeout)
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            try:
                raw = exc.read()
            finally:
                exc.close()
            kind = self._STATUS_KIND.get(exc.code) or (
                "server" if exc.code >= 500 else "bad_response")
            raise LLMError(
                kind,
                f"HTTP {exc.code}: {_extract_error_text(raw.decode('utf-8', 'replace'))}",
                exc.code,
            )

    def chat_stream(
        self,
        messages: List[Dict[str, str]],
        on_delta: Optional[Callable[[str], None]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout_s: Optional[float] = None,
        stream_transport=None,
    ) -> StreamResult:
        """流式对话（SSE 增量读取）。

        on_delta(str) 在每个文字增量到达时被调用（调用线程内同步执行）。
        返回 StreamResult：text 为拼接后的完整回答，first_delta_s 为首个
        增量到达时刻（相对请求发出）。失败抛 LLMError；若失败前已收到
        部分文字，text 字段不可用（异常抛出），上层用已产出的句子兜底。
        """
        key = self._key()
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
        }
        if self.stream_options:
            payload["stream_options"] = {"include_usage": True}
        if self.thinking:
            payload["thinking"] = self.thinking

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Authorization": f"Bearer {key}",
            },
        )
        timeout = self.timeout_s if timeout_s is None else timeout_s
        t0 = time.monotonic()
        resp = self._open_stream(req, timeout, stream_transport)
        first_delta_s: Optional[float] = None
        parts: List[str] = []
        usage: Dict[str, Any] = {}
        finish_reason = ""
        try:
            for raw in resp:
                line = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
                line = line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except Exception:  # noqa: BLE001
                    continue
                if isinstance(chunk, dict) and chunk.get("usage"):
                    usage = chunk["usage"]
                choices = (chunk or {}).get("choices") or []
                if not choices:
                    continue
                choice = choices[0] or {}
                if choice.get("finish_reason"):
                    finish_reason = str(choice["finish_reason"])
                delta = (choice.get("delta") or {}).get("content")
                if delta:
                    if first_delta_s is None:
                        first_delta_s = time.monotonic() - t0
                    parts.append(delta)
                    if on_delta is not None:
                        on_delta(delta)
        except socket.timeout as exc:
            raise LLMError("timeout", f"流式读取超时: {exc}")
        except urllib.error.URLError as exc:
            reason = getattr(exc, "reason", exc)
            kind = "timeout" if isinstance(reason, socket.timeout) else "network"
            raise LLMError(kind, f"流式连接中断: {reason}")
        except OSError as exc:
            raise LLMError("network", f"流式连接中断: {exc}")
        finally:
            try:
                resp.close()
            except Exception:  # noqa: BLE001
                pass

        elapsed = time.monotonic() - t0
        text_out = "".join(parts).strip()
        if not text_out:
            raise LLMError("empty_reply", "流式响应没有内容")
        return StreamResult(
            text=text_out,
            elapsed_s=round(elapsed, 3),
            first_delta_s=round(first_delta_s, 3) if first_delta_s is not None else None,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            total_tokens=int(usage.get("total_tokens") or 0),
            model=str(usage.get("model") or self.model),
            finish_reason=finish_reason,
            http_status=200,
        )

    # ---------------------------------------------------------------- 诊断
    def list_models(self, timeout_s: Optional[float] = None) -> List[str]:
        """GET /models（免费，不做推理），用于验证密钥与连通性。"""
        key = self._key()
        req = urllib.request.Request(
            self.base_url + "/models",
            method="GET",
            headers={"Authorization": f"Bearer {key}", "Accept": "application/json"},
        )
        timeout = self.timeout_s if timeout_s is None else timeout_s
        status, raw = self._send(req, timeout)
        if status >= 400:
            raise LLMError("bad_response", f"HTTP {status}", status)
        data = json.loads(raw.decode("utf-8", "replace") or "{}")
        return [str(m.get("id")) for m in (data.get("data") or []) if m.get("id")]


# ---------------------------------------------------------------------- CLI
def _main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="DeepSeek 客户端自检（不做付费推理）")
    ap.add_argument("--config", default=None)
    ap.add_argument("--check", action="store_true", help="只检查配置与密钥是否存在")
    ap.add_argument("--models", action="store_true", help="GET /models（免费）")
    args = ap.parse_args(argv)

    client = DeepSeekClient(args.config)
    print(f"[config] url={client.url}")
    print(f"[config] model={client.model} max_tokens={client.max_tokens} "
          f"timeout={client.timeout_s}s thinking={client.thinking}")
    print(f"[key] DEEPSEEK_API_KEY {'已设置' if client.has_key() else '未设置'}")

    if args.check:
        return 0 if client.has_key() else 2
    if args.models:
        try:
            print(f"[models] {client.list_models()}")
        except LLMError as exc:
            print(f"[models] 失败 {exc.kind}: {exc.detail}")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(_main())