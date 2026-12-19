# -*- coding: utf-8 -*-
"""visual_intent — 判断一句话是否在请机器人"看"调料（语音触发视觉识别）。

纯规则、无 LLM、无网络：命中才调视觉服务，日常烹饪对话不误触发。
强触发词任意命中即触发；弱触发要求词组同时出现。
"""

from __future__ import annotations

import os
import re
from typing import Dict, Optional

import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_CFG = os.path.join(os.path.dirname(_HERE), "config", "visual_assist.yaml")


class VisualIntent:
    def __init__(self, config_path: Optional[str] = None) -> None:
        path = config_path or _DEFAULT_CFG
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        self.intent_cfg: Dict = cfg.get("intent", {}) or {}

    def is_visual_query(self, text: str, language: str = "zh") -> bool:
        t = (text or "").strip().lower()
        if not t:
            return False
        rules = self.intent_cfg.get(language) or self.intent_cfg.get("zh") or {}
        strong = [w.lower() for w in (rules.get("strong") or [])]
        for w in strong:
            if not w:
                continue
            if language == "en" and w == "again":
                continue  # "again" 只在 weak_pairs 里作为组合词
            if w in t:
                return True
        for pair in rules.get("weak_pairs") or []:
            if all(p.lower() in t for p in pair if p):
                return True
        return False
