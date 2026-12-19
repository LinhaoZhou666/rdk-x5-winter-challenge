#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第九阶段：统一的重量输入接口（WeightProvider）。

设计目标
- 重量来源与业务逻辑解耦：语音报数、手动输入、未来的摄像头读数都实现
  同一套 WeightReading 结构，备菜流程只认结构，不关心数据从哪来。
- 单位严格换算：克 / 千克 / 公斤 / 斤 / 两 一律转成克；
  毫升属于体积，不在这里换算成克（液体密度因品种而异）。
- 大陆市斤按 500 克、两按 50 克换算。
- 摄像头称重目前只预留接口：没有真实读数时绝不返回伪造数据。

注意：本模块不导入 cooking_session 的顶层符号，避免循环导入；
中文数字解析在函数内部延迟导入。
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional

# 质量单位 -> 克；毫升不进入此表
MASS_TO_GRAMS: Dict[str, float] = {
    "克": 1.0, "g": 1.0, "G": 1.0,
    "千克": 1000.0, "公斤": 1000.0,
    "斤": 500.0, "两": 50.0,
}
# 体积单位（原样保留，不换算）
VOLUME_UNITS = ("毫升", "ml", "mL")

_NUM = r"(?:[0-9]+(?:\.[0-9]+)?|半|[零一二两三四五六七八九十百千点]+)"
_UNIT = r"(千克|公斤|克|斤|两|毫升|ml|mL|g|G)"
WEIGHT_RE = re.compile(rf"(?P<num>{_NUM})\s*(?P<unit>{_UNIT})")


@dataclass
class WeightReading:
    """一次重量读数（所有质量统一为克）。"""

    value: float
    unit: str = "g"
    source: str = "manual"          # voice / manual / camera
    timestamp: float = 0.0
    confidence: float = 1.0
    stable: bool = True
    # 以下字段为未来电子秤预留：当前语音/手动来源保持默认值
    tare_g: float = 0.0             # 去皮重量（容器归零）
    container_g: float = 0.0        # 容器重量
    delta_g: Optional[float] = None     # 相对上一次读数的差值（累计添加）
    cumulative_g: Optional[float] = None  # 累计加入量

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _parse_number(token: str) -> Optional[float]:
    """解析阿拉伯数字或中文数字（延迟复用 cooking_session.parse_number）。"""
    token = (token or "").strip()
    if not token:
        return None
    if token == "半":
        return 0.5
    try:
        return float(token)
    except ValueError:
        pass
    try:  # 延迟导入，避免循环依赖
        try:
            from .cooking_session import parse_number
        except ImportError:
            from cooking_session import parse_number
        val = parse_number(token)
        return float(val) if val is not None else None
    except Exception:  # noqa: BLE001  解析失败按未知处理
        return None


def parse_weight_text(text: str, source: str = "voice") -> Optional[WeightReading]:
    """从一句自然语言里提取第一个带单位的重量。

    支持：两百克 / 185.5克 / 一百八十五点五克 / 半斤 / 一斤 / 三百毫升。
    只提取一个读数；没有单位或数值非法时返回 None（不猜测）。
    """
    if not text:
        return None
    m = WEIGHT_RE.search(text)
    if not m:
        return None
    num = _parse_number(m.group("num"))
    if not num or num <= 0:
        return None
    unit = m.group("unit")
    if unit in MASS_TO_GRAMS:
        grams = num * MASS_TO_GRAMS[unit]
        if not 0 < grams <= 100000:
            return None
        return WeightReading(value=round(grams, 1), unit="g", source=source,
                             timestamp=time.time(), confidence=0.95,
                             stable=True)
    if unit in VOLUME_UNITS:
        ml = num
        if not 0 < ml <= 100000:
            return None
        return WeightReading(value=round(ml, 1), unit="ml", source=source,
                             timestamp=time.time(), confidence=0.9,
                             stable=True)
    return None


class WeightProvider:
    """重量输入接口基类。"""

    source = "base"
    available = False

    def read(self) -> Optional[WeightReading]:  # pragma: no cover - 接口
        raise NotImplementedError


class ManualWeightProvider(WeightProvider):
    """手动输入：用户在终端或界面里填一个数。"""

    source = "manual"
    available = True

    def __init__(self) -> None:
        self._last: Optional[WeightReading] = None

    def set(self, value: float, unit: str = "g") -> Optional[WeightReading]:
        if unit in MASS_TO_GRAMS:
            grams = float(value) * MASS_TO_GRAMS[unit]
            reading = WeightReading(value=round(grams, 1), unit="g",
                                    source=self.source, timestamp=time.time(),
                                    confidence=1.0, stable=True)
        elif unit in VOLUME_UNITS:
            reading = WeightReading(value=round(float(value), 1), unit="ml",
                                    source=self.source, timestamp=time.time(),
                                    confidence=1.0, stable=True)
        else:
            return None
        self._last = reading
        return reading

    def read(self) -> Optional[WeightReading]:
        return self._last


class VoiceWeightProvider(WeightProvider):
    """语音报数：从 ASR 文本里解析重量（不改变识别原文）。"""

    source = "voice"
    available = True

    def __init__(self) -> None:
        self._last: Optional[WeightReading] = None

    def parse(self, text: str) -> Optional[WeightReading]:
        reading = parse_weight_text(text, source=self.source)
        if reading:
            self._last = reading
        return reading

    def read(self) -> Optional[WeightReading]:
        return self._last


class CameraWeightProvider(WeightProvider):
    """摄像头称重：第九阶段只预留接口，绝不伪造读数。

    未来接入 src/scale_reader 时，在这里实现 read()：
    调用视觉识别 -> 得到 value/unit -> 计算去皮与容器重量 ->
    返回 WeightReading(source="camera", confidence=..., stable=...)。
    """

    source = "camera"
    available = False

    def __init__(self) -> None:
        self.last_error = "摄像头称重尚未启用（第九阶段仅预留接口）"

    def read(self) -> Optional[WeightReading]:
        return None


__all__ = [
    "MASS_TO_GRAMS", "VOLUME_UNITS", "WeightReading", "WeightProvider",
    "ManualWeightProvider", "VoiceWeightProvider", "CameraWeightProvider",
    "parse_weight_text",
]