# -*- coding: utf-8 -*-
"""src/condiment_reader — 调料 OCR 独立识别模块（第一阶段）。

基于官方 rdk_model_zoo (rdk_x5) samples/vision/paddleocr 示例适配，
独立于 scale_reader / voice 模块，不修改任何历史代码。
"""

from .ocr_engine import CondimentOCREngine, load_config

__all__ = ["CondimentOCREngine", "load_config"]
