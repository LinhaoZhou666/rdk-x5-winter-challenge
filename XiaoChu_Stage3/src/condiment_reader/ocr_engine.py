# -*- coding: utf-8 -*-
"""CondimentOCREngine — 调料 OCR 推理引擎（PP-OCRv3 det+rec, BPU）。

来源与适配说明:
  改编自 D-Robotics/rdk_model_zoo rdk_x5 分支
  samples/vision/paddleocr/runtime/python/paddleocr.py
  (Apache-2.0, Copyright (c) 2026 D-Robotics Corporation)
  适配点:
    1. 去除对仓库内部 utils.py_utils 的依赖(BGR->NV12 本地实现)。
    2. CTC 解码增加逐框置信度(非 blank 帧的 argmax 概率均值)。
    3. 输出统一为 dict 列表: {text, confidence, box}。

BPU / CPU 分工:
  BPU: PP-OCRv3_det 640x640 NV12 文字检测; PP-OCRv3_rec 48x320 RGB 文字识别。
  CPU: 图像缩放与 NV12 转换、DB 后处理(二值化/轮廓/膨胀/minAreaRect)、
       透视裁图、CTC 解码、绘制。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import hbm_runtime
import numpy as np
import pyclipper

logger = logging.getLogger("CondimentOCR")

# 官方 en_PP-OCRv3_rec 的 CTC 字典(96 可见字符 + blank), 与 .bin 输出通道数对应
# 官方 paddleocr.py 原文(96 可见字符; CTC 类 0 为 blank), 勿改动
ALPHABET = r"""0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\]^_`abcdefghijklmnopqrstuvwxyz{|}~!"#$%&'()*+,-./  """


def bgr_to_nv12_planes(bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """BGR(H,W,3) -> (Y(H,W), UV(H/2,W) 交错), 与官方 I420 拆分实现一致。"""
    h, w = bgr.shape[:2]
    yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)  # (h*3/2, w)
    y = yuv[:h]
    u = yuv[h:h + h // 4].reshape(h // 2, w // 2)
    v = yuv[h + h // 4:].reshape(h // 2, w // 2)
    uv = np.concatenate([u[:, :, None], v[:, :, None]], axis=2).reshape(h // 2, w)
    return y, uv


@dataclass
class PaddleOCRConfig:
    det_model_path: str = ""
    rec_model_path: str = ""
    det_threshold: float = 0.5
    det_ratio_prime: float = 2.7
    det_min_area: int = 100
    rec_input_size: Tuple[int, int] = (320, 48)   # (W, H)
    rec_output_size: Tuple[int, int] = (40, 97)   # (T, C)


class _CTCLabelConverter:
    """CTC 索引 <-> 字符串, 并输出置信度。"""

    def __init__(self, alphabet: str) -> None:
        self.alphabet = alphabet + "-"
        self.dict = {c: i + 1 for i, c in enumerate(alphabet)}

    def decode_with_conf(
        self, indices: np.ndarray, probs: np.ndarray
    ) -> Tuple[str, float]:
        """去重去 blank 解码; 置信度 = 保留字符位置 argmax 概率的均值。"""
        chars, confs = [], []
        n = len(indices)
        for i in range(n):
            idx = int(indices[i])
            if idx != 0 and not (i > 0 and int(indices[i - 1]) == idx):
                chars.append(self.alphabet[idx - 1])
                confs.append(float(probs[i]))
        text = "".join(chars)
        conf = float(np.mean(confs)) if confs else 0.0
        return text, conf


class CondimentOCREngine:
    """PP-OCRv3 两阶段 OCR(检测+识别), 模型常驻复用。"""

    def __init__(self, config: PaddleOCRConfig) -> None:
        self.cfg = config

        # BPU 检测模型(常驻)
        self.det_model = hbm_runtime.HB_HBMRuntime(config.det_model_path)
        self.det_model_name = self.det_model.model_names[0]
        self.det_input_name = self.det_model.input_names[self.det_model_name][0]
        self.det_input_shape = self.det_model.input_shapes[
            self.det_model_name][self.det_input_name]
        self.det_output_name = self.det_model.output_names[self.det_model_name][0]
        self.det_input_h = self.det_input_shape[2]
        self.det_input_w = self.det_input_shape[3]
        logger.info("det 模型已加载: %s (输入 %dx%d)",
                    config.det_model_path, self.det_input_w, self.det_input_h)

        # BPU 识别模型(常驻)
        self.rec_model = hbm_runtime.HB_HBMRuntime(config.rec_model_path)
        self.rec_model_name = self.rec_model.model_names[0]
        self.rec_input_name = self.rec_model.input_names[self.rec_model_name][0]
        self.rec_output_name = self.rec_model.output_names[self.rec_model_name][0]
        logger.info("rec 模型已加载: %s", config.rec_model_path)

        self.converter = _CTCLabelConverter(ALPHABET)

    # ---------- 检测 ----------
    def pre_process(self, image: np.ndarray) -> Dict[str, Dict[str, np.ndarray]]:
        resized = cv2.resize(image, (self.det_input_w, self.det_input_h))
        y, uv = bgr_to_nv12_planes(resized)
        nv12 = np.concatenate((y.reshape(-1), uv.reshape(-1)), axis=0).reshape(
            (1, self.det_input_h * 3 // 2, self.det_input_w, 1))
        return {self.det_model_name: {self.det_input_name: nv12.astype(np.uint8)}}

    def forward(self, tensors: Dict[str, Dict[str, np.ndarray]]):
        return self.det_model.run(tensors)  # BPU

    def post_process(self, outputs, image: np.ndarray) -> List[np.ndarray]:
        raw = outputs[self.det_model_name][self.det_output_name]
        img_h, img_w = image.shape[:2]
        preds = raw.reshape(1, self.det_input_h, self.det_input_w)
        preds = np.where(preds > self.cfg.det_threshold, 255, 0).astype(
            np.uint8).squeeze()
        preds = cv2.resize(preds, (img_w, img_h))
        contours, _ = cv2.findContours(preds, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for contour in contours:
            poly = contour[:, 0, :]
            arc = cv2.arcLength(poly, True)
            if arc == 0:
                continue
            d_prime = cv2.contourArea(poly) * self.cfg.det_ratio_prime / arc
            pco = pyclipper.PyclipperOffset()
            pco.AddPath(poly, pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
            dilated = np.array(pco.Execute(d_prime))
            if dilated.size == 0 or dilated.dtype != np.int_ or len(dilated) != 1:
                continue
            if cv2.contourArea(dilated) < self.cfg.det_min_area:
                continue
            rect = cv2.minAreaRect(dilated)
            boxes.append(cv2.boxPoints(rect).astype(np.int_))
        return boxes

    # ---------- 识别 ----------
    def _crop_and_rotate(self, img: np.ndarray, box: np.ndarray) -> np.ndarray:
        rect = cv2.minAreaRect(box)
        box_pts = cv2.boxPoints(rect).astype(np.intp)
        width, height = int(rect[1][0]), int(rect[1][1])
        if width == 0 or height == 0:
            return img
        src = box_pts.astype("float32")
        dst = np.array([[0, height - 1], [0, 0],
                        [width - 1, 0], [width - 1, height - 1]],
                       dtype="float32")
        warped = cv2.warpPerspective(
            img, cv2.getPerspectiveTransform(src, dst), (width, height))
        if rect[2] >= 45:
            warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
        return warped

    def _rec_one(self, cropped: np.ndarray) -> Tuple[str, float]:
        w, h = self.cfg.rec_input_size
        resized = cv2.resize(cropped, (w, h))
        resized = (resized / 255.0).astype(np.float32)
        resized = resized[:, :, [2, 1, 0]]            # BGR -> RGB
        x = resized[None].transpose(0, 3, 1, 2)        # NCHW
        out = self.rec_model.run(                       # BPU
            {self.rec_model_name: {self.rec_input_name: x}})
        preds = out[self.rec_model_name][self.rec_output_name]
        t, c = self.cfg.rec_output_size
        preds = preds.reshape(1, t, c)
        probs = preds[0]                               # (T, C)
        indices = np.argmax(probs, axis=1)
        peak = np.max(probs, axis=1)
        return self.converter.decode_with_conf(indices, peak)

    # ---------- 完整流水线 ----------
    def predict(self, image: np.ndarray) -> Tuple[List[dict], dict]:
        """输入 BGR 图像, 返回 (结果列表, 耗时统计ms)。

        结果元素: {"text": str, "confidence": float, "box": (4,2) ndarray}
        """
        t0 = time.perf_counter()
        det_out = self.forward(self.pre_process(image))
        boxes = self.post_process(det_out, image)
        t_det = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        results = []
        for box in boxes:
            cropped = self._crop_and_rotate(image, box)
            text, conf = self._rec_one(cropped)
            results.append({"text": text, "confidence": conf, "box": box})
        t_rec = (time.perf_counter() - t1) * 1000

        timing = {"det_ms": t_det, "rec_ms": t_rec,
                  "total_ms": (time.perf_counter() - t0) * 1000,
                  "num_boxes": len(boxes)}
        logger.info("det %.1f ms | rec(%d 框) %.1f ms",
                    t_det, len(boxes), t_rec)
        return results, timing


def load_config(yaml_path: str) -> dict:
    import yaml
    with open(yaml_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_engine_from_config(cfg: dict, base_dir: str = "") -> CondimentOCREngine:
    import os
    models = cfg["models"]
    det_path = os.path.join(base_dir, models["det"])
    rec_path = os.path.join(base_dir, models["rec"])
    det = cfg.get("det", {})
    rec = cfg.get("rec", {})
    pc = PaddleOCRConfig(
        det_model_path=det_path,
        rec_model_path=rec_path,
        det_threshold=float(det.get("threshold", 0.5)),
        det_ratio_prime=float(det.get("ratio_prime", 2.7)),
        det_min_area=int(det.get("min_area", 100)),
        rec_input_size=tuple(rec.get("input_size", (320, 48))),
        rec_output_size=tuple(rec.get("output_size", (40, 97))),
    )
    return CondimentOCREngine(pc)
