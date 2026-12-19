# -*- coding: utf-8 -*-
"""CondimentAssist — 主动三轮调料识别引导。

流程（一次会话）:
  抓取最新一帧(方向已校正) -> 中央偏下 ROI -> BPU 检测+识别
  -> 关键词容错匹配
    成功: 交给现有 CookingConversation(DeepSeek) 结合菜谱回答 -> TTS 播报, 结束
    失败: 播报第 N 轮提示 -> 等 adjust_wait_s 秒 -> 再抓新画面
  最多 max_rounds 轮, 不无限循环。

BPU: 文字检测 + 文字识别; CPU: ROI 裁剪、关键词匹配、TTS、对话请求。
不改动现有语音架构, 仅复用 TTSEngine / CookingConversation。
"""

from __future__ import annotations

import json
import os
import select
import subprocess
import sys
import time
from typing import Callable, Optional

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(BASE_DIR, "src", "voice"))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from condiment_reader.keyword_matcher import CondimentMatcher  # noqa: E402
from condiment_reader.ocr_engine import build_engine_from_config, load_config  # noqa: E402

# 无 LLM 时的最小兜底说明（不涉及适配/替代判断）
_FALLBACK_USE = {
    "soy_light": ("生抽", "light soy sauce", "主要用于调味和提鲜", "seasoning and boosting umami"),
    "soy_dark": ("老抽", "dark soy sauce", "主要用于上色", "adding colour"),
    "sesame_oil": ("芝麻油", "sesame oil", "主要用于增香，通常在出锅前后使用", "adding aroma, usually near the end"),
    "cooking_wine": ("料酒", "cooking wine", "主要用于去腥", "removing unpleasant smells"),
}


def _now_ts() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


class CondimentAssist:
    def __init__(
        self,
        config_path: Optional[str] = None,
        project_root: Optional[str] = None,
        engine=None,
        speaker=None,
        conversation=None,
        language: Optional[str] = None,
        enable_voice: bool = True,
        enable_llm: bool = True,
    ) -> None:
        self.root = project_root or BASE_DIR
        cfg_path = config_path or os.path.join(self.root, "config", "condiment_assist.yaml")
        with open(cfg_path, "r", encoding="utf-8") as f:
            import yaml
            self.cfg = yaml.safe_load(f) or {}
        self.language = (language or self.cfg.get("language", "zh")).lower()
        self.roi = self.cfg.get("roi", {})
        self.max_rounds = int(self.cfg.get("max_rounds", 3))
        self.wait_s = float(self.cfg.get("adjust_wait_s", 3.0))
        self.min_text_conf = float(self.cfg.get("min_text_conf", 0.45))
        self.prompts = self.cfg.get("prompts", {}).get(self.language, {})
        self.log_dir = os.path.join(self.root, self.cfg.get("log_dir", "output/condiment/assist"))

        if engine is None:
            ocr_cfg = self.cfg.get("ocr_config", "config/condiment_ocr.yaml")
            engine = build_engine_from_config(
                load_config(os.path.join(self.root, ocr_cfg)), base_dir=self.root)
        self.engine = engine
        self.matcher = CondimentMatcher()

        self.speaker = speaker
        self.enable_voice = enable_voice and speaker is not False
        self.conversation = conversation
        self.enable_llm = enable_llm

    # ------------------------------------------------------------ 基础步骤
    def crop_roi(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        x0 = int(w * float(self.roi.get("x0", 0.0)))
        x1 = int(w * float(self.roi.get("x1", 1.0)))
        y0 = int(h * float(self.roi.get("y0", 0.0)))
        y1 = int(h * float(self.roi.get("y1", 1.0)))
        return bgr[y0:y1, x0:x1]

    def identify(self, bgr: np.ndarray) -> dict:
        """单次: ROI -> BPU OCR -> 关键词匹配。"""
        t0 = time.perf_counter()
        roi = self.crop_roi(bgr)
        results, timing = self.engine.predict(roi)
        items = [{"text": r["text"], "confidence": float(r["confidence"]),
                  "box": [int(v) for v in np.array(r["box"]).reshape(-1)]}
                 for r in results if r["text"].strip()
                 and float(r["confidence"]) >= self.min_text_conf]
        match = self.matcher.match(items)
        return {
            "roi_shape": [int(roi.shape[1]), int(roi.shape[0])],
            "full_shape": [int(bgr.shape[1]), int(bgr.shape[0])],
            "ocr_items": items,
            "num_boxes": int(timing.get("num_boxes", len(results))),
            "match": match,
            "timing": {k: round(float(v), 1) for k, v in timing.items()},
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "roi_image": roi,
        }

    # ------------------------------------------------------------ 播报/对话
    def _get_speaker(self):
        if self.speaker is False:
            return None
        if self.speaker is not None:
            return self.speaker
        # 1) 当前解释器可直接使用的 TTS
        try:
            from tts_engine import get_engine
            self.speaker = get_engine()
            return self.speaker
        except Exception:
            pass
        # 2) 回退: .venv_voice 常驻子进程(视觉环境没有 sherpa_onnx)
        try:
            print("[播报] 启动 TTS 子进程（首次加载约 15s）...")
            self.speaker = TTSProcess(self.root)
            return self.speaker
        except Exception as exc:
            print(f"[警告] TTS 不可用: {exc}")
            self.speaker = False
            return None

    def say(self, text: str) -> None:
        if not self.enable_voice:
            print(f"[播报] {text}")
            return
        spk = self._get_speaker()
        if not spk:
            print(f"[播报] {text}")
            return
        try:
            spk.speak(text)
            print(f"[播报] {text}")
        except Exception as exc:
            print(f"[警告] 播报失败: {exc}")

    def prewarm(self) -> None:
        """后台预热 TTS(约 15s), 不阻塞识别主流程。"""
        if not self.enable_voice or self.speaker is not None:
            return
        import threading
        threading.Thread(target=self._get_speaker, daemon=True).start()

    def close(self) -> None:
        if isinstance(self.speaker, TTSProcess):
            self.speaker.close()

    def _get_conversation(self):
        if self.conversation is not None:
            return self.conversation
        if not self.enable_llm:
            return False
        try:
            from cooking_dialogue import CookingConversation
            from llm_client import DeepSeekClient
            if not DeepSeekClient.has_key():
                print("[提示] 未检测到 DEEPSEEK_API_KEY，改用本地说明")
                self.conversation = False
                return False
            self.conversation = CookingConversation(
                config_path=os.path.join(self.root, self.cfg.get("llm_config", "config/llm.yaml")),
                state_file=os.path.join(self.root, self.cfg.get("state_file",
                                                                "output/voice/voice_cooking_state.json")),
            )
            return self.conversation
        except Exception as exc:
            print(f"[警告] 对话系统不可用: {exc}")
            self.conversation = False
            return False

    def _user_text(self, match: dict) -> str:
        name = match["name_zh"] if self.language == "zh" else match["name_en"]
        texts = " / ".join(e["ocr_text"] for e in match["evidence"][:3])
        if self.language == "zh":
            return (f"我刚把调料拿给你看，识别结果是{name}（瓶身识别到的文字：{texts}；"
                    f"匹配置信度{match['confidence']:.2f}）。请结合当前菜谱和烹饪阶段，"
                    f"告诉我这是什么调料、主要用途，以及现在是不是正需要它；如果我拿错了请直接提醒我。")
        return (f"I just showed you a condiment. The label reads: {texts} "
                f"(matched as {name}, confidence {match['confidence']:.2f}). "
                f"Please tell me what it is, what it is used for, and whether it is the one needed now; "
                f"warn me if I picked the wrong one.")

    def describe(self, match: dict) -> str:
        """成功后的回答: 优先 DeepSeek, 失败退回本地说明。"""
        conv = self._get_conversation()
        if conv:
            try:
                res = conv.reply(self._user_text(match))
                text = (res.text or "").strip()
                if text:
                    return text
            except Exception as exc:
                print(f"[警告] 对话请求失败: {exc}")
        zh, en, use_zh, use_en = _FALLBACK_USE.get(match["condiment"], ("", "", "", ""))
        if self.language == "zh":
            return f"我看到这是{zh}，{use_zh}。"
        return f"I can see this is {en}, used mainly for {use_en}."

    # ------------------------------------------------------------ 三轮流程
    def run(self, capture_fn: Callable[[], np.ndarray], save_dir: Optional[str] = None,
            tag: str = "") -> dict:
        """capture_fn() 返回已校正方向的 BGR 单目图。"""
        log_path = os.path.join(self.log_dir, time.strftime("%Y%m%d") + ".jsonl")
        os.makedirs(self.log_dir, exist_ok=True)
        out_dir = save_dir
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        session = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "language": self.language,
                   "rounds": [], "success": False, "match": None, "reply": ""}
        for rnd in range(1, self.max_rounds + 1):
            bgr = capture_fn()
            if bgr is None:
                print(f"[第{rnd}轮] 没有取到画面")
                continue
            res = self.identify(bgr)
            m = res["match"]
            print(f"\n[第{rnd}轮] 帧 {res['full_shape'][0]}x{res['full_shape'][1]} "
                  f"ROI {res['roi_shape'][0]}x{res['roi_shape'][1]} | "
                  f"检测 {res['timing'].get('det_ms', 0):.0f}ms 识别 {res['timing'].get('rec_ms', 0):.0f}ms "
                  f"合计 {res['elapsed_ms']:.0f}ms | 有效文本 {len(res['ocr_items'])}")
            for it in res["ocr_items"]:
                print(f"    {it['confidence']:.2f} {it['text']!r}")
            print(f"    匹配: {m['condiment']} {m['name_zh']} conf={m['confidence']} ({m['reason']})")

            if out_dir:
                cv2.imwrite(os.path.join(out_dir, f"{tag}round{rnd}_raw.jpg"), bgr)
                cv2.imwrite(os.path.join(out_dir, f"{tag}round{rnd}_roi.jpg"), res["roi_image"])

            record = {
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"), "round": rnd,
                "ocr_items": res["ocr_items"], "match": m,
                "timing": res["timing"], "elapsed_ms": res["elapsed_ms"],
            }
            session["rounds"].append(record)

            if m["matched"]:
                reply = self.describe(m)
                record["reply"] = reply
                session.update(success=True, match=m, reply=reply)
                print(f"[识别成功] {reply}")
                self.say(reply)
                self._append_log(log_path, {"kind": "session", **session})
                return session

            prompt = self.prompts.get(f"round{rnd}", "")
            record["prompt"] = prompt
            if prompt:
                self.say(prompt)
            if rnd < self.max_rounds:
                time.sleep(self.wait_s)

        session["reply"] = self.prompts.get("round3", "")
        self._append_log(log_path, {"kind": "session", **session})
        print(f"\n[三轮均未识别] 日志: {log_path}")
        return session

    @staticmethod
    def _append_log(path: str, record: dict) -> None:
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            print(f"[警告] 日志写入失败: {exc}")


_TTS_HELPER = r"""
import os, sys
sys.path.insert(0, "src/voice")
import tts_engine
engine = tts_engine.get_engine()
print("[ready]", flush=True)
noplay = os.environ.get("TTS_NOPLAY") == "1"
for line in sys.stdin:
    text = line.strip()
    if not text:
        continue
    try:
        res = engine.synthesize(text)
        if not noplay:
            engine.play(res.path)
        try:
            os.unlink(res.path)
        except OSError:
            pass
        print("[done] %.2f" % res.duration_s, flush=True)
    except Exception as exc:
        print("[err] %s" % exc, flush=True)
"""


class TTSProcess:
    """常驻播报子进程: 用 .venv_voice 合成并播放, 避免给视觉环境装依赖。"""

    def __init__(self, root: str, python_bin: Optional[str] = None,
                 timeout_s: float = 180.0) -> None:
        self.timeout_s = timeout_s
        py = python_bin or os.path.join(root, ".venv_voice", "bin", "python")
        if not os.path.exists(py):
            raise FileNotFoundError(f"找不到 {py}")
        self.proc = subprocess.Popen(
            [py, "-u", "-c", _TTS_HELPER], cwd=root,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self._ready = False

    def _readline(self, timeout: float) -> str:
        end = time.time() + timeout
        while time.time() < end:
            left = max(0.05, end - time.time())
            r, _, _ = select.select([self.proc.stdout], [], [], left)
            if r:
                return (self.proc.stdout.readline() or "").strip()
        raise TimeoutError("TTS 子进程响应超时")

    def speak(self, text: str, timeout: Optional[float] = None) -> str:
        if self.proc.poll() is not None:
            raise RuntimeError("TTS 子进程已退出")
        wait_s = timeout or self.timeout_s
        if not self._ready:
            line = self._readline(wait_s)
            if line != "[ready]":
                raise RuntimeError(f"TTS 子进程初始化失败: {line!r}")
            self._ready = True
        self.proc.stdin.write(text.replace("\n", " ") + "\n")
        self.proc.stdin.flush()
        line = self._readline(wait_s)
        if line.startswith("[err]") or not line.startswith("[done]"):
            raise RuntimeError(line or "无响应")
        return line

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()
