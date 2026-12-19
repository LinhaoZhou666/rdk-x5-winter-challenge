#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""中文离线 TTS 引擎（方案 A：sherpa-onnx Matcha + Vocos，纯 CPU）。

设计要点：
- 模型只加载一次：模块级单例 get_engine() 缓存 OfflineTts 实例，支持连续合成；
- 语速可配置：synthesize(speed=...) 覆盖 voice.yaml 里的默认语速；
- WAV 保存：标准库 wave，int16 编码，保留模型原生采样率（不重采样）；
- 播放：subprocess 调用 paplay（PulseAudio CLI），可选指定 sink；
- 不修改任何系统全局音频配置。

用法示例：
    from src.voice.tts_engine import get_engine
    engine = get_engine()                      # 加载模型（进程内仅一次）
    info = engine.synthesize("你好", speed=1.0, out_path="out.wav")
    engine.play(info["path"])                  # 默认 sink 播放
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "voice.yaml"


@dataclass
class SynthResult:
    """单次合成的结果与耗时统计。"""

    text: str
    path: str
    sample_rate: int
    duration_s: float          # 音频实际时长
    elapsed_s: float           # 合成耗时
    rtf: float                 # elapsed_s / duration_s
    speed: float
    extra: Dict = field(default_factory=dict)


class TTSEngine:
    """sherpa-onnx Matcha TTS 引擎封装（中文 section="tts"，英文 section="tts_en"）。

    模型加载一次、连续合成；英文模型用 espeak-ng 音素化，不需要 lexicon。
    """

    def __init__(self, config_path: Optional[str] = None, section: str = "tts"):
        import sherpa_onnx  # 延迟导入，未用到引擎的模块不付出导入代价

        cfg_path = Path(config_path) if config_path else DEFAULT_CONFIG
        with open(cfg_path, "r", encoding="utf-8") as f:
            full_cfg = yaml.safe_load(f)
        self.section = section
        self.cfg = full_cfg[section]
        self.audio_cfg = full_cfg.get("audio", {})
        self._project_root = cfg_path.resolve().parents[1]

        def _abs(p: str) -> str:
            p = p.strip()
            if not p:
                return ""
            path = Path(p)
            return str(path if path.is_absolute() else self._project_root / path)

        rule_fsts = ",".join(
            _abs(x) for x in str(self.cfg.get("rule_fsts", "")).split(",") if x.strip()
        )

        matcha_kwargs = dict(
            acoustic_model=_abs(self.cfg["acoustic_model"]),
            vocoder=_abs(self.cfg["vocoder"]),
            lexicon=_abs(self.cfg.get("lexicon", "")),
            tokens=_abs(self.cfg["tokens"]),
            dict_dir=_abs(self.cfg.get("dict_dir", "")),
            data_dir=_abs(self.cfg.get("data_dir", "")),
        )
        # 兼容不同版本 sherpa-onnx 的 Matcha 配置字段
        try:
            matcha = sherpa_onnx.OfflineTtsMatchaModelConfig(**matcha_kwargs)
        except TypeError:
            for _k in ("data_dir", "dict_dir"):
                matcha_kwargs.pop(_k, None)
            matcha = sherpa_onnx.OfflineTtsMatchaModelConfig(**matcha_kwargs)

        model_cfg = sherpa_onnx.OfflineTtsModelConfig(
            matcha=matcha,
            num_threads=int(self.cfg.get("num_threads", 3)),
            debug=bool(self.cfg.get("debug", False)),
            provider="cpu",
        )
        tts_cfg = sherpa_onnx.OfflineTtsConfig(
            model=model_cfg,
            rule_fsts=rule_fsts,
        )
        t0 = time.monotonic()
        self._tts = sherpa_onnx.OfflineTts(tts_cfg)  # 模型加载（只发生一次）
        self.load_time_s = time.monotonic() - t0
        self.sample_rate = int(self._tts.sample_rate)  # 原生采样率
        self.default_sid = int(self.cfg.get("sid", 0))
        self.default_speed = float(self.cfg.get("speed", 1.0))
        self.output_dir = self._project_root / self.audio_cfg.get(
            "output_dir", "output/tts"
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    def synthesize(
        self,
        text: str,
        speed: Optional[float] = None,
        out_path: Optional[str] = None,
        sid: Optional[int] = None,
    ) -> SynthResult:
        """中文文本 -> WAV 文件。返回时长/耗时/RTF 统计。"""
        if not text or not text.strip():
            raise ValueError("text 不能为空")
        speed = float(self.default_speed if speed is None else speed)
        sid = self.default_sid if sid is None else sid

        t0 = time.monotonic()
        audio = self._tts.generate(text, sid=sid, speed=speed)
        elapsed = time.monotonic() - t0

        samples = audio.samples
        if not samples:
            raise RuntimeError(
                f"TTS 未生成音频（文本无法转为音素，检查 lexicon/tokens）: {text[:40]!r}")
        sample_rate = int(audio.sample_rate)
        duration = len(samples) / sample_rate if sample_rate else 0.0

        dest = Path(out_path) if out_path else self.output_dir / self._default_name(text)
        dest = dest if dest.is_absolute() else self._project_root / dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        self._write_wav(dest, samples, sample_rate)

        return SynthResult(
            text=text,
            path=str(dest),
            sample_rate=sample_rate,
            duration_s=duration,
            elapsed_s=elapsed,
            rtf=(elapsed / duration) if duration > 0 else float("inf"),
            speed=speed,
            extra={"num_samples": len(samples)},
        )

    # ------------------------------------------------------------------ #
    @staticmethod
    def _write_wav(dest: Path, samples, sample_rate: int) -> None:
        """float32 样本 -> int16 WAV（保留原生采样率）。"""
        import array

        pcm = array.array("h")
        for s in samples:
            v = max(-1.0, min(1.0, s))
            pcm.append(int(v * 32767))
        with wave.open(str(dest), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # int16
            wf.setframerate(sample_rate)
            wf.writeframes(pcm.tobytes())

    @staticmethod
    def _default_name(text: str) -> str:
        import re
        import hashlib

        slug = re.sub(r"\s+", "", text)[:12]
        digest = hashlib.md5(text.encode("utf-8")).hexdigest()[:8]
        return f"tts_{digest}_{slug}.wav"

    # ------------------------------------------------------------------ #
    def play(self, wav_path: str, sink: Optional[str] = None) -> int:
        """用 paplay 播放 WAV；sink 为空则走系统默认输出（JBL 为默认 sink）。"""
        player = self.audio_cfg.get("player", "paplay")
        sink = sink if sink is not None else self.audio_cfg.get("sink", "")
        cmd: List[str] = [player]
        if sink:
            cmd += ["--device=" + sink]
        cmd.append(str(wav_path))
        return subprocess.call(cmd)

    def speak(
        self,
        text: str,
        speed: Optional[float] = None,
        out_path: Optional[str] = None,
        sink: Optional[str] = None,
        keep_wav: bool = True,
    ) -> SynthResult:
        """合成并立即播放。keep_wav=False 时播放后删除临时文件。"""
        result = self.synthesize(text, speed=speed, out_path=out_path)
        self.play(result.path, sink=sink)
        if not keep_wav:
            Path(result.path).unlink(missing_ok=True)
        return result


# ---------------------------------------------------------------------- #
_ENGINE: Optional[TTSEngine] = None


def get_engine(config_path: Optional[str] = None) -> TTSEngine:
    """进程内单例：模型只加载一次，重复调用直接复用。"""
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = TTSEngine(config_path)
    return _ENGINE


# ---------------------------------------------------------------------- #
# XIAOCHU_V15_SPEECH_BEGIN
import re as _xc_re
import os as _xc_os

def _xc_whole(n):
    small = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
    if n < 20:
        return small[n]
    if n < 100:
        return ("zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()[n // 10]
                + (" " + small[n % 10] if n % 10 else ""))
    scale, label = (1000, " thousand") if n >= 1000 else (100, " hundred")
    return _xc_whole(n // scale) + label + (" " + _xc_whole(n % scale) if n % scale else "")

def _xc_amount(m):
    num, unit = m.groups()
    main, _, digits = num.partition(".")
    words = _xc_whole(int(main))
    if digits:
        words += " point " + " ".join(_xc_whole(int(c)) for c in digits)
    if unit:
        name = unit.lower()
        base = {"g":"gram", "kg":"kilogram", "ml":"milliliter", "l":"liter",
                "tsp":"teaspoon", "tbsp":"tablespoon", "min":"minute",
                "cm":"centimeter", "°c":"degree Celsius", "°f":"degree Fahrenheit",
                "%":"percent"}.get(name, name.rstrip("s"))
        if float(num) != 1 and base != "percent":
            base = base.replace("degree ", "degrees ") if base.startswith("degree ") else base + "s"
        words += " " + base
    return words

def _xc_speech(text, lang):
    s = text.replace("“", "").replace("”", "").replace("「","").replace("」","").replace("’","'")
    if lang != "en":
        for eng, zh in (("dark soy sauce","老抽"), ("light soy sauce","生抽"), ("sesame oil","芝麻油")):
            s = _xc_re.sub(eng, zh, s, flags=_xc_re.I)
        return s
    for zh, en in (("青椒肉丝","pork with green peppers"),("鱼香肉丝","shredded pork in garlic sauce"),
                   ("西红柿炒鸡蛋","scrambled eggs with tomatoes"),("土豆炖牛肉","beef stew with potatoes"),
                   ("生抽","light soy sauce"),("老抽","dark soy sauce"),("料酒","cooking wine"),
                   ("芝麻油","sesame oil"),("香油","sesame oil"),("猪肉","pork"),
                   ("白醋","white vinegar"),("米醋","rice vinegar"),("香醋","aromatic vinegar")):
        s = s.replace(zh," "+en+" ")
    s = s.translate(str.maketrans("，。！？；：",",.!?;:"))
    s = _xc_re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))","",s)
    s = _xc_re.sub(r"(?<=\d)\s*[-–—]\s*(?=\d)"," to ",s)
    s = _xc_re.sub(r"(?<![\w./])(\d{1,6}(?:\.\d+)?)(?:\s*(kg|ml|tbsp|tsp|min|cm|g|l|°[cf]|%|kilograms?|grams?|milliliters?|liters?|teaspoons?|tablespoons?|minutes?))?(?![\w/])",_xc_amount,s,flags=_xc_re.I)
    s = _xc_re.sub(r"(?i)\bumami\b","savory flavor",s)
    s = _xc_re.sub(r"(?i)\bawhole\b","a whole",s)
    s = _xc_re.sub(r"([,;:!?.])(?=[a-zA-Z])",r"\1 ",s)
    s = _xc_re.sub(r"\s+([,;:!?.])",r"\1",s)
    s = " ".join(s.split())
    if _xc_os.getenv("XIAOCHU_TTS_TRACE") == "1":
        print("[TTS input]", repr(text), "=>", repr(s), flush=True)
    return s
# XIAOCHU_V15_SPEECH_END

class BilingualTTS:
    """中英双语 TTS 门面：中文常驻，英文首次使用时懒加载并复用。

    对 StreamSpeaker 暴露与原 TTSEngine 相同的接口（sample_rate /
    output_dir / audio_cfg / synthesize / play），切换语言只换引擎。
    """

    LANGS = ("zh", "en")

    def __init__(self, config_path: Optional[str] = None, lang: str = "zh"):
        self.config_path = config_path
        self.lang = lang if lang in self.LANGS else "zh"
        self.zh = get_engine(config_path)
        self._en: Optional[TTSEngine] = None
        self._lock = threading.Lock()

    @property
    def load_time_s(self) -> float:
        return self.zh.load_time_s

    @property
    def audio_cfg(self) -> dict:
        return self.zh.audio_cfg

    @property
    def output_dir(self) -> Path:
        return self.zh.output_dir

    @property
    def sample_rate(self) -> int:
        return self.engine_for().sample_rate

    @property
    def default_speed(self) -> float:
        return self.engine_for().default_speed

    @property
    def en_loaded(self) -> bool:
        return self._en is not None

    def set_language(self, lang: str) -> str:
        if lang in self.LANGS:
            self.lang = lang
        return self.lang

    def engine_for(self, lang: Optional[str] = None) -> TTSEngine:
        lang = lang or self.lang
        if lang != "en":
            return self.zh
        with self._lock:
            if self._en is None:
                t0 = time.monotonic()
                self._en = TTSEngine(self.config_path, section="tts_en")
                print(f"[tts] 英文模型加载完成 {time.monotonic() - t0:.2f}s",
                      flush=True)
        return self._en

    def synthesize(self, text: str, speed: Optional[float] = None,
                   out_path: Optional[str] = None,
                   lang: Optional[str] = None) -> SynthResult:
        text = _xc_speech(text, lang or self.lang)
        return self.engine_for(lang).synthesize(
            text, speed=speed, out_path=out_path)

    def play(self, wav_path: str, sink: Optional[str] = None) -> int:
        return self.zh.play(wav_path, sink=sink)


_BILINGUAL: Optional[BilingualTTS] = None


def get_bilingual_engine(config_path: Optional[str] = None) -> BilingualTTS:
    """进程内单例：中文常驻，英文懒加载。"""
    global _BILINGUAL
    if _BILINGUAL is None:
        _BILINGUAL = BilingualTTS(config_path)
    return _BILINGUAL


# ---------------------------------------------------------------------- #
def _main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="中文离线 TTS（sherpa-onnx Matcha）")
    ap.add_argument("text", help="要合成的中文文本")
    ap.add_argument("--speed", type=float, default=None, help="语速（默认取 voice.yaml）")
    ap.add_argument("--out", default=None, help="输出 WAV 路径（默认 output/tts/ 下自动命名）")
    ap.add_argument("--play", action="store_true", help="合成后立即播放")
    ap.add_argument("--sink", default=None, help="PulseAudio sink 名（默认取 voice.yaml）")
    ap.add_argument("--config", default=None, help="配置文件路径")
    args = ap.parse_args(argv)

    engine = get_engine(args.config)
    print(f"[load] 模型加载耗时 {engine.load_time_s:.2f}s，采样率 {engine.sample_rate} Hz")
    result = engine.synthesize(args.text, speed=args.speed, out_path=args.out)
    print(
        f"[synth] {result.elapsed_s:.2f}s -> 音频 {result.duration_s:.2f}s "
        f"(RTF {result.rtf:.3f}) -> {result.path}"
    )
    if args.play:
        engine.play(result.path, sink=args.sink)
        print("[play] 播放完成")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
