# -*- coding: utf-8 -*-
"""CondimentMatcher — 调料关键词匹配（适度 OCR 容错）。

规则:
  1. 只用品名类关键词判定: 生抽 / light soy sauce; 老抽 / dark soy sauce;
     芝麻油 / 香油 / sesame oil; 料酒 / cooking wine / Reisgetraenk;
     米醋 / rice vinegar / Reisessig（连续识别新增，关键词单独定义）。
  2. 品牌(李锦记/王致和/海天/LEE KUM KEE...)与容量(500ml 等)不参与判定。
  3. 裸 "soy sauce" 不判定(无法区分生抽/老抽), 必须带 light/dark 修饰。
  4. 证据不足返回 None, 不猜测。

容错: 归一化(大写/去空格标点/去变音符号)后做滑动窗口模糊子串匹配,
      编辑距离阈值随关键词长度放宽(<=25%)。
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

# 归一化: 变音符号映射(德文 ä ö ü ß 无法被 en 字典输出, 统一折叠)
_UMLAUT = str.maketrans({
    "Ä": "A", "Ö": "O", "Ü": "U", "ß": "SS",
    "ä": "A", "ö": "O", "ü": "U",
})

CONDIMENTS: Dict[str, dict] = {
    "soy_light": {
        "name_zh": "生抽", "name_en": "light soy sauce",
        "keywords": [
            ("生抽", 1.0),
            ("PREMIUMLIGHTSOY", 1.0),
            ("LIGHTSOYSAUCE", 1.0),
            ("LIGHTSOY", 0.9),
            ("HELLESOJA", 0.8),          # 德文 helle Sojasauce
        ],
        "compound": [("LIGHT", "SOY"), ("HELLE", "SOJASAUCE"),
                      ("HELLE", "SOJA")],
    },
    "soy_dark": {
        "name_zh": "老抽", "name_en": "dark soy sauce",
        "keywords": [
            ("老抽", 1.0),
            ("DARKSOYSAUCE", 1.0),
            ("DARKSOY", 0.9),
            ("DUNKLESOJA", 0.8),         # 德文 dunkle Sojasauce
        ],
        "compound": [("DARK", "SOY"), ("DUNKLE", "SOJASAUCE"),
                      ("DUNKLE", "SOJA")],
    },
    "sesame_oil": {
        "name_zh": "芝麻油", "name_en": "sesame oil",
        "keywords": [
            ("芝麻油", 1.0),
            ("香油", 0.95),
            ("SESAMEOIL", 1.0),
            ("PURESESAME", 0.9),
            ("SESAME", 0.6),             # 单词单独出现略降权
        ],
        "compound": [("SESAME", "OIL"), ("SESAM", "OEL")],
    },
    "rice_vinegar": {
        "name_zh": "米醋", "name_en": "rice vinegar",
        "keywords": [
            ("米醋", 1.0),
            ("RICEVINEGAR", 1.0),
            ("REISESSIG", 0.9),          # 德文 Reisessig
        ],
        "compound": [("RICE", "VINEGAR"), ("REIS", "ESSIG")],
    },
    "cooking_wine": {
        "name_zh": "料酒", "name_en": "cooking wine",
        "keywords": [
            ("料酒", 1.0),
            ("COOKINGWINE", 1.0),
            ("REISGETRANK", 0.95),       # 德文 Reisgetränk(去变音后)
            ("SHAOXINGWINE", 0.85),
        ],
        "compound": [("COOKING", "WINE")],
    },
}

# 仅记录不参与判定: 品牌词与容量规格
BRAND_HINTS = ("LEEKUMKEE", "李锦记", "王致和", "海天", "松鲜鲜", "LKK")
_CAPACITY_RE = re.compile(r"\d+\s*(ML|L|G|KG|OZ)\b", re.IGNORECASE)


def normalize(text: str) -> str:
    """大写 + 去变音 + 只保留字母数字与中文。"""
    t = text.translate(_UMLAUT).upper()
    t = _CAPACITY_RE.sub(" ", t)
    return re.sub(r"[^A-Z0-9\u4e00-\u9fff]", "", t)


def _edit_distance(a: str, b: str, limit: int) -> int:
    """带上限的 Levenshtein 距离(超过 limit 直接返回 limit+1)。"""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        best = i
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
            if cur[j] < best:
                best = cur[j]
        if best > limit:
            return limit + 1
        prev = cur
    return prev[-1]


def _fuzzy_contains(text: str, keyword: str,
                    limit: Optional[int] = None) -> Optional[int]:
    """在 text 中找与 keyword 最接近的窗口, 返回最小编辑距离; 无则 None。"""
    n = len(keyword)
    if n == 0:
        return None
    if limit is None:
        limit = max(1, int(n * 0.25))
    if n >= len(text):
        d = _edit_distance(text, keyword, limit)
        return d if d <= limit else None
    best = limit + 1
    for win in (n - 1, n, n + 1):
        if win <= 0:
            continue
        for i in range(0, len(text) - win + 1):
            d = _edit_distance(text[i:i + win], keyword, limit)
            if d < best:
                best = d
                if best == 0:
                    return 0
    return best if best <= limit else None


class CondimentMatcher:
    def __init__(self, min_conf: float = 0.55) -> None:
        self.min_conf = min_conf

    def match(self, ocr_items: List[dict]) -> dict:
        """ocr_items: [{'text': str, 'confidence': float}, ...]

        单帧联合判断: 修饰词(DUNKLE/DARK/HELLE/LIGHT/SESAME)与主词
        (SOJASAUCE/SOY/OIL)允许出现在同一帧的不同文本框, 不要求连续
        或顺序固定; 本方法无状态、每次调用只看当前一帧, 不跨轮次拼接。
        复合词元容错: 长词元(>4字符)编辑距离上限 = max(2, len//3),
        短词元要求精确包含, 避免误命中。
        """
        best_key, best_conf = None, 0.0
        evidence: List[dict] = []
        token_hits: Dict[str, Dict[str, List[float]]] = {}
        token_texts: Dict[str, Dict[str, set]] = {}

        for key, spec in CONDIMENTS.items():
            token_hits[key] = {}
            token_texts[key] = {}
            for text, text_conf in ((it["text"], it["confidence"])
                                    for it in ocr_items):
                norm = normalize(text)
                if len(norm) < 2:
                    continue
                # 单关键词: 品名整体(如 LIGHTSOYSAUCE / 生抽)
                for kw, weight in spec["keywords"]:
                    k = kw if re.search(r"[\u4e00-\u9fff]", kw) else normalize(kw)
                    if not k:
                        continue
                    dist = _fuzzy_contains(norm, k)
                    if dist is None:
                        continue
                    base = 1.0 - dist / max(1, len(k))
                    conf = base * weight * (0.75 + 0.25 * min(1.0, text_conf))
                    evidence.append({
                        "condiment": key, "ocr_text": text,
                        "keyword": kw, "distance": dist,
                        "score": round(conf, 3),
                    })
                    if conf > best_conf:
                        best_key, best_conf = key, conf
                # 复合词元: 记录本帧内命中的框(允许跨框)
                for tok_a, tok_b in spec.get("compound", []):
                    for tok in (tok_a, tok_b):
                        t = normalize(tok)
                        if not t:
                            continue
                        if len(t) <= 4:
                            hit = t in norm
                        else:
                            lim = max(2, len(t) // 3)
                            hit = _fuzzy_contains(norm, t, limit=lim) is not None
                        if hit:
                            token_hits[key].setdefault(tok, []).append(text_conf)
                            token_texts[key].setdefault(tok, set()).add(text)

        # 跨框复合判断(同一帧内): 全部词元命中才成立
        for key, spec in CONDIMENTS.items():
            for tok_a, tok_b in spec.get("compound", []):
                confs_a = token_hits[key].get(tok_a, [])
                confs_b = token_hits[key].get(tok_b, [])
                if not confs_a or not confs_b:
                    continue
                conf = max(max(confs_a), max(confs_b))
                score = 0.85 * (0.75 + 0.25 * min(1.0, conf))
                texts = sorted(token_texts[key].get(tok_a, set()) |
                               token_texts[key].get(tok_b, set()))
                evidence.append({
                    "condiment": key,
                    "ocr_text": " + ".join(texts),
                    "keyword": f"{tok_a}+{tok_b}", "distance": 0,
                    "score": round(score, 3),
                })
                if score > best_conf:
                    best_key, best_conf = key, score

        if best_key is None or best_conf < self.min_conf:
            return {
                "condiment": None, "name_zh": "", "name_en": "",
                "confidence": round(best_conf, 3), "matched": False,
                "evidence": evidence[:6], "reason": "insufficient_evidence",
            }
        spec = CONDIMENTS[best_key]
        return {
            "condiment": best_key,
            "name_zh": spec["name_zh"], "name_en": spec["name_en"],
            "confidence": round(best_conf, 3), "matched": True,
            "evidence": [e for e in evidence if e["condiment"] == best_key][:6],
            "reason": "matched",
        }
