#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""流式 TTS 离线单元测试（play=False：不出声、不录音、不调 API）。

验证项：
1.  整段文本经分句后逐句合成，句子拼接与原文一致（不丢字、不重复）
2.  首句音频就绪时间（first_voice_s）显著早于整段合成耗时（流式收益存在）
3.  常用语缓存命中：synth_s=0 且 cached=True
4.  口头语识别：首句为口头语时 first_voice_content_s 落在首个有效内容句
5.  数字/小数/单位不被切断（一百二十五点五克 完整保留在同一句）
6.  无标点尾巴经 flush 完整合成
7.  有界队列反压：max_pending_sentences=2 时 150 字长文本仍能完整走完
8.  统计字段齐全且单调合理
9.  abort() 立即中止且不挂起
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "voice"))

from tts_engine import get_engine          # noqa: E402
from stream_tts import StreamSpeaker       # noqa: E402

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS  {name}" + (f"（{detail}）" if detail else ""))
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {detail}")


engine = get_engine(str(ROOT / "config" / "voice.yaml"))
print(f"[load] TTS {engine.load_time_s:.2f}s, sr={engine.sample_rate}")
root = ROOT

# 1+2) 基本流式：顺序、完整性与首句就绪
print("\n== 测试 1/2：分句完整性与流式首句就绪 ==")
text60 = ("好的，今天我们来做一道番茄炒蛋。请先准备两个番茄和三个鸡蛋。"
          "锅里倒少许油，油热后先炒鸡蛋，炒至八成熟盛出备用。然后加入番茄翻炒。")
sp = StreamSpeaker(engine, root, {"warm_cache_on_init": False})
t0 = time.monotonic()
whole = engine.synthesize(text60)
whole_s = whole.elapsed_s
sp2 = StreamSpeaker(engine, root, {"warm_cache_on_init": False})
stats = sp2.speak_text(text60, play=False)
joined = " ".join(s["text"] for s in stats.sentences)
check("句子拼接与原文一致（不丢字不重复）",
      joined.replace(" ", "") == text60.replace(" ", ""),
      f"{len(stats.sentences)} 句")
check("首句就绪早于整段合成", (stats.first_voice_s or 99) < whole_s,
      f"first_voice={stats.first_voice_s}s < whole={whole_s:.2f}s")
check("first_voice <= first_content <= elapsed",
      stats.first_voice_s is not None and stats.first_voice_content_s is not None
      and stats.first_voice_s <= stats.first_voice_content_s
      and stats.first_voice_content_s <= stats.elapsed_s,
      f"{stats.first_voice_s} <= {stats.first_voice_content_s} <= {stats.elapsed_s}")
check("audio 总时长与句子时长和一致",
      abs(sum(s["duration_s"] for s in stats.sentences) - stats.play_total_s) < 0.05,
      f"{stats.play_total_s:.2f}s")

# 3) 缓存命中
print("\n== 测试 3：常用语缓存命中 ==")
sp3 = StreamSpeaker(engine, root)  # 默认 warm_cache_on_init=True
made = sp3.warm_cache()
stats3 = sp3.speak_text("好的。我们现在开始准备食材。", play=False)
check("口头语句命中缓存", stats3.sentences and stats3.sentences[0]["cached"],
      f"made={made}, s0={stats3.sentences[0] if stats3.sentences else None}")

# 4) 口头语不计为首个有效内容
print("\n== 测试 4：首句口头语识别 ==")
check("first_voice_content 落在第二句（首个有效内容）",
      len(stats3.sentences) >= 2
      and abs(stats3.first_voice_content_s - stats3.sentences[1]["ready_s"]) < 0.2,
      f"content={stats3.first_voice_content_s}, s1_ready={stats3.sentences[1]['ready_s'] if len(stats3.sentences) > 1 else '?'}")

# 5) 数字/小数不被切断
print("\n== 测试 5：数字与小数完整性 ==")
text_num = "目前已经加入了一百二十五点五克番茄，还需要继续加入七十四点五克。"
sp4 = StreamSpeaker(engine, root, {"warm_cache_on_init": False})
st4 = sp4.speak_text(text_num, play=False)
num_ok = any("一百二十五点五克" in s["text"] for s in st4.sentences) and \
    any("七十四点五克" in s["text"] for s in st4.sentences)
check("小数与单位完整保留", num_ok,
      " | ".join(s["text"] for s in st4.sentences))

# 6) 无标点尾巴 flush
print("\n== 测试 6：无标点尾巴完整合成 ==")
sp5 = StreamSpeaker(engine, root, {"warm_cache_on_init": False})
st5 = sp5.speak_text("今天想吃点什么呢", play=False)  # 故意不加标点
check("尾巴经 flush 保留", st5.sentences and
      st5.sentences[-1]["text"].endswith("呢"),
      " | ".join(s["text"] for s in st5.sentences))

# 7) 有界队列反压
print("\n== 测试 7：有界队列（max_pending=2）不丢句 ==")
text150 = ("今天我们来做一道红烧肉。请先准备五花肉五百克，切成三厘米见方的块。"
           "锅里放少许油，加入冰糖小火炒出糖色。把肉块下锅翻炒上色，"
           "加入料酒、生抽和老抽。倒入热水没过肉面，大火烧开后转小火炖四十分钟。"
           "最后开大火收汁，汤汁浓稠就可以出锅了。趁热吃味道最好。")
sp6 = StreamSpeaker(engine, root,
                    {"warm_cache_on_init": False, "max_pending_sentences": 2})
st6 = sp6.speak_text(text150, play=False)
j6 = "".join(s["text"] for s in st6.sentences).replace(" ", "")
check("150 字文本全部句合成分句无损",
      j6 == text150.replace("，", "").replace("。", "")
      or j6.replace("。", "").replace("，", "") ==
      text150.replace("。", "").replace("，", ""),
      f"{len(st6.sentences)} 句, {st6.elapsed_s:.1f}s")

# 8) 统计字段
print("\n== 测试 8：统计字段齐全 ==")
need = ["text", "first_voice_s", "first_voice_content_s", "synth_total_s",
        "play_total_s", "elapsed_s", "sentences", "playback_backend"]
st_all = st6
missing = [k for k in need if not hasattr(st_all, k)]
check("StreamStats 字段齐全", not missing, f"missing={missing}")
check("playback_backend=none（离线测试模式）", st_all.playback_backend == "none")

# 9) abort 不挂起
print("\n== 测试 9：abort() 立即中止 ==")
sp7 = StreamSpeaker(engine, root, {"warm_cache_on_init": False})
sp7.begin()
sp7.feed_delta(text150)
t_abort = time.monotonic()
sp7.abort()
abort_s = time.monotonic() - t_abort
check("abort 快速返回", abort_s < 2.0, f"{abort_s:.2f}s")
check("aborted 标记", sp7.stats.aborted)

print(f"\n结果：{PASS} 通过，{FAIL} 失败，共 {PASS + FAIL} 项")
sys.exit(1 if FAIL else 0)
