#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TTS CPU 线程数压测：num_threads ∈ {2,3,4,6}，五档文本各合成一次。

- 每个线程数配置在独立子进程里跑（--child 模式），避免多个 ONNX 会话
  同时驻留内存互相干扰；
- 每个配置先用一条短句热身（排除首次推理的初始化开销），再计时；
- 记录：模型加载、每档文本合成耗时/音频时长/RTF、进程 CPU%、RSS/峰值、温度；
- 结果写入 tests/audio/tts_thread_bench.json 并打印汇总表。

用法（板端项目根目录）：.venv_voice/bin/python tests/audio/tts_thread_bench.py
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = ROOT / "tests" / "audio" / "tts_thread_bench.json"
THREADS_LIST = [2, 3, 4, 6]
TEXTS = {
    "15字": "今天我们来做一道番茄炒蛋吧。",
    "30字": "好的，今天我们来做一道番茄炒蛋。请先准备两个番茄和三个鸡蛋。",
    "60字": ("好的，今天我们来做一道番茄炒蛋。请先准备两个番茄和三个鸡蛋。"
             "锅里倒少许油，油热后先炒鸡蛋，炒至八成熟盛出备用。然后加入番茄翻炒。"),
    "100字": ("好的，今天我们来做一道番茄炒蛋。请先准备两个番茄和三个鸡蛋。"
              "锅里倒少许油，油热后先炒鸡蛋，炒至八成熟盛出备用。然后加入番茄翻炒。"
              "加入少许盐和糖调味，小火煮两分钟，让汤汁变得浓稠一些。最后把鸡蛋倒回锅里。"),
    "150字": ("今天我们来做一道红烧肉。请先准备五花肉五百克，切成三厘米见方的块。"
              "锅里放少许油，加入冰糖小火炒出糖色。把肉块下锅翻炒上色，"
              "加入料酒、生抽和老抽。倒入热水没过肉面，大火烧开后转小火炖四十分钟。"
              "最后开大火收汁，汤汁浓稠就可以出锅了。趁热吃味道最好。"),
}


def temps() -> dict:
    out = {}
    for z in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            out[z.name] = round(int((z / "temp").read_text().strip()) / 1000, 1)
        except Exception:
            pass
    return out


def vm(key: str) -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(key + ":"):
            return int(line.split()[1])
    return 0


def child(threads: int) -> dict:
    """子进程：加载一次模型，热身后依次合成五档文本。"""
    sys.path.insert(0, str(ROOT / "src" / "voice"))
    # 生成临时配置（放 config/ 下以保持 _project_root 解析正确）
    with open(ROOT / "config" / "voice.yaml", encoding="utf-8") as f:
        full = yaml.safe_load(f)
    full["tts"]["num_threads"] = threads
    tmp_cfg = ROOT / "config" / f"tts_bench_{threads}.yaml"
    with open(tmp_cfg, "w", encoding="utf-8") as f:
        yaml.safe_dump(full, f, allow_unicode=True)

    from tts_engine import TTSEngine
    engine = TTSEngine(str(tmp_cfg))
    tmp_cfg.unlink()
    engine.synthesize("热身。")            # 首次推理初始化，不计时

    t_before = temps()
    cpu0, wall0 = time.process_time(), time.monotonic()
    rows = []
    for label, text in TEXTS.items():
        r = engine.synthesize(text)
        rows.append({"label": label, "chars": len(text),
                     "synth_s": round(r.elapsed_s, 3),
                     "audio_s": round(r.duration_s, 3),
                     "rtf": round(r.rtf, 3)})
    cpu_pct = (time.process_time() - cpu0) / (time.monotonic() - wall0) * 100
    return {
        "threads": threads,
        "load_s": round(engine.load_time_s, 3),
        "rows": rows,
        "cpu_pct": round(cpu_pct, 1),
        "rss_kb": vm("VmRSS"), "peak_kb": vm("VmHWM"),
        "temp_before": t_before, "temp_after": temps(),
    }


def main() -> int:
    results = []
    for n in THREADS_LIST:
        print(f"\n===== num_threads={n} =====", flush=True)
        proc = subprocess.run(
            [sys.executable, __file__, "--child", "--threads", str(n)],
            capture_output=True, text=True, timeout=900)
        if proc.returncode != 0:
            print(proc.stdout[-500:], proc.stderr[-500:], sep="\n")
            return 1
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        results.append(data)
        print(f"load={data['load_s']}s cpu={data['cpu_pct']}% "
              f"rss={data['rss_kb']}kB peak={data['peak_kb']}kB")
        for r in data["rows"]:
            print(f"  {r['label']:>5} synth={r['synth_s']:>6.2f}s "
                  f"audio={r['audio_s']:>6.2f}s RTF={r['rtf']:.3f}")

    print("\n===== 汇总（总合成耗时 / 平均RTF）=====")
    print(f"{'threads':>8} {'总synth':>9} {'平均RTF':>9}")
    best, best_total = None, 1e9
    for d in results:
        total = sum(r["synth_s"] for r in d["rows"])
        avg_rtf = sum(r["rtf"] for r in d["rows"]) / len(d["rows"])
        if total < best_total:
            best, best_total = d["threads"], total
        print(f"{d['threads']:>8} {total:>8.2f}s {avg_rtf:>9.3f}")
    print(f"推荐 num_threads={best}（总合成耗时最短 {best_total:.2f}s）")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"results": results, "recommended_threads": best},
                  f, ensure_ascii=False, indent=2)
    print(f"报告：{OUT_JSON}")
    return 0


if __name__ == "__main__":
    if "--child" in sys.argv:
        t = int(sys.argv[sys.argv.index("--threads") + 1])
        print(json.dumps(child(t), ensure_ascii=False))
    else:
        sys.exit(main())
