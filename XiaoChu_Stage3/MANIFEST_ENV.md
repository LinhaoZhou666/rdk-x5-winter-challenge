# XiaoChu 最终演示源码导出 · 脱敏环境与模型清单

导出日期：2026-12-18（板端时间） · 源项目：/home/sunrise/Chinese-Cooking-Assistant（RDK X5）
本清单不含任何 API Key、.env、Wi-Fi 密码、会话数据库、模型权重与日志。

## 一、环境版本（脱敏）

| 组件 | 版本 |
| --- | --- |
| 系统 | Ubuntu (RDK OS)，内核 Linux 6.1.83 aarch64 |
| TROS | 3.5.0（/etc/version，环境 /opt/tros/humble） |
| Python（系统 / .venv_vis / .venv_voice / .venv_xc_labels） | 3.10.12 |
| 视觉 venv (.venv_vis) 关键包 | hbm_runtime 3.0.9 · numpy 1.26.4 · opencv-python 4.11.0.86 · pillow 11.3.0 · scipy 1.10.1 |
| 语音 venv (.venv_voice) 关键包 | sherpa_onnx 2.0.4（含 sherpa-onnx-core 2.0.4） |
| LLM | DeepSeek API，provider=deepseek，model=deepseek-flash，base_url=https://api.deepseek.com（密钥仅运行时从环境变量 DEEPSEEK_API_KEY 读取，配置文件中无密钥） |
| ROS2 | Humble（随 TROS，mipi_cam / hobot_codec 启动节点） |
| 摄像头 | GS130W 双目，mipi_cam_dual_channel.launch.py，1280x1088，JPEG 编码质量 85 |

## 二、模型文件名清单（均未打包，仅登记文件名）

ASR（语音识别）:
- models/asr/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/model.int8.onnx（+ tokens.txt, LICENSE, README.md）

TTS 中文（语音合成）:
- models/tts/matcha-icefall-zh-baker/model-steps-3.onnx（+ tokens.txt, lexicon.txt, phone.fst, date.fst, number.fst, dict/ jieba 词典）
- models/tts/vocos-22khz-univ.onnx

TTS 英文:
- models/tts/matcha-icefall-en_US-ljspeech/model-steps-3.onnx（+ tokens.txt, lexicon.txt, espeak-ng-data/）
- models/lexicon-en-us.txt（CMUDict 词库）
- models/vocos-22khz-univ.onnx

TTS 备用（Kokoro，未在 voice.yaml 主链路使用）:
- models/kokoro-en-v0_19/model.onnx（+ voices.bin, tokens.txt）
- models/kokoro-int8-en/model.int8.onnx（+ voices.bin, tokens.txt）

OCR（调料瓶身识别）:
- models/paddleocr/en_PP-OCRv3_det_640x640_nv12.bin
- models/paddleocr/en_PP-OCRv3_rec_48x320_rgb.bin

VAD（语音活动检测）:
- models/vad/silero_vad.onnx

BPU 调料实验（models/xc_cn_v1，未用于最终演示主链路）:
- probe_only.bin · keys_candidate.txt

## 三、启动命令（最终演示实际使用）

1. 一键演示（相机 + JPEG 编码 + 视觉服务 + 语音助手，最终演示入口）:
   `./demo_mode.sh`（内部调用 camera_service.sh、tools/vision_service.sh，经 runtime/vision.sock 与 runtime/xc_demo_c.json 管理状态）
2. 相机服务单独启停: `./camera_service.sh {start|stop|status|restart}`（mipi_cam 双目 1280x1088 + hobot_codec JPEG 编码）
3. 调料视觉服务单独启停: `./tools/vision_service.sh {start|stop|status|restart}`（.venv_vis + TROS，UNIX socket）
4. 连续调料识别: `./tools/continuous_seasoning.sh [en|zh] [--duration N]`（前台，Ctrl+C 退出）
5. XiaoChu30 离线菜谱引擎（文字/桌面模拟）: `.venv_voice/bin/python -B XiaoChu30/run.py`（在线咨询模式 `run.py online`，复用 config/llm.yaml 与环境变量 DEEPSEEK_API_KEY）
6. XiaoChu20（旧预览，最终演示未使用，未打包）

## 四、打包范围

包含:
- src/（语音助手、调料视觉、秤读数全部源码；含调料识别 v4 集成文件 src/voice/xc_spice.py、src/voice/catalog.json、src/voice/seasoning_mode.py、src/condiment_reader/xc_guided_cn.py）
- tools/（vision_service.sh、continuous_seasoning.sh/.py、condiment_assist.py 等）
- tests/（不含 tests/images 大图目录与 __pycache__）
- config/（18 个 YAML/txt 配置模板，已核实无任何密钥）
- xc30_preview_01/XiaoChu30/（最终演示使用的 30 道内置配方引擎，recipes/ 30 个 YAML + offline/src 嵌入源码）
- xc_spice_preview_01/Spice30/（调料识别 v4 安装器源码 install.py/checks.py/bridge_check.py/catalog.json）
- camera_service.sh · demo_mode.sh · xiaochu_voice.py（TTS v15 补丁工具）
- MANIFEST_ENV.md（本清单）

排除:
- models/（模型权重与词表，见上文清单）
- logs/ · output/ · runtime/（运行日志、TTS/ASR 音频、会话 sqlite、状态文件）
- backups/ · .patch_*.py（历史备份与一次性补丁脚本）
- .venv_vis/ · .venv_voice/ · .venv_xc_labels/ · .pytest_cache/ · test_data/ · experiments/ · solver.bin · xc20_preview_01/（依赖目录、缓存、测试图与旧版预览）
