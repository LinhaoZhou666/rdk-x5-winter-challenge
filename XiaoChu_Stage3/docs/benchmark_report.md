# XiaoChu — Performance and Reliability Report

**Robotics Dream Keeper Challenge — Winter 2026 | Stage 3 | Linhao Zhou**

## 1. Test Environment

| Item | Configuration |
|---|---|
| Hardware platform | D-Robotics RDK X5 |
| Camera | GS130W stereo camera |
| Camera resolution | 1280 × 1088 |
| ROS 2 | Humble |
| TROS | 3.5.0 |
| HBM Runtime | 3.0.9 |
| sherpa-onnx | 2.0.4 |

Performance figures are based on recorded RDK X5 operation. The final v4 seasoning recognition measurements include all 198 complete dashboard snapshots; averages are calculated across these snapshots.

## 2. AI Models and Computing Resources

| Function | AI model | Input | Runtime | Processor |
|---|---|---|---|---|
| Text detection | PP-OCRv3 Detection | 640 × 640 NV12 | HBM Runtime | BPU |
| Text recognition | PP-OCRv3 Recognition | 320 × 48 RGB (English recognizer) | HBM Runtime | BPU |
| Voice activity detection | Silero VAD | 16 kHz mono audio | sherpa-onnx | CPU |
| Speech recognition | SenseVoice-Small INT8 | 16 kHz mono audio | sherpa-onnx | CPU |
| Chinese and English speech synthesis | Matcha / Vocos | Text | sherpa-onnx | CPU |

XiaoChu uses the RDK X5 BPU for OCR model inference and the CPU for voice interaction, recipe calculations and control logic.

## 3. System Performance

### 3.1 Seasoning Recognition

| Metric | Mean | Minimum | Maximum |
|---|---:|---:|---:|
| Camera capture rate (FPS) | 16.14 | 7.76 | 22.07 |
| Reported OCR inference rate (FPS) | 0.96 | 0.83 | 1.47 |
| Reported OCR inference latency (ms) | 931.8 | 52.0 | 1533.8 |
| BPU usage (%) | 31.8 | 0.0 | 81.0 |
| CPU usage (%) | 75.2 | 68.3 | 97.1 |
| Board temperature (°C) | 85.1 | 84.4 | 85.8 |

The OCR figures describe the reported pipeline rather than isolated model inference performance. Board temperature was high; ambient temperature, cooling conditions and throttling state were not recorded. See the [dashboard measurements](../evidence/seasoning_v4_dashboard.csv).

### 3.2 Bilingual Cooking Guidance

| Language | Recorded turns | Mean response time (s) | Minimum (s) | Maximum (s) |
|---|---:|---:|---:|---:|
| English | 16 | 2.30 | 1.81 | 3.22 |
| Chinese | 15 | 2.56 | 1.95 | 3.32 |

These software-reported response times come from earlier local recipe sessions without a cloud request; they are not acoustic latency measurements. See the [voice test results](../evidence/local_recipe_voice_summaries.csv).

### 3.3 Cloud AI Recipe Consultation

For dishes outside the local recipe library, XiaoChu uses the DeepSeek API to request cooking information.

| Request type | Recorded requests | Reported response times (s) |
|---|---:|---|
| Recipe consultation | 2 | 1.01, 1.73 |
| Follow-up consultation | 1 | 0.77 |

These are logged consultation-route timings, not complete speech-to-speech response times. See the [consultation measurements](../evidence/cloud_recipe_consultation.csv).

## 4. Reliability and Concurrent Workloads

### 4.1 Continuous Operation

| Metric | Recorded result |
|---|---|
| Continuous recognition sessions | 3 |
| Session durations | 201.36 s / 172.73 s / 20.14 s |
| Longest continuous session | 201.36 s |
| Total reported inference count | 360 |
| Total recorded stream errors | 1 |

The session durations and counts are the last logged observations for each run. These figures describe continuous operation, not labeled recognition accuracy.

### 4.2 Concurrent Workloads

XiaoChu uses an independent BPU-accelerated vision service and CPU-based voice interaction. The logs show continuous vision operation and voice turns within the same sessions. Exact simultaneous audio playback and OCR inference timing was not measured.

### 4.3 Functional Tests

| Test suite | Passed |
|---|---:|
| Full bilingual recipe journeys (30 recipes × 2 languages) | 60 |
| Seasoning recognition rule and regression checks | 17 |

These tests were rerun offline against the final exported source. They are software checks, not hardware recognition accuracy measurements. Detailed results, including older test failures, are available in the [evidence directory](../evidence/README.md).

