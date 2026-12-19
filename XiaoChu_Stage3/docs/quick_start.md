# XiaoChu — Quick Start

## 1. Hardware and Software Environment

**Hardware:** RDK X5, GS130W stereo camera, microphone, and speaker or earphones.

| Component | Version |
|---|---|
| Operating system | Ubuntu / RDK OS |
| ROS 2 | Humble |
| TROS | 3.5.0 |
| Python | 3.10.12 |
| HBM Runtime | 3.0.9 |
| sherpa-onnx | 2.0.4 |
| OpenCV | 4.11.0.86 |
| NumPy | 1.26.4 |

Configure the board, camera, TROS and HBM Runtime using the [official RDK documentation](https://developer.d-robotics.cc/). Download this repository or clone it using its public repository URL. The service scripts expect the project at `/home/sunrise/Chinese-Cooking-Assistant`; for a different installation path, adjust `BASE` in `camera_service.sh` and `tools/vision_service.sh`.

The project uses two Python virtual environments:

- `.venv_vis`: vision inference.
- `.venv_voice`: speech interaction and cooking guidance.

On a newly configured board, create the environments (not needed if they already exist):

```bash
python3 -m venv --system-site-packages .venv_vis
python3 -m venv --system-site-packages .venv_voice
.venv_vis/bin/python -m pip install numpy==1.26.4 opencv-python==4.11.0.86 pillow==11.3.0 scipy==1.10.1 PyYAML pyclipper
.venv_voice/bin/python -m pip install sherpa-onnx==2.0.4 numpy==1.26.4 PyYAML
```

Install the board-compatible HBM Runtime and ROS 2 camera packages through the official RDK instructions; check that they are importable inside the vision environment. The audio path uses PulseAudio utilities (`parec`, `paplay`, `pacat`). Select working audio devices in `config/voice_assistant.yaml` and `config/voice.yaml`. See the [environment manifest](../MANIFEST_ENV.md) for additional recorded versions and paths. These setup instructions reflect the existing board configuration; a clean-image installation was not independently tested.

## 2. Model Preparation

Obtain the appropriate model files and place them in the project directory as follows.

| Model | Purpose | Resource and configured path |
|---|---|---|
| PP-OCRv3 Detection | Text detection | [D-Robotics Model Zoo](https://github.com/D-Robotics/rdk_model_zoo), RDK X5 PaddleOCR sample: `models/paddleocr/en_PP-OCRv3_det_640x640_nv12.bin` |
| PP-OCRv3 Recognition | Text recognition | Same official model source: `models/paddleocr/en_PP-OCRv3_rec_48x320_rgb.bin` |
| Silero VAD | Voice activity detection | [sherpa-onnx resources](https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html): `models/vad/silero_vad.onnx` |
| SenseVoice-Small INT8 | Speech recognition | [SenseVoice resources](https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html): `models/asr/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/` (model.int8.onnx, tokens.txt) |
| Matcha / Vocos (Chinese) | Speech synthesis | [Matcha resources](https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/matcha.html): `models/tts/matcha-icefall-zh-baker/` and `models/tts/vocos-22khz-univ.onnx` |
| Matcha / Vocos (English) | Speech synthesis | [English Matcha resources](https://k2-fsa.github.io/sherpa/onnx/tts/all/English/matcha-icefall-en_US-ljspeech.html): `models/tts/matcha-icefall-en_US-ljspeech/` and the same Vocos model |

Include the accompanying tokens, lexicons, dictionaries and FST files required by `config/voice.yaml`. Confirm paths against the environment manifest and configuration files. Model weights are not included in this repository; follow the applicable upstream terms (see [NOTICE](../NOTICE)). The optional Chinese OCR model is not a required component; its provenance and activation in the recorded benchmark have not been independently verified.

## 3. Launch XiaoChu

### 3.1 Project directory

```bash
cd /home/sunrise/Chinese-Cooking-Assistant
```

### 3.2 Start the camera and vision service

With no other camera/vision stack active:

```bash
source /opt/tros/humble/setup.bash
bash demo_mode.sh check
bash demo_mode.sh start
bash demo_mode.sh status
```

### 3.3 Start the voice assistant

English:

```bash
.venv_voice/bin/python -B xc30_preview_01/XiaoChu30/run.py voice --mode llm --lang en
```

Chinese:

```bash
.venv_voice/bin/python -B xc30_preview_01/XiaoChu30/run.py voice --mode llm --lang zh
```

Wait for the models to finish loading. For optional cloud recipe consultation, set your personal `DEEPSEEK_API_KEY` securely in the shell before launching the assistant. Do not commit credentials to the repository.

### 3.4 Example voice commands

| Command | Function |
|---|---|
| Menu | View recipes |
| Start prep | Begin preparation |
| Start cooking | Begin cooking |
| Start seasoning recognition | Begin seasoning recognition |
| What about this? | Scan the next bottle |

Follow the assistant's prompts.

### 3.5 Text-only mode

To try the built-in recipe workflow without robot hardware, install PyYAML in a Python environment, then run from the project root:

```bash
python3 -B xc30_preview_01/XiaoChu30/run.py text en
```

Type `zh` or `en` to change language and `q` to quit.

## 4. Stop and Recover

Press Ctrl+C to exit the voice assistant, then stop the camera and vision service:

```bash
bash demo_mode.sh stop
bash demo_mode.sh status
```

If a service fails, check its status and logs in `logs/`. Ensure the previous stack has stopped and the board is operating normally before restarting. Avoid running two camera stacks at once or disconnecting power while services are running.
