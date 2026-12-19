# XiaoChu — Technical Report

**Robotics Dream Keeper Challenge — Winter 2026 | Stage 3 | Linhao Zhou**

## 1. Problem and Design Objective

For Chinese cooking beginners and people from other countries who want to try Chinese cuisine, determining the correct proportions of ingredients and seasonings can be difficult. Many Chinese recipes use descriptions such as “a little” or “to taste” without providing exact quantities based on the actual weight of the ingredients.

To address this problem, I developed XiaoChu, an intelligent cooking assistant that calculates ingredient and seasoning quantities and provides step-by-step cooking guidance.

Another challenge, particularly for people unfamiliar with Chinese cuisine, is identifying different Chinese seasonings and understanding their uses. Even after purchasing these products, users often need to search online for instructions.

XiaoChu simplifies this process by identifying seasoning labels through a camera and explaining their uses directly. The system supports both Chinese and English, making Chinese home cooking easier to learn.

## 2. Implemented Functions

| Function | Description |
|---|---|
| Cooking guidance | 30 built-in Chinese recipes with weight-based ingredient and seasoning calculations, preparation instructions and step-by-step cooking guidance. |
| Bilingual interaction | Chinese and English voice interaction, with language switching during use. |
| AI recipe consultation | Access to the DeepSeek API for ingredient quantities, seasoning proportions and cooking instructions for dishes outside the built-in recipe library. |
| Seasoning recognition | BPU-accelerated OCR combined with a local vocabulary of 30 seasoning categories to identify seasoning labels and explain their uses. |
| Cooking assistance | Supports questions, repeated instructions and timers during cooking. |
| Taste preferences | Stores the user's saltiness preferences and adjusts relevant seasoning quantities the next time the same dish is prepared. |

## 3. Hardware and Development Environment

### 3.1 Hardware

| Component | Purpose |
|---|---|
| D-Robotics RDK X5 | Main computing platform for voice interaction, recipe calculations and image inference |
| GS130W stereo camera | Captures images of seasoning labels |
| Earphone microphone | Receives voice commands |
| Bluetooth speaker or earphones | Plays voice responses |
| HDMI display | Displays system status and recognition results |

### 3.2 Software Environment

| Software | Version |
|---|---|
| Operating system | Ubuntu / RDK OS |
| Linux kernel | 6.1.83 aarch64 |
| ROS 2 | Humble |
| TROS | 3.5.0 |
| Python | 3.10.12 |
| HBM Runtime | 3.0.9 |
| sherpa-onnx | 2.0.4 |
| OpenCV | 4.11.0.86 |
| NumPy | 1.26.4 |

## 4. System Architecture

XiaoChu consists of three main systems: voice interaction, cooking guidance and visual recognition.

### 4.1 Voice Interaction

```text
Microphone
     ↓
Voice Activity Detection (VAD)
     ↓
Automatic Speech Recognition (ASR)
     ↓
Command Processing
     ↓
Response Generation
     ↓
Text-to-Speech (TTS)
     ↓
Audio Output
```

Voice activity detection, speech recognition and speech synthesis run on the CPU of the RDK X5.

### 4.2 Cooking Guidance

```text
User selects a dish
        ↓
Check the local recipe library
        ├── Available → Local recipe → Quantity calculation
        │                             and cooking guidance
        │
        └── Unavailable → DeepSeek API → Recipe consultation
```

The built-in recipes are stored locally as structured files. The system calculates ingredient and seasoning quantities based on the main ingredient weight provided by the user and manages the current cooking step.

### 4.3 Visual Recognition

```text
GS130W Camera
       ↓
ROS 2 Image Stream
       ↓
Image Preprocessing (CPU)
       ↓
PP-OCRv3 Text Detection and Recognition (BPU)
       ↓
Seasoning Matching and Multi-frame Confirmation (CPU)
       ↓
Voice Controller
       ↓
Spoken Seasoning Name and Usage
```

The vision service communicates with the voice controller through a local Unix socket. The camera captures images in the background, and the vision service processes the latest available frame to avoid accumulating outdated images.

## 5. Technical Implementation

### 5.1 AI Models and Computing Resources

| Function | Model or Runtime | Processing Location |
|---|---|---|
| Voice activity detection | Silero VAD | CPU |
| Speech recognition | SenseVoice-Small INT8 | CPU |
| Chinese and English speech synthesis | Matcha / Vocos | CPU |
| Text detection | PP-OCRv3 Detection | BPU |
| Text recognition | PP-OCRv3 Recognition | BPU |
| Image preprocessing and seasoning matching | OpenCV / Python | CPU |
| Local recipe calculations | Python | CPU |
| External recipe consultation | DeepSeek API | Cloud |

The PP-OCRv3 models are loaded and executed using the D-Robotics HBM Runtime.

The text detection model uses a 640 × 640 NV12 input, while the English text recognition model uses a 320 × 48 RGB input.

Speech recognition and voice activity detection use 16 kHz mono audio.

### 5.2 System Interfaces and Software Modules

| Interface or Module | Purpose |
|---|---|
| `/image_combine_raw` | ROS 2 camera image topic |
| `vision_service.py` | Camera image reception and OCR inference management |
| `runtime/vision.sock` | Local communication between the vision service and voice controller |
| `ocr_engine.py` | Image processing, text detection and text recognition |
| `voice_assistant.py` | Voice interaction and user command processing |
| `kitchen.py` | Recipe quantity calculations and cooking step management |
| `recipes/` | Storage of the 30 built-in recipes |
| `consult.py` | External AI recipe consultation |
| `xc_spice.py`, `catalog.json` | Seasoning matching, recognition confirmation and usage explanations |

## 6. Camera Calibration and Recognition

### 6.1 Camera Configuration

The GS130W stereo camera is configured with a resolution of 1280 × 1088.

The vision service uses the TOP camera channel and rotates the image clockwise by 90 degrees to obtain the correct orientation of the seasoning label.

A predefined region of interest (ROI) is used for text recognition to reduce interference from the background.

| Parameter | Value |
|---|---|
| Horizontal ROI range | 0.06–0.64 |
| Vertical ROI range | 0.42–0.97 |
| Minimum text recognition confidence | 0.45 |
| Maximum frame age | 1.0 seconds |

### 6.2 Seasoning Matching and Multi-frame Confirmation

Single-frame OCR results can be affected by lighting, reflections and text recognition errors. To improve recognition stability, XiaoChu uses a multi-frame voting mechanism.

A seasoning is confirmed when at least three consistent category results are obtained within the latest five eligible observations.

For similar seasonings, such as light and dark soy sauce, the system uses keywords and category conflict rules to distinguish between them.

If the recognition result is unclear, the user is asked to adjust the position of the bottle and try again.

Detailed inference speed, response time and computing resource measurements are provided in the Benchmark Report.

## 7. Safety and Failure Recovery

XiaoChu is an interactive cooking assistant. All physical cooking operations are performed by the user.

| Problem | Recovery |
|---|---|
| Unclear seasoning label or recognition failure | Ask the user to adjust the bottle angle or try again |
| Camera or vision service failure | Exit recognition mode, check and restart the vision service |
| Unrecognised voice command | Ask the user to repeat the command |
| Network or external AI service failure | Continue using the built-in recipes |
| High board temperature | Stop the system and check cooling and ventilation |

The main limitations are lighting conditions, label reflections, OCR character coverage and background noise. Performance measurements and testing conditions are described in the Benchmark Report.
