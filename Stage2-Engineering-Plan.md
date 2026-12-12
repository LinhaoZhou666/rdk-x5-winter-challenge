# Engineering plan for the countertop cooking assistant

**RDK X5 · Stage 2 · Linhao Zhou**

## 1. Prototype scope

My first test will use a bowl of water and my existing kitchen scale. I want to find out whether the assistant can tell me to stop pouring in time. A correct reading is useful only if I hear the cue before I overshoot.

The demonstration will start with questions about Kung Pao chicken and yuxiang pork. After I choose the pork dish, the assistant will use the weight I give it to calculate the sauce quantities. I will tare the scale and add each ingredient. I will then ask a question during a cooking step and record a taste preference for the next session. I will test timers separately with a stew example. Reading bottle labels and recognising loose spices are follow-up experiments.

## 2. Bill of materials

All items are on hand. For reused equipment, the source column identifies the existing kit or owner. I will check the microphone connector and audio routing on the board before relying on voice input.

| Item | Qty. | Supplier, model or source | Power and interface |
|---|---:|---|---|
| Development board | 1 | D-Robotics RDK X5 | USB-C power, Wi-Fi for SSH, onboard CPU and BPU |
| Power supply | 1 | Existing board supply | Check the adapter label against the X5 requirement of 5 V, 5 A via USB-C |
| System card | 1 | Existing microSD card from Stage 1 | Board-powered microSD slot, RDKOS 3.5.0 Desktop |
| Stereo camera | 1 | D-Robotics GS130W | Board camera interfaces, left image for the scale display |
| Camera ribbon cables | 2 | GS130W kit | MIPI CSI-2, one cable per camera connection |
| Wired earphones with microphone | 1 set | Personal equipment | Microphone input only. Verify the plug, compatible capture input and recording level |
| Speaker | 1 | Personal equipment | Self-powered, Bluetooth audio output. Measure playback latency |
| Digital kitchen scale | 1 | Existing household scale | Battery-powered, gram display and manual tare. The camera reads the display optically |

Hardware specifications follow the D-Robotics RDK X5 setup guide and the GS130W camera quick start guide.

## 3. Integration milestones

I will first check that the camera can see the scale while I pour and that I can record a command and play a reply. I will then test dish selection, recipe scaling and weight recognition separately before connecting the modules through ROS 2. Once the readings and audio are reliable, I will test cooking prompts, timers and saved preferences in a complete session. The full sequence of tasks through the final demonstration is in `ROADMAP.md`.

The camera publishes timestamped frames. The scale reader will keep the source timestamp and publish the weight, validity and stability. The guide will use readings acquired after the latest tare confirmation and reject expired readings. I will log the frame time, prompt time and audible response to distinguish recognition delays from speaker delays. The ROS 2 topics and message types are listed in `Stage2-Architecture.md`.

## 4. Five main risks

| Risk | Trigger | Mitigation | Fallback |
|---|---|---|---|
| Display glare or occlusion | Fewer than 18 of 20 stable readings match, or the decimal point disappears | Fix the camera at an oblique angle, keep the full display in frame and test with a bowl in place | Pause the pour and ask the cook to read out the stable weight |
| Late stop cue | Fewer than 8 of 10 water pours finish within 18–22 g for a 20 g target | Measure the delay from camera frame to audible cue and move the slow-down prompt earlier | Ask for small additions, pausing between them to confirm the weight |
| Unreliable audio | The board cannot record the microphone, a prompt is missed, or the speaker triggers a false command | Test recording and playback independently, select separate input and output devices and check playback status | Use a keyboard confirmation and visible prompts during development. Record any audio limitation in the demo |
| Model deployment or throughput | The digit model fails to load on the BPU or updates fall below 5 per second with speech input active | Test the model on the X5 early, crop the display and process the latest frame | Try a smaller compatible model. Manual entry can test the recipe logic while BPU deployment is unresolved. Report BPU results only after an on-board run |
| Incorrect step or preference | A repeat request advances the recipe, a timer starts twice, or a taste change affects another dish | Track the current step, accept one timer start per step and save taste preferences by dish after confirmation | Restore the last confirmed step, use the base recipe and ask before reapplying a preference |

## 5. Planned repository layout

| Path | Contents |
|---|---|
| `README.md`, `evidence/` | Project entry point, Stage 1 evidence and links to later stages |
| `Stage2-*.md`, `ROADMAP.md` | Proposal, system architecture, engineering plan and milestones |
| `src/` | ROS 2 packages for scale reading, voice input, cooking guidance, voice output and custom messages |
| `launch/` | Launch files for sensor checks and the integrated demonstration |
| `models/` | Model sources, conversion notes, runtime requirements and download instructions |
| `config/` | Recipe quantities, step cues, display crop and timing settings |
| `tests/` | Reference readings, timed pours, command sequences and preference checks |
| `docs/` | Calibration, recovery steps, measured benchmarks and final demonstration links |

Only the Stage 1 evidence and design documents are available at the planning stage. Implementation folders will be added as the corresponding work is completed.
