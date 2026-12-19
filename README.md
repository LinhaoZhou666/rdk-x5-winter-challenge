# XiaoChu — Bilingual Chinese Cooking Assistant

**Robotics Dream Keeper Challenge — Winter 2026 | Linhao Zhou**

XiaoChu is an AI-powered cooking assistant based on the RDK X5, featuring bilingual voice interaction, 30 built-in Chinese recipes, AI recipe consultation, and BPU-accelerated seasoning recognition.

## Stage 3 — Final Project
### Demo Videos

- [English Demonstration](https://youtu.be/VlFtFobOesE)
- [Chinese Demonstration](https://youtu.be/h8rdGSQt-X4)
### Project Documentation

- [Source Code and Project Documentation](XiaoChu_Stage3/)
- [Quick Start Guide](XiaoChu_Stage3/docs/quick_start.md)
- [Technical Report](XiaoChu_Stage3/docs/technical_report.md)
- [Benchmark Report](XiaoChu_Stage3/docs/benchmark_report.md)
- [Development Process](XiaoChu_Stage3/docs/development_process.md)

## Stage 2 — Project Design

- [Project Proposal](Stage2-Proposal-EN.md)
- [System Architecture](Stage2-Architecture.md)
- [Engineering Plan](Stage2-Engineering-Plan.md)

---

## Stage 1 — My first live detection on the RDK X5

### 1. Getting the board running

I used RDK Studio on Windows to flash RDKOS 3.5.0 Desktop onto a microSD card. I put the card into my RDK X5, connected it to my monitor and saw the desktop for the first time. Then I connected the board to Wi-Fi and logged in from my PC over SSH.

[Flash screenshot](evidence/flash-complete.png) · [SSH session](evidence/ssh-camera-topics.png)

### 2. Getting a live camera view

I followed the [GS130W camera guide](https://d-robotics.github.io/accessories_stereo_camera_doc/en/stereo_camera_gs130w/quick_start/) and connected the stereo camera to the X5 with the two MIPI CSI-2 ribbon cables. I could see both camera views on my PC. When I gave a thumbs-up, it showed up in both views.

![My thumbs-up in both camera views](evidence/stereo-preview.png)

### 3. Detecting a person

I wanted to see whether the board could tell what was in the picture. The first YOLO demo tried to start the camera again, so I kept the working camera stream running and gave YOLOv8n the left camera's image. When I leaned into the frame, a box labelled `person` appeared around me. The model ran on the X5, and I could see the result in my browser.

![The camera detected me as a person](evidence/live-person.png)

<details>
<summary>Camera and YOLO commands</summary>

I used the ROS 2 Humble tools and YOLOv8n model supplied with the RDK image. I ran the camera and detector in separate SSH terminals.

Start the stereo camera:

```bash
source /opt/tros/humble/setup.bash
ros2 launch mipi_cam mipi_cam_dual_channel.launch.py mipi_image_width:=1280 mipi_image_height:=1088
```

Run YOLO on the left camera stream:

```bash
source /opt/tros/humble/setup.bash
cd /opt/tros/humble/lib/dnn_node_example
ros2 run dnn_node_example example --ros-args -p feed_type:=1 -p is_shared_mem_sub:=0 -p ros_img_topic_name:=/image_left_raw -p config_file:=config/yolov8workconfig.json
```

[Detector output on my X5](evidence/yolo-terminal.png)

</details>
