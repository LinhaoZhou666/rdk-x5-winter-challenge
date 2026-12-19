#!/bin/bash
# camera_service.sh — GS130W 双目摄像头 + 网页预览 管理脚本（项目级，不改系统配置）
# 用法: ./camera_service.sh {start|stop|status|restart}
# 依赖: /opt/tros/humble 环境；cam-service(系统服务) 与本脚本无关，不会被停止
BASE=/home/sunrise/Chinese-Cooking-Assistant
LOGS=$BASE/logs

start_all() {
  source /opt/tros/humble/setup.bash
  mkdir -p "$LOGS"
  if pgrep -f "launch mipi_cam mipi_cam_dual_channel.launch.py" >/dev/null; then
    echo "[start] 摄像头已在运行，跳过"; return 1
  fi
  cd "$BASE" || return 1
  setsid nohup ros2 launch mipi_cam mipi_cam_dual_channel.launch.py \
      mipi_image_width:=1280 mipi_image_height:=1088 \
      > "$LOGS/mipi_cam.log" 2>&1 &
  echo "[start] mipi_cam 启动中 (等待传感器初始化)..."
  sleep 8
  setsid nohup ros2 launch hobot_codec hobot_codec_encode.launch.py \
      codec_in_mode:=ros codec_out_mode:=ros \
      codec_sub_topic:=/image_combine_raw codec_pub_topic:=/image_combine_jpeg \
      codec_jpg_quality:=85.0 \
      > "$LOGS/codec.log" 2>&1 &
  echo "[start] JPEG 编码节点已启动"
  sleep 3
  setsid nohup ros2 launch websocket websocket.launch.py \
      websocket_image_topic:=/image_combine_jpeg websocket_only_show_image:=True \
      > "$LOGS/websocket.log" 2>&1 &
  echo "[start] 网页服务已启动 (nginx 若缺失会自动拉起)"
  sleep 3
  status_all
}

stop_all() {
  pkill -f "ros2 launch mipi_cam mipi_cam_dual_channel.launch.py" 2>/dev/null
  pkill -f "ros2 launch hobot_codec hobot_codec_encode.launch.py" 2>/dev/null
  pkill -f "ros2 launch websocket websocket.launch.py" 2>/dev/null
  sleep 1
  pkill -x mipi_cam 2>/dev/null
  pkill -f "hobot_codec/hobot_codec_republish" 2>/dev/null
  pkill -f "hobot_codec/websocket" 2>/dev/null
  pkill -f "/opt/tros/humble/lib/websocket/websocket" 2>/dev/null
  echo "[stop] 相机/编码/网页进程已停止（cam-service 与 nginx 未动，nginx 由下次 start 自动补拉）"
}

status_all() {
  echo "=== 进程状态 ==="
  ps -ef | grep -E "launch mipi_cam|launch hobot_codec|launch websocket|/mipi_cam|hobot_codec_republish|lib/websocket/websocket" | grep -v grep || echo "(无运行中的相机进程)"
  echo "=== 端口 ==="
  ss -lntp 2>/dev/null | grep -E ":8000|:8080" || echo "(8000/8080 无监听)"
  echo "=== 日志 ==="
  ls -lt "$LOGS"/*.log 2>/dev/null | head -5
}

case "$1" in
  start)   start_all ;;
  stop)    stop_all ;;
  status)  status_all ;;
  restart) stop_all; sleep 3; start_all ;;
  *) echo "用法: $0 {start|stop|status|restart}" ;;
esac
