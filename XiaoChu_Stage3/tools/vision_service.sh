#!/bin/bash
# vision_service.sh — 调料视觉服务启停（.venv_vis + TROS，供语音助手调用）
# 用法: ./tools/vision_service.sh {start|stop|status|restart}
BASE=/home/sunrise/Chinese-Cooking-Assistant
SOCK=$BASE/runtime/vision.sock
LOG=$BASE/logs/vision_service.log
PIDFILE=$BASE/runtime/vision_service.pid

start() {
  if [ -S "$SOCK" ]; then echo "[vision] 已在运行 ($SOCK)"; return 0; fi
  mkdir -p "$BASE/runtime" "$BASE/logs"
  echo "[vision] 启动中（OCR 引擎加载 + 相机连接，约 20s）..."
  nohup bash -c "source /opt/tros/humble/setup.bash && exec $BASE/.venv_vis/bin/python $BASE/src/condiment_reader/vision_service.py" \
    > "$LOG" 2>&1 &
  echo $! > "$PIDFILE"
  for i in $(seq 1 40); do
    if [ -S "$SOCK" ]; then
      if $BASE/.venv_vis/bin/python -c "
import json,socket
s=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM); s.settimeout(3)
s.connect('$SOCK'); s.sendall(b'{\"action\":\"ping\"}\n')
print(json.loads(s.recv(65536).split(b'\n')[0]).get('ok'))" 2>/dev/null | grep -q True; then
        echo "[vision] 服务就绪 ($SOCK)"
        return 0
      fi
    fi
    sleep 1
  done
  echo "[vision] 启动超时，请查看 $LOG"; return 1
}

stop() {
  if [ -S "$SOCK" ]; then
    $BASE/.venv_vis/bin/python -c "
import json,socket
try:
    s=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM); s.settimeout(3)
    s.connect('$SOCK'); s.sendall(b'{\"action\":\"stop\"}\n')
except Exception:
    pass" 2>/dev/null
    sleep 2
  fi
  if [ -f "$PIDFILE" ]; then
    kill "$(cat "$PIDFILE")" 2>/dev/null
    rm -f "$PIDFILE"
  fi
  pkill -f 'vision_service.py' 2>/dev/null
  sleep 1
  rm -f "$SOCK"
  echo "[vision] 已停止"
}

status() {
  if [ -S "$SOCK" ]; then
    $BASE/.venv_vis/bin/python -c "
import json,socket
s=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM); s.settimeout(3)
s.connect('$SOCK'); s.sendall(b'{\"action\":\"ping\"}\n')
r=json.loads(s.recv(65536).split(b'\n')[0])
print('status: running, camera_ready=', r.get('camera_ready'))" 2>/dev/null || echo "status: socket 存在但无响应"
  else
    echo "status: stopped"
  fi
}

case "$1" in
  start)   start ;;
  stop)    stop ;;
  status)  status ;;
  restart) stop; sleep 1; start ;;
  *) echo "用法: $0 {start|stop|status|restart}"; exit 1 ;;
esac
