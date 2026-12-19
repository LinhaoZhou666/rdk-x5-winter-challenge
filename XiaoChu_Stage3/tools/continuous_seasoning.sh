#!/bin/bash
# continuous_seasoning.sh — 连续调料识别 + 自动播报 启停包装
# 用法:
#   ./tools/continuous_seasoning.sh en                # 英文模式（默认）
#   ./tools/continuous_seasoning.sh zh                # 中文模式
#   ./tools/continuous_seasoning.sh en --duration 30  # 跑 30 秒后自动退出
# 说明:
#   - 相机需已启动: ./camera_service.sh start
#   - 前台运行, Ctrl+C 安全退出并释放资源
BASE=/home/sunrise/Chinese-Cooking-Assistant
LANG_MODE="${1:-en}"
shift 2>/dev/null || true

if [ ! -d /opt/tros/humble ]; then
  echo "[错误] 未找到 /opt/tros/humble，无法加载 TROS 环境" >&2
  exit 1
fi

source /opt/tros/humble/setup.bash
exec "$BASE/.venv_vis/bin/python" "$BASE/tools/continuous_seasoning.py" \
  --lang "$LANG_MODE" "$@"