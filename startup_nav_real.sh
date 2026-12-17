#!/usr/bin/env bash


set -euo pipefail

TARGET_DOMAIN_ID=11
project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$project_root/scripts/deploy_platform.bash"
xmigcs_platform
ROS_SETUP=${ROS_SETUP:-$ros}


SESSION_NAME="rl_sim"
WINDOW_NAME="rl_run"
TARGET_WINDOW="${SESSION_NAME}:${WINDOW_NAME}"


if ! command -v tmux >/dev/null 2>&1; then
    echo "错误: 系统未安装 tmux。"
    exit 1
fi


tmux kill-session -t "${SESSION_NAME}" 2>/dev/null || true

echo "正在启动项目 (ROS_DOMAIN_ID=11)..."


# Pane 1: Body Control Launch

tmux new-session -d -s "${SESSION_NAME}" -n "${WINDOW_NAME}" bash -lc "
  # 1. 先在普通用户环境导出关键变量，确保 sudo 能继承
  #export ROS_DOMAIN_ID=${TARGET_DOMAIN_ID}
  export HOME=/home/ubuntu  # 强制指定普通用户 HOME，避免 root 环境路径错乱
   # 使用 sudo -E 保留现场环境变量
  sudo -E bash -c '
    source \"${ROS_SETUP}\"
    source /home/ubuntu/xos/setup.bash
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export NUMEXPR_NUM_THREADS=1
    # 可选：调试用，验证环境变量是否正确加载
    # echo \"COLCON路径: \$COLCON_PREFIX_PATH\"
    # echo \"ROS域ID: \$ROS_DOMAIN_ID\"
    chrt -r 99 taskset -c 4-7 ros2 launch body_control body_control.launch.py
  '
  exec bash
"

# Pane 2: RL Control Node
tmux split-window -t "${TARGET_WINDOW}" -h bash -lc "
  #export ROS_DOMAIN_ID=${TARGET_DOMAIN_ID}
	# 1. 先在普通用户环境导出关键变量，确保 sudo 能继承
  #export ROS_DOMAIN_ID=${TARGET_DOMAIN_ID}
  export HOME=/home/ubuntu  # 强制指定普通用户 HOME，避免 root 环境路径错乱
   # 使用 sudo -E 保留现场环境变量
  sudo -E bash -c '
  	source /home/ubuntu/xos/setup.bash
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export NUMEXPR_NUM_THREADS=1
  	sleep 3
  	cd \"${project_root}\" || exit 1
  	source .venv/activate-xmigcs.bash || exit 1
  	chrt -r 20 taskset -c 0-3 xmigcs
	'
  exec bash
"


tmux select-layout -t "${TARGET_WINDOW}" tiled
tmux attach-session -t "${SESSION_NAME}"
