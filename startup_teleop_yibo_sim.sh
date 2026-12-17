#!/usr/bin/env bash
# TELEOP_YIBO 仿真一键启动：MuJoCo + 手柄 + GMR(/gmr_info) + xmigcs_sim
#
# 使用前请按现场修改下方路径；确认 dex_config.yaml 中 sim: true。
# 键盘进入 TELEOP_YIBO：control_tool 设为 keyboard，按 z，再按 u。
#
# 用法:
#   ./startup_teleop_yibo_sim.sh
#   ROS_DOMAIN_ID=0 GMR_DOF_MODE=29 ./startup_teleop_yibo_sim.sh
#   JOY_MODE=skip ./startup_teleop_yibo_sim.sh          # 不启手柄（调试用）
#   JOY_MODE=xbox ./startup_teleop_yibo_sim.sh            # 用 xbox joy_node

set -euo pipefail

# ---------- 可按现场修改 ----------
project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$project_root/scripts/deploy_platform.bash"
xmigcs_platform
ROS_SETUP=${ROS_SETUP:-$ros}
ROS_WS="${ROS_WS:-}"                                  # 含 usb_sbus 的 colcon 工作空间；空=自动探测
SIM_DIR="${SIM_DIR:-/home/eai/Downloads/xmgr_xmigcs_sim/xmgr_xmigcs/xmigcs_evt_wbc/xsim_mujoco_wbc}"
SIM_MODEL="${SIM_MODEL:-dex_evt_hand}"
SIM_PYTHON="${SIM_PYTHON:-/usr/bin/python3}"
CTRL_DIR="${CTRL_DIR:-$project_root}"
GMR_DIR="${GMR_DIR:-/home/eai/Downloads/xmgr_xmigcs_sim/xmgr_xmigcs/xgmr_dex}"
GMR_CONDA_ENV="${GMR_CONDA_ENV:-gmr}"
GMR_PYTHON="${GMR_PYTHON:-}"                        # 留空则自动找 conda/env python
GMR_DOF_MODE="${GMR_DOF_MODE:-29}"
GMR_TGT_ROBOT="${GMR_TGT_ROBOT:-dex_evt2}"
JOY_MODE="${JOY_MODE:-auto}"                          # auto | sbus | xbox | skip
ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"

SESSION_NAME="${SESSION_NAME:-teleop_yibo_sim}"
WINDOW_NAME="${WINDOW_NAME:-run}"
TARGET_WINDOW="${SESSION_NAME}:${WINDOW_NAME}"

# ---------- helpers ----------
_detect_ros_ws() {
  local candidates=(
    "${ROS_WS}"
    "/home/eai/allCode/ros2ws"
    "/home/ubuntu/ros2ws_nav"
    "${HOME}/ros2ws"
  )
  for ws in "${candidates[@]}"; do
    [[ -n "${ws}" && -f "${ws}/install/setup.bash" ]] || continue
    echo "${ws}"
    return 0
  done
  return 1
}

_detect_gmr_python() {
  if [[ -n "${GMR_PYTHON}" && -x "${GMR_PYTHON}" ]]; then
    echo "${GMR_PYTHON}"
    return 0
  fi
  local conda_sh=""
  for sh in \
    "${HOME}/miniconda3/etc/profile.d/conda.sh" \
    "${HOME}/anaconda3/etc/profile.d/conda.sh" \
    "${HOME}/mambaforge/etc/profile.d/conda.sh"; do
    [[ -f "${sh}" ]] && conda_sh="${sh}" && break
  done
  if [[ -n "${conda_sh}" ]]; then
    # shellcheck disable=SC1090
    source "${conda_sh}"
    if conda env list | awk '{print $1}' | grep -qx "${GMR_CONDA_ENV}"; then
      echo "$(conda run -n "${GMR_CONDA_ENV}" which python)"
      return 0
    fi
  fi
  command -v python3
}

_xmigcs_launch_cmd() {
  cat <<EOF
cd '${CTRL_DIR}' || exit 1
source .venv/activate-xmigcs.bash || exit 1
exec xmigcs_sim
EOF
}

_joy_launch_cmd() {
  case "${JOY_MODE}" in
    skip)
      echo "echo '[JOY] skipped (JOY_MODE=skip)'; exec bash"
      ;;
    xbox)
      cat <<'EOF'
echo '[JOY] starting ros2 run joy joy_node -> /xbox_data'
echo '[JOY] NOTE: set dex_config.yaml control_tool: xbox for Xbox mapping'
ros2 run joy joy_node --ros-args --remap joy:=xbox_data
exec bash
EOF
      ;;
    sbus)
      cat <<'EOF'
echo '[JOY] starting ros2 launch usb_sbus usb_sbus.launch.py'
ros2 launch usb_sbus usb_sbus.launch.py
exec bash
EOF
      ;;
    auto|*)
      cat <<'EOF'
if ros2 pkg prefix usb_sbus >/dev/null 2>&1; then
  echo '[JOY] auto: usb_sbus found'
  ros2 launch usb_sbus usb_sbus.launch.py
else
  echo '[JOY] auto: usb_sbus not found, fallback to joy_node (/xbox_data)'
  echo '[JOY] NOTE: for Yunzhuo SBUS set ROS_WS to your colcon ws, or JOY_MODE=sbus'
  echo '[JOY]       for Xbox mapping set dex_config.yaml control_tool: xbox'
  ros2 run joy joy_node --ros-args --remap joy:=xbox_data
fi
exec bash
EOF
      ;;
  esac
}

# ---------- 依赖检查 ----------
if ! command -v tmux >/dev/null 2>&1; then
  echo "错误: 未安装 tmux。请先安装: sudo apt install tmux"
  exit 1
fi

if [[ ! -f "${ROS_SETUP}" ]]; then
  echo "错误: ROS setup 不存在: ${ROS_SETUP}"
  exit 1
fi

if [[ ! -d "${CTRL_DIR}" ]]; then
  echo "错误: xmigcs 目录不存在: ${CTRL_DIR}"
  exit 1
fi

if [[ ! -d "${GMR_DIR}" ]]; then
  echo "错误: xgmr_dex 目录不存在: ${GMR_DIR}"
  exit 1
fi

if [[ ! -f "${SIM_DIR}/scripts/simulator_view_asyn.py" ]]; then
  echo "错误: 仿真脚本不存在: ${SIM_DIR}/scripts/simulator_view_asyn.py"
  exit 1
fi

ROS_WS_DETECTED=""
if ROS_WS_DETECTED="$(_detect_ros_ws)"; then
  :
else
  echo "警告: 未找到 colcon 工作空间 (usb_sbus)。将尝试 xbox joy_node 或 JOY_MODE=skip。"
  ROS_WS_DETECTED=""
fi

GMR_PYTHON_DETECTED="$(_detect_gmr_python)"
if ! "${GMR_PYTHON_DETECTED}" -c "import numpy, mujoco" >/dev/null 2>&1; then
  echo "错误: GMR Python 不可用: ${GMR_PYTHON_DETECTED}"
  echo "      请创建 conda env '${GMR_CONDA_ENV}' 并 pip install -e ${GMR_DIR}"
  exit 1
fi

TELEOP_ONNX="${CTRL_DIR}/src/xmigcs/policy/teleop_yibo/model/GMT_0_0523.onnx"
if [[ ! -f "${TELEOP_ONNX}" ]]; then
  echo "警告: 未找到 TELEOP ONNX: ${TELEOP_ONNX}"
fi

XMIGCS_CMD="$(_xmigcs_launch_cmd)"
JOY_CMD="$(_joy_launch_cmd)"

# ---------- 启动 ----------
export ROS_DOMAIN_ID
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}"

tmux kill-session -t "${SESSION_NAME}" 2>/dev/null || true

echo "启动 TELEOP_YIBO 仿真 (ROS_DOMAIN_ID=${ROS_DOMAIN_ID})"
echo "  仿真: ${SIM_DIR} (-m ${SIM_MODEL}, python=${SIM_PYTHON})"
echo "  GMR:  ${GMR_DIR} (python=${GMR_PYTHON_DETECTED}, dof=${GMR_DOF_MODE})"
echo "  控制: ${CTRL_DIR}"
echo "  手柄: JOY_MODE=${JOY_MODE}, ROS_WS=${ROS_WS_DETECTED:-<none>}"
echo "  tmux: ${SESSION_NAME}"

# Pane 0: MuJoCo
tmux new-session -d -s "${SESSION_NAME}" -n "${WINDOW_NAME}" bash -lc "
  export ROS_DOMAIN_ID=${ROS_DOMAIN_ID}
  export ROS_LOCALHOST_ONLY=${ROS_LOCALHOST_ONLY}
  source '${ROS_SETUP}'
  if [[ -n '${ROS_WS_DETECTED}' ]]; then
    source '${ROS_WS_DETECTED}/install/setup.bash'
  fi
  cd '${SIM_DIR}' || exit 1
  echo '[SIM] starting simulator_view_asyn.py -m ${SIM_MODEL}'
  '${SIM_PYTHON}' scripts/simulator_view_asyn.py -m '${SIM_MODEL}'
  exec bash
"

# Pane 1: 手柄
tmux split-window -t "${TARGET_WINDOW}" -h bash -lc "
  export ROS_DOMAIN_ID=${ROS_DOMAIN_ID}
  export ROS_LOCALHOST_ONLY=${ROS_LOCALHOST_ONLY}
  source '${ROS_SETUP}'
  if [[ -n '${ROS_WS_DETECTED}' ]]; then
    source '${ROS_WS_DETECTED}/install/setup.bash'
  fi
  ${JOY_CMD}
"

# Pane 2: GMR
tmux split-window -t "${TARGET_WINDOW}.0" -v bash -lc "
  export ROS_DOMAIN_ID=${ROS_DOMAIN_ID}
  export ROS_LOCALHOST_ONLY=${ROS_LOCALHOST_ONLY}
  source '${ROS_SETUP}'
  sleep 2
  cd '${GMR_DIR}' || exit 1
  echo '[GMR] python=$(${GMR_PYTHON_DETECTED} -V 2>&1)'
  echo '[GMR] starting noitom_bvh_gmr.py --dof-mode ${GMR_DOF_MODE} --tgt-robot ${GMR_TGT_ROBOT}'
  PYTHONPATH=. '${GMR_PYTHON_DETECTED}' scripts/noitom_bvh_gmr.py \\
    --dof-mode '${GMR_DOF_MODE}' \\
    --tgt-robot '${GMR_TGT_ROBOT}'
  exec bash
"

# Pane 3: xmigcs
tmux split-window -t "${TARGET_WINDOW}.1" -v bash -lc "
  export ROS_DOMAIN_ID=${ROS_DOMAIN_ID}
  export ROS_LOCALHOST_ONLY=${ROS_LOCALHOST_ONLY}
  source '${ROS_SETUP}'
  if [[ -n '${ROS_WS_DETECTED}' ]]; then
    source '${ROS_WS_DETECTED}/install/setup.bash'
  fi
  sleep 4
  echo '[XMIGCS] starting xmigcs_sim'
  ${XMIGCS_CMD}
  exec bash
"

tmux select-layout -t "${TARGET_WINDOW}" tiled
tmux attach-session -t "${SESSION_NAME}"
