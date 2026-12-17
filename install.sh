#!/usr/bin/env bash
# Install the current source tree; never switch branches or start a ROS node.
set -eo pipefail  # ROS/colcon setup.bash reads unset variables.
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$root"
die() { printf '错误: %s\n' "$*" >&2; exit 1; }
case "${1:-}" in
  --check) check=1 ;;
  '') check=0 ;;
  *) die '用法: python3 setup.py deploy [--check]' ;;
esac
[[ $# -le 1 ]] || die '参数过多'
source "$root/scripts/deploy_platform.bash"
xmigcs_platform
[[ -z ${ROS_DISTRO:-} || $ROS_DISTRO == "$distro" ]] || die "当前 shell 已加载 $ROS_DISTRO；请在干净的终端部署 $distro"
venv=$(realpath -m "${XMIGCS_VENV:-$root/.venv}")
[[ -x $py ]] || die "缺少系统解释器 $py"
printf '目标: Ubuntu %s / ROS 2 %s / %s\n' "$ubuntu_version" "$distro" "$py"
if [[ -e $venv || -L $venv ]]; then
  [[ -f $venv/pyvenv.cfg && -x $venv/bin/python ]] && "$venv/bin/python" -I -c \
    'import os, sys; sys.exit(not os.path.samefile(sys._base_executable, sys.argv[1]))' "$py" ||
    die "已有 .venv 不属于 $py 或已失效；请先自行移走备份，脚本不会删除它"
fi
as_root() { if ((EUID == 0)); then "$@"; else sudo "$@"; fi; }
apt_install() {
  if ((check)); then die "缺少系统包: $*"; fi
  as_root apt-get update && as_root apt-get install -y "$@"
}
if [[ ! -r $ros ]]; then
  (( !check )) || die "缺少 $ros"
  if ! apt-cache show "ros-$distro-ros-base" 2>/dev/null | grep "^Package:" >/dev/null; then
    apt_install curl software-properties-common
    as_root add-apt-repository -y universe
    repo=https://github.com/ros-infrastructure/ros-apt-source/releases
    release_url=$(curl -fsSL -o /dev/null -w '%{url_effective}' "$repo/latest")
    release=${release_url##*/}
    cache="$root/.xmigcs_install_cache"; mkdir -p "$cache"
    curl -fLsS "$repo/download/$release/ros2-apt-source_${release}.${codename}_all.deb" -o "$cache/ros2-apt-source.deb"
    apt_install "$cache/ros2-apt-source.deb"
  fi
  apt_install "ros-$distro-ros-base"
fi
[[ -r $ros ]] || die "找不到 $ros；请配置官方 ROS 2 apt 源"
source "$ros"
if [[ -n ${XMIGCS_ROS_OVERLAY:-} ]]; then
  [[ -r $XMIGCS_ROS_OVERLAY ]] || die "找不到 overlay: $XMIGCS_ROS_OVERLAY"
  XMIGCS_ROS_OVERLAY=$(realpath "$XMIGCS_ROS_OVERLAY")
  source "$XMIGCS_ROS_OVERLAY"
fi
[[ $ROS_DISTRO == "$distro" ]] || die 'overlay 与系统 ROS 不匹配'

vendor=${XMIGCS_VENDOR_URL:-http://10.10.250.160:5000/download}
fetch() {
  command -v curl >/dev/null || apt_install curl >&2
  curl -fLsS --retry 2 "$1" -o "$2"
}
# Use the release manifest for both local and downloaded vendor artifacts.
vendor_file() {
  local name=$1 subdir=$2 file expected
  file="${XMIGCS_VENDOR_DIR:-$root/vendor_packages}/$name"
  expected=$(awk -v name="$name" '$2 == name {print $1}' "$root/vendor_packages/SHA256SUMS")
  [[ ${#expected} == 64 ]] || die "缺少校验值: $name"
  if [[ ! -f $file ]]; then
    file="$root/.xmigcs_install_cache/$name"
    if [[ ! -f $file ]]; then
      mkdir -p "${file%/*}"
      local tmp
      tmp=$(mktemp "${file}.XXXXXX") || return 1
      fetch "$vendor/$subdir/$name" "$tmp" || { rm -f "$tmp"; return 1; }
      [[ $(sha256sum < "$tmp") == "$expected  -" ]] || { rm -f "$tmp"; die "下载文件校验失败: $name"; }
      mv -- "$tmp" "$file"
    fi
  fi
  [[ $(sha256sum < "$file") == "$expected  -" ]] || die "厂商包校验失败: $file"
  printf '%s\n' "$file"
}
if ((!check)); then
  export PATH="$HOME/.local/bin:$PATH"
  if ! command -v uv >/dev/null; then
    [[ ${SKIP_UV_INSTALL:-0} != 1 ]] || die '未找到 uv'
    command -v curl >/dev/null || apt_install curl
    curl -fsSL https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
  fi
  # Use the system interpreter that matches the ROS extension ABI.
  # Keep extra vendor packages already installed in a matching environment.
  if [[ ! -d $venv ]]; then uv venv --python "$py" --system-site-packages "$venv"; fi
  XMIGCS_DEV=1 UV_PROJECT_ENVIRONMENT="$venv" uv sync --locked --inexact --python "$py"
  # The current ankle implementation is Python. Install sptlib only on request.
  if [[ -n ${SPTLIB_WHEEL_URL:-} ]]; then
    uv pip install --python "$venv/bin/python" "$SPTLIB_WHEEL_URL"
  elif [[ ${INSTALL_SPTLIB:-0} == 1 ]]; then
    tag=cp${minor/./}
    ankle_dir=evt1%E8%84%9A%E8%B8%9D
    if [[ $minor == 3.12 ]]; then ankle_dir=evt2%E8%84%9A%E8%B8%9D; fi
    wheel=$(vendor_file "sptlib_python-0.1.0-$tag-$tag-linux_x86_64.whl" "$ankle_dir")
    uv pip install --python "$venv/bin/python" "$wheel"
  fi
fi
[[ -x $venv/bin/python ]] || die '未部署 .venv，请先不带 --check 执行安装'
python="$venv/bin/python"
# Prefer a known pre-existing installation, otherwise isolate the two ABIs.
legacy="$HOME/xlogs_depends/xlog_v1.0.1"
if [[ -z ${XLOG_PREFIX:-} && -d $legacy/lib/python$minor/site-packages/xlog ]]; then XLOG_PREFIX=$legacy; fi
XLOG_PREFIX=${XLOG_PREFIX:-$HOME/xlogs_depends/$distro/xlog_v1.0.1}
export XLOG_PREFIX
export LD_LIBRARY_PATH="$XLOG_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$XLOG_PREFIX/lib/python$minor/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export CMAKE_PREFIX_PATH="$XLOG_PREFIX${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
if ! "$python" -c 'import xlog' 2>/dev/null; then
  ((!check)) && [[ ${SKIP_XLOG:-0} != 1 ]] || die "缺少可导入的 $distro/Python $minor 版 xlog"
  archive=$(vendor_file "xlog_v1.0.1_standalone_${distro}_linux_x86_64.tar.gz" xlog)
  mkdir -p "$XLOG_PREFIX"; tar -xf "$archive" -C "$XLOG_PREFIX"
fi
mode=$("$python" -c 'import yaml; print(yaml.safe_load(open("src/xmigcs/config/dex_config.yaml"))["robot_interface"]["comm_mode"])')
if [[ $mode == ros2 ]] && ! "$python" -c 'from bodyctrl_msgs.msg import CmdMotorCtrl' 2>/dev/null; then
  ((!check)) && [[ ${SKIP_BODYCTRL_MSGS:-0} != 1 ]] || die "缺少 $distro 的 bodyctrl_msgs（或请提供 XMIGCS_ROS_OVERLAY）"
  deb=$(vendor_file "ros-${distro}-bodyctrl-msgs_0.0.0-0${codename}_amd64.deb" ros_interface)
  as_root apt-get install -y "$deb" || apt_install "$deb"
  source "$ros"  # Register hooks from the newly installed message package.
  if [[ -n ${XMIGCS_ROS_OVERLAY:-} ]]; then source "$XMIGCS_ROS_OVERLAY"; fi
fi
# Import both entry points and check the selected transport, without initializing ROS.
"$python" - "$mode" <<'PY'
import importlib, sys
import rclpy, xlog, onnxruntime, pinocchio
from rosidl_generator_py import import_type_support
from xmigcs import rl_control_node, rl_control_node_sim
from xmigcs.common import robot_interface as io
mode = sys.argv[1]
if mode in ('ros2', 'ros2_bridge'):
    pkg = 'bodyctrl_msgs' if mode == 'ros2' else 'ros2_bridge_msgs'
    import_type_support(pkg)
    if not (io.import_bodyctrl_msgs() if mode == 'ros2' else io._ros2_bridge_msgs_available):
        sys.exit(f'{pkg}: 缺少所需的消息定义，请检查厂商版本/overlay')
elif mode in ('lpc', 'shm_rpc', 'tcp_rpc'):
    importlib.import_module(f'robot_control_{mode}_python')
else:
    sys.exit(f'未知 comm_mode: {mode}')
print(f'导入检查通过：Python {sys.version.split()[0]}, comm_mode={mode}')
PY
if ((!check)); then
  # Activation for new Bash terminals; do not modify the user's shell startup files.
  {
    printf 'source %q\n' "$ros"
    if [[ -n ${XMIGCS_ROS_OVERLAY:-} ]]; then printf 'source %q\n' "$XMIGCS_ROS_OVERLAY"; fi
    printf 'export XLOG_PREFIX=%q\n' "$XLOG_PREFIX"
    printf 'export LD_LIBRARY_PATH="$XLOG_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\n'
    printf 'export PYTHONPATH="$XLOG_PREFIX/lib/python%s/site-packages${PYTHONPATH:+:$PYTHONPATH}"\n' "$minor"
    printf 'export CMAKE_PREFIX_PATH="$XLOG_PREFIX${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"\n'
    printf 'source %q\n' "$venv/bin/activate"
  } > "$venv/activate-xmigcs.bash"
  printf '部署完成。新 Bash 终端执行：source %q\n' "$venv/activate-xmigcs.bash"
fi
