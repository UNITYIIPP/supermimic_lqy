#!/usr/bin/env bash
# Install a compiled wheel for the target system's Python. Source deployments use install.sh.
set -eo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$root/scripts/deploy_platform.bash"
xmigcs_platform
[[ $# == 1 && $1 == --wheel=* && -f ${1#--wheel=} ]] || { echo '用法: bash install_wheel_real.sh --wheel=/path/to/file.whl' >&2; exit 1; }
wheel=$(realpath "${1#--wheel=}")
venv_dir=${XMIGCS_VENV:-/home/ubuntu/XMIGCS_DEPLOY/xmigcs_venv}
if [[ -e $venv_dir ]]; then
  [[ -x $venv_dir/bin/python ]] && "$venv_dir/bin/python" -I -c \
    'import os,sys; sys.exit(not os.path.samefile(sys._base_executable, sys.argv[1]))' "$py" || {
    echo "已有环境与 $py 不兼容: $venv_dir" >&2; exit 1; }
else
  if ! dpkg-query -W -f='${Status}' "python$minor-venv" 2>/dev/null | grep -qx 'install ok installed'; then
    sudo apt-get update && sudo apt-get install -y "python$minor-venv"
  fi
  "$py" -m venv "$venv_dir"
fi
"$venv_dir/bin/python" -m pip install -c "$root/requirements.txt" "$wheel" -i https://pypi.tuna.tsinghua.edu.cn/simple/
printf 'Wheel 已安装。激活环境：source %q\n' "$venv_dir/bin/activate"
