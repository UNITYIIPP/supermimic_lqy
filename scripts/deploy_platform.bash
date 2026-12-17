# Shared by the installer and launchers. Source this file under Bash.
xmigcs_platform() {
  local ID VERSION_ID
  source /etc/os-release
  case "$ID:$VERSION_ID" in
    ubuntu:22.04) distro=humble; minor=3.10; codename=jammy ;;
    ubuntu:24.04) distro=jazzy; minor=3.12; codename=noble ;;
    *) echo "不支持 $ID $VERSION_ID（需要 Ubuntu 22.04 或 24.04）" >&2; return 1 ;;
  esac
  if [[ $(uname -m) != x86_64 ]]; then
    echo '厂商包需要 amd64 架构' >&2; return 1
  fi
  ubuntu_version=$VERSION_ID
  py=/usr/bin/python$minor
  ros=/opt/ros/$distro/setup.bash
}
