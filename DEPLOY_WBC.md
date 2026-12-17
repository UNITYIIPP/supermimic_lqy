# xmigcs-wbc 部署说明

默认状态以 `src/xmigcs/config/dex_config.yaml` 为准（初始状态为 `STOP`）。ROS 主题、控制周期和入口 `xmigcs` / `xmigcs_sim` 不变。

## 在另一台机器安装

在 Ubuntu 22.04 或 24.04 的 amd64 目标机上解压源代码，不要复制 `.venv`。在仓库根目录执行：

```bash
bash install.sh
source .venv/activate-xmigcs.bash
bash install.sh --check
```

脚本只安装和检查导入，不连接机器人。系统、厂商包和工作空间要求见 README 的「一键部署」。启动脚本里的外部仿真器、工作空间路径及 `ROS_SETUP` 要与目标机器匹配。

部署维护时，先更新 `pyproject.toml` 和 `uv.lock`，再执行以下命令同步 pip 版本清单。

```bash
uv export --locked --no-dev --no-hashes --no-emit-project --no-annotate --no-header -o requirements.txt
```

在激活的部署环境中可直接执行三个策略回归套件，验证实际模型与 FSM 切换。

```bash
PYTHONPATH="test${PYTHONPATH:+:$PYTHONPATH}" python -m unittest -q test_swr test_mimic_states test_wbc_dou
```

## 资源精简边界

- 根据各策略的有效 YAML、Python 中的显式模型路径、跨状态引用、启动检查和已文档化的可选输入清点 ONNX/NPZ。保留所用模型的元数据和共用轨迹链接。仅注释中列出的旧权重、未被上述路径引用的样例轨迹等不随包分发。详见 `asset-audit.json`。
- `teleop_yibo.yaml` 的 `motion_file` 由旧机器的绝对路径调整为通过原加载逻辑解析的包内路径。两处对应的 50 Hz NPZ 逐字节一致，默认 `ref_source: gmr` 未改。

## 轨迹资源检查

- 通过原有 `npz` 模式加载 `TELEOP_YIBO` 的 2,003 帧轨迹，关节与参考姿态数组和原绝对路径版本一致。检查源码 wheel 中模型、轨迹、JSON 和跨状态依赖均被打包。
