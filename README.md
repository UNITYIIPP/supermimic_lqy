# xMIGCS

> `xmigcs-wbc` 跨机器部署和资源清单见 [DEPLOY_WBC.md](DEPLOY_WBC.md)。下方原项目文档保留供参考。

xMIGCS (X-humanoid Motion Intelligence Group Control System) 是一个用于机器人控制的软件系统，专注于通过有限状态机（FSM）和策略模块实现对机器人的灵活控制。项目服务于运动智能领域的研究与开发，支持多种控制模式和外部输入方式（如键盘、手柄等）。

## 功能特性

- **状态机管理**: 基于 FSM 模块实现机器人行为的状态流转控制
- **多策略支持**: 提供多种控制策略（如 dh, mlp, pbhc, zero 等）
- **人机交互控制**: 支持键盘、手柄等外设进行机器人实时操控
- **配置驱动**: 使用 YAML 文件进行参数配置，支持不同场景下的快速部署
- **模块化设计**: 各策略独立封装，便于扩展与维护

## 安装与运行

### 一键部署（Ubuntu amd64）

在项目根目录以普通用户执行（系统包安装时会请求 sudo）：

```bash
bash install.sh
source .venv/activate-xmigcs.bash
bash install.sh --check
```

| Ubuntu amd64 | ROS 2 | 系统 Python | ONNX Runtime |
|---|---|---|---|
| 22.04 | Humble | `/usr/bin/python3.10` | `1.23.2` |
| 24.04 | Jazzy | `/usr/bin/python3.12` | `1.24.2` |

- `python3 setup.py deploy` 与 `bash install.sh` 使用同一入口。安装器按系统选择 Python，通过 `uv.lock` 安装可编辑源码。新 Bash 终端使用 `source .venv/activate-xmigcs.bash` 加载 ROS、xlog 和虚拟环境。`--check` 执行导入与通信接口校验。
- `vendor_packages/` 随附两个系统的 `xlog`、`bodyctrl_msgs` 和可选脚踝 wheel。安装器优先使用已安装且可导入的依赖，其次读取本地包并校验 SHA-256。缺少本地文件时尝试厂商源 `XMIGCS_VENDOR_URL`。外部 ROS 工作空间可用 `XMIGCS_ROS_OVERLAY=/绝对路径/install/setup.bash bash install.sh` 加载。
- 初次安装需要 Ubuntu/ROS 软件源、uv 和 Python 包源，或相应的预装包与缓存。`comm_mode: ros2` 使用随附的消息包，其他通信模式需要对应的厂商 SDK 或消息工作空间。外部仿真器、手柄驱动及底层控制服务由现场启动。
- 若希望先在独立环境验收，设置 `export XMIGCS_VENV="$PWD/.venv-test"` 再安装和检查，使用 `source "$XMIGCS_VENV/activate-xmigcs.bash"` 激活。已有虚拟环境只有在解释器与目标系统匹配时才会复用。
- 默认脚踝转换使用项目内的解析实现。需要厂商脚踝库时执行 `INSTALL_SPTLIB=1 bash install.sh`，或用 `SPTLIB_WHEEL_URL` 指定机型匹配的 wheel。

### 运行项目

```bash
# 真机上启动body_control
sudo su
source /home/ubuntu/xos/setup.bash
ros2 launch body_control body_control.launch.py
# 如果需要单独启动手柄
sudo su
source /home/ubuntu/xos/setup.bash
ros2 launch joystick joystick.launch.py
# 启动主控制节点
export ROS_DOMAIN_ID=YOUR_DOMAIN_ID
source /home/ubuntu/xos/setup.bash
# 真机上启动xMIGCS, 使用开发者方式安装的启动方式
cd xmigcs
source .venv/activate-xmigcs.bash
# 使用 配置文件中的通信方式
xmigcs
# 使用 使用参数传入的通信模式
xmigcs --ros-args -p comm_mode:=ros2_bridge
# 仿真模式启动xMIGCS
cd xmigcs
source .venv/activate-xmigcs.bash
# 使用 配置文件中的通信方式
xmigcs_sim
# 使用 使用参数传入的通信模式
xmigcs_sim --ros-args -p comm_mode:=ros2_bridge
```

## 控制器使用说明

### PICO 头部相机回传（XRoboToolkit 1.1.1）

`xmigcs` 在 `sim: false` 且 `pico_vision.enabled: true` 时自动启动独立 ROS 2 进程 `xmigcs_pico_vision`，退出时回收。`xmigcs_sim` 不启动视频。回传与 FSM、头部跟随开关和 GMR 相互独立。切换到 STOP 仍可看画面，停止观看请在头显关闭连接。要禁止自动启动，将 `pico_vision.enabled` 改为 `false`。

1. 在机器人上按上方安装流程更新环境，保留现场的真机配置。新增依赖为 `av==14.2.0`。检查 `src/xmigcs/config/dex_config.yaml` 中的 `pico_vision`。机器人地址为 `10.11.200.116`，只允许头显 `10.11.186.188` 请求视频。Wi-Fi 地址改变后更新 `pico_ip`。视频进程单独使用 `ros_domain_id: 0`，填 `null` 可继承主程序所在域。可用 `ROS_DOMAIN_ID=0 ros2 topic info /ob_camera_head/color/image_raw -v` 检查发布者。
2. 在已激活的机器人环境先单独执行 `xmigcs_pico_vision`，这个命令不初始化运动控制，也不受 `sim` 和自动启动开关影响。可用 `--config` 指定另一份包含 `pico_vision` 的 YAML。看到 `waiting for OPEN_CAMERA` 后，在 PICO 的 XRoboToolkit 打开 **Remote Vision**，选择 **ZEDMINI**，点 **Listen** 并使用机器人地址 `10.11.200.116`。只在可信局域网使用，协议无加密和身份认证。网络须允许头显连接机器人 TCP 13579，并允许机器人回连头显指定的视频端口。
3. 收到有效请求后才订阅 `/ob_camera_head/color/image_raw`，使用 BEST_EFFORT、深度 1。输入为 1280×720 的 `rgb8` 或 `bgr8` 单目图。左右眼复制同一图像，合成为 2560×720 H.264，无立体视差。ZEDMINI 请求 60 fps，发送端上限为 30 fps、目标码率 4 Mbps。该配置不支持 HEVC。若相机无图超过 5 秒或网络发送超时，当前连接释放，恢复后重新点 Listen。
4. 单独验证后按 Ctrl+C 停止视频测试，避免端口冲突。使用已核对的真机参数运行 `xmigcs` 即可一起启动，无需再开视频命令。请在安全条件下对比开关视频时的控制周期和负载，必要时用 `pico_vision.cpus` 单独分配空闲 CPU。视频丢失不会自动停止运动控制。

本机回归可在已加载 ROS 的开发环境执行 `ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=172 PYTHONPATH="test:$PYTHONPATH" python -m unittest -v test_pico_vision`，测试使用回环地址和独立图像话题。

### PICO 头部跟随（SUPERMIMIC_WBC）

`pico_smpl_gmr.py` 继续发送 232 维 `/gmr_info`，并可另发 `/pico/head_target`（`sensor_msgs/msg/JointState`）。29 轴策略保持原样。WBC 按名称取 `head_pitch_joint`、`head_yaw_joint` 两个弧度值，分别写入电机槽位 29、30（本仓库 ID 1、2）。两轴使用带 PD 增益的位置目标，目标速度和前馈力矩均为零。头部参考不进入策略的未来帧缓存。

1. 在操作者电脑的 `xgmr_dex` 目录，沿用已有的接收服务、ROS 和 GMR 环境。启动时面向正前方，在原有命令后加 `--head-source hmd`。只有人体骨架的录制文件可选 `--head-source body`。以首个有效样本为零位，重新标定头部需重启发送脚本。先在隔离的 ROS 域验证两轴方向。
2. 在 `src/xmigcs/policy/supermimic_wbc/config/supermimic_wbc.yaml` 中将 `ref_source` 改为 `gmr`，并将已有 `head_tracking.enabled` 改为 `true`。默认保持 `npz` 和关闭跟随。`fixed_joints` 保留两条映射。`head_tracking` 各数组顺序为 `[pitch, yaw]`。先核对实机限位、方向、增益和控制权，尤其确认没有第二个节点同时下发头部命令。
3. `src/xmigcs/config/dex_config.yaml` 的 `robot_interface.head_target_topic` 必须与发送端一致。节点间需同步 ROS 时钟，接收端忽略超过 150 ms、超前超过 50 ms、重复或乱序的参考。检查时执行 `ros2 topic echo /pico/head_target --once`、`ros2 topic info /head/cmd -v` 和 `ros2 topic echo /robot_state --field head --once`（后两条适用于 bridge）。
4. 按现有驱动选通信方式。`ros2_bridge` 从 `/robot_state.head.status` 获取反馈，经 `/head/cmd` 下发。SDK 模式沿用 `get_head_status` 和 `send_head_cmd`。旧 `ros2` 驱动仅当 `robot_interface.bodyctrl_head` 中同时配置了真实的 `command_topic` 和 `status_topic` 时启用头部通道，类型分别为 `bodyctrl_msgs/msg/CmdMotorCtrl` 和 `bodyctrl_msgs/msg/MotorStatusMsg`。默认空配置不向旧驱动发送头部命令。不要混用两套消息类型。

进入本状态会清除旧头部参考。收到新参考、有效 GMR 和限位内的双轴反馈后，从测量角开始限速跟随。`tracking` 表示状态机正在生成目标。仅参考丢失时，若反馈仍新鲜则保持上一次目标。反馈缺失、过期或报错时，WBC 停发头部命令，底层的超时行为由驱动决定。切换到其他状态后使用对应状态的控制规则。实机前在仿真或支撑条件下逐轴低速核对，并验证断流和急停。离线验证可在部署环境运行 `PYTHONPATH=src:test:$PYTHONPATH python -m unittest -v test_pico_head`。

### 键盘动作跟踪（仿真）

在 `control_tool: keyboard` 下，站立时先按 `z` 进入 `STANDZERO`，再按 `v` 播放 **SUPERMIMIC** 或 `p` 播放 **SUPERMIMIC_WBC**。`c` 停止；在两个策略之间切换时先按 `z`。`u` 仍是 `TELEOP_YIBO`。两个策略也允许从 `SWR` 进入。

`z → b` 进入 **WBC_DOU**（状态 30），也可从 `SWR` 按 `b`；`z` 回初始化位姿，`c` 停止。`wbc_dou/config/wbc_dou.yaml` 默认 `ref_source: npz`，读取本状态 `motion/walk1_subject1.npz`，末帧持续推理。改为 `gmr` 使用 `/gmr_info`：等待首包时维持入场关节角；对已收到的数据以 50 Hz 采样，使用当前参考及后四帧（满窗约延迟 80 ms），未满用最新帧补齐，断流冻结参考。两种模式均要求机器人和参考的骨盆朝向在同一世界坐标约定下。

| 策略配置（相对 `src/xmigcs/policy/`） | 默认模型 | NPZ 播放结束 |
|---|---|---|
| `supermimic/config/supermimic.yaml` | `policy_motion36W.onnx`（双输入、5 帧历史） | 保持末帧参考并继续推理 |
| `supermimic_wbc/config/supermimic_wbc.yaml` | `ckpt_320000_1125_32W.onnx`（四输入、10 帧本体历史） | 保持末帧参考并继续推理 |

默认 `ref_source: npz`，两份 `motion/walk1_subject1.npz` 的格式不同，不要互换。改为 `gmr` 可使用现有 `/gmr_info`。SUPERMIMIC 跟踪最新参考，断流后冻结参考。SUPERMIMIC_WBC 正常使用延迟窗口，超过 `gmr_gap_reset_s` 未收到有效帧时，用最后一帧有效姿态填满整个参考窗口，继续结合实时关节和 IMU 反馈以 50 Hz 推理。恢复后用新的有效参考重建窗口。两者均在收到首帧前保持入场姿态。`recording.enabled` 控制 CSV 记录，默认写入 `logs/supermimic/` 或 `logs/supermimic_wbc/`。

离线回归（不启动 ROS 节点或发送电机命令；先加载 Humble 和 xlog 环境）：

```bash
.venv/bin/python -m unittest discover -s test -p test_mimic_states.py -v
# 若本机也有源仓库，可逐帧核对两个实现的实际 ONNX 输入、动作和关节命令
.venv/bin/python test/compare_mimic_ports.py /path/to/xmigcs-hust
```

### XBOX手柄键位映射
```bash
# 启动XBOX手柄数据节点
export ROS_DOMAIN_ID=YOUR_DOMAIN_ID
source /opt/ros/jazzy/setup.bash
ros2 run joy joy_node --ros-args --remap joy:=xbox_data
```
xMIGCS支持标准XBOX手柄控制，以下是详细键位映射关系：

#### 状态映射关系

##### 按键状态切换（E/F/G/H 均回中）

| 按钮 | 对应状态 | 功能说明 |
|------|----------|----------|
| X | gotoZERO | 回到零位状态 |
| Y | gotoSTOP | 停止状态 |

##### 基础运动控制

| 控制方式 | 功能 |
|----------|------|
| 左摇杆Y轴 | 前后移动控制（正向为前进） |
| 左摇杆X轴 | 左右移动控制 |
| 右摇杆X轴 | 机身旋转控制 |

### 云卓手柄键位映射

xMIGCS支持标准云卓手柄控制，开始使用前先确保所有键都回中，以下是详细键位映射关系：

#### 状态映射关系

##### 按键状态切换（E/F/G/H 均回中）

| 按钮 | 对应状态 | 功能说明 |
|------|----------|----------|
| D | STANDZERO | 从 STOP 进入站立准备位，随后松开 D |
| B | SWR | 从 STANDZERO 或 SUPERMIMIC_WBC 按一次进入行走策略 |
| A | SUPERMIMIC_WBC | 从 STANDZERO 或 SWR 按一次进入动作跟踪 |
| D+B | DAMPING | 按住 D 再按 B 进入阻尼 |
| C | STOP | 双击或长按停止 |

##### 基础运动控制

| 控制方式 | 功能 |
|----------|------|
| 左摇杆Y1轴 | 前后移动控制（正向为前进） |
| 左摇杆X1轴 | 左右移动控制 |
| 右摇杆X2轴 | 机身旋转控制 |



## 项目结构

```
.
├── src/                    # 源代码
│   └── xmigcs/             # 核心源码
│       ├── FSM/            # 状态机模块
│       ├── common/         # 通用模块
│       ├── config/         # 配置文件
│       ├── policy/         # 策略模块
│       ├── rl_control_node.py      # 主控制节点
│       └── rl_control_node_sim.py  # 仿真主控制节点
├── test/                   # 测试文件
│   ├── compare_dex_versions.py          # 版本对比测试
│   ├── compare_optimized_dex_vs_new.py  # 优化版对比测试
│   ├── compare_optimized_versions.py    # 优化版本对比测试
│   ├── performance_comparison.py        # 性能对比测试
│   ├── test_all_xbox_mappings.py        # Xbox映射测试
│   ├── test_ankle_convert.py            # 踝关节转换测试
│   └── test_ankle_performance.py        # 踝关节性能测试
├── .gitignore              # Git忽略配置
├── install_source.sh       # 源码安装脚本
├── install_wheel.sh        # Wheel包安装脚本
├── install_wheel_real.sh   # 真机Wheel包安装脚本
├── MANIFEST.in             # 包清单
├── pyproject.toml          # 项目配置文件
├── README.md               # 项目说明文档
├── requirements.txt        # 依赖包列表
├── setup.py                # 安装配置
└── uv.lock                 # uv依赖锁定文件
```

## 如何添加新的控制策略
1. 在 policy 目录下创建新的策略文件夹，例如 dance

2. 在新文件夹中创建以下文件：
   - fsm_dance.py - 实现具体的FSM状态类
   - config/dance.yaml - 策略配置文件（可选）
3. 在 fsm_dance.py 中实现 FSMState 类：
```python
    from xmigcs.FSM.fsm_base import FSMState, FSMStateName, ControlFlag
    from xmigcs.common.robot_data import RobotData

    class FSMStateDANCE(FSMState):
        def __init__(self, robot_data: RobotData):
            super().__init__(robot_data)
            # 初始化策略特定变量

        def on_enter(self):
            # 进入状态时的初始化操作
            pass

        def run(self, flag: ControlFlag):
            # 策略的主要运行逻辑
            pass

        def on_exit(self):
            # 退出状态时的清理操作
            pass

        def check_transition(self, *args, **kwargs):
            # 检查是否需要转换到其他状态
            pass
```

4. 在 config/dex_config.yaml 中注册新状态：

```yaml
states:
  STOP: 0
  # ... 其他状态
  DANCE: 最后的状态值+1 

transitions:
  gotoSTOP:
    - {from: DANCE, to: STOP}
  
  gotoDANCE:
    - {from: DANCE, to: DANCE}
    - {from: 其他状态, to: DANCE}
```

5. 在控制接口（如 common/joystick.py）中添加对应遥控器按键控制的状态映射

## 开发与贡献

欢迎对项目进行贡献，开发前请确保：

1. 遵循项目代码规范
2. 添加适当的测试用例
3. 提交前运行所有测试确保无误

## 许可证

本项目仅供内部使用。

## 项目状态

项目正在积极开发中。
