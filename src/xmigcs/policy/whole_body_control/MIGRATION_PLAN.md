# Whole Body Control 策略迁移方案

## 目标

把已经在 `/home/mig/universal_control/MOSAIC/scripts/sim2sim/uc_sim2sim.py` 中跑通的 UC whole-body tracking 策略迁移到本项目的上机 FSM 框架中，形成一个独立策略目录：

```text
policy/whole_body_control/
├── config/
│   └── whole_body_control.yaml
├── model/
│   └── uc_polocy.onnx
├── motion_data/
│   └── neutral_dancecard_go_turn_jog_001__A534.npz
└── fsm_whole_body_control.py
```

本阶段只给出设计与迁移思路，暂不生成策略代码。

## 参考来源

当前已验证的 sim2sim 命令：

```bash
cd /home/mig/universal_control/MOSAIC
python scripts/sim2sim/uc_sim2sim.py \
  --robot dex29 \
  --policy_path logs/uc_polocy.onnx \
  --motion dexnpz/240527/neutral_dancecard_go_turn_jog_001__A534.npz
```

迁移时主要复用 `uc_sim2sim.py` 中这些逻辑：

- ONNX metadata 读取：`joint_names`、`default_joint_pos`、`joint_stiffness`、`joint_damping`、`action_scale`、`body_names`、`observation_history_lengths`。
- motion npz 读取：`joint_pos`、`joint_vel`、`body_pos_w`、`body_quat_w`、`body_lin_vel_w`、`body_ang_vel_w`、`body_names`、`fps`。
- 单帧 observation 构造：`command + motion_anchor_ori_b + base_ang_vel + joint_pos_rel + joint_vel + last_action`。
- history observation 构造：默认采用 IsaacLab 风格 `term_major`。
- action 到目标关节角转换：`target_joint_pos = default_joint_pos + action_scale * action`，再按 sim2sim 中已验证的公式计算关节力矩。
- 基于参考 motion frame 逐步推进策略。

本项目侧主要参考：

- `README.md` 中“如何添加新的控制策略”。
- `policy/beyond_mimic/fsm_beyond_mimic.py` 的配置加载、ONNX 初始化、FSM 状态生命周期、目标关节写入方式。
- `common/robot_interface.py` 的命令发布方式：策略只需要写 `robot_data_` 中的期望力矩和必要的占位指令，发布、零位、方向、串并联转换由框架负责。

## 核心差异

`beyond_mimic` 的 ONNX 本身会输出参考运动相关数据；UC whole-body control 则不同：

- 参考运动来自外部 `.npz` motion 文件。
- ONNX 只根据 history observation 输出 action。
- action 需要结合 ONNX metadata 中的 `default_joint_pos` 和 `action_scale` 转成目标关节角，再结合 `joint_stiffness/joint_damping` 计算力矩。
- 需要在 FSM 内维护 motion frame、history buffer、last action、初始 yaw 对齐矩阵。

所以 `fsm_whole_body_control.py` 不应简单复制 `fsm_beyond_mimic.py`，而应以 `uc_sim2sim.py` 的数据链路为主，借用本项目 FSM 接口和命令写入风格。

## 配置文件建议

建议新建一个配置文件即可：

```text
policy/whole_body_control/config/whole_body_control.yaml
```

建议字段：

```yaml
policy_path: "../model/uc_polocy.onnx"
motion_path: "../motion_data/neutral_dancecard_go_turn_jog_001__A534.npz"

robot: "dex29"
motor_num: 29
physical_dt: 0.01
decimation: 1

history_order: "oldest_first"
history_layout: "term_major"
motion_stride: 1
loop_motion: false
start_frame: 0

anchor_body_name: "waist_pitch_link"
imu_body_name: "pelvis"
angvel_frame: "world"

warm_start_time: 0.0
action_clip: 100.0
obs_clip: 10000.0
target_clip: 100.0
torque_clip: 200.0

joint_xml:
  - hip_pitch_l_joint
  - hip_roll_l_joint
  - hip_yaw_l_joint
  - knee_pitch_l_joint
  - ankle_pitch_l_joint
  - ankle_roll_l_joint
  - hip_pitch_r_joint
  - hip_roll_r_joint
  - hip_yaw_r_joint
  - knee_pitch_r_joint
  - ankle_pitch_r_joint
  - ankle_roll_r_joint
  - waist_yaw_joint
  - waist_roll_joint
  - waist_pitch_joint
  - shoulder_pitch_l_joint
  - shoulder_roll_l_joint
  - shoulder_yaw_l_joint
  - elbow_pitch_l_joint
  - elbow_yaw_l_joint
  - wrist_pitch_l_joint
  - wrist_roll_l_joint
  - shoulder_pitch_r_joint
  - shoulder_roll_r_joint
  - shoulder_yaw_r_joint
  - elbow_pitch_r_joint
  - elbow_yaw_r_joint
  - wrist_pitch_r_joint
  - wrist_roll_r_joint
```

说明：

- `policy_path` 和 `motion_path` 使用相对策略目录的路径，便于整个策略文件夹迁移。
- `joint_xml` 表示本项目 `robot_data_.get_joint_pos()` 的 29DoF 顺序。它不同于 `uc_sim2sim.py` 里的 `DEX29_JOINT_NAMES`，必须显式做名字映射。
- 第一版固定采用力控链路：FSM 根据策略输出目标角和当前关节状态计算 `tau = kp * (target - q) - kd * dq`，并写入 `robot_data_.tau_d_`。
- `use_imu` 不作为配置项保留。第一版参考 `beyond_mimic` 的做法，直接使用 `robot_data_.get_robot_quat()` 和 `robot_data_.get_angular_velocity()` 中的当前机器人姿态/角速度。

## FSM 设计

建议类名：

```python
class FSMStateWholeBodyControl(FSMState):
```

生命周期设计：

- `__init__`
  - 加载 `whole_body_control.yaml`。
  - 加载 ONNX session。
  - 读取 ONNX metadata，校验 `joint_names/default_joint_pos/joint_stiffness/joint_damping/action_scale` 长度一致。
  - 加载 motion npz。
  - 建立 motion joint order 到 policy joint order 的映射。
  - 建立 policy joint order 到本项目 `robot_data_` joint order 的映射。
  - 初始化 history deque、last action、target joint pos、frame counter。

- `on_enter`
  - `frame = start_frame`。
  - `init_to_world = None`。
  - `action_buffer = zeros(num_actions)`。
  - 用当前机器人真实关节状态构造第一帧 observation。
  - history buffer 用第一帧填满。
  - 可以选择先跑一次 inference 得到初始 `target_joint_pos`。
  - 打印 policy、motion、输入维度、输出维度、history length 等关键信息。

- `run`
  - 按 `physical_dt * decimation` 节拍运行推理。
  - 每次策略步：
    - 读取当前机器人关节 `q/dq`，按 policy joint order 重排。
    - 从 motion 中读取当前 frame 的参考关节与参考 anchor 姿态。
    - 计算 `motion_anchor_ori_b`。
    - 拼接单帧 observation。
    - 更新 history。
    - 按 `term_major` 或 `frame_major` flatten history。
    - ONNX 推理得到 action。
    - `target_joint_pos_policy = default_joint_pos + action_scale * action`。
    - 根据当前 `q/dq` 计算 `tau_policy = joint_stiffness * (target_joint_pos_policy - q_policy) - joint_damping * dq_policy`。
    - 将 policy order 的力矩 scatter 回本项目 29DoF 顺序。
    - 写入 `robot_data_`。
  - 每个控制周期都显式写入力控相关指令，避免切状态后残留其他策略指令。
  - motion 到末尾后保持最后一帧参考和最后一次有效力矩，不自动循环，不自动切换到其他状态。

- `on_exit`
  - 清空 action/history。
  - frame 归零。
  - 可选：把目标保持在当前关节角，避免退出瞬间跳变。

- `check_transition`
  - 支持 `gotoSTOP`、`gotoZERO`、`gotoMLP`、`gotoBEYONDMIMIC`。
  - 新增自身状态命令，比如 `gotoWHOLEBODYCONTROL`。

## 真机力控写入方式

`uc_sim2sim.py` 中已经验证过的关节力矩计算公式是：

```python
tau_policy = joint_stiffness * (target_joint_pos - q_policy) - joint_damping * dq_policy
```

本项目上机 FSM 采用同一条力控链路：

```python
tau_policy = joint_stiffness_policy * (target_joint_pos_policy - q_policy) - joint_damping_policy * dq_policy
tau_xmigcs = scatter_policy_order_to_xmigcs_order(tau_policy)

robot_data_.q_d_[6:] = robot_data_.q_a_[6:]
robot_data_.q_dot_d_[6:] = 0.0
robot_data_.tau_d_[6:] = tau_xmigcs
robot_data_.joint_kp_p_[:] = 0.0
robot_data_.joint_kd_p_[:] = 0.0
```

原因：

- `joint_stiffness/joint_damping` 只用于 FSM 内部复现 sim2sim 的力矩计算，不再作为关节命令增益下发。
- `q_d_` 用当前关节角占位，`joint_kp_p_/joint_kd_p_` 清零，避免命令侧额外叠加弹簧阻尼。
- `RobotInterface` 仍然负责真机零位、方向、串并联脚踝转换和 ROS 命令发布。

## 关节顺序映射

这是迁移最容易出错的点。

`uc_sim2sim.py` 中 `DEX29_JOINT_NAMES` 的顺序为：

```text
hip_pitch_l_joint, hip_pitch_r_joint, waist_yaw_joint,
hip_roll_l_joint, hip_roll_r_joint, waist_roll_joint,
...
```

本项目 `robot_data_.get_joint_pos()` 的顺序来自 `BodyServoIdMap`，等价于：

```text
hip_pitch_l_joint, hip_roll_l_joint, hip_yaw_l_joint,
knee_pitch_l_joint, ankle_pitch_l_joint, ankle_roll_l_joint,
hip_pitch_r_joint, hip_roll_r_joint, hip_yaw_r_joint,
knee_pitch_r_joint, ankle_pitch_r_joint, ankle_roll_r_joint,
waist_yaw_joint, waist_roll_joint, waist_pitch_joint,
shoulder_pitch_l_joint, shoulder_roll_l_joint, shoulder_yaw_l_joint,
elbow_pitch_l_joint, elbow_yaw_l_joint, wrist_pitch_l_joint, wrist_roll_l_joint,
shoulder_pitch_r_joint, shoulder_roll_r_joint, shoulder_yaw_r_joint,
elbow_pitch_r_joint, elbow_yaw_r_joint, wrist_pitch_r_joint, wrist_roll_r_joint
```

实现中需要维护两个映射：

- `policy_to_xmigcs`: ONNX `joint_names` -> 本项目 `joint_xml`。
- `xmigcs_to_policy`: 本项目 `joint_xml` -> ONNX `joint_names`。
- `motion_to_policy`: motion `.npz` joint order -> ONNX `joint_names`。

所有 `q/dq/target/tau/kp/kd/action_scale/default_joint_pos` 都必须明确处在某一个 order 中，不能混用。

## Observation 迁移细节

单帧 observation 按 sim2sim 逻辑：

```text
command:
  ref_joint_pos[num_actions]
  ref_joint_vel[num_actions]
motion_anchor_ori_b:
  relative anchor rotation first two columns, 6 dims
base_ang_vel:
  3 dims
joint_pos:
  q_policy - default_joint_pos
joint_vel:
  dq_policy
actions:
  last action
```

对于 29DoF，单帧维度应为：

```text
2 * 29 + 6 + 3 + 29 + 29 + 29 = 154
```

如果 ONNX metadata 中 history length 是 5，则输入维度应为：

```text
154 * 5 = 770
```

实际实现时应从 ONNX input shape 校验，不写死。

history 默认使用 `term_major`：

```text
command_history, motion_anchor_ori_b_history, base_ang_vel_history,
joint_pos_history, joint_vel_history, action_history
```

这点要保持和 `uc_sim2sim.py` 一致，否则策略输入虽然维度对了，语义会错。

## 状态机接入点

后续真正生成代码时，需要改这些位置：

1. `FSM/fsm_base.py`
   - 增加枚举，例如 `WHOLEBODYCONTROL = 9`。

2. `FSM/robot_fsm.py`
   - 导入 `FSMStateWholeBodyControl`。
   - 在 `_init_states()` 中注册：
     ```python
     self.state_objects[FSMStateName.WHOLEBODYCONTROL] = FSMStateWholeBodyControl(self.robot_data_)
     ```

3. 各可切入状态的 `check_transition`
   - 至少 STOP、ZERO、当前策略自身需要支持 `gotoWHOLEBODYCONTROL`。
   - 为了不影响其他策略，第一版不主动修改 MLP/BeyondMimic/DH/PBHC 的切换逻辑，除非后续明确需要从这些策略直接切入。

4. `config/dex_config.yaml`
   - `robot_interface.waist_control_status` 加 `gotoWHOLEBODYCONTROL`。
   - `robot_interface.arms_control_status` 加 `gotoWHOLEBODYCONTROL`。
   - `legs_control_status` 当前为空，腿部默认所有状态都会发布，无需加。

5. 键盘映射
   - 使用 `u -> gotoWHOLEBODYCONTROL`。
   - 保留 `z/c/m/h/v...` 等已有映射不变。

## 隔离原则

后续生成和优化代码时，必须遵循这些边界：

- 新策略代码只放在 `policy/whole_body_control/` 下。
- 只在 FSM 注册、配置允许状态、键盘 `u` 映射处做最小必要改动。
- 不修改 `policy/mlp`、`policy/beyond_mimic`、`policy/dh`、`policy/pbhc` 等已有策略内部逻辑。
- 不改变已有按键含义，`z/c/m/h/v/1/2/...` 保持原策略行为。
- 如果后续需要复用公共函数，优先在 `fsm_whole_body_control.py` 内部封装，避免引入会影响其他策略的全局改动。

## 文件迁移建议

建议复制而不是引用外部绝对路径：

```text
/home/mig/universal_control/MOSAIC/logs/uc_polocy.onnx
  -> policy/whole_body_control/model/uc_polocy.onnx

/home/mig/universal_control/MOSAIC/dexnpz/240527/neutral_dancecard_go_turn_jog_001__A534.npz
  -> policy/whole_body_control/motion_data/neutral_dancecard_go_turn_jog_001__A534.npz
```

这样上机代码是自包含的，不依赖 `/home/mig/universal_control/MOSAIC` 的路径存在。

## 安全策略

真机第一版建议加这些保护：

- `action_clip`，防止 ONNX 输出异常。
- `obs_clip`，防止传感器异常污染输入。
- `target_clip` 或关节限位，防止目标角跳变。
- `warm_start_time`，从当前真机姿态平滑过渡到策略第一帧目标。
- `loop_motion: false`，motion 结束后保持最后一帧参考和最后一次有效力矩，不自动循环，不自动切 STOP。
- 推理异常时保持上一帧目标，并打印错误；连续异常超过阈值后建议切 STOP。

## 初步实现顺序

建议下一步按这个顺序生成代码：

1. 复制 ONNX 和 motion 文件到 `policy/whole_body_control/`。
2. 创建 `config/whole_body_control.yaml`。
3. 创建 `fsm_whole_body_control.py`，先完成纯加载、metadata 校验、motion 校验。
4. 写 joint order 映射和 observation 构造函数。
5. 接入 FSM 注册，并只增加最小必要状态跳转。
6. 用一个小脚本或临时单元测试验证 ONNX 输入维度、输出维度、motion 映射。
7. 绑定键盘 `u`，在仿真中验证状态切换、observation 维度、力矩输出。
8. 真机前开启较小 `action_clip/torque_clip`、较长 `warm_start_time`，并先低幅度检查。

## 已确认决策

- 策略文件名使用 `uc_polocy.onnx`。
- motion 结束后保持最后一帧，不循环播放，不自动切 STOP。
- 不保留 `use_imu` 分支；姿态和角速度读取方式参考 `beyond_mimic`。
- 从键盘 `u` 切入，对应命令 `gotoWHOLEBODYCONTROL`。
- 第一版只控制 dex29 / 29DoF 全身，不预留 dex23/锁腕分支。
