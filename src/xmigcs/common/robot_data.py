"""
Robot Data Structure
Python equivalent of the C++ RobotData class
"""
import numpy as np
from scipy.spatial.transform import Rotation
from xmigcs.common.joystick import ControlFlag
import copy


class RobotData:
    """机器人状态数据结构"""

    def __init__(self, motor_num: int = 31, whole_joint_num: int = 37):
        self.motor_num = motor_num
        self.whole_joint_num = whole_joint_num

        # Joint states (actual)
        self.q_a_ = np.zeros(whole_joint_num)  # Joint positions
        self.q_dot_a_ = np.zeros(whole_joint_num)  # Joint velocities
        self.tau_a_ = np.zeros(whole_joint_num)  # Joint torques
        self.temperature_a = np.zeros(motor_num)  # Joint temperatures
        self.q_a_last = np.zeros(whole_joint_num)  # 上一时刻关节位置
        self.qdot_a_last = np.zeros(whole_joint_num)  # 上一时刻关节速度
        self.tor_a_last = np.zeros(whole_joint_num)  # 上一时刻关节力矩

        # Joint commands (desired)
        self.q_d_ = np.zeros(whole_joint_num)  # Desired joint positions
        self.q_d_s_ = np.zeros(
            whole_joint_num)  # Desired serial joint positions
        self.q_dot_d_ = np.zeros(whole_joint_num)  # Desired joint velocities
        self.tau_d_ = np.zeros(whole_joint_num)  # Desired joint torques

        # Control gains
        self.joint_kp_p_ = np.zeros(motor_num)  # Proportional gains
        self.joint_kd_p_ = np.zeros(motor_num)  # Derivative gains

        self.joint_kp_s_ = np.zeros(motor_num)  # Serial proportional gains
        self.joint_kd_s_ = np.zeros(motor_num)  # Serial derivative gains

        # IMU data: [yaw, pitch, roll, gyro_x, gyro_y, gyro_z, acc_x, acc_y, acc_z]
        self.imu_data_ = np.zeros(13)

        # Timing
        self.time_now_ = 0.0
        self.control_loop_period_s = None  # populated by the control node; optional in offline replay

        # Configuration
        self.config_file_ = ""

        # control cmd
        # walk command
        self.walk_cmd_ = np.zeros(3)  # x_speed, y_speed, yaw_speed
        # walk height command
        self.walk_height_cmd_ = 0.0
        # floating base command
        self.floating_base_cmd_ = np.zeros(
            4)  # waist_roll, waist_pitch, waist_yaw, height_cmd
        # footpoint command
        self.footpoint_cmd_ = np.array([False, 0, 0, 0],
                                       dtype=object)  # footflag,x,y,yaw
        # 状态切换时间
        self.trans_start_time = 0.0
        # 上一次状态的最后命令
        self.q_d_s_last_state = np.zeros(whole_joint_num)

        # 诊断信息: 电量，关节温度等
        self.diagnostic_info = {'battery_level': 100.0, 'joint_temperatures': self.temperature_a, 'motor_status': {}}

        # 实时遥操作参考帧（由 RobotInterfaceImpl.get_realtime_gmr_data() 写入；
        # 仅 TELEOP_YIBO 等流式策略消费）。未收到帧前保持 None。
        self.ref_body_pos_w = None
        self.ref_body_quat_w = None
        self.ref_body_lin_vel_w = None
        self.ref_body_ang_vel_w = None
        self.ref_joint_pos = None
        self.ref_joint_vel = None
        self.ref_sample_time = None    # monotonic timestamp represented by the interpolated pose
        self.ref_received_time = None  # monotonic arrival time of the newest source packet
        self.head_reference = None     # atomic (arrival, source stamp ns, pitch, yaw)
        self.head_feedback_time = None  # time of a complete two-motor sample
        self.wbc_head_active = False

    def copy_from(self, other: 'RobotData'):
        """从另一个RobotData对象复制数据"""
        self.q_a_[:] = other.q_a_[:]
        self.q_dot_a_[:] = other.q_dot_a_[:]
        self.tau_a_[:] = other.tau_a_[:]
        self.q_d_[:] = other.q_d_[:]
        self.q_dot_d_[:] = other.q_dot_d_[:]
        self.tau_d_[:] = other.tau_d_[:]
        self.joint_kp_p_[:] = other.joint_kp_p_[:]
        self.joint_kd_p_[:] = other.joint_kd_p_[:]
        self.imu_data_[:] = other.imu_data_[:]
        self.time_now_ = other.time_now_
        self.config_file_ = other.config_file_
        self.walk_cmd_[:] = other.walk_cmd_[:]
        self.floating_base_cmd_[:] = other.floating_base_cmd_[:]

    def get_joint_pos(self) -> np.ndarray:
        joint_start_idx = self.whole_joint_num - self.motor_num
        joint_pos = self.q_a_[joint_start_idx:].astype(np.float32)
        return joint_pos

    def get_desired_joint_pos(self) -> np.ndarray:
        joint_start_idx = self.whole_joint_num - self.motor_num
        desired_joint_pos = self.q_d_[joint_start_idx:].astype(np.float32)
        return desired_joint_pos

    def get_serial_joint_pos_desired(self) -> np.ndarray:
        joint_start_idx = self.whole_joint_num - self.motor_num
        joint_pos_desired = self.q_d_s_[joint_start_idx:].astype(np.float32)
        return joint_pos_desired

    def get_joint_vel(self) -> np.ndarray:
        joint_start_idx = self.whole_joint_num - self.motor_num
        joint_vel = self.q_dot_a_[joint_start_idx:].astype(np.float32)
        return joint_vel

    def get_angular_velocity(self) -> np.ndarray:
        omega_xyz = np.array(
            [self.imu_data_[3], self.imu_data_[4], self.imu_data_[5]],
            dtype=np.float32)
        return omega_xyz

    def get_robot_quat(self):
        rpy = np.array(
            [
                self.imu_data_[2],  # roll
                self.imu_data_[1],  # pitch
                self.imu_data_[0]  # yaw
            ],
            dtype=np.float32) * 1.0
        robot_quat_wxyz = self.euler_to_quaternion_scipy(
            rpy[0], rpy[1], rpy[2])
        return robot_quat_wxyz

    def euler_to_quaternion_scipy(self, roll, pitch, yaw, degrees=False):
        """
        使用SciPy进行欧拉角转四元数
        参数:
            roll: 绕x轴的旋转角度
            pitch: 绕y轴的旋转角度  
            yaw: 绕z轴的旋转角度
            degrees: 输入角度是否为度，默认为弧度
        返回:
            [w, x, y, z]: 四元数分量 (w为实部)
        """
        # 创建旋转对象 (顺序: 'xyz' 对应 roll, pitch, yaw)
        rotation = Rotation.from_euler('xyz', [roll, pitch, yaw],
                                       degrees=degrees)

        # 转换为四元数 (顺序: [x, y, z, w])
        quaternion = rotation.as_quat()

        return [quaternion[3], quaternion[0], quaternion[1],
                quaternion[2]]  # 返回 w, x, y, z

    def get_waist_yrp(self) -> np.ndarray:
        joint_pos = self.get_joint_pos()
        waist_yaw, waist_roll, waist_pitch = joint_pos[12], joint_pos[
            13], joint_pos[14]
        return np.array([waist_yaw, waist_roll, waist_pitch], dtype=np.float32)

    def get_base_linear_acceleration(self) -> np.ndarray:
        lin_acc = np.array(
            [self.imu_data_[6], self.imu_data_[7], self.imu_data_[8]],
            dtype=np.float32)
        return lin_acc

    def get_project_gravity(self) -> np.ndarray:
        """根据机器人姿态重力投影(待完善)

        Args:
            None
        """
        robot_quat_wxyz = self.get_robot_quat()
        robot_quat_xyzw = np.array([
            robot_quat_wxyz[1], robot_quat_wxyz[2], robot_quat_wxyz[3],
            robot_quat_wxyz[0]
        ])
        g = np.array([0., 0., -1.])
        projected_gravity = self.quat_rotate_inverse_numpy(robot_quat_xyzw, g)
        return projected_gravity

    def quat_rotate_inverse_numpy(self, q, v):
        """
        q: [x, y, z, w], shape=(4)\\
        v: [x, y, z], shape=(3)
        """
        q_w = q[3]
        q_vec = q[:3]
        a = v * (2.0 * q_w**2 - 1.0)
        b = np.cross(q_vec, v) * q_w * 2.0
        c = q_vec * np.dot(q_vec, v) * 2.0
        return a - b + c

    def get_walk_cmd(self) -> np.ndarray:
        """获取行走命令: [x_speed, y_speed, yaw_speed]"""
        return self.walk_cmd_

    def get_floating_base_cmd(self) -> np.ndarray:
        """获取浮动基座命令: [x, y, z, roll, pitch, yaw]"""
        return self.floating_base_cmd_

    def get_footpoint_cmd(self) -> np.ndarray:
        """获取足点命令: [footflag, x, y, yaw]"""
        return self.footpoint_cmd_

    def record_transition(self):
        """设置转换开始时间
        """
        self.trans_start_time = self.time_now_
        self.q_d_s_last_state = self.q_d_s_.copy()
        self.joint_kp_s_last_state = self.joint_kp_s_.copy()
        self.joint_kd_s_last_state = self.joint_kd_s_.copy()

    def get_last_state_serial_qd(self) -> np.ndarray:
        """获取上一个状态输出的串联关节指令"""
        return self.q_d_s_last_state[self.whole_joint_num - self.motor_num:].astype(np.float32)
    
    def get_last_state_serial_kp(self) -> np.ndarray:
        """获取上一个状态输出的串联关节刚度"""
        return self.joint_kp_s_last_state
    
    def get_last_state_serial_kd(self) -> np.ndarray:
        """获取上一个状态输出的串联关节阻尼"""
        return self.joint_kd_s_last_state
    
    def get_joint_kp(self) -> np.ndarray:
        """获取关节刚度"""
        return self.joint_kp_p_
    
    def get_joint_kd(self) -> np.ndarray:
        """获取关节阻尼"""
        return self.joint_kd_p_
    
    def set_walk_cmd(self, walk_cmd: np.ndarray, xyyaw_speed_limits: dict):
        """设置行走命令: [x_speed, y_speed, yaw_speed]"""
        self.walk_cmd_[:] = walk_cmd[:]
        self.walk_cmd_[0] = np.clip(self.walk_cmd_[0] + xyyaw_speed_limits["x_command_offset"], -xyyaw_speed_limits["max_x_minus"], xyyaw_speed_limits["max_x_plus"])
        self.walk_cmd_[1] = np.clip(self.walk_cmd_[1] + xyyaw_speed_limits["y_command_offset"], -xyyaw_speed_limits["max_y"], xyyaw_speed_limits["max_y"])
        self.walk_cmd_[2] = np.clip(self.walk_cmd_[2] + xyyaw_speed_limits["yaw_command_offset"], -xyyaw_speed_limits["max_yaw"], xyyaw_speed_limits["max_yaw"])
    
    def set_walk_height_cmd(self, walk_height_cmd: float):
        """设置行走高度命令"""
        self.walk_height_cmd_ = walk_height_cmd
    
    def set_floating_base_cmd(self, floating_base_cmd: np.ndarray):
        """设置浮动基座命令: [roll, pitch, yaw, height]"""
        self.floating_base_cmd_ = floating_base_cmd
