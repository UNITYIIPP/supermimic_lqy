"""
RL Control Plugin (Python Version)
Main ROS2 node for humanoid robot RL control system
"""
import math
import os
import queue
import threading
import time
import sys
import gc

import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
# ROS messages
# from sensor_msgs.msg import Joy


from xmigcs.common.joystick import JoystickHumanoid, ControlFlag
# from xmigcs.common.xbox_control import XBOXController
# Local imports
from xmigcs.common.robot_data import RobotData
from xmigcs.FSM.robot_fsm import get_robot_fsm
from xmigcs.FSM.fsm_base import FSMStateName
from xmigcs.common.robot_interface import get_robot_interface
from xmigcs.utils.logging_utils import get_logger
from xmigcs.utils.xlog_utils import configure_xlog, xlog
from xmigcs.utils.control_profiler import ControlLoopProfiler
from xmigcs.vision.process import start_vision, stop_vision
# from xmigcs.common.stdin_keyboard_control  import KeyboardController
import functools


logger = get_logger(__name__)

def timing_decorator(func):
    """
    装饰器：记录函数执行时间
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()
        execution_time = end_time - start_time
        logger.info(f"[TIMING] {func.__name__} executed in {execution_time:.6f} seconds")
        return result
    return wrapper


class XMIGCSControlNode(Node):
    """xMIGCS控制节点Python版本"""

    def __init__(self, ):
        super().__init__('xmigcs_control_node')

        # 配置和参数
        self.floating_base_dof = 6

        # 加载配置
        self._load_config()

        # 初始化数据结构
        self._init_data_structures()

        # 机器人FSM
        self.robot_fsm = get_robot_fsm(
            self.robot_data,
            self.config,
        )

        # 机器人接口
        self.robot_interface = get_robot_interface(self.robot_data,
                                                   self.config_file)
        self.robot_interface.init(self)  # 传入node实例



        # 启动控制线程
        self._start_control_thread()

    def _load_config(self):
        """加载配置文件"""
        # 获取包路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        self.config_file = os.path.join(current_dir, 'config',
                                        'dex_config.yaml')

        with open(self.config_file, 'r') as f:
            self.config = yaml.safe_load(f)

        # 提取关键配置参数
        self.motor_num = self.config.get('motor_num')
        self.dt = self.config.get('dt')
        self.sim = self.config.get('sim')
        self.debug = self.config.get('debug')

        _cl = self.config.get('control_loop') or {}
        _period = _cl.get('wall_clock_period_s')
        self._control_loop_period_s = (
            float(_period) if _period is not None else float(self.dt)
        )
        _prof = _cl.get('profiler') or {}
        _prof_file = _prof.get('file') or {}
        _prof_file_path = (
            _prof_file.get('path') if bool(_prof_file.get('enabled', False)) else None
        )
        self.control_profiler = ControlLoopProfiler(
            enabled=bool(_prof.get('enabled', False)),
            window_size=int(_prof.get('window_size', 500)),
            log_interval_s=float(_prof.get('log_interval_s', 5.0)),
            target_period_ms=1000.0 * self._control_loop_period_s,
            log_file_path=_prof_file_path,
            deadline_metric_names=("work_total",),
        )
        _aff = _cl.get('affinity') or {}
        self._thread_affinity_enabled = bool(_aff.get('enabled', False))
        self._spin_cpus = self._parse_cpu_set(_aff.get('spin_cpus'))
        self._control_cpus = self._parse_cpu_set(_aff.get('control_cpus'))
        self._spin_fifo_prio = _aff.get('spin_fifo_prio')
        self._control_fifo_prio = _aff.get('control_fifo_prio')

        # 从配置中获取 robot_interface 配置，作为参数默认值来源
        robot_interface_cfg = self.config.get('robot_interface')
        default_comm_mode = robot_interface_cfg.get('comm_mode', 'ros2')

        # 声明 ROS2 参数，用于在运行时覆盖通讯方式
        # 例如：--ros-args -p comm_mode:=ros2_bridge / lpc / shm_rpc / tcp_rpc
        if not self.has_parameter('comm_mode'):
            self.declare_parameter('comm_mode', default_comm_mode)

        # 检查当前用户名，如果是ubuntu则抛出异常
        import getpass
        self.user_name = getpass.getuser().lower()
        if self.sim and self.user_name == 'ubuntu':
            raise RuntimeError("On ubuntu user, sim must be set to false")

    @staticmethod
    def _parse_cpu_set(value):
        if value is None:
            return None
        if isinstance(value, int):
            return {int(value)}
        if isinstance(value, (list, tuple, set)):
            return {int(v) for v in value}
        if isinstance(value, str):
            cpus = set()
            for part in value.split(','):
                part = part.strip()
                if not part:
                    continue
                if '-' in part:
                    lo, hi = part.split('-', 1)
                    cpus.update(range(int(lo), int(hi) + 1))
                else:
                    cpus.add(int(part))
            return cpus or None
        return None

    def _apply_current_thread_affinity(self, label: str, cpus, fifo_prio) -> None:
        if not self._thread_affinity_enabled:
            return
        if not cpus and fifo_prio is None:
            return
        try:
            if cpus:
                os.sched_setaffinity(0, set(cpus))
            if fifo_prio is not None:
                os.sched_setscheduler(
                    0, os.SCHED_FIFO, os.sched_param(int(fifo_prio))
                )
            xlog.info(
                f"thread_affinity_applied label={label} cpus={sorted(cpus) if cpus else None} "
                f"fifo_prio={fifo_prio}"
            )
        except (AttributeError, OSError, PermissionError, ValueError) as exc:
            xlog.warning(
                f"thread_affinity_failed label={label} cpus={sorted(cpus) if cpus else None} "
                f"fifo_prio={fifo_prio} error={exc}"
            )

    def apply_spin_thread_affinity(self) -> None:
        """Bind the ROS spin/main thread according to control_loop.affinity."""
        self._apply_current_thread_affinity(
            "ros_spin",
            self._spin_cpus,
            self._spin_fifo_prio,
        )

    def _init_data_structures(self):
        """初始化数据结构"""
        # 机器人数据
        self.robot_data = RobotData(self.motor_num, self.motor_num + self.floating_base_dof)
        self.robot_data.control_loop_period_s = self._control_loop_period_s
        self.robot_data.config_file_ = getattr(self, 'config_file', '')


    def _start_control_thread(self):
        """启动控制线程"""
        self.control_running = True
        self.control_thread = threading.Thread(target=self._rl_control_loop,
                                               daemon=True)
        self.control_thread.start()
        xlog.info("Control thread started")

    def _rl_control_loop(self):
        """主控制循环"""
        xlog.info("RL control loop starting...")
        self._apply_current_thread_affinity(
            "control_loop",
            self._control_cpus,
            self._control_fifo_prio,
        )
        gc_was_enabled = gc.isenabled()
        gc.collect()
        gc.disable()
        xlog.info("Python GC disabled for control loop")

        # 初始化时间戳
        time_passed = 0.0
        # 处理手柄数据
        self.robot_interface.process_controller_data()
        # 更新机器人数据
        self._update_robot_data(time_passed)
        # 切换到状态机初始状态
        self.robot_fsm.first_enter()
        last_control_freq_log_time = time.perf_counter()

        try:
            while self.control_running and rclpy.ok():
                loop_start = time.perf_counter()

                # 与 MosaicAgent.run 顺序对齐：policy.run(obs_prev) → env.step(action) → sleep。
                # env.step 内部是 "apply_action → physics_step → compute_observation(读 sensors)"，
                # 因此 obs 采样放在 send_motor_commands 之后；FSM 本拍使用的是上一拍末尾算出的 obs。
                # 顺序：clock → joystick → FSM(policy, write q_d_) → send → sensors → sleep
                time_passed += self._control_loop_period_s
                prof = self.control_profiler
                with prof.time("process_controller_data"):
                    self.robot_interface.process_controller_data()
                # 拉一次最新 GMR 遥操作参考帧（无上游时为 no-op），TELEOP_YIBO 等流式策略消费
                with prof.time("get_realtime_gmr_data"):
                    self.robot_interface.get_realtime_gmr_data()
                # self._update_robot_data(time_passed)
                with prof.time("fsm_total"):
                    self.robot_fsm.run_fsm(self.robot_interface.get_control_flag())

                self.robot_interface.update_param(
                    current_state=self.robot_fsm.get_current_state())
                with prof.time("send_motor_commands"):
                    self._send_control_commands()

                with prof.time("update_robot_data"):
                    self._update_robot_data(time_passed)

                work_ms = (time.perf_counter() - loop_start) * 1000.0
                prof.record("work_total", work_ms)
                with prof.time("sleep"):
                    self._wall_clock_align_control_period(loop_start)

                cycle_ms = (time.perf_counter() - loop_start) * 1000.0
                prof.record("cycle_total", cycle_ms)
                prof.maybe_log(logger)

                control_freq = 1.0 / (time.perf_counter() - loop_start)
                if time.perf_counter() - last_control_freq_log_time >= 5.0:
                    xlog.info(f"current control freq: {control_freq:.2f} Hz")
                    last_control_freq_log_time = time.perf_counter()
        finally:
            if gc_was_enabled:
                gc.enable()
                xlog.info("Python GC restored after control loop")

        xlog.info("RL control loop ended")

    def _wall_clock_align_control_period(self, loop_start: float) -> None:
        """
        与 MosaicAgent.run 中的延迟处理等价：
            time_until_next_step = period - (now - loop_start)
            if > 0: time.sleep(time_until_next_step)
            else:   logger.warning("Time until next step is negative: ...")
        纯 sleep、无 busy-wait；每拍超时都打 warning（不做 rate limit），仿真模式下不打。
        """
        time_until_next_step = (
            self._control_loop_period_s - (time.perf_counter() - loop_start)
        )
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)
        elif not self.sim:
            self.control_profiler.log_warning(
                logger,
                f"Time until next step is negative: {time_until_next_step}",
            )

    def _wait_for_start_signal(self):
        """等待启动信号"""
        start_file = "/tmp/rl_start_signal"
        self.get_logger().info("Waiting for start signal...")
        self.get_logger().info("Run: touch /tmp/rl_start_signal")

        # 删除可能存在的旧文件
        if os.path.exists(start_file):
            os.remove(start_file)

        # 等待启动文件出现
        while not os.path.exists(start_file) and rclpy.ok():
            time.sleep(0.5)

        self.get_logger().info("Start signal received, beginning RL control!")

    # @timing_decorator
    def _update_robot_data(self, time_passed: float):
        """更新机器人数据"""
        self.robot_interface.update_robot_data(time_passed)

    def _send_control_commands(self, ):
        """发布控制命令"""
        # 通过robot_interface发布控制命令
        self.robot_interface.send_motor_commands()

    def destroy_node(self):
        """节点销毁"""
        self.control_running = False
        self.robot_interface.destroy_node()
        if self.control_thread and self.control_thread.is_alive():
            self.control_thread.join(timeout=1.0)

        if hasattr(self, 'log_file') and self.log_file:
            self.log_file.close()

        super().destroy_node()


def main(args=None):
    """主函数"""
    configure_xlog(logger_id="xmigcs")
    rclpy.init(args=args)
    node = None
    vision = None
    try:
        node = XMIGCSControlNode()
        vision = start_vision(node.config, node.config_file)
        node.apply_spin_thread_affinity()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if node is not None:
                node.destroy_node()
        finally:
            stop_vision(vision)
            rclpy.try_shutdown()



if __name__ == '__main__':
    main()
