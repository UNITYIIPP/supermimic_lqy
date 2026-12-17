"""50 Hz EVT2 walk/run policy, using the marathon MLP observation layout."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml

from xmigcs.FSM.fsm_base import FSMState
from xmigcs.common.mimic_runtime import MJ_JOINTS_31


DISTAL_ARMS = [f'{joint}_{side}_joint' for side in ('l', 'r')
               for joint in ('elbow_yaw', 'wrist_pitch', 'wrist_roll')]
HEAD = ['head_pitch_joint', 'head_yaw_joint']
HISTORY, FRAME, ACTIONS = 10, 85, 23


def _gait_index(command):
    # Match marathon MLP's strict comparisons on the float32 command.
    vx, vy, yaw = map(float, command)
    if vx > 1.2:
        return 5  # run
    if vx > 0.2:
        return 0  # forward
    if vx < -0.2:
        return 1  # backward
    if abs(vx) < 0.2 and abs(vy) > 0.2:
        return 2  # lateral
    if abs(vx) < 0.2 and abs(vy) < 0.2 and abs(yaw) > 0.2:
        return 3  # turn
    return 4  # idle


class FSMStateSWR(FSMState):
    def __init__(self, robot_data):
        super().__init__(robot_data)
        package = Path(__file__).resolve().parent
        cfg = yaml.safe_load((package / 'config/swr.yaml').read_text())
        period = robot_data.control_loop_period_s
        if (cfg['dt'] != 0.02 or cfg['control']['decimation'] != 1
                or (period is not None and not np.isclose(period, 0.02, rtol=0, atol=1e-9))):
            raise ValueError(f'SWR requires one policy step per 20 ms control tick (loop={period})')
        if robot_data.motor_num != len(MJ_JOINTS_31):
            raise ValueError('SWR requires 31 EVT2 motors')

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(package / 'model' / cfg['model_path']), options,
                                            providers=['CPUExecutionProvider'])
        for tensors, name, width in ((self.session.get_inputs(), 'obs', HISTORY * FRAME),
                                     (self.session.get_outputs(), 'actions', ACTIONS)):
            if (len(tensors) != 1 or tensors[0].name != name or tensors[0].shape != [1, width]
                    or tensors[0].type != 'tensor(float)'):
                raise ValueError(f'SWR expects float32 {name}[1,{width}]')

        meta = self.session.get_modelmeta().custom_metadata_map
        names = meta['joint_names'].split(',')
        if len(names) != ACTIONS or set(names) != set(MJ_JOINTS_31).difference(DISTAL_ARMS, HEAD):
            raise ValueError('SWR model joint_names must identify the 23 policy joints')
        self.motor_indices = np.array([MJ_JOINTS_31.index(n) for n in names])
        self.head_indices = [MJ_JOINTS_31.index(n) for n in HEAD]
        distal_indices = [MJ_JOINTS_31.index(n) for n in DISTAL_ARMS]

        def vector(key):
            values = np.array(meta[key].split(','), dtype=np.float32)
            if values.shape != (ACTIONS,) or not np.isfinite(values).all():
                raise ValueError(f'SWR model {key} requires {ACTIONS} finite values')
            return values

        self.default_pos = vector('default_joint_pos')
        self.action_scale = vector('action_scale')
        self.kp = np.zeros(robot_data.motor_num, dtype=np.float32)
        self.kd = np.zeros_like(self.kp)
        self.kp[self.motor_indices] = vector('joint_stiffness')
        self.kd[self.motor_indices] = vector('joint_damping')
        self.kp[distal_indices] = cfg['control']['distal_arm_kp']
        self.kd[distal_indices] = cfg['control']['distal_arm_kd']
        self.history = np.zeros((HISTORY, FRAME), dtype=np.float32)
        self.last_action = np.zeros(ACTIONS, dtype=np.float32)
        self.first_frame = True

    def on_enter(self):
        self.first_frame = True
        self.last_action.fill(0)

    def run(self, flag):
        rd = self.robot_data_
        q = rd.get_joint_pos()
        command = np.array([flag.x_speed_command, flag.y_speed_command, flag.yaw_speed_command],
                           dtype=np.float32)
        frame = self.history[HISTORY - 1]
        if not self.first_frame:
            self.history[:HISTORY - 1] = self.history[1:]
        frame[:3] = rd.get_angular_velocity()
        frame[3:6] = rd.get_project_gravity()
        frame[6:9] = command
        frame[9:15] = 0
        frame[9 + _gait_index(command)] = 1
        frame[15:38] = q[self.motor_indices] - self.default_pos
        frame[38:61] = rd.get_joint_vel()[self.motor_indices]
        frame[61:84] = self.last_action
        frame[84] = 1
        if not np.isfinite(frame).all():
            raise ValueError('SWR observation contains a non-finite value')
        np.clip(frame, -100, 100, out=frame)
        if self.first_frame:
            self.history[:HISTORY - 1] = frame
            self.first_frame = False

        output, = self.session.run(['actions'], {'obs': self.history.reshape(1, HISTORY * FRAME)})
        if not np.isfinite(output).all():
            raise ValueError('SWR model returned a non-finite action')
        np.clip(output[0], -100, 100, out=self.last_action)
        base = rd.whole_joint_num - rd.motor_num
        target = rd.q_d_[base:]
        target.fill(0)  # zero position for the six distal arm joints
        target[self.motor_indices] = self.default_pos + self.action_scale * self.last_action
        target[self.head_indices] = q[self.head_indices]  # unactuated here, Kp=Kd=0
        rd.q_dot_d_[base:] = 0
        rd.tau_d_[base:] = 0
        rd.joint_kp_p_[:] = self.kp
        rd.joint_kd_p_[:] = self.kd

    def on_exit(self):
        pass

    def check_transition(self, *args, **kwargs):
        return {'allow_transition': True}
