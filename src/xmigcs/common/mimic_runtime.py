# cython: wraparound=True
"""EVT2 motor order and the small FSM adapter needed by the two motion policies."""
from pathlib import Path

import numpy as np
import yaml

from xmigcs.FSM.fsm_base import FSMState


# RobotData serial motor order (same 29 body joints as TELEOP_YIBO, then head).
MJ_JOINTS_29 = [
    'hip_pitch_l_joint', 'hip_roll_l_joint', 'hip_yaw_l_joint', 'knee_pitch_l_joint',
    'ankle_pitch_l_joint', 'ankle_roll_l_joint', 'hip_pitch_r_joint', 'hip_roll_r_joint',
    'hip_yaw_r_joint', 'knee_pitch_r_joint', 'ankle_pitch_r_joint', 'ankle_roll_r_joint',
    'waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint',
    'shoulder_pitch_l_joint', 'shoulder_roll_l_joint', 'shoulder_yaw_l_joint',
    'elbow_pitch_l_joint', 'elbow_yaw_l_joint', 'wrist_pitch_l_joint', 'wrist_roll_l_joint',
    'shoulder_pitch_r_joint', 'shoulder_roll_r_joint', 'shoulder_yaw_r_joint',
    'elbow_pitch_r_joint', 'elbow_yaw_r_joint', 'wrist_pitch_r_joint', 'wrist_roll_r_joint',
]
MJ_JOINTS_31 = MJ_JOINTS_29 + ['head_pitch_joint', 'head_yaw_joint']


def matrix_from_quat(q):
    # The source RobotData returns float32 wxyz; this framework returns a list
    # of doubles. Round before products exactly as in the exported policy path.
    w, x, y, z = np.asarray(q, dtype=np.float32)
    return np.array([[1-2*(y**2+z**2), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x**2+z**2), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x**2+y**2)]])


class MimicState(FSMState):
    def _load_config(self, path):
        cfg = yaml.safe_load(Path(path).read_text())
        self.action_num_, self.motor_num_ = cfg['actions_size'], cfg['motor_num']
        self.dt_, self.decimation_ = cfg['dt'], cfg['control']['decimation']
        self.obs_size_, self.num_hist_ = cfg['size']['observations_size'], cfg['size']['num_hist']
        self.clip_obs_ = cfg['normalization']['clip_scales']['clip_observations']
        return cfg

    def _build_joint_mapping(self, names, fixed):
        if self.robot_data_.motor_num != len(names) or len(names) != self.motor_num_:
            raise ValueError('Mimic policies require exactly 31 EVT2 motors')
        period = self.robot_data_.control_loop_period_s
        if period is not None and not np.isclose(period, self.dt_, atol=1e-9, rtol=0):
            raise ValueError(f'Mimic FSM dt={self.dt_} differs from control period {period}')
        self.joint_xml = list(names)
        self.lab2mj = np.array([names.index(n) for n in self.joint_seq])
        self.default_angles_lab, self.action_scale_lab = self.joint_pos_array_seq, self.action_scale
        self.joint_pos_array, self.stiffness_array, self.damping_array = np.zeros((3, len(names)), np.float32)
        if len(fixed) != 2 or {j['name'] for j in fixed} != set(names) - set(self.joint_seq):
            raise ValueError('Fixed joints must cover exactly the two head joints')
        self._fixed_joints = [dict(j, mj_idx=names.index(j['name'])) for j in fixed]
        for values, policy, key in ((self.joint_pos_array, self.default_angles_lab, 'target_pos'),
                                    (self.stiffness_array, self.stiffness_array_seq, 'kp'),
                                    (self.damping_array, self.damping_array_seq, 'kd')):
            values[self.lab2mj] = policy
            for j in self._fixed_joints:
                values[j['mj_idx']] = j[key]

    def _apply_fixed_joints(self):
        rd = self.robot_data_
        base = rd.q_d_.size - self.motor_num_
        for joint in self._fixed_joints:
            i = joint['mj_idx']
            rd.q_d_[base+i] = joint['target_pos']
            rd.q_dot_d_[base+i] = rd.tau_d_[base+i] = 0
            rd.joint_kp_p_[i], rd.joint_kd_p_[i] = joint['kp'], joint['kd']

    def _init_buffers(self):
        self.observations_ = np.zeros(self.obs_size_ * self.num_hist_, dtype=np.float32)
        self.proprio_hist_buf_ = np.zeros_like(self.observations_)
        self.actions_, self.last_actions_ = np.zeros((2, self.action_num_), dtype=np.float32)
        self.is_first_obs_ = self.is_first_action_ = True

    def _update_proprio_history(self, proprio):
        history = self.proprio_hist_buf_.reshape(self.num_hist_, self.obs_size_)
        if self.is_first_obs_:
            history[:] = proprio
            self.is_first_obs_ = False
        else:
            history[:-1] = history[1:]
            history[-1] = proprio
        np.clip(self.proprio_hist_buf_, -self.clip_obs_, self.clip_obs_, out=self.observations_)

    def on_enter(self):
        for a in (self.observations_, self.proprio_hist_buf_, self.last_actions_, self.actions_):
            a.fill(0)
        self.is_first_obs_ = self.is_first_action_ = True
        rd = self.robot_data_
        idx = rd.q_d_.size - self.motor_num_ + self.lab2mj
        rd.q_d_[idx] = self.default_angles_lab
        rd.q_dot_d_[idx] = rd.tau_d_[idx] = 0
        self._apply_fixed_joints()

    def on_exit(self):
        pass

    def check_transition(self, *args, **kwargs):
        return {'allow_transition': True}
