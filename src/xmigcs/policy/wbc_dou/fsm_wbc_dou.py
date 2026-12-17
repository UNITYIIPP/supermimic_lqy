# cython: wraparound=True
"""50 Hz external-goal policy: one measured observation, five reference frames."""
import json
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort
import yaml

from xmigcs.FSM.fsm_base import FSMState
from xmigcs.common.gmr_reference import GMRReference
from xmigcs.common.gmr_reference_window import joint_permutation, rotation
from xmigcs.common.mimic_runtime import MJ_JOINTS_29, MJ_JOINTS_31
from xmigcs.utils.logging_utils import get_logger


ROOT = Path(__file__).resolve().parent
_logger = get_logger(__name__)
FRAMES = 5


def _asset(directory, name):
    base = (ROOT / directory).resolve()
    path = (base / name).resolve()
    if not path.is_relative_to(base):
        raise ValueError(f'WBC_DOU {directory} asset must be inside {base}: {name}')
    return path


def encode_goal(q, dq, rotations, pelvis):
    """Two blocks, NOT per-frame [q, dq, rot6d]. pelvis is the measured R_WB."""
    joints = np.concatenate((q, dq), axis=1).reshape(290)
    ori = (pelvis.T @ rotations)[:, :, :2].reshape(30)  # row-major, first two columns
    return np.concatenate((joints, ori)).astype(np.float32).reshape(1, 320)


class Motion:
    def __init__(self, path, names, policy_period, anchor):
        with np.load(path, allow_pickle=False) as data:
            if (not np.isclose(data['fps'].item(), 1 / policy_period) or data['root_body'].item() != anchor
                    or data['quaternion_order'].item() != 'wxyz'):
                raise ValueError('WBC_DOU requires a 50 Hz pelvis/wxyz reference')
            perm = joint_permutation(data['joint_names'], names)
            q, dq, quat = (np.asarray(data[k], dtype=np.float32)
                           for k in ('joint_pos', 'joint_vel', 'root_quat_w'))
            if (not len(q) or q.shape != (len(q), 29) or dq.shape != q.shape
                    or quat.shape != (len(q), 4) or not np.isfinite(q).all() or not np.isfinite(dq).all()):
                raise ValueError(f'Invalid WBC_DOU reference: {path}')
            self.q, self.dq, self.rot = q[:, perm], dq[:, perm], rotation(quat)

    def window(self, frame, end):
        ix = np.minimum(frame + np.arange(FRAMES), end - 1)
        return self.q[ix], self.dq[ix], self.rot[ix]


class FSMStateWBC_DOU(FSMState):
    def __init__(self, robot_data, config_path=None):
        super().__init__(robot_data)
        cfg = yaml.safe_load(Path(config_path or ROOT / 'config/wbc_dou.yaml').read_text())
        model = _asset('model', cfg.get('onnx_path', cfg.get('model')))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        for pool in ('intra_op', 'inter_op'):
            opts.add_session_config_entry(f'session.{pool}.allow_spinning', '0')
        self.session = ort.InferenceSession(str(model), opts, providers=['CPUExecutionProvider'])
        tensors = [(v.name, v.shape, v.type) for v in self.session.get_inputs() + self.session.get_outputs()]
        if tensors != [('history', [1, 1, 93], 'tensor(float)'), ('goal', [1, 320], 'tensor(float)'),
                       ('actions', [1, 29], 'tensor(float)')]:
            raise ValueError(f'Unexpected WBC_DOU policy interface: {tensors}')
        spec = json.loads(model.with_suffix('.json').read_text())
        if spec != json.loads(self.session.get_modelmeta().custom_metadata_map['policy_contract']):
            raise ValueError('WBC_DOU JSON does not match embedded ONNX contract')
        layout = spec['goal_layout']
        if (spec['format'] != 'supermimic_policy_external_goal' or spec['schema_version'] != 1
                or spec['actor_obs_mode'] != 'proprio' or spec['task'] != 'motion'
                or spec['normalization'] != 'included_in_graph; supply unnormalized inputs'
                or spec['action_mapping'] != 'joint_target = action_offset + action_scale * actions'
                or spec['history_terms'] != {'projected_gravity': 3, 'base_ang_vel': 3, 'joint_pos_minus_default': 29,
                                      'joint_vel': 29, 'previous_actions': 29} or spec['anchor_body_name'] != 'pelvis'
                or (layout['frames'], layout['stride_control_steps']) != (FRAMES, 1)
                or layout['order'] != 'flatten([joint_pos, joint_vel] per frame), then flatten(relative_anchor_rot6d per frame)'
                or layout['orientation'] != 'reference anchor relative to current robot anchor; first two rotation matrix columns, row-major'):
            raise ValueError('Unsupported WBC_DOU observation or goal contract')
        control = spec['robot_control']
        names = control['joint_names']
        if len(names) != 29 or set(names) != set(MJ_JOINTS_29):
            raise ValueError('Expected all 29 EVT body joints in policy order')
        # Same two-stage map on reads and writes: serial body axes, then ONNX order.
        motor_map = cfg['locked_joint_map']
        if (not all(type(i) is int for i in motor_map) or sorted(motor_map) != list(range(len(MJ_JOINTS_29))) or
                (cfg['num_obs'], cfg['num_goal'], cfg['num_actions'], cfg['motor_nums']) !=
                (tensors[0][1][-1], tensors[1][1][-1], tensors[2][1][-1], len(MJ_JOINTS_29))):
            raise ValueError('WBC_DOU dimensions or locked_joint_map differ from model/serial motor layout')
        self.motor_idx = np.asarray(motor_map)[joint_permutation(MJ_JOINTS_29, names)]
        self.physical_dt = float(cfg['physical_dt'])
        self.decimation_ = cfg['decimation']
        if type(self.decimation_) is not int or self.decimation_ < 1 or not np.isfinite(self.physical_dt) or self.physical_dt <= 0:
            raise ValueError('physical_dt must be positive and decimation a positive integer')
        self.inference_period_s = self.physical_dt * self.decimation_
        period = robot_data.control_loop_period_s
        if (robot_data.motor_num != len(MJ_JOINTS_31) or not np.isclose(control['control_dt'], self.inference_period_s)
                or (period is not None and not np.isclose(period, self.physical_dt))):
            raise ValueError('WBC_DOU requires 31 motors, physical_dt matching the control loop, and '
                             f"physical_dt * decimation = model control_dt ({control['control_dt']} s)")

        def vector(key):
            v = np.asarray(control[key], dtype=np.float32)
            if v.shape != (29,) or not np.isfinite(v).all():
                raise ValueError(f'Invalid WBC_DOU parameter: {key}')
            return v

        self.default, self.scale, self.offset, self.kp, self.kd = map(vector, (
            'default_joint_pos', 'action_scale', 'action_offset', 'joint_stiffness', 'joint_damping'))
        self.tau_limit = None
        if cfg['tau_limit_enabled']:
            limits = np.asarray(cfg['tau_limit'], dtype=np.float32)
            if limits.shape != (29,) or not np.isfinite(limits).all() or np.any(limits <= 0) or np.any(self.kp <= 0):
                raise ValueError('Invalid WBC_DOU torque limits or position gains')
            self.tau_limit = limits[self.motor_idx]
        anchor = cfg['anchor_body']
        bodies = cfg['body_names']
        if (len(bodies) != 24 or len(set(bodies)) != 24 or bodies[0] != anchor or anchor != spec['anchor_body_name']
                or cfg['npz_anchor_body_index'] != 0):
            raise ValueError('WBC_DOU requires the pelvis: GMR body 0, single NPZ root')
        self.warn_on_missing_ref = cfg['warn_on_missing_ref']
        self.warn_throttle_sec = float(cfg['warn_throttle_sec'])
        if not np.isfinite(self.warn_throttle_sec) or self.warn_throttle_sec < 0:
            raise ValueError('warn_throttle_sec must be finite and nonnegative')
        self.ref_source = cfg['ref_source']
        self.motion = self.gmr = None
        self.start = 0
        if self.ref_source == 'npz':
            path = ROOT / 'model' / cfg['motion_file'] if 'motion_file' in cfg else cfg['motion']
            self.motion = Motion(_asset('motion', path), names, self.inference_period_s, anchor)
            length = cfg.get('motion_length')
            if length is not None and (type(length) is not int or not 1 <= length <= len(self.motion.q)):
                raise ValueError('motion_length must be within the NPZ clip')
            self.end = length if length is not None and cfg['hold_final_reference'] else len(self.motion.q)
            self.start = cfg.get('start_frame', 0)
            if type(self.start) is not int or not 0 <= self.start < self.end:
                raise ValueError('Invalid WBC_DOU start_frame')
        elif self.ref_source == 'gmr':
            self.gmr = GMRReference(robot_data, cfg['gmr_joint_names'], names, self.inference_period_s,
                                    cfg['gmr_gap_reset_s'], future_count=FRAMES - 1)
        else:
            raise ValueError('WBC_DOU ref_source must be npz or gmr')
        self.previous = np.zeros(29, dtype=np.float32)

    def on_enter(self):
        self.frame = self.start
        self.previous.fill(0)
        self.target = self.robot_data_.get_joint_pos()[self.motor_idx].copy()
        self._tick = 0
        self._last_warn = -np.inf
        if self.gmr is not None:
            self.gmr.clear()
        _logger.info('WBC_DOU entered: %s, %.1f Hz (physical_dt=%s, decimation=%d)',
                     self.ref_source, 1 / self.inference_period_s, self.physical_dt, self.decimation_)

    def _window(self):
        if self.motion is not None:
            return self.motion.window(self.frame, self.end)
        _, current, future = self.gmr.sample()
        if current is None:
            return None
        return tuple(np.concatenate((current[k][None], future[k]), axis=0) for k in ('q', 'qd', 'rot'))

    def run(self, flag):
        rd = self.robot_data_
        if self.gmr is not None:
            now = time.monotonic()
            self.gmr.collect(now)
            if self.warn_on_missing_ref and self.gmr.stalled(now) and now - self._last_warn >= self.warn_throttle_sec:
                _logger.warning('WBC_DOU GMR: %s', 'waiting for first reference; holding entry pose'
                                if self.gmr.latest is None else 'stream stalled; holding reference window')
                self._last_warn = now
        window = self._window() if self._tick == 0 else None
        self._tick = (self._tick + 1) % self.decimation_
        if window is not None:
            pelvis = rotation(rd.get_robot_quat())
            history = np.concatenate((-pelvis[2], rd.get_angular_velocity(),
                                      rd.get_joint_pos()[self.motor_idx] - self.default,
                                      rd.get_joint_vel()[self.motor_idx], self.previous)).astype(np.float32)
            goal = encode_goal(*window, pelvis)
            if not np.isfinite(history).all() or not np.isfinite(goal).all():
                raise ValueError('Nonfinite WBC_DOU policy input')
            actions, = self.session.run(['actions'], {'history': history.reshape(1, 1, 93), 'goal': goal})
            self.target = self.offset + self.scale * actions[0]
            self.previous[:] = actions[0]
            if self.motion is not None:
                self.frame = min(self.frame + 1, self.end - 1)
        target = self.target
        if not np.isfinite(target).all():
            raise ValueError('Nonfinite WBC_DOU target')
        if self.tau_limit is not None:
            q, dq = rd.get_joint_pos()[self.motor_idx], rd.get_joint_vel()[self.motor_idx]
            tau = self.kp * (target - q) - self.kd * dq
            target = np.where(np.abs(tau) > self.tau_limit,
                              q + (np.clip(tau, -self.tau_limit, self.tau_limit) + self.kd * dq) / self.kp, target)
        # Serial motor order is 29 body joints then 2 head joints (uncontrolled).
        rd.q_d_[-31:][self.motor_idx] = target
        rd.q_d_[-2:] = 0
        rd.q_dot_d_[-31:] = rd.tau_d_[-31:] = 0
        rd.joint_kp_p_[self.motor_idx], rd.joint_kd_p_[self.motor_idx] = self.kp, self.kd
        rd.joint_kp_p_[-2:] = rd.joint_kd_p_[-2:] = 0

    def on_exit(self):
        pass

    def check_transition(self, *args, **kwargs):
        return {'allow_transition': True}
