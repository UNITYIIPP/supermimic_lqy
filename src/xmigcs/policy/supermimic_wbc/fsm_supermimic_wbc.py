# cython: wraparound=True
"""50 Hz SUPERMIMIC_WBC EVT deployment for DeployBlink and DeploySparse5."""
from pathlib import Path
import csv
import re
import time
import xml.etree.ElementTree as ET

import numpy as np
import onnx
import onnxruntime as ort
from scipy.spatial.transform import Rotation
import yaml

from xmigcs.common.mimic_runtime import MJ_JOINTS_29, MJ_JOINTS_31, matrix_from_quat
from xmigcs.common.mimic_runtime import MimicState
from xmigcs.policy.supermimic_wbc.gmr_motion import GMRMotion
from xmigcs.policy.supermimic_wbc.head_tracking import HeadTracking
from xmigcs.policy.supermimic_wbc.reference_motion import ReferenceMotion
from xmigcs.utils.logging_utils import get_logger

_logger = get_logger(__name__)


def _quat(matrix):
    return Rotation.from_matrix(matrix).as_quat()[[3, 0, 1, 2]].astype(np.float32)


def _heading(matrix):
    yaw = np.arctan2(matrix[1, 0], matrix[0, 0])
    return Rotation.from_euler('z', yaw).as_matrix().astype(np.float32)


class FSMStateSUPERMIMIC_WBC(MimicState):
    """EVT tracking with joint or sparse keypoint reference windows."""

    INPUT_SHAPES = {'proprio': (930,), 'root_quat_hist': (80,),
                    'ref_joint_pos': (348,), 'ref_root': (84,)}

    def __init__(self, robot_data, config_path=None, model_path=None, motion_path=None, *, config=None):
        super().__init__(robot_data)
        package = Path(__file__).resolve().parent
        if config is not None and config_path is not None:
            raise ValueError('Specify either config or config_path')
        cfg = config if config is not None else yaml.safe_load(
            Path(config_path or package / 'config/supermimic_wbc.yaml').read_text())

        def resolve(value):
            path = Path(value).expanduser()
            return path if path.is_absolute() else package / path

        self.sparse5 = cfg.get('sparse5', False)
        if type(self.sparse5) is not bool:
            raise ValueError('sparse5 must be a YAML boolean (true or false)')
        self.model_path = str(resolve(model_path or cfg['model_path']))
        self.policy_config_path = resolve(cfg['policy_config'])
        sidecar = yaml.safe_load(self.policy_config_path.read_text())
        try:
            self._configure_export(sidecar)
        except (KeyError, ValueError) as exc:
            raise ValueError(f'sparse5={self.sparse5}: incompatible policy_config '
                             f'{self.policy_config_path}: {exc}') from exc
        self.input_shapes = self.INPUT_SHAPES
        self.reference_frames = 11 if self.sparse5 else 12
        if self.sparse5:
            from .sparse5_reference import Sparse5Reference
            self.keypoints = Sparse5Reference(self.joint_seq)
            self.input_shapes = {'proprio': (930,), 'root_quat_hist': (80,), 'ref_kp': (462,)}
        self.motor_num_, self.action_num_, self.num_hist_ = 31, 29, 10
        self.dt_ = float(cfg['dt'])
        ctrl = cfg['control']
        self.decimation_ = ctrl['decimation']
        if (type(self.decimation_) is not int or self.decimation_ < 1
                or not np.isfinite(self.dt_) or self.dt_ <= 0
                or not np.isclose(self.dt_ * self.decimation_, self.control_dt_, rtol=0, atol=1e-9)):
            raise ValueError('SUPERMIMIC_WBC requires dt * decimation = 0.02 s and a positive integer decimation')
        self._build_joint_mapping(MJ_JOINTS_31, cfg.get('fixed_joints', []))
        if {f['name'] for f in self._fixed_joints} != set(MJ_JOINTS_31) - set(self.joint_seq):
            raise ValueError('fixed_joints must cover exactly the two non-policy head joints')
        self.ref_source = str(cfg.get('ref_source', 'npz')).lower()
        head = cfg.get('head_tracking', {})
        if type(head.get('enabled', False)) is not bool:
            raise ValueError('head_tracking.enabled must be a YAML boolean')
        self.head_tracking = None
        if head.get('enabled'):
            if self.ref_source != 'gmr':
                raise ValueError('PICO head tracking requires ref_source: gmr')
            self.head_tracking = HeadTracking(head, self.dt_)
        self.motion_ = self._gmr = None
        self._start_frame = 0
        if self.ref_source == 'npz':
            self.motion_ = ReferenceMotion(str(resolve(motion_path or cfg['motion_path'])), self.joint_seq,
                                           clip_name=cfg.get('motion_clip'))
            self._start_frame = ctrl.get('start_frame', 0)
            if type(self._start_frame) is not int or not 0 <= self._start_frame < self.motion_.length:
                raise ValueError('start_frame must identify a frame within the reference clip')
        elif self.ref_source == 'gmr':
            self._gmr = GMRMotion(robot_data, cfg.get('gmr_joint_names'), self.joint_seq,
                                  self.control_dt_, cfg.get('gmr_gap_reset_s', 0.1), self.reference_frames - 1)
            self._warn_throttle_sec = float(cfg.get('warn_throttle_sec', 2.0))
            if not np.isfinite(self._warn_throttle_sec) or self._warn_throttle_sec <= 0:
                raise ValueError('warn_throttle_sec must be finite and positive')
        else:
            raise ValueError('SUPERMIMIC_WBC ref_source must be npz or gmr')
        warm = float(ctrl.get('warm_start_time', 0))
        if not np.isfinite(warm) or warm < 0:
            raise ValueError('warm_start_time must be finite and nonnegative')
        self._warm_start_steps = round(warm / self.dt_)
        self._align_heading = bool(ctrl.get('align_reference_heading', True))
        self._sensor_in_pelvis = self._load_sensor_rotation(ctrl.get('imu_frame', 'pelvis'))
        self.proprio_hist_ = np.zeros((10, 93), dtype=np.float32)
        self.root_quat_hist_ = np.zeros((10, 8), dtype=np.float32)
        self.actions_ = np.zeros(29, dtype=np.float32)
        self.last_actions_ = np.zeros(29, dtype=np.float32)
        self._frame, self.is_first_obs_ = self._start_frame, True
        self.policy_steps = 0
        self._robot_to_motion = np.eye(3, dtype=np.float32)
        self._last_joint_target = self.default_angles_lab.copy()
        rec = cfg.get('recording', {})
        self._record_enabled = bool(rec.get('enabled', False))
        self._record_dir = Path(rec.get('output_dir', 'logs/supermimic_wbc')).expanduser()
        self._record_file, self._record_writer = None, None
        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = 2, 1
        self.ort_session_ = ort.InferenceSession(self.model_path, options, providers=['CPUExecutionProvider'])
        inputs = {i.name: (tuple(i.shape), i.type) for i in self.ort_session_.get_inputs()}
        expected = {name: (shape, 'tensor(float)') for name, shape in self.input_shapes.items()}
        outputs = [(o.name, tuple(o.shape), o.type) for o in self.ort_session_.get_outputs()]
        if inputs != expected or outputs != [('action', (29,), 'tensor(float)')]:
            raise ValueError(f'sparse5={self.sparse5}: incompatible model_path {self.model_path}. '
                             f'Expected inputs {expected} and 29 actions, got {inputs}, {outputs}')
        self._validate_control_parameters()
        # Compile/warm up with valid unit quaternions without sampling robot data.
        warm_inputs = {name: np.zeros(shape, np.float32) for name, shape in self.input_shapes.items()}
        warm_inputs['root_quat_hist'].reshape(10, 8)[:, [0, 4]] = 1
        warm_inputs['proprio'].reshape(10, 93)[:, 61:64] = [0, 0, -1]
        if self.motion_ is not None:
            joints, roots = self.motion_.window(self._start_frame, self.reference_frames)
        else:
            joints = np.tile(self.default_angles_lab, self.reference_frames)
            roots = np.tile(np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float32), self.reference_frames)
        warm_inputs.update(self._reference_inputs(joints, roots))
        action, = self.ort_session_.run(['action'], warm_inputs)
        self._validate_action(action)
        _logger.info('SUPERMIMIC_WBC loaded %s: action 29', self.model_path)

    def _validate_control_parameters(self):
        """Compare exported motor parameters to the sidecar, independently of actor architecture."""
        graph = onnx.load(self.model_path, load_external_data=False).graph
        initializers = {tensor.name: tensor for tensor in graph.initializer}
        aliases = {node.output[0]: node.input[0] for node in graph.node
                   if node.op_type == 'Identity' and node.domain == ''}

        def initializer(name):
            # PyTorch may share equal buffers (pi.ref_q0 is an alias of q0 in the new export).
            seen = set()
            while name in aliases and name not in seen:
                seen.add(name)
                name = aliases[name]
            if name not in initializers:
                raise ValueError(f'Unsupported SUPERMIMIC_WBC export: missing ONNX initializer {name}')
            return initializers[name]

        if self.sparse5:
            params = [('q0', 'default_joint_pos', self.default_angles_lab),
                      ('pi.kp_alpha', 'action_scale', self.action_scale_lab)]
        else:
            params = [('pi.ref_q0', 'default_joint_pos', self.default_angles_lab),
                      ('pi.ref_alpha', 'action_scale', self.action_scale_lab)]
            if 'q0' in initializers or 'q0' in aliases:
                params.append(('q0', 'default_joint_pos', self.default_angles_lab))
        for tensor, key, expected in params:
            actual = onnx.numpy_helper.to_array(initializer(tensor), base_dir=str(Path(self.model_path).parent))
            if actual.shape != (29,) or not np.allclose(actual, expected, rtol=0, atol=1e-6):
                raise ValueError(f'SUPERMIMIC_WBC ONNX {tensor} does not match export YAML {key}: '
                                 f'{self.model_path} / {self.policy_config_path}')

    def _configure_export(self, cfg):
        # Standard DeployBlink YAML stores control parameters in the top-level
        # named dictionaries. Some exports additionally duplicate them in a
        # robot_control training snapshot; validate it when present.
        required = ('policy_joint_names', 'default_joint_pos', 'action_scale',
                    'joint_kp', 'joint_kd', 'motion', 'observation')
        if not isinstance(cfg, dict) or any(key not in cfg for key in required):
            raise ValueError(f'SUPERMIMIC_WBC export YAML requires fields: {required}')
        rc = cfg.get('robot_control')
        if 'robot_control' in cfg and (not isinstance(rc, dict)
                or rc.get('robot') != 'evt' or rc.get('version') != 1):
            raise ValueError('Expected EVT robot_control version 1 when snapshot is present')
        self.joint_seq = list(cfg['policy_joint_names'])
        if len(self.joint_seq) != 29 or set(self.joint_seq) != set(MJ_JOINTS_29):
            raise ValueError('SUPERMIMIC_WBC policy must control each EVT body joint once')
        if ((rc is not None and list(rc['joint_names']) != self.joint_seq)
                or list(cfg['motion']['joint_names']) != self.joint_seq
                or cfg['motion']['root_body_name'] != 'pelvis'
                or cfg['motion']['anchor_body_name'] != 'pelvis'):
            raise ValueError('Inconsistent policy/control/motion joint or pelvis definitions')
        # The supported four-input DeployBlink graph hardcodes central
        # differences at 50 Hz, including exports without a control snapshot.
        self.control_dt_ = float(rc['control_dt']) if rc is not None else 0.02
        if not np.isclose(self.control_dt_, 0.02, rtol=0, atol=1e-9):
            raise ValueError('DeployBlink graph requires control_dt = 0.02 s')
        obs = cfg['observation']
        if (obs['proprio']['proprio']['history_steps'] != 10
                or obs['root_quat_hist']['root_quat_hist']['history_steps'] != 10):
            raise ValueError('Expected 10 samples of proprio and root quaternion history')
        if self.sparse5:
            from .sparse5_reference import Sparse5Reference
            steps = list(range(-1, 10))
            bodies = list(Sparse5Reference.bodies)
            kp = obs.get('ref_kp', {}).get('ref_kp', {})
            interface = cfg.get('interface', {})
            if (interface.get('name') != 'sparse5' or cfg['motion']['future_steps'] != steps
                    or kp.get('future_steps') != steps or interface.get('goal_frames') != list(range(1, 11))
                    or kp.get('body_names') != bodies or cfg['motion'].get('body_names') != bodies):
                raise ValueError('Expected EVT sparse5 export with 11 frames and six ordered body poses')
        elif (cfg['motion']['future_steps'] != list(range(-1, 11))
              or obs['ref_joint_pos']['ref_joint_pos']['future_steps'] != list(range(-1, 11))
              or obs['ref_root']['ref_root']['future_steps'] != list(range(-1, 11))):
            raise ValueError('Expected DeployBlink future_steps -1..10')
        for attr, key, duplicate in (
            ('joint_pos_array_seq', 'default_joint_pos', 'q0'),
            ('action_scale', 'action_scale', 'alpha'),
            ('stiffness_array_seq', 'joint_kp', 'kp'),
            ('damping_array_seq', 'joint_kd', 'kd'),
        ):
            values = np.asarray([cfg[key][n] for n in self.joint_seq], dtype=np.float32)
            if values.shape != (29,) or not np.isfinite(values).all():
                raise ValueError(f'Invalid {key} in export YAML')
            if rc is not None:
                other = np.asarray(rc[duplicate], dtype=np.float32)
                if (other.shape != (29,) or not np.isfinite(other).all()
                        or not np.allclose(values, other, rtol=0, atol=1e-6)):
                    raise ValueError(f'Invalid or inconsistent {key}/{duplicate} in export YAML')
            if key != 'default_joint_pos' and np.any(values < 0):
                raise ValueError(f'{key} must be nonnegative')
            setattr(self, attr, values)

    @staticmethod
    def _load_sensor_rotation(frame):
        if frame == 'pelvis':
            return np.eye(3, dtype=np.float32)
        if frame != 'imu_waist_link':
            raise ValueError(f'Unsupported IMU frame: {frame}')
        urdf = Path(__file__).resolve().parents[2] / 'config/evt2_29.urdf'
        joint = next(j for j in ET.parse(urdf).getroot().findall('joint')
                     if j.get('name') == 'imu_waist_joint')
        return Rotation.from_euler('xyz', [float(x) for x in joint.find('origin').get('rpy').split()]
                                   ).as_matrix().astype(np.float32)

    def _pelvis_rotation_and_gyro(self):
        rotation = matrix_from_quat(self.robot_data_.get_robot_quat()).astype(np.float32)
        gyro = self._sensor_in_pelvis @ self.robot_data_.get_angular_velocity()
        return rotation @ self._sensor_in_pelvis.T, np.asarray(gyro, dtype=np.float32)

    def _align_robot_heading(self, reference_rotation):
        rotation, _ = self._pelvis_rotation_and_gyro()
        self._robot_to_motion = (_heading(reference_rotation) @ _heading(rotation).T
                                 if self._align_heading else np.eye(3, dtype=np.float32))

    def on_enter(self):
        self.on_exit()
        if self.head_tracking is not None:
            self.head_tracking.reset(self.robot_data_)
            self._head_status = None
        self._frame, self.policy_steps = self._start_frame, 0
        self._policy_ticks_remaining = self._warm_start_count = 0
        self.is_first_obs_ = True
        self.proprio_hist_.fill(0)
        self.root_quat_hist_.fill(0)
        self.actions_.fill(0)
        self.last_actions_.fill(0)
        self._warm_start_pose = self.robot_data_.get_joint_pos()[self.lab2mj].astype(np.float32).copy()
        self._write_joint_targets(self._warm_start_pose)
        self._robot_to_motion = np.eye(3, dtype=np.float32)
        self._startup_q = self._startup_rotation = None
        if self._gmr is not None:
            self._gmr.clear()
            self._first_gmr_stamp = self._last_gmr_stamp = None
            self._last_gmr_warning = -np.inf
        else:
            self._set_startup_reference(self.motion_.q[self._start_frame], self.motion_.root_R[self._start_frame])
        self._apply_pd_gains()
        self._apply_fixed_joints()
        self._start_recording()

    def _set_startup_reference(self, q, rotation):
        self._startup_q, self._startup_rotation = q, rotation
        if not self._warm_start_steps:
            self._align_robot_heading(rotation)

    def _collect_gmr(self):
        now = time.monotonic()
        if self._gmr.collect(now):
            self.is_first_obs_ = True
        if self._gmr.stalled(now):
            if now - self._last_gmr_warning >= self._warn_throttle_sec:
                if self._gmr.current is None:
                    _logger.warning('SUPERMIMIC_WBC waiting for the first valid GMR frame')
                else:
                    _logger.warning('SUPERMIMIC_WBC GMR stalled; continuing inference with the last valid pose')
                self._last_gmr_warning = now
            return False
        if self._startup_q is None:
            first = self._gmr.current
            self._set_startup_reference(first['q'], first['rot'])
        return True

    def run(self, flag):
        body_live = self._gmr is None or self._collect_gmr()
        # A frozen reference is usable for body inference, but not live head tracking.
        if not body_live and self._gmr.current is None:
            self._write_joint_targets(self._last_joint_target)
        elif self._warm_start_count < self._warm_start_steps:
            self._warm_start_count += 1
            blend = self._warm_start_count / self._warm_start_steps
            self._write_joint_targets((1-blend)*self._warm_start_pose + blend*self._startup_q)
            if self._warm_start_count == self._warm_start_steps:
                self._align_robot_heading(self._startup_rotation)
        elif self._policy_ticks_remaining:
            self._policy_ticks_remaining -= 1
            self._write_joint_targets(self._last_joint_target)
        else:
            if self._gmr is not None:
                stamp = self._gmr.current_time
                if self._first_gmr_stamp is None:
                    self._first_gmr_stamp = stamp
                elif stamp != self._last_gmr_stamp:
                    self._frame += 1
                self._last_gmr_stamp = stamp
            self.compute_observation(flag)
            self.compute_actions()
            self._apply_action_to_robot()
            self._record_frame()
            self.policy_steps += 1
            if self.motion_ is not None:
                self._frame = min(self._frame + 1, self.motion_.length - 1)
            self._policy_ticks_remaining = self.decimation_ - 1
        self._apply_pd_gains()
        self._apply_fixed_joints()
        if self.head_tracking is not None:
            status = self.head_tracking.apply(self.robot_data_, time.monotonic(), body_live)
            if status != self._head_status:
                _logger.info('SUPERMIMIC_WBC head: %s', status)
                self._head_status = status

    def _reference_inputs(self, joints, roots):
        if self.sparse5:
            return {'ref_kp': self.keypoints.poses(joints, roots)}
        return {'ref_joint_pos': joints, 'ref_root': roots}

    def compute_observation(self, flag=None):
        jp, root = (self._gmr.window() if self._gmr is not None else self.motion_.window(self._frame, self.reference_frames))
        self._reference_joints, self._reference_roots = jp, root
        rotation, gyro = self._pelvis_rotation_and_gyro()
        q = self.robot_data_.get_joint_pos()[self.lab2mj]
        qd = self.robot_data_.get_joint_vel()[self.lab2mj]
        proprio = np.concatenate((q-self.default_angles_lab, qd, gyro, -rotation[2], self.last_actions_))
        pair = np.concatenate((_quat(self._robot_to_motion @ rotation), root[3:7]))
        if not np.isfinite(proprio).all() or not np.isfinite(pair).all():
            raise ValueError('Nonfinite SUPERMIMIC_WBC observation')
        if self.is_first_obs_:
            self.proprio_hist_[:] = proprio
            self.root_quat_hist_[:] = pair
            self.is_first_obs_ = False
        else:
            self.proprio_hist_[:-1] = self.proprio_hist_[1:]
            self.root_quat_hist_[:-1] = self.root_quat_hist_[1:]
            self.proprio_hist_[-1] = proprio
            self.root_quat_hist_[-1] = pair
        self.onnx_inputs_ = {'proprio': self.proprio_hist_.reshape(-1).copy(),
                             'root_quat_hist': self.root_quat_hist_.reshape(-1).copy(),
                             **self._reference_inputs(jp, root)}

    @staticmethod
    def _validate_action(action):
        if action.shape != (29,) or not np.isfinite(action).all():
            raise ValueError('Invalid SUPERMIMIC_WBC action (expected 29 finite values)')

    def compute_actions(self):
        action, = self.ort_session_.run(['action'], self.onnx_inputs_)
        self._validate_action(action)
        self.actions_[:] = action

    def _write_joint_targets(self, target):
        target = np.asarray(target, dtype=np.float32)
        if target.shape != (29,) or not np.isfinite(target).all():
            raise ValueError('Invalid SUPERMIMIC_WBC joint target')
        self._last_joint_target = target.copy()
        indices = self.robot_data_.q_d_.size - self.motor_num_ + self.lab2mj
        self.robot_data_.q_d_[indices] = target
        self.robot_data_.q_dot_d_[indices] = 0
        self.robot_data_.tau_d_[indices] = 0

    def _apply_action_to_robot(self):
        # The exported actor already owns any reference skip and normalization.
        self._write_joint_targets(self.default_angles_lab + self.action_scale_lab*self.actions_)
        self.last_actions_[:] = self.actions_

    def _apply_pd_gains(self):
        self.robot_data_.joint_kp_p_[:] = self.stiffness_array
        self.robot_data_.joint_kd_p_[:] = self.damping_array

    def _start_recording(self):
        if not self._record_enabled:
            return
        try:
            self._record_dir.mkdir(parents=True, exist_ok=True)
            label = 'gmr' if self._gmr is not None else re.sub(r'[^A-Za-z0-9_-]+', '_', self.motion_.name)
            path = self._record_dir / f'{Path(self.model_path).stem}_{label}.csv'
            self._record_file = path.open('w', newline='')
            self._record_writer = csv.writer(self._record_file)
            header = ['wall_time_unix_s', 'robot_time_s', 'reference_time_s', 'reference_frame', 'target_reference_frame']
            for prefix in ('reference_root_quat_motion', 'actual_pelvis_quat_world', 'actual_pelvis_quat_motion'):
                header.extend(f'{prefix}_{axis}' for axis in ('w', 'x', 'y', 'z'))
            header.extend(f'actual_pelvis_gyro_local_{axis}' for axis in ('x', 'y', 'z'))
            for prefix in ('reference_q', 'reference_qd', 'next_reference_q', 'actual_q', 'actual_qd',
                           'actual_tau', 'policy_target_q', 'raw_action'):
                header.extend(f'{prefix}_{joint}' for joint in self.joint_seq)
            self._record_writer.writerow(header)
            self._record_file.flush()
            _logger.info('SUPERMIMIC_WBC recording (overwrite on entry): %s', path.resolve())
        except (OSError, csv.Error) as error:
            _logger.warning('SUPERMIMIC_WBC recording unavailable: %s', error)
            self.on_exit()

    def _record_frame(self):
        if self._record_writer is None:
            return
        f = self._frame
        rotation, gyro = self._pelvis_rotation_and_gyro()
        ref_q, next_q = self._reference_joints[:58].reshape(2, 29)
        if self._gmr is None:
            ref_time, target_frame = f*self.control_dt_, min(f+1, self.motion_.length-1)
            ref_qd = self.motion_.joint_velocity(f)
        else:
            ref_time = self._last_gmr_stamp - self._first_gmr_stamp
            target_frame = f + int(self._gmr.has_next)
            ref_qd = self._gmr.current['qd']
        row = [time.time(), self.robot_data_.time_now_, ref_time, f, target_frame]
        for values in (self._reference_roots[3:7], _quat(rotation),
                       _quat(self._robot_to_motion @ rotation), gyro, ref_q, ref_qd, next_q,
                       self.robot_data_.get_joint_pos()[self.lab2mj], self.robot_data_.get_joint_vel()[self.lab2mj],
                       self.robot_data_.tau_a_[-self.motor_num_:][self.lab2mj], self._last_joint_target, self.actions_):
            row.extend(values)
        try:
            self._record_writer.writerow(row)
            self._record_file.flush()
        except (OSError, csv.Error) as error:
            _logger.warning('SUPERMIMIC_WBC recording stopped: %s', error)
            self.on_exit()

    def on_exit(self):
        self.robot_data_.wbc_head_active = False
        if self._record_file is not None:
            try:
                self._record_file.close()
            except OSError as error:
                _logger.warning('SUPERMIMIC_WBC recording close failed: %s', error)
        self._record_file, self._record_writer = None, None
