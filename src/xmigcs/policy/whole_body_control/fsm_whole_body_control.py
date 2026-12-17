from collections import deque
from pathlib import Path
import ast
import time

import numpy as np
import onnxruntime as ort
import yaml

from FSM.fsm_base import FSMState, FSMStateName
from common.joystick import ControlFlag
from common.robot_data import RobotData


DEX_MOTION_BODY_NAMES_BFS = [
    "pelvis",
    "hip_pitch_l_link",
    "hip_pitch_r_link",
    "waist_yaw_link",
    "imu_waist_link",
    "hip_roll_l_link",
    "hip_roll_r_link",
    "waist_roll_link",
    "hip_yaw_l_link",
    "hip_yaw_r_link",
    "waist_pitch_link",
    "knee_pitch_l_link",
    "knee_pitch_r_link",
    "head_yaw_link",
    "radar_head_link",
    "imu_head_link",
    "shoulder_pitch_l_link",
    "shoulder_pitch_r_link",
    "camera_body_front_link",
    "ankle_pitch_l_link",
    "ankle_pitch_r_link",
    "head_pitch_link",
    "shoulder_roll_l_link",
    "shoulder_roll_r_link",
    "ankle_roll_l_link",
    "ankle_roll_r_link",
    "camera_head_link",
    "shoulder_yaw_l_link",
    "shoulder_yaw_r_link",
    "elbow_pitch_l_link",
    "elbow_pitch_r_link",
    "elbow_yaw_l_link",
    "elbow_yaw_r_link",
    "wrist_pitch_l_link",
    "wrist_pitch_r_link",
    "wrist_roll_l_link",
    "wrist_roll_r_link",
    "left_tcp_link",
    "right_tcp_link",
]


DEX29_JOINT_NAMES = [
    "hip_pitch_l_joint",
    "hip_pitch_r_joint",
    "waist_yaw_joint",
    "hip_roll_l_joint",
    "hip_roll_r_joint",
    "waist_roll_joint",
    "hip_yaw_l_joint",
    "hip_yaw_r_joint",
    "waist_pitch_joint",
    "knee_pitch_l_joint",
    "knee_pitch_r_joint",
    "shoulder_pitch_l_joint",
    "shoulder_pitch_r_joint",
    "ankle_pitch_l_joint",
    "ankle_pitch_r_joint",
    "shoulder_roll_l_joint",
    "shoulder_roll_r_joint",
    "ankle_roll_l_joint",
    "ankle_roll_r_joint",
    "shoulder_yaw_l_joint",
    "shoulder_yaw_r_joint",
    "elbow_pitch_l_joint",
    "elbow_pitch_r_joint",
    "elbow_yaw_l_joint",
    "elbow_yaw_r_joint",
    "wrist_pitch_l_joint",
    "wrist_pitch_r_joint",
    "wrist_roll_l_joint",
    "wrist_roll_r_joint",
]


DEFAULT_JOINT_POS_29 = {
    "hip_pitch_l_joint": -0.25,
    "hip_pitch_r_joint": -0.25,
    "waist_yaw_joint": 0.0,
    "hip_roll_l_joint": 0.0,
    "hip_roll_r_joint": 0.0,
    "waist_roll_joint": 0.0,
    "hip_yaw_l_joint": 0.0,
    "hip_yaw_r_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "knee_pitch_l_joint": 0.5,
    "knee_pitch_r_joint": 0.5,
    "shoulder_pitch_l_joint": 0.0,
    "shoulder_pitch_r_joint": 0.0,
    "ankle_pitch_l_joint": -0.25,
    "ankle_pitch_r_joint": -0.25,
    "shoulder_roll_l_joint": 0.3,
    "shoulder_roll_r_joint": -0.3,
    "ankle_roll_l_joint": 0.0,
    "ankle_roll_r_joint": 0.0,
    "shoulder_yaw_l_joint": 0.0,
    "shoulder_yaw_r_joint": 0.0,
    "elbow_pitch_l_joint": -0.3,
    "elbow_pitch_r_joint": -0.3,
    "elbow_yaw_l_joint": 0.0,
    "elbow_yaw_r_joint": 0.0,
    "wrist_pitch_l_joint": 0.0,
    "wrist_pitch_r_joint": 0.0,
    "wrist_roll_l_joint": 0.0,
    "wrist_roll_r_joint": 0.0,
}


def _resolve_path(base_dir: Path, path_value: str) -> Path:
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def _parse_float_list(value):
    if value is None or value == "":
        return None
    value = value.strip()
    if value.startswith("["):
        return np.asarray(ast.literal_eval(value), dtype=np.float32)
    return np.asarray([float(x) for x in value.split(",") if x.strip()], dtype=np.float32)


def _parse_str_list(value):
    if value is None or value == "":
        return None
    return [x.strip() for x in value.split(",") if x.strip()]


def _fallback_gain(joint_name):
    if "hip_yaw" in joint_name:
        return 640.0, 25.0
    if "hip_roll" in joint_name or "hip_pitch" in joint_name:
        return 880.0, 33.0
    if "knee_pitch" in joint_name:
        return 1240.0, 48.0
    if "ankle" in joint_name:
        return 53.0, 2.1
    if "waist" in joint_name:
        return 410.0, 41.0
    if "shoulder_pitch" in joint_name or "shoulder_roll" in joint_name:
        return 100.0, 7.4
    if "shoulder_yaw" in joint_name or "elbow_pitch" in joint_name:
        return 90.0, 5.9
    if "elbow_yaw" in joint_name:
        return 50.0, 5.0
    if "wrist" in joint_name:
        return 20.0, 2.0
    return 100.0, 5.0


def _matrix_from_quat(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _yaw_quat(q):
    w, x, y, z = q
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)], dtype=np.float64)


def _quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _euler_to_quat(roll, pitch, yaw):
    cy = np.cos(yaw * 0.5)
    sy = np.sin(yaw * 0.5)
    cp = np.cos(pitch * 0.5)
    sp = np.sin(pitch * 0.5)
    cr = np.cos(roll * 0.5)
    sr = np.sin(roll * 0.5)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


def _quat_rotate_inverse(q, v):
    q_w = q[..., 0]
    q_vec = q[..., 1:]
    a = v * np.expand_dims(2.0 * q_w**2 - 1.0, axis=-1)
    b = np.cross(q_vec, v, axis=-1) * np.expand_dims(q_w, axis=-1) * 2.0
    dot = np.sum(q_vec * v, axis=-1, keepdims=True)
    c = q_vec * dot * 2.0
    return a - b + c


def _sanitize_array(value, *, name, max_abs=None):
    arr = np.asarray(value, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        bad_count = int(np.size(arr) - np.count_nonzero(np.isfinite(arr)))
        print(f"[FSMStateWholeBodyControl] warning: sanitized {bad_count} non-finite values in {name}")
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0e6, neginf=-1.0e6)
    if max_abs is not None:
        arr = np.clip(arr, -float(max_abs), float(max_abs))
    return arr.astype(np.float32, copy=False)


class FSMStateWholeBodyControl(FSMState):
    """Whole-body tracking policy migrated from UC sim2sim."""

    def __init__(self, robot_data: RobotData):
        super().__init__(robot_data)
        current_dir = Path(__file__).resolve().parent
        config_path = current_dir / "config" / "whole_body_control.yaml"
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.config_path = config_path
        config_dir = config_path.parent
        self.policy_path = _resolve_path(config_dir, self.config["policy_path"])
        self.motion_path = _resolve_path(config_dir, self.config["motion_path"])
        self.motor_num = int(self.config.get("motor_num", 29))
        self.physical_dt = float(self.config.get("physical_dt", 0.01))
        self.decimation = int(self.config.get("decimation", 1))
        self.history_order = self.config.get("history_order", "oldest_first")
        self.history_layout = self.config.get("history_layout", "term_major")
        self.motion_stride = max(1, int(self.config.get("motion_stride", 1)))
        self.loop_motion = bool(self.config.get("loop_motion", False))
        self.start_frame = int(self.config.get("start_frame", 0))
        self.auto_align_start_frame = bool(self.config.get("auto_align_start_frame", True))
        self.start_frame_search_stride = max(1, int(self.config.get("start_frame_search_stride", 1)))
        self.start_frame_alignment_joints = list(self.config.get("start_frame_alignment_joints", []))
        self.anchor_body_name = self.config.get("anchor_body_name", "waist_pitch_link")
        self.anchor_orientation_source = self.config.get("anchor_orientation_source", "imu_waist")
        self.angvel_frame = self.config.get("angvel_frame", "world")
        self.warm_start_time = float(self.config.get("warm_start_time", 0.0))
        self.torque_ramp_time = float(self.config.get("torque_ramp_time", 0.0))
        self.command_mode = self.config.get("command_mode", "low_level_pd")
        self.feedforward_torque_scale = float(self.config.get("feedforward_torque_scale", 0.0))
        self.max_target_delta_per_step = float(self.config.get("max_target_delta_per_step", 0.0))
        self.warn_dq_abs = float(self.config.get("warn_dq_abs", 0.0))
        self.warn_tau_abs = float(self.config.get("warn_tau_abs", 0.0))
        self.action_clip = float(self.config.get("action_clip", 100.0))
        self.obs_clip = float(self.config.get("obs_clip", 10000.0))
        self.target_clip = float(self.config.get("target_clip", 100.0))
        self.torque_clip = float(self.config.get("torque_clip", 200.0))
        self.inference_error_limit = int(self.config.get("inference_error_limit", 10))
        self.debug_interval = int(self.config.get("debug_interval", 0))
        self.print_inference_hz = bool(self.config.get("print_inference_hz", False))
        self.ankle_torque_adapter = bool(self.config.get("ankle_torque_adapter", True))
        self.ankle_adapter_min_kp = float(self.config.get("ankle_adapter_min_kp", 1.0))
        self.joint_xml = list(self.config["joint_xml"])

        if self.motor_num != 29 or len(self.joint_xml) != 29:
            raise ValueError("[FSMStateWholeBodyControl] first version supports dex29 / 29DoF only.")
        if self.command_mode not in ("low_level_pd", "direct_torque"):
            raise ValueError(f"[FSMStateWholeBodyControl] unsupported command_mode: {self.command_mode}")
        if not self.policy_path.is_file():
            raise FileNotFoundError(f"[FSMStateWholeBodyControl] ONNX policy not found: {self.policy_path}")
        if not self.motion_path.is_file():
            raise FileNotFoundError(f"[FSMStateWholeBodyControl] motion npz not found: {self.motion_path}")

        self.session = ort.InferenceSession(str(self.policy_path), providers=["CPUExecutionProvider"])
        self.policy_meta = self._load_policy_metadata(self.session)
        self.input_name = self.policy_meta["input_name"]
        self.output_name = self.policy_meta["output_name"]
        self.policy_joint_names = self.policy_meta["joint_names"]
        self.num_actions = len(self.policy_joint_names)
        if self.num_actions != 29:
            raise ValueError(f"[FSMStateWholeBodyControl] expected 29 actions, got {self.num_actions}")

        self.motion = self._load_motion(self.motion_path)
        self.motion_joint_indices = self._motion_joint_slice(self.motion, self.policy_joint_names)
        self.anchor_motion_index = self._get_named_body_index(self.motion["body_names"], self.anchor_body_name)
        self.policy_to_xmigcs = self._build_index_map(self.policy_joint_names, self.joint_xml, "policy", "xmigcs")
        self.xmigcs_to_policy = self._build_index_map(self.joint_xml, self.policy_joint_names, "xmigcs", "policy")
        self.start_frame_alignment_indices = self._build_start_frame_alignment_indices()
        self.torque_limit_policy = self._build_torque_limits()
        self.torque_limit_xmigcs = np.zeros(self.motor_num, dtype=np.float32)
        self.torque_limit_xmigcs[self.policy_to_xmigcs] = self.torque_limit_policy
        self.joint_stiffness_xmigcs = np.zeros(self.motor_num, dtype=np.float32)
        self.joint_damping_xmigcs = np.zeros(self.motor_num, dtype=np.float32)
        self.joint_stiffness_xmigcs[self.policy_to_xmigcs] = self.policy_meta["joint_stiffness"]
        self.joint_damping_xmigcs[self.policy_to_xmigcs] = self.policy_meta["joint_damping"]

        self.expected_obs_dim = self._expected_obs_dim()
        self.history_length = int(self.policy_meta["history_length"])
        self.frame_obs_dim = self.expected_obs_dim // self.history_length

        self.history = deque(maxlen=self.history_length)
        self.action_buffer = np.zeros(self.num_actions, dtype=np.float32)
        self.target_joint_pos_policy = self.policy_meta["default_joint_pos"].copy()
        self.target_joint_pos_xmigcs = np.zeros(self.motor_num, dtype=np.float32)
        self._last_target_joint_pos_policy = self.target_joint_pos_policy.copy()
        self.last_tau_xmigcs = np.zeros(self.motor_num, dtype=np.float32)
        self.frame = self.start_frame
        self.init_to_world = None
        self.last_run_time = time.perf_counter()
        self.inference_error_count = 0
        self._warmup_counter = 0
        self._warmup_steps = 0
        self._policy_step_count = 0
        self._torque_ramp_steps = 0
        self._warm_start_q_xmigcs = np.zeros(self.motor_num, dtype=np.float32)

        print(
            "[FSMStateWholeBodyControl] initialized "
            f"policy={self.policy_path}, motion={self.motion_path}, "
            f"input_dim={self.expected_obs_dim}, history={self.history_length}"
        )

    def _load_policy_metadata(self, session):
        meta = session.get_modelmeta().custom_metadata_map
        input_info = session.get_inputs()[0]
        output_info = session.get_outputs()[0]

        joint_names = _parse_str_list(meta.get("joint_names"))
        if not joint_names:
            raise ValueError("[FSMStateWholeBodyControl] ONNX metadata missing joint_names")

        default_joint_pos = _parse_float_list(meta.get("default_joint_pos"))
        joint_stiffness = _parse_float_list(meta.get("joint_stiffness"))
        joint_damping = _parse_float_list(meta.get("joint_damping"))
        action_scale = _parse_float_list(meta.get("action_scale"))
        body_names = _parse_str_list(meta.get("body_names")) or []
        observation_names = _parse_str_list(meta.get("observation_names")) or []
        history_lengths = _parse_float_list(meta.get("observation_history_lengths"))

        num_actions = len(joint_names)
        if default_joint_pos is None:
            default_joint_pos = np.asarray([DEFAULT_JOINT_POS_29.get(j, 0.0) for j in joint_names], dtype=np.float32)
        if joint_stiffness is None:
            joint_stiffness = np.asarray([_fallback_gain(j)[0] for j in joint_names], dtype=np.float32)
        if joint_damping is None:
            joint_damping = np.asarray([_fallback_gain(j)[1] for j in joint_names], dtype=np.float32)
        if action_scale is None:
            action_scale = np.full(num_actions, 0.25, dtype=np.float32)

        for name, arr in [
            ("default_joint_pos", default_joint_pos),
            ("joint_stiffness", joint_stiffness),
            ("joint_damping", joint_damping),
            ("action_scale", action_scale),
        ]:
            if len(arr) != num_actions:
                raise ValueError(f"[FSMStateWholeBodyControl] metadata {name} length mismatch")

        if history_lengths is not None and len(history_lengths) > 0:
            history_length = int(history_lengths[0])
            if not np.all(history_lengths.astype(np.int32) == history_length):
                raise ValueError(f"[FSMStateWholeBodyControl] mixed history lengths: {history_lengths}")
        else:
            history_length = 5

        return {
            "input_name": input_info.name,
            "input_shape": input_info.shape,
            "output_name": output_info.name,
            "output_shape": output_info.shape,
            "joint_names": joint_names,
            "default_joint_pos": default_joint_pos.astype(np.float32),
            "joint_stiffness": joint_stiffness.astype(np.float32),
            "joint_damping": joint_damping.astype(np.float32),
            "action_scale": action_scale.astype(np.float32),
            "anchor_body_name": meta.get("anchor_body_name", self.anchor_body_name),
            "body_names": body_names,
            "observation_names": observation_names,
            "history_length": history_length,
        }

    def _load_motion(self, motion_path):
        data = np.load(motion_path)
        required = ["joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"]
        missing = [key for key in required if key not in data.files]
        if missing:
            raise ValueError(f"[FSMStateWholeBodyControl] motion missing arrays: {missing}")

        if "body_names" in data.files:
            body_names = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in data["body_names"].tolist()]
        else:
            body_names = DEX_MOTION_BODY_NAMES_BFS

        fps = int(np.asarray(data["fps"]).reshape(-1)[0]) if "fps" in data.files else 0
        return {
            "fps": fps,
            "joint_pos": np.asarray(data["joint_pos"], dtype=np.float32),
            "joint_vel": np.asarray(data["joint_vel"], dtype=np.float32),
            "body_pos_w": np.asarray(data["body_pos_w"], dtype=np.float32),
            "body_quat_w": np.asarray(data["body_quat_w"], dtype=np.float32),
            "body_lin_vel_w": np.asarray(data["body_lin_vel_w"], dtype=np.float32),
            "body_ang_vel_w": np.asarray(data["body_ang_vel_w"], dtype=np.float32),
            "body_names": body_names,
        }

    def _motion_joint_slice(self, motion, policy_joint_names):
        motion_dim = motion["joint_pos"].shape[1]
        if motion_dim == len(policy_joint_names):
            return np.arange(motion_dim, dtype=np.int32)
        if motion_dim == 29:
            name_to_idx = {name: idx for idx, name in enumerate(DEX29_JOINT_NAMES)}
            missing = [name for name in policy_joint_names if name not in name_to_idx]
            if missing:
                raise ValueError(f"[FSMStateWholeBodyControl] policy joints missing from motion mapping: {missing}")
            return np.asarray([name_to_idx[name] for name in policy_joint_names], dtype=np.int32)
        raise ValueError(f"[FSMStateWholeBodyControl] unsupported motion joint dimension: {motion_dim}")

    @staticmethod
    def _get_named_body_index(names, body_name):
        if body_name not in names:
            raise ValueError(f"[FSMStateWholeBodyControl] body {body_name} not in motion body names")
        return names.index(body_name)

    @staticmethod
    def _build_index_map(source_names, target_names, source_label, target_label):
        missing = [name for name in source_names if name not in target_names]
        if missing:
            raise ValueError(
                f"[FSMStateWholeBodyControl] {source_label}->{target_label} mapping missing joints: {missing}"
            )
        return np.asarray([target_names.index(name) for name in source_names], dtype=np.int32)

    def _build_torque_limits(self):
        cfg = self.config.get("joint_torque_limits", {}) or {}
        limits = []
        for name in self.policy_joint_names:
            limit = self.torque_clip
            if name in cfg:
                limit = min(float(limit), float(cfg[name]))
            limits.append(limit)
        return np.asarray(limits, dtype=np.float32)

    def _build_start_frame_alignment_indices(self):
        if not self.start_frame_alignment_joints:
            return np.arange(len(self.policy_joint_names), dtype=np.int32)

        missing = [name for name in self.start_frame_alignment_joints if name not in self.policy_joint_names]
        if missing:
            raise ValueError(f"[FSMStateWholeBodyControl] alignment joints missing from policy: {missing}")
        return np.asarray(
            [self.policy_joint_names.index(name) for name in self.start_frame_alignment_joints],
            dtype=np.int32,
        )

    def _expected_obs_dim(self):
        shape = self.session.get_inputs()[0].shape
        last_dim = shape[-1]
        if isinstance(last_dim, int):
            return int(last_dim)
        raise ValueError(f"[FSMStateWholeBodyControl] dynamic ONNX input shape unsupported: {shape}")

    def on_enter(self):
        configured_frame = int(np.clip(self.start_frame, 0, self.motion["joint_pos"].shape[0] - 1))
        self.frame = self._select_start_frame(configured_frame)
        self.init_to_world = None
        self.action_buffer.fill(0.0)
        self.target_joint_pos_policy = self.policy_meta["default_joint_pos"].copy()
        self._last_target_joint_pos_policy = self.target_joint_pos_policy.copy()
        self._set_target_from_policy(self.target_joint_pos_policy, rate_limit=False)
        self.last_tau_xmigcs.fill(0.0)
        self.inference_error_count = 0
        self._warmup_counter = 0
        self._warmup_steps = max(0, int(self.warm_start_time / max(self.decimation * self.physical_dt, 1e-6)))
        self._policy_step_count = 0
        self._torque_ramp_steps = max(0, int(self.torque_ramp_time / max(self.decimation * self.physical_dt, 1e-6)))
        self._warm_start_q_xmigcs = self.robot_data_.get_joint_pos().copy()

        first_obs = self._build_frame_obs(self.frame)
        self.history.clear()
        for _ in range(self.history_length):
            self.history.append(first_obs.copy())

        initial_obs = self._build_policy_obs_from_history()
        initial_action = self._run_inference(initial_obs)
        if initial_action is not None:
            self.action_buffer = initial_action
            self._set_target_from_policy(self._action_to_target(initial_action))
            initial_tau_policy = self._compute_policy_torque(self.target_joint_pos_policy)
            if self._torque_ramp_steps > 0:
                initial_tau_policy = initial_tau_policy / float(self._torque_ramp_steps)
            self._set_last_tau_from_policy(initial_tau_policy)

        q_policy, dq_policy = self._get_policy_joint_state()
        target_err = self.target_joint_pos_policy - q_policy
        print(
            "[FSMStateWholeBodyControl] enter "
            f"frame={self.frame}, configured_frame={configured_frame}, "
            f"motion_frames={self.motion['joint_pos'].shape[0]}, obs_dim={self.expected_obs_dim}, "
            f"warmup_steps={self._warmup_steps}, torque_ramp_steps={self._torque_ramp_steps}, "
            f"command_mode={self.command_mode}, "
            f"initial_target_err_abs_max={np.max(np.abs(target_err)):.3f}, "
            f"initial_dq_abs_max={np.max(np.abs(dq_policy)):.3f}, "
            f"initial_tau_abs_max={np.max(np.abs(self.last_tau_xmigcs)):.3f}"
        )

    def run(self, flag: ControlFlag):
        self._write_motor_command()
        if int(self.robot_data_.time_now_ / self.physical_dt) % self.decimation == 0:
            current_time = time.perf_counter()
            dt = max(current_time - self.last_run_time, 1e-6)
            if self.print_inference_hz:
                print(f"[FSMStateWholeBodyControl] inference hz: {1.0 / dt:.2f}")
            self.last_run_time = current_time
            self._policy_step()

    def on_exit(self):
        self.history.clear()
        self.action_buffer.fill(0.0)
        self.target_joint_pos_policy = self.policy_meta["default_joint_pos"].copy()
        self._last_target_joint_pos_policy = self.target_joint_pos_policy.copy()
        self._set_target_from_policy(self.target_joint_pos_policy, rate_limit=False)
        self.last_tau_xmigcs.fill(0.0)
        self.frame = self.start_frame
        self.init_to_world = None
        self.inference_error_count = 0
        print("[FSMStateWholeBodyControl] exit")

    def check_transition(self, flag: ControlFlag) -> FSMStateName:
        if flag.fsm_state_command == "gotoSTOP":
            return FSMStateName.STOP
        if flag.fsm_state_command == "gotoZERO":
            return FSMStateName.ZERO
        if flag.fsm_state_command == "gotoMLP":
            return FSMStateName.MLP
        if flag.fsm_state_command == "gotoBEYONDMIMIC":
            return FSMStateName.BEYONDMIMIC
        if flag.fsm_state_command == "gotoWHOLEBODYCONTROL":
            return FSMStateName.WHOLEBODYCONTROL
        return None

    def _policy_step(self):
        frame_obs = self._build_frame_obs(self.frame)
        self.history.append(frame_obs)
        obs = self._build_policy_obs_from_history()
        action = self._run_inference(obs)
        if action is None:
            self.inference_error_count += 1
            if self.inference_error_count >= self.inference_error_limit:
                print("[FSMStateWholeBodyControl] inference error limit reached; holding last torque")
            return

        self.inference_error_count = 0
        self.action_buffer = action
        self._set_target_from_policy(self._action_to_target(action))
        tau_policy = self._compute_policy_torque(self.target_joint_pos_policy)
        if self._torque_ramp_steps > 0 and self._policy_step_count < self._torque_ramp_steps:
            ramp = (self._policy_step_count + 1) / float(self._torque_ramp_steps)
            tau_policy = tau_policy * ramp
        self._set_last_tau_from_policy(tau_policy)

        self._policy_step_count += 1
        if self.debug_interval > 0 and self._policy_step_count % self.debug_interval == 0:
            q_policy, dq_policy = self._get_policy_joint_state()
            target_err = self.target_joint_pos_policy - q_policy
            dq_abs = float(np.max(np.abs(dq_policy)))
            tau_abs = float(np.max(np.abs(self.last_tau_xmigcs)))
            print(
                "[FSMStateWholeBodyControl] debug "
                f"step={self._policy_step_count}, frame={self.frame}, "
                f"action_abs_max={np.max(np.abs(self.action_buffer)):.3f}, "
                f"target_err_abs_max={np.max(np.abs(target_err)):.3f}, "
                f"dq_abs_max={dq_abs:.3f}, "
                f"tau_abs_max={tau_abs:.3f}"
            )
            if (self.warn_dq_abs > 0.0 and dq_abs > self.warn_dq_abs) or (
                self.warn_tau_abs > 0.0 and tau_abs > self.warn_tau_abs
            ):
                print(
                    "[FSMStateWholeBodyControl] warning high tracking load "
                    f"frame={self.frame}, dq_abs_max={dq_abs:.3f}, tau_abs_max={tau_abs:.3f}"
                )

        self._advance_motion_frame()

    def _set_last_tau_from_policy(self, tau_policy):
        tau_xmigcs = np.zeros(self.motor_num, dtype=np.float32)
        tau_xmigcs[self.policy_to_xmigcs] = tau_policy
        tau_xmigcs = _sanitize_array(tau_xmigcs, name="tau_xmigcs")
        self.last_tau_xmigcs = np.clip(tau_xmigcs, -self.torque_limit_xmigcs, self.torque_limit_xmigcs)

    def _set_target_from_policy(self, target_policy, rate_limit=True):
        target_policy = target_policy.astype(np.float32, copy=False)
        if rate_limit and self.max_target_delta_per_step > 0.0:
            delta = np.clip(
                target_policy - self._last_target_joint_pos_policy,
                -self.max_target_delta_per_step,
                self.max_target_delta_per_step,
            )
            target_policy = self._last_target_joint_pos_policy + delta

        self.target_joint_pos_policy = target_policy.astype(np.float32, copy=True)
        self._last_target_joint_pos_policy = self.target_joint_pos_policy.copy()
        self.target_joint_pos_xmigcs = np.zeros(self.motor_num, dtype=np.float32)
        self.target_joint_pos_xmigcs[self.policy_to_xmigcs] = self.target_joint_pos_policy

    def _build_frame_obs(self, frame):
        frame = int(np.clip(frame, 0, self.motion["joint_pos"].shape[0] - 1))
        ref_joint_pos = self.motion["joint_pos"][frame, self.motion_joint_indices]
        ref_joint_vel = self.motion["joint_vel"][frame, self.motion_joint_indices]
        command = np.concatenate([ref_joint_pos, ref_joint_vel], axis=0)

        q_policy, dq_policy = self._get_policy_joint_state()
        robot_quat = self._get_anchor_quat(q_policy)
        ref_anchor_quat = self.motion["body_quat_w"][frame, self.anchor_motion_index].astype(np.float64)
        if self.init_to_world is None:
            self.init_to_world = _matrix_from_quat(_yaw_quat(robot_quat)) @ _matrix_from_quat(_yaw_quat(ref_anchor_quat)).T

        rel_rot = _matrix_from_quat(robot_quat).T @ self.init_to_world @ _matrix_from_quat(ref_anchor_quat)
        motion_anchor_ori_b = rel_rot[:, :2].reshape(-1).astype(np.float32)

        if self.angvel_frame == "base":
            base_ang_vel = _quat_rotate_inverse(
                robot_quat.reshape(1, 4), self.robot_data_.get_angular_velocity().reshape(1, 3)
            ).reshape(3)
        else:
            base_ang_vel = self.robot_data_.get_angular_velocity()

        joint_pos_rel = q_policy - self.policy_meta["default_joint_pos"]
        frame_obs = np.concatenate(
            [
                command.astype(np.float32),
                motion_anchor_ori_b.astype(np.float32),
                base_ang_vel.astype(np.float32),
                joint_pos_rel.astype(np.float32),
                dq_policy.astype(np.float32),
                self.action_buffer.astype(np.float32),
            ],
            axis=0,
        )

        if frame_obs.size != self.frame_obs_dim:
            raise RuntimeError(
                f"[FSMStateWholeBodyControl] frame obs dim mismatch: {frame_obs.size} != {self.frame_obs_dim}"
            )
        return _sanitize_array(frame_obs, name="frame_obs", max_abs=self.obs_clip)

    def _build_policy_obs_from_history(self):
        frames = list(self.history)
        if len(frames) != self.history_length:
            raise RuntimeError("[FSMStateWholeBodyControl] history is not initialized")
        if self.history_order == "newest_first":
            frames = frames[::-1]

        if self.history_layout == "frame_major":
            obs = np.concatenate(frames, axis=0).reshape(1, -1).astype(np.float32)
        else:
            term_sizes = [
                2 * self.num_actions,
                6,
                3,
                self.num_actions,
                self.num_actions,
                self.num_actions,
            ]
            starts = np.cumsum([0] + term_sizes[:-1])
            term_histories = []
            for start, size in zip(starts, term_sizes):
                term_histories.append(np.concatenate([frame[start : start + size] for frame in frames], axis=0))
            obs = np.concatenate(term_histories, axis=0).reshape(1, -1).astype(np.float32)

        if obs.shape[1] != self.expected_obs_dim:
            raise RuntimeError(
                f"[FSMStateWholeBodyControl] policy obs dim mismatch: {obs.shape[1]} != {self.expected_obs_dim}"
            )
        return _sanitize_array(obs, name="obs", max_abs=self.obs_clip)

    def _get_anchor_quat(self, q_policy):
        imu_quat = np.asarray(self.robot_data_.get_robot_quat(), dtype=np.float64)
        if self.anchor_orientation_source != "imu_waist":
            return imu_quat
        try:
            waist_yaw = float(q_policy[self.policy_joint_names.index("waist_yaw_joint")])
            waist_roll = float(q_policy[self.policy_joint_names.index("waist_roll_joint")])
            waist_pitch = float(q_policy[self.policy_joint_names.index("waist_pitch_joint")])
        except ValueError:
            return imu_quat

        q_yaw = _euler_to_quat(0.0, 0.0, waist_yaw)
        q_roll = _euler_to_quat(waist_roll, 0.0, 0.0)
        q_pitch = _euler_to_quat(0.0, waist_pitch, 0.0)
        return _quat_mul(imu_quat, _quat_mul(q_yaw, _quat_mul(q_roll, q_pitch)))

    def _run_inference(self, obs):
        try:
            output = self.session.run([self.output_name], {self.input_name: obs})[0]
            action = np.asarray(output, dtype=np.float32).reshape(-1)
            if action.size != self.num_actions:
                raise RuntimeError(f"action dim mismatch: {action.size} != {self.num_actions}")
            return _sanitize_array(action, name="action", max_abs=self.action_clip)
        except Exception as exc:
            print(f"[FSMStateWholeBodyControl] ONNX inference error: {exc}")
            return None

    def _action_to_target(self, action):
        target = self.policy_meta["default_joint_pos"] + self.policy_meta["action_scale"] * action
        if self._warmup_steps > 0 and self._warmup_counter < self._warmup_steps:
            blend = (self._warmup_counter + 1) / float(self._warmup_steps)
            warm_start_policy = self._warm_start_q_xmigcs[self.policy_to_xmigcs]
            target = (1.0 - blend) * warm_start_policy + blend * target
            self._warmup_counter += 1
        return _sanitize_array(target, name="target_joint_pos_policy", max_abs=self.target_clip)

    def _compute_policy_torque(self, target_joint_pos_policy):
        q_policy, dq_policy = self._get_policy_joint_state()
        tau = (
            self.policy_meta["joint_stiffness"] * (target_joint_pos_policy - q_policy)
            - self.policy_meta["joint_damping"] * dq_policy
        )
        return _sanitize_array(tau, name="tau_policy", max_abs=self.torque_clip)

    def _get_policy_joint_state(self):
        q_xmigcs = self.robot_data_.get_joint_pos()
        dq_xmigcs = self.robot_data_.get_joint_vel()
        q_policy = q_xmigcs[self.policy_to_xmigcs]
        dq_policy = dq_xmigcs[self.policy_to_xmigcs]
        return (
            _sanitize_array(q_policy, name="q_policy", max_abs=1000.0),
            _sanitize_array(dq_policy, name="dq_policy", max_abs=10000.0),
        )

    def _select_start_frame(self, configured_frame):
        if not self.auto_align_start_frame:
            return configured_frame
        q_policy, _ = self._get_policy_joint_state()
        motion_q = self.motion["joint_pos"][:, self.motion_joint_indices]
        frame_ids = np.arange(0, motion_q.shape[0], self.start_frame_search_stride, dtype=np.int32)
        alignment_indices = self.start_frame_alignment_indices
        q_align = q_policy[alignment_indices]
        motion_align = motion_q[:, alignment_indices]
        errors = np.mean((motion_align[frame_ids] - q_align.reshape(1, -1)) ** 2, axis=1)
        best_idx = int(np.argmin(errors))
        best_frame = int(frame_ids[best_idx])
        best_rmse = float(np.sqrt(errors[best_idx]))
        configured_err = float(np.sqrt(np.mean((motion_align[configured_frame] - q_align) ** 2)))
        print(
            "[FSMStateWholeBodyControl] start frame alignment "
            f"configured={configured_frame}, configured_rmse={configured_err:.3f}, "
            f"selected={best_frame}, selected_rmse={best_rmse:.3f}, "
            f"joints={len(alignment_indices)}"
        )
        return best_frame

    def _write_motor_command(self):
        base = self.robot_data_.q_d_.shape[0] - self.motor_num
        current_q = self.robot_data_.q_a_[base : base + self.motor_num].copy()
        if self.command_mode == "low_level_pd":
            self.robot_data_.q_d_[base : base + self.motor_num] = self.target_joint_pos_xmigcs
            self.robot_data_.q_dot_d_[base : base + self.motor_num] = 0.0
            self.robot_data_.tau_d_[base : base + self.motor_num] = self.last_tau_xmigcs * self.feedforward_torque_scale
            self.robot_data_.joint_kp_p_[: self.motor_num] = self.joint_stiffness_xmigcs
            self.robot_data_.joint_kd_p_[: self.motor_num] = self.joint_damping_xmigcs
        else:
            self.robot_data_.q_d_[base : base + self.motor_num] = current_q
            self.robot_data_.q_dot_d_[base : base + self.motor_num] = 0.0
            self.robot_data_.tau_d_[base : base + self.motor_num] = self.last_tau_xmigcs
            self.robot_data_.joint_kp_p_[: self.motor_num] = 0.0
            self.robot_data_.joint_kd_p_[: self.motor_num] = 0.0

        if self.ankle_torque_adapter:
            self._apply_ankle_torque_adapter(base, current_q, self.last_tau_xmigcs)

    def _apply_ankle_torque_adapter(self, base, current_q, tau_xmigcs):
        ankle_names = [
            "ankle_pitch_l_joint",
            "ankle_roll_l_joint",
            "ankle_pitch_r_joint",
            "ankle_roll_r_joint",
        ]
        for name in ankle_names:
            if name not in self.joint_xml:
                continue
            idx = self.joint_xml.index(name)
            policy_idx = self.policy_joint_names.index(name)
            kp = max(float(self.policy_meta["joint_stiffness"][policy_idx]), self.ankle_adapter_min_kp)
            self.robot_data_.joint_kp_p_[idx] = kp
            self.robot_data_.joint_kd_p_[idx] = 0.0
            self.robot_data_.q_d_[base + idx] = current_q[idx] + float(tau_xmigcs[idx]) / kp
            self.robot_data_.q_dot_d_[base + idx] = 0.0
            self.robot_data_.tau_d_[base + idx] = 0.0

    def _advance_motion_frame(self):
        last_frame = self.motion["joint_pos"].shape[0] - 1
        if self.frame >= last_frame:
            self.frame = last_frame
            return
        next_frame = self.frame + self.motion_stride
        if next_frame > last_frame:
            if self.loop_motion:
                self.frame = self.start_frame
                self.init_to_world = None
            else:
                self.frame = last_frame
        else:
            self.frame = next_frame
