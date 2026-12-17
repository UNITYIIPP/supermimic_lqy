"""FSM state for the two-input SuperMimic EVT2 ONNX motion tracker."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET

import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

from xmigcs.common.mimic_runtime import MJ_JOINTS_29, MJ_JOINTS_31
from xmigcs.common.joystick import ControlFlag
from xmigcs.common.robot_data import RobotData
from xmigcs.common.mimic_runtime import matrix_from_quat
from xmigcs.common.mimic_runtime import MimicState
from xmigcs.common.gmr_reference import GMRReference
from xmigcs.policy.supermimic.reference_motion import (
    ReferenceMotion, _rotation_6d, _yaw_matrix, encode_current_ref_goal,
)
from xmigcs.utils.logging_utils import get_logger


_logger = get_logger(__name__)


class FSMStateSUPERMIMIC(MimicState):
    """Run 50 Hz reference tracking with model-defined observation histories."""

    def __init__(self, robot_data: RobotData, config_path: str | None = None,
                 model_path: str | None = None, motion_path: str | None = None):
        super().__init__(robot_data)
        current_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = config_path or os.path.join(current_dir, "config", "supermimic.yaml")
        cfg = self._load_config(config_path)
        model_path = model_path or cfg["model_path"]
        if not os.path.isabs(model_path):
            model_path = os.path.join(current_dir, "model", model_path)
        self.ref_source = str(cfg.get("ref_source", "npz")).lower()
        if self.ref_source not in ("npz", "gmr"):
            raise ValueError("SuperMimic ref_source must be npz or gmr")

        self.model_path = model_path
        self._init_supermimic_session(model_path)
        self._configure_policy(cfg)
        self.motion_ = self._gmr = None
        self._start_frame = 0
        if self.ref_source == "npz":
            motion_path = motion_path or cfg["motion_path"]
            if not os.path.isabs(motion_path):
                motion_path = os.path.join(current_dir, "motion", motion_path)
            self.motion_ = ReferenceMotion(motion_path, self.joint_seq, self.goal_frames_, self.goal_encoding_,
                                           clip_name=cfg.get("motion_clip"))
            self._start_frame = int(cfg["control"].get("start_frame", 0))
            if not 0 <= self._start_frame < self.motion_.length:
                raise ValueError("start_frame is outside the usable reference frames")
        else:
            if not (self._causal_export or self._actor_export):
                raise ValueError("SuperMimic GMR requires a causal_history or current_ref model; use npz for legacy models")
            self._gmr = GMRReference(robot_data, cfg.get("gmr_joint_names"), self.joint_seq, self.control_dt_,
                                     cfg.get("gmr_gap_reset_s", 0.1), self.goal_frames_ if self._actor_export else 0)
            self._warn_on_missing_ref = bool(cfg.get("warn_on_missing_ref", True))
            self._warn_throttle_sec = float(cfg.get("warn_throttle_sec", 2.0))
            if not np.isfinite(self._warn_throttle_sec) or self._warn_throttle_sec <= 0:
                raise ValueError("warn_throttle_sec must be finite and positive")
        self._init_buffers()
        self.future_goal_ = np.zeros(0 if self._causal_export else self.goal_frames_ * 73, dtype=np.float32)
        self.goal_history_ = np.zeros((1, self.goal_frames_, 64), dtype=np.float32)
        self._reference_alignment = np.eye(3, dtype=np.float32)
        self._sensor_in_pelvis = self._load_sensor_rotation(cfg["control"].get("imu_frame", "pelvis"))
        self._warm_start_steps = max(0, round(float(cfg["control"].get("warm_start_time", 0.0)) / self.dt_))
        self._warm_start_pose = np.zeros(self.action_num_, dtype=np.float32)
        self._warm_start_count = 0
        self._align_heading = bool(cfg["control"].get("align_reference_heading", True))
        self._frame = self._start_frame
        self._policy_ticks_remaining = 0
        self._last_joint_target = self.joint_pos_array_seq.copy()
        recording = cfg.get("recording", {})
        self._record_enabled = bool(recording.get("enabled", False))
        self._record_dir = Path(recording.get("output_dir", "logs/supermimic")).expanduser()
        self._record_file = None
        self._record_writer = None

    def _start_recording(self) -> None:
        if not self._record_enabled:
            return
        file = None
        try:
            self._record_dir.mkdir(parents=True, exist_ok=True)
            label = "gmr" if self._gmr is not None else re.sub(r"[^A-Za-z0-9_-]+", "_", self.motion_.name)
            filename = f"{Path(self.model_path).stem}_{label}.csv"
            path = self._record_dir / filename
            file = path.open("w", newline="")
            axes = ("x", "y", "z")
            quat = ("w", "x", "y", "z")
            header = ["wall_time_unix_s", "robot_time_s", "reference_time_s", "reference_frame"]
            for prefix, components in (
                ("reference_root_pos_world", axes),
                ("reference_root_quat_world", quat),
                ("reference_root_quat_aligned", quat),
                ("reference_root_vel_world", axes),
                ("reference_root_gyro_world", axes),
                ("actual_pelvis_quat_world", quat),
                ("actual_pelvis_gyro_local", axes),
            ):
                header.extend(f"{prefix}_{component}" for component in components)
            for prefix in ("reference_q", "reference_qd", "actual_q", "actual_qd", "actual_tau",
                           "policy_target_q", "raw_action"):
                header.extend(f"{prefix}_{name}" for name in self.joint_seq)
            writer = csv.writer(file)
            writer.writerow(header)
            file.flush()
        except (OSError, csv.Error) as error:
            if file is not None:
                try:
                    file.close()
                except OSError:
                    pass
            _logger.warning("SUPERMIMIC trajectory recording unavailable: %s", error)
            return
        self._record_file, self._record_writer = file, writer
        _logger.info("SUPERMIMIC trajectory recording: %s", path.resolve())

    def _close_recording(self) -> None:
        if self._record_file is not None:
            try:
                self._record_file.close()
            except OSError as error:
                _logger.warning("SUPERMIMIC trajectory recording close failed: %s", error)
            self._record_file = None
            self._record_writer = None

    def _record_frame(self, reference, reference_time: float) -> None:
        if self._record_writer is None:
            return
        pelvis_rotation, gyro = self._pelvis_rotation_and_gyro()

        def quat_wxyz(matrix):
            xyzw = Rotation.from_matrix(matrix).as_quat()
            return xyzw[[3, 0, 1, 2]]

        reference_rotation = reference["rot"]
        row = [time.time(), self.robot_data_.time_now_, reference_time, self._frame]
        for values in (
            reference["pos"],
            quat_wxyz(reference_rotation),
            quat_wxyz(self._reference_alignment @ reference_rotation),
            reference["v"],
            reference["w"],
            quat_wxyz(pelvis_rotation),
            gyro,
            reference["q"],
            reference["qd"],
            self.robot_data_.get_joint_pos()[self.lab2mj],
            self.robot_data_.get_joint_vel()[self.lab2mj],
            self.robot_data_.tau_a_[-self.motor_num_:][self.lab2mj],
            self._last_joint_target,
            self.actions_,
        ):
            row.extend(values)
        try:
            self._record_writer.writerow(row)
            self._record_file.flush()
        except (OSError, csv.Error) as error:
            _logger.warning("SUPERMIMIC trajectory recording stopped: %s", error)
            self._close_recording()

    def on_exit(self) -> None:
        self._close_recording()
        super().on_exit()

    def _configure_policy(self, cfg: dict) -> None:
        """Select the parameter and feature contract from the ONNX interface."""
        self.action_gain = np.ones(29, dtype=np.float32)
        self.reference_mask = np.zeros(29, dtype=np.float32)
        if self._causal_export:
            spec = self._configure_causal_policy()
        else:
            spec = self._configure_actor_policy() if self._actor_export else self._configure_embedded_policy()
            self.action_offset = self.joint_pos_array_seq.copy()
        arrays = (self.joint_pos_array_seq, self.action_scale,
                  self.stiffness_array_seq, self.damping_array_seq,
                  self.action_gain, self.reference_mask, self.action_offset)
        if (self.action_num_ != 29 or len(self.joint_seq) != 29 or set(self.joint_seq) != set(MJ_JOINTS_29)
                or any(a.shape != (29,) or not np.isfinite(a).all() for a in arrays)
                or np.any(self.action_scale <= 0) or np.any(self.stiffness_array_seq < 0)
                or np.any(self.damping_array_seq < 0)):
            raise ValueError("SuperMimic model, gains, and EVT2 joint names do not match")
        expected_obs = 93 if self._causal_export else 99
        if self.motor_num_ != len(MJ_JOINTS_31) or self.obs_size_ != expected_obs or self.num_hist_ < 1:
            raise ValueError(f"Expected 31 motors and {expected_obs} features per observation")
        if not np.isfinite(self.control_dt_) or not np.isclose(self.control_dt_, 0.02, rtol=1e-6, atol=1e-9):
            raise ValueError("SuperMimic policy period must be 0.02 s for the 50 Hz reference motion")
        if (not isinstance(self.decimation_, (int, np.integer))
                or isinstance(self.decimation_, bool) or self.decimation_ < 1
                or not np.isfinite(self.dt_) or self.dt_ <= 0
                or not np.isclose(self.dt_ * self.decimation_, self.control_dt_, rtol=1e-6, atol=1e-9)):
            raise ValueError(
                "SuperMimic requires positive dt and integer decimation >= 1 with "
                f"dt * decimation = 0.02 s (got dt={self.dt_}, decimation={self.decimation_})"
            )
        expected_encoding = ("causal_history" if self._causal_export else
                             "current_ref" if self._actor_export else "reference_relative")
        configured_encoding = cfg.get("goal_encoding", "auto")
        if configured_encoding not in ("auto", expected_encoding):
            raise ValueError(f"This model requires {expected_encoding} goals")
        self.goal_encoding_ = expected_encoding
        if any(joint.get("name") in self.joint_seq for joint in cfg.get("fixed_joints", [])):
            raise ValueError("fixed_joints cannot override a joint controlled by the ONNX policy")
        self._build_joint_mapping(MJ_JOINTS_31, cfg.get("fixed_joints", []))
        source = "actor JSON" if self._actor_export else "ONNX"
        print(f"[FSMStateSUPERMIMIC] Parameters from {source}: iteration={spec.get('iteration', 'unknown')}, "
              f"action_scale={np.unique(self.action_scale).tolist()}, "
              f"policy_period={self.control_dt_:g}s, history={self.num_hist_}")

    def _configure_causal_policy(self) -> dict:
        """Validate the deployment interface without pinning task_id or representation."""
        try:
            metadata = self.ort_session_.get_modelmeta().custom_metadata_map
            spec = json.loads(metadata["policy_contract"])
            sidecar = Path(self.model_path).with_suffix(".json")
            if sidecar.exists():
                with sidecar.open() as stream:
                    if json.load(stream) != spec:
                        raise ValueError("JSON sidecar disagrees with embedded policy_contract")
            expected = {
                "schema_version": 2, "format": "supermimic_policy_external_goal",
                "task": "motion", "actor_obs_mode": "proprio",
                "motion_goal_mode": "causal_history", "anchor_body_name": "pelvis",
                "history_shape": list(self._obs_input_shape),
                "goal_shape": [1, self.goal_frames_, 64], "goal_input_name": "goal_history",
                "actions_shape": [1, 29], "history_layout": "frame_major_oldest_to_newest",
                "dtype": "float32",
                "normalization": "included_in_graph; supply unnormalized inputs",
                "action_mapping": "joint_target = action_offset + action_scale * actions",
                "action_clipping": "none_in_graph",
                "history_terms": {"projected_gravity": 3, "base_ang_vel": 3,
                                  "joint_pos_minus_default": 29, "joint_vel": 29,
                                  "previous_actions": 29},
            }
            for key, value in expected.items():
                if spec.get(key) != value:
                    raise ValueError(f"unsupported policy_contract.{key}")
            layout = spec["goal_layout"]
            expected_layout = {
                "order": "[joint_pos, joint_vel, relative_anchor_rot6d] per frame",
                "frames": self.goal_frames_,
                "frame_offsets_control_steps": list(range(1 - self.goal_frames_, 1)),
                "history_layout": "frame_major_oldest_to_newest",
                "joint_positions": "absolute radians in robot_control.joint_names order",
                "joint_velocities": "corresponding reference file joint_vel, rad/s",
                "orientation": "reference anchor relative to robot anchor at that historical observation; first two rotation matrix columns, row-major; cache without recomputing",
                "reset_padding": "repeat first observed frame in both histories; retain file joint_vel",
                "future_frames": 0,
            }
            if any(layout.get(k) != v for k, v in expected_layout.items()):
                raise ValueError("unsupported causal goal_layout")
            control = spec["robot_control"]
            if control["robot"] != "evt":
                raise ValueError("robot_control must describe EVT")
            if "robot_control" in metadata and json.loads(metadata["robot_control"]) != control:
                raise ValueError("robot_control metadata disagrees with policy_contract")
            self.joint_seq = list(control["joint_names"])
            for attribute, key in (
                ("joint_pos_array_seq", "default_joint_pos"), ("action_offset", "action_offset"),
                ("action_scale", "action_scale"), ("stiffness_array_seq", "joint_stiffness"),
                ("damping_array_seq", "joint_damping"),
            ):
                setattr(self, attribute, np.asarray(control[key], dtype=np.float32))
            self.control_dt_ = float(control["control_dt"])
            # The trained graph owns normalization; preserve the raw sensor input
            # even when a legacy YAML specifies a finite observation clip.
            self.clip_obs_ = np.inf
        except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Invalid SuperMimic causal policy contract in {self.model_path}: {error}") from error
        return spec

    def _configure_embedded_policy(self) -> dict:
        """Keep the original embedded SuperMimic interface authoritative."""
        raw = self.ort_session_.get_modelmeta().custom_metadata_map.get("supermimic_interface")
        try:
            spec = json.loads(raw) if raw else None
            if not isinstance(spec, dict) or spec.get("robot") != "tiangong":
                raise ValueError("missing Tiangong supermimic_interface")
            self.joint_seq = list(spec["joint_names"])
            self.joint_pos_array_seq = np.asarray(spec["default_joint_positions"], dtype=np.float32)
            self.action_scale = np.asarray(spec["action_scales"], dtype=np.float32)
            rows = spec["robot_config"]["joints"]
            if len(rows) != 29 or len({joint["name"] for joint in rows}) != 29:
                raise ValueError("robot_config must contain 29 distinct joints")
            joints = {joint["name"]: joint for joint in rows}
            if set(joints) != set(self.joint_seq):
                raise ValueError("robot_config joints differ from policy joint_names")
            self.stiffness_array_seq = np.asarray([joints[n]["stiffness"] for n in self.joint_seq], dtype=np.float32)
            self.damping_array_seq = np.asarray([joints[n]["damping"] for n in self.joint_seq], dtype=np.float32)
            self.control_dt_ = float(spec["control_dt_s"])
            snapshot_q = np.asarray([joints[n]["default_pos"] for n in self.joint_seq], dtype=np.float32)
            snapshot_scale = np.asarray([joints[n]["action_scale"] for n in self.joint_seq], dtype=np.float32)
            if (self.joint_pos_array_seq.shape != (29,) or self.action_scale.shape != (29,)
                    or not np.allclose(self.joint_pos_array_seq, snapshot_q, rtol=1e-6, atol=1e-7)
                    or not np.allclose(self.action_scale, snapshot_scale, rtol=1e-6, atol=1e-7)):
                raise ValueError("ONNX action/default-position fields disagree with robot_config")
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError(
                f"Invalid or incomplete embedded SuperMimic parameters in {self.model_path}: {error}. "
                "Re-export with tools/export_onnx.py to embed robot_config; YAML and JSON sidecars are not used."
            ) from error
        return spec

    def _configure_actor_policy(self) -> dict:
        """Load the format-2 EVT actor sidecar, including residual action semantics."""
        metadata_path = Path(self.model_path).with_suffix(".json")
        try:
            with metadata_path.open() as stream:
                spec = json.load(stream)
            task, control = spec["task_config"], spec["control"]
            obs, goal = spec["inputs"]["obs_history"], spec["inputs"]["goal"]
            obs_features = ["joint_pos_minus_default:29", "joint_vel:29", "root_gyro_local:3",
                            "projected_gravity_local:3", "previous_policy_action:29",
                            "reference_root_orientation_relative_to_robot_6d:6"]
            goal_features = ["root_position:3", "root_rotation_6d:6", "joint_pos:29", "joint_vel:29",
                             "root_linear_velocity_local:3", "root_angular_velocity_local:3"]
            if (spec["format_version"] != 2 or spec["model_file"] != Path(self.model_path).name
                    or spec["robot"] != "evt" or task["actor_ref_orientation"] is not True
                    or task["goal_pos"] != "current_ref" or task["goal_rot"] != "current_ref"
                    or task["heading"] != "xaxis" or task["rot_repr"] != "6d"
                    or task["action"] != "res" or task["res_legs"] != "abs"
                    or spec["history_frames"] != self.num_hist_
                    or spec["future_frame_offsets"] != list(range(1, self.goal_frames_ + 1))
                    or obs["shape"][1:] != [self.num_hist_ * 99]
                    or goal["shape"][1:] != [self.goal_frames_ * 73]
                    or obs["frame_order"] != "oldest to newest" or obs["per_frame"] != obs_features
                    or goal["per_frame"] != goal_features
                    or obs["reference_orientation"]["rotation_6d_order"]
                    != ["R00", "R10", "R20", "R01", "R11", "R21"]
                    or not np.isclose(float(spec["control_frequency_hz"]), 50.)):
                raise ValueError("unsupported or mismatched actor interface")
            self.control_dt_ = float(task["dt"])
            self.joint_seq = list(control["joint_names"])
            rows = control["actuators"]
            joints = {joint["joint"]: joint for joint in rows}
            if len(rows) != 29 or len(joints) != 29 or set(joints) != set(self.joint_seq):
                raise ValueError("actor actuators must match all 29 policy joints")
            self.joint_pos_array_seq = np.asarray(control["default_joint_positions_rad"], dtype=np.float32)
            self.action_scale = np.asarray(control["action_scale_rad"], dtype=np.float32)
            self.stiffness_array_seq = np.asarray([joints[n]["stiffness"] for n in self.joint_seq], dtype=np.float32)
            self.damping_array_seq = np.asarray([joints[n]["damping"] for n in self.joint_seq], dtype=np.float32)
            self.action_gain = np.asarray(control["policy_action_gain"], dtype=np.float32)
            self.reference_mask = np.asarray(control["reference_mask"], dtype=np.float32)
            legs = np.array([any(group in n for group in ("hip", "knee", "ankle")) for n in self.joint_seq])
            expected_gain = np.where(legs, 1., float(task["res_scale"]))
            if (not np.array_equal(control["leg_mask"], legs)
                    or not np.array_equal(self.reference_mask, (~legs).astype(np.float32))
                    or self.action_gain.shape != (29,)
                    or not np.allclose(self.action_gain, expected_gain)):
                raise ValueError("actor residual masks/gains disagree with task_config")
        except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Invalid SuperMimic actor metadata in {metadata_path}: {error}") from error
        return spec

    def _init_supermimic_session(self, model_path: str) -> None:
        """Validate both ONNX inputs and warm up the session."""
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.enable_mem_pattern = False
        options.enable_mem_reuse = True
        self.ort_session_ = ort.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])
        inputs = {value.name: value for value in self.ort_session_.get_inputs()}
        self._causal_export = set(inputs) == {"history", "goal_history"}
        if self._causal_export:
            self._obs_input_name, self._goal_input_name, self._action_output_name = (
                "history", "goal_history", "actions")
            self._actor_export = False
            obs_shape, goal_shape = inputs["history"].shape, inputs["goal_history"].shape
            if (len(obs_shape) != 3 or len(goal_shape) != 3
                    or obs_shape[0] != 1 or goal_shape[0] != 1
                    or type(obs_shape[1]) is not int or obs_shape[1] < 1 or obs_shape[2] != 93
                    or type(goal_shape[1]) is not int or goal_shape[1] < 1 or goal_shape[2] != 64
                    or any(v.type != "tensor(float)" for v in inputs.values())):
                raise ValueError(f"Unexpected causal input shapes/dtypes: {obs_shape}, {goal_shape}")
            outputs = self.ort_session_.get_outputs()
            if (len(outputs) != 1 or outputs[0].name != "actions" or outputs[0].shape != [1, 29]
                    or outputs[0].type != "tensor(float)"):
                raise ValueError("Unexpected causal actions output")
            self.num_hist_, self.obs_size_, self.action_num_ = obs_shape[1], 93, 29
            self.goal_frames_ = goal_shape[1]
            self._obs_input_shape = tuple(obs_shape)
            self.ort_session_.run(["actions"], {
                "history": np.zeros(obs_shape, dtype=np.float32),
                "goal_history": np.zeros(goal_shape, dtype=np.float32),
            })
            return
        self._action_output_name = "action"
        self._obs_input_name = "observation_history" if "observation_history" in inputs else "obs_history"
        self._actor_export = set(inputs) == {"obs_history", "goal"}
        self._goal_input_name = "goal" if self._actor_export else "future_goal"
        if set(inputs) != {self._obs_input_name, self._goal_input_name}:
            raise ValueError(f"Unexpected SuperMimic ONNX inputs: {list(inputs)}")
        obs_shape, goal_shape = inputs[self._obs_input_name].shape, inputs[self._goal_input_name].shape
        if self._actor_export:
            valid_obs = (len(obs_shape) == 2 and isinstance(obs_shape[1], int)
                         and obs_shape[1] >= 99 and obs_shape[1] % 99 == 0)
        else:
            valid_obs = (len(obs_shape) == 3 and isinstance(obs_shape[1], int)
                         and obs_shape[1] >= 1 and obs_shape[2] == 99)
        if (not valid_obs or len(goal_shape) != 2 or not isinstance(goal_shape[1], int)
                or goal_shape[1] < 73 or goal_shape[1] % 73
                or any(value.type != "tensor(float)" for value in inputs.values())
                or any(isinstance(shape[0], int) and shape[0] != 1 for shape in (obs_shape, goal_shape))):
            raise ValueError(f"Unexpected SuperMimic input shapes/dtypes: {obs_shape}, {goal_shape}")
        self.goal_frames_ = goal_shape[1] // 73
        outputs = self.ort_session_.get_outputs()
        if (len(outputs) != 1 or outputs[0].name != "action" or len(outputs[0].shape) != 2
                or outputs[0].shape[1] != 29 or outputs[0].type != "tensor(float)"):
            raise ValueError("Unexpected SuperMimic ONNX action output")
        self.num_hist_ = obs_shape[1] // 99 if self._actor_export else obs_shape[1]
        self.obs_size_, self.action_num_ = 99, outputs[0].shape[1]
        self._obs_input_shape = (1, self.num_hist_ * 99) if self._actor_export else (1, self.num_hist_, 99)
        self.ort_session_.run(["action"], {
            self._obs_input_name: np.zeros(self._obs_input_shape, dtype=np.float32),
            self._goal_input_name: np.zeros((1, self.goal_frames_ * 73), dtype=np.float32),
        })
        print(f"[FSMStateSUPERMIMIC] ONNX model loaded: {model_path}")

    @staticmethod
    def _load_sensor_rotation(frame: str) -> np.ndarray:
        if frame == "pelvis":
            return np.eye(3, dtype=np.float32)
        if frame != "imu_waist_link":
            raise ValueError(f"Unsupported IMU frame: {frame}")
        urdf_path = os.path.join(os.path.dirname(__file__), "..", "..", "config", "evt2_29.urdf")
        joint = next(j for j in ET.parse(urdf_path).getroot().findall("joint")
                     if j.get("name") == "imu_waist_joint")
        rpy = [float(value) for value in joint.find("origin").get("rpy").split()]
        return Rotation.from_euler("xyz", rpy).as_matrix().astype(np.float32)

    def _pelvis_rotation_and_gyro(self) -> tuple[np.ndarray, np.ndarray]:
        sensor_rotation = matrix_from_quat(self.robot_data_.get_robot_quat()).astype(np.float32)
        pelvis_rotation = sensor_rotation @ self._sensor_in_pelvis.T
        pelvis_gyro = self._sensor_in_pelvis @ self.robot_data_.get_angular_velocity()
        return pelvis_rotation, pelvis_gyro.astype(np.float32)

    def _align_reference_heading(self, reference_rotation: np.ndarray) -> None:
        pelvis_rotation, _ = self._pelvis_rotation_and_gyro()
        self._reference_alignment = (_yaw_matrix(pelvis_rotation) @ _yaw_matrix(reference_rotation).T
                                     if self._align_heading else np.eye(3, dtype=np.float32))

    def on_enter(self) -> None:
        self._close_recording()
        super().on_enter()
        self.goal_history_.fill(0.0)
        self.future_goal_.fill(0.0)
        self._frame = self._start_frame
        self._policy_ticks_remaining = 0
        self._reference_alignment = np.eye(3, dtype=np.float32)
        self._warm_start_count = 0
        self._warm_start_pose = self.robot_data_.get_joint_pos()[self.lab2mj].copy()
        if not np.isfinite(self._warm_start_pose).all():
            raise ValueError("Nonfinite joint state on SuperMimic entry")
        self._last_joint_target = self._warm_start_pose.copy()
        self._startup_reference = None
        if self._gmr is not None:
            self._gmr.clear()
            self._first_gmr_policy_stamp = self._last_gmr_policy_stamp = None
            self._last_missing_warn = -np.inf
            # The FSM may publish a command on the entry tick before run() is called.
            self._write_joint_targets(self._warm_start_pose)
        else:
            self._startup_reference = self.motion_.frame(self._start_frame)
            if self._warm_start_steps == 0:
                self._align_reference_heading(self._startup_reference["rot"])
        self._start_recording()

    def _collect_gmr_reference(self) -> None:
        now = time.monotonic()
        self._gmr.collect(now)
        if self._startup_reference is None and self._gmr.latest is not None:
            # Pin the entry blend endpoint even if new frames arrive during warm start.
            self._startup_reference = self._gmr.latest
            if self._warm_start_steps == 0:
                self._align_reference_heading(self._startup_reference["rot"])
        if (self._warn_on_missing_ref and self._gmr.stalled(now)
                and now - self._last_missing_warn >= self._warn_throttle_sec):
            self._last_missing_warn = now
            message = ("waiting for a fresh GMR reference; holding entry targets" if self._startup_reference is None
                       else "GMR stalled; tracking the frozen reference")
            _logger.warning("[SUPERMIMIC] %s", message)

    def run(self, flag: ControlFlag) -> None:
        if self._gmr is not None:
            self._collect_gmr_reference()
        if self._startup_reference is None:
            self._write_joint_targets(self._last_joint_target)
        elif self._warm_start_count < self._warm_start_steps:
            self._warm_start_count += 1
            blend = self._warm_start_count / self._warm_start_steps
            target = (1.0 - blend) * self._warm_start_pose + blend * self._startup_reference["q"]
            self._write_joint_targets(target)
            if self._warm_start_count == self._warm_start_steps:
                self._align_reference_heading(self._startup_reference["rot"])
        elif self._policy_ticks_remaining:
            self._policy_ticks_remaining -= 1
            self._write_joint_targets(self._last_joint_target)
        else:
            if self._gmr is None:
                reference = self.motion_.frame(self._frame)
                future = None
                reference_time = self._frame * self.control_dt_
            else:
                stamp, reference, future = self._gmr.sample()
                if self._first_gmr_policy_stamp is None:
                    self._first_gmr_policy_stamp = stamp
                elif stamp != self._last_gmr_policy_stamp:
                    self._frame += 1
                self._last_gmr_policy_stamp = stamp
                reference_time = stamp - self._first_gmr_policy_stamp

            self.compute_observation(flag, reference, future)
            self.compute_actions()
            self._apply_action_to_robot(future)
            self._record_frame(reference, reference_time)
            self._policy_ticks_remaining = self.decimation_ - 1
            if self._gmr is None:
                # Like SUPERMIMIC_WBC: hold the reference, not the previous motor target.
                self._frame = min(self._frame + 1, self.motion_.length - 1)
        self._apply_pd_gains()
        self._apply_fixed_joints()

    def compute_observation(self, flag: ControlFlag, reference=None, future=None) -> None:
        if reference is None:
            if self._gmr is None:
                reference = self.motion_.frame(self._frame)
            else:
                _, reference, future = self._gmr.sample()
                if reference is None:
                    raise RuntimeError("Cannot build a SuperMimic observation without a GMR reference")
        pelvis_rotation, gyro = self._pelvis_rotation_and_gyro()
        q = self.robot_data_.get_joint_pos()[self.lab2mj]
        qd = self.robot_data_.get_joint_vel()[self.lab2mj]
        gravity = -pelvis_rotation[2, :]
        reference_rotation = self._reference_alignment @ reference["rot"]
        relative_rotation = pelvis_rotation.T @ reference_rotation
        if self._causal_export:
            proprio = np.concatenate((gravity, gyro, q - self.default_angles_lab,
                                      qd, self.last_actions_)).astype(np.float32)
            # Cache this observation's reference and robot orientation together.
            # Rebuilding older rotations using today's robot pose changes the input.
            goal = np.concatenate((reference["q"], reference["qd"], _rotation_6d(relative_rotation))).astype(np.float32)
            if not np.isfinite(proprio).all() or not np.isfinite(goal).all():
                raise ValueError("Nonfinite SuperMimic causal observation")
            if self.is_first_obs_:
                self.goal_history_[:] = goal
            else:
                self.goal_history_[:, :-1] = self.goal_history_[:, 1:].copy()
                self.goal_history_[:, -1] = goal
            self._update_proprio_history(proprio)
            return
        proprio = np.concatenate((q - self.default_angles_lab, qd, gyro, gravity,
                                  self.last_actions_, _rotation_6d(relative_rotation,
                                                                column_major=self._actor_export))).astype(np.float32)
        if not np.isfinite(proprio).all():
            raise ValueError("Nonfinite SuperMimic observation")
        self._update_proprio_history(proprio)
        self.future_goal_ = (self.motion_.goal(self._frame) if future is None
                             else encode_current_ref_goal(reference, future))

    def compute_actions(self) -> None:
        action, = self.ort_session_.run([self._action_output_name], {
            self._obs_input_name: self.observations_.reshape(self._obs_input_shape),
            self._goal_input_name: (self.goal_history_ if self._causal_export else
                                    self.future_goal_.reshape(1, -1)),
        })
        action = action[0]
        if action.shape != (self.action_num_,) or not np.isfinite(action).all():
            raise ValueError("Invalid SuperMimic action")
        self.actions_[:] = action

    def _write_joint_targets(self, target: np.ndarray) -> None:
        target = np.asarray(target, dtype=np.float32)
        if target.shape != (29,) or not np.isfinite(target).all():
            raise ValueError("Invalid SuperMimic joint target")
        self._last_joint_target = target.copy()
        base = self.robot_data_.q_d_.shape[0] - self.motor_num_
        indices = base + self.lab2mj
        self.robot_data_.q_d_[indices] = target
        self.robot_data_.q_dot_d_[indices] = 0.0
        self.robot_data_.tau_d_[indices] = 0.0

    def _apply_action_to_robot(self, future=None) -> None:
        target = self.action_offset + self.action_scale_lab * self.action_gain * self.actions_
        if self._actor_export:
            if self._gmr is None:
                next_q = self.motion_.q[min(self._frame + 1, self.motion_.length - 1)]
            else:
                if future is None:
                    _, _, future = self._gmr.sample()
                if future is None:
                    raise RuntimeError("Cannot apply a SuperMimic residual without a GMR future frame")
                next_q = future["q"][0]
            target += self.reference_mask * (next_q - self.default_angles_lab)
        self._write_joint_targets(target)
        self.last_actions_[:] = self.actions_

    def _apply_pd_gains(self) -> None:
        self.robot_data_.joint_kp_p_[:len(self.joint_xml)] = self.stiffness_array
        self.robot_data_.joint_kd_p_[:len(self.joint_xml)] = self.damping_array
