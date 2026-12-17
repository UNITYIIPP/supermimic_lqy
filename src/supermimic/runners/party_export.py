"""ONNX export of a PartyMimic-recipe policy with raw deployment inputs.

The graph rebuilds the policy observation and goal from what a robot has
(PartyMimic's ``export_deploy_onnx`` contract), with ``H`` history steps and
``K`` goal frames:

  proprio         [H * (3 J + 6)]  per step: joint pos - default, joint vel,
                                   root angular velocity (body), projected
                                   gravity, previous action
  root_quat_hist  [H * 8]          per step: robot root quaternion (motion
                                   frame), reference root quaternion (wxyz)
  ref_joint_pos   [(K + 2) * J]    reference joint positions at frames f .. f+K+1
  ref_root        [(K + 2) * 7]    reference root position + wxyz quaternion there
  -> action       [J]              joint target = default + action_scale * action

Reference velocities are central differences at 50 Hz, as in training. Frames
past the clip end repeat its last frame. Normalization is inside the graph.

A policy of the sparse5 interface takes the reference as keypoint poses instead
of ``ref_joint_pos`` / ``ref_root`` (PartyMimic's ``DeploySparse5`` contract):

  ref_kp          [(K + 1) * 6 * 7] world position + wxyz quaternion of pelvis,
                                    head, left wrist, right wrist, left ankle,
                                    right ankle at frames f .. f+K
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn as nn
import yaml

from supermimic.party.kinematics import Kinematics
from supermimic.party.mdp import obs_dim
from supermimic.party.motion import (
  CONTROL_DT,
  GOAL_Q_OFFSET,
  GOAL_ROOT_DIM,
  KP_ERR_DIM,
  SPARSE5_FRAME,
)
from supermimic.party.networks import Policy
from supermimic.party.rotations import (
  mat_to_6d,
  mat_to_quat,
  mm3,
  mv3,
  quat_mul,
  quat_to_mat,
  quat_to_rotvec,
  so3_log,
  yaw_mat,
)
from supermimic.robots.evt import EVT_CFG, EvtRobotCfg, get_spec

INPUT_NAMES = ["proprio", "root_quat_hist", "ref_joint_pos", "ref_root"]
SPARSE5_INPUT_NAMES = ["proprio", "root_quat_hist", "ref_kp"]


def interface_of(ckpt: dict) -> str:
  """Reference interface of a checkpoint (runs before sparse5 have no entry)."""
  return ckpt["runner_cfg"]["learner"].get("interface", "joint")


class PartyDeploy(nn.Module):
  input_names = INPUT_NAMES

  def __init__(
    self, pi: Policy, kin: Kinematics, kp: list[int], q0: list[float], K: int
  ):
    super().__init__()
    self.pi, self.kin, self.kp = pi, kin, kp
    self.H, self.K, self.J = pi.hist, K, pi.act_dim
    self.P = 3 * self.J + 6
    self.register_buffer("conj", torch.tensor([1.0, -1.0, -1.0, -1.0]))
    self.register_buffer("q0", torch.tensor(q0, dtype=torch.float32))

  def kp_err(self, proprio, root_quat_hist, ref_joint_pos, ref_root):
    """Keypoint errors of the newest step against reference frame ``f``; the
    reference keypoints by forward kinematics of its joints."""
    q_ref = ref_joint_pos.view(self.K + 2, self.J)[0]
    q = proprio.view(self.H, self.P)[-1, : self.J] + self.q0
    R = quat_to_mat(root_quat_hist.view(self.H, 8)[-1, :4])
    Rr = quat_to_mat(ref_root.view(self.K + 2, 7)[0, 3:])
    bp, bR = self.kin.pose(mm3(yaw_mat(R).transpose(-1, -2), R), q, self.kp[1:])
    rp, rR = self.kin.pose(mm3(yaw_mat(Rr).transpose(-1, -2), Rr), q_ref, self.kp[1:])
    e_R = so3_log(mm3(rR.transpose(-1, -2), bR))
    return torch.cat(((bp - rp)[1:].flatten(), e_R[1:].flatten(), e_R[0]))

  def obs(self, proprio, root_quat_hist, ref_joint_pos, ref_root):
    qh = root_quat_hist.view(self.H, 8)
    rel = mat_to_6d(
      mm3(quat_to_mat(qh[:, :4]).transpose(-1, -2), quat_to_mat(qh[:, 4:]))
    )
    # The policy reads the keypoint errors of the newest step only.
    err = self.kp_err(proprio, root_quat_hist, ref_joint_pos, ref_root)
    return torch.cat(
      (proprio.view(self.H, self.P), rel, err.expand(self.H, -1)), -1
    ).unsqueeze(0)

  def goal(self, ref_joint_pos, ref_root):
    K = self.K
    jp = ref_joint_pos.view(K + 2, self.J)
    rr = ref_root.view(K + 2, 7)
    p, q = rr[:, :3], rr[:, 3:]
    R = quat_to_mat(q)
    Rf = R[1 : K + 1]
    Rft = Rf.transpose(-1, -2)
    v = (p[2:] - p[:-2]) / (2 * CONTROL_DT)
    w = quat_to_rotvec(quat_mul(q[2:], q[:-2] * self.conj)) / (2 * CONTROL_DT)
    Ht = yaw_mat(R[0]).transpose(-1, -2).unsqueeze(0)
    qd = (jp[2:] - jp[:-2]) / (2 * CONTROL_DT)
    return torch.cat(
      (
        mv3(Ht, p[1 : K + 1] - p[0:1]),
        mat_to_6d(mm3(Ht, Rf)),
        mv3(Rft, v),
        mv3(Rft, w),
        jp[1 : K + 1],
        qd * 0.1,
      ),
      -1,
    ).reshape(1, -1)

  def forward(self, proprio, root_quat_hist, ref_joint_pos, ref_root):
    return self.pi(
      self.obs(proprio, root_quat_hist, ref_joint_pos, ref_root),
      self.goal(ref_joint_pos, ref_root),
    ).reshape(self.J)


class PartyDeploySparse5(nn.Module):
  """sparse5 policy on the keypoint poses ``ref_kp`` of frames ``f .. f+K``."""

  input_names = SPARSE5_INPUT_NAMES

  def __init__(
    self, pi: Policy, kin: Kinematics, kp: list[int], q0: list[float], K: int
  ):
    super().__init__()
    self.pi, self.kin, self.kp = pi, kin, kp
    self.H, self.K, self.J = pi.hist, K, pi.act_dim
    self.P = 3 * self.J + 6
    self.register_buffer("q0", torch.tensor(q0, dtype=torch.float32))
    self.register_buffer("sel", torch.arange(1, K + 1))

  def _kp(self, ref_kp):
    x = ref_kp.view(self.K + 1, len(self.kp), 7)
    return x[..., :3], quat_to_mat(x[..., 3:])

  def goal(self, ref_kp):
    p, R = self._kp(ref_kp)
    Ht = yaw_mat(R[0, 0]).transpose(-1, -2)
    pf = mv3(Ht, p[self.sel] - p[0, 0])  # (K, 6, 3)
    rf = mat_to_6d(mm3(Ht, R[self.sel]))  # (K, 6, 6)
    limbs = torch.cat((pf[:, 2:], rf[:, 2:]), -1).flatten(-2)
    return torch.cat((pf[:, 0], rf[:, 0], rf[:, 1], limbs), -1).reshape(1, -1)

  def kp_err(self, proprio, root_quat_hist, ref_kp):
    """Keypoint errors of the newest step (joint encoders + default pose, root
    attitude) against the reference keypoints of frame ``f``, each side relative
    to its own pelvis heading frame."""
    q = proprio.view(self.H, self.P)[-1, : self.J] + self.q0
    R = quat_to_mat(root_quat_hist.view(self.H, 8)[-1, :4])
    bp, bR = self.kin.pose(mm3(yaw_mat(R).transpose(-1, -2), R), q, self.kp[1:])
    p, Rk = self._kp(ref_kp)
    Ht = yaw_mat(Rk[0, 0]).transpose(-1, -2)
    rp, rR = mv3(Ht, p[0, 1:] - p[0, 0]), mm3(Ht, Rk[0, 1:])
    e_R = so3_log(mm3(rR.transpose(-1, -2), bR))
    return torch.cat(((bp - rp)[1:].flatten(), e_R[1:].flatten(), e_R[0]))

  def obs(self, proprio, root_quat_hist, ref_kp):
    qh = root_quat_hist.view(self.H, 8)
    rel = mat_to_6d(
      mm3(quat_to_mat(qh[:, :4]).transpose(-1, -2), quat_to_mat(qh[:, 4:]))
    )
    err = self.kp_err(proprio, root_quat_hist, ref_kp)
    return torch.cat(
      (proprio.view(self.H, self.P), rel, err.expand(self.H, -1)), -1
    ).unsqueeze(0)

  def forward(self, proprio, root_quat_hist, ref_kp):
    return self.pi(
      self.obs(proprio, root_quat_hist, ref_kp), self.goal(ref_kp)
    ).reshape(self.J)


def robot_model(control: dict | None) -> mujoco.MjModel:
  """The robot alone, from the run's recorded model file when it still exists."""
  cfg = EVT_CFG
  if control and Path(control.get("parameters", {}).get("xml_path", "")).is_file():
    params = control["parameters"]
    cfg = EvtRobotCfg(
      xml_path=Path(params["xml_path"]), mesh_dir=Path(params["mesh_dir"])
    )
  return get_spec(cfg).compile()


def build_policy(ckpt: dict) -> Policy:
  """The deployed (Polyak-averaged) policy of a ``policy.pt`` / ``party.pt``."""
  learner = ckpt["runner_cfg"]["learner"]
  J = len(ckpt["joint_names"])
  K = learner["goal_frames"]
  sparse5 = interface_of(ckpt) == "sparse5"
  pi = Policy(
    obs_dim(J),
    K * (SPARSE5_FRAME if sparse5 else GOAL_ROOT_DIM + 2 * J),
    J,
    None if sparse5 else GOAL_Q_OFFSET,
    ckpt["default_joint_pos"],
    ckpt["action_scale"],
    hist=learner["hist"],
    enc_hidden=learner["enc_hidden"],
    dec_hidden=learner["dec_hidden"],
    kp_hidden=learner["kp_hidden"] if sparse5 and learner["kp_skip"] else None,
    kp_aux=K * J if sparse5 and learner["kp_aux"] > 0 else 0,
    kp_current_q=learner.get("kp_current_q", False),
  )
  pi.load_state_dict(ckpt["pi"])
  return pi.eval()


def build_deploy(ckpt: dict) -> PartyDeploy | PartyDeploySparse5:
  model = robot_model(ckpt.get("robot_control"))
  kin = Kinematics(model, ckpt["joint_names"], ckpt["body_names"], "cpu")
  kp = [
    ckpt["body_names"].index(n) for n in (ckpt["body_names"][0], *ckpt["keypoints"])
  ]
  K = ckpt["runner_cfg"]["learner"]["goal_frames"]
  pi = copy.deepcopy(build_policy(ckpt)).cpu()
  deploy = PartyDeploySparse5 if interface_of(ckpt) == "sparse5" else PartyDeploy
  return deploy(pi, kin, kp, ckpt["default_joint_pos"], K).eval()


def sample_inputs(dep, seed: int = 0) -> tuple[torch.Tensor, ...]:
  """A plausible input set: small proprio, random attitudes, a smooth reference
  (for sparse5 its keypoints by forward kinematics, frames ``f .. f+K``)."""
  g = torch.Generator().manual_seed(seed)
  H, K, J = dep.H, dep.K, dep.J
  t = torch.arange(K + 2, dtype=torch.float32).unsqueeze(-1) * CONTROL_DT
  jp = dep.q0 + 0.2 * torch.sin(2.0 * t + torch.rand(J, generator=g) * 6.28)
  yaw = 0.3 * t
  root = torch.cat(
    (
      0.5 * t,
      0.1 * torch.sin(t),
      0.9 + 0.02 * torch.cos(3 * t),
      torch.cos(yaw / 2),
      torch.zeros_like(t),
      0.05 * torch.sin(t),
      torch.sin(yaw / 2),
    ),
    -1,
  )
  root[:, 3:] = nn.functional.normalize(root[:, 3:], dim=-1)
  robot_q = nn.functional.normalize(
    root[0, 3:] + 0.05 * torch.randn(H, 4, generator=g), dim=-1
  )
  proprio = 0.3 * torch.randn(H * dep.P, generator=g)
  root_quat_hist = torch.cat((robot_q, root[0, 3:].expand(H, 4)), -1).reshape(-1)
  if isinstance(dep, PartyDeploySparse5):
    rel, R = dep.kin.pose(quat_to_mat(root[: K + 1, 3:]), jp[: K + 1], dep.kp)
    ref_kp = torch.cat((root[: K + 1, None, :3] + rel, mat_to_quat(R)), -1)
    return proprio, root_quat_hist, ref_kp.reshape(-1)
  return proprio, root_quat_hist, jp.reshape(-1), root.reshape(-1)


def deploy_yaml(ckpt: dict, model_file: str, model: mujoco.MjModel) -> dict:
  """Deploy configuration in the layout of PartyMimic's ``deploy_yaml``; gains,
  action scales and default pose are the ones this run trained with."""
  joints = list(ckpt["joint_names"])
  control = ckpt.get("robot_control") or {}
  K = ckpt["runner_cfg"]["learner"]["goal_frames"]
  H = ckpt["runner_cfg"]["learner"]["hist"]
  root = ckpt["body_names"][0]
  sparse5 = interface_of(ckpt) == "sparse5"
  # Motion steps are relative to the frame after the current one: frames
  # f .. f+K+1 for the joint interface, f .. f+K for sparse5.
  steps = list(range(-1, K if sparse5 else K + 1))

  def per_joint(values) -> dict:
    return {j: float(v) for j, v in zip(joints, values, strict=True)}

  cfg = {
    "model_path": model_file,
    "joint_names_simulation": joints,
    "body_names_simulation": [model.body(i).name for i in range(1, model.nbody)],
    "policy_joint_names": joints,
    "default_joint_pos": per_joint(ckpt["default_joint_pos"]),
    "action_scale": per_joint(ckpt["action_scale"]),
  }
  if control:
    cfg["joint_kp"] = per_joint(control["joint_stiffness"])
    cfg["joint_kd"] = per_joint(control["joint_damping"])
  cfg["motion"] = {
    "future_steps": steps,
    "joint_names": joints,
    "body_names": [root],
    "root_body_name": root,
    "anchor_body_name": root,
  }
  cfg["observation"] = {
    "proprio": {
      "proprio": {"_target_": "supermimic.proprio_history", "history_steps": H}
    },
    "root_quat_hist": {
      "root_quat_hist": {"_target_": "supermimic.root_quat_history", "history_steps": H}
    },
    "ref_joint_pos": {
      "ref_joint_pos": {"_target_": "supermimic.ref_joint_pos", "future_steps": steps}
    },
    "ref_root": {
      "ref_root": {"_target_": "supermimic.ref_anchor", "future_steps": steps}
    },
  }
  if sparse5:
    kp_names = [root, *ckpt["keypoints"]]
    cfg["motion"]["body_names"] = kp_names
    del cfg["observation"]["ref_joint_pos"], cfg["observation"]["ref_root"]
    cfg["observation"]["ref_kp"] = {
      "ref_kp": {
        "_target_": "supermimic.ref_bodies",
        "future_steps": steps,
        "body_names": kp_names,
      }
    }
    cfg["interface"] = {
      "name": "sparse5",
      "keypoints": dict(
        zip(
          ("pelvis", "head", "left_wrist", "right_wrist", "left_ankle", "right_ankle"),
          kp_names,
          strict=True,
        )
      ),
      "ref_kp": f"[{K + 1} frames f..f+{K}, {len(kp_names)} keypoints, pos xyz (m) "
      "+ quat wxyz], world frame",
      "goal_frames": list(range(1, K + 1)),
      "goal_per_frame": "relative to the frame-f reference pelvis heading frame: "
      "pelvis pos 3 + 6D 6, head 6D 6, then left wrist, right wrist, left ankle, "
      f"right ankle pos 3 + 6D 6 ({SPARSE5_FRAME})",
      "error_block": f"({KP_ERR_DIM}) robot FK (newest joint pos + default, root "
      "quat) vs reference frame f, each relative to its own pelvis heading frame: "
      "wrist / ankle pos error 4 x 3, so3_log ori error 4 x 3, head so3_log ori "
      "error 3; decoder only, newest step",
      "action": "joint target = default + action_scale * action",
    }
  return cfg


def export_party_policy(ckpt: dict, path: Path, name: str = "policy") -> list[Path]:
  """Write ``<name>.onnx``, its deploy ``.yaml``, a ``.json`` contract with the
  control snapshot, and ``.check.npz`` (one input set and the expected action)."""
  path.mkdir(parents=True, exist_ok=True)
  dep = build_deploy(ckpt)
  inputs = sample_inputs(dep)
  onnx_path = path / f"{name}.onnx"
  with torch.no_grad():
    action = dep(*inputs)
    torch.onnx.export(
      dep,
      inputs,
      str(onnx_path),
      input_names=dep.input_names,
      output_names=["action"],
      opset_version=17,
      dynamo=False,
    )
  check = {n: x.numpy() for n, x in zip(dep.input_names, inputs, strict=True)}
  np.savez(onnx_path.with_suffix(".check.npz"), **check, action=action.numpy())
  model = robot_model(ckpt.get("robot_control"))
  onnx_path.with_suffix(".yaml").write_text(
    yaml.safe_dump(deploy_yaml(ckpt, onnx_path.name, model), sort_keys=False)
  )
  J, H, K = dep.J, dep.H, dep.K
  sparse5 = isinstance(dep, PartyDeploySparse5)
  contract = {
    "format": "partymimic_deploy_sparse5" if sparse5 else "partymimic_deploy_joint_kp",
    "task_id": ckpt.get("task_id"),
    "iteration": ckpt.get("iteration"),
    "inputs": {n: list(x.shape) for n, x in zip(dep.input_names, inputs, strict=True)},
    "outputs": {"action": [J]},
    "history_steps": H,
    "goal_frames": K,
    "proprio_terms": {
      "joint_pos_minus_default": J,
      "joint_vel": J,
      "base_ang_vel": 3,
      "projected_gravity": 3,
      "previous_action": J,
    },
    "history_layout": "oldest to newest",
    "root_quat_hist_layout": "per step: robot root wxyz, reference root wxyz",
    "reference_frames": (
      "ref_kp: f .. f+K, keypoints in the order of `keypoints` after the root body, "
      "world position + wxyz quaternion; clamped to the clip's last frame"
      if sparse5
      else "f .. f+K+1, clamped to the clip's last frame"
    ),
    "normalization": "included in the graph; supply unnormalized inputs",
    "action_mapping": "joint_target = default_joint_pos + action_scale * action",
    "joint_names": list(ckpt["joint_names"]),
    "keypoints": list(ckpt["keypoints"]),
    "robot_control": ckpt.get("robot_control"),
  }
  onnx_path.with_suffix(".json").write_text(json.dumps(contract, indent=2) + "\n")
  return [
    onnx_path,
    onnx_path.with_suffix(".yaml"),
    onnx_path.with_suffix(".json"),
    onnx_path.with_suffix(".check.npz"),
  ]
