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
from supermimic.party.motion import CONTROL_DT, GOAL_Q_OFFSET, GOAL_ROOT_DIM
from supermimic.party.networks import Policy
from supermimic.party.rotations import (
  mat_to_6d,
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


class PartyDeploy(nn.Module):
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
  pi = Policy(
    obs_dim(J),
    K * (GOAL_ROOT_DIM + 2 * J),
    J,
    GOAL_Q_OFFSET,
    ckpt["default_joint_pos"],
    ckpt["action_scale"],
    hist=learner["hist"],
    enc_hidden=learner["enc_hidden"],
    dec_hidden=learner["dec_hidden"],
  )
  pi.load_state_dict(ckpt["pi"])
  return pi.eval()


def build_deploy(ckpt: dict) -> PartyDeploy:
  model = robot_model(ckpt.get("robot_control"))
  kin = Kinematics(model, ckpt["joint_names"], ckpt["body_names"], "cpu")
  kp = [
    ckpt["body_names"].index(n) for n in (ckpt["body_names"][0], *ckpt["keypoints"])
  ]
  K = ckpt["runner_cfg"]["learner"]["goal_frames"]
  pi = copy.deepcopy(build_policy(ckpt)).cpu()
  return PartyDeploy(pi, kin, kp, ckpt["default_joint_pos"], K).eval()


def sample_inputs(dep: PartyDeploy, seed: int = 0) -> tuple[torch.Tensor, ...]:
  """A plausible input set: small proprio, random attitudes, a smooth reference."""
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
  return (
    0.3 * torch.randn(H * dep.P, generator=g),
    torch.cat((robot_q, root[0, 3:].expand(H, 4)), -1).reshape(-1),
    jp.reshape(-1),
    root.reshape(-1),
  )


def deploy_yaml(ckpt: dict, model_file: str, model: mujoco.MjModel) -> dict:
  """Deploy configuration in the layout of PartyMimic's ``deploy_yaml``; gains,
  action scales and default pose are the ones this run trained with."""
  joints = list(ckpt["joint_names"])
  control = ckpt.get("robot_control") or {}
  K = ckpt["runner_cfg"]["learner"]["goal_frames"]
  H = ckpt["runner_cfg"]["learner"]["hist"]
  root = ckpt["body_names"][0]
  steps = list(range(-1, K + 1))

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
      input_names=INPUT_NAMES,
      output_names=["action"],
      opset_version=17,
      dynamo=False,
    )
  check = {n: x.numpy() for n, x in zip(INPUT_NAMES, inputs, strict=True)}
  np.savez(onnx_path.with_suffix(".check.npz"), **check, action=action.numpy())
  model = robot_model(ckpt.get("robot_control"))
  onnx_path.with_suffix(".yaml").write_text(
    yaml.safe_dump(deploy_yaml(ckpt, onnx_path.name, model), sort_keys=False)
  )
  J, H, K = dep.J, dep.H, dep.K
  contract = {
    "format": "partymimic_deploy_joint_kp",
    "task_id": ckpt.get("task_id"),
    "iteration": ckpt.get("iteration"),
    "inputs": {
      "proprio": [H * dep.P],
      "root_quat_hist": [H * 8],
      "ref_joint_pos": [(K + 2) * J],
      "ref_root": [(K + 2) * 7],
    },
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
    "reference_frames": "f .. f+K+1, clamped to the clip's last frame",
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
