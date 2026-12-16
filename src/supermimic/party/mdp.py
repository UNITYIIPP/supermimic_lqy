"""Analytic MDP heads shared by the simulator labels and the world-model rollouts:
policy observation, reward, termination and critic features (PartyMimic layout).

The sim context ``xi`` is ``[friction (1), joint offset (J), CoM offset (3)]``
with an optional pair of wrist payloads (kg) appended for the model and critic.
The joint offset is the amount the true joint position exceeds the encoder
reading (mjlab's ``encoder_bias`` with the opposite sign).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from supermimic.party.kinematics import Kinematics
from supermimic.party.motion import CONTROL_DT, KP_ERR_DIM, PartyMotion
from supermimic.party.rotations import (
  mat_to_6d,
  mat_to_quat,
  mm3,
  mv3,
  quat_to_mat,
  rot_angle_sq,
  so3_log,
  yaw_mat,
)

# PartyMimic keeps the base normalization even with the extra wrist reward.
MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5) * CONTROL_DT


def state_dim(num_joints: int) -> int:
  return 3 + 4 + 3 + 3 + 2 * num_joints


def flatten_state(S) -> torch.Tensor:
  p, R, v, w, q, qd = S
  return torch.cat((p, mat_to_quat(R), v, w, q, qd), -1)


def unflatten_state(x: torch.Tensor):
  j = (x.shape[-1] - 13) // 2
  return (
    x[..., 0:3],
    quat_to_mat(x[..., 3:7]),
    x[..., 7:10],
    x[..., 10:13],
    x[..., 13 : 13 + j],
    x[..., 13 + j :],
  )


def invariant_features(S) -> torch.Tensor:
  """Heading- and position-invariant state: height, tilt (6D), body-frame
  velocities, joints."""
  p, R, v, w, q, qd = S
  Rt = R.transpose(-1, -2)
  return torch.cat(
    (
      p[..., 2:3],
      mat_to_6d(mm3(yaw_mat(R).transpose(-1, -2), R)),
      mv3(Rt, v),
      mv3(Rt, w),
      q,
      qd,
    ),
    -1,
  )


def inv_dim(num_joints: int) -> int:
  return 1 + 6 + 3 + 3 + 2 * num_joints


def obs_dim(num_joints: int) -> int:
  """Per history step: q - q0, qd, angular velocity, gravity, previous action,
  reference-relative root rot6d, keypoint-error block."""
  return 3 * num_joints + 3 + 3 + 6 + KP_ERR_DIM


@dataclass
class RewardCfg:
  body_pos_std: float = 0.3
  body_ori_std: float = 0.4
  body_linvel_std: float = 1.0
  body_angvel_std: float = 3.14
  root_pos_std: float = 0.3
  root_ori_std: float = 0.4
  w_wrist: float = 0.0
  wrist_std: float = 0.05
  w_action_rate: float = -0.1
  w_joint_limit: float = -2.0
  soft_limit_factor: float = 0.9
  term_height: float = 0.25
  term_tilt: float = 0.8

  def scaled(
    self, std_scale: float, wrist_kernel: float = 0.0, wrist_std_mult: float = 0.5
  ) -> RewardCfg:
    """Position and orientation kernel widths times ``std_scale``."""
    return RewardCfg(
      body_pos_std=self.body_pos_std * std_scale,
      body_ori_std=self.body_ori_std * std_scale,
      body_linvel_std=self.body_linvel_std,
      body_angvel_std=self.body_angvel_std,
      root_pos_std=self.root_pos_std * std_scale,
      root_ori_std=self.root_ori_std * std_scale,
      w_wrist=wrist_kernel,
      wrist_std=self.body_pos_std * std_scale * wrist_std_mult,
      w_action_rate=self.w_action_rate,
      w_joint_limit=self.w_joint_limit,
      soft_limit_factor=self.soft_limit_factor,
      term_height=self.term_height,
      term_tilt=self.term_tilt,
    )


@dataclass
class NoiseCfg:
  """Uniform observation-noise half-widths."""

  joint_pos: float = 0.01
  joint_vel: float = 0.5
  ang_vel: float = 0.2
  gravity: float = 0.05
  ref_ori: float = 0.05
  kp_pos: float = 0.01
  kp_ori: float = 0.05

  def half_widths(self, num_joints: int) -> torch.Tensor:
    return torch.cat(
      (
        torch.full((num_joints,), self.joint_pos),
        torch.full((num_joints,), self.joint_vel),
        torch.full((3,), self.ang_vel),
        torch.full((3,), self.gravity),
        torch.zeros(num_joints),
        torch.full((6,), self.ref_ori),
        torch.full((12,), self.kp_pos),
        torch.full((15,), self.kp_ori),
      )
    )


class MDP:
  def __init__(
    self,
    kin: Kinematics,
    motion: PartyMotion,
    default_q: torch.Tensor,
    xi_dim: int,
    feet: Sequence[int],
    contact_height: float,
    cfg: RewardCfg | None = None,
    noise: NoiseCfg | None = None,
  ):
    self.kin, self.motion = kin, motion
    self.cfg = cfg = cfg or RewardCfg()
    self.default_q = default_q
    self.num_j = default_q.shape[0]
    mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
    self.soft_lo = mid - half * cfg.soft_limit_factor
    self.soft_hi = mid + half * cfg.soft_limit_factor
    self.obs_dim, self.xi_dim = obs_dim(self.num_j), xi_dim
    self.critic_extra = self.num_j + len(kin.tracked_idx) * 3 + 3 + 6 + xi_dim
    self.obs_noise = (noise or NoiseCfg()).half_widths(self.num_j).to(default_q.device)
    self.feet = list(feet)
    self.wrists = motion.kp[2:4]  # Pelvis, torso, left wrist, right wrist, ankles.
    self.contact_height = contact_height

  # ------------------------------------------------------------------ observation
  def obs(self, S, a_prev, xi, f) -> torch.Tensor:
    """Noise-free policy observation of state ``S`` against reference frame ``f``."""
    p, R, v, w, q, qd = S
    Rt = R.transpose(-1, -2)
    dq0 = xi[..., 1 : 1 + self.num_j]
    rel = mat_to_6d(mm3(Rt, self.motion.root_R(f)))
    return torch.cat(
      (
        q - self.default_q - dq0,
        qd,
        mv3(Rt, w),
        -R[..., 2, :],  # R^T (0, 0, -1)
        a_prev,
        rel,
        self.kp_err(R, q - dq0, f),
      ),
      -1,
    )

  def kp_err(self, R, q, f) -> torch.Tensor:
    """Wrist / ankle position errors (4 x 3), their so3_log orientation errors
    (4 x 3) and the head orientation error (3) of the robot (FK of the joint
    positions ``q`` for the root attitude ``R``) against reference frame ``f``,
    each side relative to its own pelvis heading frame."""
    m, kp = self.motion, self.motion.kp[1:]
    bp, bR = self.kin.pose(mm3(yaw_mat(R).transpose(-1, -2), R), q, kp)
    Ht = yaw_mat(m.root_R(f)).transpose(-1, -2).unsqueeze(-3)
    kp_p, kp_R = m.keypoints(f)
    rp = mv3(Ht, kp_p[..., 1:, :] - m.root_p[f].unsqueeze(-2))
    rR = mm3(Ht, kp_R[..., 1:, :, :])
    e_R = so3_log(mm3(rR.transpose(-1, -2), bR))
    return torch.cat(
      (
        (bp - rp)[..., 1:, :].flatten(-2),
        e_R[..., 1:, :].flatten(-2),
        e_R[..., 0, :],
      ),
      -1,
    )

  def add_noise(self, o: torch.Tensor) -> torch.Tensor:
    return o + (2 * torch.rand_like(o) - 1) * self.obs_noise

  # ------------------------------------------------------------------ reward / termination
  def reward(self, S, f, a, a_prev, w_contact: float = 0.0, terms: bool = False):
    """Per-step reward (times dt) of state ``S`` against reference frame ``f``.

    ``w_contact`` > 0 adds the contact term used in imagination: a smooth
    foot-contact indicator matched to the reference's contact state, plus low
    horizontal foot speed while the reference foot is down."""
    c, m = self.cfg, self.motion
    p, R, v, w, q, qd = S
    bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd)
    rp, rR = m.root_p[f], m.root_R(f)
    mbp, mbR, mbv, mbw = m.bodies(f)
    # Reference bodies re-anchored to the robot's root (xy + yaw).
    dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
    anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
    ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), mbp - rp.unsqueeze(-2))
    ref_bR = mm3(dR.unsqueeze(-3), mbR)
    body_sq = ((ref_bp - bp) ** 2).sum(-1)
    e_pos = body_sq.mean(-1)
    e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
    e_lv = ((mbv - bv) ** 2).sum(-1).mean(-1)
    e_av = ((mbw - bw) ** 2).sum(-1).mean(-1)
    e_rp = ((rp - p) ** 2).sum(-1)
    e_ro = rot_angle_sq(rR, R)
    r_track = (
      torch.exp(-e_pos / c.body_pos_std**2)
      + torch.exp(-e_ori / c.body_ori_std**2)
      + torch.exp(-e_lv / c.body_linvel_std**2)
      + torch.exp(-e_av / c.body_angvel_std**2)
      + 0.5 * torch.exp(-e_rp / c.root_pos_std**2)
      + 0.5 * torch.exp(-e_ro / c.root_ori_std**2)
    )
    if c.w_wrist > 0 or terms:
      wrist_sq = body_sq[..., self.wrists]
      e_wr = wrist_sq.mean(-1)
      r_wr = c.w_wrist * torch.exp(-e_wr / c.wrist_std**2)
      r_track = r_track + r_wr
    r_rate = ((a - a_prev) ** 2).sum(-1)
    r_lim = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
    r = (r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
    if w_contact > 0:
      fz, rz = bp[..., self.feet, 2], mbp[..., self.feet, 2]
      c_sim = torch.sigmoid((self.contact_height - fz) / 0.005)
      rc = m.ref_contact
      c_ref = rc[f].float() if rc is not None else (rz < self.contact_height).float()
      slip = (bv[..., self.feet, :2] ** 2).sum(-1)
      r_contact = (1 - (c_sim - c_ref) ** 2) + c_ref * torch.exp(-slip / 0.3**2)
      r = r + w_contact * r_contact.mean(-1) * CONTROL_DT
    if terms:
      return r, {
        "track": r_track * CONTROL_DT,
        "e_body_pos": e_pos,
        "e_body_ori": e_ori,
        "e_root_pos": e_rp,
        "e_root_ori": e_ro,
        "wrist_sq": wrist_sq,
        "wrist_rew": r_wr * CONTROL_DT,
        "action_rate": r_rate,
        "joint_limit": r_lim,
      }
    return r

  def termination(self, S, f) -> torch.Tensor:
    p, R = S[0], S[1]
    e_z = (self.motion.root_p[f][..., 2] - p[..., 2]).abs()
    e_tilt = (self.motion.root_R(f)[..., 2, 2] - R[..., 2, 2]).abs()
    return (e_z > self.cfg.term_height) | (e_tilt > self.cfg.term_tilt)

  def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04) -> torch.Tensor:
    """Differentiable termination probability for imagined rollouts."""
    p, R = S[0], S[1]
    e_z = (self.motion.root_p[f][..., 2] - p[..., 2]).abs()
    e_tilt = (self.motion.root_R(f)[..., 2, 2] - R[..., 2, 2]).abs()
    alive = (1 - torch.sigmoid((e_z - self.cfg.term_height) / tz)) * (
      1 - torch.sigmoid((e_tilt - self.cfg.term_tilt) / tt)
    )
    return 1 - alive

  def critic_features(self, S, f, xi) -> torch.Tensor:
    """Critic input without the goal: invariant state, joint error, tracked-body
    position errors and root error in the heading frame, relative root rot6d and
    the (normalized) sim context."""
    m = self.motion
    p, R, v, w, q, qd = S
    Ht = yaw_mat(R).transpose(-1, -2)
    rp, rR = m.root_p[f], m.root_R(f)
    bp = self.kin.forward(p, R, v, w, q, qd)[0]
    dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
    anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
    ref_bp = anchor.unsqueeze(-2) + mv3(
      dR.unsqueeze(-3), m.bodies(f)[0] - rp.unsqueeze(-2)
    )
    e_body = mv3(Ht.unsqueeze(-3), ref_bp - bp).flatten(-2)
    e_root = mv3(Ht, rp - p)
    rel = mat_to_6d(mm3(R.transpose(-1, -2), rR))
    return torch.cat((invariant_features(S), m.q[f] - q, e_body, e_root, rel, xi), -1)
