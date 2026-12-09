"""Differentiable forward kinematics of the robot in torch, built from its model.

The same FK gives the tracked bodies of the reference motion, of simulator states
and of world-model predictions, so the analytic reward matches the reward the
simulator transitions are labeled with.
"""

from __future__ import annotations

from collections.abc import Sequence

import mujoco
import numpy as np
import torch

from supermimic.party.rotations import axis_angle_to_mat, mm3, mv3, quat_to_mat


class Kinematics:
  """FK of a floating-base robot; ``model`` is the robot alone (no name prefix)."""

  def __init__(
    self,
    model: mujoco.MjModel,
    joint_names: Sequence[str],
    tracked_bodies: Sequence[str],
    device: str,
  ):
    self.device = device
    self.joint_names = tuple(joint_names)
    self.tracked_bodies = tuple(tracked_bodies)
    joint_index = {n: i for i, n in enumerate(joint_names)}
    # Moving bodies in tree order (MuJoCo orders parents before children).
    bodies, parent, joint_idx, axes, off_p, off_q = [], [], [], [], [], []
    local = {}
    for b in range(1, model.nbody):
      if model.body_jntnum[b] == 0:
        continue  # Fixed links carry no tracked body.
      jid = model.body_jntadr[b]
      local[b] = len(bodies)
      bodies.append(model.body(b).name)
      if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
        parent.append(-1)
        joint_idx.append(-1)
      else:
        pb = int(model.body_parentid[b])
        if pb not in local:
          raise RuntimeError(f"fixed parent for {bodies[-1]}")
        parent.append(local[pb])
        joint_idx.append(joint_index[model.joint(jid).name])
      axes.append(model.jnt_axis[jid].copy())
      off_p.append(model.body_pos[b].copy())
      off_q.append(model.body_quat[b].copy())
    self.body_names = bodies
    self.parent = parent
    self.joint_idx = joint_idx

    def tensor(x):
      return torch.tensor(np.array(x), dtype=torch.float32, device=device)

    self.axes = tensor(axes)
    self.off_p = tensor(off_p)
    self.off_R = quat_to_mat(tensor(off_q))
    self.tracked_idx = [bodies.index(n) for n in tracked_bodies]
    self.num_bodies = len(bodies)
    lo, hi = np.zeros(len(joint_names)), np.zeros(len(joint_names))
    for j in range(model.njnt):
      name = model.joint(j).name
      if name in joint_index:
        lo[joint_index[name]], hi[joint_index[name]] = model.jnt_range[j]
    self.q_lo, self.q_hi = tensor(lo), tensor(hi)

  def forward(self, p, R, v, w, q, qd):
    """World positions, rotations, link-origin linear and angular velocities of
    the tracked bodies, for the root state ``(p, R, v, w)`` and joints ``(q, qd)``."""
    n = self.num_bodies
    P, Rs, V, W = [None] * n, [None] * n, [None] * n, [None] * n
    for i in range(n):
      par = self.parent[i]
      if par < 0:
        P[i], Rs[i], V[i], W[i] = p, R, v, w
        continue
      j = self.joint_idx[i]
      Rp = Rs[par]
      pi = P[par] + mv3(Rp, self.off_p[i])
      R_off = mm3(Rp, self.off_R[i])
      Rs[i] = mm3(R_off, axis_angle_to_mat(self.axes[i], q[..., j]))
      W[i] = W[par] + mv3(R_off, self.axes[i]) * qd[..., j : j + 1]
      V[i] = V[par] + torch.cross(W[par], pi - P[par], dim=-1)
      P[i] = pi
    idx = self.tracked_idx
    return (
      torch.stack([P[i] for i in idx], -2),
      torch.stack([Rs[i] for i in idx], -3),
      torch.stack([V[i] for i in idx], -2),
      torch.stack([W[i] for i in idx], -2),
    )

  def pose(self, R, q, tracked: Sequence[int]):
    """Positions relative to the root and rotations of the bodies ``tracked``
    (indices into the tracked bodies) for the root rotation ``R`` and joints ``q``."""
    need: set[int] = set()
    for t in tracked:
      i = self.tracked_idx[t]
      while i >= 0 and i not in need:
        need.add(i)
        i = self.parent[i]
    P, Rs = {}, {}
    for i in sorted(need):
      par = self.parent[i]
      if par < 0:
        P[i], Rs[i] = torch.zeros_like(R[..., 0]), R
        continue
      R_off = mm3(Rs[par], self.off_R[i])
      P[i] = P[par] + mv3(Rs[par], self.off_p[i])
      Rs[i] = mm3(R_off, axis_angle_to_mat(self.axes[i], q[..., self.joint_idx[i]]))
    idx = [self.tracked_idx[t] for t in tracked]
    return torch.stack([P[i] for i in idx], -2), torch.stack([Rs[i] for i in idx], -3)
