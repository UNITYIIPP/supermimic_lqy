"""Left-right (sagittal-plane) mirror of states, actions and sim context, for
world-model data augmentation.

The mirror is the reflection ``M = diag(1, -1, 1)`` of the world y axis:
positions and linear velocities map to ``M x``, rotations to ``M R M``, angular
velocities (pseudo-vectors) to ``-M w``, and joints to their left / right partner
with the sign their mirrored axis has against the partner's axis.
"""

from __future__ import annotations

from collections.abc import Sequence

import mujoco
import numpy as np
import torch


def partner(name: str) -> str:
  """The other side's joint (``_l_`` <-> ``_r_``); central joints map to themselves."""
  return name.replace("_l_", "_SIDE_").replace("_r_", "_l_").replace("_SIDE_", "_r_")


def mirror_signs(
  model: mujoco.MjModel, joint_names: Sequence[str], tol: float = 0.003
) -> list[float]:
  """Sign of each joint under the mirror, from the joint axes in the zero pose."""
  data = mujoco.MjData(model)
  mujoco.mj_kinematics(model, data)
  m = np.diag([1.0, -1.0, 1.0])
  signs = []
  for name in joint_names:
    a = m @ data.xaxis[model.joint(name).id]
    b = data.xaxis[model.joint(partner(name)).id]
    # A mirrored rotation axis is a pseudo-vector: equal axes flip the sign.
    if np.linalg.norm(b + a) < tol:
      signs.append(1.0)
    elif np.linalg.norm(b - a) < tol:
      signs.append(-1.0)
    else:
      raise ValueError(f"joint axes are not mirror partners: {name}")
  return signs


class Mirror:
  def __init__(
    self,
    model: mujoco.MjModel,
    joint_names: Sequence[str],
    xi_slices: dict[str, slice],
    device: str,
  ):
    names = list(joint_names)
    self.perm = torch.tensor([names.index(partner(n)) for n in names], device=device)
    self.sign = torch.tensor(mirror_signs(model, names), device=device)
    self.M = torch.diag(torch.tensor([1.0, -1.0, 1.0], device=device))
    unknown = set(xi_slices) - {"friction", "joint_offset", "com", "payload"}
    if unknown:
      raise ValueError(f"mirror of sim-context entries {unknown} is not defined")
    self.xi_slices = xi_slices

  def joints(self, x: torch.Tensor) -> torch.Tensor:
    return x[..., self.perm] * self.sign

  def state(self, S):
    p, R, v, w, q, qd = S
    M = self.M
    return (p @ M, M @ R @ M, v @ M, -(w @ M), self.joints(q), self.joints(qd))

  def xi(self, xi: torch.Tensor) -> torch.Tensor:
    out = xi.clone()
    sl = self.xi_slices["joint_offset"]
    out[..., sl] = self.joints(xi[..., sl])
    lateral = self.xi_slices["com"].start + 1
    out[..., lateral] = -xi[..., lateral]
    if "payload" in self.xi_slices:
      sl = self.xi_slices["payload"]
      out[..., sl] = xi[..., sl].flip(-1)
    return out
