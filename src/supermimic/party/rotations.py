"""Batched rotation utilities (quaternions are wxyz, matrices act on column vectors).

3x3 products are written elementwise (multiply + sum), so ``torch.compile`` fuses
them and they are not rounded to TF32.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def mm3(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
  """``a @ b`` for (..., 3, 3) matrices (broadcasting)."""
  return (a.unsqueeze(-1) * b.unsqueeze(-3)).sum(-2)


def mv3(a: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
  """``a @ v`` for (..., 3, 3) matrices and (..., 3) vectors (broadcasting)."""
  return (a * v.unsqueeze(-2)).sum(-1)


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
  q = F.normalize(q, dim=-1)
  w, x, y, z = q.unbind(-1)
  return torch.stack(
    (
      1 - 2 * (y * y + z * z),
      2 * (x * y - w * z),
      2 * (x * z + w * y),
      2 * (x * y + w * z),
      1 - 2 * (x * x + z * z),
      2 * (y * z - w * x),
      2 * (x * z - w * y),
      2 * (y * z + w * x),
      1 - 2 * (x * x + y * y),
    ),
    dim=-1,
  ).reshape(q.shape[:-1] + (3, 3))


def mat_to_quat(m: torch.Tensor) -> torch.Tensor:
  """Robust matrix -> quaternion (wxyz, w >= 0)."""
  m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
  m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
  m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
  qw = torch.sqrt(torch.clamp(1 + m00 + m11 + m22, min=1e-10)) / 2
  qx = torch.sqrt(torch.clamp(1 + m00 - m11 - m22, min=1e-10)) / 2
  qy = torch.sqrt(torch.clamp(1 - m00 + m11 - m22, min=1e-10)) / 2
  qz = torch.sqrt(torch.clamp(1 - m00 - m11 + m22, min=1e-10)) / 2
  cands = torch.stack(
    (
      torch.stack(
        (qw, (m21 - m12) / (4 * qw), (m02 - m20) / (4 * qw), (m10 - m01) / (4 * qw)),
        -1,
      ),
      torch.stack(
        ((m21 - m12) / (4 * qx), qx, (m01 + m10) / (4 * qx), (m02 + m20) / (4 * qx)),
        -1,
      ),
      torch.stack(
        ((m02 - m20) / (4 * qy), (m01 + m10) / (4 * qy), qy, (m12 + m21) / (4 * qy)),
        -1,
      ),
      torch.stack(
        ((m10 - m01) / (4 * qz), (m02 + m20) / (4 * qz), (m12 + m21) / (4 * qz), qz),
        -1,
      ),
    ),
    dim=-2,
  )
  idx = torch.stack((qw, qx, qy, qz), -1).argmax(-1)
  q = torch.gather(cands, -2, idx[..., None, None].expand(idx.shape + (1, 4)))
  q = F.normalize(q.squeeze(-2), dim=-1)
  return q * torch.where(q[..., :1] < 0, -1.0, 1.0)


def axis_angle_to_mat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
  """Rodrigues for a fixed unit axis (..., 3) and angle (...)."""
  x, y, z = axis.unbind(-1)
  c, s = torch.cos(angle), torch.sin(angle)
  k = 1 - c
  return torch.stack(
    (
      c + x * x * k,
      x * y * k - z * s,
      x * z * k + y * s,
      y * x * k + z * s,
      c + y * y * k,
      y * z * k - x * s,
      z * x * k - y * s,
      z * y * k + x * s,
      c + z * z * k,
    ),
    dim=-1,
  ).reshape(angle.shape + (3, 3))


def skew(v: torch.Tensor) -> torch.Tensor:
  x, y, z = v.unbind(-1)
  o = torch.zeros_like(x)
  return torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).reshape(v.shape[:-1] + (3, 3))


def so3_exp(v: torch.Tensor) -> torch.Tensor:
  """Rotation vector (..., 3) -> matrix, smooth at zero."""
  theta2 = (v * v).sum(-1, keepdim=True)
  theta = torch.sqrt(theta2 + 1e-12)
  small = theta2 < 1e-8
  a = torch.where(small, 1 - theta2 / 6, torch.sin(theta) / theta)
  b = torch.where(small, 0.5 - theta2 / 24, (1 - torch.cos(theta)) / (theta2 + 1e-12))
  k = skew(v)
  eye = torch.eye(3, device=v.device, dtype=v.dtype).expand(k.shape)
  return eye + a[..., None] * k + b[..., None] * mm3(k, k)


def quat_to_rotvec(q: torch.Tensor) -> torch.Tensor:
  q = q * torch.where(q[..., :1] < 0, -1.0, 1.0)
  v = q[..., 1:]
  sin_half = torch.linalg.norm(v, dim=-1, keepdim=True)
  half = torch.atan2(sin_half, q[..., :1])
  scale = torch.where(
    sin_half < 1e-6,
    2.0 / torch.clamp(q[..., :1], min=1e-6),
    2 * half / (sin_half + 1e-12),
  )
  return v * scale


def so3_log(r: torch.Tensor) -> torch.Tensor:
  """Matrix -> rotation vector via the quaternion (stable near 0 and pi)."""
  return quat_to_rotvec(mat_to_quat(r))


def rot_angle_sq(ra: torch.Tensor, rb: torch.Tensor) -> torch.Tensor:
  """Squared geodesic angle between rotations (acos of the clamped trace)."""
  tr = (ra * rb).sum((-1, -2))  # trace(ra^T rb)
  cos = torch.clamp((tr - 1) / 2, -1 + 1e-6, 1 - 1e-6)
  return torch.acos(cos) ** 2


def yaw_mat(r: torch.Tensor) -> torch.Tensor:
  """Heading (yaw-only) rotation of ``r``, from its projected x axis."""
  fx, fy = r[..., 0, 0], r[..., 1, 0]
  n = torch.sqrt(fx * fx + fy * fy + 1e-9)
  c, s = fx / n, fy / n
  o, one = torch.zeros_like(c), torch.ones_like(c)
  return torch.stack((c, -s, o, s, c, o, o, o, one), -1).reshape(r.shape[:-2] + (3, 3))


def mat_to_6d(r: torch.Tensor) -> torch.Tensor:
  """First two columns, row-major: ``[R00, R01, R10, R11, R20, R21]``."""
  return r[..., :, :2].reshape(r.shape[:-2] + (6,))


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
  aw, ax, ay, az = a.unbind(-1)
  bw, bx, by, bz = b.unbind(-1)
  return torch.stack(
    (
      aw * bw - ax * bx - ay * by - az * bz,
      aw * bx + ax * bw + ay * bz - az * by,
      aw * by - ax * bz + ay * bw + az * bx,
      aw * bz + ax * by - ay * bx + az * bw,
    ),
    -1,
  )
