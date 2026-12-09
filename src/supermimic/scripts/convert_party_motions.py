"""Convert a packed EVT motion archive to an mjlab packed motion directory with
PartyMimic's reference: clips resampled to 50 Hz and velocities by central
differences (not the archive's own velocities).

  python -m supermimic.scripts.convert_party_motions \
    --archive /path/to/motions.npz --output-dir data/party/motions

The archive is ``qpos`` (xyz, wxyz, joints) or ``compact_v1`` (``root_pos`` +
``rest``) with ``starts`` / ``lengths`` / ``names``. The output directory holds one
``<field>.npy`` per reference field plus ``motion_ends.npy``, ``joint_names.json``
and ``motion_names.json``; pass it to training as ``--motion-file``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import tyro

from supermimic.party.motion import CONTROL_DT
from supermimic.party.rotations import quat_to_mat, so3_log
from supermimic.robots.evt import EVT_CFG

CHUNK = 2_000_000


def load_archive(path: Path):
  """Root positions, wxyz quaternions and joint positions (canonical joint order)
  of all clips, their lengths and names, and the frame rate."""
  canonical = [j.name for j in EVT_CFG.joints]
  with np.load(path, allow_pickle=False) as d:
    missing = {"fps", "joint_names"} - set(d.files)
    if missing:
      raise ValueError(f"{path}: missing archive fields {sorted(missing)}")
    if "robot" in d and str(d["robot"].item()) not in ("evt", "tiangong_evt2"):
      raise ValueError(f"{path}: expected an EVT archive")
    for key, expected in (
      ("quaternion_order", "wxyz"),
      ("root_body", "pelvis"),
      ("velocity_frame", "world_link_origin"),
    ):
      if key in d and str(d[key].item()) != expected:
        raise ValueError(f"{path}: {key} must be {expected}")
    fps = float(d["fps"].item())
    if not np.isfinite(fps) or fps <= 0:
      raise ValueError(f"{path}: invalid fps {fps}")
    names = d["joint_names"].tolist()
    if len(names) != len(canonical) or set(names) != set(canonical):
      raise ValueError(f"{path}: joint_names must contain each EVT joint once")
    perm = [names.index(n) for n in canonical]
    storage = str(d["storage"].item()) if "storage" in d else None
    if storage == "compact_v1" and {"root_pos", "rest"} <= set(d.files):
      pos = d["root_pos"].astype(np.float32, copy=False)
      rest = d["rest"].astype(np.float32, copy=False)
      if pos.ndim != 2 or pos.shape[1] != 3 or rest.shape != (len(pos), 68):
        raise ValueError(f"{path}: invalid root_pos / rest shapes")
      quat, joints = rest[:, :4].copy(), rest[:, 4:33].copy()
    elif storage is None and "qpos" in d:
      qpos = d["qpos"].astype(np.float32, copy=False)
      if qpos.ndim != 2 or qpos.shape[1] != 7 + len(canonical):
        raise ValueError(f"{path}: invalid qpos shape")
      pos, quat, joints = qpos[:, :3], qpos[:, 3:7].copy(), qpos[:, 7:]
    else:
      raise ValueError(f"{path}: expected an EVT compact_v1 or qpos archive")
    if not (
      np.isfinite(pos).all() and np.isfinite(quat).all() and np.isfinite(joints).all()
    ):
      raise ValueError(f"{path}: nonfinite motion data")
    norms = np.linalg.norm(quat, axis=1, keepdims=True)
    if not np.allclose(norms, 1, atol=2e-3):
      raise ValueError(f"{path}: invalid root quaternions")
    quat /= norms
    if perm != list(range(len(canonical))):
      joints = np.take(joints, perm, axis=1)
    if ("starts" in d) != ("lengths" in d):
      raise ValueError(f"{path}: starts and lengths must occur together")
    if "starts" in d:
      starts, lengths = d["starts"], d["lengths"]
      clip_names = (
        d["names"].tolist()
        if "names" in d
        else [f"{path.stem}_{i}" for i in range(len(starts))]
      )
    else:
      starts, lengths = np.array([0]), np.array([len(pos)])
      clip_names = [str(d["name"].item()) if "name" in d else path.stem]
  if (
    starts.ndim != 1
    or lengths.shape != starts.shape
    or len(starts) == 0
    or np.any(lengths < 2)
    or not np.array_equal(starts, np.r_[0, np.cumsum(lengths)[:-1]])
    or int(lengths.sum()) != len(pos)
    or len(clip_names) != len(starts)
    or len(set(clip_names)) != len(clip_names)
  ):
    raise ValueError(f"{path}: invalid or duplicate clip boundaries / names")
  return pos, quat, joints, lengths.astype(np.int64), [str(n) for n in clip_names], fps


def _slerp(q0: torch.Tensor, q1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
  dot = (q0 * q1).sum(-1, keepdim=True)
  q1 = torch.where(dot < 0, -q1, q1)
  theta = torch.acos(dot.abs().clamp(max=1.0))
  s = torch.sin(theta)
  t = t[..., None]
  w0 = torch.where(s < 1e-6, 1 - t, torch.sin((1 - t) * theta) / (s + 1e-12))
  w1 = torch.where(s < 1e-6, t, torch.sin(t * theta) / (s + 1e-12))
  return torch.nn.functional.normalize(w0 * q0 + w1 * q1, dim=-1)


def resample(pos, quat, joints, lengths, fps):
  """Every clip at 50 Hz: linear in positions and joints, slerp in the root
  rotation; a clip keeps ``floor(duration / 0.02) + 1`` frames."""
  out_len = np.floor(((lengths - 1) / fps) / CONTROL_DT).astype(np.int64) + 1
  if np.any(out_len < 2):
    raise ValueError("a clip has fewer than two frames after resampling")
  total = int(out_len.sum())
  src_start = torch.from_numpy(np.cumsum(lengths) - lengths)
  clip = torch.repeat_interleave(torch.arange(len(lengths)), torch.from_numpy(out_len))
  local = torch.arange(total) - torch.from_numpy(np.cumsum(out_len) - out_len)[clip]
  t = local.to(torch.float32) * CONTROL_DT * fps
  i0 = torch.minimum(t.floor().long(), torch.from_numpy(lengths)[clip] - 2)
  a = (t - i0.float()).clamp(0, 1)
  i0 = i0 + src_start[clip]
  pos, quat, joints = (torch.from_numpy(x) for x in (pos, quat, joints))
  p = torch.empty(total, 3)
  q = torch.empty(total, 4)
  j = torch.empty(total, joints.shape[1])
  for s in range(0, total, CHUNK):
    sl = slice(s, s + CHUNK)
    k, w = i0[sl], a[sl, None]
    p[sl] = pos[k] * (1 - w) + pos[k + 1] * w
    j[sl] = joints[k] * (1 - w) + joints[k + 1] * w
    q[sl] = _slerp(quat[k], quat[k + 1], a[sl])
  return p, q, j, out_len


def _gradient(x: torch.Tensor, first: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
  """Central differences inside a clip, one-sided at its first and last frame."""
  g = torch.empty_like(x)
  g[1:-1] = (x[2:] - x[:-2]) / (2 * CONTROL_DT)
  g[first] = (x[first + 1] - x[first]) / CONTROL_DT
  g[last] = (x[last] - x[last - 1]) / CONTROL_DT
  return g


def _angular_velocity(quat: torch.Tensor, first: torch.Tensor, last: torch.Tensor):
  """World angular velocity by central differences of the root rotation."""
  w = torch.empty(len(quat), 3)

  def rotvec(i1: torch.Tensor, i0: torch.Tensor) -> torch.Tensor:
    return so3_log(quat_to_mat(quat[i1]) @ quat_to_mat(quat[i0]).transpose(-1, -2))

  for s in range(1, len(quat) - 1, CHUNK):
    i = torch.arange(s, min(s + CHUNK, len(quat) - 1))
    w[i] = rotvec(i + 1, i - 1) / (2 * CONTROL_DT)
  w[first] = rotvec(first + 1, first) / CONTROL_DT
  w[last] = rotvec(last, last - 1) / CONTROL_DT
  return w


def convert(
  archive: Path,
  output_dir: Path,
  max_clips: int | None = None,
  overwrite: bool = False,
) -> None:
  if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
    raise FileExistsError(f"{output_dir} is not empty (pass --overwrite)")
  pos, quat, joints, lengths, names, fps = load_archive(archive)
  if max_clips is not None:
    lengths, names = lengths[:max_clips], names[:max_clips]
    n = int(lengths.sum())
    pos, quat, joints = pos[:n], quat[:n], joints[:n]
  p, q, j, out_len = resample(pos, quat, joints, lengths, fps)
  ends = torch.from_numpy(np.cumsum(out_len))
  first, last = ends - torch.from_numpy(out_len), ends - 1
  fields = {
    "root_pos_w": p,
    "root_quat_w": q,
    "root_lin_vel_w": _gradient(p, first, last),
    "root_ang_vel_w": _angular_velocity(q, first, last),
    "joint_pos": j,
    "joint_vel": _gradient(j, first, last),
  }
  output_dir.mkdir(parents=True, exist_ok=True)
  for name, value in fields.items():
    if not torch.isfinite(value).all():
      raise ValueError(f"nonfinite {name} after conversion")
    np.save(output_dir / f"{name}.npy", value.numpy().astype(np.float32, copy=False))
  np.save(output_dir / "motion_ends.npy", ends.numpy())
  (output_dir / "joint_names.json").write_text(
    json.dumps([jc.name for jc in EVT_CFG.joints])
  )
  (output_dir / "motion_names.json").write_text(json.dumps(names))
  print(
    f"Converted {len(names):,} clips, {int(ends[-1]):,} frames "
    f"({int(ends[-1]) * CONTROL_DT / 3600:.1f} h) into {output_dir}"
  )


if __name__ == "__main__":
  tyro.cli(convert)
