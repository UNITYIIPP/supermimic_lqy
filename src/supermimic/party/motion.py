"""Reference-motion view for the PartyMimic recipe.

Reads the tensors of mjlab's ``MotionLoader`` in place (a 120k-clip library is
gigabytes on the device, so nothing per-frame is duplicated; joint velocities are
derived from the joint positions on demand) and adds what the recipe needs: clip
and 1 s bin indexing, the policy goal, reference foot contacts and the bin
features behind the diversity share of the reset distribution.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from supermimic.party.rotations import mat_to_6d, mm3, mv3, quat_to_mat, yaw_mat

if TYPE_CHECKING:
  from supermimic.party.kinematics import Kinematics

CONTROL_DT = 0.02
BIN_FRAMES = 50  # 1 s bins of the return-based reset sampling.
FK_CHUNK = 65_536
GOAL_ROOT_DIM = 15  # Per goal frame: root displacement 3, rot6d 6, linear 3, angular 3.
GOAL_Q_OFFSET = GOAL_ROOT_DIM  # Joint positions q(f+1) in the goal vector.
KP_ERR_DIM = 4 * 3 + 4 * 3 + 3
# What the policy is told about the reference. "joint": root motion plus joint
# positions and velocities per goal frame. "sparse5": poses of five keypoints
# (pelvis, head, wrists, ankles) per goal frame; no joint or velocity channel.
INTERFACES = ("joint", "sparse5")
# Per sparse5 goal frame: pelvis position + rot6d (9), head rot6d (6), then left
# wrist, right wrist, left ankle, right ankle position + rot6d (9 each).
SPARSE5_FRAME = 9 + 6 + 4 * 9


class DerivedJointVel:
  """Joint velocities by central differences of the joint positions inside a clip
  (one-sided at its first and last frame), computed where they are indexed. They
  equal the velocities ``convert_party_motions`` stores; held as a tensor they
  are 40 % of a large library's device memory."""

  def __init__(
    self, q: torch.Tensor, clip_start: torch.Tensor, clip_stop: torch.Tensor
  ):
    self.q, self.clip_start, self.clip_stop = q, clip_start, clip_stop
    self.shape = q.shape

  def __len__(self) -> int:
    return self.q.shape[0]

  def __getitem__(self, f) -> torch.Tensor:
    if isinstance(f, slice):
      f = torch.arange(*f.indices(len(self)), device=self.q.device)
    c = torch.searchsorted(self.clip_stop, f.contiguous(), right=True)
    lo = torch.maximum(f - 1, self.clip_start[c])
    hi = torch.minimum(f + 1, self.clip_stop[c] - 1)
    return (self.q[hi] - self.q[lo]) / ((hi - lo).unsqueeze(-1) * CONTROL_DT)


class PartyMotion:
  """Clips concatenated along the frame axis; ``f`` always indexes that axis."""

  def __init__(
    self,
    loader,
    kin: Kinematics,
    keypoints: Sequence[str],
    device: str,
  ):
    self.device = device
    self.kin = kin
    self.root_p = loader.root_pos_w
    self.root_quat = loader.root_quat_w
    self.root_v = loader.root_lin_vel_w
    self.root_w = loader.root_ang_vel_w
    self.q = loader.joint_pos
    self.names = list(loader.motion_names)
    self.num_frames = int(self.q.shape[0])
    stop = loader.motion_ends.to(device=device, dtype=torch.long)
    self.clip_stop = stop  # Exclusive.
    self.clip_start = torch.cat((stop.new_zeros(1), stop[:-1]))
    self.qd = DerivedJointVel(self.q, self.clip_start, stop)
    self.clip_len = stop - self.clip_start
    self.clip_end = stop - 1  # Last valid frame (inclusive).
    if int(self.clip_len.min()) < 2:
      raise ValueError("every clip needs at least two frames")
    nb = (self.clip_len + BIN_FRAMES - 1) // BIN_FRAMES
    self.clip_bin0 = torch.cumsum(nb, 0) - nb
    self.num_bins = int(nb.sum())
    self.bin_clip = torch.repeat_interleave(torch.arange(len(nb), device=device), nb)
    local = torch.arange(self.num_bins, device=device) - self.clip_bin0[self.bin_clip]
    self.bin_start = self.clip_start[self.bin_clip] + local * BIN_FRAMES
    tracked = kin.tracked_bodies
    # Root, then head / torso, left wrist, right wrist, left ankle, right ankle.
    self.kp = [tracked.index(n) for n in (tracked[0], *keypoints)]
    if len(self.kp) != 6:
      raise ValueError("the keypoint block needs five bodies besides the root")
    self.interface = "joint"
    self.ref_contact: torch.Tensor | None = None

  def set_interface(self, interface: str) -> None:
    """The reference interface of the policy goal (``INTERFACES``)."""
    if interface not in INTERFACES:
      raise ValueError(f"unknown interface {interface!r}; choose from {INTERFACES}")
    self.interface = interface

  # ------------------------------------------------------------------ indexing
  def clip_of(self, f: torch.Tensor) -> torch.Tensor:
    return torch.searchsorted(self.clip_stop, f.contiguous(), right=True)

  def frame_bin(self, f: torch.Tensor) -> torch.Tensor:
    c = self.clip_of(f)
    return self.clip_bin0[c] + (f - self.clip_start[c]) // BIN_FRAMES

  def end_of(self, f: torch.Tensor) -> torch.Tensor:
    """Last frame (inclusive) of the clip that holds ``f``."""
    return self.clip_end[self.clip_of(f)]

  def future_frames(self, f: torch.Tensor, k: int) -> torch.Tensor:
    """Frames ``f+1 .. f+k`` clamped to the clip's last frame, shape (B, k)."""
    fut = f.unsqueeze(-1) + torch.arange(1, k + 1, device=f.device)
    return torch.minimum(fut, self.end_of(f).unsqueeze(-1))

  # ------------------------------------------------------------------ reference
  def root_R(self, f) -> torch.Tensor:
    return quat_to_mat(self.root_quat[f])

  def ref_state(self, f):
    return (
      self.root_p[f],
      self.root_R(f),
      self.root_v[f],
      self.root_w[f],
      self.q[f],
      self.qd[f],
    )

  def bodies(self, f):
    """World positions, rotations, linear and angular velocities of the tracked
    bodies at frames ``f``."""
    return self.kin.forward(*self.ref_state(f))

  def keypoints(self, f):
    """World positions and rotations of the keypoints (root, head, wrists,
    ankles) at frames ``f``; positions only need the pose, not the velocities."""
    rel, R = self.kin.pose(self.root_R(f), self.q[f], self.kp)
    return self.root_p[f].unsqueeze(-2) + rel, R

  # ------------------------------------------------------------------ goal
  def goal_dim(self, k: int) -> int:
    if self.interface == "sparse5":
      return k * SPARSE5_FRAME
    return k * (GOAL_ROOT_DIM + 2 * self.q.shape[-1])

  def goal(self, f: torch.Tensor, k: int) -> torch.Tensor:
    """Goal from the reference alone: ``k`` future frames in the heading frame of
    the current reference frame. ``joint``: per frame root displacement, rot6d,
    root linear and angular velocity in that frame's own root frame, joint
    positions and 0.1 x joint velocities. ``sparse5``: per frame the keypoint
    poses (layout of ``SPARSE5_FRAME``)."""
    fut = self.future_frames(f, k)
    Ht = yaw_mat(self.root_R(f)).transpose(-1, -2).unsqueeze(1)
    if self.interface == "sparse5":
      Hk = Ht.unsqueeze(2)
      kp_p, kp_R = self.keypoints(fut)  # (B, k, 6, 3), (B, k, 6, 3, 3)
      p = mv3(Hk, kp_p - self.root_p[f][:, None, None])
      r = mat_to_6d(mm3(Hk, kp_R))
      limbs = torch.cat((p[:, :, 2:], r[:, :, 2:]), -1).flatten(-2)
      feats = torch.cat((p[:, :, 0], r[:, :, 0], r[:, :, 1], limbs), -1)
      return feats.reshape(f.shape[0], -1)
    R = self.root_R(fut)
    Rt = R.transpose(-1, -2)
    feats = torch.cat(
      (
        mv3(Ht, self.root_p[fut] - self.root_p[f].unsqueeze(1)),
        mat_to_6d(mm3(Ht, R)),
        mv3(Rt, self.root_v[fut]),
        mv3(Rt, self.root_w[fut]),
        self.q[fut],
        self.qd[fut] * 0.1,
      ),
      -1,
    )
    return feats.reshape(f.shape[0], -1)

  # ------------------------------------------------------------------ library statistics
  def _frame_clip(self) -> torch.Tensor:
    return torch.repeat_interleave(
      torch.arange(len(self.clip_len), device=self.device), self.clip_len
    )

  @torch.no_grad()
  def set_ref_contact(
    self,
    feet: Sequence[int],
    margin: float = 0.015,
    vmax: float = 0.5,
    q: float = 0.05,
  ) -> None:
    """Reference foot contact (num_frames, len(feet)): height below the clip's own
    floor (the ``q``-quantile of that foot's height in the clip) + ``margin`` and
    horizontal speed below ``vmax``."""
    feet = list(feet)
    z, slow = [], []
    for s in range(0, self.num_frames, FK_CHUNK):
      bp, _, bv, _ = self.bodies(slice(s, min(s + FK_CHUNK, self.num_frames)))
      z.append(bp[:, feet, 2])
      slow.append(bv[:, feet, :2].norm(dim=-1) < vmax)
    z, slow = torch.cat(z), torch.cat(slow)
    clip = self._frame_clip()
    # Linear-interpolated quantile of every clip at once (as torch.quantile).
    pos = q * (self.clip_len - 1).double()
    lo = pos.floor().long()
    hi = pos.ceil().long()
    frac = (pos - lo).float()
    contact = torch.empty_like(slow)
    for k in range(len(feet)):
      order = torch.argsort(z[:, k])
      order = order[torch.argsort(clip[order], stable=True)]
      zs = z[order, k]
      a, b = zs[self.clip_start + lo], zs[self.clip_start + hi]
      floor = a + (b - a) * frac
      contact[:, k] = (z[:, k] < floor[clip] + margin) & slow[:, k]
      del order, zs
    self.ref_contact = contact

  @torch.no_grad()
  def bin_features(self) -> torch.Tensor:
    """(num_bins, 5): root height mean and std, log(1 + horizontal root speed),
    |yaw rate| and log(1 + joint speed norm) of every 1 s bin."""
    fb = self.frame_bin(torch.arange(self.num_frames, device=self.device))
    cnt = torch.zeros(self.num_bins, device=self.device).index_add_(
      0, fb, torch.ones(self.num_frames, device=self.device)
    )

    def mean(x):
      return torch.zeros(self.num_bins, device=self.device).index_add_(0, fb, x) / cnt

    z = self.root_p[:, 2]
    mz = mean(z)
    sz = (mean(z * z) - mz**2).clamp(min=0).sqrt()
    speed = torch.log1p(mean(self.root_v[:, :2].norm(dim=-1)))
    yaw_rate = mean(self.root_w[:, 2].abs())
    joint_speed = torch.log1p(mean(self._joint_speed_sq().sqrt()))
    return torch.stack((mz, sz, speed, yaw_rate, joint_speed), -1)

  def _joint_speed_sq(self) -> torch.Tensor:
    """Squared joint-velocity norm of every frame, in chunks."""
    step = FK_CHUNK * 16
    return torch.cat(
      [(self.qd[s : s + step] ** 2).sum(-1) for s in range(0, self.num_frames, step)]
    )

  @torch.no_grad()
  def bin_clusters(self, k: int, iters: int = 50, seed: int = 0) -> torch.Tensor:
    """k-means labels (num_bins,) of the standardized ``bin_features``."""
    x = self.bin_features()
    x = (x - x.mean(0)) / x.std(0).clamp(min=1e-6)
    g = torch.Generator(device="cpu").manual_seed(seed)
    c = x[torch.randperm(len(x), generator=g)[:k].to(x.device)].clone()
    for _ in range(iters):
      lab = torch.cdist(x, c).argmin(1)
      cnt = torch.bincount(lab, minlength=len(c)).float()
      new = torch.zeros_like(c).index_add_(0, lab, x) / cnt.clamp(min=1).unsqueeze(1)
      c = torch.where(cnt.unsqueeze(1) > 0, new, c)
    return torch.cdist(x, c).argmin(1)

  @torch.no_grad()
  def clip_features(self) -> torch.Tensor:
    """(clips, 9) standardized statistics of every clip (host): root height mean,
    min and std, uprightness min and mean, root angular speed mean and RMS, joint
    speed RMS and horizontal root speed."""
    c, n = self._frame_clip(), self.clip_len.float()
    num = len(n)

    def mean(x):
      return torch.zeros(num, device=self.device).index_add_(0, c, x) / n

    def amin(x):
      return torch.full((num,), float("inf"), device=self.device).index_reduce_(
        0, c, x, "amin"
      )

    z = self.root_p[:, 2]
    quat = torch.nn.functional.normalize(self.root_quat, dim=-1)
    gz = 1 - 2 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)  # R[2, 2]
    w = self.root_w.norm(dim=-1)
    v = self.root_v[:, :2].norm(dim=-1)
    qd2 = self._joint_speed_sq() / self.q.shape[-1]  # Mean squared joint speed.
    zm = mean(z)
    f = torch.stack(
      (
        zm,
        amin(z),
        (mean(z * z) - zm * zm).clamp(min=0).sqrt(),
        amin(gz),
        mean(gz),
        mean(w),
        mean(w * w).sqrt(),
        mean(qd2).sqrt(),
        mean(v),
      ),
      1,
    )
    f = f.float().cpu()
    return ((f - f.mean(0)) / f.std(0).clamp(min=1e-6)).clamp(-5, 5)
