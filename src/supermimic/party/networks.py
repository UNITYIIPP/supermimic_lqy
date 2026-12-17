"""World model, policy (motion encoder + shared decoder) and critic of the
PartyMimic recipe. Module and buffer names match PartyMimic checkpoints."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn

from supermimic.party.mdp import inv_dim, invariant_features
from supermimic.party.motion import KP_ERR_DIM
from supermimic.party.rotations import mm3, mv3, so3_exp, so3_log, yaw_mat

# bf16 autocast for the MLP matmuls only; state integration, FK and rewards stay fp32.
AMP_DTYPE: torch.dtype | None = None


def mlp(
  inp: int, hidden: Sequence[int], out: int, act=nn.ELU, layer_norm: bool = False
) -> nn.Sequential:
  layers: list[nn.Module] = []
  d = inp
  for h in hidden:
    layers.append(nn.Linear(d, h))
    if layer_norm:
      layers.append(nn.LayerNorm(h))
    layers.append(act())
    d = h
  layers.append(nn.Linear(d, out))
  return nn.Sequential(*layers)


def run_mlp(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
  if AMP_DTYPE is None or not x.is_cuda:
    return net(x)
  with torch.autocast("cuda", dtype=AMP_DTYPE):
    return net(x).float()


class RunningNorm(nn.Module):
  """Running mean / std; updated from data without gradients and frozen after
  ``max_count`` samples (tested on the device, so an update can be captured)."""

  def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
    super().__init__()
    self.register_buffer("mean", torch.zeros(dim))
    self.register_buffer("var", torch.ones(dim))
    self.register_buffer("count", torch.zeros(()))
    self.max_count, self.eps = max_count, eps

  @torch.no_grad()
  def update(self, x: torch.Tensor) -> None:
    x = x.reshape(-1, x.shape[-1]).float()
    n = x.shape[0]
    m, v = x.mean(0), x.var(0, unbiased=False)
    tot = self.count + n
    delta = m - self.mean
    mean = self.mean + delta * n / tot
    var = (self.var * self.count + v * n + delta**2 * self.count * n / tot) / tot
    live = self.count < self.max_count
    self.mean.copy_(torch.where(live, mean, self.mean))
    self.var.copy_(torch.where(live, var, self.var))
    self.count.copy_(torch.where(live, tot, self.count))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

  def std(self) -> torch.Tensor:
    return torch.sqrt(self.var + self.eps**2)


class WorldModel(nn.Module):
  """Deterministic dynamics ``s' = f(s, a, a_prev, xi)`` on frame-local increments.

  Semi-implicit: the network predicts velocity increments plus small corrections
  to the position update implied by the old and new velocities. It also sees the
  previous action, which delayed actuators still track at the start of a step.
  """

  # Weight of the new velocity in the position drift: n semi-implicit substeps with
  # a linearly changing velocity give (n + 1) / (2 n); n = 4 substeps -> 0.625.
  DRIFT_W = 0.625

  def __init__(
    self,
    num_j: int,
    xi_dim: int,
    hidden: Sequence[int] = (1024, 1024, 1024),
    dt: float = 0.02,
  ):
    super().__init__()
    self.num_j, self.dt = num_j, dt
    self.in_dim = inv_dim(num_j) + 2 * num_j + xi_dim
    self.out_dim = 12 + 2 * num_j
    self.net = mlp(self.in_dim, hidden, self.out_dim, act=nn.SiLU, layer_norm=True)
    nn.init.zeros_(self.net[-1].weight)
    nn.init.zeros_(self.net[-1].bias)
    self.in_norm = RunningNorm(self.in_dim)
    self.out_norm = RunningNorm(self.out_dim, eps=1e-4)
    # Scale of the plain frame-local increments; normalizes the training loss.
    self.inc_norm = RunningNorm(self.out_dim, eps=1e-4)

  def inputs(self, S, a, a_prev, xi_n):
    return torch.cat((invariant_features(S), a, a_prev, xi_n), -1)

  def _drift(self, S, v1, w1, qd1):
    """Position update implied by the old and new velocities, in the frames of
    the increments: yaw frame for the root position, body frame for the rotation."""
    p, R, v, w, q, qd = S
    a, b = self.dt * (1 - self.DRIFT_W), self.dt * self.DRIFT_W
    return (
      mv3(yaw_mat(R).transpose(-1, -2), a * v + b * v1),
      mv3(R.transpose(-1, -2), a * w + b * w1),
      a * qd + b * qd1,
    )

  @staticmethod
  def increments(S, S1):
    """Frame-local increments from ``S`` to ``S1``."""
    p, R, v, w, q, qd = S
    p1, R1, v1, w1, q1, qd1 = S1
    Rt = R.transpose(-1, -2)
    return torch.cat(
      (
        mv3(yaw_mat(R).transpose(-1, -2), p1 - p),
        so3_log(mm3(Rt, R1)),
        mv3(Rt, v1 - v),
        mv3(Rt, w1 - w),
        q1 - q,
        qd1 - qd,
      ),
      -1,
    )

  def targets(self, S, S1):
    """Regression targets: velocity increments plus the position corrections on
    top of the semi-implicit drift."""
    j = self.num_j
    dp, dth, dv, dw, dq, dqd = self.increments(S, S1).split((3, 3, 3, 3, j, j), -1)
    gp, gth, gq = self._drift(S, S1[2], S1[3], S1[5])
    return torch.cat((dp - gp, dth - gth, dv, dw, dq - gq, dqd), -1)

  def integrate(self, S, d):
    """Next state from the denormalized network output ``d`` (layout of ``targets``)."""
    p, R, v, w, q, qd = S
    j = self.num_j
    dp, dth, dv, dw, dq, dqd = d.split((3, 3, 3, 3, j, j), -1)
    v1 = v + mv3(R, dv)
    w1 = w + mv3(R, dw)
    qd1 = qd + dqd
    gp, gth, gq = self._drift(S, v1, w1, qd1)
    p1 = p + mv3(yaw_mat(R), dp + gp)
    R1 = mm3(R, so3_exp(dth + gth))
    return (p1, R1, v1, w1, q + dq + gq, qd1)

  def step(self, S, a, a_prev, xi_n):
    y = run_mlp(self.net, self.in_norm(self.inputs(S, a, a_prev, xi_n)))
    return self.integrate(S, y * self.out_norm.std() + self.out_norm.mean)

  @staticmethod
  def state_error(S_hat, S):
    """Frame-local state error components (layout of ``increments``)."""
    p, R, v, w, q, qd = S
    ph, Rh, vh, wh, qh, qdh = S_hat
    Rt = R.transpose(-1, -2)
    return torch.cat(
      (
        mv3(yaw_mat(R).transpose(-1, -2), ph - p),
        so3_log(mm3(Rt, Rh)),
        mv3(Rt, vh - v),
        mv3(Rt, wh - w),
        qh - q,
        qdh - qd,
      ),
      -1,
    )


class FrozenMLP(nn.Module):
  """A trained ELU MLP with its input standardization, held as buffers: no
  optimizer or Polyak average touches it, and it is saved and exported with the
  module that owns it."""

  def __init__(self, inp: int, hidden: Sequence[int], out: int):
    super().__init__()
    dims = [inp, *hidden, out]
    self.n = len(dims) - 1
    for i, (a, b) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
      self.register_buffer(f"w{i}", torch.zeros(b, a))
      self.register_buffer(f"b{i}", torch.zeros(b))
    self.register_buffer("mu", torch.zeros(inp))
    self.register_buffer("sd", torch.ones(inp))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x = (x - self.mu) / self.sd
    for i in range(self.n):
      x = nn.functional.linear(x, getattr(self, f"w{i}"), getattr(self, f"b{i}"))
      if i < self.n - 1:
        x = nn.functional.elu(x)
    return x

  @torch.no_grad()
  def load_from(self, net: nn.Sequential, mu: torch.Tensor, sd: torch.Tensor) -> None:
    """Copy the Linear layers of ``mlp(inp, hidden, out)`` trained on (x - mu) / sd."""
    linears = [m for m in net if isinstance(m, nn.Linear)]
    assert len(linears) == self.n
    for i, m in enumerate(linears):
      getattr(self, f"w{i}").copy_(m.weight)
      getattr(self, f"b{i}").copy_(m.bias)
    self.mu.copy_(mu), self.sd.copy_(sd)


class Policy(nn.Module):
  """``a = dec(tanh(enc(goal)), obs history) + reference action``.

  The last ``KP_ERR_DIM`` entries of every observation are the keypoint-error
  block; the decoder gets it of the newest step only. The network only learns
  the correction to tracking the reference with the PD controller:

  - ``ref_offset`` (joint interface): the reference action is
    ``(q_ref(f+1) - q0) / alpha``, with ``q_ref(f+1)`` read from the raw goal at
    that offset.
  - ``kp_hidden`` (sparse5 interface, whose goal has no joints): it is
    ``kp2q(x) / alpha``. The frozen MLP predicts ``q_ref(f+1) - q0`` from
    the raw goal and, when enabled, the current observed joint offsets.
  - neither: the action base is the default pose.

  ``kp_aux`` > 0 adds a linear head ``aux`` on the motion latent with that many
  outputs, the auxiliary prediction of the goal frames' joint positions.
  """

  def __init__(
    self,
    obs_dim: int,
    goal_dim: int,
    act_dim: int,
    ref_offset: int | None,
    q0: Sequence[float],
    alpha: Sequence[float],
    hist: int = 10,
    z_dim: int = 32,
    enc_hidden: Sequence[int] = (2048, 1024, 512, 256),
    dec_hidden: Sequence[int] = (2048, 1024, 512, 256),
    kp_hidden: Sequence[int] | None = None,
    kp_aux: int = 0,
    kp_current_q: bool = False,
  ):
    super().__init__()
    self.hist, self.obs_err, self.ref_off = hist, KP_ERR_DIM, ref_offset
    self.obs_dim, self.goal_dim, self.act_dim = obs_dim, goal_dim, act_dim
    base = obs_dim - self.obs_err
    if ref_offset is not None:
      self.register_buffer("ref_q0", torch.tensor(q0, dtype=torch.float32))
      self.register_buffer("ref_alpha", torch.tensor(alpha, dtype=torch.float32))
    self.enc = mlp(goal_dim, enc_hidden, z_dim)
    self.dec = mlp(z_dim + base * hist + self.obs_err, dec_hidden, act_dim)
    with torch.no_grad():
      self.dec[-1].weight.mul_(0.01)
      self.dec[-1].bias.zero_()
    self.obs_norm = RunningNorm(obs_dim)
    self.goal_norm = RunningNorm(goal_dim)
    self.kp2q = None
    self.kp_current_q = kp_current_q
    if kp_hidden is not None:
      kp_dim = goal_dim + (act_dim if kp_current_q else 0)
      self.kp2q = FrozenMLP(kp_dim, kp_hidden, act_dim)
      self.register_buffer("kp_alpha", torch.tensor(alpha, dtype=torch.float32))
    self.aux = nn.Linear(z_dim, kp_aux) if kp_aux else None

  def kp_input(self, goal: torch.Tensor, q_delta: torch.Tensor) -> torch.Tensor:
    """Raw features for KP2Q's own standardization, shared by fitting and control."""
    return torch.cat((goal, q_delta), -1) if self.kp_current_q else goal

  def encode(self, goal: torch.Tensor) -> torch.Tensor:
    """Motion latent from the goal (reference only, independent of the state)."""
    return torch.tanh(run_mlp(self.enc, self.goal_norm(goal)))

  def forward(
    self, obs_hist: torch.Tensor, goal: torch.Tensor, z: torch.Tensor | None = None
  ) -> torch.Tensor:
    """``obs_hist``: (B, hist, obs_dim), newest last; ``z``: ``encode(goal)`` if
    computed beforehand."""
    o_n = self.obs_norm(obs_hist)
    o = torch.cat(
      (o_n[..., : -self.obs_err].flatten(-2), o_n[..., -1, -self.obs_err :]), -1
    )
    if z is None:
      z = self.encode(goal)
    a = run_mlp(self.dec, torch.cat((z, o), -1))
    if self.ref_off is not None:
      q_ref = goal[..., self.ref_off : self.ref_off + self.act_dim]
      a = a + (q_ref - self.ref_q0) / self.ref_alpha
    if self.kp2q is not None:
      x = self.kp_input(goal, obs_hist[..., -1, : self.act_dim])
      a = a + self.kp2q(x) / self.kp_alpha
    return a


class Critic(nn.Module):
  def __init__(self, in_dim: int, hidden: Sequence[int] = (256, 128)):
    super().__init__()
    self.net = mlp(in_dim, hidden, 1)
    self.norm = RunningNorm(in_dim)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return run_mlp(self.net, self.norm(x)).squeeze(-1)
