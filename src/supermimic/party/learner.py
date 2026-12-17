"""World-model, policy and critic updates of the PartyMimic recipe.

Each update samples its own batch from the device replay buffer and runs as a
CUDA graph once it is warm (``Graphed``): the world-model update, and the policy
step followed by the critic fit on the same imagined windows.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn

import supermimic.party.networks as networks
from supermimic.party.buffer import ReplayBuffer
from supermimic.party.core import PartyCore
from supermimic.party.mdp import flatten_state, inv_dim, unflatten_state
from supermimic.party.mirror import Mirror
from supermimic.party.motion import CONTROL_DT, GOAL_Q_OFFSET
from supermimic.party.networks import Critic, Policy, WorldModel
from supermimic.party.optim import FlatAdam, MuonAdam, set_lr


@dataclass
class PartyLearnerCfg:
  horizon: int = 32
  """Imagination horizon of the policy update."""
  goal_frames: int = 10
  hist: int = 10
  """Observation history steps of the policy."""
  gamma: float = 0.99
  lam: float = 0.95
  action_noise: float = 0.0
  """Gaussian noise on the collection action."""
  amp: Literal["none", "bf16"] = "bf16"
  """Autocast dtype of the MLP matmuls."""
  contact_reward: float = 0.25
  """Weight of the contact-matching / anti-slip reward term in imagination."""
  start_alloc: bool = True
  """Imagination starts re-weighted to the reset shares (needs the allocation)."""
  # ---- reference interface
  interface: Literal["joint", "sparse5"] = "joint"
  """What the policy is told about the reference: ``joint`` = root motion and
  joint positions / velocities per goal frame; ``sparse5`` = poses of the pelvis,
  head, wrists and ankles per goal frame (no joint or velocity channel)."""
  kp_skip: bool = True
  """sparse5: add a frozen MLP's estimate of ``q_ref(f+1) - q0`` to the action base."""
  kp_current_q: bool = True
  """Append current joint positions relative to the default pose to the KP2Q goal.
  Set False for checkpoints trained with the goal alone."""
  kp_hidden: tuple[int, ...] = (1024, 1024, 512)
  """sparse5: hidden widths of that MLP."""
  kp_steps: int = 20_000
  """sparse5: Adam steps (batch 8192) of its fit."""
  kp_aux: float = 1.0
  """sparse5: weight of the auxiliary loss, a linear head on the motion latent
  predicting the goal frames' joint positions (0: off)."""
  # ---- world model
  wm_hidden: tuple[int, ...] = (1024, 1024, 1024)
  wm_window: int = 8
  wm_batches: int = 5
  wm_batch: int = 2048
  wm_mirror: float = 0.5
  """Share of each world-model batch replaced by its left-right mirror image."""
  wm_guard: float = 5.0
  """Skip a world-model update whose loss exceeds this x its running mean (0: off)."""
  # ---- policy
  enc_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
  dec_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
  pi_batch: int = 2048
  pi_muon_io: bool = True
  """Muon on the first and last Linear of the policy MLPs too."""
  muon_wd: float = 0.1
  pi_beta1: float = 0.9
  pi_clip_value: float = 0.1
  """Element-wise policy gradient clip after the norm clip (<= 0: off)."""
  pi_ema: float = 0.995
  """Polyak average of the policy; evaluation and export use the average."""
  sil: float = 1.0
  """Weight of self-imitation at the imagination starts."""
  sil_wmax: float = 5.0
  # ---- critic
  critic_hidden: tuple[int, ...] = (256, 128)
  critic_epochs: int = 5
  critic_minibatches: int = 4
  v_clip: float = 10.0
  """Clip of the critic's value wherever it is used (0: off)."""
  v_clip_raw: bool = True
  """GAE targets from the unclipped value, then clipped; loss on the raw output."""
  v_guard: float = 5.0
  """Skip a critic step whose loss exceeds this x its running mean (0: off)."""
  v_gcons: float = 0.5
  """Weight of the value-gradient consistency loss (0: off)."""
  v_gcons_n: int = 4096
  v_gcons_epochs: int = 1
  # ---- learning rates
  lr: float = 4e-4
  lr_decay_iters: int = 250_000
  """Cosine decay of every learning rate to 3 % over this many updates."""
  pi_lr_mult: float = 4.0
  lr_decay_ret: float = 0.75
  """Once the logged training return reaches this, the policy multiplier ramps to 1."""
  lr_decay_len: int = 300
  lr_decay_by: int = 1400
  """Start that ramp at this update at the latest (0: no deadline)."""

  def lr_at(self, it: int) -> float:
    if it >= self.lr_decay_iters:
      return self.lr * 0.03
    cos = 0.5 * (1 + math.cos(math.pi * it / self.lr_decay_iters))
    return self.lr * (0.03 + 0.97 * cos)

  def pi_mult_at(self, it: int, decay_at: int | None) -> float:
    if decay_at is None:
      return self.pi_lr_mult
    ramp = min(1.0, (it - decay_at) / max(self.lr_decay_len, 1))
    return self.pi_lr_mult + (1.0 - self.pi_lr_mult) * ramp


class Graphed:
  """Runs ``fn`` eagerly until ``ready()``, then eagerly on a side stream for
  ``warmup`` calls, records it as a CUDA graph on the next call and replays it
  from then on. Each call is one update; the outputs are cloned out of the graph."""

  def __init__(self, fn, ready, warmup: int = 3):
    self.fn, self.ready, self.warmup = fn, ready, warmup
    self.calls, self.graph, self.out = 0, None, None

  def __call__(self):
    if not torch.cuda.is_available():
      return self.fn()
    if self.graph is None and not self.ready():
      out = self.fn()
      torch.cuda.empty_cache()  # The simulator cannot use torch's cached blocks.
      return out
    self.calls += 1
    if self.calls <= self.warmup:
      side = torch.cuda.Stream()
      side.wait_stream(torch.cuda.current_stream())
      with torch.cuda.stream(side):
        out = self.fn()
      torch.cuda.current_stream().wait_stream(side)
      torch.cuda.empty_cache()
      return out
    if self.graph is None:
      torch.cuda.synchronize()
      torch.cuda.empty_cache()  # Return the eager phase's blocks before the graph's pool.
      t0 = time.time()
      self.graph = torch.cuda.CUDAGraph()
      with torch.cuda.graph(self.graph, stream=torch.cuda.Stream()):
        self.out = self.fn()
      torch.cuda.synchronize()
      print(
        f"[INFO] CUDA graph of {self.fn.__name__} recorded in {time.time() - t0:.1f} s, "
        f"{torch.cuda.memory_reserved() / 2**30:.1f} GB reserved",
        flush=True,
      )
    self.graph.replay()
    return tuple(x.clone() for x in self.out)


def _set_requires_grad(m: nn.Module, flag: bool) -> None:
  for p in m.parameters():
    p.requires_grad_(flag)


def _rot_vee(m: torch.Tensor) -> torch.Tensor:
  """(..., 3, 3) -> (..., 3): the axial vector of ``m - m^T``."""
  return torch.stack(
    (
      m[..., 2, 1] - m[..., 1, 2],
      m[..., 0, 2] - m[..., 2, 0],
      m[..., 1, 0] - m[..., 0, 1],
    ),
    -1,
  )


def _gc_coords(g, R, scale):
  """A state-shaped tuple as one vector times the per-coordinate scales; the
  rotation part as its pairing with body-frame rotations (tangent to SO(3))."""
  parts = (g[0], _rot_vee(R.transpose(-1, -2) @ g[1]), *g[2:])
  return torch.cat([p.flatten(1) for p in parts], -1) * scale


def actor_objective(
  r: torch.Tensor, d: torch.Tensor, v_boot: torch.Tensor, gamma: float
):
  """SHAC objective ``J = sum_t gamma^t c_t r_t + gamma^H c_H V(s_H)`` with
  ``c_t = prod_{k<t} (1 - d_k)``; ``r, d``: (H, B). Returns ``(J, c_t, c_H)``.
  The survival products are a loop (cumprod's backward reads the host)."""
  H, B = r.shape
  acc, cs = torch.ones_like(d[0]), []
  for t in range(H):
    acc = acc * (1 - d[t])
    cs.append(acc)
  alive = torch.stack(cs)
  c_t = torch.cat((torch.ones(1, B, device=r.device), alive[:-1]), 0)
  disc = gamma ** torch.arange(H, device=r.device, dtype=torch.float32).unsqueeze(-1)
  J = (disc * c_t * r).sum(0) + (gamma**H) * alive[-1] * v_boot
  return J, c_t, alive[-1]


class PartyLearner:
  def __init__(
    self,
    cfg: PartyLearnerCfg,
    core: PartyCore,
    num_envs: int,
    buffer_steps: int,
    alpha: torch.Tensor,
    device: str,
  ):
    if cfg.v_clip_raw and cfg.v_clip <= 0:
      raise ValueError("v_clip_raw needs v_clip")
    if cfg.start_alloc and core.alloc is None:
      raise ValueError("start_alloc needs the cluster allocation (mdp.alloc)")
    if cfg.lr_decay_by and cfg.lr_decay_ret <= 0:
      raise ValueError("lr_decay_by needs lr_decay_ret")
    self.cfg, self.core, self.device = cfg, core, device
    self.motion, self.mdp, self.layout = core.motion, core.mdp, core.layout
    self.alloc = core.alloc if cfg.start_alloc else None
    on_gpu = torch.device(device).type == "cuda"
    networks.AMP_DTYPE = torch.bfloat16 if cfg.amp == "bf16" and on_gpu else None
    J = self.mdp.num_j
    self.J, self.K, self.Hh, self.HZ = J, cfg.goal_frames, cfg.hist, cfg.horizon
    self.motion.set_interface(cfg.interface)
    sparse5 = cfg.interface == "sparse5"
    self.kp_skip = sparse5 and cfg.kp_skip
    self.kp_aux = cfg.kp_aux if sparse5 else 0.0
    self.goal_dim = self.motion.goal_dim(self.K)
    self.alpha = alpha.to(device)  # Action units -> joint-setpoint radians.

    self.wm = WorldModel(J, self.layout.dim, cfg.wm_hidden, CONTROL_DT).to(device)
    self.pi = Policy(
      self.mdp.obs_dim,
      self.goal_dim,
      J,
      None if sparse5 else GOAL_Q_OFFSET,
      core.default_q.tolist(),
      self.alpha.tolist(),
      hist=self.Hh,
      enc_hidden=cfg.enc_hidden,
      dec_hidden=cfg.dec_hidden,
      kp_hidden=cfg.kp_hidden if self.kp_skip else None,
      kp_aux=self.K * J if self.kp_aux > 0 else 0,
      kp_current_q=cfg.kp_current_q,
    ).to(device)
    self.critic = Critic(
      inv_dim(J) + self.mdp.critic_extra + self.goal_dim, cfg.critic_hidden
    ).to(device)
    # Polyak average of the policy weights and normalizers; started by the first update.
    self.pi_avg = (
      copy.deepcopy(self.pi).requires_grad_(False) if cfg.pi_ema > 0 else None
    )
    self.ema_started = False
    # The learning rates are device tensors, filled every iteration.
    self.opt_wm = MuonAdam(
      self.wm,
      [self.wm.net],
      cfg.lr,
      betas=(0.9, 0.999),
      flat_adam=True,
      weight_decay=cfg.muon_wd,
    )
    self.opt_pi = MuonAdam(
      self.pi,
      [self.pi.enc, self.pi.dec],
      cfg.lr,
      betas=(cfg.pi_beta1, 0.95),
      io=cfg.pi_muon_io,
      weight_decay=cfg.muon_wd,
    )
    self.opt_v = FlatAdam(self.critic.parameters(), cfg.lr)
    self.buffer = ReplayBuffer(buffer_steps, num_envs, device, J, self.layout.dim)
    self.obs_hist = torch.zeros(num_envs, self.Hh, self.mdp.obs_dim, device=device)
    self.mirror = (
      Mirror(core.model, core.joint_names, self.layout.slices, device)
      if cfg.wm_mirror > 0
      else None
    )
    # Floors of the error normalization (pos, rot, lin vel, ang vel, q, qd increments).
    self.err_floor = torch.cat(
      (
        torch.full((3,), 3e-3),
        torch.full((3,), 5e-3),
        torch.full((3,), 2e-2),
        torch.full((3,), 5e-2),
        torch.full((J,), 3e-3),
        torch.full((J,), 5e-2),
      )
    ).to(device)

    def scalar(n: int | None = None, dtype=torch.float32):
      return torch.zeros(() if n is None else n, dtype=dtype, device=device)

    self.nonfinite = scalar(dtype=torch.long)  # Skipped non-finite policy updates.
    self.sil_diag = scalar(2)  # Share of starts with G > V, self-imitation loss.
    self.gc_diag = scalar(3)  # Relative squared error of grad V, cosine, target scale.
    self.kp_diag = scalar(1)  # RMS error (rad) of the latent's joint prediction.
    self.wm_ema, self.wm_skip = scalar(), scalar()
    self.v_ema, self.v_skip, self.v_sat = scalar(), scalar(), scalar()
    self._cs: dict = {}  # The policy step's imagined windows, for the critic fit.

    def compiled(fn):
      return torch.compile(fn, disable=not on_gpu)

    self._wm_rollout_c = compiled(self._wm_rollout)
    self._wm_err_c = compiled(self._wm_err)
    self._imag_step_c = compiled(self._imag_step)
    self._reward_term_c = compiled(self._reward_term)
    self._critic_input_c = compiled(self._critic_input)
    self._wm_norm_data_c = compiled(self._wm_norm_data)
    self._gae_targets_c = compiled(self._gae_targets)
    self._critic_loss_c = compiled(self._critic_loss)
    self._obs_c = compiled(self.mdp.obs)
    self._goal_c = compiled(self._goal)
    self.wm_update_g = Graphed(self.wm_update, lambda: True)
    self.policy_update_g = Graphed(
      self.policy_update, lambda: self.pi_avg is None or self.ema_started
    )

  # ------------------------------------------------------------------ sparse5
  def fit_kp2q(self, seed: int = 0) -> None:
    """sparse5: fit ``kp2q`` to predict ``q_ref(f+1) - q0`` on all library frames
    but a held-out 5 %, and freeze it in the policy. A run that starts from a
    checkpoint takes it from there instead."""
    if not self.kp_skip:
      return
    cfg, motion, dev, K = self.cfg, self.motion, self.device, self.K
    q0 = self.core.default_q
    g = torch.Generator(device=dev).manual_seed(seed)
    perm = torch.randperm(motion.num_frames, device=dev, generator=g)
    n_val = motion.num_frames // 20
    val, train = perm[:n_val], perm[n_val:]

    def data(f):
      x = self.pi.kp_input(motion.goal(f, K), motion.q[f] - q0)
      return x, motion.q[motion.future_frames(f, K)[:, 0]] - q0

    def draw(n: int):
      return train[torch.randint(len(train), (n,), device=dev, generator=g)]

    with torch.no_grad():
      x0, _ = data(draw(65536))
      mu, sd = x0.mean(0), x0.std(0).clamp(min=1e-3)
    net = networks.mlp(mu.numel(), cfg.kp_hidden, self.J).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    t0 = time.time()
    for step in range(cfg.kp_steps):
      for group in opt.param_groups:
        group["lr"] = 1e-3 * 0.5 * (1 + math.cos(math.pi * step / cfg.kp_steps))
      with torch.no_grad():
        x, y = data(draw(8192))
      loss = ((net((x - mu) / sd) - y) ** 2).mean()
      opt.zero_grad(set_to_none=True)
      loss.backward()
      opt.step()
    with torch.no_grad():
      se, se0 = torch.zeros(self.J, device=dev), torch.zeros(self.J, device=dev)
      for s in range(0, len(val), 65536):
        x, y = data(val[s : s + 65536])
        se += ((net((x - mu) / sd) - y) ** 2).sum(0)
        se0 += (y**2).sum(0)
    rms = (se / max(len(val), 1)).sqrt()
    rms0 = (se0 / max(len(val), 1)).sqrt()
    print(
      f"[INFO] kp2q fit in {time.time() - t0:.0f} s: held-out joint RMS "
      f"{float(rms.mean()):.4f} rad (max {float(rms.max()):.4f}; default pose "
      f"{float(rms0.mean()):.4f})",
      flush=True,
    )
    self.pi.kp2q.load_from(net, mu, sd)  # The Polyak average starts from the policy.

  # ------------------------------------------------------------------ schedule
  def set_lr(self, lr: float, pi_mult: float) -> None:
    set_lr(self.opt_wm, lr)
    set_lr(self.opt_v, lr)
    set_lr(self.opt_pi, lr * pi_mult)

  # ------------------------------------------------------------------ collection
  def _goal(self, f):
    return self.motion.goal(f, self.K)

  def _wm_norm_data(self, S0, S1, a, a_prev, xi):
    return (
      self.wm.inputs(S0, a, a_prev, self.layout.normalize(xi)),
      self.wm.targets(S0, S1),
      WorldModel.increments(S0, S1),
    )

  @torch.no_grad()
  def collect_step(self) -> dict[str, torch.Tensor]:
    """One environment step with the live policy; the transition goes to the
    replay buffer and the normalizers."""
    core, pi, wm = self.core, self.pi, self.wm
    S, f, xi, a_prev, ep_step = core.snapshot()
    o = self.mdp.add_noise(self._obs_c(S, a_prev, xi, f))
    fresh = (ep_step == 0)[:, None, None]
    hist = self.obs_hist
    hist = torch.where(
      fresh, o.unsqueeze(1).expand_as(hist), torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
    )
    g = self._goal_c(f)
    pi.obs_norm.update(o)
    pi.goal_norm.update(g)
    a = pi(hist, g)
    if self.cfg.action_noise > 0:
      a = a + self.cfg.action_noise * torch.randn_like(a)
    out = core.step(torch.clamp(a, -20, 20))
    self.buffer.add(out)
    wm_in, wm_out, wm_inc = self._wm_norm_data_c(
      unflatten_state(out["s"]),
      unflatten_state(out["s1"]),
      out["a"],
      out["a_prev"],
      out["xi"],
    )
    wm.in_norm.update(wm_in)
    wm.out_norm.update(wm_out)
    wm.inc_norm.update(wm_inc)
    self.obs_hist = hist
    return out

  # ------------------------------------------------------------------ world model
  def _wm_rollout(self, s, a, a_prev, xi):
    S = unflatten_state(s[:, 0])
    preds = []
    for j in range(self.cfg.wm_window):
      S = self.wm.step(S, a[:, j], a_prev[:, j], self.layout.normalize(xi[:, j]))
      preds.append(S)
    return tuple(torch.stack([p[i] for p in preds], 1) for i in range(6))

  def _wm_err(self, S_hat, s1, mask):
    std = torch.maximum(self.wm.inc_norm.std(), self.err_floor)
    e = (WorldModel.state_error(S_hat, unflatten_state(s1)) / std) ** 2
    e = e.mean(-1)
    return (e * mask).sum() / s1.shape[0], e[:, -1]

  def _mirror_windows(self, w: dict, n: int) -> dict:
    """The first ``n`` windows replaced by their mirror images."""
    mirror = self.mirror

    def state(x):
      return flatten_state(mirror.state(unflatten_state(x)))

    out = dict(w)
    for k, fn in (
      ("s", state),
      ("s1", state),
      ("a", mirror.joints),
      ("a_prev", mirror.joints),
      ("xi", mirror.xi),
    ):
      out[k] = torch.cat((fn(w[k][:n]), w[k][n:]))
    return out

  def wm_update(self):
    cfg, wm = self.cfg, self.wm
    w = self.buffer.sample_windows(cfg.wm_batch, cfg.wm_window)
    if self.mirror is not None:
      w = self._mirror_windows(w, int(cfg.wm_batch * cfg.wm_mirror))
    S_hat = self._wm_rollout_c(w["s"], w["a"], w["a_prev"], w["xi"])
    loss, e_last = self._wm_err_c(S_hat, w["s1"], w["mask"])
    self.opt_wm.zero_grad(set_to_none=True)
    loss.backward()
    gn = nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
    if cfg.wm_guard > 0:
      # Skip an update whose loss is far above its running mean (or not finite).
      value = loss.detach()
      ok = (
        torch.isfinite(value)
        & torch.isfinite(gn)
        & ((self.wm_ema <= 0) | (value < cfg.wm_guard * self.wm_ema))
      )
      self.wm_skip.add_((~ok).float())
      ema = torch.where(self.wm_ema > 0, 0.99 * self.wm_ema + 0.01 * value, value)
      self.wm_ema.copy_(torch.where(ok, ema, self.wm_ema))
      for p in wm.parameters():
        if p.grad is not None:
          p.grad.copy_(torch.where(ok, p.grad, 0.0))
      self.opt_wm.step(ok=ok)
    else:
      self.opt_wm.step()
    m = w["mask"][:, -1]
    return (
      loss.detach() / cfg.wm_window,
      (e_last.detach() * m).sum() / m.sum().clamp(min=1),
    )

  # ------------------------------------------------------------------ imagination
  def _imag_step(self, S, o_hist, a_prev, f, xi, xi_n, g, z):
    a = self.pi(o_hist, g, z)
    S1 = self.wm.step(S, a, a_prev, xi_n)
    f1 = f + 1
    o1 = self.mdp.add_noise(self.mdp.obs(S1, a, xi, f1))
    return S1, a, torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1), f1

  def _imag_goals(self, f):
    """Goals of the reference frames ``f .. f + H`` (they do not depend on the
    imagined states) and the motion latents of the first ``H``, each as one pass."""
    H = self.HZ
    fs = (f.unsqueeze(0) + torch.arange(H + 1, device=f.device).unsqueeze(1)).flatten()
    G = self._goal_c(fs).view(H + 1, f.shape[0], -1)
    return G, self.pi.encode(G[:H].flatten(0, 1)).view(H, f.shape[0], -1)

  def _reward_term(self, S, f, a, a_prev):
    return (
      self.mdp.reward(S, f, a, a_prev, w_contact=self.cfg.contact_reward),
      self.mdp.soft_termination(S, f),
    )

  def _critic_input(self, S, f, xi_n, g):
    return torch.cat((self.mdp.critic_features(S, f, xi_n), g), -1)

  def _clip_v(self, v):
    c = self.cfg.v_clip
    return v.clamp(-c, c) if c > 0 else v

  def value(self, x):
    """The critic's value, clipped."""
    return self._clip_v(self.critic(x))

  def _critic_loss(self, x, y):
    if self.cfg.v_clip_raw:
      return ((self.critic(x) - y) ** 2).mean()
    return ((self.value(x) - y) ** 2).mean()

  def _gae_targets(self, v, rews, dones):
    """GAE(lambda) returns over the imagined transitions; ``v``: (H + 1, B)."""
    cfg = self.cfg
    R = v[-1]
    targets = []
    for t in range(self.HZ - 1, -1, -1):
      R = rews[t] + cfg.gamma * (1 - dones[t]) * (
        (1 - cfg.lam) * v[t + 1] + cfg.lam * R
      )
      targets.append(R)
    return torch.stack(targets[::-1])

  def sample_valid_starts(self, batch: int):
    """Imagination starts with ``H`` reference frames ahead. Fixed-size selection
    without reading the valid count on the host; with the allocation, ``batch``
    starts without replacement with probability ~ target share / data share of
    their group (Gumbel top-k)."""
    lp = self.alloc is not None
    s, h = self.buffer.sample_starts((4 if lp else 2) * batch, self.Hh)
    f = s["f"]
    ok = f + self.HZ <= self.motion.end_of(f)
    if lp:
      u = torch.rand(f.shape, device=f.device).clamp(1e-20, 1 - 1e-7)
      gumbel = -torch.log(-torch.log(u))
      key = torch.where(
        ok, self.alloc.start_weight(f).log() + gumbel, torch.full_like(gumbel, -1e9)
      )
      idx = torch.topk(key, batch).indices
      idx = torch.where(ok[idx], idx, idx[0])
    else:
      order = torch.sort((~ok).to(torch.uint8), stable=True).indices
      j = torch.arange(batch, device=f.device)
      nv = ok.sum().clamp(min=1)
      idx = order[torch.where(j < nv, j, j % nv)]
    return {k: v[idx] for k, v in s.items()}, {k: v[idx] for k, v in h.items()}

  @torch.no_grad()
  def real_returns(self, s, xi_n):
    """Self-imitation: the discounted return the simulator recorded over the
    ``H`` transitions from each start (the training reward recomputed on the
    recorded states, which are stored without the contact term), bootstrapped
    with the critic if the episode did not end. Returns (B,) returns, (B,) 1
    where the whole window is recorded, (B, J) the recorded action at the start."""
    H, dev = self.HZ, self.device
    w, ok = self.buffer.forward_from(
      s["age"], s["env"], H, ("s1", "a", "a_prev", "f", "done")
    )
    B = ok.shape[0]
    S1 = unflatten_state(w["s1"].flatten(0, 1))
    r, _ = self._reward_term_c(
      S1, (w["f"] + 1).flatten(), w["a"].flatten(0, 1), w["a_prev"].flatten(0, 1)
    )
    alive = torch.cumprod(1 - w["done"].float(), 0)
    c_t = torch.cat((torch.ones(1, B, device=dev), alive[:-1]), 0)
    disc = self.cfg.gamma ** torch.arange(H, device=dev, dtype=torch.float32).unsqueeze(
      -1
    )
    f_end = w["f"][-1] + 1
    x_end = self._critic_input_c(
      unflatten_state(w["s1"][-1]), f_end, xi_n, self._goal_c(f_end)
    )
    G = (disc * c_t * r.view(H, B)).sum(0) + self.cfg.gamma**H * alive[-1] * self.value(
      x_end
    )
    return G, ok.float(), w["a"][0]

  # ------------------------------------------------------------------ policy
  def _gated_step(self, opt, gn) -> None:
    """Skip a non-finite update without a host read: zero the gradients on the
    device and gate the optimizer step."""
    finite = torch.isfinite(gn)
    self.nonfinite.add_((~finite).long())
    for p in self.pi.parameters():
      if p.grad is not None:
        p.grad.copy_(torch.where(finite, p.grad, 0.0))
    opt.step(ok=finite)

  @torch.no_grad()
  def _ema_update(self) -> None:
    if not self.ema_started:  # The first update starts the average at the policy.
      self.pi_avg.load_state_dict(self.pi.state_dict())
      self.ema_started = True
      return
    avg = list(self.pi_avg.parameters()) + list(self.pi_avg.buffers())
    live = [t.detach() for t in list(self.pi.parameters()) + list(self.pi.buffers())]
    torch._foreach_lerp_(avg, live, 1 - self.cfg.pi_ema)

  def _value_grad_targets(self, Ss, r, d, c_t, v_boot, S_all, f_all, A_flat, Ap_flat):
    """``grad_{S_k} G_k`` for ``k = 1..H-1``, ``G_k`` the imagined return from
    ``S_k`` bootstrapped with ``V(S_H)``: the BPTT state gradients of the policy
    loss (retained on ``Ss``) minus the direct terms of the reward and soft
    termination at ``S_k`` (they belong to the step into ``S_k``), over
    ``gamma^k c_k``. Returns the state-shaped targets ((H-1) B rows) and a mask."""
    H, B = r.shape
    n = (H - 1) * B
    gamma = self.cfg.gamma
    with torch.no_grad():
      G, Gs = v_boot.detach().float(), []
      for t in range(H - 1, 0, -1):
        G = r[t].detach() + gamma * (1 - d[t].detach()) * G
        Gs.append(G)
      Gk = torch.stack(Gs[::-1])  # G_1 .. G_{H-1}
      ct = c_t.detach()
      disc = gamma ** torch.arange(H, device=r.device, dtype=torch.float32).unsqueeze(
        -1
      )
      w_r = (disc * ct)[:-1].flatten()  # Reward at S_{t+1}: gamma^t c_t.
      w_d = (gamma * disc * ct)[:-1].flatten() * Gk.flatten()
      ck = (disc * ct)[1:]  # gamma^k c_k
    S_leaf = tuple(x[:n].detach().requires_grad_() for x in S_all)
    rl, dl = self._reward_term_c(
      S_leaf, f_all[:n], A_flat[:n].detach(), Ap_flat[:n].detach()
    )
    loc = torch.autograd.grad((w_r * rl - w_d * dl).sum(), S_leaf, allow_unused=True)
    out = []
    for i in range(6):
      cs = torch.stack(
        [
          Ss[k][i].grad if Ss[k][i].grad is not None else torch.zeros_like(Ss[k][i])
          for k in range(H - 1)
        ]
      )
      cs = -B * cs.flatten(0, 1) - (loc[i] if loc[i] is not None else 0)
      out.append(cs / ck.flatten().clamp(min=1e-3).view(-1, *[1] * (cs.dim() - 1)))
    return tuple(out), (ct[1:] > 0.5).float().flatten()

  def policy_step(self):
    cfg, HZ, B = self.cfg, self.HZ, self.cfg.pi_batch
    mdp, pi = self.mdp, self.pi
    s, h = self.sample_valid_starts(B)
    S = unflatten_state(s["s"])
    xi, f, a_prev = s["xi"], s["f"], s["a_prev"]
    xi_n = self.layout.normalize(xi)
    with torch.no_grad():
      o_hist = self._obs_c(unflatten_state(h["s"]), h["a_prev"], h["xi"], h["f"])
    o_hist = mdp.add_noise(o_hist)
    _set_requires_grad(self.wm, False)
    _set_requires_grad(self.critic, False)
    G_all, Z_all = self._imag_goals(f)
    g0, g = G_all[0], G_all[HZ]
    S0 = S
    Ss, As, Aps, Fs = [], [], [], []
    for t in range(HZ):
      Aps.append(a_prev)
      S, a_prev, o_hist, f = self._imag_step_c(
        S, o_hist, a_prev, f, xi, xi_n, G_all[t], Z_all[t]
      )
      Ss.append(S), As.append(a_prev), Fs.append(f)

    def flat(xs):
      return torch.stack(xs).flatten(0, 1)  # (H * B, ...)

    S_all = tuple(flat([St[i] for St in Ss]) for i in range(6))
    f_all = flat(Fs)
    A_flat, Ap_flat = flat(As), flat(Aps)
    r, d = self._reward_term_c(S_all, f_all, A_flat, Ap_flat)
    r, d = r.view(HZ, B), d.view(HZ, B)
    v_boot = self.value(self._critic_input_c(S, f, xi_n, g))
    J, c_t, c = actor_objective(r, d, v_boot, cfg.gamma)
    r_sum = (c_t * r).detach().sum(0)
    rews, dones = r.detach(), d.detach()
    loss = -J.mean()
    if cfg.sil > 0:
      G_rec, rec_ok, a_rec = self.real_returns(s, xi_n)
      with torch.no_grad():
        A = (G_rec - self.value(self._critic_input_c(S0, s["f"], xi_n, g0))) * rec_ok
        self.sil_diag[0].copy_((A > 0).float().sum() / rec_ok.sum().clamp(min=1))
        wgt = torch.clamp(A / (A.abs().mean() + 1e-6), 0, cfg.sil_wmax)
      l_sil = (wgt * (((As[0] - a_rec) * self.alpha) ** 2).mean(-1)).mean()
      loss = loss + cfg.sil * l_sil
      self.sil_diag[1].copy_(l_sil.detach())
    if self.kp_aux > 0:
      # The latent of the start frame predicts the goal frames' joint positions.
      q_goal = self.motion.q[self.motion.future_frames(s["f"], self.K)]
      q_hat = pi.aux(Z_all[0])
      l_kp = ((q_hat - (q_goal - self.core.default_q).flatten(1)) ** 2).mean()
      loss = loss + self.kp_aux * l_kp
      self.kp_diag[0].copy_(l_kp.detach().sqrt())
    gc_on = cfg.v_gcons > 0
    if gc_on:
      for St in Ss[:-1]:
        for x in St:
          x.retain_grad()
    self.opt_pi.zero_grad(set_to_none=True)
    loss.backward()
    gc = None
    if gc_on:
      gc = self._value_grad_targets(
        Ss, r, d, c_t, v_boot, S_all, f_all, A_flat, Ap_flat
      )
    gn = nn.utils.clip_grad_norm_(pi.parameters(), 1.0)
    if cfg.pi_clip_value > 0:
      nn.utils.clip_grad_value_(pi.parameters(), cfg.pi_clip_value)
    self._gated_step(self.opt_pi, gn)
    if self.pi_avg is not None:
      self._ema_update()
    _set_requires_grad(self.wm, True)
    _set_requires_grad(self.critic, True)
    self._cs = {
      "S0": S0,
      "Ss": [tuple(x.detach() for x in St) for St in Ss],
      "f0": s["f"],
      "Fs": Fs,
      "G_all": G_all,
      "xi_n": xi_n,
      "rews": rews,
      "dones": dones,
      "gc": gc,
    }
    return loss.detach(), (r_sum / HZ / 0.1).mean(), gn.detach(), c.mean().detach()

  # ------------------------------------------------------------------ critic
  def _gc_scale(self, S_c, B):
    """Per-coordinate std of the one-step changes along the imagined windows
    (rotations as rotation vectors)."""
    xs = [x.view(self.HZ + 1, B, *x.shape[1:]) for x in S_c]
    d = (
      xs[0][1:] - xs[0][:-1],
      0.5 * _rot_vee(xs[1][:-1].transpose(-1, -2) @ xs[1][1:]),
      *(x[1:] - x[:-1] for x in xs[2:]),
    )
    return torch.cat([v.flatten(2) for v in d], -1).flatten(0, 1).std(0).clamp(min=1e-6)

  def _gcons_loss(self, S, f, xi_n, g, T, m, scale):
    """Value-gradient consistency on a minibatch of states: a surrogate whose
    parameter gradient is that of the relative squared error of ``grad_s V``
    (double backward through the critic MLP only; the critic-input Jacobian
    enters by central differences along the error's direction), the error and
    the masked mean cosine to the target."""
    critic = self.critic
    S = tuple(x.detach().requires_grad_() for x in S)
    X = self._critic_input_c(S, f, xi_n, g)
    Xl = X.detach().requires_grad_()
    u = torch.autograd.grad(critic(Xl).sum(), Xl, create_graph=True)[0]
    gS = torch.autograd.grad(X, S, grad_outputs=u.detach(), allow_unused=True)
    gS = tuple(
      (x if x is not None else torch.zeros_like(s)).detach().requires_grad_()
      for x, s in zip(gS, S, strict=True)
    )
    R = S[1].detach()
    zt = _gc_coords(T, R, scale)
    diff = _gc_coords(gS, R, scale) - zt
    msum = m.sum().clamp(min=1)
    den = (m * (zt**2).sum(-1)).sum() / msum
    err = (m * (diff**2).sum(-1)).sum() / msum / den.clamp(min=1e-12)
    e = torch.autograd.grad(err, gS)
    with torch.no_grad():
      eps = 0.05 / _gc_coords(e, R, 1 / scale).norm(dim=-1).clamp(min=1e-12)

      def shift(sign):
        return tuple(
          x + sign * eps.view(-1, *[1] * (x.dim() - 1)) * ex
          for x, ex in zip(S, e, strict=True)
        )

      Je = (
        self._critic_input_c(shift(1), f, xi_n, g)
        - self._critic_input_c(shift(-1), f, xi_n, g)
      ) / (2 * eps.unsqueeze(-1))
      zg = diff + zt
      cos = (
        m * (zg * zt).sum(-1) / (zg.norm(dim=-1) * zt.norm(dim=-1)).clamp(min=1e-12)
      ).sum() / msum
    return (u * Je).sum(), err.detach(), cos, den.detach()

  def critic_fit(self):
    """GAE(lambda) targets over the imagined transitions of the last policy
    step; minibatch fit of the critic."""
    cfg, HZ, critic = self.cfg, self.HZ, self.critic
    cs = self._cs
    S0, Ss, Fs, G_all, xi_n = cs["S0"], cs["Ss"], cs["Fs"], cs["G_all"], cs["xi_n"]
    rews, dones = cs["rews"], cs["dones"]
    B = S0[0].shape[0]
    with torch.no_grad():
      S_c = tuple(
        torch.cat((S0[i].unsqueeze(0), torch.stack([St[i] for St in Ss])), 0).flatten(
          0, 1
        )
        for i in range(6)
      )
      f_c = torch.cat((cs["f0"].unsqueeze(0), torch.stack(Fs)), 0).flatten()
      g_c = G_all.flatten(0, 1)
      xi_c = xi_n.unsqueeze(0).expand(HZ + 1, -1, -1).flatten(0, 1)
      X = self._critic_input_c(S_c, f_c, xi_c, g_c).view(HZ + 1, B, -1)
    critic.norm.update(X)
    with torch.no_grad():
      v_raw = critic(X)
      if cfg.v_clip > 0:
        self.v_sat.mul_(0.98).add_(0.02 * (v_raw.abs() > cfg.v_clip).float().mean())
      if cfg.v_clip_raw:
        targets = self._clip_v(self._gae_targets_c(v_raw, rews, dones))
      else:
        targets = self._gae_targets_c(self._clip_v(v_raw), rews, dones)
    Xf, Yf = X[:-1].reshape(-1, X.shape[-1]), targets.reshape(-1)
    n = Xf.shape[0]
    mb = n // cfg.critic_minibatches
    gc_on = cfg.v_gcons > 0
    if gc_on:
      gc_T, gc_m = cs["gc"]
      gc_scale = self._gc_scale(S_c, B)
      gc_S = tuple(x[B : HZ * B] for x in S_c)  # S_1 .. S_{H-1}
      gc_f, gc_xi, gc_g = f_c[B : HZ * B], xi_c[B : HZ * B], g_c[B : HZ * B]
      gc_n = min(cfg.v_gcons_n, gc_m.shape[0])
    v_loss = torch.zeros((), device=self.device)
    for ep in range(cfg.critic_epochs):
      perm = torch.randperm(n, device=self.device)
      for i in range(cfg.critic_minibatches):
        idx = perm[i * mb : (i + 1) * mb]
        v_loss = self._critic_loss_c(Xf[idx], Yf[idx])
        v_tot = v_loss
        if gc_on and ep < cfg.v_gcons_epochs:
          gi = torch.randint(0, gc_m.shape[0], (gc_n,), device=self.device)
          sur, gc_err, gc_cos, gc_den = self._gcons_loss(
            tuple(x[gi] for x in gc_S),
            gc_f[gi],
            gc_xi[gi],
            gc_g[gi],
            tuple(x[gi] for x in gc_T),
            gc_m[gi],
            gc_scale,
          )
          v_tot = v_tot + cfg.v_gcons * sur
          self.gc_diag[0].copy_(gc_err)
          self.gc_diag[1].copy_(gc_cos)
          self.gc_diag[2].copy_(gc_den)
        self.opt_v.zero_grad(set_to_none=True)
        v_tot.backward()
        vgn = nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        if cfg.v_guard > 0:
          value = v_loss.detach()
          ok = (
            torch.isfinite(value)
            & torch.isfinite(vgn)
            & ((self.v_ema <= 0) | (value < cfg.v_guard * self.v_ema))
          )
          self.v_skip.add_((~ok).float())
          ema = torch.where(self.v_ema > 0, 0.99 * self.v_ema + 0.01 * value, value)
          self.v_ema.copy_(torch.where(ok, ema, self.v_ema))
          self.opt_v.gflat.copy_(torch.where(ok, self.opt_v.gflat, 0.0))
          self.opt_v.step(ok=ok)
        else:
          self.opt_v.step()
    return (v_loss.detach(),)

  def policy_update(self):
    pl, ir, gn, surv = self.policy_step()
    (vl,) = self.critic_fit()
    return pl, vl, ir, gn, surv

  # ------------------------------------------------------------------ checkpoints
  def deployed_policy(self) -> Policy:
    """The policy that evaluation and export use: the Polyak average once started."""
    return self.pi_avg if self.pi_avg is not None and self.ema_started else self.pi

  def state_dict(self) -> dict:
    return {
      "wm": self.wm.state_dict(),
      "pi": self.deployed_policy().state_dict(),
      "pi_live": self.pi.state_dict(),
      "critic": self.critic.state_dict(),
      "opt_wm": self.opt_wm.state_dict(),
      "opt_pi": self.opt_pi.state_dict(),
      "opt_v": self.opt_v.state_dict(),
      "ema_started": self.ema_started,
      "guards": {
        "wm_ema": self.wm_ema.clone(),
        "v_ema": self.v_ema.clone(),
        "v_sat": self.v_sat.clone(),
      },
    }

  def load_state_dict(self, sd: dict, optimizers: bool = True) -> None:
    """``optimizers=False``: networks only (fine-tuning from another run)."""
    self.wm.load_state_dict(sd["wm"])
    self.pi.load_state_dict(sd.get("pi_live", sd["pi"]))
    if "critic" in sd:
      self.critic.load_state_dict(sd["critic"])
    if self.pi_avg is not None:
      self.pi_avg.load_state_dict(sd["pi"])
      self.ema_started = True
    if optimizers:
      self.opt_wm.load_state_dict(sd["opt_wm"])
      self.opt_pi.load_state_dict(sd["opt_pi"])
      self.opt_v.load_state_dict(sd["opt_v"])
      for k, v in sd.get("guards", {}).items():
        getattr(self, k).copy_(v.to(self.device))
