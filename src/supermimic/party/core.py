"""The PartyMimic MDP on a running mjlab tracking environment.

``PartyCore`` lives on the motion command term. It reads simulator states as the
tuple ``S``, labels every transition with the recipe's reward and termination
against the *next* reference frame, records the transition before the ended
episodes are reset, and owns the reset distribution. The environment's
termination, reward and step-event terms in ``tasks/party_env_cfgs.py`` call
into it, so one ``env.step`` produces one replay row in ``PartyCore.out``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
import tyro

from supermimic.party.cover import Cover
from supermimic.party.kinematics import Kinematics
from supermimic.party.mdp import MAX_STEP_REWARD, MDP, NoiseCfg, RewardCfg
from supermimic.party.motion import CONTROL_DT, PartyMotion
from supermimic.party.rotations import mv3, quat_to_mat
from supermimic.party.sampler import ResetSampler
from supermimic.sim_context import CoMOffsetSpec, EncoderBiasSpec, FootFrictionSpec

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.tracking.mdp.commands import MotionCommand


@dataclass
class PartyEnvParams:
  """What the environment side of the recipe needs; ``train.py`` fills it from
  the runner configuration before the environment is built."""

  std_scale: float = 0.45
  """Scale of the position and orientation reward kernel widths."""
  wrist_payload: float = 2.0
  """Maximum additional mass in kg per wrist, sampled once per environment."""
  payload_p0: float = 0.25
  """Probability that both wrists are unloaded."""
  wrist_kernel: float = 0.5
  """Weight of the additional wrist position reward."""
  wrist_std_mult: float = 0.5
  """Wrist kernel width relative to the scaled body position width."""
  gamma: tyro.conf.Suppress[float] = 0.99
  """Set from the learner's discount."""
  fail_reset: float = 0.3
  """Share of resets one bin before recent termination points."""
  div_k: int = 24
  """k-means clusters of the bins behind the diversity floor (0: by duration)."""
  div_tau: float = 0.0
  alloc: bool = True
  """Cluster allocation (Cover) of resets and imagination starts."""
  alloc_lambda: float = 0.15
  alloc_last: bool = True
  alloc_seg: int = 16
  cover_clusters: int = 24
  cover_m: int = 8
  cover_cap: float = 0.2
  cover_maint: float = 0.5
  cover_decay: float = 0.995
  cover_win: int = 100_000_000
  cover_start: int = 0
  cover_prior: bool = True
  motion_prior: str = ""
  """Per-clip feasibility and root angular speed (PartyMimic tools/motion_prior.py)."""
  seed: tyro.conf.Suppress[int] = 0
  """Set from the runner's seed."""
  feet: tuple[str, str] = ("ankle_roll_l_link", "ankle_roll_r_link")
  keypoints: tuple[str, ...] = (
    "waist_pitch_link",
    "wrist_roll_l_link",
    "wrist_roll_r_link",
    "ankle_roll_l_link",
    "ankle_roll_r_link",
  )
  """Head / torso, left wrist, right wrist, left ankle, right ankle."""
  contact_height: float = 0.07
  noise: NoiseCfg = field(default_factory=NoiseCfg)


class XiLayout:
  """Sim context with optional left/right payloads, hidden from the actor."""

  def __init__(self, env: ManagerBasedRlEnv, wrist_payload: float = 0.0):
    self.env = env
    self._friction, self._com, self._bias = (
      FootFrictionSpec(),
      CoMOffsetSpec(),
      EncoderBiasSpec(),
    )
    (lo, hi) = self._friction.bind(env)[0]
    self._com.bind(env)
    half = [(b - a) / 2 for a, b in self._bias.bind(env)]
    j = len(half)
    self.slices = {
      "friction": slice(0, 1),
      "joint_offset": slice(1, 1 + j),
      "com": slice(1 + j, 4 + j),
    }
    self.dim = 4 + j
    device = env.device
    center = [(lo + hi) / 2] + [0.0] * (j + 3)
    scale = [max((hi - lo) / 2, 1e-6)] + [max(h, 1e-6) for h in half] + [0.05] * 3
    self.payload = None
    if wrist_payload > 0:
      self.slices["payload"] = slice(self.dim, self.dim + 2)
      self.dim += 2
      center.extend([wrist_payload / 2] * 2)
      scale.extend([wrist_payload / 2] * 2)
      self.payload = torch.zeros(env.num_envs, 2, device=device)
    self.center = torch.tensor(center, device=device)
    self.scale = torch.tensor(scale, device=device)
    self._default_com: torch.Tensor | None = None

  def read(self) -> torch.Tensor:
    """Raw per-env context (num_envs, dim)."""
    env = self.env
    if self._default_com is None:
      self._default_com = env.sim.get_default_field("body_ipos")[self._com._body_id]
    n = env.num_envs
    parts = [
      self._friction.read(env).expand(n, -1),
      -self._bias.read(env),
      (self._com.read(env) - self._default_com).expand(n, -1),
    ]
    if self.payload is not None:
      parts.append(self.payload)
    return torch.cat(parts, -1)

  def normalize(self, xi: torch.Tensor) -> torch.Tensor:
    return (xi - self.center) / self.scale


class PartyCore:
  def __init__(
    self, params: PartyEnvParams, env: ManagerBasedRlEnv, cmd: MotionCommand
  ):
    self.params, self.env, self.cmd = params, env, cmd
    device = env.device
    self.robot = robot = cmd.robot
    model = env.cfg.scene.entities[cmd.cfg.entity_name].spec_fn().compile()
    self.model = model
    self.joint_names = tuple(robot.joint_names)
    self.kin = Kinematics(model, self.joint_names, cmd.cfg.body_names, device)
    self.motion = PartyMotion(cmd.motion, self.kin, params.keypoints, device)
    self.layout = XiLayout(env, params.wrist_payload)
    self.default_q = robot.data.default_joint_pos[0].clone()
    feet = [cmd.cfg.body_names.index(b) for b in params.feet]
    self.mdp = MDP(
      self.kin,
      self.motion,
      self.default_q,
      self.layout.dim,
      feet,
      params.contact_height,
      RewardCfg().scaled(params.std_scale, params.wrist_kernel, params.wrist_std_mult),
      params.noise,
    )
    self.motion.set_ref_contact(feet)
    self.sampler = ResetSampler(
      self.motion,
      env.num_envs,
      device,
      gamma=params.gamma,
      fail_reset=params.fail_reset,
      div_k=params.div_k,
      div_tau=params.div_tau,
    )
    self.alloc: Cover | None = None
    if params.alloc:
      self.alloc = Cover(
        self.motion,
        device,
        prior=params.motion_prior,
        m=params.cover_m,
        cap=params.cover_cap,
        maint=params.cover_maint,
        decay=params.cover_decay,
        win=params.cover_win,
        start=params.cover_start,
        use_prior=params.cover_prior,
        seed=params.seed,
        n_clusters=params.cover_clusters,
        seg=params.alloc_seg,
        r_max=MAX_STEP_REWARD,
        floor_bins=self.sampler.div_p,
      )
      self.sampler.alloc = self.alloc
      self.sampler.alloc_lambda = params.alloc_lambda
      self.sampler.alloc_last = params.alloc_last
    on_gpu = torch.device(device).type == "cuda"
    # FK and rotations are thousands of tiny kernels per control step otherwise.
    self.log_wrists = params.wrist_payload > 0 or params.wrist_kernel > 0
    self._reward = torch.compile(self._sim_reward, disable=not on_gpu)
    self._termination = torch.compile(self.mdp.termination, disable=not on_gpu)
    idx = robot.indexing
    self._root_q, self._root_v = idx.free_joint_q_adr, idx.free_joint_v_adr
    self._pre: tuple | None = None
    self._label: tuple | None = None
    self.out: dict[str, torch.Tensor] = {}

  # ------------------------------------------------------------------ state
  def read_state(self):
    """The simulator state as the tuple ``S`` and as the flat replay row (from
    qpos / qvel, which are current right after a physics step; derived body
    poses lag one substep)."""
    data = self.env.sim.data
    root_q, root_v = data.qpos[:, self._root_q], data.qvel[:, self._root_v]
    quat = torch.nn.functional.normalize(root_q[:, 3:7], dim=-1)
    quat = quat * torch.where(quat[:, :1] < 0, -1.0, 1.0)  # As flatten_state: w >= 0.
    R = quat_to_mat(quat)
    # Free-joint velocity: world linear velocity, angular velocity in the root frame.
    S = (
      root_q[:, :3] - self.env.scene.env_origins,
      R,
      root_v[:, :3].clone(),
      mv3(R, root_v[:, 3:6]),
      self.robot.data.joint_pos.clone(),
      self.robot.data.joint_vel.clone(),
    )
    return S, torch.cat((S[0], quat, *S[2:]), -1)

  def state(self):
    return self.read_state()[0]

  def frame(self) -> torch.Tensor:
    """The reference frame the current state is aligned with. The motion command's
    ``time_steps`` is the target of the upcoming step, one frame ahead: a reset
    writes the reference state of its start frame and then advances the command."""
    return self.cmd.time_steps - 1

  def snapshot(self):
    """State, reference frame, sim context, previous action and episode step
    before a step; ``step`` stores them as the start of the transition."""
    S, s = self.read_state()
    f = self.frame()
    xi = self.layout.read()
    a_prev = self.env.action_manager.action.clone()
    ep_step = self.env.episode_length_buf.clone()
    self._pre = (s, f, xi, a_prev, ep_step)
    return S, f, xi, a_prev, ep_step

  def step(self, a: torch.Tensor) -> dict[str, torch.Tensor]:
    """One control step of the environment; the transition from the last
    ``snapshot`` (the ended episodes are reset afterwards)."""
    self.env.step(a)
    return self.out

  # ------------------------------------------------------------------ environment terms
  def _sim_reward(self, S, f, a, a_prev):
    if not self.log_wrists:
      return self.mdp.reward(S, f, a, a_prev), None
    r, terms = self.mdp.reward(S, f, a, a_prev, terms=True)
    sq = terms["wrist_sq"]
    return r, torch.stack(
      (sq.mean(-1).sqrt(), *sq.sqrt().unbind(-1), terms["wrist_rew"] / MAX_STEP_REWARD),
      dim=-1,
    )

  def fall(self) -> torch.Tensor:
    """Termination of the step just simulated, against the next reference frame.
    Also labels the transition with its reward. A simulator blow-up ends the
    episode and stays out of the statistics."""
    S1, s1 = self.read_state()
    f1 = self.cmd.time_steps  # Not advanced yet: the frame this step tracked.
    actions = self.env.action_manager
    r, wrist = self._reward(S1, f1, actions.action, actions.prev_action)
    bad = (
      ~(torch.isfinite(s1).all(-1) & torch.isfinite(r))
      | (s1.abs() > 1e3).any(-1)
      | (r.abs() > 1e2)
    )
    self._label = (s1, torch.where(bad, 0.0, r), bad, wrist)
    return self._termination(S1, f1) | bad

  def clip_end(self) -> torch.Tensor:
    """The step reaches the last frame of the clip."""
    f1 = self.cmd.time_steps
    return f1 >= self.motion.end_of(f1)

  def reward(self) -> torch.Tensor:
    """Reward rate of the step (the reward manager multiplies by dt)."""
    assert self._label is not None, "the fall termination term labels the step"
    return self._label[1] / CONTROL_DT

  def record(self) -> None:
    """After the reward and termination of a step, before the resets."""
    if self._pre is None or self._label is None:
      return  # A step that the runner did not start from a snapshot.
    env = self.env
    s, f, xi, a_prev, ep_step = self._pre
    s1, r, bad, wrist = self._label
    term = env.termination_manager.terminated.clone()
    done = env.reset_buf.clone()
    self.out = {
      "s": s,
      "a": env.action_manager.action.clone(),
      "a_prev": a_prev,
      "f": f,
      "s1": torch.where(bad.unsqueeze(-1), s, s1),
      "r": r,
      "term": term,
      "done": done,
      "cut": done,
      "ep_step": ep_step,
      "xi": xi,
    }
    if wrist is not None:
      self.out["wrist"] = torch.where(bad[:, None], 0.0, wrist)
    self.out.update(self.sampler.step(f, ep_step, r, term, done))
    if self.alloc is not None:
      self.alloc.observe(f, r, term)
    self._pre = None
