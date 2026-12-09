"""EVT tracking task for the PartyMimic recipe.

Robot model, control parameters, domain randomization, actuator delay and reset
noise are those of ``SuperMimic-GenCoord-EVT``. The recipe's reward, termination
and reset sampling replace the tracking task's: a step is labeled against the
next reference frame, an episode ends when it reaches the clip's last frame, and
the observation groups the learner does not read are dropped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import log
from typing import cast

import mjlab.envs.mdp as mdp
import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers import (
  EventTermCfg,
  ObservationGroupCfg,
  ObservationTermCfg,
  RewardTermCfg,
  TerminationTermCfg,
)
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg

from supermimic.party.core import PartyCore, PartyEnvParams
from supermimic.tasks.evt_env_cfgs import gencoord_evt_env_cfg


class PartyMotionCommand(MotionCommand):
  cfg: PartyMotionCommandCfg

  def __init__(self, cfg: PartyMotionCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    if abs(env.step_dt - 0.02) > 1e-9:
      raise ValueError("the PartyMimic recipe expects a 50 Hz control rate")
    self.party = PartyCore(cfg.party, env, self)
    # The recipe's joint velocities are central differences of the joint
    # positions; computing them on demand frees 40 % of the library's memory.
    self.motion.joint_vel = self.party.motion.qd
    if torch.cuda.is_available():
      # The library statistics leave gigabytes of cached blocks; the simulator
      # allocates outside torch and cannot use them.
      torch.cuda.empty_cache()

  def _external_sampling(self, env_ids: torch.Tensor) -> torch.Tensor:
    frames = self.party.sampler.sample(env_ids)
    probs = self.party.sampler.probs
    peak, idx = probs.max(0)
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum()
    self.metrics["sampling_entropy"][:] = entropy / log(len(probs))
    self.metrics["sampling_top1_prob"][:] = peak
    self.metrics["sampling_top1_bin"][:] = idx.float() / len(probs)
    return frames


@dataclass(kw_only=True)
class PartyMotionCommandCfg(MotionCommandCfg):
  party: PartyEnvParams = field(default_factory=PartyEnvParams)

  def build(self, env: ManagerBasedRlEnv) -> PartyMotionCommand:
    return PartyMotionCommand(self, env)


def party_core(env: ManagerBasedRlEnv, command_name: str = "motion") -> PartyCore:
  return cast(PartyMotionCommand, env.command_manager.get_term(command_name)).party


def fall(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
  return party_core(env, command_name).fall()


def clip_end(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
  return party_core(env, command_name).clip_end()


def tracking_reward(
  env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
  return party_core(env, command_name).reward()


def record_step(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, command_name: str = "motion"
) -> None:
  """Step events run after rewards and terminations, before the auto-reset."""
  party_core(env, command_name).record()


def party_evt_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = gencoord_evt_env_cfg(play)
  motion = cast(MotionCommandCfg, cfg.commands["motion"])
  fields = {
    name: getattr(motion, name)
    for name in MotionCommandCfg.__dataclass_fields__
    if MotionCommandCfg.__dataclass_fields__[name].init
  }
  if not play:
    fields["sampling_mode"] = "external"
  cfg.commands["motion"] = PartyMotionCommandCfg(**fields)
  # The learner reads simulator states directly; one cheap group keeps the
  # observation manager and the environment wrapper working.
  cfg.observations = {
    "actor": ObservationGroupCfg(
      terms={"actions": ObservationTermCfg(func=mdp.last_action)},
      concatenate_terms=True,
      enable_corruption=False,
    )
  }
  cfg.rewards = {"tracking": RewardTermCfg(func=tracking_reward, weight=1.0)}
  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "motion_end": TerminationTermCfg(func=clip_end, time_out=True),
    "fall": TerminationTermCfg(func=fall),
  }
  cfg.events["party_step"] = EventTermCfg(func=record_step, mode="step")
  # The solver budget the EVT runs of this repository train with (run.bash).
  cfg.sim.mujoco.iterations = 20
  cfg.sim.mujoco.ls_iterations = 40
  return cfg
