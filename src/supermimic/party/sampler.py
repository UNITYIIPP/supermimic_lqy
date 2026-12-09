"""Reset distribution over 1 s reference bins (PartyMimic).

``0.5 x diversity floor + 0.4 x softmax(-25 G / G_max) + 0.1 x its running
average``, where ``G`` is the return estimate of the episodes started in a bin
and the floor spreads its share over k-means clusters of the bins' motion
features. A share ``fail_reset`` goes one bin before recent terminations and a
share ``alloc_lambda`` follows the cluster allocation (``Cover``).
"""

from __future__ import annotations

import torch

from supermimic.party.cover import Cover
from supermimic.party.mdp import MAX_STEP_REWARD
from supermimic.party.motion import BIN_FRAMES, PartyMotion


def _bin_ema(
  stat: torch.Tensor, bins: torch.Tensor, x: torch.Tensor, wt: torch.Tensor, old: float
) -> torch.Tensor:
  """One EMA step of the per-bin statistic for every bin that received a sample
  of weight 1; the samples of a bin are averaged first (no host-side selection)."""
  sums = torch.zeros_like(stat).index_add_(0, bins, torch.where(wt > 0, x, 0.0))
  cnt = torch.zeros_like(stat).index_add_(0, bins, wt)
  return torch.where(cnt > 0, old * stat + (1 - old) * sums / cnt.clamp(min=1), stat)


class ResetSampler:
  def __init__(
    self,
    motion: PartyMotion,
    num_envs: int,
    device: str,
    gamma: float = 0.99,
    fail_reset: float = 0.3,
    div_k: int = 24,
    div_tau: float = 0.0,
  ):
    self.motion, self.device, self.gamma, self.fail_reset = (
      motion,
      device,
      gamma,
      fail_reset,
    )
    nb = motion.num_bins
    self.G_max = MAX_STEP_REWARD / (1 - gamma)
    self.bin_G = torch.zeros(nb, device=device)
    self.bin_w_avg = torch.full((nb,), 1.0 / nb, device=device)
    self.bin_fail = torch.zeros(nb, device=device)
    # The uniform share by motion diversity instead of duration: cluster mass
    # ~ (bins in the cluster)^div_tau, uniform inside a cluster.
    self.div_p: torch.Tensor | None = None
    if div_k > 0:
      lab = motion.bin_clusters(div_k)
      n_c = torch.bincount(lab, minlength=div_k).float()
      mass = torch.where(n_c > 0, n_c.clamp(min=1) ** div_tau, torch.zeros_like(n_c))
      self.div_p = (mass / mass.sum())[lab] / n_c[lab]
    prev = torch.arange(nb, device=device) - 1
    same_clip = (prev >= 0) & (motion.bin_clip[prev.clamp(min=0)] == motion.bin_clip)
    self.bin_prev = torch.where(same_clip, prev, prev + 1)
    self.start_bin = torch.zeros(num_envs, dtype=torch.long, device=device)
    self.ep_disc_ret = torch.zeros(num_envs, device=device)
    self.ep_ret = torch.zeros(num_envs, device=device)
    self.alloc: Cover | None = None
    self.alloc_lambda = 0.0
    self.alloc_last = False
    self.probs = torch.full((nb,), 1.0 / nb, device=device)

  def distribution(self) -> torch.Tensor:
    """The reset distribution over bins; advances the running average."""
    soft = torch.softmax(-25.0 * self.bin_G / self.G_max, 0)
    self.bin_w_avg.mul_(0.999).add_(0.001 * soft)
    floor = 1.0 / self.motion.num_bins if self.div_p is None else self.div_p
    mix_alloc = self.alloc is not None and self.alloc_lambda > 0
    if mix_alloc and not self.alloc_last:
      probs = (
        1 - self.alloc_lambda
      ) * floor + self.alloc_lambda * self.alloc.bin_probs()
    else:
      probs = 0.5 * floor + 0.4 * soft + 0.1 * self.bin_w_avg / self.bin_w_avg.sum()
    if self.fail_reset > 0:
      fail = torch.zeros_like(self.bin_fail).index_add_(0, self.bin_prev, self.bin_fail)
      fail = fail / fail.sum().clamp(min=1e-6)
      probs = (1 - self.fail_reset) * probs + self.fail_reset * torch.where(
        fail.sum() > 0, fail, probs
      )
    if mix_alloc and self.alloc_last:
      probs = (
        1 - self.alloc_lambda
      ) * probs + self.alloc_lambda * self.alloc.bin_probs()
    if self.alloc is not None:
      self.alloc.record_mixed(probs)
    self.probs = probs
    return probs

  def sample(self, env_ids: torch.Tensor) -> torch.Tensor:
    """Start frames of new episodes in ``env_ids``, at least one step before the
    clip end; restarts their episode statistics."""
    m, n = self.motion, len(env_ids)
    bins = torch.multinomial(self.distribution(), n, replacement=True)
    start = m.bin_start[bins]
    clip_end = m.clip_end[m.bin_clip[bins]]
    end = torch.minimum(start + BIN_FRAMES, clip_end)
    f = start + (torch.rand(n, device=self.device) * (end - start).float()).long()
    # A clip's last bin can hold only its last frame.
    f = torch.minimum(f, clip_end - 1)
    self.start_bin[env_ids] = bins
    self.ep_disc_ret[env_ids] = 0.0
    self.ep_ret[env_ids] = 0.0
    return f

  def step(
    self,
    f: torch.Tensor,
    ep_step: torch.Tensor,
    r: torch.Tensor,
    term: torch.Tensor,
    done: torch.Tensor,
  ) -> dict[str, torch.Tensor]:
    """Bookkeeping of one collection step, before the ended episodes are reset:
    ``f`` and ``ep_step`` are the frame and episode step the transition started
    from. Returns the sums over the ended episodes for logging."""
    self.ep_disc_ret += (self.gamma ** ep_step.float()) * r
    self.ep_ret += r
    dw = done.float()
    T = (ep_step + 1).float()
    # Truncated episodes bootstrap with their mean reward.
    boot = torch.where(
      term, 0.0, (self.gamma**T) * (self.ep_ret / T) / (1 - self.gamma)
    )
    self.bin_G.copy_(
      _bin_ema(self.bin_G, self.start_bin, self.ep_disc_ret + boot, dw, 0.8)
    )
    if self.fail_reset > 0:
      # Termination rate of the bin each episode ended in; bins no episode ends in
      # any more fade out.
      fb = self.motion.frame_bin(f.clamp(max=self.motion.num_frames - 1))
      faded = torch.where(done.any(), self.bin_fail * 0.999, self.bin_fail)
      self.bin_fail.copy_(_bin_ema(faded, fb, term.float(), dw, 0.9))
    return {
      "n_done": dw.sum(),
      "n_term": (term & done).float().sum(),
      "ep_len_sum": (T * dw).sum(),
      "ep_ret_norm_sum": (self.ep_ret / (T * MAX_STEP_REWARD) * dw).sum(),
    }

  def state_dict(self) -> dict:
    return {
      "bin_G": self.bin_G.cpu(),
      "bin_fail": self.bin_fail.cpu(),
      "bin_w_avg": self.bin_w_avg.cpu(),
    }

  def load_state_dict(self, sd: dict) -> None:
    for k, v in sd.items():
      getattr(self, k).copy_(v.to(self.device))
