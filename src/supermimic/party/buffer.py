"""Fixed-size device replay buffer of simulator transitions, laid out (time, env).

The write head and fill level live on the device too, so sampling captured in a
CUDA graph follows them.
"""

from __future__ import annotations

import torch

from supermimic.party.mdp import state_dim


def fields(num_j: int, xi_dim: int) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
  s = (state_dim(num_j),)
  return {
    "s": (s, torch.float32),
    "s1": (s, torch.float32),
    "a": ((num_j,), torch.float32),
    "a_prev": ((num_j,), torch.float32),
    "xi": ((xi_dim,), torch.float32),
    "r": ((), torch.float32),
    "f": ((), torch.long),
    "ep_step": ((), torch.int32),
    "done": ((), torch.bool),
    "cut": ((), torch.bool),
  }


class ReplayBuffer:
  def __init__(self, steps: int, num_envs: int, device: str, num_j: int, xi_dim: int):
    self.T, self.N, self.device = steps, num_envs, device
    self.fields = fields(num_j, xi_dim)
    self.data = {
      k: torch.zeros((steps, num_envs) + shape, dtype=dtype, device=device)
      for k, (shape, dtype) in self.fields.items()
    }
    self.ptr, self.size = 0, 0
    self.ptr_t = torch.zeros((), dtype=torch.long, device=device)
    self.size_t = torch.zeros((), dtype=torch.long, device=device)

  def add(self, tr: dict) -> None:
    for k in self.fields:
      self.data[k][self.ptr] = tr[k]
    self.ptr = (self.ptr + 1) % self.T
    self.size = min(self.size + 1, self.T)
    self.ptr_t.fill_(self.ptr)
    self.size_t.fill_(self.size)

  def _randint(self, n: torch.Tensor, batch: int) -> torch.Tensor:
    """Uniform integers in [0, n) for a device-side ``n``."""
    return torch.minimum((torch.rand(batch, device=self.device) * n).long(), n - 1)

  def _row(self, age: torch.Tensor) -> torch.Tensor:
    """Age-ordered time index (0 = oldest) -> storage row."""
    return (self.ptr_t - self.size_t + age) % self.T

  def sample_windows(self, batch: int, k: int) -> dict:
    """``k``-step windows: (B, k, ...) tensors and a validity mask (B, k);
    transition j is valid if the state stayed continuous after 0..j-1."""
    t0 = self._randint(self.size_t - k + 1, batch)
    env = torch.randint(0, self.N, (batch,), device=self.device)
    rows = self._row(t0.unsqueeze(-1) + torch.arange(k, device=self.device))
    e = env.unsqueeze(-1).expand_as(rows)
    out = {key: self.data[key][rows, e] for key in ("s", "s1", "a", "a_prev", "xi")}
    cut = self.data["cut"][rows, e].float()
    out["mask"] = torch.cumprod(
      torch.cat((torch.ones(batch, 1, device=self.device), 1 - cut[:, :-1]), -1), -1
    )
    return out

  def sample_starts(self, batch: int, hist: int) -> tuple[dict, dict]:
    """Imagination start points and their observation history (oldest first)."""
    age = self._randint(self.size_t, batch)
    env = torch.randint(0, self.N, (batch,), device=self.device)
    row = self._row(age)
    ep_step = self.data["ep_step"][row, env].long()
    back = torch.arange(hist - 1, -1, -1, device=self.device)
    back = torch.minimum(
      back.unsqueeze(0), ep_step.unsqueeze(-1)
    )  # Inside the episode.
    back = torch.minimum(back, age.unsqueeze(-1))  # Inside the buffer.
    hrows = self._row(age.unsqueeze(-1) - back)
    henv = env.unsqueeze(-1).expand_as(hrows)
    keys = ("s", "a_prev", "xi", "f")
    start = {k: self.data[k][row, env] for k in keys}
    start["age"], start["env"] = age, env
    return start, {k: self.data[k][hrows, henv] for k in keys}

  def forward_from(self, age: torch.Tensor, env: torch.Tensor, k: int, keys: tuple):
    """The ``k`` recorded transitions of each env from ``age`` on, as (k, B, ...)
    tensors, and (B,) whether all ``k`` are in the buffer."""
    ages = age.unsqueeze(0) + torch.arange(k, device=self.device).unsqueeze(-1)
    rows = self._row(torch.minimum(ages, self.size_t - 1))
    e = env.unsqueeze(0).expand_as(rows)
    return {key: self.data[key][rows, e] for key in keys}, ages[-1] < self.size_t
