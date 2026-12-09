"""Cluster allocation of resets and imagination starts (PartyMimic ``Cover``).

Groups are clip segments of at most ``seg`` one-second bins. Every collection
transition updates its group's loss ``(1 - clamp(r / r_max, 0, 1)) + beta *
terminated`` (fast and slow averages indexed by visits). Units are k-means
clusters of per-clip motion statistics. Every ``period`` iterations the top ``m``
units by deficit x prior share the adaptive part of the resets in proportion to
that score, each capped at ``cap`` of it; a unit keeps at least ``maint`` x its
slowly decaying peak share and loses it after holding share for ``win``
iterations without beating the library's relative loss drop over them. The prior
marks the clips that are physically feasible and weights units by their root
angular speed. Imagination starts are re-weighted by reset share / visit rate.

``tick`` runs on the host between updates; everything else is fixed-size device
math, so it can be read inside captured graphs.
"""

from __future__ import annotations

import re

import numpy as np
import torch

from supermimic.party.motion import PartyMotion


def _base(name: str) -> str:
  """Copies ``name__cN`` of a clip are one clip."""
  return re.sub(r"__c\d+$", "", name)


def _family(name: str) -> str:
  """Family of a clip name: its first two words without digits."""
  words = [w for w in name.split("_") if w and not any(ch.isdigit() for ch in w)]
  return "_".join(words[:2])


def kmeans(
  x: torch.Tensor, k: int, gen: torch.Generator, iters: int = 50
) -> torch.Tensor:
  """Cluster index per row (k-means++ initialization)."""
  cen = x[torch.randint(len(x), (1,), generator=gen)]
  for _ in range(k - 1):
    d = torch.cdist(x, cen).min(1).values ** 2
    cen = torch.cat((cen, x[torch.multinomial(d / d.sum(), 1, generator=gen)]))
  for _ in range(iters):
    a = torch.cdist(x, cen).argmin(1)
    cnt = torch.bincount(a, minlength=k).float()
    new = torch.zeros_like(cen).index_add_(0, a, x) / cnt.clamp(min=1).unsqueeze(1)
    cen = torch.where(cnt.unsqueeze(1) > 0, new, cen)
  return torch.cdist(x, cen).argmin(1)


class Cover:
  def __init__(
    self,
    motion: PartyMotion,
    device: str,
    prior: str = "",
    m: int = 8,
    cap: float = 0.2,
    maint: float = 0.5,
    decay: float = 0.995,
    win: int = 100_000_000,
    start: int = 0,
    period: int = 250,
    use_prior: bool = True,
    max_unsup: float = 0.1,
    seed: int = 0,
    n_clusters: int = 24,
    seg: int = 16,
    r_max: float = 1.0,
    floor_bins: torch.Tensor | None = None,
    alpha_fast: float = 1 / 256,
    alpha_slow: float = 1 / 2048,
    beta: float = 5.0,
    rs_half_steps: float = 2000.0,
    z: float = 2.0,
    tried_mult: float = 1.0,
    snap_every: int = 125,
    snap_k: int = 32,
    min_window: int = 1000,
  ):
    self.motion, self.device = motion, device
    self.r_max, self.beta, self.z, self.tried_mult = r_max, beta, z, tried_mult
    self.af, self.as_ = alpha_fast, alpha_slow
    self.a_decay = 0.5 ** (1.0 / rs_half_steps)
    self.m, self.cap, self.maint, self.decay = m, cap, maint, decay
    self.win, self.start, self.period = win, start, period
    names = motion.names

    # ---- groups: consecutive bins of a clip, at most ``seg`` per group
    nb = motion.num_bins
    local = torch.arange(nb, device=device) - motion.clip_bin0[motion.bin_clip]
    self.bin_group = torch.cumsum((local % seg == 0).long(), 0) - 1
    self.G = int(self.bin_group[-1]) + 1
    self.group_clip = torch.zeros(
      self.G, dtype=torch.long, device=device
    ).index_reduce_(0, self.bin_group, motion.bin_clip, "amax", include_self=False)
    self.group_bins = torch.zeros(self.G, device=device).index_add_(
      0, self.bin_group, torch.ones(nb, device=device)
    )
    fb = floor_bins if floor_bins is not None else torch.ones(nb, device=device)
    self.floor = torch.zeros(self.G, device=device).index_add_(
      0, self.bin_group, fb.to(device).float()
    )
    self.floor /= self.floor.sum()  # The reset floor's share per group.

    def zeros(value: float = 0.0):
      return torch.full((self.G,), value, device=device)

    self.fast, self.slow = zeros(), zeros()
    self.N = zeros()  # Visits so far.
    self.a = zeros()  # Recent allocation (discounted sum of the reset share).
    self.v = self.group_bins / self.group_bins.sum()  # Visit-rate EMA.
    self.l_mean = torch.full((), 0.5, device=device)
    self.noise = torch.full((), 0.01, device=device)
    self.target = self.floor.clone()  # Adaptive reset share per group.
    self.mixed = self.v.clone()  # Full reset share per group.
    # Snapshots of (slow, N); the reference is the one nearest to half the iteration.
    self.snap_k, self.min_window = snap_k, min_window
    self.snap_every = torch.tensor(snap_every)
    self.snap_t = torch.full((snap_k,), -1, dtype=torch.long)
    self.ring_slow = torch.zeros(snap_k, self.G, device=device)
    self.ring_N = torch.zeros(snap_k, self.G, device=device)
    self.ref_slow, self.ref_N = zeros(), zeros()
    self.gate_on = torch.zeros((), device=device)

    # ---- units: k-means clusters of the distinct clips
    self.gen = torch.Generator().manual_seed(seed)
    base = [_base(n) for n in names]
    uid = {b: i for i, b in enumerate(dict.fromkeys(base))}
    clip_unit = torch.tensor([uid[b] for b in base])
    first: dict[str, int] = {}
    for i, b in enumerate(base):
      first.setdefault(b, i)
    feats = motion.clip_features()[torch.tensor([first[b] for b in uid])]
    cl = kmeans(feats, n_clusters, self.gen)
    cl = torch.searchsorted(torch.unique(cl), cl)
    self.U = int(cl.max()) + 1
    members: list[list[str]] = [[] for _ in range(self.U)]
    for b, u in zip(uid, cl.tolist(), strict=True):
      members[u].append(_family(b))
    self.unit_names = []
    for j, mem in enumerate(members):
      count: dict[str, int] = {}
      for fam in mem:
        count[fam] = count.get(fam, 0) + 1
      top = sorted(count, key=count.get, reverse=True)[:3]
      self.unit_names.append(
        f"k{j}:{len(mem)}:" + ",".join(f"{t}x{count[t]}" for t in top)
      )
    self.clip_unit = cl[clip_unit]
    self.group_unit = self.clip_unit.to(device)[self.group_clip]
    gc, gu = self.group_clip.cpu(), self.group_unit.cpu()
    group_bins = self.group_bins.cpu()
    self.unit_bins = torch.zeros(self.U).index_add_(0, gu, group_bins)

    # ---- prior: feasible clips, weighted by root angular speed
    num_clips = len(names)
    feas, ang = torch.ones(num_clips), torch.ones(num_clips)
    self.n_missing = 0
    if prior:
      data = np.load(prior, allow_pickle=False)
      cols = [str(c) for c in data["cols"]]
      i_unsup, i_ang = cols.index("unsup"), cols.index("angvel")
      table: dict[str, tuple[float, float]] = {}
      for n, row in zip(data["names"].tolist(), data["x"], strict=True):
        table.setdefault(_base(str(n)), (float(row[i_unsup]), float(row[i_ang])))
      known = [table[b] for b in base if b in table]
      if not known:
        raise ValueError(f"{prior}: no clip of the motion library is in the prior")
      med = float(np.median([a for _, a in known]))
      f = torch.tensor([table.get(b, (0.0, med)) for b in base])
      self.n_missing = num_clips - len(known)
      feas, ang = (f[:, 0] < max_unsup).float(), f[:, 1]
    self.group_w = group_bins * feas[gc]
    self.unit_w = torch.zeros(self.U).index_add_(0, gu, self.group_w)
    unit_ang = torch.zeros(self.U).index_add_(
      0, gu, self.group_w * ang[gc]
    ) / self.unit_w.clamp(min=1e-9)
    p = self.unit_w / self.unit_bins.clamp(min=1e-9) * (unit_ang if use_prior else 1.0)
    self.prior = p / p.max().clamp(min=1e-9)
    self.feasible_share = float(self.group_w.sum() / group_bins.sum())
    self.share = torch.zeros(self.U)
    self.peak = torch.zeros(self.U)
    self.cool = torch.zeros(self.U, dtype=torch.bool)
    self.on_t = torch.full((self.U,), -1, dtype=torch.long)
    self.hist_t: list[int] = []
    self.hist_l: list[torch.Tensor] = []
    self.hist_lib: list[float] = []

  # ------------------------------------------------------------------ device side
  def frame_group(self, f: torch.Tensor) -> torch.Tensor:
    return self.bin_group[
      self.motion.frame_bin(f.clamp(max=self.motion.num_frames - 1))
    ]

  @torch.no_grad()
  def observe(self, f: torch.Tensor, r: torch.Tensor, term: torch.Tensor) -> None:
    """One collection step: frames, rewards and terminations of all envs."""
    g = self.frame_group(f)
    loss = (1 - (r / self.r_max).clamp(0, 1)) + self.beta * term.float()
    cnt = torch.zeros(self.G, device=self.device).index_add_(
      0, g, torch.ones_like(loss)
    )
    mean = torch.zeros(self.G, device=self.device).index_add_(0, g, loss) / cnt.clamp(
      min=1
    )
    self.N.add_(cnt)
    # Running mean while N < 1 / alpha, then the EMA (cnt visits: 1 - (1 - a)^cnt).
    run = cnt / self.N.clamp(min=1)
    kf = torch.maximum(1 - (1 - self.af) ** cnt, run)
    ks = torch.maximum(1 - (1 - self.as_) ** cnt, run)
    self.fast.add_(kf * (mean - self.fast))
    self.slow.add_(ks * (mean - self.slow))
    self.v.mul_(0.999).add_(0.001 * cnt / cnt.sum().clamp(min=1))
    self.l_mean.mul_(0.999).add_(0.001 * loss.mean())

  def bin_probs(self) -> torch.Tensor:
    """The adaptive reset distribution over bins (uniform inside a group)."""
    return self.target[self.bin_group] / self.group_bins[self.bin_group]

  def record_mixed(self, bin_probs: torch.Tensor) -> None:
    """The full reset distribution of a collection step."""
    self.mixed.copy_(
      torch.zeros_like(self.mixed).index_add_(0, self.bin_group, bin_probs)
    )
    self.a.mul_(self.a_decay).add_(self.mixed)

  def start_weight(self, f: torch.Tensor, wmax: float = 10.0) -> torch.Tensor:
    """Weights of candidate imagination starts: the group's reset share over its
    share of the data."""
    g = self.frame_group(f)
    return (self.mixed[g] / self.v[g].clamp(min=1e-9)).clamp(1 / wmax, wmax)

  # ------------------------------------------------------------------ host side
  def _judge(self) -> torch.Tensor:
    """Deficit per group above the library's attainable loss (its 5th percentile
    over the groups); also refreshes the noise level of the window progress."""
    seen = self.N > 0
    loss = torch.where(seen, self.fast, self.l_mean)
    floor = torch.sort(loss).values[int(0.05 * (self.G - 1))]
    ok = self.ref_N > 0
    raw = torch.where(ok, self.ref_slow - self.slow, torch.zeros_like(loss))
    se = (2 * (raw.clamp(max=0) ** 2).sum() / ok.sum().clamp(min=1)).sqrt()
    self.noise.copy_(se.clamp(min=1e-4))
    return (loss - floor).clamp(min=0)

  def _snapshot(self, it: int) -> None:
    every = int(self.snap_every)
    if it % every:
      return
    n = int((self.snap_t >= 0).sum())
    if n == self.snap_k:  # Full: keep every other snapshot at twice the interval.
      keep = torch.arange(0, self.snap_k, 2)
      self.ring_slow[: len(keep)] = self.ring_slow[keep.to(self.device)].clone()
      self.ring_N[: len(keep)] = self.ring_N[keep.to(self.device)].clone()
      self.snap_t[: len(keep)] = self.snap_t[keep].clone()
      self.snap_t[len(keep) :] = -1
      n, every = len(keep), every * 2
      self.snap_every.fill_(every)
      if it % every:
        return
    self.ring_slow[n].copy_(self.slow), self.ring_N[n].copy_(self.N)
    self.snap_t[n] = it
    t = self.snap_t[: n + 1]
    j = int(torch.argmin((t - it / 2).abs()))
    self.ref_slow.copy_(self.ring_slow[j]), self.ref_N.copy_(self.ring_N[j])
    self.gate_on.fill_(float(it - int(t[j]) >= self.min_window))

  def _unit_loss(self) -> torch.Tensor:
    return (
      torch.zeros(self.U).index_add_(
        0, self.group_unit.cpu(), self.fast.cpu() * self.group_bins.cpu()
      )
      / self.unit_bins
    )

  def _deficit(self) -> torch.Tensor:
    """Unit deficit over the feasible bins, relative to the mean over the units
    mostly seen (unseen units: 1)."""
    d = self._judge().cpu()
    gu, w = self.group_unit.cpu(), self.group_w
    seen = (self.N.cpu() > 0).float()
    num = torch.zeros(self.U).index_add_(0, gu, d * w * seen)
    den = torch.zeros(self.U).index_add_(0, gu, w * seen)
    has = den >= 0.5 * self.unit_w.clamp(min=1e-9)
    du = num / den.clamp(min=1e-9)
    ref = 1.0
    if bool(has.any()) and float(du[has].mean()) > 0:
      ref = float(du[has].mean())
    return torch.where(has, du / ref, torch.ones(self.U))

  @torch.no_grad()
  def tick(self, it: int) -> None:
    """At the start of iteration ``it``: snapshots, then every ``period``
    iterations the unit shares."""
    self._snapshot(it)
    if it % self.period or it < self.start:
      return
    loss, lib = self._unit_loss(), float(self.l_mean)
    self.hist_t.append(it), self.hist_l.append(loss.clone()), self.hist_lib.append(lib)
    j = min(
      range(len(self.hist_t)), key=lambda i: abs(self.hist_t[i] - (it - self.win))
    )
    if it - self.hist_t[j] >= 0.9 * self.win:
      l0, lib0 = self.hist_l[j], self.hist_lib[j]
      rel = (l0 - loss) / l0.clamp(min=1e-6) - (lib0 - lib) / max(lib0, 1e-6)
      self.cool |= (self.on_t >= 0) & (it - self.on_t >= self.win) & (rel <= 0)
    score = (self._deficit() * self.prior).clamp(min=0)
    score[self.cool] = 0
    top = score.argsort(descending=True)[: self.m]
    w = torch.zeros(self.U)
    w[top] = score[top]
    s = w / w.sum().clamp(min=1e-12)
    for _ in range(20):  # Cap: the excess goes to the uncapped candidates by score.
      over = s > self.cap
      if not bool(over.any()):
        break
      excess = float((s[over] - self.cap).sum())
      s[over] = self.cap
      free = (w > 0) & (s < self.cap)
      if not bool(free.any()):
        break
      s[free] += excess * w[free] / w[free].sum()
    self.peak = torch.maximum(self.peak * self.decay, s)
    self.peak[self.cool] = 0
    s = torch.maximum(s, self.maint * self.peak)
    s = s / s.sum().clamp(min=1.0)  # The maintained shares may sum above 1.
    self.on_t[(s > 0) & (self.on_t < 0)] = it
    self.on_t[s <= 0] = -1
    self.share = s
    gu = self.group_unit.cpu()
    gp = s[gu] * self.group_w / self.unit_w[gu].clamp(min=1e-9)
    rest = 1.0 - float(gp.sum())  # All candidates capped: the rest by the floor.
    if float(s.sum()) > 0:
      self.target.copy_((gp + max(rest, 0.0) * self.floor.cpu()).to(self.device))
    else:
      self.target.copy_(self.floor)

  @torch.no_grad()
  def diag(self) -> dict:
    p = self.target
    ent = -(p * p.clamp(min=1e-12).log()).sum() / np.log(float(self.G))
    return {
      "ent": float(ent),
      "top1": float(self.share.max()),
      "n_on": int((self.share > 0).sum()),
      "n_cool": int(self.cool.sum()),
      "noise": float(self.noise),
    }

  _DEVICE_STATE = (
    "fast",
    "slow",
    "N",
    "a",
    "v",
    "l_mean",
    "noise",
    "target",
    "mixed",
    "ring_slow",
    "ring_N",
    "ref_slow",
    "ref_N",
    "gate_on",
  )
  _HOST_STATE = ("snap_every", "snap_t", "share", "peak", "cool", "on_t")

  def state_dict(self) -> dict:
    sd = {
      k: getattr(self, k).cpu().clone() for k in self._DEVICE_STATE + self._HOST_STATE
    }
    sd["hist"] = (
      list(self.hist_t),
      [x.clone() for x in self.hist_l],
      list(self.hist_lib),
    )
    return sd

  def load_state_dict(self, sd: dict) -> None:
    for k in self._DEVICE_STATE:
      getattr(self, k).copy_(sd[k].to(self.device))
    for k in self._HOST_STATE:
      setattr(self, k, sd[k].clone())
    self.hist_t, self.hist_l, self.hist_lib = (list(x) for x in sd["hist"])
