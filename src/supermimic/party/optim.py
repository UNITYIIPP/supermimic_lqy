"""Muon on the weight matrices + Adam elsewhere, both steppable inside a CUDA graph.

The learning rates are 0-dim device tensors (set them with ``fill_``), so a
captured step follows the schedule, and a step can be gated by a device-side
boolean without a host read.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz


def _linears(m: nn.Module) -> list[nn.Linear]:
  return [x for x in m.modules() if isinstance(x, nn.Linear)]


class FlatAdam:
  """Adam (``torch.optim.Adam``'s arithmetic) on parameters that become views of
  one flat buffer, their gradients views of another: a step is a few elementwise
  kernels over all elements."""

  def __init__(self, params, lr: float, betas=(0.9, 0.999), eps: float = 1e-8):
    params = [p for p in params if p.requires_grad]
    dev = params[0].device
    n = sum(p.numel() for p in params)
    self.flat = torch.empty(n, device=dev)
    self.gflat = torch.zeros(n, device=dev)
    o = 0
    for p in params:
      k = p.numel()
      self.flat[o : o + k].copy_(p.detach().flatten())
      p.data = self.flat[o : o + k].view_as(p)
      p.grad = self.gflat[o : o + k].view_as(p)
      o += k
    self.m, self.v = torch.zeros_like(self.flat), torch.zeros_like(self.flat)
    self.n_step = torch.zeros((), device=dev)
    self.betas, self.eps = betas, eps
    self.param_groups = [{"params": params, "lr": torch.tensor(float(lr), device=dev)}]

  def zero_grad(self, set_to_none: bool = True) -> None:
    self.gflat.zero_()  # The gradients stay views of gflat.

  @torch.no_grad()
  def step(self, ok: torch.Tensor | None = None) -> None:
    """``ok``: optional 0-dim bool device tensor; where false, the step is skipped
    (parameters, moments and step count unchanged)."""
    b1, b2 = self.betas
    if ok is None:
      self.n_step.add_(1)
      self.m.lerp_(self.gflat, 1 - b1)
      self.v.mul_(b2).addcmul_(self.gflat, self.gflat, value=1 - b2)
    else:
      self.n_step.add_(ok.float())
      self.m.copy_(torch.where(ok, self.m.lerp(self.gflat, 1 - b1), self.m))
      self.v.copy_(
        torch.where(ok, self.v * b2 + (1 - b2) * self.gflat * self.gflat, self.v)
      )
    bc1 = 1 - torch.pow(b1, self.n_step.clamp(min=1))
    bc2 = 1 - torch.pow(b2, self.n_step.clamp(min=1))
    denom = (self.v.sqrt() / bc2.sqrt()).add_(self.eps)
    d = self.m / denom * (self.param_groups[0]["lr"] / bc1)
    self.flat.sub_(d if ok is None else torch.where(ok, d, 0.0))

  def state_dict(self) -> dict:
    return {"flat_adam": True, "m": self.m, "v": self.v, "step": self.n_step}

  def load_state_dict(self, sd: dict) -> None:
    assert sd.get("flat_adam"), "optimizer state of another Adam implementation"
    self.m.copy_(sd["m"]), self.v.copy_(sd["v"]), self.n_step.copy_(sd["step"])


class MuonAdam:
  """Muon on the Linear weights of ``mlps`` (with ``io=False`` all but each MLP's
  first and last), Adam on the other parameters of ``model``. Muon's step is
  rescaled to Adam's update RMS (``match_rms_adamw``), so one learning rate serves
  both; ``weight_decay`` is the decoupled decay of the Muon group."""

  def __init__(
    self,
    model: nn.Module,
    mlps: list[nn.Module],
    lr: float,
    betas=(0.9, 0.95),
    io: bool = False,
    flat_adam: bool = False,
    weight_decay: float = 0.0,
  ):
    hidden = {
      id(layer.weight)
      for m in mlps
      for layer in (_linears(m) if io else _linears(m)[1:-1])
    }
    muon = [p for p in model.parameters() if id(p) in hidden]
    adam = [p for p in model.parameters() if id(p) not in hidden and p.requires_grad]
    dev = muon[0].device
    self.muon = torch.optim.Muon(
      muon,
      lr=torch.tensor(float(lr), device=dev),
      weight_decay=weight_decay,
      adjust_lr_fn="match_rms_adamw",
    )
    if flat_adam:
      self.adam = FlatAdam(adam, lr, betas=betas)
    else:
      self.adam = torch.optim.Adam(
        adam,
        lr=torch.tensor(float(lr), device=dev),
        betas=betas,
        fused=True,
        capturable=True,
      )

  @property
  def param_groups(self):
    # A property: Optimizer.load_state_dict replaces the group dicts.
    return self.muon.param_groups + self.adam.param_groups

  def zero_grad(self, set_to_none: bool = True) -> None:
    self.muon.zero_grad(set_to_none=set_to_none)
    self.adam.zero_grad(set_to_none=set_to_none)

  @torch.no_grad()
  def _muon_step(self, ok: torch.Tensor | None = None) -> None:
    """``torch.optim.Muon``'s arithmetic with the tensor learning rate (its own
    step reads the learning rate on the host, which a captured step would freeze)."""
    for g in self.muon.param_groups:
      for p in g["params"]:
        if p.grad is None:
          continue
        st = self.muon.state[p]
        if "momentum_buffer" not in st:
          st["momentum_buffer"] = torch.zeros_like(
            p.grad, memory_format=torch.preserve_format
          )
        buf = st["momentum_buffer"]
        if ok is None:
          buf.lerp_(p.grad, 1 - g["momentum"])
        else:
          buf.copy_(torch.where(ok, buf.lerp(p.grad, 1 - g["momentum"]), buf))
        update = p.grad.lerp(buf, g["momentum"]) if g["nesterov"] else buf
        update = _zeropower_via_newtonschulz(
          update, g["ns_coefficients"], g["ns_steps"], g["eps"]
        )
        ratio = _adjust_lr(1.0, g["adjust_lr_fn"], p.shape)
        d = update.to(p.dtype) * (g["lr"] * -ratio)
        if g["weight_decay"] != 0.0:
          shrink = 1 - g["lr"] * g["weight_decay"]
          p.mul_(shrink if ok is None else torch.where(ok, shrink, 1.0))
        p.add_(d if ok is None else torch.where(ok, d, 0.0))

  @torch.no_grad()
  def step(self, ok: torch.Tensor | None = None) -> None:
    """``ok``: optional 0-dim bool device tensor; where false, the whole step is
    skipped without a host read. The gradients must be finite (zero them first)."""
    self._muon_step(ok)
    if ok is None:
      self.adam.step()
    elif isinstance(self.adam, FlatAdam):
      self.adam.step(ok=ok)
    else:
      # The fused kernel skips the step and undoes the step count.
      self.adam.found_inf = (~ok).float()
      try:
        self.adam.step()
      finally:
        self.adam.found_inf = None

  def state_dict(self) -> dict:
    return {"muon": self.muon.state_dict(), "adam": self.adam.state_dict()}

  def load_state_dict(self, sd: dict) -> None:
    lrs = [g["lr"] for g in self.param_groups]
    self.muon.load_state_dict(sd["muon"]), self.adam.load_state_dict(sd["adam"])
    for g, lr in zip(self.param_groups, lrs, strict=True):
      lr.fill_(float(g["lr"]))
      g["lr"] = lr


def set_lr(opt, lr: float) -> None:
  for g in opt.param_groups:
    g["lr"].fill_(lr)
