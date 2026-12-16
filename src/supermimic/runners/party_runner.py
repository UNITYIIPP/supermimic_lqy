"""Training loop of the PartyMimic recipe on the mjlab tracking environment.

One iteration is ``1 / utd`` environment steps of collection, ``wm_batches``
world-model updates and one policy + critic update; schedules, logging and
checkpoints count iterations (policy updates), as PartyMimic does.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path

import torch
import wandb

from supermimic.party.core import PartyCore, PartyEnvParams
from supermimic.party.learner import PartyLearner, PartyLearnerCfg
from supermimic.party.mdp import MAX_STEP_REWARD
from supermimic.robots.control import control_snapshot
from supermimic.tasks.party_env_cfgs import party_core
from supermimic.utils.helpers import extract_action_scale_offset
from supermimic.utils.logger import Logger
from supermimic.utils.wandb_artifacts import log_model_artifact

CSV_COLUMNS = (
  "iteration",
  "wall_h",
  "sim_steps",
  "wm_loss",
  "wm_err8",
  "pi_loss",
  "v_loss",
  "imag_rew",
  "pi_gradnorm",
  "imag_survival",
  "sim_rew",
  "ep_len",
  "ep_ret_norm",
  "term_frac",
  "it_per_s",
  "lr",
  "pi_lr",
  "pi_mult",
  "nonfinite",
  "wm_skip",
  "v_skip",
  "v_sat",
  "al_ent",
  "al_top1",
  "al_n_on",
  "al_n_cool",
  "al_noise",
)
WRIST_COLUMNS = (
  "wrist_pos_err",  # Per-step RMS over both wrists, in metres.
  "wrist_l_err",
  "wrist_r_err",
  "wrist_rew",  # Contribution to sim_rew.
  "wrist_err_loaded",
  "wrist_err_unloaded",
)


@dataclass
class PartyRunnerCfg:
  wandb_project: str = "supermimic"
  run_name: str | None = None
  iterations: int = 320_000
  """Policy updates; with the default ``utd`` that is 800k environment steps."""
  utd: float = 0.4
  """Updates per vectorized environment step."""
  warmup_steps: int = 64
  """Environment steps before the first update."""
  buffer_steps: int = 1000
  log_every: int = 50
  ckpt_every: int = 2000
  seed: int = 0
  resume: str | None = None
  """``party.pt`` of a run to continue (networks, optimizers, schedules, reset
  statistics; the replay buffer is refilled)."""
  init: str | None = None
  """``party.pt`` or a policy checkpoint whose networks start this run."""
  profile: bool = False
  """Synchronize the device between phases so the logged phase times are exact."""
  mdp: PartyEnvParams = field(default_factory=PartyEnvParams)
  learner: PartyLearnerCfg = field(default_factory=PartyLearnerCfg)

  def env_params(self) -> PartyEnvParams:
    """The environment side of the recipe, with the shared values filled in."""
    return replace(self.mdp, gamma=self.learner.gamma, seed=self.seed)


def device_memory(device: str) -> str:
  """Torch's share and the whole device's use, in GB (the simulator allocates
  outside torch)."""
  if torch.device(device).type != "cuda":
    return "cpu"
  free, total = torch.cuda.mem_get_info(device)
  gb = 2**30
  return (
    f"torch {torch.cuda.memory_allocated(device) / gb:.1f} GB allocated, "
    f"{torch.cuda.memory_reserved(device) / gb:.1f} GB reserved; "
    f"device {(total - free) / gb:.1f} of {total / gb:.1f} GB in use"
  )


def _atomic_save(obj, path: Path) -> None:
  tmp = path.with_suffix(path.suffix + ".tmp")
  torch.save(obj, tmp)
  os.replace(tmp, path)


class PartyRunner:
  def __init__(
    self,
    env,
    cfg: PartyRunnerCfg,
    task_id: str,
    registry_name: str | None = None,
    device: str = "cuda:0",
  ):
    self.env, self.cfg, self.task_id = env, cfg, task_id
    self.registry_name, self.device = registry_name, device
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    raw = env.unwrapped
    self.core: PartyCore = party_core(raw)
    scale, offset = extract_action_scale_offset(env)
    if not torch.allclose(offset.reshape(-1), self.core.default_q):
      raise ValueError("the action offset must be the default joint position")
    self.learner = PartyLearner(
      cfg.learner,
      self.core,
      env.num_envs,
      cfg.buffer_steps,
      scale.reshape(-1).clone(),
      device,
    )
    if torch.cuda.is_available():
      torch.cuda.empty_cache()
    motion, alloc = self.core.motion, self.core.alloc
    if self.core.log_wrists:
      payload = self.core.layout.payload
      self.loaded = (
        payload.sum(-1) > 0
        if payload is not None
        else torch.zeros(env.num_envs, dtype=torch.bool, device=device)
      )
      print(
        f"[INFO] Wrists: {int(self.loaded.sum())}/{env.num_envs} loaded, "
        f"max {cfg.mdp.wrist_payload:g} kg each, p0={cfg.mdp.payload_p0:g}, "
        f"weight={cfg.mdp.wrist_kernel:g}, std={self.core.mdp.cfg.wrist_std:g} m, "
        f"xi={self.core.layout.dim}, WM input={self.learner.wm.in_dim}"
      )
    print(
      f"[INFO] Motion library: {len(motion.names):,} clips, {motion.num_frames:,} "
      f"frames, {motion.num_bins:,} one-second bins; reference interface "
      f"{cfg.learner.interface} (goal {self.learner.goal_dim})"
    )
    if alloc is not None:
      top = alloc.prior.argsort(descending=True)[:3].tolist()
      print(
        f"[INFO] Allocation: {alloc.U} clusters of {alloc.G:,} groups, feasible "
        f"share {alloc.feasible_share:.3f}, {alloc.n_missing} clips without prior; "
        f"best prior: {'; '.join(alloc.unit_names[u] for u in top)}"
      )
    self.robot_control = control_snapshot(raw)
    self.logger = Logger(
      run_name=cfg.run_name,
      num_envs=env.num_envs,
      max_episode_length=env.max_episode_length,
      device=device,
    )
    self.start_it, self.sim_steps, self.wall_offset = 0, 0, 0.0
    self.decay_at: int | None = None  # Iteration the policy LR ramp started.
    if cfg.resume and cfg.init:
      raise ValueError("resume or init, not both")
    if cfg.resume:
      self._load(cfg.resume, resume=True)
    elif cfg.init:
      self._load(cfg.init, resume=False)
    else:
      self.learner.fit_kp2q(cfg.seed)  # sparse5 only; a checkpoint carries its own.
      if torch.cuda.is_available():
        torch.cuda.empty_cache()  # The fit's blocks, before the simulator needs them.

  # ------------------------------------------------------------------ checkpoints
  def _meta(self) -> dict:
    core = self.core
    return {
      "task_id": self.task_id,
      "runner_cfg": asdict(self.cfg),
      "robot_control": self.robot_control,
      "joint_names": list(core.joint_names),
      "body_names": list(core.kin.tracked_bodies),
      "keypoints": list(core.params.keypoints),
      "default_joint_pos": core.default_q.tolist(),
      "action_scale": self.learner.alpha.tolist(),
      "xi_center": core.layout.center.tolist(),
      "xi_scale": core.layout.scale.tolist(),
      "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

  def _load(self, path: str, resume: bool) -> None:
    ck = torch.load(path, map_location=self.device, weights_only=False)
    if list(ck.get("joint_names", self.core.joint_names)) != list(
      self.core.joint_names
    ):
      raise ValueError(f"{path}: the checkpoint's joints differ from this robot's")
    if resume and "opt_pi" not in ck:
      raise ValueError(f"{path}: no optimizer state; resume needs party.pt")
    saved_mdp = ck.get("runner_cfg", {}).get("mdp", {})
    if (saved_mdp.get("wrist_payload", 0) > 0) != (self.cfg.mdp.wrist_payload > 0):
      raise ValueError(
        f"{path}: wrist payload changes the world model and critic input sizes"
      )
    saved = ck.get("runner_cfg", {}).get("learner", {}).get("interface", "joint")
    if saved != self.cfg.learner.interface:
      raise ValueError(
        f"{path} was trained with the {saved} interface; this run uses "
        f"{self.cfg.learner.interface} (--runner.learner.interface)"
      )
    self.learner.load_state_dict(ck, optimizers=resume)
    if not resume:
      print(
        f"[INFO] Networks initialized from {path} (iteration {ck.get('iteration')})"
      )
      return
    self.start_it, self.sim_steps = ck["iteration"], ck["sim_steps"]
    self.wall_offset = ck["wall_time"]
    ctrl = ck["ctrl"]
    self.decay_at = ctrl["decay_at"]
    self.core.sampler.load_state_dict(ctrl["sampler"])
    if self.core.alloc is not None and "alloc" in ctrl:
      self.core.alloc.load_state_dict(ctrl["alloc"])
    print(f"[INFO] Resumed {path} at iteration {self.start_it}")

  def _save(self, log_dir: Path, it: int, wall: float) -> list[str]:
    """Full training state (``party.pt``, overwritten), the deployed policy and
    world model (``policy.pt``, uploaded) and a numbered copy of the latter."""
    core, meta = self.core, self._meta()
    progress = {"iteration": it, "wall_time": wall, "sim_steps": self.sim_steps}
    state = self.learner.state_dict()
    ctrl = {"decay_at": self.decay_at, "sampler": core.sampler.state_dict()}
    if core.alloc is not None:
      ctrl["alloc"] = core.alloc.state_dict()
    _atomic_save({**state, **progress, **meta, "ctrl": ctrl}, log_dir / "party.pt")
    small = {"pi": state["pi"], "wm": state["wm"], **progress, **meta}
    _atomic_save(small, log_dir / "policy.pt")
    _atomic_save(small, log_dir / f"ckpt_{it:06d}.pt")
    files = [str(log_dir / "policy.pt")]
    if self.robot_control:
      files.append(str(log_dir / "robot_control.json"))
    return files

  def _export(self, log_dir: Path) -> None:
    """The deployment graph of the final policy. Training is over at this
    point, so a failed export only warns; ``play_party.py --export-only`` redoes it."""
    from supermimic.runners.party_export import export_party_policy

    try:
      ckpt = torch.load(log_dir / "policy.pt", map_location="cpu", weights_only=False)
      for path in export_party_policy(ckpt, log_dir / "export"):
        print(f"[INFO] Exported: {path}")
    except Exception as e:
      print(f"[WARN] ONNX export failed ({type(e).__name__}: {e})")

  # ------------------------------------------------------------------ setup
  def _create_log_dir(self) -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = Path("logs", self.task_id, timestamp)
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Logging to {log_dir}")
    return log_dir

  def _init_wandb(self, log_dir: Path) -> None:
    config = {
      "env_cfg": asdict(self.env.cfg),
      "runner_cfg": asdict(self.cfg),
      "task_id": self.task_id,
      "robot_control": self.robot_control,
    }
    (log_dir / "runner_cfg.json").write_text(
      json.dumps(config["runner_cfg"], indent=2) + "\n"
    )
    if self.robot_control:
      (log_dir / "robot_control.json").write_text(
        json.dumps(self.robot_control, indent=2) + "\n"
      )
    wandb.init(
      project=self.cfg.wandb_project,
      name=self.cfg.run_name or f"{self.task_id}-{log_dir.name}",
      config=config,
    )
    if self.registry_name:
      api = wandb.Api()
      for name in self.registry_name.split(","):
        name = name.strip()
        wandb.run.use_artifact(api.artifact(name if ":" in name else name + ":latest"))

  # ------------------------------------------------------------------ loop
  def _now(self) -> float:
    if self.cfg.profile and torch.cuda.is_available():
      torch.cuda.synchronize()
    return time.time()

  def _collect(self, steps: int, stats: dict[str, list]) -> None:
    raw = self.env.unwrapped
    for _ in range(steps):
      out = self.learner.collect_step()
      self.sim_steps += self.env.num_envs
      stats["r"].append(out["r"].mean())
      if self.core.log_wrists:
        stats["wrist"].append(out["wrist"])
      for k in ("n_done", "n_term", "ep_len_sum", "ep_ret_norm_sum"):
        stats[k].append(out[k])
      self.logger.process_env_step(raw.reward_buf, raw.reset_buf, raw.extras)

  def run(self) -> None:
    cfg, learner, core = self.cfg, self.learner, self.core
    lcfg = cfg.learner
    log_dir = self._create_log_dir()
    self._init_wandb(log_dir)
    csv_path = log_dir / "train_log.csv"
    csv = open(csv_path, "a")
    columns = CSV_COLUMNS + (WRIST_COLUMNS if core.log_wrists else ())
    csv.write(",".join(columns) + "\n")
    csv.flush()

    def fresh_stats():
      return {
        k: []
        for k in ("r", "n_done", "n_term", "ep_len_sum", "ep_ret_norm_sum", "wrist")
      }

    def fresh_agg():
      return {k: [] for k in ("wm", "wm8", "pi", "v", "ir", "gn", "surv")}

    print(
      f"[INFO] {cfg.iterations} iterations: {1 / cfg.utd:g} environment steps, "
      f"{lcfg.wm_batches} world-model updates and one policy update each; "
      f"{cfg.warmup_steps} warm-up steps first"
    )
    stats, agg = fresh_stats(), fresh_agg()
    print(f"[INFO] Memory before collection: {device_memory(self.device)}", flush=True)
    # The replay buffer is not checkpointed, so a resumed run refills it too.
    self._collect(cfg.warmup_steps, stats)
    print(f"[INFO] Memory after warm-up: {device_memory(self.device)}", flush=True)
    graphs_reported = False
    t_start = time.time() - self.wall_offset
    t_log = time.time()
    phase = {"collect": 0.0, "wm": 0.0, "pi": 0.0}
    step_acc, steps_logged, log_count = 0.0, self.sim_steps, 0
    uploader = ThreadPoolExecutor(max_workers=1)
    upload: Future | None = None

    for it in range(self.start_it, cfg.iterations):
      lr = lcfg.lr_at(it)
      pi_mult = lcfg.pi_mult_at(it, self.decay_at)
      learner.set_lr(lr, pi_mult)
      if core.alloc is not None:
        core.alloc.tick(it)
      step_acc += 1.0 / cfg.utd
      n = int(step_acc)
      step_acc -= n

      t0 = self._now()
      self._collect(n, stats)
      t1 = self._now()
      for _ in range(lcfg.wm_batches):
        wm_loss, wm_err8 = learner.wm_update_g()
      t2 = self._now()
      pl, vl, ir, gn, surv = learner.policy_update_g()
      t3 = self._now()
      phase["collect"] += t1 - t0
      phase["wm"] += t2 - t1
      phase["pi"] += t3 - t2
      agg["wm"].append(wm_loss), agg["wm8"].append(wm_err8)
      agg["pi"].append(pl), agg["v"].append(vl)
      agg["ir"].append(ir), agg["gn"].append(gn), agg["surv"].append(surv)
      if not graphs_reported and learner.policy_update_g.graph is not None:
        graphs_reported = True
        print(
          f"[INFO] Memory with both update graphs: {device_memory(self.device)}",
          flush=True,
        )

      done_it = it + 1
      if done_it % cfg.log_every == 0:

        def mean(xs):
          return float(torch.stack(list(xs)).float().mean()) if xs else float("nan")

        def total(xs):
          return float(torch.stack(list(xs)).sum()) if xs else 0.0

        n_done = total(stats["n_done"])
        wall = time.time() - t_start
        row = {
          "iteration": done_it,
          "wall_h": wall / 3600,
          "sim_steps": self.sim_steps,
          "wm_loss": mean(agg["wm"]),
          "wm_err8": mean(agg["wm8"]),
          "pi_loss": mean(agg["pi"]),
          "v_loss": mean(agg["v"]),
          "imag_rew": mean(agg["ir"]),
          "pi_gradnorm": mean(agg["gn"]),
          "imag_survival": mean(agg["surv"]),
          "sim_rew": mean(stats["r"]) / MAX_STEP_REWARD,
          "ep_len": total(stats["ep_len_sum"]) / max(n_done, 1),
          "ep_ret_norm": total(stats["ep_ret_norm_sum"]) / max(n_done, 1),
          "term_frac": total(stats["n_term"]) / max(n_done, 1),
          "it_per_s": cfg.log_every / (time.time() - t_log),
          "lr": lr,
          "pi_lr": lr * pi_mult,
          "pi_mult": pi_mult,
          "nonfinite": int(learner.nonfinite),
          "wm_skip": int(learner.wm_skip),
          "v_skip": int(learner.v_skip),
          "v_sat": float(learner.v_sat),
        }
        if core.log_wrists:
          wrist = torch.stack(stats["wrist"]).mean(0)
          groups = torch.stack((self.loaded, ~self.loaded))
          errors = (groups * wrist[:, 0]).sum(1) / groups.sum(1).clamp_min(1)
          values = torch.cat((wrist.mean(0), errors)).tolist()
          row.update(zip(WRIST_COLUMNS, values, strict=True))
        diag = core.alloc.diag() if core.alloc is not None else {}
        for k in ("ent", "top1", "n_on", "n_cool", "noise"):
          row[f"al_{k}"] = diag.get(k, float("nan"))
        t_log = time.time()
        csv.write(
          ",".join(
            f"{row[c]:.6g}" if isinstance(row[c], float) else str(row[c])
            for c in columns
          )
          + "\n"
        )
        csv.flush()
        # The policy LR ramp starts once the logged training return reaches its
        # threshold, or at the deadline.
        deadline = lcfg.lr_decay_by > 0 and done_it >= lcfg.lr_decay_by
        reached = row["ep_ret_norm"] >= lcfg.lr_decay_ret
        if lcfg.lr_decay_ret > 0 and self.decay_at is None and (reached or deadline):
          self.decay_at = done_it
          why = "training return" if reached else "deadline"
          print(
            f"[INFO] Policy LR x{lcfg.pi_lr_mult:g} -> x1 over {lcfg.lr_decay_len} "
            f"iterations from iteration {done_it} ({why})"
          )
        losses = {f"Party/{k}": v for k, v in row.items()}
        sil, gc = learner.sil_diag.tolist(), learner.gc_diag.tolist()
        losses |= {
          "Party/sil_share": sil[0],
          "Party/sil_loss": sil[1],
          "Party/gcons_err": gc[0],
          "Party/gcons_cos": gc[1],
          "Party/gcons_den": gc[2],
        }
        if learner.kp_aux > 0:
          losses["Party/kp_aux_rms"] = float(learner.kp_diag[0])
        self.logger.log(
          it=log_count,
          total_it=(cfg.iterations - self.start_it) // cfg.log_every,
          collect_time=phase["collect"],
          wm_learn_time=phase["wm"],
          policy_learn_time=phase["pi"],
          loss_dict=losses,
          num_collected_steps=self.sim_steps - steps_logged,
        )
        log_count += 1
        steps_logged = self.sim_steps
        learner.wm_skip.zero_(), learner.v_skip.zero_()
        phase = dict.fromkeys(phase, 0.0)
        stats, agg = fresh_stats(), fresh_agg()

      if done_it % cfg.ckpt_every == 0 or done_it == cfg.iterations:
        # The previous version must be logged before its files are overwritten.
        if upload is not None:
          upload.result()
        files = self._save(log_dir, done_it, time.time() - t_start)
        upload = uploader.submit(log_model_artifact, files)

    if upload is not None:
      upload.result()
    uploader.shutdown()
    csv.close()
    self._export(log_dir)
    close = getattr(self.env, "close", None)
    if close:
      close()
    wandb.finish()
