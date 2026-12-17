"""Play, evaluate, record and export a policy trained with the PartyMimic recipe.

  python src/supermimic/scripts/play_party.py SuperMimic-Party-EVT \
    --checkpoint logs/SuperMimic-Party-EVT/<run>/policy.pt \
    --motion-file data/party/<motions> --num-envs 16 --video

Each environment plays one clip from its first frame with the Polyak-averaged
policy, noise-free unless ``--obs-noise``, until the clip ends or the robot
falls. ``--export-onnx`` / ``--export-only`` write the deployment graph.
"""

from __future__ import annotations

import copy
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import mjlab.tasks  # noqa: F401
import numpy as np
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg
from mjlab.utils.torch import configure_torch_backends

import supermimic.tasks  # noqa: F401
from supermimic.party.core import PartyEnvParams
from supermimic.party.mdp import (
  MAX_STEP_REWARD,
  MDP,
  NoiseCfg,
  RewardCfg,
  unflatten_state,
)
from supermimic.robots.control import restore_control
from supermimic.robots.evt import EVT_CFG, TRACKED_BODIES
from supermimic.runners.party_export import (
  build_policy,
  export_party_policy,
  interface_of,
)
from supermimic.runners.party_runner import PartyRunnerCfg
from supermimic.scripts.video_recorder import PlaybackVideoRecorder
from supermimic.tasks.party_env_cfgs import configure_party, party_core
from supermimic.utils.wandb_artifacts import download_model_dir

PLAY_FLAGS = tuple(f for f in mjlab.TYRO_FLAGS if f is not tyro.conf.FlagConversionOff)


@dataclass
class PlayPartyConfig:
  checkpoint: str | None = None
  """A local ``policy.pt``, ``party.pt`` or ``ckpt_<iteration>.pt``."""
  wandb_path: str | None = None
  """Alternatively, the W&B run whose latest ``policy.pt`` to use."""
  motion_file: str | None = None
  """Packed motion directory, ``.npz`` clip, comma list or quoted glob."""
  clips: str | None = None
  """Comma-separated clip names to play (default: the first ``num_envs`` clips)."""
  num_envs: int = 1
  max_steps: int = 100_000
  wrist_payload_left: float = 0.0
  """Fixed additional left wrist mass in kg during playback."""
  wrist_payload_right: float = 0.0
  """Fixed additional right wrist mass in kg during playback."""
  obs_noise: bool = False
  """Training observation noise on the policy input."""
  seed: int = 0
  """Seed of the environment (domain randomization, actuator delay)."""
  device: str | None = None
  video: bool = False
  """Record environment 0 with the reference as a ghost, until its clip ends
  or the robot falls."""
  video_duration: float | None = None
  """Stop the recording after this many seconds (default: the whole clip)."""
  video_dir: Path = Path("videos/play")
  video_width: int = 1280
  video_height: int = 720
  export_onnx: bool = False
  export_only: bool = False
  """Export and exit without a simulator."""
  export_dir: Path | None = None
  """Default: ``exports/<task>/<checkpoint name>``."""


def from_partymimic(ckpt: dict) -> dict:
  """A checkpoint written by PartyMimic itself (``pi`` and its ``args``) in this
  repository's layout, so its policy can be played on this robot model. The
  policy keeps the default pose and action scales it was trained with; the
  control gains are the task's current ones."""
  args = ckpt["args"]
  interface = args.get("interface", "joint")
  if args.get("robot") != "evt":
    raise ValueError("only PartyMimic EVT checkpoints")
  joint_layout = args.get("obs_err") == "kp" and args.get("pi_ref_skip")
  if args.get("ref_enc") != "mlp" or (interface == "joint" and not joint_layout):
    raise ValueError("the PartyMimic checkpoint uses another policy layout")

  def widths(value: str) -> tuple[int, ...]:
    return tuple(int(x) for x in value.split(","))

  runner = asdict(PartyRunnerCfg())
  runner["mdp"]["std_scale"] = args["std_scale"]
  for key in ("wrist_payload", "payload_p0", "wrist_kernel", "wrist_std_mult"):
    if key in args:
      runner["mdp"][key] = args[key]
  runner["learner"].update(
    hist=args["hist"],
    goal_frames=args["goal_frames"],
    enc_hidden=widths(args["enc_hidden"]),
    dec_hidden=widths(args["dec_hidden"]),
    interface=interface,
    kp_skip=bool(args.get("kp_skip")),
    kp_current_q=False,  # Original PartyMimic checkpoints use the goal alone.
    kp_hidden=widths(args.get("kp_hidden", "1024,1024,512")),
    kp_aux=float(args.get("kp_aux") or 0.0),
  )
  # The joint interface stores its action base in the policy; sparse5 only the
  # action scales, and its default pose is the robot's (the same in both codes).
  pi = ckpt["pi"]
  default_q = pi["ref_q0"].tolist() if "ref_q0" in pi else None
  scale = pi.get("ref_alpha", pi.get("kp_alpha"))
  return {
    "pi": ckpt["pi"],
    "iteration": ckpt.get("iteration"),
    "saved_at": ckpt.get("saved_at"),
    "task_id": "PartyMimic",
    "runner_cfg": runner,
    "robot_control": None,
    "joint_names": [j.name for j in EVT_CFG.joints],
    "body_names": list(TRACKED_BODIES),
    "keypoints": list(PartyEnvParams().keypoints),
    "default_joint_pos": default_q or [j.default_pos for j in EVT_CFG.joints],
    "action_scale": (
      scale.tolist() if scale is not None else [j.action_scale for j in EVT_CFG.joints]
    ),
  }


def load_checkpoint(cfg: PlayPartyConfig, device: str) -> tuple[dict, str]:
  if (cfg.checkpoint is None) == (cfg.wandb_path is None):
    raise ValueError("pass exactly one of --checkpoint and --wandb-path")
  if cfg.checkpoint is not None:
    path = Path(os.path.expanduser(cfg.checkpoint))
    name = f"{path.parent.name}_{path.stem}"
  else:
    import wandb

    run = wandb.Api().run(cfg.wandb_path)
    path, name = download_model_dir(run) / "policy.pt", run.id
  ckpt = torch.load(path, map_location=device, weights_only=False)
  if "runner_cfg" not in ckpt and "args" in ckpt:
    print("[INFO] PartyMimic checkpoint: playing its policy on this task's robot")
    ckpt = from_partymimic(ckpt)
  return ckpt, name


def env_params(ckpt: dict) -> PartyEnvParams:
  """The run's reward scale and robot constants; no reset allocation in play."""
  raw = dict(ckpt["runner_cfg"]["mdp"])
  raw["noise"] = NoiseCfg(**raw["noise"])
  raw["feet"], raw["keypoints"] = tuple(raw["feet"]), tuple(raw["keypoints"])
  raw.update(alloc=False, div_k=0, motion_prior="")
  return PartyEnvParams(**raw)


def play(task_id: str, cfg: PlayPartyConfig) -> None:
  configure_torch_backends()
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  ckpt, name = load_checkpoint(cfg, "cpu" if cfg.export_only else device)
  print(
    f"[INFO] Checkpoint of iteration {ckpt.get('iteration')} ({ckpt.get('saved_at')})"
  )
  if cfg.export_onnx or cfg.export_only:
    out = cfg.export_dir or Path("exports") / task_id / name
    for path in export_party_policy(ckpt, out):
      print(f"[INFO] Exported: {path}")
    if cfg.export_only:
      return
  if not cfg.motion_file:
    raise ValueError("playback needs --motion-file")

  env_cfg = load_env_cfg(task_id, play=True)
  env_cfg.scene.num_envs = cfg.num_envs
  env_cfg.seed = cfg.seed
  restore_control(env_cfg, ckpt.get("robot_control"))
  motion_cfg = env_cfg.commands["motion"]
  motion_file = os.path.expanduser(cfg.motion_file)
  motion_cfg.motion_file = (
    [p.strip() for p in motion_file.split(",")] if "," in motion_file else motion_file
  )
  payload = (cfg.wrist_payload_left, cfg.wrist_payload_right)
  configure_party(env_cfg, env_params(ckpt), fixed_payload=payload)
  print(f"[INFO] Wrist payload (kg): left {payload[0]:g}, right {payload[1]:g}")
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))
  raw = env.unwrapped
  recorder = None
  try:
    core = party_core(raw)
    cmd, motion, mdp = core.cmd, core.motion, core.mdp
    motion.set_interface(interface_of(ckpt))
    if cfg.clips:
      clip_ids = [motion.names.index(n.strip()) for n in cfg.clips.split(",")]
    else:
      clip_ids = list(range(len(motion.names)))
    clip_ids = (clip_ids * cfg.num_envs)[: cfg.num_envs]
    clip_ids = torch.tensor(clip_ids, device=device)
    names = [motion.names[i] for i in clip_ids.tolist()]
    # Every env on the first frame of its clip, the command one frame ahead.
    all_envs = torch.arange(cfg.num_envs, device=device)
    starts = motion.clip_start[clip_ids]
    for i in range(cfg.num_envs):
      cmd.reset_to_frame(all_envs[i : i + 1], int(starts[i]))
    cmd.set_time_steps(all_envs, starts + 1)
    raw.action_manager.reset(all_envs)
    raw.episode_length_buf[:] = 0
    raw.scene.write_data_to_sim()
    raw.sim.forward()
    cmd.update_relative_body_poses()

    pi = build_policy(ckpt).to(device)
    learner_cfg = ckpt["runner_cfg"]["learner"]
    K, H = learner_cfg["goal_frames"], learner_cfg["hist"]
    # The tracking reward at the nominal kernel widths, next to the training one.
    nominal = MDP(
      core.kin,
      motion,
      core.default_q,
      core.layout.dim,
      mdp.feet,
      mdp.contact_height,
      RewardCfg(),
    )

    if cfg.video:
      stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
      whole_clip = float(motion.clip_len[clip_ids[0]] - 1) * raw.step_dt
      recorder = PlaybackVideoRecorder(
        raw,
        cfg.video_dir / f"{task_id}_{name}_{names[0]}_{stamp}.mp4",
        duration=cfg.video_duration or whole_clip,
        width=cfg.video_width,
        height=cfg.video_height,
      )
      ghost = copy.deepcopy(raw.sim.mj_model)
      ghost.geom_rgba[:] = [0.4, 0.9, 0.4, 0.45]
      ghost.geom_rgba[(ghost.geom_contype != 0) | (ghost.geom_conaffinity != 0), 3] = 0
      root_adr = core.robot.indexing.free_joint_q_adr.cpu().numpy()
      joint_adr = core.robot.indexing.joint_q_adr.cpu().numpy()

      def draw_reference(viz) -> None:
        f = core.frame()[0]
        qpos = np.zeros(raw.sim.mj_model.nq)
        qpos[root_adr[:3]] = (motion.root_p[f] + raw.scene.env_origins[0]).cpu().numpy()
        qpos[root_adr[3:7]] = motion.root_quat[f].cpu().numpy()
        qpos[joint_adr] = motion.q[f].cpu().numpy()
        viz.add_ghost_entity(qpos, model=ghost, label="reference")

    n = cfg.num_envs
    active = torch.ones(n, dtype=torch.bool, device=device)
    fell = torch.zeros(n, dtype=torch.bool, device=device)
    steps = torch.zeros(n, device=device)
    wrist_sum = torch.zeros(n, 2, device=device)
    sums = {
      k: torch.zeros(n, device=device)
      for k in ("reward", "reward_nominal", "e_body_pos", "e_body_ori", "e_root_pos")
    }
    hist = None
    with torch.no_grad():
      for _ in range(cfg.max_steps):
        S, f, xi, a_prev, ep_step = core.snapshot()
        o = mdp.obs(S, a_prev, xi, f)
        if cfg.obs_noise:
          o = mdp.add_noise(o)
        fresh = (ep_step == 0)[:, None, None]
        if hist is None:
          hist = o.unsqueeze(1).repeat(1, H, 1)
        hist = torch.where(
          fresh,
          o.unsqueeze(1).expand_as(hist),
          torch.cat((hist[:, 1:], o.unsqueeze(1)), 1),
        )
        out = core.step(torch.clamp(pi(hist, motion.goal(f, K)), -20, 20))
        s1 = unflatten_state(out["s1"])
        r_nom, terms = nominal.reward(
          s1, out["f"] + 1, out["a"], out["a_prev"], terms=True
        )
        w = active.float()
        steps += w
        sums["reward"] += w * out["r"]
        sums["reward_nominal"] += w * r_nom
        sums["e_body_pos"] += w * terms["e_body_pos"].sqrt()
        sums["e_body_ori"] += w * terms["e_body_ori"].sqrt()
        sums["e_root_pos"] += w * terms["e_root_pos"].sqrt()
        wrist_sum += w[:, None] * terms["wrist_sq"].sqrt()
        fell |= active & out["term"]
        active &= ~out["done"]
        if recorder is not None:
          # An ended episode was reset inside the step: its frame is not the clip's.
          if not bool(active[0]):
            break
          recorder.capture(draw_reference)
          if recorder.complete:
            break
        elif not bool(active.any()):
          break
    length = (motion.clip_len[clip_ids] - 1).float()
    count = steps.clamp(min=1)
    wrist_cm = 100 * wrist_sum / count[:, None]
    print(
      f"\n{'clip':<48} {'steps':>12} {'fell':>5} {'reward':>7} {'nominal':>8} "
      f"{'body cm':>8} {'body deg':>9} {'root cm':>8} {'L wrist cm':>10} {'R wrist cm':>10}"
    )
    for i in range(n):
      print(
        f"{names[i][:48]:<48} {int(steps[i]):>5}/{int(length[i]):<6} "
        f"{'yes' if fell[i] else 'no':>5} "
        f"{float(sums['reward'][i] / count[i]) / MAX_STEP_REWARD:>7.3f} "
        f"{float(sums['reward_nominal'][i] / count[i]) / MAX_STEP_REWARD:>8.3f} "
        f"{100 * float(sums['e_body_pos'][i] / count[i]):>8.2f} "
        f"{float(torch.rad2deg(sums['e_body_ori'][i] / count[i])):>9.2f} "
        f"{100 * float(sums['e_root_pos'][i] / count[i]):>8.2f} "
        f"{float(wrist_cm[i, 0]):>10.2f} {float(wrist_cm[i, 1]):>10.2f}"
      )
    total = steps.sum().clamp(min=1)
    print(
      f"\n{n} clips: without a fall {float((~fell).float().mean()):.3f}, "
      f"reward {float(sums['reward'].sum() / total) / MAX_STEP_REWARD:.3f} "
      f"(nominal kernels {float(sums['reward_nominal'].sum() / total) / MAX_STEP_REWARD:.3f}), "
      f"body position error {100 * float(sums['e_body_pos'].sum() / total):.2f} cm, "
      f"wrists L/R {100 * float(wrist_sum[:, 0].sum() / total):.2f}/"
      f"{100 * float(wrist_sum[:, 1].sum() / total):.2f} cm"
    )
  finally:
    try:
      if recorder is not None:
        recorder.close()
    finally:
      env.close()


def main() -> None:
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(list_tasks()),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  play(chosen_task, tyro.cli(PlayPartyConfig, args=remaining_args, config=PLAY_FLAGS))


if __name__ == "__main__":
  main()
