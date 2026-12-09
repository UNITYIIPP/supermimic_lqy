#allmimic数据转换
uv run --no-project --python .venv-cu128/bin/python \
  -m supermimic.scripts.convert_evt_motions \
  --input-path /home/mig/dou/allmimic/data/train_data \
  --output-dir data/evt

#train
CUDA_VISIBLE_DEVICES=0 .venv/bin/python \
  src/supermimic/scripts/train.py \
  SuperMimic-MaxCoord-EVT \
  --motion-file '/mnt/dataset/lqi3lr/dyh/supermimic/data/evt/*.npz' \
  --num-envs 4096 \
  --runner.actor-obs proprio \
  --runner.run-name evt_lafan_ama_motion_restore_MaxCoord \
  --env.sim.mujoco.iterations 20 \
  --env.sim.mujoco.ls-iterations 40

CUDA_VISIBLE_DEVICES=1 WANDB_MODE=online uv run --no-dev \
  src/supermimic/scripts/train.py \
  SuperMimic-MaxCoord-EVT \
  --motion-file '/mnt/dataset/lqi3lr/dyh/supermimic/data/evt_seed_lafan/*.npz' \
  --num-envs 4096 \
  --runner.history-length 5 \
  --runner.actor-obs proprio \
  --runner.run-name evt_multi_lafan_seed_motion_ama

CUDA_VISIBLE_DEVICES=0 WANDB_MODE=online uv run --no-dev   \
src/supermimic/scripts/train.py   SuperMimic-MaxCoord-EVT   \
--motion-file '/mnt/dataset/lqi3lr/dyh/supermimic/data/evt_seed_lafan/*.npz'  \
--num-envs 4096   --runner.actor-obs proprio  \
--runner.history-length 5 \
--runner.run-name evt_multi_lafan_motion_ama_new_obs_delay  \
--env.sim.mujoco.iterations 20 \
--env.sim.mujoco.ls-iterations 40 


SuperMimic-MaxCoord-EVT
#play
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl uv run --no-dev \
  src/supermimic/scripts/play.py \
  SuperMimic-MaxCoord-EVT \
  --wandb-path '244033717-huazhong-university-of-science-and-technology/supermimic/9b1rpxs8' \
  --motion-file '/mnt/dataset/lqi3lr/dyh/supermimic/data/evt_seed_lafan/walk1_subject1.npz' \
  --viewer none \
  --video \
  --video-duration 230 \
  --video-dir 'logs/SuperMimic-MaxCoord-EVT/2026-12-04_12-09-23/videos/play' \
  --export-onnx \
  --export-dir 'logs/SuperMimic-MaxCoord-EVT/2026-12-04_12-09-23/exports'

#export
uv run --no-dev \
  src/supermimic/scripts/play.py \
  SuperMimic-MaxCoord-EVT \
  --wandb-path '244033717-huazhong-university-of-science-and-technology/supermimic/e3ciyzpm' \
  --export-only \
  --export-dir exports/evt_e3ciyzpm

# MaxCoord EVT, proprio H5, baseline return sampling. Run this block from the project root.
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=online OMP_NUM_THREADS=4 .venv/bin/python \
  src/supermimic/scripts/train.py SuperMimic-MaxCoord-EVT \
  --motion-file '/mnt/dataset/lqi3lr/dyh/supermimic/data/evt_seed_lafan/*.npz' \
  --num-envs 4096 --runner.actor-obs proprio --runner.history-length 5 \
  --runner.sampling-mode return \
  --runner.policy.batch-size 2048 --runner.wm.num-batches 5 --runner.replay-ratio 8 \
  --runner.run-name evt_seed_lafan_max_proprio_h5_return \
  --env.sim.mujoco.iterations 20 --env.sim.mujoco.ls-iterations 40


# ---------------------------------------------------------------------------
# PartyMimic 配方（任务 SuperMimic-Party-EVT）
# 机器人模型 / PD / 碰撞 / 域随机化 / 执行器延迟沿用本仓库的 EVT 配置；
# 观测与目标、网络、世界模型、优化与调度、奖励、复位采样与分配按 PartyMimic 参考 run。
# ---------------------------------------------------------------------------

# 1) 动作库：allmimic 打包档案 -> mjlab 打包目录（50 Hz 重采样 + 中心差分速度，与 PartyMimic 的参考一致）
.venv/bin/python -m supermimic.scripts.convert_party_motions \
  --archive /mnt/dataset/lqi3lr/dyh/allmimic/data/processed/motions_seed_dex_all_filter_evt2_feasible_lafan40.npz \
  --output-dir data/party/seed_dex_lafan40
#    评估用的 LAFAN 40 条
.venv/bin/python -m supermimic.scripts.convert_party_motions \
  --archive /mnt/dataset/lqi3lr/dyh/allmimic/data/processed/evt_lafan1_50hz.npz \
  --output-dir data/party/lafan1

# 2) 训练：默认参数 = PartyMimic 参考 run（32 万次更新 = 80 万环境步，单卡约 15 小时，显存约 25 GB）
#    所有参数见 --help 中的 --runner.* / --runner.mdp.* / --runner.learner.*
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=online .venv/bin/python \
  src/supermimic/scripts/train.py SuperMimic-Party-EVT \
  --motion-file data/party/seed_dex_lafan40 \
  --num-envs 4096 \
  --runner.mdp.motion-prior /mnt/dataset/lqi3lr/dyh/PartyMimic/data/motions_seed_dex_all_filter_evt2_feasible_lafan40_prior.npz \
  --runner.run-name evt_party_seed_dex_lafan40
#    断点续训（回放缓冲重新采集）：加 --runner.resume logs/SuperMimic-Party-EVT/<run>/party.pt
#    分段计时（采集 / 世界模型 / 策略）：加 --runner.profile True
#    输出：logs/SuperMimic-Party-EVT/<run>/{train_log.csv(列同 PartyMimic), policy.pt, party.pt, ckpt_*.pt, export/}

# 3) 回放 / 评估 / 录像 / 导出（--checkpoint 也可以直接给 PartyMimic 的 ckpt_*.pt）
CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl .venv/bin/python \
  src/supermimic/scripts/play_party.py SuperMimic-Party-EVT \
  --checkpoint logs/SuperMimic-Party-EVT/<run>/policy.pt \
  --motion-file data/party/lafan1 --clips walk1_subject1 \
  --video --video-duration 60 \
  --export-onnx
CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl .venv/bin/python \
  src/supermimic/scripts/play_party.py SuperMimic-Party-EVT \
  --checkpoint logs/SuperMimic-Party-EVT/2026-12-08_15-54-42/policy.pt \
  --motion-file data/party/lafan1 \
  --clips walk1_subject1 \
  --video \
  --video-dir logs/SuperMimic-Party-EVT/2026-12-08_15-54-42
CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl .venv/bin/python src/supermimic/scripts/play_party.py SuperMimic-Party-EVT \
  --checkpoint logs/SuperMimic-Party-EVT/2026-12-08_15-54-42/policy.pt \
  --export-only \
  --export-dir logs/SuperMimic-Party-EVT/2026-12-08_15-54-42/export
#    只导出部署图（policy.onnx / .yaml / .json / .check.npz，输入契约同 PartyMimic export_deploy_onnx）
.venv/bin/python src/supermimic/scripts/play_party.py SuperMimic-Party-EVT \
  --checkpoint logs/SuperMimic-Party-EVT/<run>/policy.pt --export-only

# 4) 与 PartyMimic 源码的数值对拍（tests/ 不入库）
#    先用 PartyMimic 的解释器生成参考值，再在本仓库比较
(cd /mnt/dataset/lqi3lr/dyh/PartyMimic && CUDA_VISIBLE_DEVICES='' PYTHONPATH=src .venv/bin/python \
  /mnt/dataset/lqi3lr/dyh/supermimic_ama/supermimic_ama/tests/party/dump_partymimic_reference.py \
  --archive /mnt/dataset/lqi3lr/dyh/allmimic/data/processed/motions_seed_dex_all_filter_evt2_feasible_lafan40.npz \
  --ckpt logs/motions_seed_lafan_dex_all_filter_no_wrist_kernel_delay1-5/ckpt_320000.pt \
  --out /mnt/dataset/lqi3lr/dyh/supermimic_ama/supermimic_ama/data/party/party_ref.pt)
.venv/bin/python -m supermimic.scripts.convert_party_motions \
  --archive /mnt/dataset/lqi3lr/dyh/allmimic/data/processed/motions_seed_dex_all_filter_evt2_feasible_lafan40.npz \
  --output-dir data/party/test300 --max-clips 300
CUDA_VISIBLE_DEVICES='' .venv/bin/python tests/party/test_parity.py \
  --ckpt /mnt/dataset/lqi3lr/dyh/PartyMimic/logs/motions_seed_lafan_dex_all_filter_no_wrist_kernel_delay1-5/ckpt_320000.pt
CUDA_VISIBLE_DEVICES='' .venv/bin/python tests/party/test_export.py \
  --ckpt logs/SuperMimic-Party-EVT/<run>/policy.pt
CUDA_VISIBLE_DEVICES=1 .venv/bin/python tests/party/smoke_env.py --motion-dir data/party/test300
