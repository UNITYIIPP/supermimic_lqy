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
CUDA_VISIBLE_DEVICES=2 WANDB_MODE=offline .venv/bin/python \
  src/supermimic/scripts/train.py SuperMimic-Party-EVT \
  --motion-file data/party/seed_dex_lafan40 \
  --num-envs 4096 \
  --runner.learner.interface sparse5 \
  --runner.mdp.motion-prior /mnt/dataset/lqi3lr/dyh/PartyMimic/data/motions_seed_dex_all_filter_evt2_feasible_lafan40_prior.npz \
  --runner.run-name evt_party_seed_dex_lafan40

  #--runner.learner.interface sparse5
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
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl .venv/bin/python \
  src/supermimic/scripts/play_party.py SuperMimic-Party-EVT \
  --checkpoint logs/SuperMimic-Party-EVT/2026-12-15_15-09-47/policy.pt \
  --motion-file data/party/lafan1 \
  --clips walk1_subject1 \
  --video \
  --video-dir logs/SuperMimic-Party-EVT/2026-12-15_15-09-47
CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl .venv/bin/python src/supermimic/scripts/play_party.py SuperMimic-Party-EVT \
  --checkpoint logs/SuperMimic-Party-EVT/2026-12-13_20-12-09/policy.pt \
  --export-only \
  --export-dir logs/SuperMimic-Party-EVT/2026-12-13_20-12-09/export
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


# ---------------------------------------------------------------------------
# 5) 5 点式（sparse5）接口：--runner.learner.interface sparse5
#    策略的目标只含骨盆、头(waist_pitch_link)、左右腕、左右踝的位姿（每帧 51 维 x 10 帧 = 510 维），
#    不含参考关节位置/速度；其余（观测、世界模型、奖励、采样、优化）与 joint 接口相同。
#    新训练默认拟合 kp2q（510 维目标 + 29 维当前关节角偏移 -> 下一帧参考关节角偏移），之后冻结。
#    回放和部署从最新一帧 proprio 读取关节角偏移，ONNX 外部接口不变。
# ---------------------------------------------------------------------------

# 训练：kp_skip 和 kp_current_q 默认开启，kp_aux 1.0、kp_hidden 1024,1024,512、kp_steps 20000
#    4096 环境约需 25 GB 空闲显存；W&B 在线不可用时用 offline，之后 wandb sync
CUDA_VISIBLE_DEVICES=2 WANDB_MODE=offline .venv/bin/python \
  src/supermimic/scripts/train.py SuperMimic-Party-EVT \
  --motion-file data/party/seed_dex_lafan40 \
  --num-envs 4096 \
  --runner.learner.interface sparse5 \
  --runner.mdp.motion-prior /mnt/dataset/lqi3lr/dyh/PartyMimic/data/motions_seed_dex_all_filter_evt2_feasible_lafan40_prior.npz \
  --runner.run-name evt_party_sparse5_seed_dex_lafan40
#    断点续训：再加 --runner.resume logs/SuperMimic-Party-EVT/<run>/party.pt（接口必须相同，kp2q 从存档读取，不重新拟合）
#    用旧版 510 维 kp2q 存档续训或初始化时加 --runner.learner.kp-current-q False。

# Sparse5 腕部负载训练（独立示例，默认不执行）。25% 双手空载，其余环境左右腕各采样一次 0～2 kg。
# wrist-payload 和 wrist-kernel 可独立置 0。续训时保持负载开关一致，开启后 xi 从 33 维变为 35 维。
# CUDA_VISIBLE_DEVICES=2 WANDB_MODE=offline .venv/bin/python \
#   src/supermimic/scripts/train.py SuperMimic-Party-EVT \
#   --motion-file data/party/seed_dex_lafan40 --num-envs 4096 \
#   --runner.learner.interface sparse5 --runner.mdp.std-scale 0.45 \
#   --runner.mdp.wrist-payload 2.0 --runner.mdp.payload-p0 0.25 \
#   --runner.mdp.wrist-kernel 0.5 --runner.mdp.wrist-std-mult 0.5 \
#   --runner.mdp.motion-prior /mnt/dataset/lqi3lr/dyh/PartyMimic/data/motions_seed_dex_all_filter_evt2_feasible_lafan40_prior.npz \
#   --runner.run-name evt_party_sparse5_std045_wrist05_payload2
# 回放默认空载。单手或双手负载测试可在下方 play_party.py 命令中添加：
#   --wrist-payload-left 2.0 --wrist-payload-right 0.5

# 回放 / 录像 / 导出：与 joint 接口同一条命令，接口从检查点读取
#    导出的 ONNX 输入为 proprio[930]、root_quat_hist[80]、ref_kp[(K+1)*6*7=462]（同 PartyMimic DeploySparse5）
CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl .venv/bin/python \
  src/supermimic/scripts/play_party.py SuperMimic-Party-EVT \
  --checkpoint logs/SuperMimic-Party-EVT/<run>/policy.pt \
  --motion-file data/party/lafan1 --clips walk1_subject1 \
  --video --video-dir logs/SuperMimic-Party-EVT/<run> \
  --export-onnx --export-dir logs/SuperMimic-Party-EVT/<run>/export

# 5 点式的数值对拍（参考值用 PartyMimic 的 5 点式检查点生成）
(cd /mnt/dataset/lqi3lr/dyh/PartyMimic && CUDA_VISIBLE_DEVICES='' PYTHONPATH=src .venv/bin/python \
  /mnt/dataset/lqi3lr/dyh/supermimic_ama/supermimic_ama/tests/party/dump_partymimic_reference.py \
  --archive /mnt/dataset/lqi3lr/dyh/allmimic/data/processed/motions_seed_dex_all_filter_evt2_feasible_lafan40.npz \
  --ckpt logs/motions_seed_lafan_dex_all_filter_sparse5_no_wrist_kernel_delay1-5_s05/ckpt_320000.pt \
  --out /mnt/dataset/lqi3lr/dyh/supermimic_ama/supermimic_ama/data/party/party_ref_sparse5.pt)
CUDA_VISIBLE_DEVICES='' .venv/bin/python tests/party/test_parity.py --ref data/party/party_ref_sparse5.pt \
  --ckpt /mnt/dataset/lqi3lr/dyh/PartyMimic/logs/motions_seed_lafan_dex_all_filter_sparse5_no_wrist_kernel_delay1-5_s05/ckpt_320000.pt
CUDA_VISIBLE_DEVICES='' .venv/bin/python tests/party/test_export.py \
  --ckpt /mnt/dataset/lqi3lr/dyh/PartyMimic/logs/motions_seed_lafan_dex_all_filter_sparse5_no_wrist_kernel_delay1-5_s05/ckpt_320000.pt
