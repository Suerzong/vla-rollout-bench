#!/usr/bin/env bash
set -e
cd ~/workspace/vla-rollout-bench
source env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

OUT=outputs/train_smolvla_spatial_15k
mkdir -p "$OUT"

echo "=== [PHASE 1] Train smolvla_base on libero_spatial (15000 steps, bs=64, bf16) ==="
"$VLA_PY" -u scripts/train_smolvla_spatial.py   --repo_id lerobot/libero   --base_model lerobot/smolvla_base   --episodes_json configs/libero_spatial_episodes.json   --output_dir "$OUT"   --archive_dir "/webdav/Storage(default)/MyData/vla-rollout-bench-ckpts/smolvla_spatial_15k"   --steps 15000   --batch_size 64   --num_workers 4   --save_freq 5000   --log_freq 100   --lr 1e-4   --warmup_steps 1000   --decay_lr 2.5e-6   --save_step0   --save_final_opt

echo "=== [PHASE 2] Evaluate 0k / 5k / 10k / 15k checkpoints (100 eps each, s=10, d=10) ==="
for pair in "000000:0k" "005000:5k" "010000:10k" "015000:15k"; do
  STEP_DIR="${pair%%:*}"
  TAG="${pair##*:}"
  echo "--- Eval checkpoint $TAG ($STEP_DIR) ---"
  "$VLA_PY" -u scripts/step4_full_eval.py     --model_id "/root/workspace/vla-rollout-bench/$OUT/checkpoints/$STEP_DIR/pretrained_model"     --suite libero_spatial     --n_episodes 10     --n_action_steps 10     --num_steps 10     --output_dir "outputs/eval_smolvla_ft_${TAG}"     --no_videos
done

echo "=== TASK 1 ALL DONE ==="
df -h / /webdav
