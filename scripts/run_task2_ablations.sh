#!/usr/bin/env bash
set -e
cd ~/workspace/vla-rollout-bench
source env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

echo "=== [1/4] smolvla_libero: n_action_steps=50, num_steps=10 ==="
"$VLA_PY" -u scripts/step4_full_eval.py \
  --model_id lerobot/smolvla_libero \
  --suite libero_spatial --n_episodes 10 \
  --n_action_steps 50 --num_steps 10 \
  --output_dir outputs/eval_smolvla_s50_d10 \
  --no_videos

echo "=== [2/4] smolvla_libero: n_action_steps=10, num_steps=10 + TemporalEnsembler ==="
"$VLA_PY" -u scripts/step4_full_eval.py \
  --model_id lerobot/smolvla_libero \
  --suite libero_spatial --n_episodes 10 \
  --n_action_steps 10 --num_steps 10 --use_ensemble \
  --output_dir outputs/eval_smolvla_s10_d10_smooth \
  --no_videos

echo "=== [3/4] pi05_libero_finetuned_v044: n_action_steps=20, num_steps=10 ==="
"$VLA_PY" -u scripts/step4_full_eval.py \
  --model_id lerobot/pi05_libero_finetuned_v044 \
  --suite libero_spatial --n_episodes 10 \
  --n_action_steps 20 --num_steps 10 \
  --output_dir outputs/eval_pi05_s20_d10 \
  --no_videos

echo "=== [4/4] pi05_libero_finetuned_v044: n_action_steps=50, num_steps=5 ==="
"$VLA_PY" -u scripts/step4_full_eval.py \
  --model_id lerobot/pi05_libero_finetuned_v044 \
  --suite libero_spatial --n_episodes 10 \
  --n_action_steps 50 --num_steps 5 \
  --output_dir outputs/eval_pi05_s50_d5 \
  --no_videos

echo "=== TASK 2 ALL DONE ==="
