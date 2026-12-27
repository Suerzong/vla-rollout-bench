# vla-rollout-bench

LIBERO + VLA (LeRobot / SmolVLA) rollout benchmarking workspace.

## 目录结构

```text
vla-rollout-bench/
├── env.sh                        # 环境变量快捷脚本（EGL 离屏渲染、HF 缓存、双虚拟环境路径）
├── scripts/
│   ├── step1_inspect_env.py      # Step 1：检查 LIBERO obs/action 并随机动作录像
│   ├── libero_sim_worker.py      # LIBERO 仿真子进程（运行在 .venv-sim，与 VLA 环境解耦）
│   └── step2_vla_rollout.py      # Step 2：SmolVLA / π0.5 通用闭环评测与双视角录像
└── outputs/                      # 本地渲染输出目录（git 默认忽略生成物）
```

## 快速开始

在已配置双虚拟环境（`VLA_PY` 跑 LeRobot/SmolVLA/π0.5，`SIM_PY` 跑 LIBERO/MuJoCo）的服务器上：

### Step 1：环境检查与随机动作录像

```bash
source env.sh
"$SIM_PY" scripts/step1_inspect_env.py
```

### Step 2：VLA 闭环评测（支持 `smolvla` 与 `pi05`）

```bash
source env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# SmolVLA 对照（n_action_steps=50 vs 10）
"$VLA_PY" scripts/step2_vla_rollout.py --model_id lerobot/smolvla_libero --n_action_steps 50
"$VLA_PY" scripts/step2_vla_rollout.py --model_id lerobot/smolvla_libero --n_action_steps 10

# π0.5 对比（n_action_steps=10）
"$VLA_PY" scripts/step2_vla_rollout.py --model_id lerobot/pi05_libero_finetuned_v044 --n_action_steps 10
```

## 实测基准（`libero_spatial` task 0，`seed=1000`，`denoise_steps=10`，A800-SXM4-80GB）

| 模型 | `n_action_steps` | 结果 | 步数 | 单步均摊耗时 | 动作抖动度 | 峰值显存 |
|---|---:|---|---:|---:|---:|---:|
| `lerobot/smolvla_libero` | 50 | SUCCESS | 78 | 9.10 ms/step | 0.1222 | 0.90 GB |
| `lerobot/smolvla_libero` | 10 | SUCCESS | 79 | 26.48 ms/step | 0.1466 | 0.90 GB |
| `lerobot/pi05_libero_finetuned_v044` | 10 | SUCCESS | 82 | 32.69 ms/step | 0.1201 | 7.12 GB |

## 说明

- `libero_sim_worker.py` 与 `step2_vla_rollout.py` 之间采用纯 Python `list` / `dtype+shape+bytes` 通信，避免 `.venv-vla`（NumPy 2.x）与 `.venv-sim`（NumPy 1.x）跨版本 `pickle` 冲突。
- `pi05` 离线加载时自动切到 `leo009/paligemma-3b-pt-224` 分词器；在 `lerobot 0.4.4` + `transformers 4.57.6` 环境下，若存在 `/root/VLA/src/inkant_vla/wrappers/pi05_compat.py`，会自动启用兼容补丁与 tied-weight 校验。
- `outputs/` 下的视频与产物默认被 `.gitignore` 忽略。
