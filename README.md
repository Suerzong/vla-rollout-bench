# vla-rollout-bench

LIBERO + VLA (LeRobot / SmolVLA) rollout benchmarking workspace.

## 目录结构

```text
vla-rollout-bench/
├── env.sh                        # 环境变量快捷脚本（EGL 离屏渲染、HF 缓存、双虚拟环境路径）
├── scripts/
│   └── step1_inspect_env.py      # Step 1：检查 LIBERO obs/action 并随机动作录像
└── outputs/                      # 本地渲染输出目录（git 默认忽略生成物）
```

## 快速开始

在已配置双虚拟环境（`VLA_PY` 跑 LeRobot/SmolVLA，`SIM_PY` 跑 LIBERO/MuJoCo）的服务器上：

```bash
source env.sh
"$SIM_PY" scripts/step1_inspect_env.py
```

运行后会：
1. 打印 `libero_spatial` 第 0 号任务的观测字典（`obs`）与 7 维动作空间（`action`）。
2. 执行 40 步随机动作，将主视角（`agentview_image`）与手腕视角（`robot0_eye_in_hand_image`）转正后左右拼接保存为 `outputs/step1_random_walk.mp4`（41 帧，20 fps）。

## 说明

- `step1_inspect_env.py` 直接调用 `libero.libero.envs.OffScreenRenderEnv` 并设置 `MUJOCO_GL=egl`，适配 VLA 与仿真拆分为独立虚拟环境的部署方式。
- `outputs/` 下的视频与产物默认被 `.gitignore` 忽略。
