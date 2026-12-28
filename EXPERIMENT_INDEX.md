# EXPERIMENT_INDEX — 本地实验台账与配对验尸清单

> 生成时间：2026-12-28｜当前状态：已按要求暂停推送 GitHub，未删除任何实验结果或视频，未改动既有脚本/日志/JSON。

---

## 一、目录结构与归类核对

本机工作区 `/data/repos/robotics/vla-rollout-bench/` 根目录**无散落的临时脚本或日志文件**，无需移动或删除任何文件：

```text
vla-rollout-bench/
├── .gitignore
├── env.sh                  # 服务器环境变量快捷脚本（EGL 离屏渲染、HF 缓存、双虚拟环境路径）
├── README.md               # 仓库说明
├── EXPERIMENT_INDEX.md     # 本文件：本地实验台账与配对验尸清单
├── configs/                # 数据子集索引配置
├── logs/                   # 后台任务完整运行日志
├── scripts/                # 全部运行/训练/评测脚本
├── vla_bench/              # 可复用的控制算法包
└── outputs/                # 全部评测报告、训练摘要、演示视频与失败录像（git 默认忽略）
```

### 各子目录文件清单

**`scripts/`（8 个）**
| 文件 | 一句话用途 |
|---|---|
| `libero_sim_worker.py` | 运行在 `.venv-sim` 中的 LIBERO 仿真子进程，与 VLA 环境解耦通信 |
| `step1_inspect_env.py` | Step 1：检查 `libero_spatial` 观测/动作空间并随机动作 40 步录像 |
| `step2_vla_rollout.py` | Step 2：兼容 `smolvla` 与 `pi05` 的单局闭环评测与双视角录像脚本 |
| `step3_temporal_ensemble.py` | Step 3：单局同种子对比硬切换队列 vs `TemporalEnsembler` |
| `step4_full_eval.py` | Step 4：10 题 × 10 局并行批量评测脚本（支持 `--use_ensemble`） |
| `train_smolvla_spatial.py` | 任务一：从 `lerobot/smolvla_base` 微调 `libero_spatial`（432 eps，bf16） |
| `run_task1_pipeline.sh` | 任务一流水线脚本：15k 训练 + 0k/5k/10k/15k 四次 100 局评测 |
| `run_task2_ablations.sh` | 任务二流水线脚本：连续执行 4 组推理控制参数消融（各 100 局） |

**`vla_bench/`（2 个）**
| 文件 | 一句话用途 |
|---|---|
| `__init__.py` | 导出 `TemporalEnsembler` |
| `temporal_ensembler.py` | 步长兼容的滑动窗口余弦渐入渐出 + 指数衰减动作平滑器 |

**`logs/`（2 个）**
| 文件 | 一句话用途 |
|---|---|
| `task1_pipeline.log` | 任务一（15k 微调 + 0k/5k/10k/15k 评测）完整终端日志 |
| `task2_ablations.log` | 任务二（4 组参数调优消融）完整终端日志 |

**`configs/`（1 个）**
| 文件 | 一句话用途 |
|---|---|
| `libero_spatial_episodes.json` | 精确匹配的 `libero_spatial` 432 条 episode 索引（`task_index 30..39`，`1261..1692`，52,970 帧） |

---

## 二、全部实验组台账（`outputs/` 总览）

### 2.1 全卷 100 局评测组（10 组 `outputs/eval_*/`）

> 统一协议：`libero_spatial` 10 题 × 10 个官方 `init_states` = 100 局，`max_steps=280`。

| 文件夹名称 | 一句话用途 | 模型 / 配置 | 总成功率 | 平均步数 | 平均抖动度 | 本地 `.mp4` 数量 |
|---|---|---|---:|---:|---:|---:|
| `eval_smolvla_spatial_full` | 官方 `smolvla_libero` 基准（无平滑） | `lerobot/smolvla_libero`, `s=10, d=10, smooth=False` | **86/100 (86.0%)** | 128.36 | 0.14753 | 14（全部 `*_fail.mp4`） |
| `eval_smolvla_s50_d10` | `smolvla_libero` 开环长步长对照 | `lerobot/smolvla_libero`, `s=50, d=10, smooth=False` | **71/100 (71.0%)** | 154.64 | 0.12436 | 0（`--no_videos`） |
| `eval_smolvla_s10_d10_smooth` | `smolvla_libero` + `TemporalEnsembler` | `lerobot/smolvla_libero`, `s=10, d=10, smooth=True (h=30)` | **79/100 (79.0%)** | 141.37 | 0.09428 | 0（`--no_videos`） |
| `eval_pi05_spatial_full` | 官方 `pi05_libero_finetuned_v044` 基准 | `lerobot/pi05_libero_finetuned_v044`, `s=50, d=10, smooth=False` | **93/100 (93.0%)** | 119.46 | 0.09811 | 7（全部 `*_fail.mp4`） |
| `eval_pi05_s20_d10` | `pi05` 加密重规划消融 | `lerobot/pi05_libero_finetuned_v044`, `s=20, d=10, smooth=False` | **98/100 (98.0%)** | 104.50 | 0.09822 | 0（`--no_videos`） |
| `eval_pi05_s50_d5` | `pi05` 去噪步数减半消融 | `lerobot/pi05_libero_finetuned_v044`, `s=50, d=5, smooth=False` | **95/100 (95.0%)** | 113.40 | 0.08855 | 0（`--no_videos`） |
| `eval_smolvla_ft_0k` | `smolvla_base` 特征对齐零样本基线 | `checkpoints/000000/pretrained_model`, `s=10, d=10` | **0/100 (0.0%)** | 280.00 | 0.92301 | 0（`--no_videos`） |
| `eval_smolvla_ft_5k` | `smolvla_base` 微调 5k 步 checkpoint | `checkpoints/005000/pretrained_model`, `s=10, d=10` | **86/100 (86.0%)** | 127.53 | 0.23803 | 0（`--no_videos`） |
| `eval_smolvla_ft_10k` | `smolvla_base` 微调 10k 步 checkpoint | `checkpoints/010000/pretrained_model`, `s=10, d=10` | **90/100 (90.0%)** | 118.53 | 0.15412 | 0（`--no_videos`） |
| `eval_smolvla_ft_15k` | `smolvla_base` 微调 15k 步最终 checkpoint | `checkpoints/015000/pretrained_model`, `s=10, d=10` | **94/100 (94.0%)** | 112.69 | 0.14208 | 0（`--no_videos`） |

### 2.2 训练产物目录（1 组）

| 文件夹名称 | 内容与核心指标 |
|---|---|
| `train_smolvla_spatial_15k` | `train_summary.json`：`15000` 步，`299.2 min`，最终 Loss `0.00389`，峰值显存 `62.64 GB`；`000000/005000/010000/015000` 四个 `pretrained_model/` 已归档至 WebDAV `/webdav/Storage(default)/MyData/vla-rollout-bench-ckpts/smolvla_spatial_15k/` |

### 2.3 Step 1–3 单局演示视频与样本图（直接位于 `outputs/`）

- `dataset_sample_ep1261.png`（`lerobot/libero` 训练帧方向核对样本图）
- `step1_random_walk.mp4`（Step 1 随机动作 40 步双视角录像）
- `step2_smolvla_libero_task0_steps50.mp4`、`step2_smolvla_libero_task0_steps10.mp4`、`step2_pi05_libero_finetuned_v044_task0_steps10.mp4`（Step 2 单局闭环录像 × 3）
- `step3_smolvla_libero_task0_s10_d10_{hardqueue,smooth}.mp4`、`step3_smolvla_libero_task0_s10_d5_{hardqueue,smooth}.mp4`、`step3_pi05_libero_finetuned_v044_task0_s10_d10_{hardqueue,smooth}.mp4`（Step 3 单局平滑对照录像 × 6）

---

## 三、【加 vs 不加平滑器】同局反转验尸清单

对比组：`outputs/eval_smolvla_spatial_full/eval_info.json`（`s=10, d=10` 无平滑，**86%**）vs `outputs/eval_smolvla_s10_d10_smooth/eval_info.json`（`s=10, d=10` 有平滑，**79%**）。

> **视频可用性说明（如实标注，无虚构路径）**：
> - `eval_smolvla_s10_d10_smooth` 当时以 `--no_videos` 运行，因此**没有任何有平滑 `.mp4` 文件**。
> - `eval_smolvla_spatial_full` 当时以 `--save_first_success` 运行，且仅拉回了全部 **14 个 `*_fail.mp4`** 到本机（当时服务器只额外录过 `task6_ep0_ok.mp4`、未拉回本地；其余 9 局无平滑成功局均未录制视频）。

### (A) 平滑器帮倒忙局（10 局：无平滑成功 → 加平滑失败）

| # | 题号_局号 | `init_state_id` / `seed` | 无平滑结果 | 加平滑结果 | 无平滑视频路径（本机） | 有平滑视频路径（本机） |
|---:|---|---|---|---|---|---|
| 1 | `task0_ep2` | `init=2 / seed=1002` | OK (78步, jerk=0.13764) | FAIL (280步, jerk=0.21173) | 本地无（成功局未录制） | 本地无（`--no_videos`） |
| 2 | `task1_ep1` | `init=1 / seed=1001` | OK (99步, jerk=0.10951) | FAIL (280步, jerk=0.13951) | 本地无（成功局未录制） | 本地无（`--no_videos`） |
| 3 | `task5_ep1` | `init=1 / seed=1001` | OK (94步, jerk=0.11587) | FAIL (280步, jerk=0.15983) | 本地无（成功局未录制） | 本地无（`--no_videos`） |
| 4 | `task5_ep8` | `init=8 / seed=1008` | OK (91步, jerk=0.11438) | FAIL (280步, jerk=0.13302) | 本地无（成功局未录制） | 本地无（`--no_videos`） |
| 5 | `task6_ep0` | `init=0 / seed=1000` | OK (106步, jerk=0.10476) | FAIL (280步, jerk=0.15631) | 本地无（当时服务器曾录 `task6_ep0_ok.mp4`，未拉回本机） | 本地无（`--no_videos`） |
| 6 | `task6_ep5` | `init=5 / seed=1005` | OK (116步, jerk=0.11895) | FAIL (280步, jerk=0.11745) | 本地无（成功局未录制） | 本地无（`--no_videos`） |
| 7 | `task8_ep4` | `init=4 / seed=1004` | OK (194步, jerk=0.28880) | FAIL (280步, jerk=0.25911) | 本地无（成功局未录制） | 本地无（`--no_videos`） |
| 8 | `task9_ep1` | `init=1 / seed=1001` | OK (121步, jerk=0.11373) | FAIL (280步, jerk=0.12845) | 本地无（成功局未录制） | 本地无（`--no_videos`） |
| 9 | `task9_ep3` | `init=3 / seed=1003` | OK (120步, jerk=0.10638) | FAIL (280步, jerk=0.22500) | 本地无（成功局未录制） | 本地无（`--no_videos`） |
| 10 | `task9_ep7` | `init=7 / seed=1007` | OK (114步, jerk=0.11996) | FAIL (280步, jerk=0.11994) | 本地无（成功局未录制） | 本地无（`--no_videos`） |

### (B) 平滑器救回局（3 局：无平滑失败 → 加平滑成功）

| # | 题号_局号 | `init_state_id` / `seed` | 无平滑结果 | 加平滑结果 | 无平滑视频路径（**本机已有**） | 有平滑视频路径（本机） |
|---:|---|---|---|---|---|---|
| 1 | `task0_ep4` | `init=4 / seed=1004` | FAIL (280步, jerk=0.35410) | OK (106步, jerk=0.13209) | `/data/repos/robotics/vla-rollout-bench/outputs/eval_smolvla_spatial_full/videos/task0_ep4_fail.mp4` | 本地无（`--no_videos`） |
| 2 | `task7_ep0` | `init=0 / seed=1000` | FAIL (280步, jerk=0.35432) | OK (124步, jerk=0.08461) | `/data/repos/robotics/vla-rollout-bench/outputs/eval_smolvla_spatial_full/videos/task7_ep0_fail.mp4` | 本地无（`--no_videos`） |
| 3 | `task9_ep6` | `init=6 / seed=1006` | FAIL (280步, jerk=0.32456) | OK (126步, jerk=0.09130) | `/data/repos/robotics/vla-rollout-bench/outputs/eval_smolvla_spatial_full/videos/task9_ep6_fail.mp4` | 本地无（`--no_videos`） |

---

## 四、【15k 微调模型（94%）】仅剩的 6 局失败清单

数据来源：`outputs/eval_smolvla_ft_15k/eval_info.json`（`s=10, d=10`）。

> **视频可用性说明**：`eval_smolvla_ft_15k` 当时以 `--no_videos` 运行，6 局 15k 录像尚未生成；其中 `task4_ep4`、`task5_ep4`、`task9_ep6` 3 局在官方 `smolvla_libero` 上同样失败，本机已有对应基线失败录像可供参考对比。

| # | 题号_局号 | `init_state_id` / `seed` | 步数 | `jerk` | 任务提示词 | 15k 视频路径 | 同局官方基线参考视频（本机） |
|---:|---|---|---:|---:|---|---|---|
| 1 | `task1_ep7` | `init=7 / seed=1007` | 280 | 0.12952 | `pick up the black bowl next to the ramekin and place it on the plate` | 未录制（`--no_videos`） | 无（官方基线该局成功） |
| 2 | `task2_ep3` | `init=3 / seed=1003` | 280 | 0.21456 | `pick up the black bowl from table center and place it on the plate` | 未录制（`--no_videos`） | 无（官方基线该局成功） |
| 3 | `task4_ep1` | `init=1 / seed=1001` | 280 | 0.35094 | `pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate` | 未录制（`--no_videos`） | 无（官方基线该局成功） |
| 4 | `task4_ep4` | `init=4 / seed=1004` | 280 | 0.36874 | `pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate` | 未录制（`--no_videos`） | `/data/repos/robotics/vla-rollout-bench/outputs/eval_smolvla_spatial_full/videos/task4_ep4_fail.mp4` |
| 5 | `task5_ep4` | `init=4 / seed=1004` | 280 | 0.60287 | `pick up the black bowl on the ramekin and place it on the plate` | 未录制（`--no_videos`） | `/data/repos/robotics/vla-rollout-bench/outputs/eval_smolvla_spatial_full/videos/task5_ep4_fail.mp4` |
| 6 | `task9_ep6` | `init=6 / seed=1006` | 280 | 0.42437 | `pick up the black bowl on the wooden cabinet and place it on the plate` | 未录制（`--no_videos`） | `/data/repos/robotics/vla-rollout-bench/outputs/eval_smolvla_spatial_full/videos/task9_ep6_fail.mp4` |

---

## 五、后续如何快速补录这批定向验尸视频

由于 `agibot-track3` 实例已停止并释放资源，下次开启 GPU 会话时（直接复用 WebDAV 上的 `015000/pretrained_model` 与缓存的 `lerobot/smolvla_libero`），只需针对性重放上述 **13 组反转局（26 段配对视频）+ 6 局 15k 失败局**（按 `(task_id, init_state_id, seed)` 精准复现），约 **2 分钟** 即可把全部缺失的 `.mp4` 并排补齐。
