# VLA-Rollout-Bench: LIBERO-Spatial Fine-Tuning & Inference Control Benchmark

> **Status**: `v1.0` 基线完成（累计 **10 组 × 100 局 = 1,000 局**统一协议闭环评测）· **后续将持续增量精修（Incremental Refinement）**。

本仓库聚焦于 **Vision-Language-Action (VLA)** 流匹配策略在 `LIBERO-Spatial` 上的**单套件专精微调收敛规律**与**推理控制超参消融研究**，系统对比轻量策略 **`SmolVLA`（450M）** 与大规模策略 **`π0.5`（4.14B）** 在成功率、轨迹平滑度、推理吞吐与显存占用之间的量化权衡。

### 核心定量摘要（v1.0）

- **定向微调收敛曲线**：从 `lerobot/smolvla_base` 全量微调至 `libero_spatial`（`432` episodes / `52,970` 帧，`15,000` 步），100 局闭环成功率由 **`0.0%` → `86.0%` (5k) → `90.0%` (10k) → `94.0%` (15k)**，较官方多任务成品 `lerobot/smolvla_libero`（`86.0%`）提升 **`+8.0%`**，并以 **`1.16 GB`** 推理显存小幅超越默认配置 `π0.5`（`93.0%`, `8.41 GB`）。
- **推理控制调优增益**：`π0.5` 将重规划步长从 `n_action_steps=50` 加密至 **`20`** 后，成功率跃升至 **`98.0%`（`+5.0%`，8/10 题满分）** 且平均步数从 `119.5` 降至 `104.5`；将流匹配去噪步数从 `10` 减半至 **`5`** 后，总耗时下降 **`10.5%`**、动作抖动降至全场最低 **`0.0886`**，成功率稳定保持在 **`95.0%`**（较默认 `93.0%` 无性能退化，`+2.0%` 处于百局采样正常波动区间内）。
- **平滑器权衡验证**：自研步长兼容滑动窗口平滑器 `TemporalEnsembler` 在 `SmolVLA (s=10)` 上将动作抖动度降低 **`36.1%`**（`0.1475 → 0.0943`），但整体成功率从 `86.0%` 降至 `79.0%`（配对反转分析：**10 局受损 vs. 3 局救回**），实证了全局无差别平滑在接触密集与夹爪切换阶段的滞后代价。

---

## 1. Evaluation Protocol & Metrics

所有实验严格遵循同一闭环评测协议，确保跨模型、跨超参、跨训练步数结果可直接横向比较：

- **评测基准**：`libero_spatial` 全部 `10` 道任务（`T0–T9`），每道任务使用官方固定初始状态 `init_state_id ∈ {0, …, 9}`（对应 `seed = 1000 + i`），每组共计 **100 局**，单局最大步数 `max_steps = 280`（对齐 LeRobot 官方 `TASK_SUITE_MAX_STEPS["libero_spatial"]`）。
- **推理架构**：采用双进程解耦架构（策略进程与 `LIBERO/MuJoCo` 物理仿真子进程通过无 NumPy 版本依赖的二进制协议 IPC 通信），以 `batch_size = 10` 并行推进同一任务的 10 个仿真实例；观测端严格对齐 `LiberoProcessorStep`（180° 相机翻转与四元数至轴角转换），`π0.5` 加载过程执行 `tied-weight` 校验以防止静默随机权重回退。
- **评估指标**：
  - **Success Rate (SR, %)**：100 局中触发环境 `check_success()` 的比例。
  - **Mean Steps**：单局平均执行步数（越低表示任务完成越干脆）。
  - **Mean Action Jerk ($J$)**：二阶差分动作抖动度（越低越平滑）：

$$
J = \frac{1}{T-2}\sum_{t=1}^{T-2} \left\| \mathbf{a}_{t+1} - 2\mathbf{a}_t + \mathbf{a}_{t-1} \right\|_2
$$

  - **Peak VRAM / Wall Time**：`batch_size = 10` 推理峰值显存与完成 100 局评测的总耗时（硬件：单卡 `A800-SXM4-80GB`）。

---

## 2. Experiment I: Specialized Fine-Tuning Convergence (`SmolVLA-Base → LIBERO-Spatial`)

![Fine-Tuning Learning Curve](assets/figures/fig1_finetune_learning_curve.png)

### 2.1 训练配置摘要

| 配置项 | 取值 | 说明 |
|---|---|---|
| 基座模型 | `lerobot/smolvla_base`（450.05M） | 可训练参数 `402.74M`（`freeze_vision_encoder=False`, `train_expert_only=False`） |
| 特征对齐 | `state(8)`, `camera1/2(3×256×256)`, `action(7)` | 重映射 `image→camera1`, `image2→camera2`，基于 `lerobot/libero` 重建 `MEAN_STD` 归一化 |
| 训练子集 | `lerobot/libero` v3.0（`task_index 30..39`） | 精确匹配 `libero_spatial` 全部 **`432` episodes / `52,970` 帧** |
| 优化与精度 | AdamW, `lr=1e-4 → 2.5e-6`, `bs=64`, `bf16` | `betas=(0.9, 0.95)`, `warmup=1000`, `grad_clip=10.0`, `pyav` 视频解码 |
| 总步数 / 耗时 | `15,000` 步 / **`299.1 min`**（≈ 18.1 epochs） | 训练峰值显存 **`62.64 GB`**；Flow-Matching Loss `0.53801 → 0.00389`（**−138×**） |

### 2.2 学习曲线与基线对照（100 局统一协议，`s=10, d=10`）

| 模型 / 训练步数 | 累计训练耗时 | 最终 Loss | `grad_norm` | **总成功率 (SR)** | 平均步数 | 平均抖动 ($J$) | 峰值显存 | 分题得分 (`T0–T9`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `0k`（对齐零样本 `smolvla_base`） | 0 m | `0.53801` | 3.7684 | **0.0%** (0/100) | 280.00 | 0.9230 | 1.16 GB | `0,0,0,0,0,0,0,0,0,0` |
| `5k` | 99.7 m | `0.01241` | 0.1571 | **86.0%** (86/100) | 127.53 | 0.2380 | 1.16 GB | `10,8,10,10,6,7,10,7,9,9` |
| `10k` | 199.4 m | `0.00538` | 0.0657 | **90.0%** (90/100) | 118.53 | 0.1541 | 1.16 GB | `10,9,9,10,7,9,10,10,10,6` |
| **`15k`（Ours）** | **299.1 m** | **`0.00389`** | **0.0571** | **94.0%** (94/100) | **112.69** | **0.1421** | **1.16 GB** | **`10,9,9,10,8,9,10,10,10,9`** |
| *参考：官方 `smolvla_libero`* | — | — | — | *86.0%* (86/100) | *128.36* | *0.1475* | *1.16 GB* | *`9,9,10,10,7,9,10,6,8,8`* |
| *参考：官方 `π0.5` 默认 (`s=50`)* | — | — | — | *93.0%* (93/100) | *119.46* | *0.0981* | *8.41 GB* | *`10,10,10,9,9,8,10,10,7,10`* |

> **关键发现与适用边界（Scope & Trade-off）**：
> 1. **5k 步即追平官方成品**：仅训练 99.7 分钟即达到 `86.0%`；15k 步升至 `94.0%`，此前最弱的灶台题 `T7`（训练集中仅 `35` 条演示，为全套最少）由 `6/10` 提升至 **`10/10`**。
> 2. **单套件专精 vs. 多任务泛化**：官方 `lerobot/smolvla_libero` 在全部 40 道任务（4 个套件）上联合训练，而本实验针对 `libero_spatial` 10 道任务做单套件专精微调。因此 **`+8.0%` 增益反映的是分布专精收益，并不意味着跨套件通用能力更强**；在未见过的 `libero_object` / `libero_goal` 等套件上预期存在遗忘退化（将在 `v1.3` 定量评测）。

---

## 3. Experiment II: Inference Control & Architecture Ablation (`SmolVLA` vs. `π0.5`)

![Inference Control Trade-off and Per-Task Breakdown](assets/figures/fig2_control_ablation_tradeoff.png)

### 3.1 六组推理控制消融总表（600 局，`libero_spatial`）

| 模型 | 重规划步长 `s` | 去噪步数 `d` | 时序平滑 | **总成功率 (SR)** | 平均步数 | 平均抖动 ($J$) | 峰值显存 | 总耗时 | 分题得分 (`T0–T9`) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| `lerobot/smolvla_libero` | 10 | 10 | Off（基准） | **86.0%** | **128.36** | 0.1475 | 1.16 GB | 365.0 s | `9,9,10,10,7,9,10,6,8,8` |
| `lerobot/smolvla_libero` | 50 | 10 | Off（开环） | **71.0%** (`−15%`) | 154.64 | 0.1244 | 1.16 GB | 326.2 s | `6,8,9,9,5,5,10,6,5,8` |
| `lerobot/smolvla_libero` | 10 | 10 | On (`h=30`) | **79.0%** (`−7%`) | 141.37 | **0.0943** (`−36.1%`) | 1.16 GB | 343.2 s | `9,8,10,10,7,7,8,7,7,6` |
| `lerobot/pi05_libero_finetuned_v044` | 50 | 10 | Off（基准） | **93.0%** | 119.46 | 0.0981 | 8.41 GB | 339.1 s | `10,10,10,9,9,8,10,10,7,10` |
| `lerobot/pi05_libero_finetuned_v044` | **20** | 10 | Off | **98.0%** (**`+5%`**) | **104.50** | 0.0982 | 8.41 GB | 344.6 s | **`10,10,10,10,9,9,10,10,10,10`** |
| `lerobot/pi05_libero_finetuned_v044` | 50 | **5** | Off | **95.0%** (`+2%`) | 113.40 | **0.0886** | 8.41 GB | **303.4 s** (`−10.5%`) | `10,9,10,10,10,9,10,10,7,10` |

### 3.2 核心结论

1. **小模型对闭环重规划频率极度敏感**：`SmolVLA` 由 `s=10` 放宽为开环 `s=50` 后成功率暴跌 **`15.0%`**（`86% → 71%`）；而 `π0.5` 将默认的 `s=50` 加密至 `s=20` 后，成功率从 `93.0%` 跃升至 **`98.0%`**（`T8` 由 `7→10`，`T3` 由 `9→10`，`T5` 由 `8→9`），且未引入额外抖动（`0.0981 → 0.0982`）。
2. **流匹配去噪步数存在明显算力冗余**：`π0.5` 将 ODE 积分步数从 `10` 减半至 `5`，总耗时下降 **`10.5%`**、平均抖动降至全场最低 **`0.0886`**，成功率稳定保持在 **`95.0%`**（较默认 `93.0%` 无性能退化，`+2.0%` 处于百局采样正常波动区间内）。
3. **`TemporalEnsembler` 的平滑度—响应性权衡（负面结果诚实记录）**：尽管滑动窗口余弦渐入渐出融合在 `SmolVLA (s=10)` 上将平均抖动砍掉 **`36.1%`**（`0.1475 → 0.0943`），并救回了 `task0_ep4`、`task7_ep0`、`task9_ep6` 这 **3 局**高抖动失败局，但同时使 **10 局**原本成功的回合反转为超时失败（集中在 `T5: ep1/8`、`T6: ep0/5`、`T9: ep1/3/7` 等）。当前对 7 维动作（含离散夹爪通道）施加无差别全局融合，可能会钝化夹爪开合与短距精准对准的瞬态响应。

---

## 4. Repository Structure & Reproduction

```text
vla-rollout-bench/
├── assets/figures/                   # 论文级收敛曲线与消融对比图
├── configs/
│   └── libero_spatial_episodes.json  # libero_spatial 432 条 episode 索引
├── vla_bench/
│   └── temporal_ensembler.py         # 步长兼容滑动窗口时序动作平滑器
├── scripts/
│   ├── libero_sim_worker.py          # 独立 LIBERO/MuJoCo 仿真子进程
│   ├── step1_inspect_env.py          # 环境观测/动作检查与随机动作录像
│   ├── step2_vla_rollout.py          # 单局闭环评测（SmolVLA / π0.5 通用）
│   ├── step3_temporal_ensemble.py    # 单局同种子平滑对照脚本
│   ├── step4_full_eval.py            # 10 题 × 10 局并行批量评测（含 --use_ensemble）
│   ├── train_smolvla_spatial.py      # SmolVLA-Base → LIBERO-Spatial 微调脚本
│   ├── plot_benchmark_curves.py      # 从 JSON 自动重绘本文全部曲线图
│   ├── run_task1_pipeline.sh         # 任务一训练+四节点评测流水线
│   └── run_task2_ablations.sh        # 任务二四组推理消融流水线
├── EXPERIMENT_INDEX.md               # 全实验组台账与配对验尸清单
└── README.md                         # 本报告
```

### 复现入口

```bash
# 1. 并行全卷 100 局评测（可选 --n_action_steps / --num_steps / --use_ensemble）
"$VLA_PY" -u scripts/step4_full_eval.py \
  --model_id lerobot/pi05_libero_finetuned_v044 \
  --suite libero_spatial --n_episodes 10 \
  --n_action_steps 20 --num_steps 10 \
  --output_dir outputs/eval_pi05_s20_d10

# 2. SmolVLA-Base 单套件定向微调（15,000 步）
"$VLA_PY" -u scripts/train_smolvla_spatial.py \
  --repo_id lerobot/libero \
  --base_model lerobot/smolvla_base \
  --episodes_json configs/libero_spatial_episodes.json \
  --output_dir outputs/train_smolvla_spatial_15k \
  --steps 15000 --batch_size 64 --save_freq 5000 --save_step0

# 3. 从实验 JSON 重新生成全部曲线图
python scripts/plot_benchmark_curves.py
```

---

## 5. Ongoing Incremental Refinement Roadmap（后续增量精修计划）

> 本仓库当前为 **`v1.0` 基准版本**，后续将基于现有实验证据持续进行增量精修与复核：

- **`v1.1` 失败分类与配对录像验尸**：针对性补录 `TemporalEnsembler` 13 组反转局与 `15k` 微调模型仅剩的 6 局残余失败（`task1_ep7`、`task2_ep3`、`task4_ep1`、`task4_ep4`、`task5_ep4`、`task9_ep6`）的并排视频，完成物理失效模式归类（抓偏、夹滑、释放偏心、抽屉碰撞等），详见 [EXPERIMENT_INDEX.md](EXPERIMENT_INDEX.md)。
- **`v1.2` 夹爪解耦与自适应时序平滑**：将夹爪通道从平滑窗口中解耦（保持离散开合响应），并系统扫描 `ensemble_horizon` 与指数衰减系数，验证能否在压低抖动的同时消除 `-7%` 的成功率损失。
- **`v1.3` 跨套件泛化、多种子统计与训练效率对照**：
  - 将 `s=20` / `d=5` 推理调优迁移至自训 `15k` 权重；
  - 在 `libero_object` / `libero_goal` 上定量测试单套件专精微调的遗忘幅度；
  - 补充多随机种子均值 ± 标准差、LoRA 与全量微调效率对比，并精选代表性前后对比录像归档至 `assets/demos/`。
