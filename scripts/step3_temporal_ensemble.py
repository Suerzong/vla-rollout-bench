"""Step 3：步长兼容的时序动作平滑 (TemporalEnsembler) 同台对照评测脚本。

适配 A800 双环境 (.venv-vla + .venv-sim)，复用 scripts/step2_vla_rollout.py 中的
LiberoSubprocessEnv 与预处理管线，自动兼容 lerobot/smolvla_libero 与
lerobot/pi05_libero_finetuned_v044。
"""
import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import argparse
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
for p in (str(ROOT_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import imageio
import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnv
from lerobot.envs.factory import make_env_pre_post_processors
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.utils.constants import ACTION

from step2_vla_rollout import (
    PI05_FALLBACK_TOKENIZER_REPO,
    LiberoSubprocessEnv,
    apply_control_knobs,
    build_policy_input,
    compute_action_jerk,
    extract_frame,
)
from vla_bench.temporal_ensembler import TemporalEnsembler


def predict_full_chunk(policy, policy_input):
    """通过标准 select_action 链路一次提取完整的 50 步归一化动作块 (1, chunk_size, action_dim)。"""
    first_action = policy.select_action(policy_input)
    if hasattr(policy, "_action_queue") and len(policy._action_queue) > 0:
        rest = list(policy._action_queue)
        policy._action_queue.clear()
        return torch.stack([first_action] + rest, dim=1)
    if hasattr(policy, "_queues") and ACTION in policy._queues and len(policy._queues[ACTION]) > 0:
        rest = list(policy._queues[ACTION])
        policy._queues[ACTION].clear()
        return torch.stack([first_action] + rest, dim=1)
    batch = policy._prepare_batch(policy_input) if hasattr(policy, "_prepare_batch") else policy_input
    return policy.predict_action_chunk(batch)


def run_one_episode(
    *,
    use_ensemble: bool,
    policy,
    env,
    task_text,
    env_preprocessor,
    env_postprocessor,
    preprocessor,
    postprocessor,
    args,
    device,
):
    chunk_size = policy.config.chunk_size
    # 开启平滑时，让模型每次吐满完整 chunk_size 步交给平滑器管理；否则走默认硬截断队列
    queue_steps = chunk_size if use_ensemble else args.n_action_steps
    apply_control_knobs(policy, queue_steps, args.num_steps)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    raw_obs, _ = env.reset(seed=args.seed, init_state_id=args.init_state_id)
    policy.reset()
    if hasattr(preprocessor, "reset"):
        preprocessor.reset()
    if hasattr(postprocessor, "reset"):
        postprocessor.reset()

    ensembler = TemporalEnsembler(
        replan_stride=args.n_action_steps,
        ensemble_horizon=args.ensemble_horizon,
        exp_coeff=args.exp_coeff,
    )

    frames = [extract_frame(raw_obs)]
    executed_actions = []
    total_infer_sec = 0.0
    is_success = False
    chunk_shape_seen = None

    for step in range(args.max_steps):
        need_replan = (step % args.n_action_steps == 0)

        # 平滑模式下非重规划步无需重复构建图像输入，进一步省掉预处理开销
        if (not use_ensemble) or need_replan:
            policy_input = build_policy_input(raw_obs, task_text, env_preprocessor, preprocessor)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.inference_mode():
            if not use_ensemble:
                action_tensor = policy.select_action(policy_input)
            else:
                if need_replan:
                    full_chunk = predict_full_chunk(policy, policy_input)
                    if chunk_shape_seen is None:
                        chunk_shape_seen = tuple(full_chunk.shape)
                    ensembler.add_chunk(full_chunk)
                action_tensor = ensembler.step()

        if device.type == "cuda":
            torch.cuda.synchronize()
        total_infer_sec += time.perf_counter() - t0

        action_tensor = postprocessor(action_tensor)
        action_tensor = env_postprocessor({ACTION: action_tensor})[ACTION]
        action_np = action_tensor.detach().cpu().numpy()

        executed_actions.append(action_np[0].copy())
        raw_obs, reward, terminated, truncated, info = env.step(action_np)
        frames.append(extract_frame(raw_obs))

        if terminated or truncated:
            is_success = bool(info.get("is_success", False))
            break

    steps_run = len(executed_actions)
    ms_per_step = (total_infer_sec / max(steps_run, 1)) * 1000.0
    jerk = compute_action_jerk(executed_actions)
    peak_mem_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0

    short_name = args.model_id.split("/")[-1]
    tag = "smooth" if use_ensemble else "hardqueue"
    out_path = Path(
        f"outputs/step3_{short_name}_task{args.task_id}_s{args.n_action_steps}_d{args.num_steps}_{tag}.mp4"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out_path, frames, fps=20)

    return {
        "mode": f"时序平滑 (horizon={args.ensemble_horizon})" if use_ensemble else "默认硬切换队列",
        "success": is_success,
        "steps": steps_run,
        "ms_per_step": ms_per_step,
        "jerk": jerk,
        "peak_mem_gb": peak_mem_gb,
        "video": out_path,
        "chunk_shape": chunk_shape_seen,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="lerobot/smolvla_libero")
    parser.add_argument("--suite", type=str, default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--init_state_id", type=int, default=0)
    parser.add_argument("--n_action_steps", type=int, default=10, help="每隔几步重新看一次画面")
    parser.add_argument("--num_steps", type=int, default=10, help="流匹配去噪打磨步数")
    parser.add_argument("--ensemble_horizon", type=int, default=30, help="单次动作块参与融合的有效步长")
    parser.add_argument("--exp_coeff", type=float, default=0.03, help="历史动作指数衰减系数")
    parser.add_argument("--max_steps", type=int, default=300)
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument(
        "--sim_python",
        type=str,
        default=os.environ.get("SIM_PY", "/root/VLA/.venv-sim/bin/python"),
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(f">>> [1/3] 正在加载模型: {args.model_id} ...")
    policy_cfg = PreTrainedConfig.from_pretrained(args.model_id)
    policy_cls = get_policy_class(policy_cfg.type)
    if policy_cfg.type == "pi05":
        vla_src = "/root/VLA/src"
        if os.path.isdir(vla_src) and vla_src not in sys.path:
            sys.path.insert(0, vla_src)
        from inkant_vla.wrappers.pi05_compat import (
            apply_pi05_transformers_compat,
            load_pi05_policy_verified,
        )

        apply_pi05_transformers_compat()
        policy = load_pi05_policy_verified(policy_cls, args.model_id, config=policy_cfg)
    else:
        policy = policy_cls.from_pretrained(args.model_id)
    policy.to(device)
    policy.eval()

    preprocessor_overrides = {"device_processor": {"device": str(device)}}
    if policy_cfg.type == "pi05":
        preprocessor_overrides["tokenizer_processor"] = {
            "tokenizer_name": PI05_FALLBACK_TOKENIZER_REPO
        }

    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        args.model_id,
        preprocessor_overrides=preprocessor_overrides,
    )

    env_cfg = LiberoEnv(task=args.suite, task_ids=[args.task_id])
    try:
        env_preprocessor, env_postprocessor = make_env_pre_post_processors(env_cfg, policy.config)
    except TypeError:
        env_preprocessor, env_postprocessor = make_env_pre_post_processors(env_cfg)

    print(f">>> [2/3] 正在启动 {args.suite} 第 {args.task_id} 号考场 ...")
    worker_script = SCRIPTS_DIR / "libero_sim_worker.py"
    env = LiberoSubprocessEnv(
        sim_python=args.sim_python,
        worker_script=worker_script,
        suite=args.suite,
        task_id=args.task_id,
        img_size=args.img_size,
    )

    try:
        # GPU 预热
        raw_obs, _ = env.reset(seed=args.seed, init_state_id=args.init_state_id)
        task_text = env.task_language
        warmup_obs = build_policy_input(raw_obs, task_text, env_preprocessor, preprocessor)
        with torch.inference_mode():
            _ = policy.select_action(warmup_obs)

        print(
            f">>> [3/3] 开始同种子对照实验 | 指令: {task_text} | "
            f"n_action_steps={args.n_action_steps} | denoise_steps={args.num_steps}"
        )
        base_res = run_one_episode(
            use_ensemble=False,
            policy=policy,
            env=env,
            task_text=task_text,
            env_preprocessor=env_preprocessor,
            env_postprocessor=env_postprocessor,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            args=args,
            device=device,
        )
        smooth_res = run_one_episode(
            use_ensemble=True,
            policy=policy,
            env=env,
            task_text=task_text,
            env_preprocessor=env_preprocessor,
            env_postprocessor=env_postprocessor,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            args=args,
            device=device,
        )
    finally:
        env.close()

    jerk_drop_pct = (base_res["jerk"] - smooth_res["jerk"]) / max(base_res["jerk"], 1e-8) * 100.0

    print("\n================ 第三步：时序平滑对照成绩单 ================")
    print(
        f"| 模型 | 控制模式 (`s={args.n_action_steps}, d={args.num_steps}`) | 结果 | "
        f"执行步数 | 单步均摊耗时 | 动作抖动度 | 峰值显存 |"
    )
    print("| --- | --- | --- | ---: | ---: | ---: | ---: |")
    for r in (base_res, smooth_res):
        status = "成功 (SUCCESS)" if r["success"] else "失败 (FAILED)"
        print(
            f"| `{args.model_id}` | {r['mode']} | {status} | "
            f"{r['steps']} | {r['ms_per_step']:.2f} ms/step | {r['jerk']:.4f} | {r['peak_mem_gb']:.2f} GB |"
        )
    print(f"\n>>> 提取动作块形状: {smooth_res['chunk_shape']}")
    print(f">>> 核心收益: 动作抖动度相对下降 {jerk_drop_pct:.1f}%")
    print(f">>> 默认队列录像: {base_res['video'].resolve()}")
    print(f">>> 时序平滑录像: {smooth_res['video'].resolve()}\n")


if __name__ == "__main__":
    main()
