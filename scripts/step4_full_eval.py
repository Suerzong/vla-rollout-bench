"""Step 4：LIBERO 全套考卷并行批量评测脚本（默认 10 题 × 10 局 = 100 局）。

适配 A800 双环境 (.venv-vla + .venv-sim)：
- 主进程运行在 .venv-vla 中，对同一任务的 n_episodes 个平行房间做 GPU batch 推理；
- 每个平行房间对应一个 .venv-sim 子进程 (libero_sim_worker.py)，使用线程池并行推进物理仿真；
- 自动兼容 lerobot/smolvla_libero 与 lerobot/pi05_libero_finetuned_v044（含兼容补丁与离线分词器）；
- 输出官方风格的 eval_info.json（含总体成功率、分题成功率、步数、抖动、耗时、显存）以及失败录像。
"""
import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import argparse
import copy
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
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
from lerobot.envs.utils import preprocess_observation
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.utils.constants import ACTION

from step2_vla_rollout import (
    PI05_FALLBACK_TOKENIZER_REPO,
    LiberoSubprocessEnv,
    apply_control_knobs,
    compute_action_jerk,
)
from vla_bench.temporal_ensembler import TemporalEnsembler

# 与 lerobot/envs/libero.py 官方 TASK_SUITE_MAX_STEPS 保持一致
TASK_SUITE_MAX_STEPS = {
    "libero_spatial": 280,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}

TASK_SUITE_N_TASKS = {
    "libero_spatial": 10,
    "libero_object": 10,
    "libero_goal": 10,
    "libero_10": 10,
    "libero_90": 90,
}


def stack_obs(obs_list):
    """把 B 个单环境观测字典（每项已带 batch=1 维）沿 dim=0 拼成 batch=B。"""
    first = obs_list[0]
    if isinstance(first, dict):
        return {k: stack_obs([o[k] for o in obs_list]) for k in first}
    if isinstance(first, np.ndarray):
        return np.concatenate(obs_list, axis=0)
    return obs_list


def extract_frame_single(raw_obs):
    """把单个环境的未翻转观测拼成转正的左右双视角图。"""
    pixels = raw_obs["pixels"]
    views = [img[0][::-1, ::-1] for img in pixels.values()]
    return np.ascontiguousarray(np.concatenate(views, axis=1))


def build_batched_policy_input(obs_list, task_text, env_preprocessor, preprocessor):
    batched = stack_obs(copy.deepcopy(obs_list))
    obs = preprocess_observation(batched)
    obs["task"] = [task_text] * len(obs_list)
    obs = env_preprocessor(obs)
    obs = preprocessor(obs)
    return obs


def load_policy_and_processors(model_id, suite, n_action_steps, num_steps, device):
    policy_cfg = PreTrainedConfig.from_pretrained(model_id)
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
        policy = load_pi05_policy_verified(policy_cls, model_id, config=policy_cfg)
    else:
        policy = policy_cls.from_pretrained(model_id)

    apply_control_knobs(policy, n_action_steps, num_steps)
    policy.to(device)
    policy.eval()

    preprocessor_overrides = {"device_processor": {"device": str(device)}}
    if policy_cfg.type == "pi05":
        preprocessor_overrides["tokenizer_processor"] = {
            "tokenizer_name": PI05_FALLBACK_TOKENIZER_REPO
        }

    # 支持从本地训练出来的 checkpoint 目录直接加载（无需联网/HF repo id）
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        model_id,
        preprocessor_overrides=preprocessor_overrides,
    )

    env_cfg = LiberoEnv(task=suite, task_ids=[0])
    try:
        env_preprocessor, env_postprocessor = make_env_pre_post_processors(env_cfg, policy.config)
    except TypeError:
        env_preprocessor, env_postprocessor = make_env_pre_post_processors(env_cfg)

    return policy, policy_cfg, env_preprocessor, env_postprocessor, preprocessor, postprocessor


def eval_single_task(
    *,
    task_id,
    n_episodes,
    suite,
    max_steps,
    seed,
    img_size,
    sim_python,
    worker_script,
    policy,
    env_preprocessor,
    env_postprocessor,
    preprocessor,
    postprocessor,
    device,
    videos_dir,
    save_all_failures,
    save_first_success,
    record_videos,
    pool,
    n_action_steps=10,
    use_ensemble=False,
    ensemble_horizon=30,
    exp_coeff=0.03,
):
    t_task_start = time.perf_counter()

    def _spawn(ep_idx):
        return LiberoSubprocessEnv(
            sim_python=sim_python,
            worker_script=worker_script,
            suite=suite,
            task_id=task_id,
            img_size=img_size,
        )

    envs = list(pool.map(_spawn, range(n_episodes)))
    task_name = envs[0].task_name
    task_language = envs[0].task_language
    n_init_states = envs[0].n_init_states

    try:
        def _reset(pair):
            ep_idx, env = pair
            init_id = ep_idx % n_init_states
            return env.reset(seed=seed + ep_idx, init_state_id=init_id)

        reset_results = list(pool.map(_reset, enumerate(envs)))
        obs_list = [r[0] for r in reset_results]

        torch.manual_seed(seed + task_id * 100)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + task_id * 100)
        policy.reset()
        if hasattr(preprocessor, "reset"):
            preprocessor.reset()
        if hasattr(postprocessor, "reset"):
            postprocessor.reset()

        active = [True] * n_episodes
        successes = [False] * n_episodes
        ep_steps = [0] * n_episodes
        ep_actions = [[] for _ in range(n_episodes)]
        frames_buf = [[extract_frame_single(obs_list[i])] for i in range(n_episodes)] if record_videos else None

        total_infer_sec = 0.0
        n_policy_calls = 0
        ensembler = (
            TemporalEnsembler(
                replan_stride=n_action_steps,
                ensemble_horizon=ensemble_horizon,
                exp_coeff=exp_coeff,
            )
            if use_ensemble
            else None
        )

        for step in range(max_steps):
            if not any(active):
                break

            if use_ensemble:
                need_replan = (step % n_action_steps == 0)
                policy_input = (
                    build_batched_policy_input(obs_list, task_language, env_preprocessor, preprocessor)
                    if need_replan
                    else None
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.inference_mode():
                    if need_replan:
                        first_act = policy.select_action(policy_input)
                        q_obj = (
                            policy._action_queue
                            if hasattr(policy, "_action_queue")
                            else policy._queues[ACTION]
                        )
                        rest = list(q_obj)
                        q_obj.clear()
                        full_chunk = torch.stack([first_act] + rest, dim=1)
                        ensembler.add_chunk(full_chunk)
                        n_policy_calls += 1
                    action_tensor = ensembler.step()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                total_infer_sec += time.perf_counter() - t0
            else:
                # 判断 policy 内部动作队列是否需要重算（用固定 batch_size=n_episodes 保持队列对齐）
                q_obj = None
                if hasattr(policy, "_action_queue"):
                    q_obj = policy._action_queue
                elif hasattr(policy, "_queues") and ACTION in policy._queues:
                    q_obj = policy._queues[ACTION]
                q_empty = (q_obj is None) or (len(q_obj) == 0)

                policy_input = (
                    build_batched_policy_input(obs_list, task_language, env_preprocessor, preprocessor)
                    if q_empty
                    else None
                )

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()

                with torch.inference_mode():
                    if q_empty:
                        action_tensor = policy.select_action(policy_input)
                    else:
                        # 队列非空时直接 popleft，避免 SmolVLAPolicy 对空字典调用 _prepare_batch
                        action_tensor = q_obj.popleft()

                if device.type == "cuda":
                    torch.cuda.synchronize()
                total_infer_sec += time.perf_counter() - t0
                if q_empty:
                    n_policy_calls += 1

            action_tensor = postprocessor(action_tensor)
            action_tensor = env_postprocessor({ACTION: action_tensor})[ACTION]
            actions_np = action_tensor.detach().cpu().numpy()

            active_indices = [i for i in range(n_episodes) if active[i]]

            def _step_one(i):
                return i, envs[i].step(actions_np[i])

            for i, (new_obs, _reward, terminated, truncated, info) in pool.map(_step_one, active_indices):
                obs_list[i] = new_obs
                ep_actions[i].append(actions_np[i].copy())
                ep_steps[i] += 1
                if record_videos:
                    frames_buf[i].append(extract_frame_single(new_obs))
                if terminated or truncated:
                    active[i] = False
                    successes[i] = bool(info.get("is_success", False))

        ep_records = []
        saved_videos = []
        first_success_saved = False
        for i in range(n_episodes):
            jerk = compute_action_jerk(ep_actions[i])
            video_rel = None
            if record_videos:
                should_save = (not successes[i] and save_all_failures) or (
                    successes[i] and save_first_success and not first_success_saved
                )
                if should_save:
                    tag = "ok" if successes[i] else "fail"
                    vpath = videos_dir / f"task{task_id}_ep{i}_{tag}.mp4"
                    imageio.mimsave(vpath, frames_buf[i], fps=20)
                    video_rel = str(vpath)
                    saved_videos.append(video_rel)
                    if successes[i]:
                        first_success_saved = True
            ep_records.append(
                {
                    "episode_idx": i,
                    "init_state_id": i % n_init_states,
                    "seed": seed + i,
                    "success": bool(successes[i]),
                    "steps": int(ep_steps[i]),
                    "jerk": round(float(jerk), 5),
                    "video": video_rel,
                }
            )

        n_succ = sum(successes)
        total_env_steps = sum(ep_steps)
        task_wall_sec = time.perf_counter() - t_task_start
        return {
            "task_id": task_id,
            "task_name": task_name,
            "task_language": task_language,
            "n_episodes": n_episodes,
            "n_success": n_succ,
            "pc_success": round(100.0 * n_succ / n_episodes, 2),
            "avg_steps": round(float(np.mean(ep_steps)), 2),
            "avg_jerk": round(float(np.mean([r["jerk"] for r in ep_records])), 5),
            "infer_sec": round(total_infer_sec, 3),
            "n_policy_calls": n_policy_calls,
            "ms_per_env_step": round(1000.0 * total_infer_sec / max(total_env_steps, 1), 3),
            "wall_sec": round(task_wall_sec, 2),
            "saved_videos": saved_videos,
            "episodes": ep_records,
        }
    finally:
        for env in envs:
            try:
                env.close()
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--suite", type=str, default="libero_spatial")
    parser.add_argument("--task_ids", type=str, default="all", help="'all' 或逗号分隔题号如 '0,1,2'")
    parser.add_argument("--n_episodes", type=int, default=10, help="每题评测局数（并行 batch=n_episodes）")
    parser.add_argument("--n_action_steps", type=int, default=None, help="覆盖默认 n_action_steps（不传则用模型官方默认）")
    parser.add_argument("--num_steps", type=int, default=10, help="流匹配去噪步数")
    parser.add_argument("--max_steps", type=int, default=None, help="单局最大步数（默认按官方 TASK_SUITE_MAX_STEPS）")
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--save_first_success", action="store_true", help="每题顺带存第 1 个成功录像")
    parser.add_argument("--no_videos", action="store_true", help="完全不存录像以进一步提速")
    parser.add_argument("--use_ensemble", action="store_true", help="启用 TemporalEnsembler 滑动窗口时序平滑")
    parser.add_argument("--ensemble_horizon", type=int, default=30)
    parser.add_argument("--exp_coeff", type=float, default=0.03)
    parser.add_argument(
        "--sim_python",
        type=str,
        default=os.environ.get("SIM_PY", "/root/VLA/.venv-sim/bin/python"),
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    videos_dir = out_dir / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_videos:
        videos_dir.mkdir(parents=True, exist_ok=True)

    n_total_tasks = TASK_SUITE_N_TASKS[args.suite]
    if args.task_ids.strip().lower() == "all":
        task_ids = list(range(n_total_tasks))
    else:
        task_ids = [int(x.strip()) for x in args.task_ids.split(",") if x.strip()]

    max_steps = args.max_steps if args.max_steps is not None else TASK_SUITE_MAX_STEPS[args.suite]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_all_start = time.perf_counter()
    print(f">>> [1/3] 加载模型: {args.model_id} | device={device}")

    # 若未指定 n_action_steps，先读 config 默认值
    tmp_cfg = PreTrainedConfig.from_pretrained(args.model_id)
    effective_action_steps = (
        args.n_action_steps if args.n_action_steps is not None else int(tmp_cfg.n_action_steps)
    )

    # 开启平滑时，让模型每次吐满完整 chunk_size 步交给平滑器管理
    queue_steps = int(tmp_cfg.chunk_size) if args.use_ensemble else effective_action_steps
    policy, policy_cfg, env_preprocessor, env_postprocessor, preprocessor, postprocessor = (
        load_policy_and_processors(
            args.model_id, args.suite, queue_steps, args.num_steps, device
        )
    )
    worker_script = SCRIPTS_DIR / "libero_sim_worker.py"

    print(
        f">>> [2/3] 开始全卷并行评测 | suite={args.suite} | tasks={len(task_ids)} | "
        f"n_episodes={args.n_episodes} (总计 {len(task_ids) * args.n_episodes} 局) | "
        f"n_action_steps={effective_action_steps} | num_steps={args.num_steps} | max_steps={max_steps}"
    )

    per_task = []
    with ThreadPoolExecutor(max_workers=max(1, args.n_episodes)) as pool:
        for idx, tid in enumerate(task_ids, start=1):
            tres = eval_single_task(
                task_id=tid,
                n_episodes=args.n_episodes,
                suite=args.suite,
                max_steps=max_steps,
                seed=args.seed,
                img_size=args.img_size,
                sim_python=args.sim_python,
                worker_script=worker_script,
                policy=policy,
                env_preprocessor=env_preprocessor,
                env_postprocessor=env_postprocessor,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                device=device,
                videos_dir=videos_dir,
                save_all_failures=True,
                save_first_success=args.save_first_success,
                record_videos=(not args.no_videos),
                pool=pool,
                n_action_steps=effective_action_steps,
                use_ensemble=args.use_ensemble,
                ensemble_horizon=args.ensemble_horizon,
                exp_coeff=args.exp_coeff,
            )
            per_task.append(tres)
            print(
                f"  [{idx:2d}/{len(task_ids)}] task {tid}: {tres['n_success']:2d}/{tres['n_episodes']} "
                f"({tres['pc_success']:6.2f}%) | avg_steps={tres['avg_steps']:6.1f} | "
                f"jerk={tres['avg_jerk']:.4f} | calls={tres['n_policy_calls']:2d} | "
                f"wall={tres['wall_sec']:.1f}s | {tres['task_name']}"
            )
            # 每跑完一题就落盘一次，防止长任务中途意外丢失进度
            _write_summary(out_dir, args, policy_cfg, effective_action_steps, max_steps, per_task, t_all_start, device)

    summary = _write_summary(out_dir, args, policy_cfg, effective_action_steps, max_steps, per_task, t_all_start, device)
    ov = summary["overall"]
    print(f"\n================ 全卷评测总成绩单 ================")
    print(f"模型         : {args.model_id} ({policy_cfg.type})")
    print(f"配置         : suite={args.suite} | n_action_steps={effective_action_steps} | num_steps={args.num_steps} | max_steps={max_steps}")
    print(f"总成功率     : {ov['n_success']}/{ov['total_episodes']} ({ov['pc_success']:.2f}%)")
    print(f"平均步数     : {ov['avg_steps']:.2f} | 平均抖动度: {ov['avg_jerk']:.4f}")
    print(f"峰值显存     : {ov['peak_vram_gb']:.2f} GB | 总耗时: {ov['total_wall_sec']:.1f} s")
    print(f"结果文件     : {(out_dir / 'eval_info.json').resolve()}\n")


def _write_summary(out_dir, args, policy_cfg, effective_action_steps, max_steps, per_task, t_all_start, device):
    total_eps = sum(t["n_episodes"] for t in per_task)
    total_succ = sum(t["n_success"] for t in per_task)
    all_eps = [e for t in per_task for e in t["episodes"]]
    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
    summary = {
        "model_id": args.model_id,
        "policy_type": policy_cfg.type,
        "suite": args.suite,
        "n_tasks_evaluated": len(per_task),
        "n_episodes_per_task": args.n_episodes,
        "n_action_steps": effective_action_steps,
        "use_ensemble": bool(args.use_ensemble),
        "ensemble_horizon": int(args.ensemble_horizon) if args.use_ensemble else None,
        "exp_coeff": float(args.exp_coeff) if args.use_ensemble else None,
        "chunk_size": int(policy_cfg.chunk_size),
        "num_steps": int(args.num_steps),
        "max_steps": int(max_steps),
        "seed": int(args.seed),
        "overall": {
            "n_success": total_succ,
            "total_episodes": total_eps,
            "pc_success": round(100.0 * total_succ / max(total_eps, 1), 2),
            "avg_steps": round(float(np.mean([e["steps"] for e in all_eps])), 2) if all_eps else 0.0,
            "avg_jerk": round(float(np.mean([e["jerk"] for e in all_eps])), 5) if all_eps else 0.0,
            "peak_vram_gb": round(peak_vram_gb, 2),
            "total_wall_sec": round(time.perf_counter() - t_all_start, 2),
        },
        "per_task": per_task,
    }
    with open(out_dir / "eval_info.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


if __name__ == "__main__":
    main()
