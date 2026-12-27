"""Step 2：双模型通吃版 VLA 闭环评测脚本（支持 lerobot/smolvla_libero 与 lerobot/pi05_libero_finetuned_v044）。

运行在 .venv-vla ($VLA_PY) 中，通过子进程 scripts/libero_sim_worker.py 调用 .venv-sim ($SIM_PY)
里的 LIBERO OffScreenRenderEnv，同时完整复用 LeRobot 官方的 PreTrainedConfig /
LiberoProcessorStep / make_pre_post_processors 管线。
"""
import os

# 后台显卡无头渲染（若 env.sh 已设置 HF_HOME，这里不会覆盖它）
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import argparse
import copy
import pickle
import struct
import subprocess
import time
from pathlib import Path

import imageio
import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnv
from lerobot.envs.factory import make_env_pre_post_processors
from lerobot.envs.utils import preprocess_observation
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.utils.constants import ACTION

PI05_FALLBACK_TOKENIZER_REPO = "leo009/paligemma-3b-pt-224"


class LiberoSubprocessEnv:
    """用子进程桥接 .venv-sim 里的 LIBERO OffScreenRenderEnv。"""

    def __init__(self, sim_python, worker_script, suite, task_id, img_size=256):
        self.proc = subprocess.Popen(
            [sim_python, str(worker_script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
        )
        resp = self._call(
            {"cmd": "init", "suite": suite, "task_id": task_id, "img_size": img_size}
        )
        self.task_name = resp["task_name"]
        self.task_language = resp["task_language"]
        self.n_init_states = resp["n_init_states"]

    def _call(self, payload):
        raw = pickle.dumps(payload, protocol=4)
        self.proc.stdin.write(struct.pack(">I", len(raw)))
        self.proc.stdin.write(raw)
        self.proc.stdin.flush()

        header = self.proc.stdout.read(4)
        if len(header) < 4:
            raise RuntimeError("LIBERO 子进程意外退出")
        (size,) = struct.unpack(">I", header)
        chunks = []
        remaining = size
        while remaining > 0:
            chunk = self.proc.stdout.read(remaining)
            if not chunk:
                raise RuntimeError("LIBERO 子进程通信中断")
            chunks.append(chunk)
            remaining -= len(chunk)
        resp = _unpack(pickle.loads(b"".join(chunks)))
        if not resp.get("ok", False):
            raise RuntimeError(f"LIBERO 子进程报错: {resp.get('error')}")
        return resp

    def reset(self, seed=1000, init_state_id=0, num_steps_wait=10):
        resp = self._call(
            {
                "cmd": "reset",
                "seed": seed,
                "init_state_id": init_state_id,
                "num_steps_wait": num_steps_wait,
            }
        )
        return _add_batch_dim(resp["obs"]), resp["info"]

    def step(self, action_np):
        act_1d = np.asarray(action_np, dtype=np.float64)
        if act_1d.ndim == 2:
            act_1d = act_1d[0]
        # 传纯 Python list，避免 NumPy 2.x -> 1.x pickle 不兼容
        resp = self._call({"cmd": "step", "action": act_1d.tolist()})
        return (
            _add_batch_dim(resp["obs"]),
            resp["reward"],
            resp["terminated"],
            resp["truncated"],
            resp["info"],
        )

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                self._call({"cmd": "close"})
            except Exception:
                pass
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


def _unpack(obj):
    if isinstance(obj, dict):
        if obj.get("__ndarray__") is True:
            return np.frombuffer(obj["data"], dtype=obj["dtype"]).reshape(obj["shape"]).copy()
        return {k: _unpack(v) for k, v in obj.items()}
    return obj


def _add_batch_dim(obj):
    if isinstance(obj, dict):
        return {k: _add_batch_dim(v) for k, v in obj.items()}
    if isinstance(obj, np.ndarray):
        return obj[None, ...]
    return obj


def extract_frame(raw_obs):
    """把主视角相机和手腕相机画面转正后左右拼接，方便存成双视角视频。"""
    pixels = raw_obs["pixels"]
    # raw_obs 里是未翻转的 LIBERO 原始图像，这里旋转 180° 供人眼观看
    views = [img[0][::-1, ::-1] for img in pixels.values()]
    return np.ascontiguousarray(np.concatenate(views, axis=1))


def build_policy_input(raw_obs, task_text, env_preprocessor, preprocessor):
    """把仿真器原始字典翻译成 VLA 模型需要的 GPU 张量。"""
    obs = preprocess_observation(copy.deepcopy(raw_obs))
    obs["task"] = [task_text]
    obs = env_preprocessor(obs)
    obs = preprocessor(obs)
    return obs


def apply_control_knobs(policy, n_action_steps, denoise_steps):
    """同时兼容 SmolVLA (num_steps) 与 π0.5 (num_inference_steps) 的参数覆写。"""
    targets = [policy.config]
    if hasattr(policy, "model") and hasattr(policy.model, "config"):
        targets.append(policy.model.config)

    for cfg in targets:
        if hasattr(cfg, "n_action_steps"):
            cfg.n_action_steps = n_action_steps
        if hasattr(cfg, "num_steps"):
            cfg.num_steps = denoise_steps
        if hasattr(cfg, "num_inference_steps"):
            cfg.num_inference_steps = denoise_steps


def compute_action_jerk(actions_list):
    """计算二阶差分动作抖动度: J = mean(||a_{t+1} - 2*a_t + a_{t-1}||_2)"""
    if len(actions_list) < 3:
        return 0.0
    arr = np.stack(actions_list, axis=0)
    second_diff = np.diff(arr, n=2, axis=0)
    return float(np.linalg.norm(second_diff, axis=-1).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="lerobot/smolvla_libero")
    parser.add_argument("--suite", type=str, default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=0, help="题号 (0~9)")
    parser.add_argument("--init_state_id", type=int, default=0, help="初始状态编号")
    parser.add_argument("--n_action_steps", type=int, default=50, help="看一眼画面连续执行几步 (1~50)")
    parser.add_argument("--num_steps", type=int, default=10, help="流匹配去噪打磨步数")
    parser.add_argument("--max_steps", type=int, default=300, help="单局最大超时步数")
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument(
        "--sim_python",
        type=str,
        default=os.environ.get("SIM_PY", "/root/VLA/.venv-sim/bin/python"),
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f">>> [1/4] 计算设备: {device} | HF_HOME={os.environ.get('HF_HOME', '默认路径')}")

    # 1. 自动识别策略类型 (smolvla 或 pi05) 并从本地缓存加载权重
    print(f">>> [2/4] 正在加载本地模型权重: {args.model_id} ...")
    policy_cfg = PreTrainedConfig.from_pretrained(args.model_id)
    policy_cls = get_policy_class(policy_cfg.type)
    if policy_cfg.type == "pi05":
        # lerobot 0.4.4 + transformers 4.57.6 下加载 π0.5 需要兼容补丁与 tied-weight 校验
        import sys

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
    apply_control_knobs(policy, args.n_action_steps, args.num_steps)
    policy.to(device)
    policy.eval()

    preprocessor_overrides = {"device_processor": {"device": str(device)}}
    if policy_cfg.type == "pi05":
        # google/paligemma-3b-pt-224 受权限限制，离线时改用已缓存的等价镜像分词器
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

    # 2. 通过子进程启动 LIBERO 虚拟考场
    print(f">>> [3/4] 正在启动 {args.suite} 第 {args.task_id} 号考场 (策略类型: {policy_cfg.type}) ...")
    worker_script = Path(__file__).resolve().parent / "libero_sim_worker.py"
    env = LiberoSubprocessEnv(
        sim_python=args.sim_python,
        worker_script=worker_script,
        suite=args.suite,
        task_id=args.task_id,
        img_size=args.img_size,
    )

    try:
        raw_obs, info = env.reset(seed=args.seed, init_state_id=args.init_state_id)
        task_text = env.task_language
        policy.reset()

        # 3. GPU 预热一次，排除首次算子编译耗时干扰
        warmup_obs = build_policy_input(raw_obs, task_text, env_preprocessor, preprocessor)
        with torch.inference_mode():
            _ = policy.select_action(warmup_obs)
        policy.reset()
        if hasattr(preprocessor, "reset"):
            preprocessor.reset()
        if hasattr(postprocessor, "reset"):
            postprocessor.reset()

        print(f"\n================ 开始闭环测试 ================")
        print(f"当前模型     : {args.model_id} ({policy_cfg.type})")
        print(f"当前考题指令 : {task_text}")
        print(
            f"控制参数配置 : chunk_size={policy.config.chunk_size} | "
            f"n_action_steps={args.n_action_steps} | denoise_steps={args.num_steps}"
        )

        # 4. 闭环交互循环
        frames = [extract_frame(raw_obs)]
        executed_actions = []
        total_infer_sec = 0.0
        is_success = False

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        for step in range(args.max_steps):
            policy_input = build_policy_input(raw_obs, task_text, env_preprocessor, preprocessor)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            with torch.inference_mode():
                action_tensor = policy.select_action(policy_input)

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

        peak_vram_gb = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
        )
    finally:
        env.close()

    # 5. 输出指标与录像
    steps_run = len(executed_actions)
    ms_per_step = (total_infer_sec / max(steps_run, 1)) * 1000.0
    jerk = compute_action_jerk(executed_actions)

    short_name = args.model_id.split("/")[-1]
    out_path = Path(f"outputs/step2_{short_name}_task{args.task_id}_steps{args.n_action_steps}.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out_path, frames, fps=20)

    print(f"================ 测试成绩单 ================")
    print(f"任务是否成功 : {'成功 (SUCCESS)' if is_success else '失败 (FAILED)'}")
    print(f"实际执行步数 : {steps_run} 步")
    print(f"单步均摊耗时 : {ms_per_step:.2f} ms/step")
    print(f"动作抖动度   : {jerk:.4f} (越小越平滑)")
    print(f"峰值显存占用 : {peak_vram_gb:.2f} GB")
    print(f"结果录像路径 : {out_path.resolve()}\n")


if __name__ == "__main__":
    main()
