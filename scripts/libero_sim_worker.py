"""LIBERO 仿真子进程 worker（运行在 .venv-sim 中）。

通过 stdin/stdout 使用 4 字节大端长度前缀 + pickle 与主进程 (.venv-vla) 通信，
避免把 libero / mujoco / robosuite 混装进 LeRobot 环境。
"""
import contextlib
import os
import pickle
import struct
import sys

# 必须在导入 mujoco / libero 之前设置离屏渲染
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LIBERO_CONFIG_PATH", "/root/VLA/artifacts/libero/libero_config")


def _pack(obj, np_mod):
    """把 numpy 数组转为纯 Python dict/bytes，避免 NumPy 1.x/2.x pickle 不兼容。"""
    if isinstance(obj, np_mod.ndarray):
        arr = np_mod.ascontiguousarray(obj)
        return {
            "__ndarray__": True,
            "dtype": str(arr.dtype),
            "shape": list(arr.shape),
            "data": arr.tobytes(),
        }
    if isinstance(obj, dict):
        return {k: _pack(v, np_mod) for k, v in obj.items()}
    if isinstance(obj, (np_mod.floating, np_mod.integer, np_mod.bool_)):
        return obj.item()
    return obj


def _send(stream, obj, np_mod):
    payload = pickle.dumps(_pack(obj, np_mod), protocol=4)
    stream.write(struct.pack(">I", len(payload)))
    stream.write(payload)
    stream.flush()


def _recv(stream):
    header = stream.read(4)
    if len(header) < 4:
        return None
    (size,) = struct.unpack(">I", header)
    chunks = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return pickle.loads(b"".join(chunks))


def _format_raw_obs(raw_obs):
    """对齐 lerobot.envs.libero.LiberoEnv._format_raw_obs 的字典格式。

    注意：图像保持未翻转原始状态，后续由主进程的 LiberoProcessorStep 统一做 180° 翻转。
    """
    return {
        "pixels": {
            "image": raw_obs["agentview_image"],
            "image2": raw_obs["robot0_eye_in_hand_image"],
        },
        "robot_state": {
            "eef": {
                "pos": raw_obs["robot0_eef_pos"],
                "quat": raw_obs["robot0_eef_quat"],
            },
            "gripper": {
                "qpos": raw_obs["robot0_gripper_qpos"],
            },
        },
    }


def main():
    # 把二进制协议通道绑定到原始 stdout，再把普通 print 重定向到 stderr，防止日志污染协议
    proto_out = sys.stdout.buffer
    proto_in = sys.stdin.buffer
    sys.stdout = sys.stderr

    import numpy as np
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    env = None
    suite = None
    init_states = None
    task_name = ""
    task_language = ""

    def _close_env():
        nonlocal env
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
            env = None

    try:
        while True:
            msg = _recv(proto_in)
            if msg is None:
                break
            cmd = msg.get("cmd")

            if cmd == "init":
                _close_env()
                suite_name = msg["suite"]
                task_id = int(msg["task_id"])
                img_size = int(msg.get("img_size", 256))
                with contextlib.redirect_stdout(sys.stderr):
                    suite = benchmark.get_benchmark_dict()[suite_name]()
                    task = suite.get_task(task_id)
                    task_name = task.name
                    task_language = task.language
                    bddl_file = os.path.join(
                        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
                    )
                    init_states = suite.get_task_init_states(task_id)
                    env = OffScreenRenderEnv(
                        bddl_file_name=bddl_file,
                        camera_heights=img_size,
                        camera_widths=img_size,
                    )
                _send(
                    proto_out,
                    {
                        "ok": True,
                        "task_name": task_name,
                        "task_language": task_language,
                        "n_init_states": len(init_states),
                    },
                    np,
                )

            elif cmd == "reset":
                seed = int(msg.get("seed", 1000))
                init_state_id = int(msg.get("init_state_id", 0))
                num_steps_wait = int(msg.get("num_steps_wait", 10))
                with contextlib.redirect_stdout(sys.stderr):
                    env.seed(seed)
                    raw_obs = env.reset()
                    if init_states is not None and len(init_states) > 0:
                        raw_obs = env.set_init_state(init_states[init_state_id % len(init_states)])
                    dummy_action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
                    for _ in range(num_steps_wait):
                        raw_obs, _, _, _ = env.step(dummy_action)
                _send(
                    proto_out,
                    {
                        "ok": True,
                        "obs": _format_raw_obs(raw_obs),
                        "task": task_language,
                        "info": {"is_success": False, "task": task_language},
                    },
                    np,
                )

            elif cmd == "step":
                action = np.asarray(msg["action"], dtype=np.float64)
                with contextlib.redirect_stdout(sys.stderr):
                    raw_obs, reward, done, info = env.step(action)
                    is_success = bool(env.check_success())
                terminated = bool(done or is_success)
                info = dict(info) if isinstance(info, dict) else {}
                info.update(
                    {
                        "task": task_language,
                        "done": bool(done),
                        "is_success": is_success,
                    }
                )
                _send(
                    proto_out,
                    {
                        "ok": True,
                        "obs": _format_raw_obs(raw_obs),
                        "reward": float(reward),
                        "terminated": terminated,
                        "truncated": False,
                        "info": info,
                    },
                    np,
                )

            elif cmd == "close":
                _close_env()
                _send(proto_out, {"ok": True}, np)
                break

            else:
                _send(proto_out, {"ok": False, "error": f"Unknown cmd: {cmd}"}, np)
    finally:
        _close_env()


if __name__ == "__main__":
    main()
