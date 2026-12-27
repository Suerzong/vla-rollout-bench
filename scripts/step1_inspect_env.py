import os
# 必须在导入仿真库之前设置：让显卡在后台离屏渲染，不弹桌面窗口
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LIBERO_CONFIG_PATH", "/root/VLA/artifacts/libero/libero_config")

from pathlib import Path
import numpy as np
import imageio
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv


def print_obs_info(data, indent=0):
    """递归打印环境吐出来的数据字典，看清里面装了什么"""
    prefix = "  " * indent
    if isinstance(data, dict):
        for k, v in data.items():
            print(f"{prefix}- {k}:")
            print_obs_info(v, indent + 1)
    elif isinstance(data, np.ndarray):
        print(f"{prefix}数组形状 shape={data.shape}, 类型={data.dtype}, 数值范围=[{data.min():.2f}, {data.max():.2f}]")
    else:
        print(f"{prefix}类型={type(data).__name__}, 值={data}")


def extract_frame(obs):
    """把主视角相机和手腕相机的画面左右拼成一张图，方便存视频"""
    # LIBERO 的原始 OpenGL 渲染图是倒置的，做 [::-1, ::-1] 转正
    main_img = obs["agentview_image"][::-1, ::-1]
    wrist_img = obs["robot0_eye_in_hand_image"][::-1, ::-1]
    return np.ascontiguousarray(np.concatenate([main_img, wrist_img], axis=1))


def main():
    print(">>> 正在启动 LIBERO 虚拟环境 (libero_spatial 第 0 号任务)...")
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    task = suite.get_task(0)
    print(f">>> 任务名称: {task.name}")
    print(f">>> 任务指令: {task.language}")

    bddl_file = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    env = OffScreenRenderEnv(
        bddl_file_name=bddl_file,
        camera_heights=256,
        camera_widths=256,
    )
    env.seed(1000)

    # 重置房间并加载第 0 个初始状态，拿到第一帧观测 obs
    obs = env.reset()
    init_states = suite.get_task_init_states(0)
    obs = env.set_init_state(init_states[0])

    print("\n================ 1. 环境吐给你的观测 (obs) ================")
    print_obs_info(obs)

    print("\n================ 2. 环境接收的动作格式 (action) ================")
    low, high = env.env.action_spec
    rng = np.random.default_rng(1000)
    print(f"动作形状 shape={low.shape}, 范围=[{low.min():.2f}, {high.max():.2f}]")

    # 让机械臂随机乱动 40 步，并把每一帧画面攒下来
    frames = [extract_frame(obs)]
    for step in range(40):
        random_action = rng.uniform(low, high)
        obs, reward, done, info = env.step(random_action)
        frames.append(extract_frame(obs))

    # 把 41 帧画面存成 mp4 视频
    out_path = Path("outputs/step1_random_walk.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out_path, frames, fps=20)
    env.close()
    print(f"\n>>> 成功！后台录像已保存到: {out_path.resolve()} (共 {len(frames)} 帧)")


if __name__ == "__main__":
    main()
