"""任务一：从 lerobot/smolvla_base 微调 libero_spatial（432 episodes / 52,970 frames）。

对齐 lerobot/smolvla_libero 官方配置：
- 相机重命名: observation.images.image -> camera1, observation.images.image2 -> camera2
- input_features: state(8), camera1(3,256,256), camera2(3,256,256); output_features: action(7)
- freeze_vision_encoder=False, train_expert_only=False, train_state_proj=True
- optimizer: AdamW lr=1e-4, betas=(0.9,0.95), wd=1e-10, grad_clip=10.0
- scheduler: warmup=1000, cosine decay to 2.5e-6 over total steps
- 使用 video_backend="pyav" 绕开缺少系统 libtorchcodec/libavutil 的报错
- 使用 A800 原生 bfloat16 autocast，且仅在最后一步保留 optimizer 状态以保护本地 `/` 空间
"""
import os

os.environ.setdefault("HF_HOME", "/root/hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.utils import cycle
from lerobot.optim.factory import make_optimizer_and_scheduler
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.processor.rename_processor import RenameObservationsProcessorStep
from lerobot.utils.random_utils import set_seed

RENAME_MAP = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}


def free_gb(path: Path) -> float:
    usage = shutil.disk_usage(str(path))
    return usage.free / (1024 ** 3)


def save_pretrained_ckpt(ckpt_root: Path, step: int, policy, preprocessor, postprocessor, archive_dir: Path | None):
    step_dir = ckpt_root / f"{step:06d}"
    pm_dir = step_dir / "pretrained_model"
    pm_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(pm_dir)
    preprocessor.save_pretrained(pm_dir)
    postprocessor.save_pretrained(pm_dir)

    if archive_dir is not None:
        dst = archive_dir / f"{step:06d}" / "pretrained_model"
        try:
            if dst.exists():
                shutil.rmtree(dst)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(pm_dir, dst)
            print(f"  [archive] copied step {step} pretrained_model -> {dst}", flush=True)
        except Exception as e:
            print(f"  [archive warning] failed to copy to {dst}: {type(e).__name__}: {e}", flush=True)
    return pm_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_id", type=str, default="lerobot/libero")
    parser.add_argument("--base_model", type=str, default="lerobot/smolvla_base")
    parser.add_argument("--episodes_json", type=str, default="configs/libero_spatial_episodes.json")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--archive_dir", type=str, default=None, help="可选归档目录（如 /webdav/vla-rollout-bench-ckpts/smolvla_spatial_15k）")
    parser.add_argument("--steps", type=int, default=15000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--save_freq", type=int, default=5000)
    parser.add_argument("--log_freq", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--decay_lr", type=float, default=2.5e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_step0", action="store_true", help="训练前保存一份特征对齐后的 step=0 模型供零样本基线评测")
    parser.add_argument("--save_final_opt", action="store_true", help="仅在最后一步保存优化器状态")
    parser.add_argument("--use_bf16", action="store_true", default=True)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.output_dir)
    ckpt_root = out_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    archive_dir = Path(args.archive_dir) if args.archive_dir else None

    ep_meta = json.loads(Path(args.episodes_json).read_text(encoding="utf-8"))
    ep_ids = [int(x) for x in ep_meta["episodes"]]
    print(f">>> [1/5] 加载数据集 {args.repo_id} | 子集={ep_meta['suite']} ({len(ep_ids)} eps, {ep_meta['total_frames']} frames)", flush=True)

    # 先读 policy config，以对齐官方 smolvla_libero 训练超参
    policy_cfg = PreTrainedConfig.from_pretrained(args.base_model)
    policy_cfg.pretrained_path = args.base_model
    policy_cfg.device = str(device)
    policy_cfg.use_amp = False  # 手动用 bf16 autocast，避免 fp16 GradScaler 溢出
    policy_cfg.push_to_hub = False
    policy_cfg.freeze_vision_encoder = False
    policy_cfg.train_expert_only = False
    policy_cfg.train_state_proj = True
    # 显式覆写为官方 smolvla_libero 的 8 维状态 + 双相机 + 7 维动作，避开 smolvla_base 默认 6 维 / 3 相机
    policy_cfg.input_features = {
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
        "observation.images.camera1": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
        "observation.images.camera2": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
    }
    policy_cfg.output_features = {
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(7,)),
    }
    policy_cfg.n_action_steps = 10
    policy_cfg.chunk_size = 50
    policy_cfg.empty_cameras = 0
    policy_cfg.optimizer_lr = args.lr
    policy_cfg.optimizer_betas = (0.9, 0.95)
    policy_cfg.optimizer_eps = 1e-8
    policy_cfg.optimizer_weight_decay = 1e-10
    policy_cfg.optimizer_grad_clip_norm = 10.0
    policy_cfg.scheduler_warmup_steps = min(args.warmup_steps, max(1, args.steps // 5))
    policy_cfg.scheduler_decay_steps = args.steps
    policy_cfg.scheduler_decay_lr = args.decay_lr

    ds_meta = LeRobotDatasetMetadata(args.repo_id)
    delta_timestamps = resolve_delta_timestamps(policy_cfg, ds_meta)
    print(f"  delta_timestamps = {delta_timestamps}", flush=True)

    dataset = LeRobotDataset(
        args.repo_id,
        episodes=ep_ids,
        delta_timestamps=delta_timestamps,
        video_backend="pyav",
        download_videos=False,
    )
    print(f"  实际加载帧数 len(dataset) = {len(dataset)}", flush=True)

    print(f">>> [2/5] 构建并对齐 SmolVLA 策略 (base={args.base_model}) ...", flush=True)
    policy = make_policy(cfg=policy_cfg, ds_meta=dataset.meta, rename_map=RENAME_MAP)
    policy.to(device)
    print(f"  input_features  = { {k: (v.type.value, v.shape) for k, v in policy.config.input_features.items()} }", flush=True)
    print(f"  output_features = { {k: (v.type.value, v.shape) for k, v in policy.config.output_features.items()} }", flush=True)
    n_total = sum(p.numel() for p in policy.parameters())
    n_train = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"  参数量: trainable={n_train/1e6:.2f}M / total={n_total/1e6:.2f}M", flush=True)

    # 基于 lerobot/libero 统计量重建 normalizer，并确保第 0 步就是 rename_observations_processor
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=None,
        preprocessor_overrides={
            "device_processor": {"device": str(device)},
            "rename_observations_processor": {"rename_map": RENAME_MAP},
            "normalizer_processor": {
                "stats": dataset.meta.stats,
                "features": {**policy.config.input_features, **policy.config.output_features},
                "norm_map": policy.config.normalization_mapping,
            },
        },
        postprocessor_overrides={
            "unnormalizer_processor": {
                "stats": dataset.meta.stats,
                "features": policy.config.output_features,
                "norm_map": policy.config.normalization_mapping,
            },
        },
    )
    has_rename = False
    for s in preprocessor.steps:
        if isinstance(s, RenameObservationsProcessorStep):
            s.rename_map = dict(RENAME_MAP)
            has_rename = True
    if not has_rename:
        preprocessor.steps.insert(0, RenameObservationsProcessorStep(rename_map=dict(RENAME_MAP)))
    print(f"  preprocessor steps = {[type(s).__name__ for s in preprocessor.steps]}", flush=True)
    print(f"  postprocessor steps = {[type(s).__name__ for s in postprocessor.steps]}", flush=True)

    if args.save_step0:
        print(">>> 保存特征对齐后的 step=0 模型供零样本基线评测 ...", flush=True)
        save_pretrained_ckpt(ckpt_root, 0, policy, preprocessor, postprocessor, archive_dir)

    print(f">>> [3/5] 初始化优化器与 DataLoader (batch_size={args.batch_size}, num_workers={args.num_workers}) ...", flush=True)
    optimizer_cfg = policy.config.get_optimizer_preset()
    scheduler_cfg = policy.config.get_scheduler_preset()
    optimizer = optimizer_cfg.build([p for p in policy.parameters() if p.requires_grad])
    lr_scheduler = scheduler_cfg.build(optimizer, num_training_steps=args.steps)

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )
    dl_iter = cycle(dataloader)

    print(f">>> [4/5] 开始训练: steps={args.steps}, bf16={args.use_bf16}, save_freq={args.save_freq}, free_disk={free_gb(out_dir):.1f} GB", flush=True)
    policy.train()
    torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()
    losses_window = []
    history = []

    for step in range(1, args.steps + 1):
        batch = next(dl_iter)
        batch = preprocessor(batch)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.use_bf16):
            loss, _out_dict = policy.forward(batch)

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")

        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), policy.config.optimizer_grad_clip_norm)
        optimizer.step()
        lr_scheduler.step()

        loss_val = float(loss.detach().item())
        losses_window.append(loss_val)

        if step == 1 or step % args.log_freq == 0 or step == args.steps:
            elapsed = time.perf_counter() - t_start
            avg_loss = float(np.mean(losses_window))
            losses_window.clear()
            lr_now = float(lr_scheduler.get_last_lr()[0])
            steps_per_sec = step / max(elapsed, 1e-6)
            eta_min = (args.steps - step) / max(steps_per_sec, 1e-6) / 60.0
            vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            rec = {
                "step": step,
                "loss": round(avg_loss, 5),
                "grad_norm": round(float(grad_norm.item()), 4),
                "lr": lr_now,
                "elapsed_sec": round(elapsed, 1),
                "steps_per_sec": round(steps_per_sec, 3),
                "vram_gb": round(vram_gb, 2),
                "free_disk_gb": round(free_gb(out_dir), 2),
            }
            history.append(rec)
            print(
                f"  step {step:5d}/{args.steps} | loss={avg_loss:.5f} | gnorm={grad_norm.item():.3f} | "
                f"lr={lr_now:.2e} | {steps_per_sec:.2f} it/s | ETA={eta_min:.1f}m | "
                f"vram={vram_gb:.1f}G | disk_free={rec['free_disk_gb']:.1f}G",
                flush=True,
            )

        if step % args.save_freq == 0 or step == args.steps:
            print(f">>> 保存 checkpoint @ step {step} ...", flush=True)
            pm_dir = save_pretrained_ckpt(ckpt_root, step, policy, preprocessor, postprocessor, archive_dir)
            # 清理之前任何中间步的 training_state，确保 '/' 始终充裕
            for old_ts in ckpt_root.glob("*/training_state"):
                shutil.rmtree(old_ts, ignore_errors=True)
            if args.save_final_opt and step == args.steps:
                ts_dir = pm_dir.parent / "training_state"
                ts_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "step": step,
                        "optimizer": optimizer.state_dict(),
                        "scheduler": lr_scheduler.state_dict(),
                    },
                    ts_dir / "state.pt",
                )
                print(f"  saved final optimizer state -> {ts_dir / 'state.pt'}", flush=True)
            print(f"  disk_free after save: {free_gb(out_dir):.1f} GB", flush=True)
            policy.train()

            summary = {
                "base_model": args.base_model,
                "repo_id": args.repo_id,
                "suite": ep_meta["suite"],
                "n_episodes": len(ep_ids),
                "n_frames": len(dataset),
                "batch_size": args.batch_size,
                "total_steps": args.steps,
                "last_step": step,
                "elapsed_sec": round(time.perf_counter() - t_start, 1),
                "final_loss": history[-1]["loss"] if history else None,
                "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
                "history": history,
            }
            (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f">>> [5/5] 训练完成！总耗时 {(time.perf_counter() - t_start)/60.0:.2f} 分钟 | summary -> {out_dir / 'train_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
