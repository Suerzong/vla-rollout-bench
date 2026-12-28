"""Generate publication-grade benchmark figures from verified JSON outputs.

Reads only real experimental logs under `outputs/` and saves 220-DPI PNG figures
under `assets/figures/`. Uses English-only labels to avoid missing CJK glyphs.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
FIG_DIR = ROOT / "assets" / "figures"

# Clean academic styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#D0D7DE",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def load_json(rel_path: str) -> dict:
    return json.loads((OUTPUTS / rel_path).read_text(encoding="utf-8"))


def plot_fig1_finetune_learning_curve() -> Path:
    ts = load_json("train_smolvla_spatial_15k/train_summary.json")
    hist = ts["history"]

    step1 = hist[0]
    steps = np.array([h["step"] for h in hist if h["step"] >= 100], dtype=float) / 1000.0
    losses = np.array([h["loss"] for h in hist if h["step"] >= 100], dtype=float)
    lrs = np.array([h["lr"] for h in hist if h["step"] >= 100], dtype=float)

    ckpt_tags = ["0k", "5k", "10k", "15k"]
    ckpt_x = np.array([0, 5, 10, 15], dtype=float)
    ckpt_sr = []
    ckpt_jerk = []
    for tag in ckpt_tags:
        ov = load_json(f"eval_smolvla_ft_{tag}/eval_info.json")["overall"]
        ckpt_sr.append(ov["pc_success"])
        ckpt_jerk.append(ov["avg_jerk"])
    ckpt_sr = np.array(ckpt_sr, dtype=float)
    ckpt_jerk = np.array(ckpt_jerk, dtype=float)

    smol_base_sr = load_json("eval_smolvla_spatial_full/eval_info.json")["overall"]["pc_success"]
    pi05_base_sr = load_json("eval_pi05_spatial_full/eval_info.json")["overall"]["pc_success"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9))
    fig.subplots_adjust(wspace=0.34, top=0.84, bottom=0.14, left=0.07, right=0.93)

    # --- Panel (a): Training Loss & Cosine LR ---
    color_loss = "#1F6FEB"
    color_lr = "#8B949E"
    ax1.plot(steps, losses, color=color_loss, linewidth=1.9, label="Train Loss (avg / 100 steps)")
    ax1.set_yscale("log")
    ax1.set_xlim(0, 15.6)
    ax1.set_ylim(0.0019, 0.085)
    ax1.set_xticks([0, 5, 10, 15])
    ax1.set_xlabel("Training Steps (×1,000)")
    ax1.set_ylabel("Flow-Matching Loss (log scale)", color=color_loss)
    ax1.tick_params(axis="y", labelcolor=color_loss)
    ax1.set_title("(a) Training Convergence (SmolVLA-Base → Spatial)")

    # Checkpoint vertical markers
    ckpt_loss_map = {h["step"]: h["loss"] for h in hist}
    for s in (5000, 10000, 15000):
        sx = s / 1000.0
        sy = ckpt_loss_map[s]
        ax1.axvline(sx, color="#6E7781", linestyle=":", linewidth=1.0, alpha=0.65, zorder=1)
        ax1.scatter([sx], [sy], color="#0969DA", s=46, zorder=5, edgecolor="white", linewidth=0.9)

    # Annotate initial step 1 (off log range note) and 5k/10k/15k
    ax1.text(
        0.04, 0.92,
        f"Init Step 1 Loss: {step1['loss']:.3f}\n(off-scale above axis)",
        transform=ax1.transAxes,
        fontsize=8.3,
        color="#424A53",
        va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F6F8FA", edgecolor="#D0D7DE"),
    )
    ax1.annotate(
        f"5k: {ckpt_loss_map[5000]:.4f}",
        xy=(5.0, ckpt_loss_map[5000]),
        xytext=(5.55, 0.022),
        fontsize=8.2,
        color="#0969DA",
        arrowprops=dict(arrowstyle="->", color="#6E7781", lw=0.8),
    )
    ax1.annotate(
        f"10k: {ckpt_loss_map[10000]:.4f}",
        xy=(10.0, ckpt_loss_map[10000]),
        xytext=(10.2, 0.0112),
        fontsize=8.2,
        color="#0969DA",
        arrowprops=dict(arrowstyle="->", color="#6E7781", lw=0.8),
    )
    ax1.annotate(
        f"Final 15k: {ckpt_loss_map[15000]:.5f}\n(−138× vs. step 1)",
        xy=(15.0, ckpt_loss_map[15000]),
        xytext=(8.6, 0.00222),
        fontsize=8.2,
        fontweight="bold",
        color="#0969DA",
        arrowprops=dict(arrowstyle="->", color="#0969DA", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85),
    )

    ax1_lr = ax1.twinx()
    ax1_lr.spines["top"].set_visible(False)
    ax1_lr.plot(steps, lrs * 1e5, color=color_lr, linestyle="--", linewidth=1.2, alpha=0.85, label="Cosine LR (×1e-5)")
    ax1_lr.set_ylabel("Learning Rate (×1e-5)", color="#57606A")
    ax1_lr.tick_params(axis="y", labelcolor="#57606A")
    ax1_lr.set_ylim(0, 12.2)
    ax1_lr.grid(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_lr.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.3)

    # --- Panel (b): Closed-Loop Evaluation Curve & Action Jerk ---
    color_sr = "#1A7F37"
    color_jk = "#D95F02"

    # Reference baselines
    ax2.axhline(smol_base_sr, color="#1F6FEB", linestyle="--", linewidth=1.15, alpha=0.85,
                label=f"Official SmolVLA-LIBERO ({smol_base_sr:.0f}%)")
    ax2.axhline(pi05_base_sr, color="#8250DF", linestyle=":", linewidth=1.35, alpha=0.9,
                label=f"Official π0.5 Default s=50 ({pi05_base_sr:.0f}%)")

    ax2.plot(ckpt_x, ckpt_sr, color=color_sr, linewidth=2.3, marker="o", markersize=7.5,
             markeredgecolor="white", markeredgewidth=1.0, zorder=5,
             label="SmolVLA-FT Success Rate (Ours)")
    ax2.set_xlim(-0.8, 16.3)
    ax2.set_ylim(-6, 114)
    ax2.set_xticks([0, 5, 10, 15])
    ax2.set_xlabel("Training Steps (×1,000)")
    ax2.set_ylabel("100-Episode Success Rate (%)", color=color_sr)
    ax2.tick_params(axis="y", labelcolor=color_sr)
    ax2.set_title("(b) Closed-Loop Eval Curve (LIBERO-Spatial, 100 Eps)")

    sr_offsets = [(0.9, -2.5), (0.65, -9.8), (0.0, -9.5), (-0.4, 5.8)]
    for x, y, (dx, dy) in zip(ckpt_x, ckpt_sr, sr_offsets):
        ax2.text(
            x + dx, y + dy,
            f"{y:.0f}%",
            fontsize=9.2,
            fontweight="bold",
            color=color_sr,
            ha="center",
        )

    ax2_jk = ax2.twinx()
    ax2_jk.spines["top"].set_visible(False)
    ax2_jk.plot(ckpt_x, ckpt_jerk, color=color_jk, linestyle="--", linewidth=1.7,
                marker="^", markersize=6.5, markeredgecolor="white", markeredgewidth=0.7,
                label="Mean Action Jerk (↓ smoother)")
    ax2_jk.set_ylabel("Mean Action Jerk (L2, lower is smoother)", color=color_jk)
    ax2_jk.tick_params(axis="y", labelcolor=color_jk)
    ax2_jk.set_ylim(0.0, 1.08)
    ax2_jk.grid(False)

    jk_offsets = [(0.9, 0.03), (0.7, 0.045), (0.6, 0.05), (-0.25, -0.075)]
    for x, y, (dx, dy) in zip(ckpt_x, ckpt_jerk, jk_offsets):
        ax2_jk.text(x + dx, y + dy, f"{y:.3f}", fontsize=7.9, color=color_jk, ha="center")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_jk.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower right", bbox_to_anchor=(0.99, 0.22), fontsize=7.9)

    fig.suptitle(
        "LIBERO-Spatial Fine-Tuning Convergence: SmolVLA-Base (432 Episodes, 15,000 Steps, bf16)",
        fontsize=13,
        fontweight="bold",
        y=0.955,
    )

    out = FIG_DIR / "fig1_finetune_learning_curve.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_fig2_control_ablation_tradeoff() -> Path:
    smol_s10 = load_json("eval_smolvla_spatial_full/eval_info.json")
    smol_s50 = load_json("eval_smolvla_s50_d10/eval_info.json")
    smol_sm = load_json("eval_smolvla_s10_d10_smooth/eval_info.json")
    smol_ft15 = load_json("eval_smolvla_ft_15k/eval_info.json")
    pi_s50_d10 = load_json("eval_pi05_spatial_full/eval_info.json")
    pi_s20_d10 = load_json("eval_pi05_s20_d10/eval_info.json")
    pi_s50_d5 = load_json("eval_pi05_s50_d5/eval_info.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.35), gridspec_kw={"width_ratios": [1.04, 1.24]})
    fig.subplots_adjust(wspace=0.26, top=0.76, bottom=0.14, left=0.06, right=0.98)

    # --- Panel (a): Smoothness vs. Success Rate Pareto View ---
    pts = [
        ("SmolVLA s=50\n(71%, 0.124)", smol_s50["overall"], "#1F6FEB", "o", 85, (-8, -29)),
        ("SmolVLA s=10 Base\n(86%, 0.148)", smol_s10["overall"], "#1F6FEB", "o", 95, (14, -30)),
        ("SmolVLA s=10+Smooth\n(79%, 0.094)", smol_sm["overall"], "#1F6FEB", "D", 85, (-4, -30)),
        ("SmolVLA-FT 15k (Ours)\n(94%, 0.142)", smol_ft15["overall"], "#1A7F37", "*", 220, (-2, 13)),
        ("π0.5 s=50 Base\n(93%, 0.098)", pi_s50_d10["overall"], "#8250DF", "s", 85, (16, -24)),
        ("π0.5 s=50 d=5\n(95%, 0.089)", pi_s50_d5["overall"], "#8250DF", "s", 85, (-12, -28)),
        ("π0.5 s=20 d=10\n(98%, 0.098)", pi_s20_d10["overall"], "#8250DF", "s", 95, (42, -3)),
    ]

    for label, ov, color, marker, size, (dx, dy) in pts:
        x, y = ov["avg_jerk"], ov["pc_success"]
        ax1.scatter([x], [y], c=color, marker=marker, s=size, edgecolor="white", linewidth=0.9, zorder=5)
        ax1.annotate(
            label,
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.9,
            fontweight="bold" if "Ours" in label or "s=20" in label else "normal",
            color=color,
            ha="center",
            arrowprops=dict(arrowstyle="-", color=color, lw=0.6, alpha=0.5),
        )

    # Transition arrows
    ax1.annotate(
        "", xy=(smol_s10["overall"]["avg_jerk"], smol_s10["overall"]["pc_success"]),
        xytext=(smol_s50["overall"]["avg_jerk"], smol_s50["overall"]["pc_success"]),
        arrowprops=dict(arrowstyle="->", color="#1F6FEB", lw=1.1, ls="--", shrinkA=7, shrinkB=7),
        zorder=3,
    )
    ax1.annotate(
        "", xy=(smol_sm["overall"]["avg_jerk"], smol_sm["overall"]["pc_success"]),
        xytext=(smol_s10["overall"]["avg_jerk"], smol_s10["overall"]["pc_success"]),
        arrowprops=dict(arrowstyle="->", color="#D95F02", lw=1.15, ls="--", shrinkA=7, shrinkB=7),
        zorder=3,
    )
    ax1.text(0.119, 84.3, "−36% Jerk\n−7% SR", fontsize=7.6, color="#D95F02", ha="center", va="bottom")

    ax1.annotate(
        "", xy=(pi_s20_d10["overall"]["avg_jerk"], pi_s20_d10["overall"]["pc_success"]),
        xytext=(pi_s50_d10["overall"]["avg_jerk"], pi_s50_d10["overall"]["pc_success"]),
        arrowprops=dict(arrowstyle="->", color="#8250DF", lw=1.1, ls="--", shrinkA=7, shrinkB=7),
        zorder=3,
    )

    ax1.set_xlim(0.073, 0.165)
    ax1.set_ylim(64, 106.5)
    ax1.set_xlabel("Mean Action Jerk (↓ smoother)")
    ax1.set_ylabel("100-Episode Success Rate (%)")
    ax1.set_title("(a) Smoothness vs. Success Rate Trade-off (700 Eps)")

    # Legend for model families
    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", label="SmolVLA Official (1.16 GB)",
                   markerfacecolor="#1F6FEB", markersize=8),
        plt.Line2D([0], [0], marker="*", color="w", label="SmolVLA-FT 15k Ours (1.16 GB)",
                   markerfacecolor="#1A7F37", markersize=12),
        plt.Line2D([0], [0], marker="s", color="w", label="π0.5 Official (8.41 GB)",
                   markerfacecolor="#8250DF", markersize=8),
    ]
    ax1.legend(handles=legend_handles, loc="lower left", fontsize=8.0)

    # Subtle "Better (Top-Left)" cue
    ax1.text(
        0.025, 0.96, "↖ Better (higher SR, lower jerk)",
        transform=ax1.transAxes, fontsize=7.9, color="#57606A", va="top",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F6F8FA", edgecolor="#D0D7DE"),
    )

    # --- Panel (b): Per-Task Success Rate Breakdown (T0–T9) ---
    task_ids = np.arange(10)
    w = 0.27

    sr_smol = [t["pc_success"] for t in smol_s10["per_task"]]
    sr_ft15 = [t["pc_success"] for t in smol_ft15["per_task"]]
    sr_pi20 = [t["pc_success"] for t in pi_s20_d10["per_task"]]

    b1 = ax2.bar(task_ids - w, sr_smol, width=w, color="#1F6FEB", alpha=0.88,
                 label="Official SmolVLA s=10 (86%)")
    b2 = ax2.bar(task_ids, sr_ft15, width=w, color="#1A7F37", alpha=0.90,
                 label="SmolVLA-FT 15k Ours s=10 (94%)")
    b3 = ax2.bar(task_ids + w, sr_pi20, width=w, color="#8250DF", alpha=0.88,
                 label="Official π0.5 s=20 (98%)")

    ax2.set_xticks(task_ids)
    ax2.set_xticklabels([f"T{i}" for i in task_ids])
    ax2.set_ylim(0, 118)
    ax2.set_xlabel("LIBERO-Spatial Task ID (10 Episodes / Task)")
    ax2.set_ylabel("Task Success Rate (%)")
    ax2.set_title("(b) Per-Task Success Rate Breakdown (T0–T9)")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.115), ncol=3, fontsize=8.1)

    # Highlight T7 (Stove) recovery: 60% -> 100%
    ax2.annotate(
        "T7 (Stove)\n60% → 100%",
        xy=(7, 100.5),
        xytext=(7, 106.5),
        fontsize=7.6,
        fontweight="bold",
        color="#1A7F37",
        ha="center",
        va="bottom",
    )

    # Label bars under 100% to make exact failure gaps scannable
    for bars, color in ((b1, "#1158C7"), (b2, "#116329"), (b3, "#6639BA")):
        for bar in bars:
            h = bar.get_height()
            if h < 100:
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 1.5,
                    f"{int(round(h))}",
                    ha="center", va="bottom",
                    fontsize=6.9, fontweight="bold", color=color,
                )

    fig.suptitle(
        "Inference Control Ablation & Per-Task Performance on LIBERO-Spatial",
        fontsize=13,
        fontweight="bold",
        y=0.96,
    )

    out = FIG_DIR / "fig2_control_ablation_tradeoff.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p1 = plot_fig1_finetune_learning_curve()
    p2 = plot_fig2_control_ablation_tradeoff()
    print(f"Saved: {p1}")
    print(f"Saved: {p2}")


if __name__ == "__main__":
    main()
