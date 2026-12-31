# ==============================================================================
# plot_ablation_1234.py
# Generates publication-grade figures (PDF + 300 DPI PNG) strictly from
# seed=1234 CSV files for main_project_final.tex:
#   1) latex/fig/fig_ablation_cut_curves.{pdf,png}
#   2) latex/fig/fig_ablation_cut_tradeoff.{pdf,png}
#   3) latex/fig/fig_ablation_adam_curves.{pdf,png}
#
# STRICT CONSTRAINT: ONLY reads seed=1234 CSVs (never touches seed_42 or seed_2024).
# ==============================================================================

import os
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

OUT_DIR = os.path.join("latex", "fig")
os.makedirs(OUT_DIR, exist_ok=True)

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 9.8,
    "legend.fontsize": 8.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Exact seed=1234 CSV paths
CUT_CSVS = {
    0.0: {
        4: "results/SFLV2_MobileNetV2_prune_0_cut4.csv",
        7: "results/ablation_cut/seed_1234/SFLV2_MobileNetV2_prune_0_cut7.csv",
        11: "results/ablation_cut/seed_1234/SFLV2_MobileNetV2_prune_0_cut11.csv",
    },
    0.5: {
        4: "results/SFLV2_MobileNetV2_prune_50_cut4.csv",
        7: "results/ablation_cut/seed_1234/SFLV2_MobileNetV2_prune_50_cut7.csv",
        11: "results/ablation_cut/seed_1234/SFLV2_MobileNetV2_prune_50_cut11.csv",
    },
}

ADAM_CSVS = {
    "SFLV1": "results/SFLV1_MobileNetV2_prune_50_cut4.csv",
    "SFLV2_ResetAdam": "results/ablation_adam/SFLV2_ResetAdam_MobileNetV2_prune_50_cut4_seed1234.csv",
    "SFLV2": "results/SFLV2_MobileNetV2_prune_50_cut4.csv",
}


def verify_seed_1234(df, path):
    if "seed" in df.columns:
        s = int(df["seed"].iloc[0])
        if s != 1234:
            raise ValueError(f"Non-1234 seed ({s}) detected in {path}!")
    if len(df) != 200:
        raise ValueError(f"Expected 200 rounds in {path}, got {len(df)}")


def save_fig(fig, stem):
    pdf_path = os.path.join(OUT_DIR, f"{stem}.pdf")
    png_path = os.path.join(OUT_DIR, f"{stem}.png")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {pdf_path} & {png_path}")


def plot_ablation_cut_curves():
    cut_styles = {
        4:  {"color": "#2ca02c", "ls": "-",  "lw": 1.9, "label": "SFLV2 (cut=4, features[:4])"},
        7:  {"color": "#1f77b4", "ls": "--", "lw": 1.8, "label": "SFLV2 (cut=7, features[:7])"},
        11: {"color": "#d62728", "ls": "-.", "lw": 1.8, "label": "SFLV2 (cut=11, features[:11])"},
    }
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6), sharex=True)

    for row_idx, p_val in enumerate([0.0, 0.5]):
        for cut_val in [4, 7, 11]:
            path = CUT_CSVS[p_val][cut_val]
            df = pd.read_csv(path)
            verify_seed_1234(df, path)
            st = cut_styles[cut_val]
            axes[row_idx, 0].plot(df["epoch"], df["test_acc"], color=st["color"], linestyle=st["ls"], linewidth=st["lw"], label=st["label"])
            axes[row_idx, 1].plot(df["epoch"], df["test_loss"], color=st["color"], linestyle=st["ls"], linewidth=st["lw"], label=st["label"])

        axes[row_idx, 0].set_title(f"({'a' if row_idx == 0 else 'c'}) Batch-Averaged Test Accuracy ($p={p_val:.1f}$)")
        axes[row_idx, 1].set_title(f"({'b' if row_idx == 0 else 'd'}) Batch-Averaged Cross-Entropy Loss ($p={p_val:.1f}$)")
        axes[row_idx, 0].set_ylabel("Batch-Averaged Test Accuracy (%)")
        axes[row_idx, 1].set_ylabel("Batch-Averaged Cross-Entropy Loss")
        axes[row_idx, 0].set_ylim(58, 80)
        axes[row_idx, 1].set_ylim(0.58, 1.95)
        for col in (0, 1):
            axes[row_idx, col].set_xlim(0, 200)
            axes[row_idx, col].grid(True, linestyle="--", alpha=0.45)
        axes[row_idx, 0].legend(loc="lower right", framealpha=0.92)
        axes[row_idx, 1].legend(loc="upper right", framealpha=0.92)

    axes[1, 0].set_xlabel("Global Round")
    axes[1, 1].set_xlabel("Global Round")
    fig.tight_layout(h_pad=1.6, w_pad=1.8)
    save_fig(fig, "fig_ablation_cut_curves")


def plot_ablation_cut_tradeoff():
    # Exact values verified from models_pruned.py (input 1x3x64x64, n_k=1,602, FP32)
    cuts = ["cut=4\n(16×16)", "cut=7\n(8×8)", "cut=11\n(4×4)"]
    x = np.arange(len(cuts))

    # Client parameter fraction (%) and forward MAC share (%)
    beta_param_p0 = [0.71, 2.49, 10.72]
    beta_param_p5 = [0.87, 2.87, 11.49]
    beta_mac_p0 = [27.00, 39.88, 52.58]
    beta_mac_p5 = [31.80, 44.89, 57.02]

    # Per-client round FP32 payload (MiB): Smashed data + Client weights W^C (exact unrounded sums)
    smashed_p0 = np.array([37.546875, 12.515625, 6.2578125])
    wc_p0 = np.array([0.0602417, 0.2116699, 0.9130859])
    smashed_p5 = np.array([18.7734375, 6.2578125, 3.12890625])
    wc_p5 = np.array([0.0193787, 0.0639648, 0.2564697])

    fl_p0 = 8.518
    fl_p5 = 2.233

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))

    # Panel (a): Client Parameter Share & Client Forward MAC Share
    w = 0.19
    b1 = axes[0].bar(x - 1.5 * w, beta_param_p0, w, color="#1f77b4", label=r"$\beta_{\mathrm{param}}$ ($p=0.0$)")
    b2 = axes[0].bar(x - 0.5 * w, beta_param_p5, w, color="#6baed6", label=r"$\beta_{\mathrm{param}}$ ($p=0.5$)")
    b3 = axes[0].bar(x + 0.5 * w, beta_mac_p0, w, color="#2ca02c", label=r"$\beta_{\mathrm{MAC}}$ ($p=0.0$)")
    b4 = axes[0].bar(x + 1.5 * w, beta_mac_p5, w, color="#74c476", label=r"$\beta_{\mathrm{MAC}}$ ($p=0.5$)")
    for bars in (b1, b2, b3, b4):
        for rect in bars:
            h = rect.get_height()
            axes[0].text(rect.get_x() + rect.get_width() / 2, h + 0.9, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    axes[0].set_title("(a) Client Parameter and Forward MAC Shares")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cuts)
    axes[0].set_ylabel("Client Share of Total Network (%)")
    axes[0].set_ylim(0, 72)
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.45)
    axes[0].legend(loc="upper left", ncol=2, framealpha=0.92, fontsize=8.0)

    # Panel (b): Per-Client Round FP32 Tensor Payload (MiB) vs FL
    w2 = 0.32
    axes[1].bar(x - w2 / 2, smashed_p0, w2, color="#1f77b4", label=r"Smashed ($p=0.0$)")
    axes[1].bar(x - w2 / 2, wc_p0, w2, bottom=smashed_p0, color="#ff7f0e", label=r"$W^C$ weights ($p=0.0$)")
    axes[1].bar(x + w2 / 2, smashed_p5, w2, color="#2ca02c", label=r"Smashed ($p=0.5$)")
    axes[1].bar(x + w2 / 2, wc_p5, w2, bottom=smashed_p5, color="#d62728", label=r"$W^C$ weights ($p=0.5$)")

    totals_p0 = smashed_p0 + wc_p0
    totals_p5 = smashed_p5 + wc_p5
    for i in range(len(cuts)):
        y0 = totals_p0[i] + 0.65
        if i == 2:  # avoid intersecting FL p=0.0 line (8.52 MiB)
            y0 = totals_p0[i] + 0.30
        axes[1].text(
            x[i] - w2 / 2, y0, f"{totals_p0[i]:.2f}",
            ha="center", va="bottom", fontsize=8.0,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.88),
            zorder=6,
        )
        axes[1].text(
            x[i] + w2 / 2, totals_p5[i] + 0.65, f"{totals_p5[i]:.2f}",
            ha="center", va="bottom", fontsize=8.0,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.88),
            zorder=6,
        )

    axes[1].axhline(fl_p0, color="#1f77b4", linestyle="--", lw=1.6, label=f"FL full model ($p=0.0$: {fl_p0:.2f} MiB)")
    axes[1].axhline(fl_p5, color="#2ca02c", linestyle=":", lw=1.8, label=f"FL full model ($p=0.5$: {fl_p5:.2f} MiB)")
    axes[1].set_title("(b) Per-Client Round FP32 Payload vs. FL ($n_k=1{,}602$)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(cuts)
    axes[1].set_ylabel("FP32 Tensor Volume / Client / Round (MiB)")
    axes[1].set_ylim(0, 44)
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.45)
    axes[1].legend(loc="upper right", framealpha=0.92, fontsize=7.6)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig_ablation_cut_tradeoff")


def plot_ablation_adam_curves():
    styles = {
        "SFLV1":           {"color": "#ff7f0e", "ls": "--", "lw": 2.0, "label": "SFLV1 (Replicas + FedAvg + Reset Adam)"},
        "SFLV2_ResetAdam": {"color": "#1f77b4", "ls": "-.", "lw": 2.0, "label": "SFLV2-ResetAdam (Shared + No FedAvg + Reset)"},
        "SFLV2":           {"color": "#2ca02c", "ls": "-",  "lw": 2.0, "label": "SFLV2 (Shared + No FedAvg + Persistent Adam)"},
    }
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))

    for key in ["SFLV1", "SFLV2_ResetAdam", "SFLV2"]:
        path = ADAM_CSVS[key]
        df = pd.read_csv(path)
        verify_seed_1234(df, path)
        st = styles[key]
        axes[0].plot(df["epoch"], df["test_acc"], color=st["color"], linestyle=st["ls"], linewidth=st["lw"], label=st["label"])
        axes[1].plot(df["epoch"], df["test_loss"], color=st["color"], linestyle=st["ls"], linewidth=st["lw"], label=st["label"])

    axes[0].set_title(r"(a) Batch-Averaged Test Accuracy ($p=0.5$, $\mathrm{cut}=4$)")
    axes[0].set_xlabel("Global Round")
    axes[0].set_ylabel("Batch-Averaged Test Accuracy (%)")
    axes[0].set_xlim(0, 200)
    axes[0].set_ylim(58, 79)
    axes[0].grid(True, linestyle="--", alpha=0.45)
    axes[0].legend(loc="lower right", framealpha=0.92, fontsize=8.0)

    axes[1].set_title(r"(b) Batch-Averaged Cross-Entropy Loss ($p=0.5$, $\mathrm{cut}=4$)")
    axes[1].set_xlabel("Global Round")
    axes[1].set_ylabel("Batch-Averaged Cross-Entropy Loss")
    axes[1].set_xlim(0, 200)
    axes[1].set_ylim(0.60, 2.08)
    axes[1].grid(True, linestyle="--", alpha=0.45)
    axes[1].legend(loc="upper right", framealpha=0.92, fontsize=8.0)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig_ablation_adam_curves")


if __name__ == "__main__":
    plot_ablation_cut_curves()
    plot_ablation_cut_tradeoff()
    plot_ablation_adam_curves()
    print("[DONE] All seed=1234 ablation figures generated successfully.")
