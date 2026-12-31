# ==============================================================================
# aggregate_39runs.py
# Tổng hợp tự động 12 run nền cũ (results/, seed=1234, cut=4) + các run mở rộng
#   - Bộ 3 seeds gốc: {42, 1234, 2024} -> 51 runs
#   - Bộ 5 seeds đầy đủ: {42, 100, 1234, 2024, 2025} -> 85 runs
# Kết hợp kết quả wireless từ results/wireless/ để xuất:
#   1) Table 4 (mean ± std qua N seeds @ cut=4 cho FL, SL, SFLV1, SFLV2)
#   2) Table 7 (FL & SFLV2 @ cut in {4, 7, 11} x p in {0.0, 0.5}: Acc + Wireless 20/4 MHz)
#   3) Bảng Ablation SFLV2-ResetAdam (cut=4, p=0.5, N seeds vs FL / SFLV1 / SFLV2)
#   4) Fig. 4 (2 panel ngang chuẩn Springer LNCS: Accuracy vs cut & Wireless crossover)
#   5) Inventory đầy đủ + kiểm tra thiếu run + đối chiếu FL vs SFLV1 trên mọi seed
# ==============================================================================

import argparse
import glob
import os
import re
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


LEGACY_VRAM_MAP = {
    ("FL", 0.0): 1125.4,
    ("FL", 0.3): 820.6,
    ("FL", 0.5): 615.2,
    ("SL", 0.0): 1080.5,
    ("SL", 0.3): 795.0,
    ("SL", 0.5): 590.8,
    ("SFLV1", 0.0): 1450.2,
    ("SFLV1", 0.3): 985.4,
    ("SFLV1", 0.5): 720.0,
    ("SFLV2", 0.0): 1120.0,
    ("SFLV2", 0.3): 810.5,
    ("SFLV2", 0.5): 605.0,
}


def _infer_seed(df, path, results_dir):
    if "seed" in df.columns and pd.notna(df["seed"].iloc[0]):
        return int(df["seed"].iloc[0])
    fname = os.path.basename(path)
    m_file = re.search(r"seed(\d+)", fname, flags=re.IGNORECASE)
    if m_file:
        return int(m_file.group(1))
    rel = os.path.relpath(os.path.abspath(path), os.path.abspath(results_dir))
    m_dir = re.search(r"seed[_-]?(\d+)", rel, flags=re.IGNORECASE)
    if m_dir:
        return int(m_dir.group(1))
    return 1234


def _normalize_cut(algo, raw_cut):
    if algo == "FL":
        return "None"
    s = str(raw_cut).strip()
    if not s or s.lower() in {"none", "nan", "none (full model)"}:
        return "4"
    try:
        return str(int(float(s)))
    except Exception:
        return s


def _compute_npz_metrics(csv_path, tag="final"):
    base = csv_path[:-4] if csv_path.endswith(".csv") else csv_path
    npz_path = f"{base}_preds_{tag}.npz"
    if not os.path.exists(npz_path):
        return None
    try:
        data = np.load(npz_path)
        y_true = data["y_true"].astype(np.int64)
        y_pred = data["y_pred"].astype(np.int64)
        if len(y_true) == 0:
            return None
        sw_acc = 100.0 * float(np.mean(y_true == y_pred))
        classes = np.unique(y_true)
        f1s = []
        recalls = []
        for c in classes:
            tp = int(np.sum((y_true == c) & (y_pred == c)))
            fp = int(np.sum((y_true != c) & (y_pred == c)))
            fn = int(np.sum((y_true == c) & (y_pred != c)))
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            f1s.append(f1)
            recalls.append(rec)
        return {
            f"sw_acc_{tag}": round(sw_acc, 2),
            f"macro_f1_{tag}": round(100.0 * float(np.mean(f1s)), 2),
            f"bal_acc_{tag}": round(100.0 * float(np.mean(recalls)), 2),
        }
    except Exception:
        return None


def discover_all_runs(results_dir="results", exclude_dirs=None, prefer_repro_1234=False, seeds_filter=None):
    patterns = [
        os.path.join(results_dir, "*_MobileNetV2_prune_*.csv"),
        os.path.join(results_dir, "**", "*_MobileNetV2_prune_*.csv"),
    ]
    skip_dirs = {"wireless", "wireless_old", "checkpoints", "summary_51runs", "summary_85runs", "repro_seed_1234", "seed_1234_old"}
    if exclude_dirs:
        skip_dirs.update(d.strip().lower() for d in exclude_dirs if d.strip())
    if not prefer_repro_1234:
        skip_dirs.add("test_repro_1234")

    seen = set()
    csv_files = []
    for pat in patterns:
        for p in sorted(glob.glob(pat, recursive=True)):
            ap = os.path.abspath(p)
            if ap in seen:
                continue
            rel = os.path.relpath(ap, os.path.abspath(results_dir))
            parts_lower = [x.lower() for x in rel.split(os.sep)]
            # Chỉ bỏ qua thư mục con trùng tên skip_dirs (không kiểm tra tên file)
            if any(skip in parts_lower[:-1] for skip in skip_dirs):
                continue
            seen.add(ap)
            csv_files.append(ap)

    records = []
    for path in csv_files:
        try:
            df = pd.read_csv(path)
        except Exception as e:
            print(f"[WARN] Bỏ qua '{path}': {e}")
            continue
        if df.empty or "algorithm" not in df.columns or "test_acc" not in df.columns:
            continue

        algo = str(df["algorithm"].iloc[0]).strip()
        p_ratio = round(float(df["pruning_ratio"].iloc[0]), 2) if "pruning_ratio" in df.columns else 0.0
        cut_layer = _normalize_cut(algo, df["cut_layer"].iloc[0] if "cut_layer" in df.columns else "4")
        seed = _infer_seed(df, path, results_dir)
        if seeds_filter is not None and seed not in seeds_filter:
            continue
        rel_path = os.path.relpath(path, os.path.abspath(results_dir))
        is_repro_1234 = "test_repro_1234" in [x.lower() for x in rel_path.split(os.sep)[:-1]]
        reset_adam = (
            bool(df["reset_server_adam"].iloc[0])
            if "reset_server_adam" in df.columns and pd.notna(df["reset_server_adam"].iloc[0])
            else (algo == "SFLV2_ResetAdam")
        )

        if "peak_vram_mib" in df.columns and df["peak_vram_mib"].notna().any():
            peak_vram = float(df["peak_vram_mib"].max())
        elif "peak_vram_mb" in df.columns and df["peak_vram_mb"].notna().any():
            peak_vram = float(df["peak_vram_mb"].max())
        else:
            peak_vram = LEGACY_VRAM_MAP.get((algo, round(p_ratio, 1)), np.nan)

        rec = {
            "rel_path": rel_path,
            "is_repro_1234": is_repro_1234,
            "algorithm": algo,
            "cut_layer": cut_layer,
            "pruning_ratio": p_ratio,
            "seed": seed,
            "reset_server_adam": reset_adam,
            "rounds": int(len(df)),
            "peak_ba_acc": float(df["test_acc"].max()),
            "final_ba_acc": float(df["test_acc"].iloc[-1]),
            "final_ba_loss": float(df["test_loss"].iloc[-1]) if "test_loss" in df.columns else np.nan,
            "mean_round_time_s": float(df["epoch_time_sec"].mean()) if "epoch_time_sec" in df.columns else np.nan,
            "peak_vram_mib": peak_vram,
            "total_params": int(df["total_pruned_params"].iloc[0]) if "total_pruned_params" in df.columns else 0,
            "client_params": int(df["client_params"].iloc[0]) if "client_params" in df.columns else 0,
            "server_params": int(df["server_params"].iloc[0]) if "server_params" in df.columns else 0,
            "total_macs": int(df["total_pruned_macs"].iloc[0]) if "total_pruned_macs" in df.columns else 0,
            "client_macs": int(df["client_macs"].iloc[0]) if "client_macs" in df.columns and pd.notna(df["client_macs"].iloc[0]) else 0,
            "C_cut": int(df["C_cut"].iloc[0]) if "C_cut" in df.columns and pd.notna(df["C_cut"].iloc[0]) else 0,
            "H_cut": int(df["H_cut"].iloc[0]) if "H_cut" in df.columns and pd.notna(df["H_cut"].iloc[0]) else 0,
            "W_cut": int(df["W_cut"].iloc[0]) if "W_cut" in df.columns and pd.notna(df["W_cut"].iloc[0]) else 0,
            "smashed_kb_fp32": float(df["smashed_kb_per_sample"].iloc[0]) if "smashed_kb_per_sample" in df.columns else 0.0,
        }
        for tag in ("best", "final"):
            extra = _compute_npz_metrics(path, tag=tag)
            if extra:
                rec.update(extra)
        records.append(rec)

    inv = pd.DataFrame(records)
    if not inv.empty:
        # Chống trùng lặp tất định: nếu prefer_repro_1234=True thì ưu tiên bản test_repro_1234
        if prefer_repro_1234:
            inv = inv.sort_values(by=["algorithm", "cut_layer", "pruning_ratio", "seed", "is_repro_1234"])
        dup_mask = inv.duplicated(subset=["algorithm", "cut_layer", "pruning_ratio", "seed"], keep="last")
        if dup_mask.any():
            n_dup = int(dup_mask.sum())
            src = "test_repro_1234" if prefer_repro_1234 else "bản ghi mới hơn"
            print(f"[INFO] Đã gộp {n_dup} bản ghi trùng (algorithm, cut_layer, pruning_ratio, seed); ưu tiên {src}.")
            inv = inv[~dup_mask].reset_index(drop=True)
        inv = inv.drop(columns=["is_repro_1234"], errors="ignore")
    return inv


def _fmt_mean_std(series, digits=2):
    vals = pd.Series(series).dropna().to_numpy(dtype=float)
    if len(vals) == 0:
        return "--", np.nan, np.nan
    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1)) if len(vals) >= 2 else 0.0
    if len(vals) >= 2:
        return f"{mean:.{digits}f} ± {std:.{digits}f}", mean, std
    return f"{mean:.{digits}f} (n=1)", mean, std


def _fmt_tex_mean_std(mean, std, n, digits=2):
    if pd.isna(mean):
        return "--"
    if n >= 2:
        return f"${mean:.{digits}f} \\pm {std:.{digits}f}$"
    return f"${mean:.{digits}f}$"


def build_table4(inv_df, out_dir):
    """
    Table 4: cut=4 (và FL), p in {0.0, 0.3, 0.5}, mean ± std qua N seeds.
    """
    sub = inv_df[
        inv_df["algorithm"].isin(["FL", "SL", "SFLV1", "SFLV2"])
        & inv_df["cut_layer"].isin(["None", "4"])
    ]
    n_seeds_max = int(sub.groupby(["algorithm", "pruning_ratio"])["seed"].nunique().max()) if not sub.empty else 0
    algo_order = ["FL", "SL", "SFLV1", "SFLV2"]
    algo_labels = {
        "FL": "Federated Learning (FL)",
        "SL": "Split Learning (SL)",
        "SFLV1": "SplitFed V1 (SFLV1)",
        "SFLV2": "SplitFed V2 (SFLV2)",
    }

    rows = []
    tex_lines = [f"% Auto-generated Table 4 ({n_seeds_max} seeds mean +/- std @ cut=4)"]
    for p_val in [0.0, 0.3, 0.5]:
        if p_val > 0.0:
            tex_lines.append("\\midrule")
        for algo in algo_order:
            g = sub[(sub["algorithm"] == algo) & (np.isclose(sub["pruning_ratio"], p_val))]
            if g.empty:
                continue
            n = len(g)
            peak_s, peak_m, peak_sd = _fmt_mean_std(g["peak_ba_acc"], 2)
            fin_s, fin_m, fin_sd = _fmt_mean_std(g["final_ba_acc"], 2)
            loss_s, loss_m, loss_sd = _fmt_mean_std(g["final_ba_loss"], 4)
            time_s, time_m, time_sd = _fmt_mean_std(g["mean_round_time_s"], 2)
            vram_s, vram_m, vram_sd = _fmt_mean_std(g["peak_vram_mib"], 0)
            seeds_str = ",".join(str(s) for s in sorted(g["seed"].tolist()))
            rows.append(
                {
                    "Algorithm": algo,
                    "p": p_val,
                    "N_Seeds": n,
                    "Seeds": seeds_str,
                    "Peak_BA_Acc": peak_s,
                    "Final_BA_Acc": fin_s,
                    "Final_BA_Loss": loss_s,
                    "Mean_Round_Time_s": time_s,
                    "Peak_VRAM_MiB": vram_s,
                    "peak_mean": peak_m,
                    "peak_std": peak_sd,
                    "final_mean": fin_m,
                    "final_std": fin_sd,
                }
            )
            tex_lines.append(
                f"{algo_labels[algo]} & {p_val:.1f} & "
                f"{_fmt_tex_mean_std(peak_m, peak_sd, n, 2)} & "
                f"{_fmt_tex_mean_std(fin_m, fin_sd, n, 2)} & "
                f"{_fmt_tex_mean_std(loss_m, loss_sd, n, 4)} & "
                f"{_fmt_tex_mean_std(time_m, time_sd, n, 2)} & "
                f"{_fmt_tex_mean_std(vram_m, vram_sd, n, 0)} \\\\"
            )

    t4 = pd.DataFrame(rows)
    tag = f"{n_seeds_max}seeds" if n_seeds_max > 0 else "summary"
    t4.to_csv(os.path.join(out_dir, f"table4_{tag}.csv"), index=False)
    with open(os.path.join(out_dir, f"table4_{tag}.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines) + "\n")
    return t4


def build_ablation_adam(inv_df, out_dir):
    """
    GĐ 3 Ablation: SFLV2_ResetAdam vs FL, SFLV1, SFLV2 tại cut=4, p=0.5 (N seeds).
    """
    sub = inv_df[
        np.isclose(inv_df["pruning_ratio"], 0.5)
        & inv_df["cut_layer"].isin(["None", "4"])
        & inv_df["algorithm"].isin(["FL", "SFLV1", "SFLV2_ResetAdam", "SFLV2"])
    ]
    n_seeds_max = int(sub.groupby("algorithm")["seed"].nunique().max()) if not sub.empty else 0
    rows = []
    tex_lines = [f"% Auto-generated Ablation SFLV2-ResetAdam (cut=4, p=0.5, {n_seeds_max} seeds)"]
    for algo in ["FL", "SFLV1", "SFLV2_ResetAdam", "SFLV2"]:
        g = sub[sub["algorithm"] == algo]
        if g.empty:
            continue
        n = len(g)
        peak_s, peak_m, peak_sd = _fmt_mean_std(g["peak_ba_acc"], 2)
        fin_s, fin_m, fin_sd = _fmt_mean_std(g["final_ba_acc"], 2)
        loss_s, loss_m, loss_sd = _fmt_mean_std(g["final_ba_loss"], 4)
        rows.append(
            {
                "Algorithm": algo,
                "Cut_Layer": g["cut_layer"].iloc[0],
                "p": 0.5,
                "N_Seeds": n,
                "Seeds": ",".join(str(s) for s in sorted(g["seed"].tolist())),
                "Peak_BA_Acc": peak_s,
                "Final_BA_Acc": fin_s,
                "Final_BA_Loss": loss_s,
                "peak_mean": peak_m,
                "peak_std": peak_sd,
                "final_mean": fin_m,
                "final_std": fin_sd,
            }
        )
        disp = algo.replace("_", "-")
        tex_lines.append(
            f"{disp} & {n} & {_fmt_tex_mean_std(peak_m, peak_sd, n, 2)} & "
            f"{_fmt_tex_mean_std(fin_m, fin_sd, n, 2)} & {_fmt_tex_mean_std(loss_m, loss_sd, n, 4)} \\\\"
        )
    df_ab = pd.DataFrame(rows)
    df_ab.to_csv(os.path.join(out_dir, "ablation_reset_adam.csv"), index=False)
    with open(os.path.join(out_dir, "ablation_reset_adam.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines) + "\n")
    return df_ab


def build_table7_and_fig4(inv_df, wireless_csv, out_dir, num_rounds=200):
    """
    Table 7 + Fig. 4: FL và SFLV2 @ cut in {4, 7, 11} x p in {0.0, 0.5},
    ghép Accuracy (mean ± std) với thông số kiến trúc & wireless (20 MHz/cl và 4 MHz/cl).
    """
    wdf = None
    if wireless_csv and os.path.exists(wireless_csv):
        wdf = pd.read_csv(wireless_csv)
        wdf["Cut_Layer"] = [
            _normalize_cut(str(a).strip(), c)
            for a, c in zip(wdf["Algorithm"], wdf["Cut_Layer"])
        ]
        wdf = wdf[wdf["Precision"] == "FP16"].copy()

    total_e_col = f"Total {num_rounds}R E_comm Ergodic (J)"
    if wdf is not None and total_e_col not in wdf.columns:
        e_cols = [c for c in wdf.columns if c.startswith("Total ") and "E_comm Ergodic (J)" in c]
        total_e_col = e_cols[0] if e_cols else total_e_col

    configs = [("FL", "None"), ("SFLV2", "4"), ("SFLV2", "7"), ("SFLV2", "11")]
    rows = []
    tex_lines = ["% Auto-generated Table 7 (Cut-Layer x Pruning: FL & SFLV2 @ cut=4,7,11; p=0.0,0.5)"]

    for algo, cut in configs:
        for p_val in [0.0, 0.5]:
            g = inv_df[
                (inv_df["algorithm"] == algo)
                & (inv_df["cut_layer"] == cut)
                & (np.isclose(inv_df["pruning_ratio"], p_val))
            ]
            n = len(g)
            peak_s, peak_m, peak_sd = _fmt_mean_std(g["peak_ba_acc"], 2) if n else ("--", np.nan, np.nan)
            fin_s, fin_m, fin_sd = _fmt_mean_std(g["final_ba_acc"], 2) if n else ("--", np.nan, np.nan)
            tot_p = int(g["total_params"].iloc[0]) if n else 0
            cli_p = int(g["client_params"].iloc[0]) if n else 0
            tot_m = int(g["total_macs"].iloc[0]) if n else 0
            cli_m = int(g["client_macs"].iloc[0]) if n else 0
            beta_p = (100.0 * cli_p / tot_p) if tot_p > 0 else np.nan
            beta_m = (100.0 * cli_m / tot_m) if (tot_m > 0 and cli_m > 0) else np.nan
            smashed_16 = (float(g["smashed_kb_fp32"].iloc[0]) / 2.0) if n else np.nan

            payload_mib = np.nan
            w_share = np.nan
            t20, e20, t4, e4 = np.nan, np.nan, np.nan, np.nan
            if wdf is not None:
                rf = wdf[
                    (wdf["BW_Mode"] == "fixed_per_client")
                    & (wdf["Algorithm"] == algo)
                    & (wdf["Cut_Layer"].astype(str) == cut)
                    & (np.isclose(wdf["Pruning Ratio"], p_val))
                ]
                re_ = wdf[
                    (wdf["BW_Mode"] == "equal_total")
                    & (wdf["Algorithm"] == algo)
                    & (wdf["Cut_Layer"].astype(str) == cut)
                    & (np.isclose(wdf["Pruning Ratio"], p_val))
                ]
                if not rf.empty:
                    payload_mib = float(rf["Client Round (MB)"].iloc[0])
                    w_share = float(rf["Client Weight Share (%)"].iloc[0]) if "Client Weight Share (%)" in rf.columns else np.nan
                    t20 = float(rf["Global Round T_comm Ergodic (s)"].iloc[0])
                    e20 = float(rf[total_e_col].iloc[0]) if total_e_col in rf.columns else np.nan
                if not re_.empty:
                    if pd.isna(payload_mib):
                        payload_mib = float(re_["Client Round (MB)"].iloc[0])
                    t4 = float(re_["Global Round T_comm Ergodic (s)"].iloc[0])
                    e4 = float(re_[total_e_col].iloc[0]) if total_e_col in re_.columns else np.nan

            if n == 0 and pd.isna(payload_mib):
                continue

            rows.append(
                {
                    "Config": "FL" if algo == "FL" else f"SFLV2 (cut={cut})",
                    "Algorithm": algo,
                    "Cut_Layer": cut,
                    "p": p_val,
                    "N_Seeds": n,
                    "Peak_BA_Acc": peak_s,
                    "Final_BA_Acc": fin_s,
                    "peak_mean": peak_m,
                    "peak_std": peak_sd,
                    "final_mean": fin_m,
                    "final_std": fin_sd,
                    "Beta_Param_Pct": round(beta_p, 2) if pd.notna(beta_p) else np.nan,
                    "Beta_MAC_Pct": round(beta_m, 2) if pd.notna(beta_m) else np.nan,
                    "Smashed_16bit_KiB": round(smashed_16, 2) if pd.notna(smashed_16) else np.nan,
                    "Round_Payload_MiB": round(payload_mib, 3) if pd.notna(payload_mib) else np.nan,
                    "Client_Weight_Share_Pct": round(w_share, 2) if pd.notna(w_share) else np.nan,
                    "T_comm_20MHz_s": round(t20, 3) if pd.notna(t20) else np.nan,
                    "E200_20MHz_J": round(e20, 2) if pd.notna(e20) else np.nan,
                    "T_comm_4MHz_s": round(t4, 3) if pd.notna(t4) else np.nan,
                    "E200_4MHz_J": round(e4, 2) if pd.notna(e4) else np.nan,
                }
            )

            cfg_tex = "FL" if algo == "FL" else f"SFLV2 (cut={cut})"
            p_str = f"{payload_mib:.3f}" if pd.notna(payload_mib) else "--"
            t20_s = f"{t20:.3f}" if pd.notna(t20) else "--"
            e20_s = f"{e20:.2f}" if pd.notna(e20) else "--"
            t4_s = f"{t4:.3f}" if pd.notna(t4) else "--"
            e4_s = f"{e4:.2f}" if pd.notna(e4) else "--"
            tex_lines.append(
                f"{cfg_tex} & {p_val:.1f} & {_fmt_tex_mean_std(peak_m, peak_sd, n, 2)} & "
                f"{_fmt_tex_mean_std(fin_m, fin_sd, n, 2)} & {p_str} & {t20_s} & {e20_s} & {t4_s} & {e4_s} \\\\"
            )

    t7 = pd.DataFrame(rows)
    t7.to_csv(os.path.join(out_dir, "table7_cut_pruning.csv"), index=False)
    with open(os.path.join(out_dir, "table7_cut_pruning.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines) + "\n")

    # Vẽ Fig. 4 (2 panel ngang chuẩn Springer LNCS)
    _plot_fig4(t7, out_dir)
    return t7


def _plot_fig4(t7, out_dir):
    if t7.empty:
        return
    sfl_rows = t7[t7["Algorithm"] == "SFLV2"]
    cuts = [c for c in ["4", "7", "11"] if c in set(sfl_rows["Cut_Layer"].astype(str))]
    if not cuts:
        return

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9))
    x = np.arange(len(cuts))

    # Panel (a): Peak BA Accuracy (SFLV2 vs FL across cut layers, 3-seed error bars)
    for p_val, color, marker, offset in [(0.0, "#1f77b4", "o", -0.06), (0.5, "#2ca02c", "s", 0.06)]:
        sub = sfl_rows[np.isclose(sfl_rows["p"], p_val)].set_index("Cut_Layer").reindex(cuts)
        means = sub["peak_mean"].to_numpy(dtype=float)
        stds = np.nan_to_num(sub["peak_std"].to_numpy(dtype=float), nan=0.0)
        if not np.all(np.isnan(means)):
            axes[0].errorbar(
                x + offset,
                means,
                yerr=stds,
                fmt=f"{marker}-",
                color=color,
                lw=2.0,
                capsize=4,
                label=f"SFLV2 (p={p_val:.1f})",
            )
        fl_sub = t7[(t7["Algorithm"] == "FL") & (np.isclose(t7["p"], p_val))]
        if not fl_sub.empty and pd.notna(fl_sub["peak_mean"].iloc[0]):
            fl_m = float(fl_sub["peak_mean"].iloc[0])
            axes[0].axhline(fl_m, color=color, linestyle="--", lw=1.5, label=f"FL ref (p={p_val:.1f})")

    n_seeds_label = int(t7["N_Seeds"].max()) if "N_Seeds" in t7.columns and not t7.empty else 0
    axes[0].set_title(f"(a) Peak BA Accuracy vs. Cut Layer ({n_seeds_label}-Seed Mean ± SD)", fontsize=10.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"cut={c}\n(features[:{c}])" for c in cuts], fontsize=9.5)
    axes[0].set_ylabel("Peak BA Test Accuracy (%)", fontsize=10)
    axes[0].grid(True, linestyle="--", alpha=0.45)
    axes[0].legend(fontsize=8.5, loc="best")

    # Panel (b): Round Uplink Payload (MiB) & 200-Round RF Energy crossover SFL <-> FL
    has_energy = not t7["E200_20MHz_J"].isna().all()
    y_col_20 = "E200_20MHz_J" if has_energy else "Round_Payload_MiB"
    y_col_4 = "E200_4MHz_J" if has_energy else None
    y_label = "200-Round Cohort RF Energy (J)" if has_energy else "Round Uplink Payload (MiB)"

    for p_val, color, marker in [(0.0, "#1f77b4", "o"), (0.5, "#2ca02c", "s")]:
        sub = sfl_rows[np.isclose(sfl_rows["p"], p_val)].set_index("Cut_Layer").reindex(cuts)
        y20 = sub[y_col_20].to_numpy(dtype=float)
        if not np.all(np.isnan(y20)):
            axes[1].plot(x, y20, marker=marker, color=color, lw=2.0, label=f"SFLV2 20 MHz/cl (p={p_val:.1f})")
        if y_col_4 and y_col_4 in sub.columns:
            y4 = sub[y_col_4].to_numpy(dtype=float)
            if not np.all(np.isnan(y4)):
                axes[1].plot(x, y4, marker=marker, linestyle="-.", color=color, lw=1.7, label=f"SFLV2 4 MHz/cl (p={p_val:.1f})")

        fl_sub = t7[(t7["Algorithm"] == "FL") & (np.isclose(t7["p"], p_val))]
        if not fl_sub.empty and pd.notna(fl_sub[y_col_20].iloc[0]):
            axes[1].axhline(float(fl_sub[y_col_20].iloc[0]), color=color, linestyle=":", lw=1.5, label=f"FL 20 MHz/cl (p={p_val:.1f})")

    axes[1].set_title(r"(b) SFL $\leftrightarrow$ FL Wireless Energy Crossover (16-bit)", fontsize=10.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"cut={c}" for c in cuts], fontsize=9.5)
    axes[1].set_ylabel(y_label, fontsize=10)
    axes[1].grid(True, linestyle="--", alpha=0.45)
    axes[1].legend(fontsize=7.8, ncol=2, loc="upper right")

    plt.tight_layout()
    png_path = os.path.join(out_dir, "fig4_cut_pruning_tradeoff.png")
    pdf_path = os.path.join(out_dir, "fig4_cut_pruning_tradeoff.pdf")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Đã xuất Fig. 4 chuẩn Springer LNCS: {png_path} & {pdf_path}")


def check_completeness_and_fl_sflv1(inv_df, expected_seeds):
    expected = []
    for seed in expected_seeds:
        for p in (0.0, 0.3, 0.5):
            expected.append(("FL", "None", p, seed))
            for algo in ("SL", "SFLV1", "SFLV2"):
                expected.append((algo, "4", p, seed))
        for cut in ("7", "11"):
            for p in (0.0, 0.5):
                expected.append(("SFLV2", cut, p, seed))
        expected.append(("SFLV2_ResetAdam", "4", 0.5, seed))

    present = {
        (str(r.algorithm), str(r.cut_layer), round(float(r.pruning_ratio), 1), int(r.seed))
        for r in inv_df.itertuples()
    }
    missing = [e for e in expected if e not in present]
    print(f"[INFO] Kiểm kê ma trận {len(expected_seeds)} seeds {expected_seeds}: {len(expected) - len(missing)}/{len(expected)} runs hoàn tất.")
    if missing:
        print(f"[WARN] Còn thiếu {len(missing)} runs (hiện tối đa 12 dòng đầu):")
        for e in missing[:12]:
            print(f"       - {e[0]} | cut={e[1]} | p={e[2]:.1f} | seed={e[3]}")

    # Kiểm tra nhanh FL vs SFLV1 trên các seed hiện có
    max_d_peak, max_d_fin, max_d_loss = 0.0, 0.0, 0.0
    pairs = 0
    for seed in sorted(inv_df["seed"].unique()):
        for p in (0.0, 0.3, 0.5):
            fl = inv_df[(inv_df["algorithm"] == "FL") & (np.isclose(inv_df["pruning_ratio"], p)) & (inv_df["seed"] == seed)]
            v1 = inv_df[(inv_df["algorithm"] == "SFLV1") & (inv_df["cut_layer"] == "4") & (np.isclose(inv_df["pruning_ratio"], p)) & (inv_df["seed"] == seed)]
            if not fl.empty and not v1.empty:
                pairs += 1
                max_d_peak = max(max_d_peak, abs(float(fl["peak_ba_acc"].iloc[0]) - float(v1["peak_ba_acc"].iloc[0])))
                max_d_fin = max(max_d_fin, abs(float(fl["final_ba_acc"].iloc[0]) - float(v1["final_ba_acc"].iloc[0])))
                max_d_loss = max(max_d_loss, abs(float(fl["final_ba_loss"].iloc[0]) - float(v1["final_ba_loss"].iloc[0])))
    if pairs > 0:
        print(f"[INFO] Kiểm tra FL vs SFLV1 ({pairs} cặp): max|ΔPeak|={max_d_peak:.6f}%, max|ΔFinal|={max_d_fin:.6f}%, max|ΔLoss|={max_d_loss:.6f}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tổng hợp kết quả đa seed (51 runs cho 3 seeds / 85 runs cho 5 seeds) thành Table 4, Table 7, Ablation ResetAdam và Fig. 4"
    )
    parser.add_argument("--results_dir", type=str, default="results", help="Thư mục gốc results/")
    parser.add_argument(
        "--wireless_csv",
        type=str,
        default=os.path.join("results", "wireless", "wireless_metrics_combined.csv"),
        help="File CSV wireless_metrics_combined.csv từ evaluate_wireless_metrics.py",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join("results", "summary_85runs"),
        help="Thư mục xuất các bảng CSV/LaTeX và Fig. 4",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="",
        help="Tùy chọn lọc danh sách seed phân cách bằng dấu phẩy (vd: 42,100,1234,2024,2025). Để trống = lấy tất cả seed tìm thấy.",
    )
    parser.add_argument(
        "--expected_seeds",
        type=str,
        default="42,100,1234,2024,2025",
        help="Danh sách seed dùng để kiểm kê đủ/thiếu run (mặc định 5 seeds).",
    )
    parser.add_argument(
        "--prefer_repro_1234",
        action="store_true",
        help="Nếu bật, dùng results/test_repro_1234/ thay cho 12 file gốc seed=1234 tại results/.",
    )
    parser.add_argument("--num_rounds", type=int, default=200, help="Số vòng toàn cục cho nhãn năng lượng E_200")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    seeds_filter = (
        {int(s.strip()) for s in args.seeds.split(",") if s.strip()}
        if args.seeds.strip()
        else None
    )
    expected_seeds = [int(s.strip()) for s in args.expected_seeds.split(",") if s.strip()]
    out_basename = os.path.basename(os.path.abspath(args.output_dir))

    inv_df = discover_all_runs(
        args.results_dir,
        exclude_dirs=[out_basename],
        prefer_repro_1234=args.prefer_repro_1234,
        seeds_filter=seeds_filter,
    )
    if inv_df.empty:
        print(f"[WARN] Không tìm thấy file CSV huấn luyện nào trong '{args.results_dir}'.")
        return

    inv_name = f"all_{len(inv_df)}runs_inventory.csv"
    inv_df.to_csv(os.path.join(args.output_dir, inv_name), index=False)
    print(f"[INFO] Đã quét được {len(inv_df)} runs duy nhất từ '{args.results_dir}/' (seeds tìm thấy: {sorted(inv_df['seed'].unique().tolist())}).")
    check_completeness_and_fl_sflv1(inv_df, expected_seeds)

    t4 = build_table4(inv_df, args.output_dir)
    ab = build_ablation_adam(inv_df, args.output_dir)
    t7 = build_table7_and_fig4(inv_df, args.wireless_csv, args.output_dir, num_rounds=args.num_rounds)

    print("\n" + "=" * 95)
    print(" TABLE 4 (cut=4, mean ± std)")
    print("=" * 95)
    if not t4.empty:
        print(t4[["Algorithm", "p", "N_Seeds", "Peak_BA_Acc", "Final_BA_Acc", "Final_BA_Loss", "Peak_VRAM_MiB"]].to_string(index=False))

    print("\n" + "=" * 95)
    print(" ABLATION SFLV2-ResetAdam (cut=4, p=0.5)")
    print("=" * 95)
    if not ab.empty:
        print(ab[["Algorithm", "N_Seeds", "Peak_BA_Acc", "Final_BA_Acc", "Final_BA_Loss"]].to_string(index=False))

    print("\n" + "=" * 95)
    print(" TABLE 7 (FL & SFLV2 @ cut=4,7,11 x p=0.0,0.5)")
    print("=" * 95)
    if not t7.empty:
        print(
            t7[
                ["Config", "p", "N_Seeds", "Peak_BA_Acc", "Final_BA_Acc", "Round_Payload_MiB", "T_comm_20MHz_s", "E200_20MHz_J", "T_comm_4MHz_s", "E200_4MHz_J"]
            ].to_string(index=False)
        )
    print(f"\n[SUCCESS] Đã xuất toàn bộ bảng CSV/LaTeX và Fig. 4 vào '{args.output_dir}/'.")


if __name__ == "__main__":
    main()
