# ==============================================================================
# evaluate_wireless_metrics.py
# Đánh giá hậu kỳ (Post-hoc Analytical & Monte Carlo Simulation) các chỉ số
# truyền thông vô tuyến trong `latex/draft.tex` (Section 3.1, 3.2, 4.4, 4.5):
#   - Achievable Uplink Rate R_{k,t} (20 MHz/client & 4 MHz/client)
#   - Modeled Uplink Airtime tau_comm / T_comm
#   - Radiated RF Transmit Energy E_RF (per-batch, per-round cohort, 200-round)
# Hỗ trợ:
#   - Đọc động (M, M_C, C_cut, H_cut, W_cut) cho mọi cut_layer in {4, 7, 11}
#     và pruning_ratio in {0.0, 0.3, 0.5} từ cây thư mục results/ (gom nhiều seed).
#   - 2 chế độ băng thông (--bw_mode fixed_per_client | equal_total | both):
#       * fixed_per_client: 20 MHz/client (100 MHz tổng cho FL/SFL, 20 MHz cho SL)
#       * equal_total     : 4 MHz/client cho CẢ FL & SFL vs. 20 MHz cho SL (tổng 20 MHz)
#   - Khớp 100% điểm neo Table 6 (--seed 1234, cut=4, fixed_per_client).
# ==============================================================================

import argparse
import glob
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def dbm_to_watts(dbm):
    return 10.0 ** ((dbm - 30.0) / 10.0)


def db_to_linear(db):
    return 10.0 ** (db / 10.0)


def compute_shannon_rate_bps(
    distances_m,
    rayleigh_power_gain,
    bandwidth_hz=20e6,
    tx_power_w=0.1,
    rho0_db=-30.0,
    d0_m=1.0,
    alpha=3.5,
    n0_dbm_per_hz=-174.0,
):
    """
    Công thức (1) trong draft.tex:
        gamma_k = P_k * rho_0 * (d_k / d_0)^(-alpha) / (N_0 * B_k)
        R_{k,t} = B_k * log2(1 + gamma_k * |h_{k,t}|^2)
    Trả về tốc độ truyền uplink tức thời (bits/s).
    """
    rho0 = db_to_linear(rho0_db)
    n0_w_hz = dbm_to_watts(n0_dbm_per_hz)
    sigma2 = n0_w_hz * bandwidth_hz
    path_loss_gain = rho0 * (distances_m / d0_m) ** (-alpha)
    snr = (tx_power_w * rayleigh_power_gain * path_loss_gain) / sigma2
    return bandwidth_hz * np.log2(1.0 + snr)


def _normalize_cut_layer(algo, raw_cut):
    if algo == "FL":
        return "None"
    s = str(raw_cut).strip()
    if not s or s.lower() in {"none", "nan", "none (full model)"}:
        return "4"
    try:
        return str(int(float(s)))
    except Exception:
        return s


def _cut_sort_key(cut_str):
    if cut_str == "None":
        return 0
    try:
        return int(cut_str)
    except Exception:
        return 999


def load_experiment_profiles(
    results_dir="results",
    n_train_per_client=1602,
    batch_size=128,
    include_analytical_cuts=False,
    seed=1234,
):
    """
    Đọc động cấu hình kiến trúc (M, M_C, M_S, C_cut, H_cut, W_cut, smashed_bits)
    từ tất cả các file CSV huấn luyện trong `results_dir` và các thư mục con
    (seed_42/, seed_2024/, ablation_cut/seed_*/, v.v.).
    Tự động gộp theo (algorithm, cut_layer, pruning_ratio) để tránh lặp khi có nhiều seed.
    """
    patterns = [
        os.path.join(results_dir, "*_MobileNetV2_prune_*.csv"),
        os.path.join(results_dir, "**", "*_MobileNetV2_prune_*.csv"),
    ]
    seen_paths = set()
    csv_files = []
    for pat in patterns:
        for p in sorted(glob.glob(pat, recursive=True)):
            ap = os.path.abspath(p)
            if ap in seen_paths:
                continue
            rel = os.path.relpath(ap, os.path.abspath(results_dir))
            parts_lower = [x.lower() for x in rel.split(os.sep)]
            if any(skip in parts_lower[:-1] for skip in ("wireless", "wireless_old", "checkpoints", "summary_51runs", "summary_85runs", "ablation_adam", "seed_1234_old", "repro_seed_1234")):
                continue
            seen_paths.add(ap)
            csv_files.append(ap)

    grouped = {}
    for path in csv_files:
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        required_cols = {
            "algorithm",
            "pruning_ratio",
            "client_params",
            "server_params",
            "total_pruned_params",
            "smashed_kb_per_sample",
            "test_acc",
        }
        if not required_cols.issubset(df.columns) or df.empty:
            continue

        algo = str(df["algorithm"].iloc[0]).strip()
        if algo not in {"FL", "SL", "SFLV1", "SFLV2"}:
            continue

        p_ratio = round(float(df["pruning_ratio"].iloc[0]), 4)
        cut_layer = _normalize_cut_layer(algo, df["cut_layer"].iloc[0] if "cut_layer" in df.columns else "4")
        client_params = int(df["client_params"].iloc[0])
        server_params = int(df["server_params"].iloc[0])
        total_params = int(df["total_pruned_params"].iloc[0])
        smashed_kb_fp32 = float(df["smashed_kb_per_sample"].iloc[0])

        c_cut = int(df["C_cut"].iloc[0]) if "C_cut" in df.columns and pd.notna(df["C_cut"].iloc[0]) else 0
        h_cut = int(df["H_cut"].iloc[0]) if "H_cut" in df.columns and pd.notna(df["H_cut"].iloc[0]) else 0
        w_cut = int(df["W_cut"].iloc[0]) if "W_cut" in df.columns and pd.notna(df["W_cut"].iloc[0]) else 0

        if algo == "FL":
            smashed_bits_per_sample_fp32 = 0
        elif c_cut > 0 and h_cut > 0 and w_cut > 0:
            smashed_bits_per_sample_fp32 = int(c_cut * h_cut * w_cut * 32)
            smashed_kb_fp32 = round((c_cut * h_cut * w_cut * 4) / 1024.0, 4)
        else:
            smashed_bits_per_sample_fp32 = int(round(smashed_kb_fp32 * 1024.0 * 8.0))

        num_epochs = len(df)
        best_acc = float(df["test_acc"].max())
        key = (algo, cut_layer, round(p_ratio, 2))

        if key not in grouped:
            grouped[key] = {
                "algorithm": algo,
                "pruning_ratio": p_ratio,
                "cut_layer": cut_layer,
                "client_params": client_params,
                "server_params": server_params,
                "total_params": total_params,
                "C_cut": c_cut,
                "H_cut": h_cut,
                "W_cut": w_cut,
                "smashed_kb_fp32": smashed_kb_fp32,
                "smashed_bits_per_sample_fp32": smashed_bits_per_sample_fp32,
                "n_train_per_client": n_train_per_client,
                "batch_size": batch_size,
                "num_epochs": num_epochs,
                "best_accs": [best_acc],
                "n_csv": 1,
                "source": "csv",
            }
        else:
            existing = grouped[key]
            if (
                existing["total_params"] != total_params
                or existing["client_params"] != client_params
                or existing["smashed_bits_per_sample_fp32"] != smashed_bits_per_sample_fp32
            ):
                print(
                    f"[WARN] Kiến trúc khác biệt giữa các seed cho {key}: "
                    f"({existing['total_params']}, {existing['client_params']}, {existing['smashed_bits_per_sample_fp32']}) vs "
                    f"({total_params}, {client_params}, {smashed_bits_per_sample_fp32}) tại {path}"
                )
            existing["best_accs"].append(best_acc)
            existing["n_csv"] += 1
            if c_cut > 0 and existing["C_cut"] == 0:
                existing["C_cut"], existing["H_cut"], existing["W_cut"] = c_cut, h_cut, w_cut

    if include_analytical_cuts:
        try:
            from models_pruned import build_and_prune_split_mobilenetv2
            from utils import set_seed

            for c_val in (4, 7, 11):
                for p_val in (0.0, 0.5):
                    key = ("SFLV2", str(c_val), round(p_val, 2))
                    if key in grouped:
                        continue
                    set_seed(seed)
                    _, _, st = build_and_prune_split_mobilenetv2(
                        num_classes=7,
                        pruning_ratio=p_val,
                        cut_layer=c_val,
                        img_size=64,
                        pretrained=False,
                        prune_cut_boundary=True,
                        device="cpu",
                    )
                    c_cut, h_cut, w_cut = st["C_cut"], st["H_cut"], st["W_cut"]
                    grouped[key] = {
                        "algorithm": "SFLV2",
                        "pruning_ratio": p_val,
                        "cut_layer": str(c_val),
                        "client_params": int(st["client_params"]),
                        "server_params": int(st["server_params"]),
                        "total_params": int(st["pruned_params"]),
                        "C_cut": c_cut,
                        "H_cut": h_cut,
                        "W_cut": w_cut,
                        "smashed_kb_fp32": round((c_cut * h_cut * w_cut * 4) / 1024.0, 4),
                        "smashed_bits_per_sample_fp32": int(c_cut * h_cut * w_cut * 32),
                        "n_train_per_client": n_train_per_client,
                        "batch_size": batch_size,
                        "num_epochs": 200,
                        "best_accs": [np.nan],
                        "n_csv": 0,
                        "source": "analytical_model",
                    }
        except Exception as e:
            print(f"[WARN] Không thể profile analytical cuts từ models_pruned.py: {e}")

    if not grouped:
        raise FileNotFoundError(f"Không tìm thấy file CSV kết quả hợp lệ nào trong '{results_dir}/'.")

    profiles = []
    for prof in grouped.values():
        accs = [a for a in prof["best_accs"] if pd.notna(a)]
        prof["best_acc"] = float(np.mean(accs)) if accs else float("nan")
        profiles.append(prof)

    algo_order = {"FL": 0, "SL": 1, "SFLV1": 2, "SFLV2": 3}
    profiles.sort(
        key=lambda x: (
            _cut_sort_key(x["cut_layer"]),
            round(x["pruning_ratio"], 2),
            algo_order.get(x["algorithm"], 99),
        )
    )
    return profiles


def simulate_wireless_channel(
    num_clients=5,
    num_rounds=200,
    mc_trials=1000,
    d_min=50.0,
    d_max=300.0,
    bandwidth_hz=20e6,
    tx_power_w=0.1,
    rho0_db=-30.0,
    d0_m=1.0,
    alpha=3.5,
    n0_dbm_per_hz=-174.0,
    seed=1234,
):
    """
    Mô phỏng Monte Carlo kênh truyền uplink theo Table 2 của draft.tex:
      - d_k ~ Uniform(50, 300) m cho mỗi trial (tọa độ tĩnh trong suốt 200 vòng)
      - |h_{k,t}|^2 ~ Exp(1) i.i.d. qua các client k và global epoch t
    Trả về đồng thời rates_20mhz (B_k = bandwidth_hz) và rates_equal (B_k = bandwidth_hz / num_clients)
    trên CÙNG một tập khoảng cách & pha-đinh Rayleigh (paired Monte Carlo).
    """
    rng = np.random.default_rng(seed)
    distances = rng.uniform(d_min, d_max, size=(mc_trials, 1, num_clients))
    h2 = rng.exponential(scale=1.0, size=(mc_trials, num_rounds, num_clients))
    rates_fixed_bps = compute_shannon_rate_bps(
        distances_m=distances,
        rayleigh_power_gain=h2,
        bandwidth_hz=bandwidth_hz,
        tx_power_w=tx_power_w,
        rho0_db=rho0_db,
        d0_m=d0_m,
        alpha=alpha,
        n0_dbm_per_hz=n0_dbm_per_hz,
    )
    rates_equal_conc_bps = compute_shannon_rate_bps(
        distances_m=distances,
        rayleigh_power_gain=h2,
        bandwidth_hz=bandwidth_hz / float(num_clients),
        tx_power_w=tx_power_w,
        rho0_db=rho0_db,
        d0_m=d0_m,
        alpha=alpha,
        n0_dbm_per_hz=n0_dbm_per_hz,
    )
    return rates_fixed_bps, rates_equal_conc_bps, distances


def compute_payload_bits(profile, n_bits):
    """
    Tính dung lượng truyền uplink (bits):
      - FL          : q_W * M(p)
      - SL          : E * n_k * a(p; q_A)
      - SFLV1/SFLV2 : E * n_k * a(p; q_A) + q_W * M_C(p)
    Trả về (per_batch_smashed_bits, per_round_client_bits, client_weight_bits).
    """
    algo = profile["algorithm"]
    scale = n_bits / 32.0
    per_sample_smashed_bits = profile["smashed_bits_per_sample_fp32"] * scale

    if algo == "FL":
        per_batch_smashed_bits = 0.0
        weight_bits = float(profile["total_params"] * n_bits)
        per_round_client_bits = weight_bits
    elif algo == "SL":
        per_batch_smashed_bits = float(profile["batch_size"] * per_sample_smashed_bits)
        weight_bits = 0.0
        per_round_client_bits = float(profile["n_train_per_client"] * per_sample_smashed_bits)
    else:  # SFLV1, SFLV2
        per_batch_smashed_bits = float(profile["batch_size"] * per_sample_smashed_bits)
        weight_bits = float(profile["client_params"] * n_bits)
        per_round_client_bits = float(profile["n_train_per_client"] * per_sample_smashed_bits) + weight_bits

    return per_batch_smashed_bits, per_round_client_bits, weight_bits


def evaluate_all_scenarios(
    profiles,
    rates_fixed_bps,
    rates_equal_conc_bps=None,
    bw_mode="fixed_per_client",
    bandwidth_mhz=20.0,
    num_clients=5,
    tx_power_w=0.1,
    precisions=(16, 32),
):
    """
    Tính toán chi tiết tau_comm (T_comm) và E_RF cho tất cả cấu hình theo chế độ băng thông:
      - fixed_per_client: mọi thuật toán dùng B_k = 20 MHz/client (FL/SFL: 100 MHz tổng; SL: 20 MHz).
      - equal_total     : FL, SFLV1, SFLV2 dùng B_k = 20/K = 4 MHz/client; SL dùng 20 MHz (cùng tổng 20 MHz).
    """
    rows = []
    num_rounds = rates_fixed_bps.shape[1]

    def _precompute(rates_bps):
        inv_r = 1.0 / rates_bps
        erg_r = np.mean(rates_bps, axis=1)
        erg_inv_r = 1.0 / erg_r
        return {
            "inv_rate": inv_r,
            "ergodic_inv_rate": erg_inv_r,
            "max_inv_rate_per_round": np.max(inv_r, axis=2),
            "sum_inv_rate_per_round": np.sum(inv_r, axis=2),
        }

    stats_20 = _precompute(rates_fixed_bps)
    stats_4 = _precompute(rates_equal_conc_bps) if rates_equal_conc_bps is not None else stats_20

    for n_bits in precisions:
        prec_label = f"FP{n_bits}"
        for prof in profiles:
            algo = prof["algorithm"]
            p_ratio = prof["pruning_ratio"]
            cut_layer = prof["cut_layer"]
            batch_bits, round_client_bits, weight_bits = compute_payload_bits(prof, n_bits)
            weight_share_pct = (100.0 * weight_bits / round_client_bits) if round_client_bits > 0 else 0.0

            # Chọn tensor tốc độ kênh theo chế độ băng thông
            if bw_mode == "equal_total" and algo != "SL":
                ch = stats_4
                eff_bw_mhz = bandwidth_mhz / float(num_clients)
            else:
                ch = stats_20
                eff_bw_mhz = bandwidth_mhz

            inv_rate = ch["inv_rate"]
            ergodic_inv_rate = ch["ergodic_inv_rate"]
            max_inv_rate_per_round = ch["max_inv_rate_per_round"]
            sum_inv_rate_per_round = ch["sum_inv_rate_per_round"]

            # 1) Per-batch smashed data
            if batch_bits > 0:
                batch_delay_ms = (batch_bits * inv_rate) * 1e3
                batch_energy_mj = tx_power_w * batch_delay_ms
                batch_delay_med_ms = float(np.median(batch_delay_ms))
                batch_delay_p95_ms = float(np.percentile(batch_delay_ms, 95))
                batch_energy_med_mj = float(np.median(batch_energy_mj))
                batch_energy_p95_mj = float(np.percentile(batch_energy_mj, 95))
                batch_delay_erg_ms = float(np.mean((batch_bits * ergodic_inv_rate) * 1e3))
                batch_energy_erg_mj = float(np.mean(tx_power_w * (batch_bits * ergodic_inv_rate) * 1e3))
            else:
                batch_delay_med_ms = 0.0
                batch_delay_p95_ms = 0.0
                batch_energy_med_mj = 0.0
                batch_energy_p95_mj = 0.0
                batch_delay_erg_ms = 0.0
                batch_energy_erg_mj = 0.0

            # 2) Per-client & cohort round metrics
            client_round_delay_s = round_client_bits * inv_rate
            client_round_energy_mj = tx_power_w * client_round_delay_s * 1e3

            erg_client_round_delay_s = round_client_bits * ergodic_inv_rate
            erg_client_round_energy_mj = tx_power_w * erg_client_round_delay_s * 1e3

            # 3) Global round uplink airtime
            if algo == "SL":
                global_round_delay_s = round_client_bits * sum_inv_rate_per_round
                erg_global_round_delay_s = round_client_bits * np.sum(ergodic_inv_rate, axis=1)
            else:
                global_round_delay_s = round_client_bits * max_inv_rate_per_round
                erg_global_round_delay_s = round_client_bits * np.max(ergodic_inv_rate, axis=1)

            cohort_round_energy_mj = np.sum(client_round_energy_mj, axis=2)
            erg_cohort_round_energy_mj = np.sum(erg_client_round_energy_mj, axis=1)

            total_global_delay_erg_s = float(np.mean(erg_global_round_delay_s) * num_rounds)
            total_cohort_energy_erg_j = float(np.mean(erg_cohort_round_energy_mj) * num_rounds / 1e3)

            rows.append(
                {
                    "BW_Mode": bw_mode,
                    "Client_BW_MHz": round(eff_bw_mhz, 2),
                    "Precision": prec_label,
                    "Algorithm": algo,
                    "Cut_Layer": cut_layer,
                    "Pruning Ratio": p_ratio,
                    "Source": prof.get("source", "csv"),
                    "N_Seeds_CSV": int(prof.get("n_csv", 0)),
                    "Best Test Acc (%)": round(prof["best_acc"], 2) if pd.notna(prof["best_acc"]) else np.nan,
                    "Total Params": int(prof["total_params"]),
                    "Client Params": int(prof["client_params"]),
                    "Smashed_KiB_Sample": round((prof["smashed_bits_per_sample_fp32"] * (n_bits / 32.0)) / (8.0 * 1024.0), 3),
                    "Batch Smashed (KB)": round(batch_bits / (8.0 * 1024.0), 2),
                    "Client Round (MB)": round(round_client_bits / (8.0 * 1024.0 * 1024.0), 3),
                    "Client Weight Share (%)": round(weight_share_pct, 2),
                    "Batch tau_comm Med (ms)": round(batch_delay_med_ms, 2),
                    "Batch tau_comm P95 (ms)": round(batch_delay_p95_ms, 2),
                    "Batch tau_comm Ergodic (ms)": round(batch_delay_erg_ms, 2),
                    "Batch E_comm Med (mJ)": round(batch_energy_med_mj, 2),
                    "Batch E_comm Ergodic (mJ)": round(batch_energy_erg_mj, 2),
                    "Global Round T_comm Med (s)": round(float(np.median(global_round_delay_s)), 3),
                    "Global Round T_comm Ergodic (s)": round(float(np.mean(erg_global_round_delay_s)), 3),
                    "Cohort Round E_comm Med (mJ)": round(float(np.median(cohort_round_energy_mj)), 2),
                    "Cohort Round E_comm Ergodic (mJ)": round(float(np.mean(erg_cohort_round_energy_mj)), 2),
                    f"Total {num_rounds}R T_comm Ergodic (s)": round(total_global_delay_erg_s, 1),
                    f"Total {num_rounds}R E_comm Ergodic (J)": round(total_cohort_energy_erg_j, 2),
                }
            )

    return pd.DataFrame(rows)


def compute_distance_rate_profile(
    distances=(50.0, 100.0, 150.0, 200.0, 250.0, 300.0),
    num_samples=10000,
    bandwidth_hz=20e6,
    num_clients=5,
    tx_power_w=0.1,
    rho0_db=-30.0,
    d0_m=1.0,
    alpha=3.5,
    n0_dbm_per_hz=-174.0,
    seed=1234,
):
    """
    Tính phân bố tốc độ R_{k,t} (Mbps) tại d_k in [50, 300] m cho cả 20 MHz và 4 MHz (= B_k / K)
    trên cùng mẫu pha-đinh Rayleigh (khớp 100% các cột 20 MHz của Table 5 trong draft.tex).
    """
    rng = np.random.default_rng(seed)
    bw_equal_hz = bandwidth_hz / float(num_clients)
    rows = []
    for d in distances:
        h2 = rng.exponential(scale=1.0, size=num_samples)
        r20 = compute_shannon_rate_bps(
            distances_m=float(d),
            rayleigh_power_gain=h2,
            bandwidth_hz=bandwidth_hz,
            tx_power_w=tx_power_w,
            rho0_db=rho0_db,
            d0_m=d0_m,
            alpha=alpha,
            n0_dbm_per_hz=n0_dbm_per_hz,
        ) / 1e6
        r20_los = compute_shannon_rate_bps(
            distances_m=float(d),
            rayleigh_power_gain=1.0,
            bandwidth_hz=bandwidth_hz,
            tx_power_w=tx_power_w,
            rho0_db=rho0_db,
            d0_m=d0_m,
            alpha=alpha,
            n0_dbm_per_hz=n0_dbm_per_hz,
        ) / 1e6

        r4 = compute_shannon_rate_bps(
            distances_m=float(d),
            rayleigh_power_gain=h2,
            bandwidth_hz=bw_equal_hz,
            tx_power_w=tx_power_w,
            rho0_db=rho0_db,
            d0_m=d0_m,
            alpha=alpha,
            n0_dbm_per_hz=n0_dbm_per_hz,
        ) / 1e6
        r4_los = compute_shannon_rate_bps(
            distances_m=float(d),
            rayleigh_power_gain=1.0,
            bandwidth_hz=bw_equal_hz,
            tx_power_w=tx_power_w,
            rho0_db=rho0_db,
            d0_m=d0_m,
            alpha=alpha,
            n0_dbm_per_hz=n0_dbm_per_hz,
        ) / 1e6

        rows.append(
            {
                "Distance_m": d,
                "Rate_h1_Mbps": round(float(r20_los), 2),
                "Rayleigh_Mean_Mbps": round(float(np.mean(r20)), 2),
                "Rayleigh_Std_Mbps": round(float(np.std(r20)), 2),
                "Rayleigh_P5_Mbps": round(float(np.percentile(r20, 5)), 2),
                "Rayleigh_Median_Mbps": round(float(np.percentile(r20, 50)), 2),
                "Rayleigh_P95_Mbps": round(float(np.percentile(r20, 95)), 2),
                "Rate_h1_4MHz_Mbps": round(float(r4_los), 2),
                "Rayleigh_Mean_4MHz_Mbps": round(float(np.mean(r4)), 2),
                "Rayleigh_Std_4MHz_Mbps": round(float(np.std(r4)), 2),
                "Rayleigh_P5_4MHz_Mbps": round(float(np.percentile(r4, 5)), 2),
                "Rayleigh_Median_4MHz_Mbps": round(float(np.percentile(r4, 50)), 2),
                "Rayleigh_P95_4MHz_Mbps": round(float(np.percentile(r4, 95)), 2),
            }
        )
    return pd.DataFrame(rows)


def generate_plots(combined_df, rate_profile_df, output_dir, num_rounds):
    os.makedirs(output_dir, exist_ok=True)

    # 1. Biểu đồ R_{k,t} theo khoảng cách d_k (20 MHz & 4 MHz)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    d = rate_profile_df["Distance_m"]
    ax.plot(d, rate_profile_df["Rayleigh_Mean_Mbps"], "o-", color="#1f77b4", lw=2.2, label=r"Mean Rate $\mathbb{E}[R_{k,t}]$ (20 MHz)")
    ax.plot(d, rate_profile_df["Rayleigh_Median_Mbps"], "s--", color="#2ca02c", lw=1.8, label="Median Rate (20 MHz)")
    ax.fill_between(
        d,
        rate_profile_df["Rayleigh_P5_Mbps"],
        rate_profile_df["Rayleigh_P95_Mbps"],
        color="#1f77b4",
        alpha=0.16,
        label="5th–95th Percentile (20 MHz)",
    )
    if "Rayleigh_Mean_4MHz_Mbps" in rate_profile_df.columns:
        ax.plot(d, rate_profile_df["Rayleigh_Mean_4MHz_Mbps"], "^-.", color="#d62728", lw=2.0, label=r"Mean Rate $\mathbb{E}[R_{k,t}]$ (4 MHz equal-BW)")
    ax.set_title("Achievable Uplink Rate $R_{k,t}$ vs. Client Distance $d_k$", fontsize=12)
    ax.set_xlabel("Client-to-BS Distance $d_k$ (m)", fontsize=11)
    ax.set_ylabel("Uplink Transmission Rate $R_{k,t}$ (Mbps)", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=9.0, loc="upper right")
    plt.tight_layout()
    p1 = os.path.join(output_dir, "wireless_rate_vs_distance.png")
    plt.savefig(p1, dpi=250)
    plt.close()
    print(f"[INFO] Đã xuất biểu đồ R_{{k,t}}: {p1}")

    # Lọc điểm neo cut=4, fixed_per_client cho các biểu đồ gốc
    fixed_df = combined_df[combined_df["BW_Mode"] == "fixed_per_client"]
    cut4_df = fixed_df[fixed_df["Cut_Layer"].isin(["None", "4"])]

    # 2. Biểu đồ Per-Batch Smashed Data (cut=4, fixed_per_client)
    fp16_sfl = cut4_df[(cut4_df["Precision"] == "FP16") & (cut4_df["Algorithm"] == "SFLV2")].sort_values("Pruning Ratio")
    fp32_sfl = cut4_df[(cut4_df["Precision"] == "FP32") & (cut4_df["Algorithm"] == "SFLV2")].sort_values("Pruning Ratio")
    if len(fp16_sfl) >= 2 and len(fp32_sfl) == len(fp16_sfl):
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
        x = np.arange(len(fp16_sfl))
        width = 0.34
        xlabels = [f"p = {p:.1f}" for p in fp16_sfl["Pruning Ratio"]]
        axes[0].bar(x - width / 2, fp16_sfl["Batch tau_comm Ergodic (ms)"], width, label="16-bit Wire Encoding", color="#2ca02c")
        axes[0].bar(x + width / 2, fp32_sfl["Batch tau_comm Ergodic (ms)"], width, label="32-bit Wire Encoding", color="#1f77b4")
        axes[0].set_title(r"Full-Batch Uplink Airtime $\tilde{\tau}_{\mathrm{comm},k}(A_{k,b})$ (cut=4)", fontsize=12.0)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(xlabels, fontsize=11)
        axes[0].set_ylabel("Full-Batch Uplink Airtime (ms)", fontsize=11.5)
        axes[0].grid(True, axis="y", linestyle="--", alpha=0.5)
        axes[0].legend(fontsize=10.0)

        axes[1].bar(x - width / 2, fp16_sfl["Batch E_comm Ergodic (mJ)"], width, label="16-bit Wire Encoding", color="#ff7f0e")
        axes[1].bar(x + width / 2, fp32_sfl["Batch E_comm Ergodic (mJ)"], width, label="32-bit Wire Encoding", color="#d62728")
        axes[1].set_title(r"Radiated RF Energy per Full Batch $\tilde{E}_{\mathrm{RF},k}(A_{k,b})$ (cut=4)", fontsize=12.0)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(xlabels, fontsize=11)
        axes[1].set_ylabel("Radiated RF Energy per Full Batch (mJ)", fontsize=11.5)
        axes[1].grid(True, axis="y", linestyle="--", alpha=0.5)
        axes[1].legend(fontsize=10.0)

        plt.tight_layout()
        p2 = os.path.join(output_dir, "wireless_batch_comm_comparison.png")
        plt.savefig(p2, dpi=250, bbox_inches="tight")
        plt.close()
        print(f"[INFO] Đã xuất biểu đồ per-batch tau_comm & E_comm: {p2}")

    # 3. Biểu đồ so sánh 12 kịch bản cut=4 (fixed_per_client, 16-bit)
    fp16_cut4 = cut4_df[cut4_df["Precision"] == "FP16"]
    pruning_levels = sorted(fp16_cut4["Pruning Ratio"].unique())
    if pruning_levels:
        algos = [a for a in ["FL", "SL", "SFLV1", "SFLV2"] if a in set(fp16_cut4["Algorithm"])]
        colors = {"FL": "#1f77b4", "SL": "#d62728", "SFLV1": "#ff7f0e", "SFLV2": "#2ca02c"}
        x = np.arange(len(pruning_levels))
        w = 0.19
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
        for i, algo in enumerate(algos):
            sub = fp16_cut4[fp16_cut4["Algorithm"] == algo].set_index("Pruning Ratio").reindex(pruning_levels)
            offset = (i - (len(algos) - 1) / 2.0) * w
            axes[0].bar(x + offset, sub["Global Round T_comm Ergodic (s)"], w, label=algo, color=colors[algo])
            axes[1].bar(x + offset, sub["Cohort Round E_comm Ergodic (mJ)"], w, label=algo, color=colors[algo])
        axes[0].set_title(r"Idealized Round Uplink Airtime $\tilde{T}_{\mathrm{comm}}$ (cut=4, 20 MHz/cl)", fontsize=11.5)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([f"p = {p:.1f}" for p in pruning_levels], fontsize=11)
        axes[0].set_ylabel("Idealized Round Uplink Airtime (s)", fontsize=11.5)
        axes[0].grid(True, axis="y", linestyle="--", alpha=0.5)
        axes[0].legend(fontsize=10.0)

        axes[1].set_title(r"Cohort Radiated RF Energy per Round $\tilde{E}_{\mathrm{RF}}$ (cut=4, 16-bit)", fontsize=11.5)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([f"p = {p:.1f}" for p in pruning_levels], fontsize=11)
        axes[1].set_ylabel("Cohort Radiated RF Energy per Round (mJ)", fontsize=11.5)
        axes[1].grid(True, axis="y", linestyle="--", alpha=0.5)
        axes[1].legend(fontsize=10.0)

        plt.tight_layout()
        p3 = os.path.join(output_dir, "wireless_round_comm_comparison.png")
        plt.savefig(p3, dpi=250, bbox_inches="tight")
        plt.close()
        print(f"[INFO] Đã xuất biểu đồ round T_comm & E_comm (cut=4): {p3}")

    # 4. Biểu đồ so sánh theo Cut Layer (cut in {4, 7, 11}) giữa SFLV2 và FL ở cả 2 chế độ BW
    fp16_all = combined_df[combined_df["Precision"] == "FP16"]
    cuts_avail = [c for c in ["4", "7", "11"] if c in set(fp16_all["Cut_Layer"])]
    if len(cuts_avail) >= 2:
        total_e_col = f"Total {num_rounds}R E_comm Ergodic (J)"
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
        x = np.arange(len(cuts_avail))
        for p_val, color, marker in [(0.0, "#1f77b4", "o"), (0.5, "#2ca02c", "s")]:
            sub_f = fp16_all[
                (fp16_all["BW_Mode"] == "fixed_per_client")
                & (fp16_all["Algorithm"] == "SFLV2")
                & (np.isclose(fp16_all["Pruning Ratio"], p_val))
            ].set_index("Cut_Layer").reindex(cuts_avail)
            if not sub_f["Client Round (MB)"].isna().all():
                axes[0].plot(x, sub_f["Client Round (MB)"], marker=marker, color=color, lw=2.2, label=f"SFLV2 (p={p_val:.1f})")
                axes[1].plot(x, sub_f[total_e_col], marker=marker, color=color, lw=2.2, label=f"SFLV2 20 MHz/cl (p={p_val:.1f})")

            sub_eq = fp16_all[
                (fp16_all["BW_Mode"] == "equal_total")
                & (fp16_all["Algorithm"] == "SFLV2")
                & (np.isclose(fp16_all["Pruning Ratio"], p_val))
            ].set_index("Cut_Layer").reindex(cuts_avail)
            if not sub_eq[total_e_col].isna().all():
                axes[1].plot(x, sub_eq[total_e_col], marker=marker, linestyle="--", color=color, lw=2.0, label=f"SFLV2 4 MHz/cl (p={p_val:.1f})")

            fl_f = fp16_all[
                (fp16_all["BW_Mode"] == "fixed_per_client")
                & (fp16_all["Algorithm"] == "FL")
                & (np.isclose(fp16_all["Pruning Ratio"], p_val))
            ]
            if not fl_f.empty:
                axes[0].axhline(fl_f["Client Round (MB)"].iloc[0], color=color, linestyle=":", lw=1.6, label=f"FL ref (p={p_val:.1f})")
                axes[1].axhline(fl_f[total_e_col].iloc[0], color=color, linestyle=":", lw=1.6, label=f"FL 20 MHz/cl (p={p_val:.1f})")

        axes[0].set_title("Per-Client Round Uplink Payload vs. Cut Layer (16-bit)", fontsize=11.5)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([f"cut={c}" for c in cuts_avail], fontsize=10.5)
        axes[0].set_ylabel("Round Uplink Payload (MiB)", fontsize=11)
        axes[0].grid(True, linestyle="--", alpha=0.5)
        axes[0].legend(fontsize=8.5, ncol=2)

        axes[1].set_title(f"{num_rounds}-Round Cohort RF Energy vs. Cut Layer (16-bit)", fontsize=11.5)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([f"cut={c}" for c in cuts_avail], fontsize=10.5)
        axes[1].set_ylabel(f"{num_rounds}-Round Cohort RF Energy (J)", fontsize=11)
        axes[1].grid(True, linestyle="--", alpha=0.5)
        axes[1].legend(fontsize=8.0, ncol=2)

        plt.tight_layout()
        p4 = os.path.join(output_dir, "wireless_cut_layer_comparison.png")
        plt.savefig(p4, dpi=250, bbox_inches="tight")
        plt.close()
        print(f"[INFO] Đã xuất biểu đồ cut-layer wireless: {p4}")


def export_latex_snippet(combined_df, rate_profile_df, output_dir, num_rounds):
    """
    Xuất sẵn các đoạn mã LaTeX Springer LNCS cho:
      1) Table 5 (bổ sung cột 4 MHz)
      2) Table 6 (điểm neo cut=4, 20 MHz/client)
      3) Table 7 (phần wireless cho FL & SFLV2 qua cut in {4, 7, 11}, cả 20 MHz/cl và 4 MHz/cl)
    """
    total_e_col = f"Total {num_rounds}R E_comm Ergodic (J)"
    lines = ["% Auto-generated by evaluate_wireless_metrics.py"]

    # 1. Table 5 (20 MHz + 4 MHz)
    lines.append("\n% --- TABLE 5 SUPPLEMENT (20 MHz vs. 4 MHz Mean Rate) ---")
    for _, r in rate_profile_df.iterrows():
        lines.append(
            f"{r['Distance_m']:.1f} & {r['Rate_h1_Mbps']:.2f} & {r['Rayleigh_Mean_Mbps']:.2f} & "
            f"{r['Rayleigh_Std_Mbps']:.2f} & {r['Rayleigh_P5_Mbps']:.2f} & {r['Rayleigh_Median_Mbps']:.2f} & "
            f"{r['Rayleigh_P95_Mbps']:.2f} & {r['Rayleigh_Mean_4MHz_Mbps']:.2f} \\\\"
        )

    # 2. Table 6 anchor (cut=4, fixed_per_client, FP16)
    lines.append("\n% --- TABLE 6 ANCHOR (cut=4, fixed_per_client 20 MHz/client, 16-bit) ---")
    t6 = combined_df[
        (combined_df["BW_Mode"] == "fixed_per_client")
        & (combined_df["Precision"] == "FP16")
        & (combined_df["Cut_Layer"].isin(["None", "4"]))
    ]
    for _, row in t6.iterrows():
        b_tau = f"{row['Batch tau_comm Ergodic (ms)']:.2f}" if row["Batch tau_comm Ergodic (ms)"] > 0 else "N/A"
        b_e = f"{row['Batch E_comm Ergodic (mJ)']:.2f}" if row["Batch E_comm Ergodic (mJ)"] > 0 else "N/A"
        lines.append(
            f"{row['Algorithm']} & {row['Pruning Ratio']:.1f} & {b_tau} & {b_e} & "
            f"{row['Client Round (MB)']:.3f} & {row['Global Round T_comm Ergodic (s)']:.3f} & "
            f"{row['Cohort Round E_comm Ergodic (mJ)']:.2f} & {row[total_e_col]:.2f} \\\\"
        )

    # 3. Table 7 wireless rows (FL & SFLV2 across cut in {4, 7, 11}, p in {0.0, 0.5}, both BW modes)
    lines.append("\n% --- TABLE 7 WIRELESS SUMMARY (FL & SFLV2 @ cut=4,7,11; p=0.0,0.5; 20 MHz/cl vs 4 MHz/cl) ---")
    fp16 = combined_df[combined_df["Precision"] == "FP16"]
    for algo, cut in [("FL", "None"), ("SFLV2", "4"), ("SFLV2", "7"), ("SFLV2", "11")]:
        for p_val in (0.0, 0.5):
            r_fix = fp16[
                (fp16["BW_Mode"] == "fixed_per_client")
                & (fp16["Algorithm"] == algo)
                & (fp16["Cut_Layer"] == cut)
                & (np.isclose(fp16["Pruning Ratio"], p_val))
            ]
            r_eq = fp16[
                (fp16["BW_Mode"] == "equal_total")
                & (fp16["Algorithm"] == algo)
                & (fp16["Cut_Layer"] == cut)
                & (np.isclose(fp16["Pruning Ratio"], p_val))
            ]
            if r_fix.empty and r_eq.empty:
                continue
            rf = r_fix.iloc[0] if not r_fix.empty else None
            re = r_eq.iloc[0] if not r_eq.empty else None
            payload_str = f"{rf['Client Round (MB)']:.3f}" if rf is not None else f"{re['Client Round (MB)']:.3f}"
            wshare_str = f"{rf['Client Weight Share (%)']:.2f}\\%" if rf is not None else f"{re['Client Weight Share (%)']:.2f}\\%"
            t20 = f"{rf['Global Round T_comm Ergodic (s)']:.3f}" if rf is not None else "--"
            e20 = f"{rf[total_e_col]:.2f}" if rf is not None else "--"
            t4 = f"{re['Global Round T_comm Ergodic (s)']:.3f}" if re is not None else "--"
            e4 = f"{re[total_e_col]:.2f}" if re is not None else "--"
            lines.append(
                f"{algo} (cut={cut}) & {p_val:.1f} & {payload_str} & {wshare_str} & {t20} & {e20} & {t4} & {e4} \\\\"
            )

    tex_path = os.path.join(output_dir, "wireless_latex_tables.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[INFO] Đã xuất mã bảng LaTeX tại: {tex_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Đánh giá hậu kỳ các chỉ số vô tuyến R_{k,t}, T_comm, E_RF (fixed 20 MHz/client & equal_total 4 vs 20 MHz)"
    )
    parser.add_argument("--results_dir", type=str, default="results", help="Thư mục gốc chứa CSV kết quả (quét cả thư mục con)")
    parser.add_argument("--output_dir", type=str, default=os.path.join("results", "wireless"), help="Thư mục xuất bảng và biểu đồ vô tuyến (mặc định: results/wireless)")
    parser.add_argument("--bw_mode", type=str, default="both", choices=["fixed_per_client", "equal_total", "both"], help="Chế độ băng thông: fixed_per_client (20 MHz/cl), equal_total (4 MHz FL/SFL vs 20 MHz SL), hoặc both")
    parser.add_argument("--mc_trials", type=int, default=1000, help="Số lần mô phỏng Monte Carlo hình học mạng (mặc định: 1000)")
    parser.add_argument("--num_rounds", type=int, default=200, help="Số vòng toàn cục đánh giá (mặc định: 200)")
    parser.add_argument("--num_clients", type=int, default=5, help="Số lượng client K (mặc định: 5)")
    parser.add_argument("--n_train_per_client", type=int, default=1602, help="Số mẫu train mỗi client (HAM10000: 1602)")
    parser.add_argument("--batch_size", type=int, default=128, help="Kích thước mini-batch B (mặc định: 128)")
    parser.add_argument("--bandwidth_mhz", type=float, default=20.0, help="Băng thông B_k cơ sở tính bằng MHz (mặc định: 20; equal_total sẽ chia B_k/K cho FL & SFL)")
    parser.add_argument("--tx_power_mw", type=float, default=100.0, help="Công suất phát P_k tính bằng mW (mặc định: 100)")
    parser.add_argument("--d_min", type=float, default=50.0, help="Khoảng cách tối thiểu tới BS (m)")
    parser.add_argument("--d_max", type=float, default=300.0, help="Khoảng cách tối đa tới BS (m)")
    parser.add_argument("--alpha", type=float, default=3.5, help="Hệ số suy hao đường truyền alpha (mặc định: 3.5)")
    parser.add_argument("--seed", type=int, default=1234, help="Random seed cố định (mặc định: 1234 để khớp Table 6)")
    parser.add_argument("--include_analytical_cuts", action="store_true", help="Bổ sung profile kiến trúc cut=4,7,11 (p=0.0,0.5) trực tiếp từ MobileNetV2 nếu chưa có CSV")
    parser.add_argument("--no_plots", action="store_true", help="Không xuất file ảnh PNG")
    parser.add_argument(
        "--smoke_test",
        action="store_true",
        help="Chạy kiểm thử nhanh (10 Monte Carlo trials, 10 rounds, không ghi file đầu ra)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.smoke_test:
        print("[SMOKE TEST] Kích hoạt chế độ kiểm thử nhanh (mc_trials=10, num_rounds=10, không ghi file)...")
        args.mc_trials = 10
        args.num_rounds = 10
        args.no_plots = True

    profiles = load_experiment_profiles(
        results_dir=args.results_dir,
        n_train_per_client=args.n_train_per_client,
        batch_size=args.batch_size,
        include_analytical_cuts=args.include_analytical_cuts,
        seed=args.seed,
    )
    print(f"[INFO] Đã nạp {len(profiles)} cấu hình (algo, cut_layer, p) từ '{args.results_dir}/'.")

    bw_hz = args.bandwidth_mhz * 1e6
    tx_w = args.tx_power_mw * 1e-3

    rates_fixed_bps, rates_equal_conc_bps, _ = simulate_wireless_channel(
        num_clients=args.num_clients,
        num_rounds=args.num_rounds,
        mc_trials=args.mc_trials,
        d_min=args.d_min,
        d_max=args.d_max,
        bandwidth_hz=bw_hz,
        tx_power_w=tx_w,
        alpha=args.alpha,
        seed=args.seed,
    )

    r20_mbps = rates_fixed_bps / 1e6
    r4_mbps = rates_equal_conc_bps / 1e6
    print("\n" + "=" * 92)
    print(" THỐNG KÊ TỐC ĐỘ KÊNH UPLINK R_{k,t} (SHANNON + RAYLEIGH FADING)")
    print("=" * 92)
    print(
        f" [20 MHz/cl] Mean: {np.mean(r20_mbps):.2f} Mbps | Std: {np.std(r20_mbps):.2f} | "
        f"P5: {np.percentile(r20_mbps, 5):.2f} | Median: {np.percentile(r20_mbps, 50):.2f} | P95: {np.percentile(r20_mbps, 95):.2f}"
    )
    print(
        f" [ 4 MHz/cl] Mean: {np.mean(r4_mbps):.2f} Mbps | Std: {np.std(r4_mbps):.2f} | "
        f"P5: {np.percentile(r4_mbps, 5):.2f} | Median: {np.percentile(r4_mbps, 50):.2f} | P95: {np.percentile(r4_mbps, 95):.2f}"
    )

    rate_profile_df = compute_distance_rate_profile(
        num_samples=200 if args.smoke_test else 10000,
        bandwidth_hz=bw_hz,
        num_clients=args.num_clients,
        tx_power_w=tx_w,
        alpha=args.alpha,
        seed=args.seed,
    )
    print("\n--- Phân bố R_{k,t} theo khoảng cách d_k (20 MHz vs. 4 MHz) ---")
    print(rate_profile_df[["Distance_m", "Rate_h1_Mbps", "Rayleigh_Mean_Mbps", "Rayleigh_P5_Mbps", "Rayleigh_Median_Mbps", "Rayleigh_P95_Mbps", "Rayleigh_Mean_4MHz_Mbps"]].to_string(index=False))

    modes = ["fixed_per_client", "equal_total"] if args.bw_mode == "both" else [args.bw_mode]
    mode_dfs = {}
    for mode in modes:
        df_m = evaluate_all_scenarios(
            profiles=profiles,
            rates_fixed_bps=rates_fixed_bps,
            rates_equal_conc_bps=rates_equal_conc_bps,
            bw_mode=mode,
            bandwidth_mhz=args.bandwidth_mhz,
            num_clients=args.num_clients,
            tx_power_w=tx_w,
            precisions=(16, 32),
        )
        mode_dfs[mode] = df_m
        print("\n" + "=" * 92)
        print(f" BẢNG TỔNG HỢP WIRELESS [{mode}] ({args.mc_trials} MC trials x {args.num_rounds} rounds, 16-bit)")
        print("=" * 92)
        cols_show = [
            "Algorithm", "Cut_Layer", "Pruning Ratio", "Client_BW_MHz",
            "Client Round (MB)", "Client Weight Share (%)",
            "Batch tau_comm Ergodic (ms)", "Global Round T_comm Ergodic (s)",
            "Cohort Round E_comm Ergodic (mJ)", f"Total {args.num_rounds}R E_comm Ergodic (J)",
        ]
        print(df_m[df_m["Precision"] == "FP16"][cols_show].to_string(index=False))

    combined_df = pd.concat(list(mode_dfs.values()), ignore_index=True)

    if not args.smoke_test:
        os.makedirs(args.output_dir, exist_ok=True)
        rate_out = os.path.join(args.output_dir, "wireless_channel_rate_profile.csv")
        rate_profile_df.to_csv(rate_out, index=False)

        comb_csv = os.path.join(args.output_dir, "wireless_metrics_combined.csv")
        combined_df.to_csv(comb_csv, index=False)
        try:
            combined_df.to_excel(os.path.join(args.output_dir, "wireless_metrics_combined.xlsx"), index=False)
        except Exception:
            pass

        if "fixed_per_client" in mode_dfs:
            f_csv = os.path.join(args.output_dir, "wireless_metrics_fixed_20mhz.csv")
            mode_dfs["fixed_per_client"].to_csv(f_csv, index=False)
            try:
                mode_dfs["fixed_per_client"].to_excel(os.path.join(args.output_dir, "wireless_metrics_fixed_20mhz.xlsx"), index=False)
            except Exception:
                pass

        if "equal_total" in mode_dfs:
            e_csv = os.path.join(args.output_dir, "wireless_metrics_equal_total.csv")
            mode_dfs["equal_total"].to_csv(e_csv, index=False)
            try:
                mode_dfs["equal_total"].to_excel(os.path.join(args.output_dir, "wireless_metrics_equal_total.xlsx"), index=False)
            except Exception:
                pass

        print(f"\n[INFO] Đã lưu kết quả vô tuyến tại thư mục: {args.output_dir}")
        export_latex_snippet(combined_df, rate_profile_df, args.output_dir, args.num_rounds)
        if not args.no_plots:
            generate_plots(combined_df, rate_profile_df, args.output_dir, args.num_rounds)
    else:
        print("\n[SMOKE TEST] Hoàn tất kiểm thử thành công! Không ghi file đầu ra ở chế độ smoke_test.")


if __name__ == "__main__":
    main()
