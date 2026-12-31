# ==============================================================================
# utils.py
# Các hàm tiện ích dùng chung cho SFLV1 và SFLV2:
# - Cố định Random Seed (SEED = 1234)
# - Thuật toán FedAvg
# - Tính độ chính xác (calculate_accuracy)
# - In thông tin cắt tỉa và xuất kết quả huấn luyện ra CSV / Excel
# ==============================================================================

import os
import copy
import json
import random
import numpy as np
import pandas as pd
import torch


def set_seed(seed=1234):
    """
    Cố định toàn bộ hạt giống ngẫu nhiên đồng nhất cho Python, NumPy, PyTorch và CUDA.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def FedAvg(w):
    """
    Thuật toán Federated Averaging (FedAvg):
    Cộng trung bình trọng số của các mô hình trong danh sách `w`.
    """
    w_avg = copy.deepcopy(w[0])
    for k in w_avg.keys():
        for i in range(1, len(w)):
            w_avg[k] += w[i][k]
        w_avg[k] = torch.div(w_avg[k], float(len(w)))
    return w_avg


def calculate_accuracy(fx, y):
    """
    Tính độ chính xác phân loại Top-1 (%) trên một mini-batch.
    """
    preds = fx.max(1, keepdim=True)[1]
    correct = preds.eq(y.view_as(preds)).sum()
    acc = 100.0 * correct.float() / preds.shape[0]
    return acc


def print_pruning_summary(algorithm_name, stats, batch_size=256):
    """
    In bảng tóm tắt thông số mô hình trước và sau khi áp dụng Torch-Pruning.
    """
    smashed_batch_mb = (stats["smashed_kb_per_sample"] * batch_size) / 1024.0
    cut_desc = (
        f"features[:{stats['cut_layer']}]"
        if isinstance(stats.get("cut_layer"), int) and stats["cut_layer"] > 0
        else "None (Full Model)"
    )
    print("=" * 78)
    print(f" CẤU HÌNH MÔ HÌNH: {algorithm_name} | MobileNetV2 + Torch-Pruning")
    print("=" * 78)
    print(f" - Tỉ lệ cắt tỉa kênh (pruning_ratio) : {stats['pruning_ratio']*100:.1f}%")
    print(f" - Vị trí cắt mạng (cut_layer)        : {cut_desc}")
    print(f" - Tổng tham số (Trước -> Sau tỉa)    : {stats['base_params']:,} -> {stats['pruned_params']:,} "
          f"(-{stats['params_reduction_pct']}%)")
    print(f" - Tổng phép tính MACs (Trước -> Sau) : {stats['base_macs']:,} -> {stats['pruned_macs']:,} "
          f"(-{stats['macs_reduction_pct']}%)")
    print(f" - Tham số phía Client (W_C)          : {stats['client_params']:,} "
          f"(beta = {stats['client_param_fraction_beta']*100:.2f}% toàn mạng)")
    if "client_macs" in stats:
        print(f" - MACs phía Client (forward)         : {stats['client_macs']:,} "
              f"(beta_MAC = {stats.get('client_mac_fraction_beta', 0.0)*100:.2f}%)")
    print(f" - Tham số phía Server (W_S)          : {stats['server_params']:,}")
    print(f" - Kích thước Smashed Data (1 mẫu)    : {stats['smashed_data_shape']} "
          f"({stats['smashed_kb_per_sample']:.2f} KB)")
    print(f" - Dung lượng Smashed Data (batch={batch_size}): {smashed_batch_mb:.2f} MB / lượt truyền")
    print("=" * 78)


def get_experiment_base_filename(algorithm_name, pruning_stats, seed=None, include_seed=False):
    """
    Tạo tên file chuẩn cho log và checkpoint dựa trên thuật toán, tỉ lệ tỉa và cut_layer.
    Giữ nguyên quy ước cũ khi `include_seed=False` để tương thích ngược 100% với 12 run nền.
    """
    ratio_str = f"prune_{int(round(float(pruning_stats['pruning_ratio']) * 100))}"
    cut_val = pruning_stats.get("cut_layer")
    cut_str = f"_cut{cut_val}" if isinstance(cut_val, int) and cut_val > 0 else ""
    seed_str = f"_seed{int(seed)}" if (include_seed and seed is not None) else ""
    return f"{algorithm_name}_MobileNetV2_{ratio_str}{cut_str}{seed_str}"


def get_checkpoint_paths(
    algorithm_name,
    pruning_stats,
    output_dir="results",
    checkpoint_dir=None,
    seed=1234,
    include_seed=False,
):
    """
    Trả về đường dẫn chuẩn hóa cho `last.pt` và `best.pt` nằm bên trong
    `<output_dir>/checkpoints/<run_id>/` (hoặc `<checkpoint_dir>/<run_id>/` nếu được chỉ định).
    """
    base_filename = get_experiment_base_filename(
        algorithm_name, pruning_stats, seed=seed, include_seed=include_seed
    )
    run_id = base_filename if (f"_seed{int(seed)}" in base_filename) else f"{base_filename}_seed{int(seed)}"
    ckpt_root = checkpoint_dir if checkpoint_dir else os.path.join(output_dir, "checkpoints")
    run_ckpt_dir = os.path.join(ckpt_root, run_id)
    last_path = os.path.join(run_ckpt_dir, "last.pt")
    best_path = os.path.join(run_ckpt_dir, "best.pt")
    legacy_path = os.path.join(ckpt_root, f"{base_filename}_latest.pt")
    return {"dir": run_ckpt_dir, "last": last_path, "best": best_path, "legacy": legacy_path}


def get_checkpoint_path(algorithm_name, pruning_stats, checkpoint_dir="checkpoints", seed=1234):
    """
    Hàm tương thích ngược trả về đường dẫn checkpoint `last.pt`.
    """
    return get_checkpoint_paths(
        algorithm_name,
        pruning_stats,
        checkpoint_dir=checkpoint_dir,
        seed=seed,
    )["last"]


def _capture_rng_state():
    """
    Thu thập trạng thái RNG của Python, NumPy, PyTorch CPU và CUDA để resume chính xác.
    """
    rng_state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    return rng_state


def _restore_rng_state(rng_state):
    """
    Khôi phục trạng thái RNG từ checkpoint (đảm bảo tensor RNG nằm trên CPU đúng chuẩn PyTorch).
    """
    if not rng_state:
        return
    if "python" in rng_state and rng_state["python"] is not None:
        random.setstate(rng_state["python"])
    if "numpy" in rng_state and rng_state["numpy"] is not None:
        np.random.set_state(rng_state["numpy"])
    if "torch" in rng_state and rng_state["torch"] is not None:
        torch_rng = rng_state["torch"]
        if isinstance(torch_rng, torch.Tensor):
            torch_rng = torch_rng.cpu()
        torch.set_rng_state(torch_rng)
    if torch.cuda.is_available() and rng_state.get("cuda") is not None:
        cuda_rngs = [t.cpu() if isinstance(t, torch.Tensor) else t for t in rng_state["cuda"]]
        try:
            torch.cuda.set_rng_state_all(cuda_rngs)
        except Exception:
            pass


def save_checkpoint(
    ckpt_path,
    epoch,
    algorithm_name,
    pruning_stats,
    model_state,
    history,
    optimizer_state=None,
    seed=1234,
    reset_server_adam=False,
    best_acc=-1.0,
    best_round=-1,
    peak_vram_mib=0.0,
    args_dict=None,
):
    """
    Lưu checkpoint theo cơ chế atomic write (.tmp -> os.replace) để tránh hỏng file
    khi bị ngắt điện/tắt máy giữa chừng. Chứa đầy đủ trạng thái model, optimizer, RNG và metadata.
    """
    os.makedirs(os.path.dirname(os.path.abspath(ckpt_path)), exist_ok=True)
    payload = {
        "round": int(epoch),
        "epoch": int(epoch),
        "algorithm": algorithm_name,
        "pruning_ratio": float(pruning_stats["pruning_ratio"]),
        "cut_layer": pruning_stats["cut_layer"],
        "seed": int(seed),
        "reset_server_adam": bool(reset_server_adam),
        "best_acc": float(best_acc),
        "best_round": int(best_round),
        "peak_vram_mib": float(peak_vram_mib),
        "model_state": model_state,
        "optimizer_state": optimizer_state,
        "history": history,
        "rng_state": _capture_rng_state(),
        "args": dict(args_dict) if args_dict is not None else {},
        "pruning_stats": dict(pruning_stats),
    }
    tmp_path = f"{ckpt_path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, ckpt_path)


def load_checkpoint(
    ckpt_path,
    device,
    algorithm_name,
    pruning_stats,
    seed=None,
    reset_server_adam=None,
    legacy_ckpt_path=None,
):
    """
    Nạp checkpoint gần nhất và kiểm tra khớp cấu hình (algorithm, pruning_ratio, cut_layer,
    seed, reset_server_adam), đồng thời khôi phục trạng thái RNG đầy đủ.
    """
    resolved_path = ckpt_path
    if not os.path.exists(resolved_path):
        if legacy_ckpt_path and os.path.exists(legacy_ckpt_path):
            resolved_path = legacy_ckpt_path
        else:
            return None

    try:
        ckpt = torch.load(resolved_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(resolved_path, map_location=device)

    if ckpt.get("algorithm") != algorithm_name:
        raise ValueError(
            f"Checkpoint không khớp thuật toán: file lưu '{ckpt.get('algorithm')}', "
            f"nhưng đang chạy '{algorithm_name}'."
        )
    if abs(float(ckpt.get("pruning_ratio", -1)) - float(pruning_stats["pruning_ratio"])) > 1e-6:
        raise ValueError(
            f"Checkpoint không khớp pruning_ratio: file lưu {ckpt.get('pruning_ratio')}, "
            f"nhưng đang chạy {pruning_stats['pruning_ratio']}."
        )
    if str(ckpt.get("cut_layer")) != str(pruning_stats["cut_layer"]):
        raise ValueError(
            f"Checkpoint không khớp cut_layer: file lưu {ckpt.get('cut_layer')}, "
            f"nhưng đang chạy {pruning_stats['cut_layer']}."
        )
    if seed is not None and "seed" in ckpt and int(ckpt["seed"]) != int(seed):
        raise ValueError(
            f"Checkpoint không khớp seed: file lưu {ckpt.get('seed')}, nhưng đang chạy {seed}."
        )
    if (
        reset_server_adam is not None
        and "reset_server_adam" in ckpt
        and bool(ckpt["reset_server_adam"]) != bool(reset_server_adam)
    ):
        raise ValueError(
            f"Checkpoint không khớp reset_server_adam: file lưu {ckpt.get('reset_server_adam')}, "
            f"nhưng đang chạy {reset_server_adam}."
        )

    _restore_rng_state(ckpt.get("rng_state"))
    return ckpt


def save_predictions_npz(output_dir, base_filename, tag, y_true, y_pred, round_idx, acc_ba):
    """
    Lưu mảng dự đoán (y_true, y_pred) dạng nén (.npz) theo cơ chế atomic write
    để phục vụ tính macro-F1 / Balanced Accuracy / Confusion Matrix về sau mà không tốn bộ nhớ.
    """
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{base_filename}_preds_{tag}.npz")
    tmp_path = os.path.join(output_dir, f"{base_filename}_preds_{tag}.tmp.npz")
    np.savez_compressed(
        tmp_path,
        y_true=np.asarray(y_true, dtype=np.int16),
        y_pred=np.asarray(y_pred, dtype=np.int16),
        round=np.int32(round_idx),
        acc_ba=np.float64(acc_ba),
    )
    os.replace(tmp_path, out_path)
    return out_path


def save_training_logs(
    algorithm_name,
    pruning_stats,
    loss_train,
    acc_train,
    loss_test,
    acc_test,
    epoch_times,
    output_dir="results",
    peak_vram_mb=None,
    seed=1234,
    include_seed=False,
    reset_server_adam=False,
    args_dict=None,
    write_excel=True,
    verbose=True,
):
    """
    Lưu kết quả huấn luyện qua các vòng lặp ra file CSV, Excel (.xlsx) và metadata JSON
    theo cơ chế atomic write (không trùng dòng khi --resume).
    Giữ nguyên toàn bộ cột cũ để tương thích ngược 100%.
    """
    os.makedirs(output_dir, exist_ok=True)
    base_filename = get_experiment_base_filename(
        algorithm_name, pruning_stats, seed=seed, include_seed=include_seed
    )

    n_rounds = len(loss_train)
    peak_vram_val = round(float(peak_vram_mb), 2) if peak_vram_mb is not None else None

    log_dict = {
        "epoch": list(range(1, n_rounds + 1)),
        "train_loss": list(loss_train),
        "train_acc": list(acc_train),
        "test_loss": list(loss_test),
        "test_acc": list(acc_test),
        "epoch_time_sec": list(epoch_times),
        "algorithm": algorithm_name,
        "seed": int(seed),
        "reset_server_adam": bool(reset_server_adam),
        "pruning_ratio": float(pruning_stats["pruning_ratio"]),
        "cut_layer": pruning_stats["cut_layer"],
        "client_params": int(pruning_stats["client_params"]),
        "server_params": int(pruning_stats["server_params"]),
        "total_pruned_params": int(pruning_stats["pruned_params"]),
        "total_pruned_macs": int(pruning_stats["pruned_macs"]),
        "client_macs": int(pruning_stats.get("client_macs", 0)),
        "server_macs": int(pruning_stats.get("server_macs", 0)),
        "C_cut": int(pruning_stats.get("C_cut", 0)),
        "H_cut": int(pruning_stats.get("H_cut", 0)),
        "W_cut": int(pruning_stats.get("W_cut", 0)),
        "smashed_kb_per_sample": float(pruning_stats["smashed_kb_per_sample"]),
    }
    if peak_vram_val is not None:
        log_dict["peak_vram_mib"] = peak_vram_val
        log_dict["peak_vram_mb"] = peak_vram_val

    df = pd.DataFrame(log_dict)

    csv_path = os.path.join(output_dir, f"{base_filename}.csv")
    csv_tmp = f"{csv_path}.tmp"
    df.to_csv(csv_tmp, index=False)
    os.replace(csv_tmp, csv_path)
    if verbose:
        print(f"[INFO] Đã lưu log CSV tại: {csv_path}")

    if write_excel:
        try:
            xlsx_path = os.path.join(output_dir, f"{base_filename}.xlsx")
            xlsx_tmp = os.path.join(output_dir, f"{base_filename}.tmp.xlsx")
            df.to_excel(xlsx_tmp, index=False)
            os.replace(xlsx_tmp, xlsx_path)
            if verbose:
                print(f"[INFO] Đã lưu log Excel tại: {xlsx_path}")
        except Exception:
            pass

    # Lưu metadata JSON đầy đủ cho audit và truy xuất hậu kiểm
    best_acc = float(max(acc_test)) if acc_test else 0.0
    best_round = int(int(np.argmax(acc_test)) + 1) if acc_test else 0
    final_acc = float(acc_test[-1]) if acc_test else 0.0
    final_loss = float(loss_test[-1]) if loss_test else 0.0
    mean_time = float(np.mean(epoch_times)) if epoch_times else 0.0

    meta = {
        "algorithm": algorithm_name,
        "seed": int(seed),
        "pruning_ratio": float(pruning_stats["pruning_ratio"]),
        "cut_layer": pruning_stats["cut_layer"],
        "reset_server_adam": bool(reset_server_adam),
        "total_params": int(pruning_stats["pruned_params"]),
        "base_params": int(pruning_stats["base_params"]),
        "client_params": int(pruning_stats["client_params"]),
        "server_params": int(pruning_stats["server_params"]),
        "client_param_fraction_beta": float(pruning_stats.get("client_param_fraction_beta", 0.0)),
        "total_macs": int(pruning_stats["pruned_macs"]),
        "base_macs": int(pruning_stats["base_macs"]),
        "client_macs": int(pruning_stats.get("client_macs", 0)),
        "server_macs": int(pruning_stats.get("server_macs", 0)),
        "client_mac_fraction_beta": float(pruning_stats.get("client_mac_fraction_beta", 0.0)),
        "C_cut": int(pruning_stats.get("C_cut", 0)),
        "H_cut": int(pruning_stats.get("H_cut", 0)),
        "W_cut": int(pruning_stats.get("W_cut", 0)),
        "smashed_kb_per_sample": float(pruning_stats["smashed_kb_per_sample"]),
        "completed_rounds": int(n_rounds),
        "best_acc_ba": round(best_acc, 6),
        "best_round": best_round,
        "final_acc_ba": round(final_acc, 6),
        "final_loss_ba": round(final_loss, 6),
        "mean_round_time_sec": round(mean_time, 3),
        "peak_vram_mib": peak_vram_val,
        "args": dict(args_dict) if args_dict is not None else {},
    }
    meta_path = os.path.join(output_dir, f"{base_filename}_meta.json")
    meta_tmp = f"{meta_path}.tmp"
    with open(meta_tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    os.replace(meta_tmp, meta_path)

    return csv_path