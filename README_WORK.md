# HƯỚNG DẪN THỰC NGHIỆM 85 RUN (5 SEEDS: `42, 100, 1234, 2024, 2025`) & ĐÁNH GIÁ KHÔNG DÂY

**Đề tài:** *Lightweight SplitFed Learning for Wireless Edge Networks: An Empirical Study* (MobileNetV2 + DepGraph Structural Channel Pruning trên HAM10000, bản thảo Springer LNCS `latex/draft.tex`).
**Kế hoạch nguồn chuẩn (SSOT):** [md/plan_update_39run.md](md/plan_update_39run.md) *(mở rộng thêm 2 seed `100` và `2025` để đủ bộ 5 seeds)*

> **Quy tắc bắt buộc khi huấn luyện (khớp 100% bài báo & 12 run nền):**
> - **KHÔNG truyền `--pretrained`** (toàn bộ 85 runs huấn luyện từ đầu `weights=None`).
> - Trên GPU Laptop 4 GB VRAM (RTX 500 Ada), **luôn bật `--amp`** (FP16 forward autocast, không OOM).
> - Luôn dùng **`--preload_ram --num_workers 0`** trên Windows để nạp toàn bộ 10,015 ảnh `64×64` RGB lên RAM (~117 MiB, đồng bộ hoàn toàn Mean Round Time & Peak VRAM giữa các seed).

---

## 1. CHUẨN BỊ MÔI TRƯỜNG (WINDOWS 10 POWERSHELL + `.venv`)

### 1.1. Cấu trúc dữ liệu HAM10000 (`data/`)
```text
Pruning_SFL/
├── data/
│   ├── HAM10000_metadata.csv
│   ├── HAM10000_images_part_1/    (*.jpg)
│   └── HAM10000_images_part_2/    (*.jpg)
```

### 1.2. Kích hoạt môi trường Python `.venv`
Mở PowerShell tại `d:\NCKH\project\Pruning_SFL`:
```powershell
Set-Location "d:\NCKH\project\Pruning_SFL"

# Cách 1: Kích hoạt .venv (nếu bị chặn ExecutionPolicy, dùng Cách 2)
..\.venv\Scripts\Activate.ps1

# Cách 2: Gán biến trỏ thẳng python.exe (luôn chạy được, không cần đổi ExecutionPolicy)
$PY = "..\.venv\Scripts\python.exe"
& $PY -c "import torch, torchvision; print('PyTorch:', torch.__version__, 'TV:', torchvision.__version__, 'CUDA:', torch.cuda.is_available())"
```
*(Các lệnh bên dưới dùng `python`; nếu bạn chọn Cách 2 thì thay `python` bằng `& $PY`.)*

---

## 2. CẤU TRÚC THƯ MỤC `results/` CHỐNG GHI ĐÈ (85 RUNS / 5 SEEDS + WIRELESS)

Toàn bộ **12 file CSV/XLSX nền** (`seed=1234`, `cut=4`, `p ∈ {0.0, 0.3, 0.5}`) tại gốc `results/` và **39 runs mở rộng đầu** (`seed ∈ {42, 1234, 2024}`) được giữ nguyên 100%. Khi thêm 2 seed **`100`** và **`2025`** (34 runs mới), tổng cộng bộ dữ liệu có **85 runs duy nhất** (`5 seeds × [12 main + 4 ablation_cut + 1 ablation_adam]`):

```text
results/
├── seed_42/                 # GĐ 1: 12 runs (FL, SL, SFLV1, SFLV2 × p=0.0, 0.3, 0.5 @ cut=4)
├── seed_100/                # EXTRA1: 12 runs (seed 100)
├── seed_1234/               # 12 runs seed 1234 (RAM, num_workers=0 — đồng bộ cùng 4 seed kia)
├── seed_2024/               # GĐ 1: 12 runs (FL, SL, SFLV1, SFLV2 × p=0.0, 0.3, 0.5 @ cut=4)
├── seed_2025/               # EXTRA1: 12 runs (seed 2025)
├── ablation_cut/            # GĐ 2 + EXTRA2: 20 runs (SFLV2 × cut=7, 11 × p=0.0, 0.5 × 5 seeds)
│   ├── seed_42/
│   ├── seed_100/
│   ├── seed_1234/
│   ├── seed_2024/
│   └── seed_2025/
├── ablation_adam/           # GĐ 3 + EXTRA3: 5 runs (SFLV2-ResetAdam @ cut=4, p=0.5 × 5 seeds)
│   └── *_seed{42,100,1234,2024,2025}.{csv,xlsx,json,npz}
├── seed_1234_old/           # Lưu trữ 12 file CSV/XLSX cũ (đĩa, num_workers=2) + 10 hình PNG cũ
├── wireless_old/            # Lưu trữ 7 file kết quả wireless cũ
├── wireless/                # Output mới của evaluate_wireless_metrics.py (20 MHz & equal_total 4 vs 20 MHz)
└── summary_85runs/          # Output của aggregate_39runs.py (Table 4, Table 7, Ablation, Fig. 4 cho 5 seeds)
```

---

## 3. CÁCH CHẠY LẠI 12 RUN NỀN CŨ (`seed=1234`, `cut=4`) NẾU CẦN TÁI LẬP

Để tái lập 12 run nền **mà không ghi đè trực tiếp 12 file gốc** tại `results/`, xuất ra thư mục riêng `results\repro_seed_1234` (nếu chủ đích ghi đè lên bản gốc thì đổi `--output_dir results`):

```powershell
foreach ($p in @("0.0", "0.3", "0.5")) {
    python fl_mobilenetv2_ham10000.py    --pruning_ratio $p --epochs 200 --batch_size 128 --amp --seed 1234 --preload_ram --num_workers 0 --output_dir results\repro_seed_1234 --resume
    python sl_mobilenetv2_ham10000.py    --pruning_ratio $p --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 1234 --preload_ram --num_workers 0 --output_dir results\repro_seed_1234 --resume
    python sflv1_mobilenetv2_ham10000.py --pruning_ratio $p --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 1234 --preload_ram --num_workers 0 --output_dir results\repro_seed_1234 --resume
    python sflv2_mobilenetv2_ham10000.py --pruning_ratio $p --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 1234 --preload_ram --num_workers 0 --output_dir results\repro_seed_1234 --resume
}
```

---

## 4. CHẠY CÁC RUN MỞ RỘNG (39 RUNS GỐC + 34 RUNS BỔ SUNG SEED `100` & `2025`)

### 4.1. Cách nhanh nhất: dùng Batch Runner `run_39_experiments.ps1` (khuyên dùng)
Script tự động bật `--amp --preload_ram --num_workers 0 --resume`. Khi bị tắt máy / `Ctrl+C`, chỉ cần chạy lại đúng lệnh đó: các run đã xong 200 vòng sẽ tự động `[SKIP]`, run đang dở sẽ chạy tiếp từ `round + 1` mà **không trùng dòng CSV**.

#### Chạy bổ sung 2 seed mới (`100` và `2025` — tổng cộng 34 runs để đủ bộ 5 seeds)
```powershell
# Kiểm tra trước toàn bộ 34 lệnh bổ sung (không thực thi)
powershell -ExecutionPolicy Bypass -File .\run_39_experiments.ps1 -Stage extra -DryRun

# Chạy từng giai đoạn cho 2 seed 100 & 2025:
powershell -ExecutionPolicy Bypass -File .\run_39_experiments.ps1 -Stage extra1   # 24 runs: FL, SL, SFLV1, SFLV2 @ cut=4
powershell -ExecutionPolicy Bypass -File .\run_39_experiments.ps1 -Stage extra2   # 8 runs:  SFLV2 @ cut=7, 11
powershell -ExecutionPolicy Bypass -File .\run_39_experiments.ps1 -Stage extra3   # 2 runs:  SFLV2-ResetAdam @ cut=4, p=0.5

# Hoặc chạy trọn gói cả 34 runs bổ sung:
powershell -ExecutionPolicy Bypass -File .\run_39_experiments.ps1 -Stage extra
```

#### Tái chạy bộ 39 runs gốc (`seed ∈ {42, 1234, 2024}`, giữ tương thích ngược 100%)
```powershell
powershell -ExecutionPolicy Bypass -File .\run_39_experiments.ps1 -Stage 1   # GĐ 1: 24 runs (Table 4)
powershell -ExecutionPolicy Bypass -File .\run_39_experiments.ps1 -Stage 2   # GĐ 2: 12 runs (Cut x Prune)
powershell -ExecutionPolicy Bypass -File .\run_39_experiments.ps1 -Stage 3   # GĐ 3: 3 runs (SFLV2-ResetAdam)
powershell -ExecutionPolicy Bypass -File .\run_39_experiments.ps1 -Stage all # Trọn gói 39 runs gốc
```

### 4.2. Toàn bộ 34 lệnh CLI lẻ cho 2 seed mới (`100` & `2025`)

#### EXTRA1 — Bổ sung Table 4 (24 runs: `seed ∈ {100, 2025}`, `cut=4`, `p ∈ {0.0, 0.3, 0.5}`)
```powershell
foreach ($seed in @(100, 2025)) {
    foreach ($p in @("0.0", "0.3", "0.5")) {
        python fl_mobilenetv2_ham10000.py    --pruning_ratio $p --epochs 200 --batch_size 128 --amp --seed $seed --preload_ram --num_workers 0 --output_dir results\seed_$seed --resume
        python sl_mobilenetv2_ham10000.py    --pruning_ratio $p --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed $seed --preload_ram --num_workers 0 --output_dir results\seed_$seed --resume
        python sflv1_mobilenetv2_ham10000.py --pruning_ratio $p --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed $seed --preload_ram --num_workers 0 --output_dir results\seed_$seed --resume
        python sflv2_mobilenetv2_ham10000.py --pruning_ratio $p --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed $seed --preload_ram --num_workers 0 --output_dir results\seed_$seed --resume
    }
}
```

#### EXTRA2 — Bổ sung Ablation `cut_layer × pruning_ratio` (8 runs: `SFLV2`, `cut ∈ {7, 11}`, `p ∈ {0.0, 0.5}`)
```powershell
foreach ($seed in @(100, 2025)) {
    foreach ($cut in @(7, 11)) {
        foreach ($p in @("0.0", "0.5")) {
            python sflv2_mobilenetv2_ham10000.py --pruning_ratio $p --cut_layer $cut --epochs 200 --batch_size 128 --amp --seed $seed --preload_ram --num_workers 0 --output_dir results\ablation_cut\seed_$seed --resume
        }
    }
}
```

#### EXTRA3 — Bổ sung Ablation `SFLV2-ResetAdam` (2 runs: `cut=4`, `p=0.5`)
```powershell
python sflv2_mobilenetv2_ham10000.py --pruning_ratio 0.5 --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 100  --reset_server_adam --preload_ram --num_workers 0 --output_dir results\ablation_adam --resume
python sflv2_mobilenetv2_ham10000.py --pruning_ratio 0.5 --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 2025 --reset_server_adam --preload_ram --num_workers 0 --output_dir results\ablation_adam --resume
```

### 4.3. Toàn bộ 39 lệnh CLI lẻ cũ (`seed ∈ {42, 1234, 2024}`)

#### Giai đoạn 1 — Hoàn tất Table 4 (24 runs: `seed ∈ {42, 2024}`, `cut=4`, `p ∈ {0.0, 0.3, 0.5}`)
```powershell
# --- SEED = 42 (12 runs -> results\seed_42) ---
python fl_mobilenetv2_ham10000.py    --pruning_ratio 0.0 --epochs 200 --batch_size 128 --amp --seed 42 --preload_ram --num_workers 0 --output_dir results\seed_42
python sl_mobilenetv2_ham10000.py    --pruning_ratio 0.0 --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 42 --preload_ram --num_workers 0 --output_dir results\seed_42
python sflv1_mobilenetv2_ham10000.py --pruning_ratio 0.0 --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 42 --preload_ram --num_workers 0 --output_dir results\seed_42
python sflv2_mobilenetv2_ham10000.py --pruning_ratio 0.0 --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 42 --preload_ram --num_workers 0 --output_dir results\seed_42

python fl_mobilenetv2_ham10000.py    --pruning_ratio 0.3 --epochs 200 --batch_size 128 --amp --seed 42 --preload_ram --num_workers 0 --output_dir results\seed_42
python sl_mobilenetv2_ham10000.py    --pruning_ratio 0.3 --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 42 --preload_ram --num_workers 0 --output_dir results\seed_42
python sflv1_mobilenetv2_ham10000.py --pruning_ratio 0.3 --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 42 --preload_ram --num_workers 0 --output_dir results\seed_42
python sflv2_mobilenetv2_ham10000.py --pruning_ratio 0.3 --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 42 --preload_ram --num_workers 0 --output_dir results\seed_42

python fl_mobilenetv2_ham10000.py    --pruning_ratio 0.5 --epochs 200 --batch_size 128 --amp --seed 42 --preload_ram --num_workers 0 --output_dir results\seed_42
python sl_mobilenetv2_ham10000.py    --pruning_ratio 0.5 --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 42 --preload_ram --num_workers 0 --output_dir results\seed_42
python sflv1_mobilenetv2_ham10000.py --pruning_ratio 0.5 --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 42 --preload_ram --num_workers 0 --output_dir results\seed_42
python sflv2_mobilenetv2_ham10000.py --pruning_ratio 0.5 --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 42 --preload_ram --num_workers 0 --output_dir results\seed_42

# --- SEED = 2024 (12 runs -> results\seed_2024) ---
python fl_mobilenetv2_ham10000.py    --pruning_ratio 0.0 --epochs 200 --batch_size 128 --amp --seed 2024 --preload_ram --num_workers 0 --output_dir results\seed_2024
python sl_mobilenetv2_ham10000.py    --pruning_ratio 0.0 --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 2024 --preload_ram --num_workers 0 --output_dir results\seed_2024
python sflv1_mobilenetv2_ham10000.py --pruning_ratio 0.0 --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 2024 --preload_ram --num_workers 0 --output_dir results\seed_2024
python sflv2_mobilenetv2_ham10000.py --pruning_ratio 0.0 --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 2024 --preload_ram --num_workers 0 --output_dir results\seed_2024

python fl_mobilenetv2_ham10000.py    --pruning_ratio 0.3 --epochs 200 --batch_size 128 --amp --seed 2024 --preload_ram --num_workers 0 --output_dir results\seed_2024
python sl_mobilenetv2_ham10000.py    --pruning_ratio 0.3 --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 2024 --preload_ram --num_workers 0 --output_dir results\seed_2024
python sflv1_mobilenetv2_ham10000.py --pruning_ratio 0.3 --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 2024 --preload_ram --num_workers 0 --output_dir results\seed_2024
python sflv2_mobilenetv2_ham10000.py --pruning_ratio 0.3 --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 2024 --preload_ram --num_workers 0 --output_dir results\seed_2024

python fl_mobilenetv2_ham10000.py    --pruning_ratio 0.5 --epochs 200 --batch_size 128 --amp --seed 2024 --preload_ram --num_workers 0 --output_dir results\seed_2024
python sl_mobilenetv2_ham10000.py    --pruning_ratio 0.5 --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 2024 --preload_ram --num_workers 0 --output_dir results\seed_2024
python sflv1_mobilenetv2_ham10000.py --pruning_ratio 0.5 --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 2024 --preload_ram --num_workers 0 --output_dir results\seed_2024
python sflv2_mobilenetv2_ham10000.py --pruning_ratio 0.5 --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 2024 --preload_ram --num_workers 0 --output_dir results\seed_2024
```

#### Giai đoạn 2 — Ablation `cut_layer × pruning_ratio` (12 runs: `SFLV2`, `cut ∈ {7, 11}`, `p ∈ {0.0, 0.5}`, 3 seeds)
```powershell
# --- SEED = 42 (4 runs -> results\ablation_cut\seed_42) ---
python sflv2_mobilenetv2_ham10000.py --pruning_ratio 0.0 --cut_layer 7  --epochs 200 --batch_size 128 --amp --seed 42   --preload_ram --num_workers 0 --output_dir results\ablation_cut\seed_42
python sflv2_mobilenetv2_ham10000.py --pruning_ratio 0.5 --cut_layer 7  --epochs 200 --batch_size 128 --amp --seed 42   --preload_ram --num_workers 0 --output_dir results\ablation_cut\seed_42
python sflv2_mobilenetv2_ham10000.py --pruning_ratio 0.0 --cut_layer 11 --epochs 200 --batch_size 128 --amp --seed 42   --preload_ram --num_workers 0 --output_dir results\ablation_cut\seed_42
python sflv2_mobilenetv2_ham10000.py --pruning_ratio 0.5 --cut_layer 11 --epochs 200 --batch_size 128 --amp --seed 42   --preload_ram --num_workers 0 --output_dir results\ablation_cut\seed_42

# --- SEED = 1234 (4 runs -> results\ablation_cut\seed_1234) ---
python sflv2_mobilenetv2_ham10000.py --pruning_ratio 0.0 --cut_layer 7  --epochs 200 --batch_size 128 --amp --seed 1234 --preload_ram --num_workers 0 --output_dir results\ablation_cut\seed_1234
python sflv2_mobilenetv2_ham10000.py --pruning_ratio 0.5 --cut_layer 7  --epochs 200 --batch_size 128 --amp --seed 1234 --preload_ram --num_workers 0 --output_dir results\ablation_cut\seed_1234
python sflv2_mobilenetv2_ham10000.py --pruning_ratio 0.0 --cut_layer 11 --epochs 200 --batch_size 128 --amp --seed 1234 --preload_ram --num_workers 0 --output_dir results\ablation_cut\seed_1234
python sflv2_mobilenetv2_ham10000.py --pruning_ratio 0.5 --cut_layer 11 --epochs 200 --batch_size 128 --amp --seed 1234 --preload_ram --num_workers 0 --output_dir results\ablation_cut\seed_1234

# --- SEED = 2024 (4 runs -> results\ablation_cut\seed_2024) ---
python sflv2_mobilenetv2_ham10000.py --pruning_ratio 0.0 --cut_layer 7  --epochs 200 --batch_size 128 --amp --seed 2024 --preload_ram --num_workers 0 --output_dir results\ablation_cut\seed_2024
python sflv2_mobilenetv2_ham10000.py --pruning_ratio 0.5 --cut_layer 7  --epochs 200 --batch_size 128 --amp --seed 2024 --preload_ram --num_workers 0 --output_dir results\ablation_cut\seed_2024
python sflv2_mobilenetv2_ham10000.py --pruning_ratio 0.0 --cut_layer 11 --epochs 200 --batch_size 128 --amp --seed 2024 --preload_ram --num_workers 0 --output_dir results\ablation_cut\seed_2024
python sflv2_mobilenetv2_ham10000.py --pruning_ratio 0.5 --cut_layer 11 --epochs 200 --batch_size 128 --amp --seed 2024 --preload_ram --num_workers 0 --output_dir results\ablation_cut\seed_2024
```

#### Giai đoạn 3 — Ablation `SFLV2-ResetAdam` (3 runs: `cut=4`, `p=0.5`, 3 seeds)
*(Tự động gắn hậu tố `_seed{42,1234,2024}` vào tên file nên 3 run nằm chung trong `results\ablation_adam` mà không ghi đè lẫn nhau.)*
```powershell
python sflv2_mobilenetv2_ham10000.py --pruning_ratio 0.5 --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 42   --reset_server_adam --preload_ram --num_workers 0 --output_dir results\ablation_adam
python sflv2_mobilenetv2_ham10000.py --pruning_ratio 0.5 --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 1234 --reset_server_adam --preload_ram --num_workers 0 --output_dir results\ablation_adam
python sflv2_mobilenetv2_ham10000.py --pruning_ratio 0.5 --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 2024 --reset_server_adam --preload_ram --num_workers 0 --output_dir results\ablation_adam
```

### 4.4. Mẫu lệnh `--resume` khi bị ngắt giữa chừng
Giữ nguyên 100% lệnh đã chạy (cùng `--pruning_ratio`, `--cut_layer`, `--seed`, `--output_dir`, và `--reset_server_adam` nếu có) rồi thêm `--resume`:
```powershell
# Ví dụ 1: Resume SFLV2 seed=100 bị ngắt ở round 87
python sflv2_mobilenetv2_ham10000.py --pruning_ratio 0.5 --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 100 --preload_ram --num_workers 0 --output_dir results\seed_100 --resume

# Ví dụ 2: Resume SFLV2-ResetAdam seed=2025 bị ngắt ở round 120
python sflv2_mobilenetv2_ham10000.py --pruning_ratio 0.5 --cut_layer 4 --epochs 200 --batch_size 128 --amp --seed 2025 --reset_server_adam --preload_ram --num_workers 0 --output_dir results\ablation_adam --resume
```
- Script tự đọc `<output_dir>/checkpoints/<run_id>/last.pt`, kiểm tra khớp cấu hình (`algorithm`, `pruning_ratio`, `cut_layer`, `seed`, `reset_server_adam`), khôi phục toàn bộ `model_state`, `optimizer_server` (SL/SFLV2), `rng_state` và `history`, chạy tiếp từ `round + 1` với sai số bằng `0.000000`.
- Nếu run đã đủ `200` rounds, script in `[SKIP]` và thoát sạch sẽ.

---

## 5. PHÂN TÍCH WIRELESS (2 CHẾ ĐỘ BĂNG THÔNG) & TỔNG HỢP 85 RUNS (5 SEEDS)

### 5.1. Đánh giá hậu kỳ Wireless (`fixed_per_client` 20 MHz & `equal_total` 4 vs. 20 MHz)
*(Lưu ý: `--seed 1234` ở lệnh này là seed lấy mẫu 1,000 topology Monte Carlo, độc lập với 5 seed huấn luyện `{42, 100, 1234, 2024, 2025}`.)*
```powershell
# Chạy đầy đủ 1,000 Monte Carlo topologies x 200 rounds, khóa seed=1234 khớp Table 6
python evaluate_wireless_metrics.py --results_dir results --output_dir results\wireless --bw_mode both --mc_trials 1000 --num_rounds 200 --seed 1234

# (Tùy chọn: nếu chưa chạy xong GĐ 2 mà muốn xem trước số wireless của cut=7, 11 từ MobileNetV2)
python evaluate_wireless_metrics.py --results_dir results --output_dir results\wireless --bw_mode both --mc_trials 1000 --num_rounds 200 --seed 1234 --include_analytical_cuts
```
**Output trong `results/wireless/`:**
- `wireless_channel_rate_profile.csv` (bảng tốc độ 20 MHz và 4 MHz cho Table 5)
- `wireless_metrics_fixed_20mhz.csv/.xlsx` (20 MHz/client — khớp 100% Table 6 tại `cut=4`)
- `wireless_metrics_equal_total.csv/.xlsx` (4 MHz/client cho cả FL & SFL vs. 20 MHz cho SL)
- `wireless_metrics_combined.csv/.xlsx` (gộp cả 2 chế độ làm đầu vào cho `aggregate_39runs.py`)
- `wireless_latex_tables.tex` (snippet LaTeX sẵn sàng cho Table 5, Table 6, Table 7)
- `wireless_rate_vs_distance.png`, `wireless_batch_comm_comparison.png`, `wireless_round_comm_comparison.png`, `wireless_cut_layer_comparison.png`

### 5.2. Tổng hợp 85 runs (5 seeds: `{42, 100, 1234, 2024, 2025}`) & vẽ Fig. 4 chuẩn Springer LNCS
```powershell
# Tự động lấy đủ 5 seed đồng bộ (seed_42, seed_100, seed_1234, seed_2024, seed_2025) và bỏ qua seed_1234_old / wireless_old:
python aggregate_39runs.py --results_dir results --wireless_csv results\wireless\wireless_metrics_combined.csv --output_dir results\summary_85runs --num_rounds 200
```
**Output trong `results/summary_85runs/`:**
- `table4_5seeds.csv` & `table4_5seeds.tex` (`mean ± std` 5 seeds cho Table 4)
- `table7_cut_pruning.csv` & `table7_cut_pruning.tex` (FL & SFLV2 qua `cut ∈ {4, 7, 11}` × `p ∈ {0.0, 0.5}` ghép wireless 20/4 MHz)
- `ablation_reset_adam.csv` & `ablation_reset_adam.tex` (`SFLV2-ResetAdam` vs. `FL`, `SFLV1`, `SFLV2` tại `cut=4, p=0.5`, 5 seeds)
- `all_85runs_inventory.csv` (kiểm kê đủ 85/85 runs, kiểm tra FL vs SFLV1 trên tất cả 5 seeds, tự tính thêm `sw_acc`, `macro_f1`, `bal_acc` nếu có `*_preds_*.npz`)
- `fig4_cut_pruning_tradeoff.png` & `fig4_cut_pruning_tradeoff.pdf` (2 panel ngang chuẩn Springer LNCS, nhãn động `5-Seed Mean ± SD`)

### 5.3. Vẽ lại biểu đồ 12 run nền cũ (`seed=1234, cut=4`, tương thích ngược)
```powershell
python compare_results.py --results_dir results
```

---

## 6. KIỂM THỬ NHANH PIPELINE (SMOKE TEST — KHÔNG CHẠM DỮ LIỆU CHÍNH)
```powershell
python sflv2_mobilenetv2_ham10000.py --pruning_ratio 0.5 --cut_layer 7 --epochs 2 --batch_size 128 --amp --seed 42 --synthetic_test --num_workers 0 --output_dir _tmp_test
python evaluate_wireless_metrics.py --smoke_test --results_dir results
Remove-Item -Recurse -Force _tmp_test
```
