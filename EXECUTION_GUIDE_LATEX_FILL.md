# HƯỚNG DẪN ĐIỀN KẾT QUẢ 85 RUNS (5 SEEDS) & WIRELESS VÀO `latex/draft.tex` (SPRINGER LNCS ≤ 15 TRANG)

Tài liệu này ánh xạ **1-1** từ câu lệnh CLI → file output → cột/chỉ số chính xác → vị trí chính xác trong [latex/draft.tex](latex/draft.tex) (đang dài **14 trang** Springer LNCS, mục tiêu sau cập nhật: **đúng 15 trang**). Bộ seed đầy đủ gồm **5 seeds: `{42, 100, 1234, 2024, 2025}`** (**85 runs**).

---

## 1. BẢNG MAPPING 1-1: LỆNH CLI → FILE OUTPUT → CHỈ SỐ → VỊ TRÍ TRONG `draft.tex`

| # | Lệnh CLI tạo dữ liệu | File output cần đọc | Cột / Chỉ số chính xác cần lấy | Vị trí chính xác trong `latex/draft.tex` |
| :-: | :--- | :--- | :--- | :--- |
| **1** | `python aggregate_39runs.py` *(sau khi xong đủ 5 seeds)* | `results/summary_85runs/table4_5seeds.csv`<br>`results/summary_85runs/table4_5seeds.tex` | `Peak_BA_Acc`, `Final_BA_Acc`, `Final_BA_Loss`, `Mean_Round_Time_s`, `Peak_VRAM_MiB` (`mean ± std`, `N_Seeds=5`) | **Section 4.3**, **Table 4** (`\label{tab:all_scenarios}`) + đoạn văn mô tả ngay trước/sau Table 4 |
| **2** | `python evaluate_wireless_metrics.py --bw_mode both --seed 1234` | `results/wireless/wireless_channel_rate_profile.csv`<br>`results/wireless/wireless_latex_tables.tex` (khối `TABLE 5 SUPPLEMENT`) | `Rayleigh_Mean_4MHz_Mbps` (`47.88, 33.81, 26.03, 20.26, 16.26, 13.03` Mbps) + `4 MHz` mean toàn dải (`24.97` Mbps) | **Section 4.4**, **Table 5** (`\label{tab:wireless_rate_profile}`): thêm 1 cột `4 MHz Mean (Mbps)` hoặc câu ghi chú ngay trên bảng |
| **3** | `python evaluate_wireless_metrics.py --bw_mode both --seed 1234` | `results/wireless/wireless_metrics_fixed_20mhz.csv` (lọc `Precision=FP16`, `Cut_Layer in {None, 4}`) | Giữ nguyên 100% số điểm neo (`Batch tau`, `Batch E`, `Client Round`, `Global Round T_comm`, `Cohort E`, `Total 200R E`) | **Section 4.4**, **Table 6** (`\label{tab:wireless_comm_eval}`): **GIỮ NGUYÊN** điểm neo `cut=4, 20 MHz/client` |
| **4** | `python aggregate_39runs.py` *(sau khi xong đủ 5 seeds + Wireless)* | `results/summary_85runs/table7_cut_pruning.csv`<br>`results/summary_85runs/table7_cut_pruning.tex` | `Peak_BA_Acc`, `Final_BA_Acc`, `Beta_Param_Pct`, `Beta_MAC_Pct`, `Round_Payload_MiB`, `Client_Weight_Share_Pct`, `T_comm_20MHz_s`, `E200_20MHz_J`, `T_comm_4MHz_s`, `E200_4MHz_J` | **Mục 4.5 mới** (`\subsection{Cut-Layer and Pruning Interaction}`, `\label{sec:cut_pruning}`) + **Table 7** (`\label{tab:cut_pruning_summary}`) |
| **5** | `python aggregate_39runs.py` | `results/summary_85runs/fig4_cut_pruning_tradeoff.pdf` (hoặc `.png`, chép vào `latex/fig/`) | 2 panel ngang: *(a)* Peak BA Acc `SFLV2` vs `FL` kèm error bar 5 seeds; *(b)* Điểm đảo chiều RF Energy `SFL ↔ FL` | **Mục 4.5 mới**, **Fig. 4** (`\label{fig:cut_pruning_tradeoff}`) |
| **6** | `python aggregate_39runs.py` *(sau khi xong đủ 5 seeds)* | `results/summary_85runs/ablation_reset_adam.csv`<br>`results/summary_85runs/ablation_reset_adam.tex` | `Peak_BA_Acc`, `Final_BA_Acc`, `Final_BA_Loss` của `SFLV2_ResetAdam` (`N_Seeds=5`) đối chiếu `SFLV1` & `SFLV2` tại `(cut=4, p=0.5)` | **Mục 4.6** *(đổi số từ 4.5 cũ)*, đoạn `\textbf{Interpreting SFLV2 vs. SFLV1.}` (thêm 2–3 câu) |
| **7** | `table4_5seeds.csv`, `table7_cut_pruning.csv`, `ablation_reset_adam.csv` | Đồng bộ các con số tóm tắt cuối cùng | Mean ± SD 5 seeds, crossover `cut=11`, kết quả `equal_total 4 vs 20 MHz`, kết luận `SFLV2-ResetAdam` | **Abstract**, **Section 1** (4 Contributions), **Mục 4.6** (`Methodological Limitations`), **Section 5 Conclusion** |

---

## 2. HƯỚNG DẪN ĐIỀN CHI TIẾT TỪNG VỊ TRÍ TRONG `latex/draft.tex`

### Bước 1 — Nâng cấp Table 4 (`\label{tab:all_scenarios}`, Section 4.3)
- **Nguồn:** `results/summary_85runs/table4_5seeds.tex` *(tự động gom đủ 5 seed đồng bộ `seed_42, seed_100, seed_1234, seed_2024, seed_2025` trên RAM và bỏ qua `seed_1234_old` / `wireless_old`)*.
- **Thao tác:**
  1. Cập nhật `\caption` của Table 4 thành:
     `Quantitative benchmark across all 12 baseline configurations ($p \in \{0.0, 0.3, 0.5\}$, \texttt{cut=4}, $200$ rounds, \texttt{weights=None}; mean $\pm$ SD over 5 seeds $\{42, 100, 1234, 2024, 2025\}$).`
  2. Thay 12 dòng thân bảng bằng 12 dòng từ `table4_5seeds.tex`.
  3. Cập nhật các số đơn lẻ trong đoạn văn Section 4.3 sang giá trị `mean ± SD` mới.
  4. Xác nhận `SFLV1` và `FL` vẫn trùng nhau trên cả 5 seeds (`42, 100, 1234, 2024, 2025`) từ output console của `aggregate_39runs.py` và nêu ngắn gọn trong đoạn `Conditional FL--SFLV1 Equivalence`.
- **Dung lượng trang:** `+0.0 trang` (giữ gọn bằng `\scriptsize` và `\setlength{\tabcolsep}{2.5pt}`).

### Bước 2 — Bổ sung tốc độ `4 MHz` cho Table 5 (`\label{tab:wireless_rate_profile}`, Section 4.4)
- **Nguồn:** `results/wireless/wireless_channel_rate_profile.csv` (cột `Rayleigh_Mean_4MHz_Mbps`) & `wireless_latex_tables.tex`.
- **Giá trị đã kiểm chứng (`--seed 1234`, `10,000` mẫu/khoảng cách):**
  - `50 m`: `47.88 Mbps` | `100 m`: `33.81 Mbps` | `150 m`: `26.03 Mbps` | `200 m`: `20.26 Mbps` | `250 m`: `16.26 Mbps` | `300 m`: `13.03 Mbps` (trung bình toàn dải `[50, 300] m`: `24.97 Mbps/client`).
- **Thao tác:** Đổi `*{7}{Y}` → `*{8}{Y}` trong Table 5, thêm cột cuối `\textbf{4\,MHz Mean}` và cập nhật `\caption` thêm `(with 4\,MHz equal-bandwidth mean rate)`.
- **Dung lượng trang:** `+0.0 trang`.

### Bước 3 — Giữ nguyên điểm neo Table 6 (`\label{tab:wireless_comm_eval}`, Section 4.4)
- **Kiểm tra đối chiếu:** Mở `results/wireless/wireless_metrics_fixed_20mhz.csv` (lọc `Precision=FP16`, `Cut_Layer in {None, 4}`), xác nhận 12 dòng khớp 100% với Table 6 hiện tại (VD: `SFLV2 p=0.0`: `194.71 ms`, `18.804 MiB`, `3.917 s`, `244.09 J`; `SFLV2 p=0.5`: `97.36 ms`, `9.396 MiB`, `1.958 s`, `121.97 J`). **Không cần sửa số trong Table 6.**

### Bước 4 — Thêm Mục 4.5 mới (`Cut-Layer × Pruning Interaction`), Table 7 và Fig. 4
Chèn ngay **trước** mục `In-Depth Discussion and Methodological Limitations` (đổi mục Discussion cũ từ `4.5` thành `4.6`).

1. **Chép hình vào `latex/fig/`:**
   ```powershell
   Copy-Item results\summary_85runs\fig4_cut_pruning_tradeoff.pdf latex\fig\fig4_cut_pruning_tradeoff.pdf
   ```
2. **Khung LaTeX mẫu chuẩn Springer LNCS (gọn trong ~0.95 trang):**
   ```latex
   \subsection{Cut-Layer and Pruning Interaction}
   \label{sec:cut_pruning}
   To assess how split depth interacts with channel pruning and spectrum allocation, we evaluate SFLV2 across $L_{\mathrm{cut}} \in \{\texttt{features[:4]}, \texttt{features[:7]}, \texttt{features[:11]}\}$ for $p \in \{0.0, 0.5\}$ over all five seeds (Table~\ref{tab:cut_pruning_summary}, Fig.~\ref{fig:cut_pruning_tradeoff}). Moving the cut deeper from \texttt{cut=4} to \texttt{cut=11} shifts client load from $\beta_{\mathrm{param}}=0.71\%$--$0.87\%$ ($\beta_{\mathrm{MAC}}=27.0\%$--$31.8\%$) to $10.72\%$--$11.49\%$ ($52.6\%$--$57.0\%$), while shrinking spatial activation maps from $16{\times}16$ to $4{\times}4$. Consequently, at $p=0.0$, SFLV2 per-client round payload drops from $18.804$\,MiB to $6.364$\,MiB (\texttt{cut=7}) and $3.585$\,MiB (\texttt{cut=11})---falling below full-model FL ($4.259$\,MiB) even as client weights grow to $12.73\%$ of SFL uplink traffic. Under the equal-total-bandwidth budget ($4$\,MHz/client for both FL and SFL vs.\ $20$\,MHz for SL), SFLV2 at \texttt{cut=11} achieves lower 200-round RF energy than FL at $p=0.0$ ($137.08$\,J vs.\ $162.82$\,J), whereas at $p=0.5$ FL remains slightly more energy-efficient ($42.68$\,J vs.\ $64.72$\,J) while SFLV2 retains [ĐIỀN KẾT QUẢ PEAK/FINAL BA TỪ table7_cut_pruning.csv]. Note that we restrict deep-cut conclusions to SFLV2 and do not extrapolate FL--SFLV1 equivalence or SL depth-invariance beyond \texttt{cut=4}.

   \begin{table}[t]
       \centering
       \caption{Cut-layer $\times$ pruning interaction for FL and SFLV2 ($5$-seed mean $\pm$ SD; 16-bit uplink under $20$\,MHz/client vs.\ equal-total $4$\,MHz/client).}
       \label{tab:cut_pruning_summary}
       \scriptsize
       \setlength{\tabcolsep}{2.6pt}
       \begin{tabularx}{\textwidth}{@{} >{\raggedright\arraybackslash}p{1.95cm} c *{7}{Y} @{}}
           \toprule
           \textbf{Config} & \textbf{$p$} & \textbf{Peak BA (\%)} & \textbf{Final BA (\%)} & \textbf{Payload (MiB)} & \textbf{$\tilde{T}_{20}$ (s)} & \textbf{$E_{200,20}$ (J)} & \textbf{$\tilde{T}_{4}$ (s)} & \textbf{$E_{200,4}$ (J)} \\
           \midrule
           % Dán 8 dòng từ results/summary_85runs/table7_cut_pruning.tex vào đây
           \bottomrule
       \end{tabularx}
   \end{table}

   \begin{figure}[t]
       \centering
       \includegraphics[width=0.98\textwidth]{fig4_cut_pruning_tradeoff.pdf}
       \caption{Cut-layer $\times$ pruning trade-off across $L_{\mathrm{cut}} \in \{4, 7, 11\}$: (a) 5-seed Peak BA accuracy (mean $\pm$ SD) of SFLV2 vs.\ FL; (b) 200-round cohort RF energy showing the SFL $\leftrightarrow$ FL crossover.}
       \label{fig:cut_pruning_tradeoff}
   \end{figure}
   ```

### Bước 5 — Thêm 2–3 câu kết quả Ablation `SFLV2-ResetAdam` vào Mục 4.6 (`Interpreting SFLV2 vs. SFLV1`)
Đọc kết quả `mean ± std` trong `results/summary_85runs/ablation_reset_adam.csv` (`SFLV2_ResetAdam` vs. `SFLV1` vs. `SFLV2` tại `cut=4, p=0.5`) và chọn **1 trong 3 mẫu diễn giải chuẩn** dưới đây để thay thế câu *"Because these two factors were not isolated by an ablation..."*:

- **Kịch bản A — `SFLV2-ResetAdam` tụt sát `SFLV1` ($\sim 71\text{–}72\%$):**
  > To disentangle these two factors at \texttt{cut=4}, $p=0.5$, we ran a 5-seed \texttt{SFLV2-ResetAdam} ablation resetting \texttt{optimizer\_server} before each client's local mini-batch loop (matching SFLV1's 13-step Adam cycle). \texttt{SFLV2-ResetAdam} drops to $[X \pm \sigma]\%$ peak BA ($[Y \pm \sigma]\%$ final), closely tracking SFLV1 ($[X_1 \pm \sigma_1]\%$) rather than persistent SFLV2 ($[X_2 \pm \sigma_2]\%$), indicating that persistent server-side Adam momentum—rather than removing server FedAvg alone—is the primary driver of SFLV2's observed accuracy gain.

- **Kịch bản B — `SFLV2-ResetAdam` bám sát `SFLV2` ($\sim 75\%$):**
  > To disentangle these two factors at \texttt{cut=4}, $p=0.5$, we ran a 5-seed \texttt{SFLV2-ResetAdam} ablation resetting \texttt{optimizer\_server} before each client's local mini-batch loop (matching SFLV1's 13-step Adam cycle). \texttt{SFLV2-ResetAdam} retains $[X \pm \sigma]\%$ peak BA ($[Y \pm \sigma]\%$ final), closely matching persistent SFLV2 ($[X_2 \pm \sigma_2]\%$) and remaining well above SFLV1 ($[X_1 \pm \sigma_1]\%$), confirming that sharing a single sequential server model $W^S$ without server-side FedAvg is the dominant driver of SFLV2's gain.

- **Kịch bản C — `SFLV2-ResetAdam` nằm ở khoảng giữa ($\sim 73\text{–}74\%$):**
  > To disentangle these two factors at \texttt{cut=4}, $p=0.5$, we ran a 5-seed \texttt{SFLV2-ResetAdam} ablation resetting \texttt{optimizer\_server} before each client's local mini-batch loop (matching SFLV1's 13-step Adam cycle). \texttt{SFLV2-ResetAdam} attains $[X \pm \sigma]\%$ peak BA ($[Y \pm \sigma]\%$ final), lying strictly between SFLV1 ($[X_1 \pm \sigma_1]\%$) and persistent SFLV2 ($[X_2 \pm \sigma_2]\%$), demonstrating that both shared sequential server updates and persistent server Adam momentum contribute synergistically to SFLV2's advantage.

### Bước 6 — Đồng bộ Abstract, Introduction, Limitations & Conclusion
1. **Abstract (Trang 1 — giữ gọn để `Keywords:` vẫn ở Trang 1):**
   - Cập nhật dải chính xác từ 1 seed sang `5-seed mean` (hoặc `mean ± SD`), bổ sung 1 mệnh đề ngắn về tương tác `cut ∈ {4, 7, 11}`, chế độ `equal-bandwidth (4 vs. 20 MHz)` và phát hiện từ `SFLV2-ResetAdam`.
2. **Section 1 (4 Contributions):**
   - Contribution 2: cập nhật `12-Scenario` → `85-run, 5-seed` (`seeds {42, 100, 1234, 2024, 2025}`) kèm ablation `cut ∈ {4, 7, 11}` và `SFLV2-ResetAdam`.
   - Contribution 3: bổ sung chế độ `equal-total-bandwidth (4 MHz/client vs. 20 MHz)` và điểm đảo chiều `SFL ↔ FL` tại `cut=11`.
3. **Mục 4.6 (`Methodological Limitations`):**
   - **Gỡ bỏ / cập nhật:** Không còn bị giới hạn *"single-seed"*, *"no equal-bandwidth test"*, và *"unisolated SFLV2 server-sharing vs. Adam confound"* (đã giải quyết xong bằng 5 seeds, `equal_total`, và `SFLV2-ResetAdam`).
   - **Giữ nguyên trung thực:** (1) `image-level split` (`38.89%` lesion overlap, `dataset_iid` cắt dư `2/3` ảnh); (2) `unweighted BA metric` (`8×` trọng số tail batch, chưa dùng validation split riêng; lưu ý đã lưu `y_true, y_pred` `.npz` cho các run mới); (3) không ngoại suy tính chất `FL ≈ SFLV1` hay `SL` sang `cut ∈ {7, 11}`; (4) mô hình kênh vẫn bỏ qua PA/circuit power, HARQ, và cơ chế bảo mật chính thức (`[24, 25]`).
4. **Section 5 (`Conclusion`):**
   - Chốt lại 3 kết quả chính: `5-seed` Table 4, điểm giao cắt `cut=11` dưới cả `20 MHz/cl` & `4 MHz/cl`, và kết luận từ `SFLV2-ResetAdam`.

---

## 3. KIỂM SOÁT GIỚI HẠN ≤ 15 TRANG SPRINGER LNCS KHI BIÊN DỊCH

Biên dịch lại bằng `pdflatex` 2 lần trong `latex/`:
```powershell
Set-Location "d:\NCKH\project\Pruning_SFL\latex"
pdflatex -interaction=nonstopmode draft.tex
pdflatex -interaction=nonstopmode draft.tex
```
Nếu tổng số trang nhích lên **16 trang**, áp dụng lần lượt các tinh chỉnh nhẹ sau để kéo về đúng **15 trang** mà không cắt nội dung:
1. Giảm độ rộng `Fig. 1(a), 1(b)` từ `0.88\textwidth` → `0.82\textwidth`.
2. Giảm `Fig. 3(a)` từ `0.60\textwidth` → `0.54\textwidth` và `Fig. 3(b), 3(c)` từ `0.78\textwidth` → `0.72\textwidth`.
3. Kiểm tra lại **Trang 1** đảm bảo `Title + Authors + Abstract + Keywords` vẫn nằm trọn trên Trang 1.
