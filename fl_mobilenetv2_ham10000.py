# ==============================================================================
# FL_MobileNetV2_HAM10000.py
# Triển khai Federated Learning (FL) trên tập dữ liệu HAM10000 với mô hình
# MobileNetV2 kết hợp cắt tỉa cấu trúc Torch-Pruning (dựa trên FL_ResNet_HAM10000.py
# trong repo gốc của tác giả Chandra Thapa và bài báo AAAI-22).
#
# Đặc trưng của Federated Learning (FL):
# - Không cắt mạng (No Split): Mỗi Client giữ và huấn luyện TOÀN BỘ mô hình
#   MobileNetV2 (`net_glob`) trên dữ liệu cục bộ của mình.
# - Không truyền Smashed Data qua mạng (smashed_kb_per_sample = 0.0, beta = 1.0).
# - Cuối mỗi vòng (Global Epoch), Server thu thập toàn bộ trọng số mô hình từ K
#   Client và thực hiện `w_glob = FedAvg(w_locals)`.
# - Tối ưu chống tràn bộ nhớ (Anti-OOM) cho GPU Laptop 4GB VRAM (RTX 500 Ada)
#   và hỗ trợ tăng tốc FP16 qua Automatic Mixed Precision (AMP).
# ==============================================================================

import argparse
import copy
import gc
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from dataset import DatasetSplit, load_ham10000_datasets
from models_pruned import build_and_prune_full_mobilenetv2
from utils import (
    FedAvg,
    calculate_accuracy,
    get_checkpoint_paths,
    get_experiment_base_filename,
    load_checkpoint,
    print_pruning_summary,
    save_checkpoint,
    save_predictions_npz,
    save_training_logs,
    set_seed,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Federated Learning (FL) với MobileNetV2 + Torch-Pruning trên HAM10000 (Tối ưu cho 4GB VRAM)"
    )
    parser.add_argument("--pruning_ratio", type=float, default=0.0,
                        help="Tỉ lệ cắt tỉa kênh bằng Torch-Pruning (VD: 0.0, 0.2, 0.3, 0.5)")
    parser.add_argument("--epochs", type=int, default=200,
                        help="Số vòng lặp toàn cục (Global Epochs, mặc định: 200)")
    parser.add_argument("--num_users", type=int, default=5,
                        help="Số lượng Client tham gia (mặc định: 5)")
    parser.add_argument("--frac", type=float, default=1.0,
                        help="Tỉ lệ Client tham gia mỗi vòng (mặc định: 1.0)")
    parser.add_argument("--local_ep", type=int, default=1,
                        help="Số Local Epoch tại mỗi Client (mặc định: 1)")
    parser.add_argument("--batch_size", type=int, default=128,
                        help="Kích thước mini-batch (khuyên dùng 128 hoặc 64 cho GPU 4GB VRAM; bài báo gốc dùng 256)")
    parser.add_argument("--lr", type=float, default=0.0001,
                        help="Tốc độ học (Learning Rate, mặc định: 0.0001 theo bài báo gốc)")
    parser.add_argument("--img_size", type=int, default=64,
                        help="Kích thước ảnh resize (mặc định: 64)")
    parser.add_argument("--num_workers", type=int, default=2,
                        help="Số luồng CPU đọc ảnh cho DataLoader (khuyên dùng 2-4 trên Core Ultra 7 155H)")
    parser.add_argument("--amp", action="store_true",
                        help="Bật Automatic Mixed Precision (FP16) giảm ~45% VRAM trên Tensor Cores của RTX 500 Ada")
    parser.add_argument("--data_dir", type=str, default="data",
                        help="Thư mục chứa dữ liệu HAM10000")
    parser.add_argument("--output_dir", type=str, default="results",
                        help="Thư mục lưu file kết quả CSV/Excel/JSON")
    parser.add_argument("--checkpoint_dir", type=str, default=None,
                        help="Thư mục gốc lưu checkpoint (mặc định: <output_dir>/checkpoints)")
    parser.add_argument("--resume", action="store_true",
                        help="Tiếp tục huấn luyện từ checkpoint last.pt trong thư mục checkpoint")
    parser.add_argument("--seed", type=int, default=1234,
                        help="Random seed (mặc định: 1234)")
    parser.add_argument("--preload_ram", action="store_true",
                        help="Nạp sẵn ảnh 64x64 RGB vào RAM trước augmentation để tăng tốc (khuyên dùng kèm --num_workers 0 trên Windows)")
    parser.add_argument("--pretrained", action="store_true",
                        help="Sử dụng trọng số MobileNetV2 pretrained trên ImageNet trước khi tỉa")
    parser.add_argument("--synthetic_test", action="store_true",
                        help="Chạy kiểm thử nhanh với dữ liệu giả lập nếu chưa có HAM10000")
    return parser.parse_args()


# ==============================================================================
# Hàm tiện ích quản lý AMP Autocast (tương thích cả PyTorch mới và cũ)
# ==============================================================================

def get_autocast(enabled, is_cuda):
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda", enabled=(enabled and is_cuda))
    return torch.cuda.amp.autocast(enabled=(enabled and is_cuda))


# ==============================================================================
# Lớp LocalUpdate (Client trong Federated Learning)
# ==============================================================================

class LocalUpdate(object):
    def __init__(
        self,
        idx,
        lr,
        device,
        dataset_train,
        dataset_test,
        idxs,
        idxs_test,
        local_ep,
        batch_size,
        num_workers=2,
        use_amp=False,
    ):
        self.idx = idx
        self.device = device
        self.lr = lr
        self.local_ep = local_ep
        self.use_amp = use_amp
        self.loss_func = nn.CrossEntropyLoss()
        pin_mem = (device.type == "cuda")

        self.ldr_train = DataLoader(
            DatasetSplit(dataset_train, idxs),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_mem,
        )
        self.ldr_test = DataLoader(
            DatasetSplit(dataset_test, idxs_test),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_mem,
        )

    def train(self, net):
        net.train()
        optimizer = torch.optim.Adam(net.parameters(), lr=self.lr)

        epoch_acc = []
        epoch_loss = []
        for l_epoch_count in range(self.local_ep):
            batch_acc = []
            batch_loss = []

            for images, labels in self.ldr_train:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)

                with get_autocast(self.use_amp, images.is_cuda):
                    fx = net(images)
                    loss = self.loss_func(fx, labels)

                acc = calculate_accuracy(fx.detach(), labels)

                loss.backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                batch_loss.append(loss.item())
                batch_acc.append(acc.item())

            avg_epoch_loss = sum(batch_loss) / len(batch_loss)
            avg_epoch_acc = sum(batch_acc) / len(batch_acc)
            print(
                f"Client {self.idx} Train => Local Epoch: {l_epoch_count} "
                f"\tAcc: {avg_epoch_acc:.3f} \tLoss: {avg_epoch_loss:.4f}"
            )
            epoch_loss.append(avg_epoch_loss)
            epoch_acc.append(avg_epoch_acc)

        w_clean = {k: v.detach().clone() for k, v in net.state_dict().items()}
        return w_clean, sum(epoch_loss) / len(epoch_loss), sum(epoch_acc) / len(epoch_acc)

    def evaluate(self, net):
        net.eval()
        batch_acc = []
        batch_loss = []
        all_true = []
        all_pred = []
        with torch.no_grad():
            for images, labels in self.ldr_test:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                with get_autocast(self.use_amp, images.is_cuda):
                    fx = net(images)
                    loss = self.loss_func(fx, labels)
                acc = calculate_accuracy(fx, labels)
                preds = fx.argmax(dim=1)

                batch_loss.append(loss.item())
                batch_acc.append(acc.item())
                all_true.append(labels.detach().cpu().numpy().astype(np.int16))
                all_pred.append(preds.detach().cpu().numpy().astype(np.int16))

        avg_test_loss = sum(batch_loss) / len(batch_loss)
        avg_test_acc = sum(batch_acc) / len(batch_acc)
        y_true = np.concatenate(all_true) if all_true else np.empty(0, dtype=np.int16)
        y_pred = np.concatenate(all_pred) if all_pred else np.empty(0, dtype=np.int16)
        print(f"Client {self.idx} Test  =>                   \tAcc: {avg_test_acc:.3f} \tLoss: {avg_test_loss:.4f}")
        return avg_test_loss, avg_test_acc, y_true, y_pred


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    if args.preload_ram and args.num_workers > 0:
        print("[HINT] Đang bật --preload_ram với num_workers > 0; trên Windows nên dùng --num_workers 0 để tránh nhân bản RAM.")
    print(f"[INFO] Thiết bị huấn luyện: {device} | Seed: {args.seed} | Batch Size: {args.batch_size} | AMP (FP16): {args.amp} | Preload RAM: {args.preload_ram}")

    # 1. Khởi tạo MobileNetV2 đầy đủ và cắt tỉa bằng Torch-Pruning
    net_glob, pruning_stats = build_and_prune_full_mobilenetv2(
        num_classes=7,
        pruning_ratio=args.pruning_ratio,
        img_size=args.img_size,
        pretrained=args.pretrained,
        device=device,
    )
    print_pruning_summary("Federated Learning (FL)", pruning_stats, batch_size=args.batch_size)

    # 2. Tải dữ liệu HAM10000 và chia IID cho các Client
    dataset_train, dataset_test, dict_users, dict_users_test = load_ham10000_datasets(
        data_dir=args.data_dir,
        img_size=args.img_size,
        num_users=args.num_users,
        seed=args.seed,
        synthetic_test=args.synthetic_test,
        preload_ram=args.preload_ram,
    )

    net_glob.train()

    # Khởi tạo đối tượng LocalUpdate cho từng Client
    clients = {
        idx: LocalUpdate(
            idx=idx,
            lr=args.lr,
            device=device,
            dataset_train=dataset_train,
            dataset_test=dataset_test,
            idxs=dict_users[idx],
            idxs_test=dict_users_test[idx],
            local_ep=args.local_ep,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_amp=args.amp,
        )
        for idx in range(args.num_users)
    }

    loss_train_collect = []
    acc_train_collect = []
    loss_test_collect = []
    acc_test_collect = []
    epoch_times = []
    best_acc = -1.0
    best_round = -1
    peak_vram_mib = 0.0

    base_filename = get_experiment_base_filename("FL", pruning_stats, seed=args.seed, include_seed=False)
    ckpt_paths = get_checkpoint_paths(
        "FL",
        pruning_stats,
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed,
        include_seed=False,
    )
    start_epoch = 0
    if args.resume:
        ckpt = load_checkpoint(
            ckpt_paths["last"],
            device=device,
            algorithm_name="FL",
            pruning_stats=pruning_stats,
            seed=args.seed,
            reset_server_adam=False,
            legacy_ckpt_path=ckpt_paths["legacy"],
        )
        if ckpt is not None:
            net_glob.load_state_dict(ckpt["model_state"]["net_glob"])
            history = ckpt["history"]
            loss_train_collect = list(history["loss_train"])
            acc_train_collect = list(history["acc_train"])
            loss_test_collect = list(history["loss_test"])
            acc_test_collect = list(history["acc_test"])
            epoch_times = list(history["epoch_times"])
            best_acc = float(ckpt.get("best_acc", max(acc_test_collect) if acc_test_collect else -1.0))
            best_round = int(ckpt.get("best_round", (int(np.argmax(acc_test_collect)) + 1) if acc_test_collect else -1))
            peak_vram_mib = float(ckpt.get("peak_vram_mib", 0.0))
            start_epoch = int(ckpt["epoch"]) + 1
            print(f"[RESUME] Đã nạp checkpoint tại: {ckpt_paths['last']} (tiếp tục từ Round {start_epoch}/{args.epochs}, best_acc={best_acc:.3f}%)")
            if start_epoch >= args.epochs:
                print(f"[SKIP] Run FL (p={args.pruning_ratio}, seed={args.seed}) đã hoàn tất đủ {args.epochs} rounds. Bỏ qua sạch sẽ.")
                save_training_logs(
                    algorithm_name="FL",
                    pruning_stats=pruning_stats,
                    loss_train=loss_train_collect,
                    acc_train=acc_train_collect,
                    loss_test=loss_test_collect,
                    acc_test=acc_test_collect,
                    epoch_times=epoch_times,
                    output_dir=args.output_dir,
                    peak_vram_mb=peak_vram_mib if peak_vram_mib > 0 else None,
                    seed=args.seed,
                    include_seed=False,
                    reset_server_adam=False,
                    args_dict=vars(args),
                    write_excel=True,
                    verbose=True,
                )
                return
        else:
            print(f"[INFO] Không tìm thấy checkpoint tại '{ckpt_paths['last']}', bắt đầu huấn luyện mới từ Round 0.")

    # 3. Vòng lặp huấn luyện chính của Federated Learning (FL)
    for iter_round in range(start_epoch, args.epochs):
        t_start = time.time()
        w_locals = []
        loss_locals_train = []
        acc_locals_train = []
        loss_locals_test = []
        acc_locals_test = []
        round_y_true = []
        round_y_pred = []

        m = max(int(args.frac * args.num_users), 1)
        idxs_users = sorted(np.random.choice(range(args.num_users), m, replace=False))

        # Huấn luyện song song (mô phỏng) tại từng Client
        for idx in idxs_users:
            local = clients[idx]
            local_net = copy.deepcopy(net_glob).to(device)

            w, loss_train, acc_train = local.train(net=local_net)
            w_locals.append(w)
            loss_locals_train.append(loss_train)
            acc_locals_train.append(acc_train)

            del local_net

        # Tổng hợp trọng số toàn bộ mô hình bằng thuật toán FedAvg tại Server
        w_glob = FedAvg(w_locals)
        net_glob.load_state_dict(w_glob)

        # Đánh giá kiểm thử toàn cục trên tập Test của tất cả Client
        net_glob.eval()
        for idx in range(args.num_users):
            loss_test, acc_test, y_t, y_p = clients[idx].evaluate(net=net_glob)
            loss_locals_test.append(loss_test)
            acc_locals_test.append(acc_test)
            round_y_true.append(y_t)
            round_y_pred.append(y_p)

        # Tính trung bình Loss & Accuracy trên toàn bộ các Client trong vòng `iter_round`
        loss_avg_train = sum(loss_locals_train) / len(loss_locals_train)
        acc_avg_train = sum(acc_locals_train) / len(acc_locals_train)
        loss_avg_test = sum(loss_locals_test) / len(loss_locals_test)
        acc_avg_test = sum(acc_locals_test) / len(acc_locals_test)
        y_true_all = np.concatenate(round_y_true) if round_y_true else np.empty(0, dtype=np.int16)
        y_pred_all = np.concatenate(round_y_pred) if round_y_pred else np.empty(0, dtype=np.int16)

        loss_train_collect.append(loss_avg_train)
        acc_train_collect.append(acc_avg_train)
        loss_test_collect.append(loss_avg_test)
        acc_test_collect.append(acc_avg_test)

        vram_info = ""
        if torch.cuda.is_available():
            cur_peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
            peak_vram_mib = max(peak_vram_mib, cur_peak)
            vram_info = f" | Peak VRAM: {peak_vram_mib:.1f} MiB"

        print("\n====================== PERFORMANCE SUMMARY (FL) =========================")
        print(f" Train: Round {iter_round:3d}, Avg Accuracy {acc_avg_train:.3f}% | Avg Loss {loss_avg_train:.4f}")
        print(f" Test : Round {iter_round:3d}, Avg Accuracy {acc_avg_test:.3f}% | Avg Loss {loss_avg_test:.4f}{vram_info}")
        print("=========================================================================\n")

        w_locals.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        epoch_times.append(round(time.time() - t_start, 3))

        is_best = acc_avg_test > best_acc
        if is_best:
            best_acc = acc_avg_test
            best_round = iter_round + 1

        history_payload = {
            "loss_train": loss_train_collect,
            "acc_train": acc_train_collect,
            "loss_test": loss_test_collect,
            "acc_test": acc_test_collect,
            "epoch_times": epoch_times,
        }
        model_payload = {"net_glob": net_glob.state_dict()}

        save_checkpoint(
            ckpt_path=ckpt_paths["last"],
            epoch=iter_round,
            algorithm_name="FL",
            pruning_stats=pruning_stats,
            model_state=model_payload,
            history=history_payload,
            optimizer_state=None,
            seed=args.seed,
            reset_server_adam=False,
            best_acc=best_acc,
            best_round=best_round,
            peak_vram_mib=peak_vram_mib,
            args_dict=vars(args),
        )
        if is_best:
            save_checkpoint(
                ckpt_path=ckpt_paths["best"],
                epoch=iter_round,
                algorithm_name="FL",
                pruning_stats=pruning_stats,
                model_state=model_payload,
                history=history_payload,
                optimizer_state=None,
                seed=args.seed,
                reset_server_adam=False,
                best_acc=best_acc,
                best_round=best_round,
                peak_vram_mib=peak_vram_mib,
                args_dict=vars(args),
            )
            save_predictions_npz(args.output_dir, base_filename, "best", y_true_all, y_pred_all, iter_round + 1, acc_avg_test)

        if iter_round == args.epochs - 1:
            save_predictions_npz(args.output_dir, base_filename, "final", y_true_all, y_pred_all, iter_round + 1, acc_avg_test)

        # Cập nhật CSV atomic sau mỗi round để log luôn đồng bộ với last.pt
        save_training_logs(
            algorithm_name="FL",
            pruning_stats=pruning_stats,
            loss_train=loss_train_collect,
            acc_train=acc_train_collect,
            loss_test=loss_test_collect,
            acc_test=acc_test_collect,
            epoch_times=epoch_times,
            output_dir=args.output_dir,
            peak_vram_mb=peak_vram_mib if peak_vram_mib > 0 else None,
            seed=args.seed,
            include_seed=False,
            reset_server_adam=False,
            args_dict=vars(args),
            write_excel=(iter_round == args.epochs - 1),
            verbose=(iter_round == args.epochs - 1),
        )

    print("[SUCCESS] Đã hoàn tất huấn luyện và lưu kết quả Federated Learning (FL)!")


if __name__ == "__main__":
    main()