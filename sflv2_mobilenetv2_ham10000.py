# ==============================================================================
# SFLV2_MobileNetV2_HAM10000.py
# Triển khai SplitFedV2 (SFLV2) trên tập dữ liệu HAM10000 với mô hình
# MobileNetV2 kết hợp cắt tỉa cấu trúc Torch-Pruning.
# Đã tối ưu chống tràn bộ nhớ (Anti-OOM) cho GPU Laptop 4GB VRAM (RTX 500 Ada)
# và tận dụng đa luồng CPU (Intel Core Ultra 7 155H).
#
# Điểm khác biệt cốt lõi của SFLV2 so với SFLV1 (theo bài báo AAAI 2022 & repo gốc của Chandra Thapa):
# - Các Client vẫn huấn luyện trên phần mạng `MobileNetV2_client_side` đã tỉa.
# - Phía Server CHỈ DUY TRÌ 1 MÔ HÌNH TOÀN CỤC DUY NHẤT (`net_glob_server`), cập nhật
#   trực tiếp nối tiếp qua Smashed Data của từng Client (không chia bản sao Server).
# - Cuối mỗi vòng (Global Epoch), CHỈ thực hiện `FedAvg` cho phía Client:
#   + `w_glob_client = FedAvg(w_locals_client)`
#   + Không dùng `FedAvg` cho phía Server.
# ==============================================================================

import argparse
import copy
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from dataset import DatasetSplit, load_ham10000_datasets
from models_pruned import build_and_prune_split_mobilenetv2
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
        description="SplitFedV2 (SFLV2) với MobileNetV2 + Torch-Pruning trên HAM10000 (Tối ưu cho 4GB VRAM)"
    )
    parser.add_argument("--pruning_ratio", type=float, default=0.3,
                        help="Tỉ lệ cắt tỉa kênh bằng Torch-Pruning (VD: 0.0, 0.2, 0.3, 0.5)")
    parser.add_argument("--cut_layer", type=int, default=4,
                        help="Vị trí cắt MobileNetV2.features (mặc định: 4)")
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
                        help="Tốc độ học (Learning Rate, mặc định: 0.0001)")
    parser.add_argument("--img_size", type=int, default=64,
                        help="Kích thước ảnh resize (mặc định: 64)")
    parser.add_argument("--num_workers", type=int, default=2,
                        help="Số luồng CPU đọc ảnh cho DataLoader (khuyên dùng 2-4 trên Core Ultra 7 155H)")
    parser.add_argument("--amp", action="store_true",
                        help="Bật Mixed Precision FP16 (AMP) để tăng tốc và tiết kiệm 40% VRAM GPU")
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
    parser.add_argument("--reset_server_adam", action="store_true",
                        help="Ablation SFLV2-ResetAdam: khởi tạo lại optimizer_server ngay trước vòng lặp mini-batch của từng client (khớp nhịp 13 bước của SFLV1)")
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
# Lớp Client trong SFLV2
# ==============================================================================

class Client(object):
    def __init__(self, idx, lr, device, dataset_train, dataset_test, idxs, idxs_test, local_ep, batch_size, num_workers=2, use_amp=False):
        self.idx = idx
        self.device = device
        self.lr = lr
        self.local_ep = local_ep
        self.use_amp = use_amp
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

    def train(self, net_client, net_server, optimizer_server, criterion):
        """
        SFLV2: Client `idx` gửi Smashed Data lên mô hình Server toàn cục duy nhất
        `net_glob_server`, cập nhật trực tiếp nối tiếp qua các Client.
        """
        net_client.train()
        net_server.train()
        optimizer_client = torch.optim.Adam(net_client.parameters(), lr=self.lr)

        last_epoch_loss = 0.0
        last_epoch_acc = 0.0

        for l_epoch_count in range(self.local_ep):
            batch_loss = []
            batch_acc = []
            for images, labels in self.ldr_train:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                optimizer_client.zero_grad(set_to_none=True)
                optimizer_server.zero_grad(set_to_none=True)

                # 1. Forward qua Client
                with get_autocast(self.use_amp, images.is_cuda):
                    fx = net_client(images)
                client_fx = fx.clone().detach().float().requires_grad_(True)

                # 2. Forward trên mô hình Server duy nhất
                with get_autocast(self.use_amp, labels.is_cuda):
                    fx_server = net_server(client_fx)
                    loss = criterion(fx_server, labels)

                acc = calculate_accuracy(fx_server.detach(), labels)
                batch_loss.append(loss.item())
                batch_acc.append(acc.item())

                # 3. Backward Server & cập nhật trực tiếp Server
                loss.backward()
                dfx_client = client_fx.grad.clone().detach()
                optimizer_server.step()
                optimizer_server.zero_grad(set_to_none=True)

                # 4. Backward Client với dfx từ Server trả về
                fx.backward(dfx_client.to(fx.dtype))
                optimizer_client.step()
                optimizer_client.zero_grad(set_to_none=True)

            last_epoch_loss = sum(batch_loss) / len(batch_loss) if batch_loss else 0.0
            last_epoch_acc = sum(batch_acc) / len(batch_acc) if batch_acc else 0.0

        w_client = {k: v.detach().clone() for k, v in net_client.state_dict().items()}
        return w_client, last_epoch_acc, last_epoch_loss

    def evaluate(self, net_client, net_server, criterion):
        """
        SFLV2: Đánh giá trên tập dữ liệu kiểm thử (Test) của Client với mô hình toàn cục.
        """
        net_client.eval()
        net_server.eval()
        batch_loss = []
        batch_acc = []
        all_true = []
        all_pred = []

        with torch.no_grad():
            for images, labels in self.ldr_test:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                with get_autocast(self.use_amp, images.is_cuda):
                    fx_client = net_client(images)
                    fx_server = net_server(fx_client)
                    loss = criterion(fx_server, labels)

                acc = calculate_accuracy(fx_server, labels)
                preds = fx_server.argmax(dim=1)
                batch_loss.append(loss.item())
                batch_acc.append(acc.item())
                all_true.append(labels.detach().cpu().numpy().astype(np.int16))
                all_pred.append(preds.detach().cpu().numpy().astype(np.int16))

        avg_loss = sum(batch_loss) / len(batch_loss) if batch_loss else 0.0
        avg_acc = sum(batch_acc) / len(batch_acc) if batch_acc else 0.0
        y_true = np.concatenate(all_true) if all_true else np.empty(0, dtype=np.int16)
        y_pred = np.concatenate(all_pred) if all_pred else np.empty(0, dtype=np.int16)
        return avg_acc, avg_loss, y_true, y_pred


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    if args.preload_ram and args.num_workers > 0:
        print("[HINT] Đang bật --preload_ram với num_workers > 0; trên Windows nên dùng --num_workers 0 để tránh nhân bản RAM.")

    algo_name = "SFLV2_ResetAdam" if args.reset_server_adam else "SFLV2"
    display_name = "SplitFedV2-ResetAdam (SFLV2_ResetAdam)" if args.reset_server_adam else "SplitFedV2 (SFLV2)"
    include_seed = bool(args.reset_server_adam)

    print(
        f"[INFO] Thiết bị huấn luyện: {device} | Alg: {algo_name} | Seed: {args.seed} | "
        f"Batch Size: {args.batch_size} | AMP (FP16): {args.amp} | Preload RAM: {args.preload_ram} | "
        f"ResetServerAdam: {args.reset_server_adam}"
    )

    # 1. Khởi tạo MobileNetV2, cắt tỉa bằng Torch-Pruning TRƯỚC khi gửi xuống Client
    net_glob_client, net_glob_server, pruning_stats = build_and_prune_split_mobilenetv2(
        num_classes=7,
        pruning_ratio=args.pruning_ratio,
        cut_layer=args.cut_layer,
        img_size=args.img_size,
        pretrained=args.pretrained,
        prune_cut_boundary=True,
        device=device,
    )
    print_pruning_summary(display_name, pruning_stats, batch_size=args.batch_size)

    # 2. Tải dữ liệu HAM10000 và chia IID cho các Client
    dataset_train, dataset_test, dict_users, dict_users_test = load_ham10000_datasets(
        data_dir=args.data_dir,
        img_size=args.img_size,
        num_users=args.num_users,
        seed=args.seed,
        synthetic_test=args.synthetic_test,
        preload_ram=args.preload_ram,
    )

    # 3. SFLV2: Chỉ duy trì 1 mô hình Server toàn cục duy nhất
    net_glob_client.train()
    net_glob_server.train()

    optimizer_server = torch.optim.Adam(net_glob_server.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    clients = {
        idx: Client(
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

    base_filename = get_experiment_base_filename(
        algo_name, pruning_stats, seed=args.seed, include_seed=include_seed
    )
    ckpt_paths = get_checkpoint_paths(
        algo_name,
        pruning_stats,
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed,
        include_seed=include_seed,
    )
    start_epoch = 0
    if args.resume:
        ckpt = load_checkpoint(
            ckpt_paths["last"],
            device=device,
            algorithm_name=algo_name,
            pruning_stats=pruning_stats,
            seed=args.seed,
            reset_server_adam=args.reset_server_adam,
            legacy_ckpt_path=ckpt_paths["legacy"],
        )
        if ckpt is not None:
            net_glob_client.load_state_dict(ckpt["model_state"]["net_glob_client"])
            net_glob_server.load_state_dict(ckpt["model_state"]["net_glob_server"])
            if (
                not args.reset_server_adam
                and ckpt.get("optimizer_state")
                and "optimizer_server" in ckpt["optimizer_state"]
            ):
                optimizer_server.load_state_dict(ckpt["optimizer_state"]["optimizer_server"])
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
                print(f"[SKIP] Run {algo_name} (p={args.pruning_ratio}, cut={args.cut_layer}, seed={args.seed}) đã hoàn tất đủ {args.epochs} rounds. Bỏ qua sạch sẽ.")
                save_training_logs(
                    algorithm_name=algo_name,
                    pruning_stats=pruning_stats,
                    loss_train=loss_train_collect,
                    acc_train=acc_train_collect,
                    loss_test=loss_test_collect,
                    acc_test=acc_test_collect,
                    epoch_times=epoch_times,
                    output_dir=args.output_dir,
                    peak_vram_mb=peak_vram_mib if peak_vram_mib > 0 else None,
                    seed=args.seed,
                    include_seed=include_seed,
                    reset_server_adam=args.reset_server_adam,
                    args_dict=vars(args),
                    write_excel=True,
                    verbose=True,
                )
                return
        else:
            print(f"[INFO] Không tìm thấy checkpoint tại '{ckpt_paths['last']}', bắt đầu huấn luyện mới từ Round 0.")

    # 4. Vòng lặp huấn luyện chính của SFLV2
    for iter_round in range(start_epoch, args.epochs):
        t_start = time.time()
        m = max(int(args.frac * args.num_users), 1)
        # Sắp xếp danh sách Client theo thứ tự tăng dần để log chạy trực quan, ngăn nắp
        idxs_users = sorted(np.random.choice(range(args.num_users), m, replace=False))

        w_locals_client = []
        train_accs = []
        train_losses = []

        # SFLV2: Các Client huấn luyện tuần tự trên cùng mô hình Server duy nhất
        for idx in idxs_users:
            local = clients[idx]
            client_net = copy.deepcopy(net_glob_client).to(device)

            # Ablation SFLV2-ResetAdam: khởi tạo lại optimizer_server ngay trước vòng mini-batch của từng client
            if args.reset_server_adam:
                optimizer_server = torch.optim.Adam(net_glob_server.parameters(), lr=args.lr)

            w_client, acc_tr, loss_tr = local.train(
                net_client=client_net,
                net_server=net_glob_server,
                optimizer_server=optimizer_server,
                criterion=criterion,
            )
            w_locals_client.append(w_client)
            train_accs.append(acc_tr)
            train_losses.append(loss_tr)

            print(f"Client {idx} Train => Local Epoch: {args.local_ep - 1} \tAcc: {acc_tr:.3f} \tLoss: {loss_tr:.4f}")
            del client_net

        # SFLV2: CHỈ FedAvg phía Client, mô hình Server giữ nguyên cập nhật liên tục
        w_glob_client = FedAvg(w_locals_client)
        net_glob_client.load_state_dict(w_glob_client)

        # Đánh giá trên tập Test sau khi tổng hợp mô hình Client toàn cục
        test_accs = []
        test_losses = []
        round_y_true = []
        round_y_pred = []
        for idx in idxs_users:
            acc_te, loss_te, y_t, y_p = clients[idx].evaluate(
                net_client=net_glob_client,
                net_server=net_glob_server,
                criterion=criterion,
            )
            test_accs.append(acc_te)
            test_losses.append(loss_te)
            round_y_true.append(y_t)
            round_y_pred.append(y_p)
            print(f"Client {idx} Test  =>                   \tAcc: {acc_te:.3f} \tLoss: {loss_te:.4f}")

        round_train_acc = sum(train_accs) / len(train_accs) if train_accs else 0.0
        round_train_loss = sum(train_losses) / len(train_losses) if train_losses else 0.0
        round_test_acc = sum(test_accs) / len(test_accs) if test_accs else 0.0
        round_test_loss = sum(test_losses) / len(test_losses) if test_losses else 0.0
        y_true_all = np.concatenate(round_y_true) if round_y_true else np.empty(0, dtype=np.int16)
        y_pred_all = np.concatenate(round_y_pred) if round_y_pred else np.empty(0, dtype=np.int16)

        loss_train_collect.append(round_train_loss)
        acc_train_collect.append(round_train_acc)
        loss_test_collect.append(round_test_loss)
        acc_test_collect.append(round_test_acc)
        epoch_times.append(round(time.time() - t_start, 3))

        vram_info = ""
        if torch.cuda.is_available():
            cur_peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
            peak_vram_mib = max(peak_vram_mib, cur_peak)
            vram_info = f" | Peak VRAM: {peak_vram_mib:.1f} MiB"

        is_best = round_test_acc > best_acc
        if is_best:
            best_acc = round_test_acc
            best_round = iter_round + 1

        history_payload = {
            "loss_train": loss_train_collect,
            "acc_train": acc_train_collect,
            "loss_test": loss_test_collect,
            "acc_test": acc_test_collect,
            "epoch_times": epoch_times,
        }
        model_payload = {
            "net_glob_client": net_glob_client.state_dict(),
            "net_glob_server": net_glob_server.state_dict(),
        }
        opt_payload = None if args.reset_server_adam else {"optimizer_server": optimizer_server.state_dict()}

        save_checkpoint(
            ckpt_path=ckpt_paths["last"],
            epoch=iter_round,
            algorithm_name=algo_name,
            pruning_stats=pruning_stats,
            model_state=model_payload,
            history=history_payload,
            optimizer_state=opt_payload,
            seed=args.seed,
            reset_server_adam=args.reset_server_adam,
            best_acc=best_acc,
            best_round=best_round,
            peak_vram_mib=peak_vram_mib,
            args_dict=vars(args),
        )
        if is_best:
            save_checkpoint(
                ckpt_path=ckpt_paths["best"],
                epoch=iter_round,
                algorithm_name=algo_name,
                pruning_stats=pruning_stats,
                model_state=model_payload,
                history=history_payload,
                optimizer_state=opt_payload,
                seed=args.seed,
                reset_server_adam=args.reset_server_adam,
                best_acc=best_acc,
                best_round=best_round,
                peak_vram_mib=peak_vram_mib,
                args_dict=vars(args),
            )
            save_predictions_npz(args.output_dir, base_filename, "best", y_true_all, y_pred_all, iter_round + 1, round_test_acc)

        if iter_round == args.epochs - 1:
            save_predictions_npz(args.output_dir, base_filename, "final", y_true_all, y_pred_all, iter_round + 1, round_test_acc)

        save_training_logs(
            algorithm_name=algo_name,
            pruning_stats=pruning_stats,
            loss_train=loss_train_collect,
            acc_train=acc_train_collect,
            loss_test=loss_test_collect,
            acc_test=acc_test_collect,
            epoch_times=epoch_times,
            output_dir=args.output_dir,
            peak_vram_mb=peak_vram_mib if peak_vram_mib > 0 else None,
            seed=args.seed,
            include_seed=include_seed,
            reset_server_adam=args.reset_server_adam,
            args_dict=vars(args),
            write_excel=(iter_round == args.epochs - 1),
            verbose=(iter_round == args.epochs - 1),
        )

        w_locals_client.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(f"\n====================== PERFORMANCE SUMMARY ({algo_name}) ======================")
        print(f" Train: Round {iter_round:3d}, Avg Accuracy {round_train_acc:.3f}% | Avg Loss {round_train_loss:.4f}")
        print(f" Test : Round {iter_round:3d}, Avg Accuracy {round_test_acc:.3f}% | Avg Loss {round_test_loss:.4f}{vram_info}")
        print("=========================================================================\n")

    print(f"[SUCCESS] Đã hoàn tất huấn luyện và lưu kết quả {algo_name}!")


if __name__ == "__main__":
    main()