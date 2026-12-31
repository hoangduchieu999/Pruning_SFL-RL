# ==============================================================================
# models_pruned.py
# Khởi tạo MobileNetV2, cắt tỉa cấu trúc (Structural Channel Pruning) bằng
# thư viện Torch-Pruning (DepGraph) tại bước khởi tạo, sau đó tách mô hình
# thành MobileNetV2_client_side và MobileNetV2_server_side cho SFLV1 & SFLV2.
# Hỗ trợ tự động nhận diện thư mục `torch_pruning` tải trực tiếp từ GitHub về.
# ==============================================================================

import copy
import os
import sys
import torch
import torch.nn as nn
from torchvision import models

# ==============================================================================
# Tự động nhận diện đường dẫn thư mục `torch_pruning`
# Hỗ trợ cả 3 trường hợp người dùng đặt folder trong project:
# 1. Thư mục repo/archive lồng: torch_pruning/torch_pruning/__init__.py
# 2. Thư mục git clone chuẩn: Torch-Pruning/torch_pruning/__init__.py
# 3. Thư mục package trực tiếp: torch_pruning/__init__.py
# Đồng thời xử lý triệt để lỗi Python tự nhận diện folder ngoài thành namespace rỗng.
# ==============================================================================
current_dir = os.path.dirname(os.path.abspath(__file__))

tp_repo_candidates = [
    os.path.join(current_dir, "torch_pruning"),
    os.path.join(current_dir, "Torch-Pruning"),
]

for candidate in tp_repo_candidates:
    # Nếu candidate là thư mục repo chứa thư mục con `torch_pruning/__init__.py`
    if os.path.isfile(os.path.join(candidate, "torch_pruning", "__init__.py")):
        if candidate in sys.path:
            sys.path.remove(candidate)
        sys.path.insert(0, candidate)
        break
else:
    # Nếu thư mục `torch_pruning/__init__.py` nằm trực tiếp ngay trong project
    if os.path.isfile(os.path.join(current_dir, "torch_pruning", "__init__.py")):
        if current_dir in sys.path:
            sys.path.remove(current_dir)
        sys.path.insert(0, current_dir)

# Nếu module torch_pruning trước đó bị import nhầm thành namespace package rỗng (không có __file__ hoặc thiếu utils/pruner)
if "torch_pruning" in sys.modules:
    mod = sys.modules["torch_pruning"]
    if not hasattr(mod, "__file__") or mod.__file__ is None or not hasattr(mod, "utils"):
        del sys.modules["torch_pruning"]

try:
    import torch_pruning as tp
    if not hasattr(tp, "utils") or not hasattr(tp, "pruner"):
        raise AttributeError("Module 'torch_pruning' được nạp nhưng thiếu module con 'utils' hoặc 'pruner'.")
except Exception as e:
    raise ImportError(
        f"Lỗi khi nạp thư viện 'torch_pruning': {e}\n"
        "Hãy đảm bảo thư mục chứa 'torch_pruning/__init__.py' hợp lệ hoặc cài đặt qua pip:\n"
        "  pip install torch-pruning\n"
        "hoặc đặt thư mục Torch-Pruning (chứa torch_pruning/) ngay cạnh models_pruned.py."
    ) from e



def _create_base_mobilenet_v2(num_classes=7, pretrained=False):
    """
    Khởi tạo mô hình MobileNetV2 từ torchvision.models (hỗ trợ cả chuẩn API
    cũ `pretrained=` và chuẩn API mới `weights=` của Torchvision).
    """
    try:
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
    except AttributeError:
        model = models.mobilenet_v2(pretrained=pretrained)

    # Thay tầng phân loại cuối (1000 lớp ImageNet -> 7 lớp HAM10000)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


class MobileNetV2_client_side(nn.Module):
    """
    Phần mạng phía Client của MobileNetV2 (từ đầu đến `cut_layer`).
    Nhận ảnh đầu vào X [B, 3, H, W] và xuất ra Smashed Data `fx_client`.
    """
    def __init__(self, client_features: nn.Sequential):
        super(MobileNetV2_client_side, self).__init__()
        self.features = client_features

    def forward(self, x):
        fx_client = self.features(x)
        return fx_client


class MobileNetV2_server_side(nn.Module):
    """
    Phần mạng phía Server của MobileNetV2 (từ `cut_layer` đến tầng phân loại 7 lớp).
    Nhận Smashed Data `fx_client` từ Client và xuất ra logits dự đoán `fx_server`.
    """
    def __init__(self, server_features: nn.Sequential, classifier: nn.Sequential):
        super(MobileNetV2_server_side, self).__init__()
        self.features = server_features
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = classifier

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        fx_server = self.classifier(x)
        return fx_server


def build_and_prune_split_mobilenetv2(
    num_classes=7,
    pruning_ratio=0.3,
    cut_layer=4,
    img_size=64,
    pretrained=False,
    prune_cut_boundary=True,
    device="cpu",
):
    """
    Quy trình 3 bước chuẩn cho SplitFed + Torch-Pruning:
    1. Khởi tạo MobileNetV2 đầy đủ (7 lớp cho HAM10000).
    2. Nếu `pruning_ratio > 0.0`, dùng `Torch-Pruning` (MagnitudePruner + DepGraph)
       để cắt bỏ vật lý các kênh dư thừa trên toàn mô hình trước khi phân phối.
       Mô hình sau khi tỉa sẽ trở thành mô hình gốc duy nhất.
    3. Tách mô hình đã tỉa tại `cut_layer` thành `net_glob_client` và `net_glob_server`
       để đảm bảo chiều kênh tại Cut Layer và trong `FedAvg` luôn khớp 100%.

    Tham số:
        - num_classes (int): Số lớp phân loại (7 cho HAM10000).
        - pruning_ratio (float): Tỉ lệ cắt tỉa kênh (0.0 = giữ nguyên MobileNetV2 gốc,
          0.3 = cắt 30% số kênh, 0.5 = cắt 50% số kênh).
        - cut_layer (int): Vị trí cắt trong `model.features` (từ 1 đến 18, mặc định 4).
        - img_size (int): Kích thước ảnh đầu vào (mặc định 64x64 giống repo gốc).
        - pretrained (bool): Dùng trọng số pretrained ImageNet trước khi tỉa hay không.
        - prune_cut_boundary (bool): Nếu True, cho phép tỉa cả số kênh tại Cut Layer
          để giảm trực tiếp kích thước Smashed Data truyền qua mạng.
        - device (str/torch.device): Thiết bị thực thi ('cuda' hoặc 'cpu').
    """
    if not (1 <= cut_layer < 19):
        raise ValueError(f"cut_layer cho MobileNetV2 phải nằm trong khoảng [1, 18], nhận được: {cut_layer}")
    if not (0.0 <= pruning_ratio < 0.9):
        raise ValueError(f"pruning_ratio phải nằm trong khoảng [0.0, 0.9), nhận được: {pruning_ratio}")

    # Bước 1: Khởi tạo mô hình MobileNetV2 gốc
    full_model = _create_base_mobilenet_v2(num_classes=num_classes, pretrained=pretrained)
    full_model.eval()

    example_inputs = torch.randn(1, 3, img_size, img_size)
    base_macs, base_params = tp.utils.count_ops_and_params(full_model, example_inputs)

    # Bước 2: Cắt tỉa cấu trúc (Structural Pruning) bằng Torch-Pruning nếu pruning_ratio > 0
    if pruning_ratio > 0.0:
        # Tương thích chuẩn đánh giá tầm quan trọng kênh
        if hasattr(tp.importance, "GroupMagnitudeImportance"):
            imp = tp.importance.GroupMagnitudeImportance(p=2)
        else:
            imp = tp.importance.MagnitudeImportance(p=2)

        # Không bao giờ tỉa tầng Linear đầu ra cuối cùng (phải giữ nguyên 7 lớp bệnh HAM10000)
        ignored_layers = [full_model.classifier[1]]
        if not prune_cut_boundary:
            ignored_layers.append(full_model.features[cut_layer - 1])

        # Sử dụng BasePruner (khuyến nghị cho Torch-Pruning v1.x) hoặc MagnitudePruner (alias)
        PrunerClass = getattr(tp.pruner, "BasePruner", None) or getattr(tp.pruner, "MagnitudePruner", None)
        if PrunerClass is None:
            raise AttributeError("Không tìm thấy BasePruner hoặc MagnitudePruner trong tp.pruner.")

        # Hỗ trợ tương thích cả tham số `pruning_ratio` (Torch-Pruning mới) và `ch_sparsity` (bản cũ)
        try:
            pruner = PrunerClass(
                full_model,
                example_inputs=example_inputs,
                importance=imp,
                iterative_steps=1,
                pruning_ratio=pruning_ratio,
                ignored_layers=ignored_layers,
            )
        except TypeError:
            pruner = PrunerClass(
                full_model,
                example_inputs=example_inputs,
                importance=imp,
                iterative_steps=1,
                ch_sparsity=pruning_ratio,
                ignored_layers=ignored_layers,
            )
        pruner.step()

    pruned_macs, pruned_params = tp.utils.count_ops_and_params(full_model, example_inputs)

    # Bước 3: Tách mô hình đã tỉa thành Client-side và Server-side tại `cut_layer`
    client_layers = nn.Sequential(*list(full_model.features.children())[:cut_layer])
    server_layers = nn.Sequential(*list(full_model.features.children())[cut_layer:])
    classifier_layers = copy.deepcopy(full_model.classifier)

    net_glob_client = MobileNetV2_client_side(client_layers).to(device)
    net_glob_server = MobileNetV2_server_side(server_layers, classifier_layers).to(device)

    # Đo thông số chi tiết của riêng Client, Server và Smashed Data tại Cut Layer
    net_glob_client.eval()
    net_glob_server.eval()
    with torch.no_grad():
        dummy_x = example_inputs.to(device)
        dummy_smashed = net_glob_client(dummy_x)
        _ = net_glob_server(dummy_smashed)
        client_macs, _ = tp.utils.count_ops_and_params(net_glob_client, dummy_x)
        server_macs, _ = tp.utils.count_ops_and_params(net_glob_server, dummy_smashed)

    client_params = sum(p.numel() for p in net_glob_client.parameters())
    server_params = sum(p.numel() for p in net_glob_server.parameters())
    smashed_shape = tuple(int(d) for d in dummy_smashed.shape[1:])  # (C_cut, H_cut, W_cut)
    smashed_kb_per_sample = (dummy_smashed.numel() * 4) / 1024.0  # float32 = 4 bytes

    pruning_stats = {
        "pruning_ratio": pruning_ratio,
        "cut_layer": cut_layer,
        "base_params": int(base_params),
        "pruned_params": int(pruned_params),
        "params_reduction_pct": round((1.0 - pruned_params / base_params) * 100.0, 2),
        "base_macs": int(base_macs),
        "pruned_macs": int(pruned_macs),
        "macs_reduction_pct": round((1.0 - pruned_macs / base_macs) * 100.0, 2),
        "client_params": int(client_params),
        "server_params": int(server_params),
        "client_param_fraction_beta": round(client_params / max(1, (client_params + server_params)), 4),
        "client_macs": int(client_macs),
        "server_macs": int(server_macs),
        "client_mac_fraction_beta": round(client_macs / max(1, (client_macs + server_macs)), 4),
        "smashed_data_shape": smashed_shape,
        "C_cut": int(smashed_shape[0]),
        "H_cut": int(smashed_shape[1]),
        "W_cut": int(smashed_shape[2]),
        "smashed_kb_per_sample": round(smashed_kb_per_sample, 2),
    }

    return net_glob_client, net_glob_server, pruning_stats


def build_and_prune_full_mobilenetv2(
    num_classes=7,
    pruning_ratio=0.3,
    img_size=64,
    pretrained=False,
    device="cpu",
):
    """
    Khởi tạo và cắt tỉa toàn bộ mô hình MobileNetV2 cho Federated Learning (FL).
    Trong FL, Client giữ toàn bộ mạng MobileNetV2, không có Cut Layer hay Smashed Data.
    """
    if not (0.0 <= pruning_ratio < 0.9):
        raise ValueError(f"pruning_ratio phải nằm trong khoảng [0.0, 0.9), nhận được: {pruning_ratio}")

    full_model = _create_base_mobilenet_v2(num_classes=num_classes, pretrained=pretrained)
    full_model.eval()

    example_inputs = torch.randn(1, 3, img_size, img_size)
    base_macs, base_params = tp.utils.count_ops_and_params(full_model, example_inputs)

    if pruning_ratio > 0.0:
        if hasattr(tp.importance, "GroupMagnitudeImportance"):
            imp = tp.importance.GroupMagnitudeImportance(p=2)
        else:
            imp = tp.importance.MagnitudeImportance(p=2)

        ignored_layers = [full_model.classifier[1]]

        PrunerClass = getattr(tp.pruner, "BasePruner", None) or getattr(tp.pruner, "MagnitudePruner", None)
        if PrunerClass is None:
            raise AttributeError("Không tìm thấy BasePruner hoặc MagnitudePruner trong tp.pruner.")

        try:
            pruner = PrunerClass(
                full_model,
                example_inputs=example_inputs,
                importance=imp,
                iterative_steps=1,
                pruning_ratio=pruning_ratio,
                ignored_layers=ignored_layers,
            )
        except TypeError:
            pruner = PrunerClass(
                full_model,
                example_inputs=example_inputs,
                importance=imp,
                iterative_steps=1,
                ch_sparsity=pruning_ratio,
                ignored_layers=ignored_layers,
            )
        pruner.step()

    pruned_macs, pruned_params = tp.utils.count_ops_and_params(full_model, example_inputs)
    full_model = full_model.to(device)

    pruning_stats = {
        "pruning_ratio": pruning_ratio,
        "cut_layer": "None (Full Model)",
        "base_params": int(base_params),
        "pruned_params": int(pruned_params),
        "params_reduction_pct": round((1.0 - pruned_params / base_params) * 100.0, 2),
        "base_macs": int(base_macs),
        "pruned_macs": int(pruned_macs),
        "macs_reduction_pct": round((1.0 - pruned_macs / base_macs) * 100.0, 2),
        "client_params": int(pruned_params),
        "server_params": 0,
        "client_param_fraction_beta": 1.0,
        "client_macs": int(pruned_macs),
        "server_macs": 0,
        "client_mac_fraction_beta": 1.0,
        "smashed_data_shape": "None",
        "C_cut": 0,
        "H_cut": 0,
        "W_cut": 0,
        "smashed_kb_per_sample": 0.0,
    }

    return full_model, pruning_stats