# ==============================================================================
# dataset.py
# Xử lý tập dữ liệu HAM10000 và chia dữ liệu IID cho các Client
# Tương thích với cấu trúc gốc của:
# chandra2thapa/SplitFed-When-Federated-Learning-Meets-Split-Learning
# ==============================================================================

import os
from glob import glob
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class SkinData(Dataset):
    """
    Custom Dataset đọc ảnh nội soi da liễu HAM10000 từ DataFrame.
    Giữ nguyên logic chuẩn của repo SplitFed gốc, hỗ trợ tùy chọn `preload_ram=True`
    để nạp sẵn ảnh RGB đã resize (img_size x img_size) vào RAM trước bước random augmentation.
    """
    def __init__(self, df, transform=None, preload_ram=False, img_size=64):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.preload_ram = bool(preload_ram)
        self.img_size = int(img_size)
        self.labels = self.df['target'].astype(np.int64).to_numpy()
        self.cached_images = None

        if self.preload_ram:
            n_imgs = len(self.df)
            buf = np.empty((n_imgs, self.img_size, self.img_size, 3), dtype=np.uint8)
            resample_bilinear = getattr(Image, "Resampling", Image).BILINEAR
            for i, img_path in enumerate(self.df['path']):
                with Image.open(img_path) as im:
                    im_rgb = im.convert('RGB')
                    if im_rgb.size != (self.img_size, self.img_size):
                        im_rgb = im_rgb.resize((self.img_size, self.img_size), resample_bilinear)
                    buf[i] = np.asarray(im_rgb, dtype=np.uint8)
            self.cached_images = buf
            ram_mb = buf.nbytes / (1024.0 ** 2)
            print(f"[INFO] Đã preload {n_imgs} ảnh ({self.img_size}x{self.img_size} RGB) lên RAM ({ram_mb:.1f} MiB).")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        if self.cached_images is not None:
            X = Image.fromarray(self.cached_images[index])
        else:
            img_path = self.df['path'].iloc[index]
            with Image.open(img_path) as im:
                X = im.convert('RGB')
        y = torch.tensor(int(self.labels[index]), dtype=torch.long)

        if self.transform:
            X = self.transform(X)

        return X, y


class SyntheticHAM10000(Dataset):
    """
    Dataset giả lập (dùng khi chạy --synthetic_test để kiểm tra luồng code
    SFLV1/SFLV2 + Torch-Pruning ngay lập tức khi chưa tải xong 2.5GB ảnh thật).
    """
    def __init__(self, num_samples=500, img_size=64, num_classes=7, seed=1234):
        rng = np.random.RandomState(seed)
        self.images = torch.from_numpy(
            rng.randn(num_samples, 3, img_size, img_size).astype(np.float32)
        )
        self.labels = torch.from_numpy(
            rng.randint(0, num_classes, size=(num_samples,)).astype(np.int64)
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.images[index], self.labels[index]


class DatasetSplit(Dataset):
    """
    Bọc tập con dữ liệu của từng Client theo danh sách chỉ số (idxs).
    """
    def __init__(self, dataset, idxs):
        self.dataset = dataset
        self.idxs = [int(i) for i in idxs]

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        image, label = self.dataset[self.idxs[item]]
        return image, label


def dataset_iid(dataset, num_users):
    """
    Chia đều tập dữ liệu theo phân phối IID cho `num_users` client.
    Đã khắc phục lỗi ép kiểu set() trên NumPy/Python mới nhưng giữ nguyên logic gốc.
    """
    num_items = int(len(dataset) / num_users)
    dict_users = {}
    all_idxs = [i for i in range(len(dataset))]
    for i in range(num_users):
        chosen = np.random.choice(all_idxs, num_items, replace=False)
        dict_users[i] = set(chosen.tolist())
        all_idxs = list(set(all_idxs) - dict_users[i])
    return dict_users


def get_transforms(img_size=64):
    """
    Khởi tạo phép biến đổi ảnh (Augmentation & Normalization) giống hệt repo gốc.
    """
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transforms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    test_transforms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    return train_transforms, test_transforms


def load_ham10000_datasets(data_dir="data", img_size=64, num_users=5, seed=1234, synthetic_test=False, preload_ram=False):
    """
    Đọc HAM10000_metadata.csv, ghép đường dẫn ảnh, chia 80% Train / 20% Test
    và phân phối IID cho `num_users` client.
    """
    train_transforms, test_transforms = get_transforms(img_size=img_size)

    if synthetic_test:
        print("[INFO] Đang chạy chế độ --synthetic_test (dữ liệu giả lập kiểm thử luồng SFL + Pruning)...")
        dataset_train = SyntheticHAM10000(num_samples=640, img_size=img_size, num_classes=7, seed=seed)
        dataset_test = SyntheticHAM10000(num_samples=160, img_size=img_size, num_classes=7, seed=seed + 1)
        dict_users = dataset_iid(dataset_train, num_users)
        dict_users_test = dataset_iid(dataset_test, num_users)
        return dataset_train, dataset_test, dict_users, dict_users_test

    csv_candidates = [
        os.path.join(data_dir, "HAM10000_metadata.csv"),
        os.path.join("data", "HAM10000_metadata.csv"),
        os.path.join(data_dir, "HAM10000", "HAM10000_metadata.csv"),
        os.path.join("data", "HAM10000", "HAM10000_metadata.csv"),
    ]
    csv_path = None
    for candidate in csv_candidates:
        if os.path.exists(candidate):
            csv_path = candidate
            data_dir = os.path.dirname(candidate)
            break

    if csv_path is None:
        raise FileNotFoundError(
            f"Không tìm thấy file 'HAM10000_metadata.csv' trong '{data_dir}/' hoặc 'data/'. "
            f"Hãy đặt file HAM10000_metadata.csv vào thư mục 'data/', "
            f"hoặc thêm cờ --synthetic_test để chạy kiểm thử luồng code."
        )

    df = pd.read_csv(csv_path)

    # Tìm tất cả file ảnh .jpg trong thư mục data_dir (bao gồm part_1, part_2 hoặc thư mục con lồng)
    image_paths = (
        glob(os.path.join(data_dir, "*", "*.jpg"))
        + glob(os.path.join(data_dir, "*.jpg"))
        + glob(os.path.join(data_dir, "*", "*", "*.jpg"))
    )
    imageid_path_dict = {os.path.splitext(os.path.basename(x))[0]: x for x in image_paths}

    df['path'] = df['image_id'].map(imageid_path_dict.get)
    df = df.dropna(subset=['path']).reset_index(drop=True)

    # Ánh xạ 7 nhãn bệnh da liễu (akiec, bcc, bkl, df, mel, nv, vasc) sang số nguyên 0..6
    df['target'] = pd.Categorical(df['dx']).codes

    # Chia 80% Train / 20% Test giống repo gốc
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=seed)
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    dataset_train = SkinData(train_df, transform=train_transforms, preload_ram=preload_ram, img_size=img_size)
    dataset_test = SkinData(test_df, transform=test_transforms, preload_ram=preload_ram, img_size=img_size)

    dict_users = dataset_iid(dataset_train, num_users)
    dict_users_test = dataset_iid(dataset_test, num_users)

    return dataset_train, dataset_test, dict_users, dict_users_test