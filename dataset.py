import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from albumentations import Compose, Normalize
from albumentations.pytorch import ToTensorV2

class MammoDataset(Dataset):
    def __init__(self, data_root, split="train", image_size=(1024, 768)):
        self.data_root = data_root
        self.split = split
        self.image_size = image_size
        self.samples = self._load_samples()
        self.transform = Compose([
            Normalize(mean=(0.5,), std=(0.5,)),
            ToTensorV2(),
        ])

    def _load_samples(self):
        # Expects a CSV: image_path,label
        csv_path = os.path.join(self.data_root, f"{self.split}.csv")
        samples = []
        with open(csv_path) as f:
            for line in f:
                img_path, label = line.strip().split(",")
                samples.append((img_path, int(label)))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = self._read_image(img_path)
        img = self._preprocess(img)
        img = self.transform(image=img)["image"]
        return img, label

    def _read_image(self, path):
        import cv2
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, self.image_size[::-1])
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, 0)  # (1, H, W)
        return img

    def _preprocess(self, img):
        return img

def build_dataloader(cfg, split="train"):
    ds = MammoDataset(cfg.data_root, split, cfg.image_size)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=(split=="train"), num_workers=cfg.num_workers)
    return loader
