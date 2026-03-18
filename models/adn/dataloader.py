#encoding:utf-8
# suppression/dataloader.py
import os
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T


class SupervisedDataset(Dataset):
    def __init__(self, raw_root="data/raw/", clean_root="data/clean/", img_size=256):
        self.raw_root = raw_root
        self.clean_root = clean_root

        self.raw_files = sorted([os.path.join(raw_root, f) for f in os.listdir(raw_root)])
        self.clean_files = sorted([os.path.join(clean_root, f) for f in os.listdir(clean_root)])

        assert len(self.raw_files) == len(self.clean_files), "raw 与 clean 图像数量不一致"

        self.transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),  # 保留 RGB
        ])

    def __getitem__(self, index):
        raw_img = Image.open(self.raw_files[index]).convert("RGB")
        clean_img = Image.open(self.clean_files[index]).convert("RGB")

        raw_tensor = self.transform(raw_img)
        clean_tensor = self.transform(clean_img)

        return raw_tensor, clean_tensor

    def __len__(self):
        return len(self.raw_files)
