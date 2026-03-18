#encoding:utf-8
import os
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from ADN import adn18
from dataloader import SupervisedDataset


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # 加载数据集
    dataset = SupervisedDataset(raw_root="data/raw/", clean_root="data/clean/", img_size=256)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)

    # 模型
    model = adn18(in_channels=3).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    os.makedirs("checkpoint", exist_ok=True)

    for epoch in range(1000):
        for i, (raw_img, clean_img) in enumerate(loader):
            raw_img = raw_img.to(device)
            clean_img = clean_img.to(device)

            out = model(raw_img)
            loss = criterion(out, clean_img)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch+1}/1000  Loss: {loss.item():.6f}")
        torch.save(model.state_dict(), f"checkpoint/adn_epoch_{epoch+1}.pth")


if __name__ == "__main__":
    train()
