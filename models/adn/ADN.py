#encoding:utf-8
# suppression/ADN.py
import torch
import torch.nn as nn
from simam_module import simam_module


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class ADN(nn.Module):
    """ADN 抑制网络（二维图片版）"""
    def __init__(self, in_channels=1):
        super().__init__()

        # 下采样部分
        self.enc1 = ConvBlock(in_channels, 32)
        self.enc2 = ConvBlock(32, 64)
        self.enc3 = ConvBlock(64, 128)

        self.pool = nn.MaxPool2d(2)

        # bottleneck + SimAM
        self.bottleneck = ConvBlock(128, 128)
        self.simam = simam_module()

        # 上采样部分
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = ConvBlock(128, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = ConvBlock(64, 32)

        # 输出
        self.out = nn.Conv2d(32, in_channels, 1)

    def forward(self, x):
        # encoder
        x1 = self.enc1(x)
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))

        # bottleneck
        b = self.bottleneck(x3)
        b = self.simam(b)

        # decoder
        d2 = self.up2(b)
        d2 = torch.cat([d2, x2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, x1], dim=1)
        d1 = self.dec1(d1)

        output = self.out(d1)
        return output


def adn18(in_channels=1):
    return ADN(in_channels=in_channels)
