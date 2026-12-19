"""Compact 2D U-Net for supervised baseline and SSL student/teacher backbone."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two consecutive Conv2d-BatchNorm-ReLU blocks."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    """Standard 4-stage 2D U-Net returning raw logits of shape (B, out_channels, H, W)."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        base_channels: int = 32,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4, c5 = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            base_channels * 16,
        )
        self.inc = DoubleConv(in_channels, c1)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(c1, c2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(c2, c3))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(c3, c4))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(c4, c5))

        self.up1 = nn.ConvTranspose2d(c5, c4, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(c5, c4)
        self.up2 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.conv2 = DoubleConv(c4, c3)
        self.up3 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.conv3 = DoubleConv(c3, c2)
        self.up4 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.conv4 = DoubleConv(c2, c1)
        self.outc = nn.Conv2d(c1, out_channels, kernel_size=1)

    @staticmethod
    def _pad_and_cat(up: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if up.shape[2:] != skip.shape[2:]:
            up = F.interpolate(up, size=skip.shape[2:], mode="bilinear", align_corners=False)
        return torch.cat([skip, up], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.conv1(self._pad_and_cat(self.up1(x5), x4))
        x = self.conv2(self._pad_and_cat(self.up2(x), x3))
        x = self.conv3(self._pad_and_cat(self.up3(x), x2))
        x = self.conv4(self._pad_and_cat(self.up4(x), x1))
        return self.outc(x)
