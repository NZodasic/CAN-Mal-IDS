# project/models/blocks.py
# Part of: new_architecture_two_distillation_methods_lcsmc_fl
"""
models/blocks — Neural network building blocks for Conv1D architectures.
"""

from typing import Optional
import torch
import torch.nn as nn

class DepthwiseSeparableConv1D(nn.Module):
    """Depthwise separable 1D convolution layer with batch norm and ReLU."""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: Optional[int] = None):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.depthwise = nn.Conv1d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class MultiScaleConvBlock(nn.Module):
    """Multi-scale Conv1D block using kernel sizes 3, 5, and 7."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        c1 = out_channels // 3
        c2 = out_channels // 3
        c3 = out_channels - c1 - c2

        self.b3 = DepthwiseSeparableConv1D(in_channels, c1, kernel_size=3)
        self.b5 = DepthwiseSeparableConv1D(in_channels, c2, kernel_size=5)
        self.b7 = DepthwiseSeparableConv1D(in_channels, c3, kernel_size=7)

        self.fuse = nn.Sequential(
            nn.Conv1d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.b3(x), self.b5(x), self.b7(x)], dim=1)
        return self.fuse(x)


class AttentionBlock(nn.Module):
    """Squeeze-and-Excitation / channel attention block for 1D convolutions."""
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _ = x.shape
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1)
        return x * w
