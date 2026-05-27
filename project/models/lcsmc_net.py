# project/models/lcsmc_net.py
# Part of: new_architecture_two_distillation_methods_lcsmc_fl
"""
models/lcsmc_net — LCSMCNet class definitions and helper functions.
"""

from typing import List, Tuple
import torch
import torch.nn as nn
from models.blocks import DepthwiseSeparableConv1D, MultiScaleConvBlock, AttentionBlock

class LCSMCNet(nn.Module):
    """
    LCSMC-Net style Conv1D model for tabular intrusion data.

    forward_with_features returns:
      - logits
      - list of feature maps for hint distillation
    """
    def __init__(
        self,
        input_dim: int,
        num_outputs: int,
        base_channels: int = 64,
        num_blocks: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.num_outputs = num_outputs

        self.input_proj = nn.Sequential(
            nn.Conv1d(1, base_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True),
        )

        blocks = []
        in_c = base_channels
        for _ in range(num_blocks):
            out_c = in_c
            blocks.append(MultiScaleConvBlock(in_c, out_c))
            blocks.append(AttentionBlock(out_c))
            in_c = out_c
        self.blocks = nn.ModuleList(blocks)

        self.head = nn.Sequential(
            DepthwiseSeparableConv1D(in_c, in_c, kernel_size=3),
            nn.Dropout(dropout),
        )

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(in_c, num_outputs)

    def forward_with_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Runs the forward pass and returns both the final logits and intermediate features."""
        if x.ndim == 2:
            x = x.unsqueeze(1)  # [B,1,F]

        features: List[torch.Tensor] = []
        x = self.input_proj(x)
        features.append(x)

        for block in self.blocks:
            x = block(x)
            features.append(x)

        x = self.head(x)
        features.append(x)

        pooled = self.pool(x).squeeze(-1)
        logits = self.classifier(pooled)
        return logits, features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standard forward pass returning only the final logits."""
        logits, _ = self.forward_with_features(x)
        return logits


class PersonalizedLCSMCNet(LCSMCNet):
    """Personalized local classifier for clients."""
    def __init__(self, input_dim: int, num_outputs: int, base_channels: int, num_blocks: int, dropout: float):
        super().__init__(input_dim=input_dim, num_outputs=num_outputs, base_channels=base_channels, num_blocks=num_blocks, dropout=dropout)


class ProxyLCSMCNet(LCSMCNet):
    """Proxy classifier for client communications."""
    def __init__(self, input_dim: int, num_outputs: int, base_channels: int, num_blocks: int, dropout: float):
        super().__init__(input_dim=input_dim, num_outputs=num_outputs, base_channels=base_channels, num_blocks=num_blocks, dropout=dropout)


def count_parameters(model: nn.Module) -> int:
    """Counts the number of trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
