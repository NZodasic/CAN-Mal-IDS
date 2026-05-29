"""Channel-attention extraction for LCSMCNet."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from models.blocks import AttentionBlock


def _prepare_lcsmc_input(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 2:
        return x.unsqueeze(1)
    if x.ndim == 3:
        return x
    raise ValueError(f"Expected input with shape [B, F] or [B, C, F], got {tuple(x.shape)}")


@torch.no_grad()
def extract_attention_weights(model: nn.Module, x: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Extract SE channel weights from every AttentionBlock in an LCSMCNet-like model.

    Returns a mapping from block name to a tensor of shape ``[batch, channels]``.
    """
    if not hasattr(model, "input_proj") or not hasattr(model, "blocks"):
        raise TypeError("model must expose LCSMCNet-style input_proj and blocks attributes")

    was_training = model.training
    model.eval()

    out = _prepare_lcsmc_input(x.to(next(model.parameters()).device))
    out = model.input_proj(out)

    weights: Dict[str, torch.Tensor] = {}
    for idx, block in enumerate(model.blocks):
        if isinstance(block, AttentionBlock):
            batch_size, channels, _ = out.shape
            pooled = block.pool(out).view(batch_size, channels)
            weights[f"attention_{idx}"] = block.fc(pooled).detach().cpu()
        out = block(out)

    if was_training:
        model.train()

    return weights


def summarize_attention_weights(weights: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Average attention weights across the batch for compact reporting."""
    return {name: value.mean(dim=0) for name, value in weights.items()}
