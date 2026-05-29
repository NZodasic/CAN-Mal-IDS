"""Grad-CAM attribution for 1D convolutional LCSMCNet models."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.blocks import MultiScaleConvBlock


def _find_last_multiscale_block(model: nn.Module) -> nn.Module:
    if not hasattr(model, "blocks"):
        raise TypeError("model must expose an LCSMCNet-style blocks attribute")

    for block in reversed(model.blocks):
        if isinstance(block, MultiScaleConvBlock):
            return block

    raise ValueError("No MultiScaleConvBlock found in model.blocks")


def _normalize_cam(cam: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    flat = cam.flatten(1)
    min_values = flat.min(dim=1).values.view(-1, 1)
    max_values = flat.max(dim=1).values.view(-1, 1)
    normalized = (flat - min_values) / (max_values - min_values + eps)
    return normalized.view_as(cam)


def grad_cam_1d(
    model: nn.Module,
    x: torch.Tensor,
    target_class: Optional[int] = None,
    target_layer: Optional[nn.Module] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute 1D Grad-CAM for an LCSMCNet-like model.

    Args:
        model: Model exposing ``forward`` and an LCSMCNet-style ``blocks`` attribute.
        x: Input tensor shaped ``[batch, features]`` or ``[batch, channels, features]``.
        target_class: Class index to explain. If omitted, each sample's predicted class is used.
        target_layer: Layer to hook. Defaults to the last ``MultiScaleConvBlock``.

    Returns:
        A tuple ``(cam, logits)`` where ``cam`` is normalized to ``[0, 1]`` and shaped
        ``[batch, features]``.
    """
    was_training = model.training
    model.eval()

    layer = target_layer or _find_last_multiscale_block(model)
    activations = None
    gradients = None

    def forward_hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        nonlocal activations
        activations = output

    def backward_hook(_module: nn.Module, _grad_input: tuple[torch.Tensor, ...], grad_output: tuple[torch.Tensor, ...]) -> None:
        nonlocal gradients
        gradients = grad_output[0]

    forward_handle = layer.register_forward_hook(forward_hook)
    backward_handle = layer.register_full_backward_hook(backward_hook)

    try:
        model.zero_grad(set_to_none=True)
        x = x.to(next(model.parameters()).device)
        logits = model(x)

        if target_class is None:
            selected = logits.argmax(dim=1)
            score = logits.gather(1, selected.view(-1, 1)).sum()
        else:
            score = logits[:, int(target_class)].sum()

        score.backward()

        if activations is None or gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations and gradients")

        weights = gradients.mean(dim=-1, keepdim=True)
        cam = F.relu((weights * activations).sum(dim=1))

        input_length = x.shape[-1]
        if cam.shape[-1] != input_length:
            cam = F.interpolate(cam.unsqueeze(1), size=input_length, mode="linear", align_corners=False).squeeze(1)

        return _normalize_cam(cam.detach()).cpu(), logits.detach().cpu()
    finally:
        forward_handle.remove()
        backward_handle.remove()
        model.zero_grad(set_to_none=True)
        if was_training:
            model.train()
