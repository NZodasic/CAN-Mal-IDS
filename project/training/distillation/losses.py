# project/training/distillation/losses.py
# Part of: new_architecture_two_distillation_methods_lcsmc_fl
"""
training/distillation/losses — Distillation loss functions and scheduling utilities.
"""

from typing import List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def linear_schedule(start: float, end: float, progress: float) -> float:
    """Linearly interpolates between start and end values based on progress."""
    p = float(np.clip(progress, 0.0, 1.0))
    return start + (end - start) * p


def label_smoothed_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, smoothing: float = 0.1) -> torch.Tensor:
    """Computes cross-entropy loss with label smoothing."""
    if smoothing <= 0.0:
        return F.cross_entropy(logits, targets)
    num_classes = logits.size(1)
    with torch.no_grad():
        true_dist = torch.full_like(logits, smoothing / (num_classes - 1))
        true_dist.scatter_(1, targets.unsqueeze(1), 1.0 - smoothing)
    log_prob = F.log_softmax(logits, dim=1)
    return -(true_dist * log_prob).sum(dim=1).mean()


def _get_gt_mask(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Helper to generate binary mask for ground truth labels."""
    return torch.zeros_like(logits, dtype=torch.bool).scatter_(1, targets.unsqueeze(1), True)


def _get_other_mask(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Helper to generate binary mask for non-ground truth labels."""
    return torch.ones_like(logits, dtype=torch.bool).scatter_(1, targets.unsqueeze(1), False)


def _cat_mask(tensor: torch.Tensor, mask1: torch.Tensor, mask2: torch.Tensor) -> torch.Tensor:
    """Helper to split probability mass into target and non-target groups."""
    t1 = (tensor * mask1).sum(dim=1, keepdim=True)
    t2 = (tensor * mask2).sum(dim=1, keepdim=True)
    return torch.cat([t1, t2], dim=1)


def decoupled_kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    temperature: float,
    alpha: float,
    beta: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes the Decoupled Knowledge Distillation (DKD) loss."""
    gt_mask = _get_gt_mask(student_logits, targets)
    other_mask = _get_other_mask(student_logits, targets)

    student_probs = F.softmax(student_logits / temperature, dim=1)
    teacher_probs = F.softmax(teacher_logits / temperature, dim=1)

    student_two = _cat_mask(student_probs, gt_mask, other_mask)
    teacher_two = _cat_mask(teacher_probs, gt_mask, other_mask)

    tckd_loss = F.kl_div(
        torch.log(student_two.clamp_min(1e-8)),
        teacher_two,
        reduction='batchmean',
    ) * (temperature ** 2)

    suppress_mask = gt_mask.float() * 1000.0
    student_other = F.log_softmax(student_logits / temperature - suppress_mask, dim=1)
    teacher_other = F.softmax(teacher_logits / temperature - suppress_mask, dim=1)

    nckd_loss = F.kl_div(
        student_other,
        teacher_other,
        reduction='batchmean',
    ) * (temperature ** 2)

    total = alpha * tckd_loss + beta * nckd_loss
    return total, tckd_loss.detach(), nckd_loss.detach()


def _select_feature_pairs(
    teacher_features: List[torch.Tensor],
    student_features: List[torch.Tensor],
    num_pairs: int,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Helper to select aligned pairs of feature maps for hint distillation."""
    if num_pairs <= 0:
        return []
    k = min(num_pairs, len(teacher_features), len(student_features))
    if k == 0:
        return []

    teacher_idx = np.linspace(0, len(teacher_features) - 1, num=k, dtype=int).tolist()
    student_idx = np.linspace(0, len(student_features) - 1, num=k, dtype=int).tolist()

    return [(teacher_features[t], student_features[s]) for t, s in zip(teacher_idx, student_idx)]


def _normalized_feature_mse(teacher_feature: torch.Tensor, student_feature: torch.Tensor) -> torch.Tensor:
    """Helper to compute feature alignment loss after spatial average pooling."""
    if teacher_feature.shape[-1] != student_feature.shape[-1]:
        teacher_feature = F.adaptive_avg_pool1d(teacher_feature, student_feature.shape[-1])

    t = F.normalize(teacher_feature.flatten(1), p=2, dim=1)
    s = F.normalize(student_feature.flatten(1), p=2, dim=1)
    return F.mse_loss(t, s)
