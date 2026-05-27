# project/training/evaluation.py
# Part of: new_architecture_two_distillation_methods_lcsmc_fl
"""
training/evaluation — Metric evaluation for global and local proxy models.
"""

from typing import Dict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import precision_recall_fscore_support
from training.optimizer import get_loss_function

def evaluate_global_model(
    model: nn.Module,
    loader: DataLoader,
    task_type: str,
    device: torch.device,
    multilabel_threshold: float = 0.5,
    average_multiclass: str = 'macro',
) -> Dict[str, float]:
    """Evaluates the global/proxy model on a validation/test dataset loader."""
    model.eval()
    loss_fn = get_loss_function(task_type)

    total_loss = 0.0
    total_samples = 0

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)

            logits = model(batch_x)

            if task_type == 'multilabel':
                loss = loss_fn(logits, batch_y.float())
                probs = torch.sigmoid(logits)
                preds = (probs > multilabel_threshold).float()
            else:
                loss = loss_fn(logits, batch_y.long())
                preds = logits.argmax(dim=1)

            bs = batch_x.size(0)
            total_loss += float(loss.item()) * bs
            total_samples += bs

            all_preds.append(preds.cpu().numpy())
            all_targets.append(batch_y.cpu().numpy())

    if not all_preds:
        return {
            'loss': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'f1': 0.0,
            'precision_micro': 0.0,
            'recall_micro': 0.0,
            'f1_micro': 0.0,
        }

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)

    avg_loss = total_loss / max(1, total_samples)

    if task_type == 'multilabel':
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
        p_mi, r_mi, f_mi, _ = precision_recall_fscore_support(y_true, y_pred, average='micro', zero_division=0)
    else:
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average=average_multiclass, zero_division=0)
        p_mi, r_mi, f_mi, _ = precision_recall_fscore_support(y_true, y_pred, average='micro', zero_division=0)

    return {
        'loss': float(avg_loss),
        'precision': float(p),
        'recall': float(r),
        'f1': float(f),
        'precision_micro': float(p_mi),
        'recall_micro': float(r_mi),
        'f1_micro': float(f_mi),
    }
