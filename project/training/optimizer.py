# project/training/optimizer.py
# Part of: new_architecture_two_distillation_methods_lcsmc_fl
"""
training/optimizer — Loss function selection and PyTorch optimizer builders.
"""

import torch
import torch.nn as nn
import torch.optim as optim

def get_loss_function(task_type: str) -> nn.Module:
    """Returns the appropriate PyTorch loss module for the given task type."""
    if task_type == 'multilabel':
        return nn.BCEWithLogitsLoss()
    return nn.CrossEntropyLoss()


def build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    optimizer_name: str,
) -> optim.Optimizer:
    """Constructs a PyTorch optimizer for the model parameters."""
    opt_name = str(optimizer_name).lower().strip()
    if opt_name == 'adam':
        return optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if opt_name == 'adamw':
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if opt_name == 'sgd':
        return optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9)
    raise ValueError(f'Unsupported optimizer name: {optimizer_name}')
