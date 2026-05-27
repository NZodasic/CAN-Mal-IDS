# project/training/aggregation.py
# Part of: new_architecture_two_distillation_methods_lcsmc_fl
"""
training/aggregation — Federated aggregation (FedAvg) implementation.
"""

import copy
from typing import List
import torch
import torch.nn as nn

def aggregate_client_models(
    models: List[nn.Module],
    weights: List[int],
    device: torch.device,
) -> nn.Module:
    """Aggregates client model parameters using weighted average (FedAvg)."""
    if not models:
        raise ValueError('Empty model list for aggregation')

    total_weight = sum(weights)
    if total_weight <= 0:
        raise ValueError('Total weight must be positive')

    base_model = copy.deepcopy(models[0]).to(device)
    state_dict = base_model.state_dict()

    # Reset all parameters to zero
    for k in state_dict.keys():
        if state_dict[k].dtype.is_floating_point:
            state_dict[k].zero_()

    # Aggregate
    for model, w in zip(models, weights):
        w_factor = float(w) / float(total_weight)
        m_state = model.state_dict()
        for k in state_dict.keys():
            if state_dict[k].dtype.is_floating_point:
                state_dict[k] += m_state[k].to(device) * w_factor

    base_model.load_state_dict(state_dict)
    return base_model
