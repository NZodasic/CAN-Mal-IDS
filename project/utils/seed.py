# project/utils/seed.py
# Part of: new_architecture_two_distillation_methods_lcsmc_fl
"""
utils/seed — Utilities for random seeding and device detection.
"""

import random
import numpy as np
import torch

def set_seed(seed: int = 42) -> None:
    """Sets random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(use_cuda: bool = True) -> torch.device:
    """Detects available hardware device (CPU or CUDA)."""
    if use_cuda and torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')
