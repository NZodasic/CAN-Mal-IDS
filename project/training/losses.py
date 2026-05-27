# project/training/losses.py
# Part of: new_architecture_two_distillation_methods_lcsmc_fl
"""
training/losses — Re-export of distillation and smoothed classification loss functions.
"""

from training.distillation.losses import (
    linear_schedule,
    label_smoothed_cross_entropy,
    decoupled_kd_loss,
)
