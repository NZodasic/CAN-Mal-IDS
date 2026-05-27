# project/training/distillation/method1_p2p.py
# Part of: new_architecture_two_distillation_methods_lcsmc_fl
"""
training/distillation/method1_p2p — Method 1 distillation (Personalized -> Proxy).
"""

import logging
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from training.optimizer import build_optimizer
from training.distillation.losses import linear_schedule, label_smoothed_cross_entropy

logger = logging.getLogger('two_distill_lcsmc_fl')

def distill_personalized_to_proxy(
    personalized_model: nn.Module,
    proxy_model: nn.Module,
    train_loader: DataLoader,
    task_type: str,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    temperature_start: float,
    temperature_end: float,
    alpha_start: float,
    alpha_end: float,
    label_smoothing: float,
    confidence_threshold: float,
    confidence_sharpness: float,
    min_confidence_weight: float,
    optimizer_name: str,
) -> Dict[str, float]:
    """
    Distills knowledge from local Personalized model (teacher) into Proxy model (student).
    Confidence-gated reverse KD + scheduled alpha/temperature.
    """
    personalized_model.eval()
    proxy_model.train()

    optimizer = build_optimizer(proxy_model, lr=lr, weight_decay=weight_decay, optimizer_name=optimizer_name)

    total_loss = 0.0
    total_sup = 0.0
    total_kd = 0.0
    total_conf = 0.0
    total_weight = 0.0
    total_count = 0

    num_batches = max(1, len(train_loader))
    total_steps = max(epochs * num_batches - 1, 1)
    step = 0

    for _ in range(epochs):
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)

            progress = step / total_steps
            current_temp = linear_schedule(temperature_start, temperature_end, progress)
            current_alpha = linear_schedule(alpha_start, alpha_end, progress)

            with torch.no_grad():
                teacher_logits, _ = personalized_model.forward_with_features(batch_x)

                if task_type == 'multilabel':
                    teacher_probs = torch.sigmoid(teacher_logits)
                    teacher_conf = (teacher_probs - 0.5).abs().mean(dim=1) * 2.0
                else:
                    teacher_probs = F.softmax(teacher_logits, dim=1)
                    teacher_conf = teacher_probs.max(dim=1).values

                confidence_weight = torch.sigmoid((teacher_conf - confidence_threshold) * confidence_sharpness)
                confidence_weight = min_confidence_weight + (1.0 - min_confidence_weight) * confidence_weight

            student_logits, _ = proxy_model.forward_with_features(batch_x)

            if task_type == 'multilabel':
                sup_loss = F.binary_cross_entropy_with_logits(student_logits, batch_y.float())
                per_sample_kd = F.kl_div(
                    F.logsigmoid(student_logits / current_temp),
                    torch.sigmoid(teacher_logits / current_temp),
                    reduction='none',
                ).mean(dim=1) * (current_temp ** 2)
            else:
                sup_loss = label_smoothed_cross_entropy(student_logits, batch_y.long(), smoothing=label_smoothing)
                per_sample_kd = F.kl_div(
                    F.log_softmax(student_logits / current_temp, dim=1),
                    F.softmax(teacher_logits / current_temp, dim=1),
                    reduction='none',
                ).sum(dim=1) * (current_temp ** 2)

            kd_loss = (confidence_weight * per_sample_kd).mean()
            total = (1.0 - current_alpha) * sup_loss + current_alpha * kd_loss

            optimizer.zero_grad(set_to_none=True)
            total.backward()
            optimizer.step()

            bs = batch_x.size(0)
            total_loss += float(total.item()) * bs
            total_sup += float(sup_loss.item()) * bs
            total_kd += float(kd_loss.item()) * bs
            total_conf += float(teacher_conf.mean().item()) * bs
            total_weight += float(confidence_weight.mean().item()) * bs
            total_count += bs
            step += 1

    return {
        'distill_mode': 'method1_personalized_to_proxy',
        'distill_total_loss': total_loss / max(1, total_count),
        'distill_supervised_loss': total_sup / max(1, total_count),
        'distill_soft_loss': total_kd / max(1, total_count),
        'avg_teacher_confidence': total_conf / max(1, total_count),
        'avg_confidence_weight': total_weight / max(1, total_count),
        'temperature_start': temperature_start,
        'temperature_end': temperature_end,
        'alpha_start': alpha_start,
        'alpha_end': alpha_end,
    }
