# project/training/distillation/method2_g2p.py
# Part of: new_architecture_two_distillation_methods_lcsmc_fl
"""
training/distillation/method2_g2p — Method 2 distillation (Proxy -> Personalized).
"""

import logging
from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from training.optimizer import build_optimizer
from training.distillation.losses import decoupled_kd_loss, _select_feature_pairs, _normalized_feature_mse

logger = logging.getLogger('two_distill_lcsmc_fl')

def distill_proxy_to_personalized(
    global_proxy_model: nn.Module,
    personalized_model: nn.Module,
    train_loader: DataLoader,
    task_type: str,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    temperature: float,
    ce_weight: float,
    kd_weight: float,
    dkd_alpha: float,
    dkd_beta: float,
    hint_weight: float,
    hint_layers: int,
    optimizer_name: str,
) -> Dict[str, float]:
    """
    Distills knowledge from global Proxy model (teacher) into local Personalized model (student).
    DKD logits distillation + multi-layer hint features alignment using 1x1 projection.
    """
    global_proxy_model.eval()
    personalized_model.train()

    projectors = None
    optimizer = None

    total_loss = 0.0
    total_sup = 0.0
    total_soft = 0.0
    total_hint = 0.0
    total_tckd = 0.0
    total_nckd = 0.0
    total_count = 0

    for _ in range(epochs):
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)

            with torch.no_grad():
                teacher_logits, teacher_features = global_proxy_model.forward_with_features(batch_x)

            student_logits, student_features = personalized_model.forward_with_features(batch_x)
            feature_pairs = _select_feature_pairs(teacher_features, student_features, hint_layers)

            # Initialize 1x1 conv projectors for feature matching in first batch
            if projectors is None:
                projectors = nn.ModuleList([
                    nn.Conv1d(t.shape[1], s.shape[1], kernel_size=1, bias=False).to(device)
                    for t, s in feature_pairs
                ])
                params = list(personalized_model.parameters()) + list(projectors.parameters())
                # Fallback to Adam if needed, but build dynamic optimizer
                optimizer = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)

            # 1) Supervised loss
            if task_type == 'multilabel':
                sup_loss = F.binary_cross_entropy_with_logits(student_logits, batch_y.float())
                kd_val = F.kl_div(
                    F.logsigmoid(student_logits / temperature),
                    torch.sigmoid(teacher_logits / temperature),
                    reduction='batchmean',
                ) * (temperature ** 2)
                tckd = torch.tensor(0.0, device=device)
                nckd = torch.tensor(0.0, device=device)
            else:
                sup_loss = F.cross_entropy(student_logits, batch_y.long())
                kd_val, tckd, nckd = decoupled_kd_loss(
                    student_logits=student_logits,
                    teacher_logits=teacher_logits,
                    targets=batch_y.long(),
                    temperature=temperature,
                    alpha=dkd_alpha,
                    beta=dkd_beta,
                )

            # 2) Feature hints mapping
            if feature_pairs:
                hint_val = torch.tensor(0.0, device=device)
                for proj, (t_feat, s_feat) in zip(projectors, feature_pairs):
                    t_proj = proj(t_feat)
                    hint_val = hint_val + _normalized_feature_mse(t_proj, s_feat)
                hint_val = hint_val / len(feature_pairs)
            else:
                hint_val = torch.tensor(0.0, device=device)

            total = ce_weight * sup_loss + kd_weight * kd_val + hint_weight * hint_val

            optimizer.zero_grad(set_to_none=True)
            total.backward()
            optimizer.step()

            bs = batch_x.size(0)
            total_loss += float(total.item()) * bs
            total_sup += float(sup_loss.item()) * bs
            total_soft += float(kd_val.item()) * bs
            total_hint += float(hint_val.item()) * bs
            total_tckd += float(tckd.item()) * bs
            total_nckd += float(nckd.item()) * bs
            total_count += bs

    return {
        'distill_mode': 'method2_global_proxy_to_personalized',
        'distill_total_loss': total_loss / max(1, total_count),
        'distill_supervised_loss': total_sup / max(1, total_count),
        'distill_soft_loss': total_soft / max(1, total_count),
        'distill_hint_loss': total_hint / max(1, total_count),
        'distill_tckd_loss': total_tckd / max(1, total_count),
        'distill_nckd_loss': total_nckd / max(1, total_count),
        'temperature': temperature,
        'dkd_alpha': dkd_alpha,
        'dkd_beta': dkd_beta,
    }
