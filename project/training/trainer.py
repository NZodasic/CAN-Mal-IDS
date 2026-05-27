# project/training/trainer.py
# Part of: new_architecture_two_distillation_methods_lcsmc_fl
"""
training/trainer — Client training loops, FL round orchestration, and multi-scenario runners.
"""

import copy
import logging
import time
from pathlib import Path
from dataclasses import asdict
from typing import Any, Dict, List, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs.config import BaseRuntimeConfig, ScenarioConfig, build_scenario_config
from data.dataset import RoadDataset, build_client_dataloaders
from data.partitioning import create_federated_client_splits, summarize_client_distribution, plot_samples_per_client
from models.lcsmc_net import PersonalizedLCSMCNet, ProxyLCSMCNet
from training.optimizer import build_optimizer, get_loss_function
from training.aggregation import aggregate_client_models
from training.evaluation import evaluate_global_model
from training.distillation.method1_p2p import distill_personalized_to_proxy
from training.distillation.method2_g2p import distill_proxy_to_personalized

logger = logging.getLogger('two_distill_lcsmc_fl')

def train_one_client_supervised(
    personalized_model: nn.Module,
    train_loader: DataLoader,
    task_type: str,
    device: torch.device,
    local_epochs: int,
    lr: float,
    weight_decay: float,
    optimizer_name: str,
    use_mixed_precision: bool = False,
) -> Dict[str, float]:
    """Runs local supervised training for one client's personalized model."""
    personalized_model.train()
    optimizer = build_optimizer(personalized_model, lr=lr, weight_decay=weight_decay, optimizer_name=optimizer_name)
    loss_fn = get_loss_function(task_type)

    scaler = torch.cuda.amp.GradScaler(enabled=use_mixed_precision)

    total_loss = 0.0
    total_samples = 0

    for _ in range(local_epochs):
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=use_mixed_precision):
                logits = personalized_model(batch_x)
                if task_type == 'multilabel':
                    loss = loss_fn(logits, batch_y.float())
                else:
                    loss = loss_fn(logits, batch_y.long())

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = batch_x.size(0)
            total_loss += float(loss.item()) * bs
            total_samples += bs

    return {
        'supervised_loss': total_loss / max(1, total_samples),
    }


def train_one_client(
    personalized_model: nn.Module,
    train_loader: DataLoader,
    task_type: str,
    device: torch.device,
    local_epochs: int,
    lr: float,
    weight_decay: float,
    optimizer_name: str,
    use_mixed_precision: bool = False,
) -> Dict[str, float]:
    """Compatibility wrapper name kept for compatibility with requested API."""
    return train_one_client_supervised(
        personalized_model=personalized_model,
        train_loader=train_loader,
        task_type=task_type,
        device=device,
        local_epochs=local_epochs,
        lr=lr,
        weight_decay=weight_decay,
        optimizer_name=optimizer_name,
        use_mixed_precision=use_mixed_precision,
    )


def train_one_round(
    clients: Dict[int, Dict[str, Any]],
    global_proxy: nn.Module,
    task_type: str,
    base_cfg: BaseRuntimeConfig,
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, float]]:
    """
    Executes one communication round of the federated system:
      1) Local supervised training
      2) Method 1 distillation (Personalized -> local Proxy)
      3) Server aggregation of local Proxies (FedAvg)
      4) Method 2 distillation (Global Proxy -> local Personalized)
    """
    uploaded_proxy_models = []
    uploaded_weights = []

    supervised_losses = []
    p2p_total_losses = []
    p2p_sup_losses = []
    p2p_soft_losses = []
    g2p_total_losses = []
    g2p_sup_losses = []
    g2p_soft_losses = []
    g2p_hint_losses = []

    for cid, cstate in clients.items():
        local_stats = train_one_client(
            personalized_model=cstate['personalized_model'],
            train_loader=cstate['train_loader'],
            task_type=task_type,
            device=device,
            local_epochs=1,
            lr=base_cfg.learning_rate_personalized,
            weight_decay=base_cfg.weight_decay,
            optimizer_name=base_cfg.optimizer_name,
            use_mixed_precision=base_cfg.use_mixed_precision,
        )

        p2p_stats = distill_personalized_to_proxy(
            personalized_model=cstate['personalized_model'],
            proxy_model=cstate['proxy_model'],
            train_loader=cstate['train_loader'],
            task_type=task_type,
            device=device,
            epochs=base_cfg.p2p_distill_epochs,
            lr=base_cfg.learning_rate_proxy,
            weight_decay=base_cfg.weight_decay,
            temperature_start=base_cfg.p2p_temperature_start,
            temperature_end=base_cfg.p2p_temperature_end,
            alpha_start=base_cfg.p2p_alpha_start,
            alpha_end=base_cfg.p2p_alpha_end,
            label_smoothing=base_cfg.p2p_label_smoothing,
            confidence_threshold=base_cfg.p2p_confidence_threshold,
            confidence_sharpness=base_cfg.p2p_confidence_sharpness,
            min_confidence_weight=base_cfg.p2p_min_confidence_weight,
            optimizer_name=base_cfg.optimizer_name,
        )

        supervised_losses.append(local_stats['supervised_loss'])
        p2p_total_losses.append(p2p_stats['distill_total_loss'])
        p2p_sup_losses.append(p2p_stats['distill_supervised_loss'])
        p2p_soft_losses.append(p2p_stats['distill_soft_loss'])

        uploaded_proxy_models.append(copy.deepcopy(cstate['proxy_model']).to(device))
        uploaded_weights.append(cstate['train_size'])

    global_proxy = aggregate_client_models(uploaded_proxy_models, uploaded_weights, device=device)

    for cid, cstate in clients.items():
        cstate['proxy_model'].load_state_dict(global_proxy.state_dict())

        g2p_stats = distill_proxy_to_personalized(
            global_proxy_model=cstate['proxy_model'],
            personalized_model=cstate['personalized_model'],
            train_loader=cstate['train_loader'],
            task_type=task_type,
            device=device,
            epochs=base_cfg.g2p_distill_epochs,
            lr=base_cfg.learning_rate_personalized,
            weight_decay=base_cfg.weight_decay,
            temperature=base_cfg.g2p_temperature,
            ce_weight=base_cfg.g2p_ce_weight,
            kd_weight=base_cfg.g2p_kd_weight,
            dkd_alpha=base_cfg.g2p_dkd_alpha,
            dkd_beta=base_cfg.g2p_dkd_beta,
            hint_weight=base_cfg.g2p_hint_weight,
            hint_layers=base_cfg.g2p_hint_layers,
            optimizer_name=base_cfg.optimizer_name,
        )

        g2p_total_losses.append(g2p_stats['distill_total_loss'])
        g2p_sup_losses.append(g2p_stats['distill_supervised_loss'])
        g2p_soft_losses.append(g2p_stats['distill_soft_loss'])
        g2p_hint_losses.append(g2p_stats['distill_hint_loss'])

    round_stats = {
        'supervised_loss': float(np.mean(supervised_losses)),
        'distill1_total_loss': float(np.mean(p2p_total_losses)),
        'distill1_supervised_loss': float(np.mean(p2p_sup_losses)),
        'distill1_soft_loss': float(np.mean(p2p_soft_losses)),
        'distill2_total_loss': float(np.mean(g2p_total_losses)),
        'distill2_supervised_loss': float(np.mean(g2p_sup_losses)),
        'distill2_soft_loss': float(np.mean(g2p_soft_losses)),
        'distill2_hint_loss': float(np.mean(g2p_hint_losses)),
    }

    return global_proxy, round_stats


def run_federated_scenario(
    scenario_cfg: ScenarioConfig,
    base_cfg: BaseRuntimeConfig,
    data_bundle: Dict[str, Any],
    device: torch.device,
    results_dir: Path,
    checkpoint_dir: Path,
    plots_dir: Path,
) -> pd.DataFrame:
    """Orchestrates client splitting, local model building, and rounds for one scenario."""
    logger.info(f"Starting Scenario: {scenario_cfg.scenario_name}")
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    task_type = data_bundle['task_type']
    num_features = data_bundle['num_features']
    num_outputs = data_bundle['num_outputs']

    # 1) Client partitioning
    split_info = create_federated_client_splits(
        X_train=data_bundle['X_train'],
        y_train=data_bundle['y_train'],
        task_type=task_type,
        num_clients=scenario_cfg.num_clients,
        alpha=base_cfg.dirichlet_alpha,
        min_samples_per_client=base_cfg.min_samples_per_client,
        seed=base_cfg.random_seed,
        max_retry=base_cfg.partition_retry,
        split_module=data_bundle['split_module'],
    )

    client_indices = split_info['client_indices']
    client_summary = summarize_client_distribution(client_indices, data_bundle['y_train'], task_type)
    plot_samples_per_client(client_summary, scenario_cfg.scenario_name, plots_dir)

    # 2) Dataloaders
    train_dataset = RoadDataset(data_bundle['X_train'], data_bundle['y_train'], task_type)
    test_dataset = RoadDataset(data_bundle['X_test'], data_bundle['y_test'], task_type)

    client_loaders = build_client_dataloaders(
        train_dataset=train_dataset,
        client_indices=client_indices,
        batch_size=scenario_cfg.batch_size,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=scenario_cfg.batch_size,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
    )

    # 3) Initialize clients state
    clients = {}
    for cid in range(scenario_cfg.num_clients):
        p_model = PersonalizedLCSMCNet(
            input_dim=num_features,
            num_outputs=num_outputs,
            base_channels=base_cfg.personalized_base_channels,
            num_blocks=base_cfg.personalized_num_blocks,
            dropout=base_cfg.dropout,
        ).to(device)

        proxy_model = ProxyLCSMCNet(
            input_dim=num_features,
            num_outputs=num_outputs,
            base_channels=base_cfg.proxy_base_channels,
            num_blocks=base_cfg.proxy_num_blocks,
            dropout=base_cfg.dropout,
        ).to(device)

        clients[cid] = {
            'personalized_model': p_model,
            'proxy_model': proxy_model,
            'train_loader': client_loaders[cid],
            'train_size': len(client_indices[cid]),
        }

    global_proxy = ProxyLCSMCNet(
        input_dim=num_features,
        num_outputs=num_outputs,
        base_channels=base_cfg.proxy_base_channels,
        num_blocks=base_cfg.proxy_num_blocks,
        dropout=base_cfg.dropout,
    ).to(device)

    # 4) Federated Learning loop
    history_rows = []
    rounds_iter = tqdm(range(1, scenario_cfg.num_rounds + 1), desc=f"FL-{scenario_cfg.num_clients}clients")

    for round_idx in rounds_iter:
        round_start = time.time()

        supervised_losses = []
        p2p_total_losses = []
        p2p_sup_losses = []
        p2p_soft_losses = []
        g2p_total_losses = []
        g2p_sup_losses = []
        g2p_soft_losses = []
        g2p_hint_losses = []

        # Local supervised + P2P distillation
        for cid, cstate in clients.items():
            local_stats = train_one_client_supervised(
                personalized_model=cstate['personalized_model'],
                train_loader=cstate['train_loader'],
                task_type=task_type,
                device=device,
                local_epochs=scenario_cfg.local_epochs,
                lr=base_cfg.learning_rate_personalized,
                weight_decay=base_cfg.weight_decay,
                optimizer_name=base_cfg.optimizer_name,
                use_mixed_precision=base_cfg.use_mixed_precision,
            )

            p2p_stats = distill_personalized_to_proxy(
                personalized_model=cstate['personalized_model'],
                proxy_model=cstate['proxy_model'],
                train_loader=cstate['train_loader'],
                task_type=task_type,
                device=device,
                epochs=base_cfg.p2p_distill_epochs,
                lr=base_cfg.learning_rate_proxy,
                weight_decay=base_cfg.weight_decay,
                temperature_start=base_cfg.p2p_temperature_start,
                temperature_end=base_cfg.p2p_temperature_end,
                alpha_start=base_cfg.p2p_alpha_start,
                alpha_end=base_cfg.p2p_alpha_end,
                label_smoothing=base_cfg.p2p_label_smoothing,
                confidence_threshold=base_cfg.p2p_confidence_threshold,
                confidence_sharpness=base_cfg.p2p_confidence_sharpness,
                min_confidence_weight=base_cfg.p2p_min_confidence_weight,
                optimizer_name=base_cfg.optimizer_name,
            )

            supervised_losses.append(local_stats['supervised_loss'])
            p2p_total_losses.append(p2p_stats['distill_total_loss'])
            p2p_sup_losses.append(p2p_stats['distill_supervised_loss'])
            p2p_soft_losses.append(p2p_stats['distill_soft_loss'])

        uploaded_proxy_models = [copy.deepcopy(clients[c]['proxy_model']).to(device) for c in clients]
        uploaded_weights = [clients[c]['train_size'] for c in clients]

        # Aggregate proxies on server
        global_proxy = aggregate_client_models(uploaded_proxy_models, uploaded_weights, device=device)

        # Broadcast + G2P distillation
        for cid, cstate in clients.items():
            cstate['proxy_model'].load_state_dict(global_proxy.state_dict())

            g2p_stats = distill_proxy_to_personalized(
                global_proxy_model=cstate['proxy_model'],
                personalized_model=cstate['personalized_model'],
                train_loader=cstate['train_loader'],
                task_type=task_type,
                device=device,
                epochs=base_cfg.g2p_distill_epochs,
                lr=base_cfg.learning_rate_personalized,
                weight_decay=base_cfg.weight_decay,
                temperature=base_cfg.g2p_temperature,
                ce_weight=base_cfg.g2p_ce_weight,
                kd_weight=base_cfg.g2p_kd_weight,
                dkd_alpha=base_cfg.g2p_dkd_alpha,
                dkd_beta=base_cfg.g2p_dkd_beta,
                hint_weight=base_cfg.g2p_hint_weight,
                hint_layers=base_cfg.g2p_hint_layers,
                optimizer_name=base_cfg.optimizer_name,
            )

            g2p_total_losses.append(g2p_stats['distill_total_loss'])
            g2p_sup_losses.append(g2p_stats['distill_supervised_loss'])
            g2p_soft_losses.append(g2p_stats['distill_soft_loss'])
            g2p_hint_losses.append(g2p_stats['distill_hint_loss'])

        # Evaluate global model
        eval_metrics = evaluate_global_model(
            model=global_proxy,
            loader=test_loader,
            task_type=task_type,
            device=device,
            multilabel_threshold=base_cfg.multilabel_threshold,
            average_multiclass=base_cfg.metric_average_multiclass,
        )

        round_time = time.time() - round_start

        row = {
            'round': round_idx,
            'scenario_name': scenario_cfg.scenario_name,
            'num_clients_target': scenario_cfg.num_clients,
            'num_clients_active': len(client_indices),
            'batch_size': scenario_cfg.batch_size,
            'local_epochs': scenario_cfg.local_epochs,
            'num_rounds': scenario_cfg.num_rounds,
            'supervised_loss': float(np.mean(supervised_losses)),
            'distill1_total_loss': float(np.mean(p2p_total_losses)),
            'distill1_supervised_loss': float(np.mean(p2p_sup_losses)),
            'distill1_soft_loss': float(np.mean(p2p_soft_losses)),
            'distill2_total_loss': float(np.mean(g2p_total_losses)),
            'distill2_supervised_loss': float(np.mean(g2p_sup_losses)),
            'distill2_soft_loss': float(np.mean(g2p_soft_losses)),
            'distill2_hint_loss': float(np.mean(g2p_hint_losses)),
            'eval_loss': eval_metrics['loss'],
            'precision': eval_metrics['precision'],
            'recall': eval_metrics['recall'],
            'f1': eval_metrics['f1'],
            'precision_micro': eval_metrics['precision_micro'],
            'recall_micro': eval_metrics['recall_micro'],
            'f1_micro': eval_metrics['f1_micro'],
            'round_time_sec': float(round_time),
        }
        history_rows.append(row)

        rounds_iter.set_postfix({
            'f1': f"{row['f1']:.4f}",
            'loss': f"{row['eval_loss']:.4f}",
        })

        # Periodic checkpoint
        if round_idx % base_cfg.checkpoint_every == 0 or round_idx == scenario_cfg.num_rounds:
            ckpt_path = checkpoint_dir / f"{scenario_cfg.scenario_name}_global_proxy_round_{round_idx}.pt"
            torch.save({
                'round': round_idx,
                'global_proxy_state_dict': global_proxy.state_dict(),
                'scenario': asdict(scenario_cfg),
            }, ckpt_path)

    history_df = pd.DataFrame(history_rows)
    out_csv = results_dir / f'metrics_{scenario_cfg.num_clients}_clients.csv'
    history_df.to_csv(out_csv, index=False)
    logger.info(f"Saved metrics: {out_csv}")

    return history_df


def plot_scenario_metrics(history_df: pd.DataFrame, scenario_cfg: ScenarioConfig, plots_dir: Path) -> None:
    """Plots and saves metrics per scenario."""
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    sid = f"{scenario_cfg.num_clients}_clients"

    metric_specs = [
        ('f1', f'F1 by round ({sid})', plots_dir / f'f1_by_round_{sid}.png'),
        ('precision', f'Precision by round ({sid})', plots_dir / f'precision_by_round_{sid}.png'),
        ('recall', f'Recall by round ({sid})', plots_dir / f'recall_by_round_{sid}.png'),
        ('eval_loss', f'Loss by round ({sid})', plots_dir / f'loss_by_round_{sid}.png'),
    ]

    for metric, title, out_path in metric_specs:
        plt.figure(figsize=(10, 5))
        plt.plot(history_df['round'], history_df[metric], marker='o', linewidth=1.5)
        plt.title(title)
        plt.xlabel('Round')
        plt.ylabel(metric)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()


def build_summary_table(all_histories: Dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Builds a consolidated summary DataFrame from all histories."""
    rows = []
    for n_clients, hist in all_histories.items():
        rows.append({
            'num_clients': n_clients,
            'best_f1': float(hist['f1'].max()),
            'final_f1': float(hist['f1'].iloc[-1]),
            'best_precision': float(hist['precision'].max()),
            'final_precision': float(hist['precision'].iloc[-1]),
            'best_recall': float(hist['recall'].max()),
            'final_recall': float(hist['recall'].iloc[-1]),
            'best_loss': float(hist['eval_loss'].min()),
            'final_loss': float(hist['eval_loss'].iloc[-1]),
        })
    return pd.DataFrame(rows)


def run_single_scenario(
    num_clients: int,
    base_cfg: BaseRuntimeConfig,
    data_bundle: Dict[str, Any],
    device: torch.device,
    results_dir: Path,
    checkpoint_dir: Path,
    plots_dir: Path,
) -> pd.DataFrame:
    """Runs a single client count scenario by extracting configuration dynamically."""
    scenario = build_scenario_config(base_cfg, num_clients)
    return run_federated_scenario(
        scenario_cfg=scenario,
        base_cfg=base_cfg,
        data_bundle=data_bundle,
        device=device,
        results_dir=results_dir,
        checkpoint_dir=checkpoint_dir,
        plots_dir=plots_dir,
    )


def run_all_scenarios(
    scenarios: List[ScenarioConfig],
    base_cfg: BaseRuntimeConfig,
    data_bundle: Dict[str, Any],
    device: torch.device,
    results_dir: Path,
    checkpoint_dir: Path,
    plots_dir: Path,
) -> Dict[int, pd.DataFrame]:
    """Runs a suite of scenarios sequentially, saving comparison plots and summary csv."""
    all_histories: Dict[int, pd.DataFrame] = {}

    for scenario in scenarios:
        hist = run_federated_scenario(
            scenario_cfg=scenario,
            base_cfg=base_cfg,
            data_bundle=data_bundle,
            device=device,
            results_dir=results_dir,
            checkpoint_dir=checkpoint_dir,
            plots_dir=plots_dir,
        )
        all_histories[scenario.num_clients] = hist
        plot_scenario_metrics(hist, scenario, plots_dir)

    summary_df = build_summary_table(all_histories)
    summary_csv = results_dir / 'scenario_summary.csv'
    summary_df.to_csv(summary_csv, index=False)
    logger.info(f"Saved summary: {summary_csv}")

    # Comparison plots
    for metric in ['f1', 'precision', 'recall', 'eval_loss']:
        plt.figure(figsize=(10, 6))
        for n_clients, hist in all_histories.items():
            plt.plot(hist['round'], hist[metric], label=f'{n_clients} clients')
        plt.title(f'{metric} comparison across scenarios')
        plt.xlabel('Round')
        plt.ylabel(metric)
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        out = plots_dir / f'{metric}_comparison_10_20_50.png'
        plt.savefig(out, dpi=150)
        plt.close()

    return all_histories
