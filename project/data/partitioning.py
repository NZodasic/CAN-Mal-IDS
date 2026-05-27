# project/data/partitioning.py
# Part of: new_architecture_two_distillation_methods_lcsmc_fl
"""
data/partitioning — Dirichlet and non-IID partitioning logic with constraints.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger('two_distill_lcsmc_fl')

def build_partition_targets(y_train: np.ndarray, task_type: str) -> np.ndarray:
    """Builds integer targets suitable for Dirichlet partitioning."""
    if task_type in {'binary', 'multiclass'}:
        return y_train.astype(np.int64, copy=False)

    # Multilabel: compress multi-hot row -> hash-like int key
    if y_train.ndim != 2:
        raise ValueError('Expected 2D y_train for multilabel case')

    max_bits = min(y_train.shape[1], 20)
    bits = (y_train[:, :max_bits] > 0.5).astype(np.int64)
    weights = (2 ** np.arange(max_bits)).astype(np.int64)
    return (bits @ weights).astype(np.int64)


def repair_small_clients(
    client_indices: List[np.ndarray],
    min_samples: int,
    random_state: int,
) -> List[np.ndarray]:
    """Preserves client count by moving samples from larger clients to smaller ones."""
    rng = np.random.default_rng(random_state)
    clients = [arr.copy() for arr in client_indices]

    for _ in range(20000):
        sizes = np.array([len(c) for c in clients])
        too_small = np.where(sizes < min_samples)[0]
        if len(too_small) == 0:
            break

        small_id = int(too_small[0])
        large_id = int(np.argmax(sizes))
        if sizes[large_id] <= min_samples:
            break

        need = int(min_samples - sizes[small_id])
        can_move = int(max(0, sizes[large_id] - min_samples))
        move_count = min(need, can_move)
        if move_count <= 0:
            break

        src = clients[large_id]
        rng.shuffle(src)
        moved = src[:move_count]
        clients[large_id] = src[move_count:]
        clients[small_id] = np.concatenate([clients[small_id], moved])

    return clients


def validate_client_split(client_indices: List[np.ndarray], n_train_samples: int, min_samples: int) -> Dict[str, Any]:
    """Validates that no samples were lost or duplicated and all clients meet min_samples."""
    if len(client_indices) == 0:
        return {'ok': False, 'reason': 'empty client list'}

    cat = np.concatenate(client_indices)
    unique = np.unique(cat)
    no_loss = len(cat) == n_train_samples
    no_dup = len(unique) == n_train_samples
    no_empty = all(len(x) > 0 for x in client_indices)
    min_ok = all(len(x) >= min_samples for x in client_indices)

    return {
        'ok': bool(no_loss and no_dup and no_empty and min_ok),
        'no_loss': no_loss,
        'no_dup': no_dup,
        'no_empty': no_empty,
        'min_ok': min_ok,
        'num_clients': len(client_indices),
        'min_client_size': int(min(len(x) for x in client_indices)),
        'max_client_size': int(max(len(x) for x in client_indices)),
        'mean_client_size': float(np.mean([len(x) for x in client_indices])),
    }


def create_federated_client_splits(
    X_train: np.ndarray,
    y_train: np.ndarray,
    task_type: str,
    num_clients: int,
    alpha: float,
    min_samples_per_client: int,
    seed: int,
    max_retry: int,
    split_module: Any,
) -> Dict[str, Any]:
    """Applies dynamic partitioning on client targets and validates consistency."""
    partition_targets = build_partition_targets(y_train, task_type)

    best = None
    best_score = -1e18

    for attempt in range(max_retry):
        rs = seed + attempt * 37 + num_clients * 13

        raw = split_module.dirichlet_partition_indices(
            labels=partition_targets,
            num_clients=num_clients,
            alpha=alpha,
            random_state=rs,
        )

        repaired = repair_small_clients(raw, min_samples=min_samples_per_client, random_state=rs)
        val = validate_client_split(repaired, len(X_train), min_samples=min_samples_per_client)

        if not val['ok'] and hasattr(split_module, 'enforce_client_constraints_indices'):
            filtered, removed = split_module.enforce_client_constraints_indices(
                client_indices=repaired,
                min_samples=min_samples_per_client,
                random_state=rs,
            )
            val_filtered = validate_client_split(filtered, len(X_train), min_samples=min_samples_per_client)
            candidate = filtered
            validation = val_filtered
            removed_clients = removed
        else:
            candidate = repaired
            validation = val
            removed_clients = []

        if not validation['no_loss'] or not validation['no_dup']:
            continue

        sizes = np.array([len(x) for x in candidate], dtype=np.float64)
        size_cv = float(sizes.std() / (sizes.mean() + 1e-12))

        if task_type in {'binary', 'multiclass'}:
            global_labels = set(np.unique(y_train).tolist())
            cover = []
            for idx in candidate:
                local_labels = set(np.unique(y_train[idx]).tolist())
                cover.append(len(local_labels) / max(1, len(global_labels)))
            coverage_mean = float(np.mean(cover))
        else:
            total_labels = y_train.shape[1]
            cover = []
            for idx in candidate:
                label_present = (y_train[idx].sum(axis=0) > 0).sum()
                cover.append(label_present / max(1, total_labels))
            coverage_mean = float(np.mean(cover))

        score = coverage_mean - size_cv - 0.01 * len(removed_clients)

        out = {
            'client_indices': candidate,
            'validation': validation,
            'coverage_mean': coverage_mean,
            'size_cv': size_cv,
            'removed_clients': removed_clients,
            'attempt': attempt + 1,
            'score': score,
            'partition_targets': partition_targets,
        }

        if score > best_score:
            best = out
            best_score = score

    if best is None:
        raise RuntimeError(
            f"[data.partitioning] Could not produce valid split for "
            f"num_clients={num_clients} after {max_retry} attempts."
        )

    return best


def summarize_client_distribution(client_indices: List[np.ndarray], y_train: np.ndarray, task_type: str) -> pd.DataFrame:
    """Summarizes label/sample distribution across clients as a DataFrame."""
    rows = []
    if task_type in {'binary', 'multiclass'}:
        global_labels = sorted(np.unique(y_train).tolist())
        for cid, idx in enumerate(client_indices):
            y_local = y_train[idx]
            row = {
                'client_id': cid,
                'num_samples': int(len(idx)),
                'num_unique_labels': int(len(np.unique(y_local))),
            }
            for lb in global_labels:
                row[f'class_{int(lb)}_count'] = int((y_local == lb).sum())
            rows.append(row)
    else:
        n_labels = y_train.shape[1]
        for cid, idx in enumerate(client_indices):
            y_local = y_train[idx]
            row = {
                'client_id': cid,
                'num_samples': int(len(idx)),
                'num_labels_present': int((y_local.sum(axis=0) > 0).sum()),
            }
            for j in range(n_labels):
                row[f'label_{j}_pos'] = int(y_local[:, j].sum())
            rows.append(row)

    return pd.DataFrame(rows)


def plot_samples_per_client(client_summary: pd.DataFrame, scenario_name: str, plots_dir: Path) -> Path:
    """Generates and saves a bar plot of sample distribution across clients."""
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    plt.figure(figsize=(12, 4))
    plt.bar(client_summary['client_id'].astype(str), client_summary['num_samples'])
    plt.title(f'Samples per client - {scenario_name}')
    plt.xlabel('Client ID')
    plt.ylabel('Num samples')
    plt.xticks(rotation=90)
    plt.tight_layout()
    out_path = plots_dir / f'samples_per_client_{scenario_name}.png'
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path
