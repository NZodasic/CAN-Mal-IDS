# project/data/dataset.py
# Part of: new_architecture_two_distillation_methods_lcsmc_fl
"""
data/dataset — PyTorch Dataset and DataLoader construction.
"""

from typing import Dict, List
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset

class RoadDataset(Dataset):
    """Custom PyTorch Dataset wrapper for tabular road intrusion data."""
    def __init__(self, X: np.ndarray, y: np.ndarray, task_type: str):
        self.X = X.astype(np.float32, copy=False)
        self.y = y
        self.task_type = task_type

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        x = torch.from_numpy(self.X[idx])
        if self.task_type == 'multilabel':
            target = torch.from_numpy(self.y[idx].astype(np.float32, copy=False))
        else:
            target = torch.tensor(int(self.y[idx]), dtype=torch.long)
        return x, target


def build_client_dataloaders(
    train_dataset: RoadDataset,
    client_indices: List[np.ndarray],
    batch_size: int,
    num_workers: int = 0,
) -> Dict[int, DataLoader]:
    """Builds a dictionary of DataLoader instances, one for each client."""
    loaders = {}
    for cid, idx in enumerate(client_indices):
        subset = Subset(train_dataset, idx.tolist())
        loaders[cid] = DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
        )
    return loaders
