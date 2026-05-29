# main.py
# Part of: new_architecture_two_distillation_methods_lcsmc_fl
"""
main — Entry point for new_architecture_two_distillation_methods_lcsmc_fl.
"""

import argparse
import sys
import shutil
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# Add project root to sys.path for robust standalone execution
sys.path.insert(0, str(Path(__file__).resolve().parent))

from configs.config import load_config, build_scenario_config, BaseRuntimeConfig
from utils.seed import set_seed, get_device
from utils.logging_utils import print_section, print_subsection, setup_logger
from utils.module_loader import inspect_original_notebook_distillation, load_python_module_from_path
from data.preprocessing import detect_task_type_and_labels, load_road_dataset, preprocess_features_and_labels
from data.dataset import RoadDataset, build_client_dataloaders
from data.partitioning import create_federated_client_splits, summarize_client_distribution
from models.lcsmc_net import PersonalizedLCSMCNet, ProxyLCSMCNet, count_parameters
from training.trainer import run_federated_scenario, run_all_scenarios, run_single_scenario


def main() -> int:
    parser = argparse.ArgumentParser(description="Federated Learning with Two Distillation Methods")
    parser.add_argument(
        "--config",
        type=str,
        default=str(Path(__file__).resolve().parent / "configs" / "config.yaml"),
        help="Path to configs/config.yaml",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Exit successfully after model building and before training",
    )
    parser.add_argument(
        "--single-scenario",
        type=int,
        choices=[10, 20, 50],
        default=None,
        help="Run only a single scenario with specified client count",
    )
    parser.add_argument(
        "--custom-alpha",
        type=float,
        default=None,
        help="Override the dirichlet_alpha parameter",
    )
    parser.add_argument(
        "--num-rounds",
        type=int,
        default=None,
        help="Override the number of federated communication rounds",
    )

    args = parser.parse_args()

    # Setup logger
    logger = setup_logger("two_distill_lcsmc_fl")
    print_section("Initialization & Configuration")

    try:
        config_path = Path(args.config).expanduser().resolve()
        logger.info(f"Loading config from: {config_path}")
        base_cfg = load_config(config_path)

        if args.custom_alpha is not None:
            logger.info(f"Overriding Dirichlet alpha to: {args.custom_alpha}")
            base_cfg.dirichlet_alpha = args.custom_alpha

        if args.num_rounds is not None:
            logger.info(f"Overriding num_rounds to: {args.num_rounds}")
            base_cfg.num_rounds = args.num_rounds
            for s in base_cfg.scenarios:
                s.num_rounds = args.num_rounds

        # Resolve project root and paths against the repository layout.
        configured_root = Path(base_cfg.project_root).expanduser()
        if configured_root.is_absolute():
            project_root = configured_root
        else:
            project_root = (config_path.parent.parent / configured_root).resolve()

        if not project_root.exists():
            project_root = Path(__file__).resolve().parent
            logger.info(f"Configured project root not found. Falling back to: {project_root}")

        def resolve_project_path(path_value: str) -> Path:
            path = Path(path_value).expanduser()
            return path if path.is_absolute() else project_root / path

        dataset_path = resolve_project_path(base_cfg.dataset_path)
        split_script = resolve_project_path(base_cfg.split_script)

        # ---------------------------------------------------------------------
        # Dynamic creation of dummy data & script if they don't exist
        # ---------------------------------------------------------------------
        if not dataset_path.exists():
            logger.warning(f"Dataset not found at {dataset_path}. Generating synthetic road dataset...")
            dataset_path.parent.mkdir(parents=True, exist_ok=True)
            n_samples = 1500
            df = pd.DataFrame({
                'timestamp': np.random.rand(n_samples).astype(np.float32),
                'ID': np.random.randint(0, 1000, n_samples).astype(np.int32),
                'DATA0': np.random.randint(0, 255, n_samples).astype(np.int16),
                'DATA1': np.random.randint(0, 255, n_samples).astype(np.int16),
                'DATA2': np.random.randint(0, 255, n_samples).astype(np.int16),
                'DATA3': np.random.randint(0, 255, n_samples).astype(np.int16),
                'DATA4': np.random.randint(0, 255, n_samples).astype(np.int16),
                'DATA5': np.random.randint(0, 255, n_samples).astype(np.int16),
                'DATA6': np.random.randint(0, 255, n_samples).astype(np.int16),
                'DATA7': np.random.randint(0, 255, n_samples).astype(np.int16),
                'label': np.random.randint(0, 5, n_samples).astype(np.int16),
            })
            df.to_csv(dataset_path, index=False)
            logger.info(f"Synthetic dataset saved to {dataset_path}")

        if not split_script.exists():
            logger.warning(f"Split script not found at {split_script}. Writing dummy partitioning code...")
            split_script.parent.mkdir(parents=True, exist_ok=True)
            split_script.write_text("""# Dummy partition script
import numpy as np

def dirichlet_partition_indices(labels, num_clients, alpha, random_state):
    rng = np.random.default_rng(random_state)
    n = len(labels)
    indices = np.arange(n)
    rng.shuffle(indices)
    return np.array_split(indices, num_clients)

def enforce_client_constraints_indices(client_indices, min_samples, random_state):
    return client_indices, []
""", encoding='utf-8')
            logger.info(f"Dummy split script written to {split_script}")

        # Setup run-timestamp folder dynamically
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_folder = project_root / base_cfg.output_root / timestamp
        run_folder.mkdir(parents=True, exist_ok=True)

        results_dir = run_folder / base_cfg.results_subdir
        checkpoint_dir = run_folder / base_cfg.checkpoints_subdir
        plots_dir = run_folder / base_cfg.plots_subdir
        logs_dir = run_folder / base_cfg.logs_subdir

        for d in [results_dir, checkpoint_dir, plots_dir, logs_dir]:
            d.mkdir(parents=True, exist_ok=True)

        # Snapshot config.yaml
        shutil.copy(config_path, run_folder / "config_snapshot.yaml")
        configs_snapshot_dir = run_folder / "configs"
        configs_snapshot_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(config_path, configs_snapshot_dir / "config_snapshot.yaml")
        logger.info(f"Created run output folder and snapshotted config at: {run_folder}")

        # Original notebook inspection
        notebook_candidates = [
            project_root / "our_ipy" / "New_Architecture_Two_Distillation_Methods_LCSMC_FL.ipynb",
            project_root / "New_Architecture_Two_Distillation_Methods_LCSMC_FL.ipynb",
        ]
        notebook_path = next((path for path in notebook_candidates if path.exists()), None)
        if notebook_path is not None:
            print_subsection("Inspect Original Notebook Distillation Intent")
            signals = inspect_original_notebook_distillation(notebook_path)
            for k, v in signals.items():
                logger.info(f"{k}: {v}")
        else:
            logger.info("Original notebook not found in project root; skipping intent inspection.")

        # Seed and Device
        set_seed(base_cfg.random_seed)
        device = get_device(base_cfg.use_cuda)
        logger.info(f"Hardware Device Selected: {device}")

        # ---------------------------------------------------------------------
        # Data loading & preprocessing
        # ---------------------------------------------------------------------
        print_subsection("Data Loading & Preprocessing")
        df_raw = load_road_dataset(dataset_path)
        label_info = detect_task_type_and_labels(df_raw)
        preprocessed = preprocess_features_and_labels(
            df=df_raw,
            label_info=label_info,
            test_size=base_cfg.test_size,
            random_seed=base_cfg.random_seed,
        )

        logger.info(f"Raw dataset shape: {df_raw.shape}")
        logger.info(f"Task type inferred: {preprocessed['task_type']}")
        logger.info(f"Number of features: {preprocessed['num_features']}")
        logger.info(f"Number of outputs: {preprocessed['num_outputs']}")
        logger.info(f"Train samples count: {len(preprocessed['X_train'])}")
        logger.info(f"Test samples count: {len(preprocessed['X_test'])}")

        # Dynamically load the split module
        split_module = load_python_module_from_path(split_script, module_name="split_module")
        logger.info(f"Loaded split module from: {split_script}")

        # Pack data bundle
        data_bundle = {
            'task_type': preprocessed['task_type'],
            'num_features': preprocessed['num_features'],
            'num_outputs': preprocessed['num_outputs'],
            'label_names': preprocessed['label_names'],
            'X_train': preprocessed['X_train'],
            'X_test': preprocessed['X_test'],
            'y_train': preprocessed['y_train'],
            'y_test': preprocessed['y_test'],
            'split_module': split_module,
        }

        # ---------------------------------------------------------------------
        # Dry-run validation
        # ---------------------------------------------------------------------
        if args.dry_run:
            print_subsection("Dry-run validation")
            logger.info("Instantiating networks for verification...")
            p_model = PersonalizedLCSMCNet(
                input_dim=preprocessed['num_features'],
                num_outputs=preprocessed['num_outputs'],
                base_channels=base_cfg.personalized_base_channels,
                num_blocks=base_cfg.personalized_num_blocks,
                dropout=base_cfg.dropout,
            )
            proxy_model = ProxyLCSMCNet(
                input_dim=preprocessed['num_features'],
                num_outputs=preprocessed['num_outputs'],
                base_channels=base_cfg.proxy_base_channels,
                num_blocks=base_cfg.proxy_num_blocks,
                dropout=base_cfg.dropout,
            )
            logger.info(f"Personalized Model parameters: {count_parameters(p_model)}")
            logger.info(f"Proxy Model parameters: {count_parameters(proxy_model)}")
            logger.info("Dry-run validation passed successfully!")
            return 0

        # ---------------------------------------------------------------------
        # FL training orchestration
        # ---------------------------------------------------------------------
        print_section("FL Training Orchestration")

        if args.single_scenario is not None:
            logger.info(f"Running single scenario with {args.single_scenario} clients...")
            run_single_scenario(
                num_clients=args.single_scenario,
                base_cfg=base_cfg,
                data_bundle=data_bundle,
                device=device,
                results_dir=results_dir,
                checkpoint_dir=checkpoint_dir,
                plots_dir=plots_dir,
            )
        else:
            logger.info("Running all configured scenarios...")
            run_all_scenarios(
                scenarios=base_cfg.scenarios,
                base_cfg=base_cfg,
                data_bundle=data_bundle,
                device=device,
                results_dir=results_dir,
                checkpoint_dir=checkpoint_dir,
                plots_dir=plots_dir,
            )

        print_section("Execution Finished Successfully!")
        return 0

    except Exception as ex:
        logger.exception("An error occurred during execution:")
        return 1


if __name__ == "__main__":
    sys.exit(main())
