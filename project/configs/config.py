# project/configs/config.py
# Part of: new_architecture_two_distillation_methods_lcsmc_fl
"""
configs — Configuration dataclasses and YAML loading functions.
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml

@dataclass
class ScenarioConfig:
    scenario_name: str
    num_clients: int
    batch_size: int
    local_epochs: int
    num_rounds: int

@dataclass
class BaseRuntimeConfig:
    # Paths
    project_root: str
    dataset_path: str
    split_script: str
    fl_config_script: str
    output_root: str
    results_subdir: str
    checkpoints_subdir: str
    plots_subdir: str
    logs_subdir: str

    # Runtime
    random_seed: int = 42
    use_cuda: bool = True
    use_mixed_precision: bool = False

    # FL defaults
    num_rounds: int = 100
    local_epochs: int = 1
    client_fraction: float = 1.0
    learning_rate_personalized: float = 1.0e-3
    learning_rate_proxy: float = 1.0e-3
    weight_decay: float = 1.0e-5
    optimizer_name: str = 'adam'

    # Dirichlet
    dirichlet_alpha: float = 0.5
    min_samples_per_client: int = 200
    partition_retry: int = 25
    rebalance_tolerance_ratio: float = 0.20

    # IO
    checkpoint_every: int = 10

    # Eval
    test_size: float = 0.2
    multilabel_threshold: float = 0.5
    metric_average_multiclass: str = 'macro'

    # Model
    personalized_base_channels: int = 96
    personalized_num_blocks: int = 4
    proxy_base_channels: int = 48
    proxy_num_blocks: int = 3
    dropout: float = 0.2

    # Distillation p2p
    p2p_distill_epochs: int = 1
    p2p_temperature_start: float = 6.0
    p2p_temperature_end: float = 2.0
    p2p_alpha_start: float = 0.7
    p2p_alpha_end: float = 0.2
    p2p_label_smoothing: float = 0.1
    p2p_confidence_threshold: float = 0.55
    p2p_confidence_sharpness: float = 12.0
    p2p_min_confidence_weight: float = 0.0

    # Distillation g2p
    g2p_distill_epochs: int = 1
    g2p_temperature: float = 4.0
    g2p_ce_weight: float = 1.0
    g2p_kd_weight: float = 1.0
    g2p_dkd_alpha: float = 1.0
    g2p_dkd_beta: float = 8.0
    g2p_hint_weight: float = 20.0
    g2p_hint_layers: int = 3

    # Dynamic scenario list populated from YAML
    scenarios: List[ScenarioConfig] = field(default_factory=list)


def build_scenario_config(base_cfg: BaseRuntimeConfig, num_clients: int) -> ScenarioConfig:
    """Builds or looks up scenario configuration by client count."""
    for scenario in base_cfg.scenarios:
        if scenario.num_clients == num_clients:
            return scenario
    raise ValueError(f"Unsupported scenario num_clients={num_clients}")


def load_config(path: Path) -> BaseRuntimeConfig:
    """Loads and validates project configuration from YAML."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"[configs] Config file not found at {path}")

    with open(path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    # Helper function to get nested keys and raise KeyError if missing
    def get_val(keys_str: str, default=None):
        keys = keys_str.split('.')
        curr = cfg
        for k in keys:
            if not isinstance(curr, dict) or k not in curr:
                if default is not None:
                    return default
                raise KeyError(f"[configs] Required key '{keys_str}' missing from config at {path}")
            curr = curr[k]
        return curr

    # Load paths
    project_root = get_val('paths.project_root')
    dataset_path = get_val('paths.dataset')
    split_script = get_val('paths.split_script')
    fl_config_script = get_val('paths.fl_config_script')
    output_root = get_val('paths.output_root')
    results_subdir = get_val('paths.results_subdir')
    checkpoints_subdir = get_val('paths.checkpoints_subdir')
    plots_subdir = get_val('paths.plots_subdir')
    logs_subdir = get_val('paths.logs_subdir')

    # Load runtime
    random_seed = get_val('runtime.random_seed')
    use_cuda = get_val('runtime.use_cuda')
    use_mixed_precision = get_val('runtime.use_mixed_precision')

    # Load fl
    num_rounds = get_val('fl.num_rounds')
    local_epochs = get_val('fl.local_epochs')
    client_fraction = get_val('fl.client_fraction')
    learning_rate_personalized = get_val('fl.learning_rate_personalized')
    learning_rate_proxy = get_val('fl.learning_rate_proxy')
    weight_decay = get_val('fl.weight_decay')
    optimizer_name = get_val('fl.optimizer_name')
    dirichlet_alpha = get_val('fl.dirichlet_alpha')
    min_samples_per_client = get_val('fl.min_samples_per_client')
    partition_retry = get_val('fl.partition_retry')
    rebalance_tolerance_ratio = get_val('fl.rebalance_tolerance_ratio')
    checkpoint_every = get_val('fl.checkpoint_every')

    # Load evaluation
    test_size = get_val('evaluation.test_size')
    multilabel_threshold = get_val('evaluation.multilabel_threshold')
    metric_average_multiclass = get_val('evaluation.metric_average_multiclass')

    # Load model
    personalized_base_channels = get_val('model.personalized_base_channels')
    personalized_num_blocks = get_val('model.personalized_num_blocks')
    proxy_base_channels = get_val('model.proxy_base_channels')
    proxy_num_blocks = get_val('model.proxy_num_blocks')
    dropout = get_val('model.dropout')

    # Load distillation p2p
    p2p_distill_epochs = get_val('distillation.p2p.epochs')
    p2p_temperature_start = get_val('distillation.p2p.temperature_start')
    p2p_temperature_end = get_val('distillation.p2p.temperature_end')
    p2p_alpha_start = get_val('distillation.p2p.alpha_start')
    p2p_alpha_end = get_val('distillation.p2p.alpha_end')
    p2p_label_smoothing = get_val('distillation.p2p.label_smoothing')
    p2p_confidence_threshold = get_val('distillation.p2p.confidence_threshold')
    p2p_confidence_sharpness = get_val('distillation.p2p.confidence_sharpness')
    p2p_min_confidence_weight = get_val('distillation.p2p.min_confidence_weight')

    # Load distillation g2p
    g2p_distill_epochs = get_val('distillation.g2p.epochs')
    g2p_temperature = get_val('distillation.g2p.temperature')
    g2p_ce_weight = get_val('distillation.g2p.ce_weight')
    g2p_kd_weight = get_val('distillation.g2p.kd_weight')
    g2p_dkd_alpha = get_val('distillation.g2p.dkd_alpha')
    g2p_dkd_beta = get_val('distillation.g2p.dkd_beta')
    g2p_hint_weight = get_val('distillation.g2p.hint_weight')
    g2p_hint_layers = get_val('distillation.g2p.hint_layers')

    # Load scenarios
    scenarios_raw = get_val('scenarios')
    scenarios_list = []
    for sc in scenarios_raw:
        sc_name = sc.get('name')
        sc_num_clients = sc.get('num_clients')
        sc_batch_size = sc.get('batch_size')
        sc_local_epochs = sc.get('local_epochs')
        sc_num_rounds = sc.get('num_rounds')
        if any(v is None for v in [sc_name, sc_num_clients, sc_batch_size, sc_local_epochs, sc_num_rounds]):
            raise KeyError(f"[configs] Scenario config is missing required fields in {path}")
        scenarios_list.append(
            ScenarioConfig(
                scenario_name=sc_name,
                num_clients=sc_num_clients,
                batch_size=sc_batch_size,
                local_epochs=sc_local_epochs,
                num_rounds=sc_num_rounds,
            )
        )

    return BaseRuntimeConfig(
        project_root=project_root,
        dataset_path=dataset_path,
        split_script=split_script,
        fl_config_script=fl_config_script,
        output_root=output_root,
        results_subdir=results_subdir,
        checkpoints_subdir=checkpoints_subdir,
        plots_subdir=plots_subdir,
        logs_subdir=logs_subdir,
        random_seed=random_seed,
        use_cuda=use_cuda,
        use_mixed_precision=use_mixed_precision,
        num_rounds=num_rounds,
        local_epochs=local_epochs,
        client_fraction=client_fraction,
        learning_rate_personalized=learning_rate_personalized,
        learning_rate_proxy=learning_rate_proxy,
        weight_decay=weight_decay,
        optimizer_name=optimizer_name,
        dirichlet_alpha=dirichlet_alpha,
        min_samples_per_client=min_samples_per_client,
        partition_retry=partition_retry,
        rebalance_tolerance_ratio=rebalance_tolerance_ratio,
        checkpoint_every=checkpoint_every,
        test_size=test_size,
        multilabel_threshold=multilabel_threshold,
        metric_average_multiclass=metric_average_multiclass,
        personalized_base_channels=personalized_base_channels,
        personalized_num_blocks=personalized_num_blocks,
        proxy_base_channels=proxy_base_channels,
        proxy_num_blocks=proxy_num_blocks,
        dropout=dropout,
        p2p_distill_epochs=p2p_distill_epochs,
        p2p_temperature_start=p2p_temperature_start,
        p2p_temperature_end=p2p_temperature_end,
        p2p_alpha_start=p2p_alpha_start,
        p2p_alpha_end=p2p_alpha_end,
        p2p_label_smoothing=p2p_label_smoothing,
        p2p_confidence_threshold=p2p_confidence_threshold,
        p2p_confidence_sharpness=p2p_confidence_sharpness,
        p2p_min_confidence_weight=p2p_min_confidence_weight,
        g2p_distill_epochs=g2p_distill_epochs,
        g2p_temperature=g2p_temperature,
        g2p_ce_weight=g2p_ce_weight,
        g2p_kd_weight=g2p_kd_weight,
        g2p_dkd_alpha=g2p_dkd_alpha,
        g2p_dkd_beta=g2p_dkd_beta,
        g2p_hint_weight=g2p_hint_weight,
        g2p_hint_layers=g2p_hint_layers,
        scenarios=scenarios_list,
    )


# Compatibility alias
load_fl_config = load_config
