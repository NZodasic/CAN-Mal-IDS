# project/utils/module_loader.py
# Part of: new_architecture_two_distillation_methods_lcsmc_fl
"""
utils/module_loader — Dynamic python module loading and notebook inspection.
"""

import sys
import json
import importlib.util
from pathlib import Path
from typing import Any, Dict, Optional

def load_python_module_from_path(module_path: Path, module_name: Optional[str] = None) -> Any:
    """Dynamically loads a Python module from a given file path."""
    module_path = Path(module_path)
    if not module_path.exists():
        raise FileNotFoundError(f'Module not found: {module_path}')

    name = module_name or module_path.stem
    spec = importlib.util.spec_from_file_location(name, str(module_path))
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load module from {module_path}')

    module = importlib.util.module_from_spec(spec)
    # Explicitly add the module to sys.modules before execution
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def inspect_original_notebook_distillation(notebook_path: Path) -> Dict[str, Any]:
    """Inspects the original notebook code cells for distillation keywords."""
    import re

    notebook_path = Path(notebook_path)
    if not notebook_path.exists():
        raise FileNotFoundError(f'Original notebook not found: {notebook_path}')

    nb = json.loads(notebook_path.read_text(encoding='utf-8'))
    code_text = "\n".join(
        ''.join(c.get('source', []))
        for c in nb['cells']
        if c.get('cell_type') == 'code'
    )

    signals = {
        'has_p2p_distillation': bool(re.search(r'distill_personalized_to_proxy', code_text)),
        'has_g2p_distillation': bool(re.search(r'distill_proxy_to_personalized', code_text)),
        'has_dkd': bool(re.search(r'decoupled_kd_loss|dkd', code_text, re.I)),
        'has_hint_feature_distill': bool(re.search(r'hint|feature.*distill|normalized_feature', code_text, re.I)),
        'has_confidence_gating': bool(re.search(r'confidence_threshold|confidence_weight', code_text)),
    }

    return signals
