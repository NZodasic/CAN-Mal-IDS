# project/data/preprocessing.py
# Part of: new_architecture_two_distillation_methods_lcsmc_fl
"""
data/preprocessing — Data loading, parsing, and preprocessing utilities.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

logger = logging.getLogger('two_distill_lcsmc_fl')

def _parse_multilabel_string(v: str) -> List[str]:
    """Parses a string representing a list of labels into a Python list of strings."""
    txt = str(v).strip()
    if not txt:
        return []
    for token in ['[', ']', '"', "'"]:
        txt = txt.replace(token, '')
    if ';' in txt:
        out = [x.strip() for x in txt.split(';') if x.strip()]
    elif ',' in txt:
        out = [x.strip() for x in txt.split(',') if x.strip()]
    elif '|' in txt:
        out = [x.strip() for x in txt.split('|') if x.strip()]
    else:
        out = [txt]
    return out


def infer_label_columns(df: pd.DataFrame) -> Dict[str, Any]:
    """Infers the label columns and task type from the DataFrame schema."""
    cols = list(df.columns)
    lower_map = {c.lower(): c for c in cols}

    # Multi-label by explicit columns
    ml_cols = [c for c in cols if c.lower().startswith('label_') or c.lower().startswith('target_') or c.lower().startswith('y_')]
    if ml_cols:
        all_binary = True
        for c in ml_cols:
            uniq = pd.to_numeric(df[c], errors='coerce').dropna().unique()
            if len(uniq) > 0 and not set(np.unique(uniq)).issubset({0, 1}):
                all_binary = False
                break
        if all_binary:
            return {
                'task_type': 'multilabel',
                'label_columns': ml_cols,
                'label_source': 'multi_hot_columns',
            }

    if 'label' in lower_map:
        col = lower_map['label']
        s = df[col]
        if s.dtype == object:
            probe = s.dropna().astype(str).head(2000)
            if probe.str.contains(r'\[|\]|,|;|\|').any():
                return {
                    'task_type': 'multilabel',
                    'label_columns': [col],
                    'label_source': 'string_multilabel',
                }
        numeric = pd.to_numeric(s, errors='coerce')
        uniq = numeric.dropna().unique()
        if len(uniq) <= 2 and set(np.unique(uniq)).issubset({0, 1}):
            return {
                'task_type': 'binary',
                'label_columns': [col],
                'label_source': 'single_label_column',
            }
        return {
            'task_type': 'multiclass',
            'label_columns': [col],
            'label_source': 'single_label_column',
        }

    # fallback
    return {
        'task_type': 'multiclass',
        'label_columns': [cols[-1]],
        'label_source': 'fallback_last_column',
    }


def detect_task_type_and_labels(df: pd.DataFrame) -> Dict[str, Any]:
    """Compatibility alias expected by orchestration docs."""
    return infer_label_columns(df)


def load_road_dataset(dataset_path: Path) -> pd.DataFrame:
    """Loads the road dataset CSV with optimized dtypes."""
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"[data.preprocessing] Dataset not found: {dataset_path}")

    dtype_map = {
        'timestamp': 'float32',
        'ID': 'int32',
        'DATA0': 'int16',
        'DATA1': 'int16',
        'DATA2': 'int16',
        'DATA3': 'int16',
        'DATA4': 'int16',
        'DATA5': 'int16',
        'DATA6': 'int16',
        'DATA7': 'int16',
        'label': 'int16',
    }

    try:
        df = pd.read_csv(dataset_path, dtype=dtype_map, low_memory=False)
    except Exception as ex:
        logger.warning(f'Fallback read_csv without dtype_map because: {ex}')
        df = pd.read_csv(dataset_path, low_memory=False)

    return df


def preprocess_features_and_labels(
    df: pd.DataFrame,
    label_info: Dict[str, Any],
    test_size: float,
    random_seed: int,
) -> Dict[str, Any]:
    """Builds train/test arrays with standard scaling and categorical encoding."""
    df = df.copy()

    # Missing value handling
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in df.columns if c not in numeric_cols]

    for c in numeric_cols:
        med = df[c].median() if df[c].notna().any() else 0
        df[c] = df[c].fillna(med)
    for c in cat_cols:
        df[c] = df[c].fillna('unknown').astype(str)

    label_columns = label_info['label_columns']
    feature_columns = [c for c in df.columns if c not in label_columns]

    # Encode categorical features
    X_df = df[feature_columns].copy()
    for c in X_df.columns:
        if X_df[c].dtype == object:
            X_df[c] = X_df[c].astype('category').cat.codes.astype('int32')

    X = X_df.to_numpy(dtype=np.float32, copy=True)
    scaler = StandardScaler()
    X = scaler.fit_transform(X).astype(np.float32)

    task_type = label_info['task_type']

    if task_type == 'multilabel' and len(label_columns) > 1:
        y = df[label_columns].to_numpy(dtype=np.float32, copy=True)
        label_names = label_columns
    elif task_type == 'multilabel' and len(label_columns) == 1:
        parsed = df[label_columns[0]].fillna('').astype(str).map(_parse_multilabel_string).tolist()
        vocab = sorted({item for arr in parsed for item in arr})
        idx = {name: i for i, name in enumerate(vocab)}
        y = np.zeros((len(parsed), len(vocab)), dtype=np.float32)
        for i, arr in enumerate(parsed):
            for name in arr:
                if name in idx:
                    y[i, idx[name]] = 1.0
        label_names = vocab
    else:
        y_raw = df[label_columns[0]]
        if y_raw.dtype == object:
            le = LabelEncoder()
            y = le.fit_transform(y_raw.astype(str)).astype(np.int64)
            label_names = [str(x) for x in le.classes_]
        else:
            y_numeric = pd.to_numeric(y_raw, errors='coerce').fillna(0).astype(int)
            raw_vals = y_numeric.to_numpy()
            classes = sorted(np.unique(raw_vals).tolist())
            mapper = {c: i for i, c in enumerate(classes)}
            y = np.array([mapper[v] for v in raw_vals], dtype=np.int64)
            label_names = [str(c) for c in classes]

        if len(label_names) == 2:
            task_type = 'binary'
        else:
            task_type = 'multiclass'

    # Train/test split
    if task_type in {'binary', 'multiclass'}:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_seed,
            stratify=y,
        )
    else:
        # Multilabel stratify is non-trivial without iterative stratification.
        # DEV-NOTE: use random split with fixed seed.
        # Assumption: use random split with fixed seed.
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_seed,
            shuffle=True,
        )

    return {
        'task_type': task_type,
        'feature_columns': feature_columns,
        'label_columns': label_columns,
        'label_names': label_names,
        'num_features': int(X.shape[1]),
        'num_outputs': int(y.shape[1] if y.ndim == 2 else len(np.unique(y))),
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'scaler': scaler,
    }
