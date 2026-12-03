from __future__ import annotations

from copy import deepcopy
from typing import Any

from .utils import load_json, project_path

DEFAULT_CONFIG: dict[str, Any] = {
    "data": {
        "raw_csv": "data/synthetic/claims.csv",
        "external_csv": "src/indian_health_insurance_claims_with_synthetic_labels.csv",
        "external_labeled_csv": "data/external/claims_labeled.csv",
        "processed_csv": "data/processed/claims_clean.csv",
        "default_rows": 400,
        "seed": 42,
    },
    "split": {"test_size": 0.2, "random_state": 42},
    "model": {
        "preferred_risk_model": "xgboost",
        "preferred_tolerance": 0.02,
        "flag_threshold": 0.5,
    },
    "rl": {"positive_reward": 1, "negative_reward": -1},
    "archive": {
        "claims_csv": "data/archive/claims_main.csv",
        "denial_labels_csv": "data/archive/denial_labels.csv",
        "payer_rules_csv": "data/archive/payer_rules.csv",
        "split_csv": "data/archive/train_test_split.csv",
        "model_dir": "models/archive",
        "threshold": 0.5,
    },
    "audit": {
        "dataset_csv": "src/indian_health_insurance_claims_with_synthetic_labels.csv",
        "proxy_csv": "data/external/claims_proxy_labeled.csv",
        "output_dir": "models/audit",
        "report_md": "docs/audit_report.md",
    },
    "paths": {
        "models": "models",
        "logs": "logs",
        "contracts": "docs/contracts.md",
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config() -> dict[str, Any]:
    """Load config/config.json with defaults filled in."""
    path = project_path("config", "config.json")
    if not path.exists():
        return deepcopy(DEFAULT_CONFIG)
    return _deep_merge(DEFAULT_CONFIG, load_json(path))
