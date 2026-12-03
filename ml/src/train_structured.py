"""Train the Decision Tree and XGBoost structured risk models.

Corrected protocol:

1. Split the raw rows into train/test before fitting anything.
2. Learn imputation values on the training split only.
3. Use the facts-only feature set (``STRICT_MODEL_INPUT_COLUMNS``), which
   excludes ``rejection_reason``, ``diagnosis_code`` and
   ``waiting_period_violation`` because they are decision-derived.
4. Report a majority-class baseline alongside the learned models.
"""

from __future__ import annotations

import argparse

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import load_config
from .metrics import classification_metrics
from .preprocess import (
    DECISION_DERIVED_COLUMNS,
    MODEL_INPUT_COLUMNS,
    STRICT_MODEL_INPUT_COLUMNS,
    align_features,
    fit_preprocess,
    load_raw_csv,
    save_processed_csv,
    transform,
)
from .utils import now_iso, project_path, save_json

SEMANTICS = "P(ombudsman overturns rejection)"
FEATURE_SETS = {
    "strict": (STRICT_MODEL_INPUT_COLUMNS, "strict_facts_only"),
    "legacy": (MODEL_INPUT_COLUMNS, "legacy_includes_decision_fields"),
}


def _metrics_payload(
    name: str,
    metrics: dict,
    n_rows: int,
    n_train: int,
    n_test: int,
    n_features: int,
    feature_set: str,
) -> dict:
    return {
        "model": name,
        "semantics": SEMANTICS,
        "generated_at": now_iso(),
        "n_rows": int(n_rows),
        "n_train": int(n_train),
        "n_test": int(n_test),
        "n_features": int(n_features),
        "feature_set": feature_set,
        "excluded_columns": (
            list(DECISION_DERIVED_COLUMNS)
            if feature_set == "strict_facts_only"
            else []
        ),
        "preprocessing": "fit on training split only",
        "label_mapping": {"0": "upheld", "1": "overturned"},
        "warning": (
            "Synthetic rule-proxy labels, not verified IRDAI decisions. "
            "Use these metrics as a pipeline sanity check, not real-world accuracy."
        ),
        **metrics,
    }


def main(argv: list[str] | None = None) -> None:
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=None, help="Raw claims CSV path.")
    parser.add_argument(
        "--out",
        default=config["paths"]["models"],
        help="Model output directory.",
    )
    parser.add_argument(
        "--feature-set",
        choices=sorted(FEATURE_SETS),
        default="strict",
        help=(
            "strict (default): facts only, excludes decision-derived fields. "
            "legacy: includes rejection_reason for the rule-reproduction demo."
        ),
    )
    args = parser.parse_args(argv)

    feature_columns_in, feature_set = FEATURE_SETS[args.feature_set]
    model_dir = project_path(args.out)
    model_dir.mkdir(parents=True, exist_ok=True)

    frame = load_raw_csv(args.csv)
    if "ombudsman_ruling" not in frame.columns:
        raise ValueError("Raw CSV must contain 'ombudsman_ruling'.")

    targets = (
        frame["ombudsman_ruling"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"upheld": 0, "overturned": 1})
    )
    valid = targets.notna()
    clean_frame = frame.loc[valid].reset_index(drop=True)
    y = targets.loc[valid].astype(int).reset_index(drop=True)

    if y.nunique() < 2:
        raise ValueError("Need both 'upheld' and 'overturned' labels to train.")

    # Split raw rows first. No imputer, encoder or scaler sees the test rows.
    train_frame, test_frame, y_train, y_test = train_test_split(
        clean_frame,
        y,
        test_size=float(config["split"]["test_size"]),
        random_state=int(config["split"]["random_state"]),
        stratify=y,
    )

    preprocess_stats = fit_preprocess(
        train_frame,
        feature_columns=feature_columns_in,
    )
    x_train = transform(train_frame, preprocess_stats)
    feature_columns = list(x_train.columns)
    # One-hot columns can differ between splits; align the test split to train.
    x_test = align_features(transform(test_frame, preprocess_stats), feature_columns)

    save_json(model_dir / "preprocess_stats.json", preprocess_stats)
    save_json(model_dir / "feature_columns.json", feature_columns)
    save_json(model_dir / "label_mapping.json", {"0": "upheld", "1": "overturned"})
    save_processed_csv(clean_frame)

    threshold = float(config["model"]["flag_threshold"])
    n_features = len(feature_columns)

    tree = DecisionTreeClassifier(
        max_depth=6,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=int(config["split"]["random_state"]),
    )
    tree.fit(x_train, y_train)
    tree_probability = tree.predict_proba(x_test)[:, 1]
    tree_metrics = classification_metrics(y_test, tree_probability, threshold)
    joblib.dump(tree, model_dir / "decision_tree.joblib")
    save_json(
        model_dir / "metrics_decision_tree.json",
        _metrics_payload(
            "decision_tree",
            tree_metrics,
            len(clean_frame),
            len(x_train),
            len(x_test),
            n_features,
            feature_set,
        ),
    )

    positive = int((y_train == 1).sum())
    negative = int((y_train == 0).sum())
    scale_pos_weight = negative / positive if positive else 1.0

    xgboost_model = XGBClassifier(
        n_estimators=150,
        max_depth=2,
        learning_rate=0.03,
        min_child_weight=1,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=2.0,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=int(config["split"]["random_state"]),
        n_jobs=1,
    )
    xgboost_model.fit(x_train, y_train)
    xgb_probability = xgboost_model.predict_proba(x_test)[:, 1]
    xgb_metrics = classification_metrics(y_test, xgb_probability, threshold)
    joblib.dump(xgboost_model, model_dir / "xgboost.joblib")
    save_json(
        model_dir / "metrics_xgboost.json",
        _metrics_payload(
            "xgboost",
            xgb_metrics,
            len(clean_frame),
            len(x_train),
            len(x_test),
            n_features,
            feature_set,
        ),
    )

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(x_train, y_train)
    baseline_probability = baseline.predict_proba(x_test)[:, 1]
    baseline_metrics = classification_metrics(
        y_test,
        baseline_probability,
        threshold,
    )
    save_json(
        model_dir / "metrics_baseline.json",
        _metrics_payload(
            "majority_baseline",
            baseline_metrics,
            len(clean_frame),
            len(x_train),
            len(x_test),
            n_features,
            feature_set,
        ),
    )

    for name, metrics in (
        ("decision_tree", tree_metrics),
        ("xgboost", xgb_metrics),
        ("majority_baseline", baseline_metrics),
    ):
        auc = metrics["roc_auc"]
        auc_text = "n/a" if auc is None else f"{auc:.3f}"
        print(
            f"{name}: accuracy={metrics['accuracy']:.3f} "
            f"f1={metrics['f1']:.3f} roc_auc={auc_text}"
        )


if __name__ == "__main__":
    main()
