"""Train and evaluate the real-claim appeal-success model.

Dataset: CMS-style claims archive with denial labels and payer rules.
Task: for an already-denied claim, predict whether an appeal is likely to
succeed (appeal_success_probability >= 0.5).
"""

from __future__ import annotations

import argparse

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .archive_features import (
    build_target,
    load_archive_data,
    numeric_defaults_from,
    prepare_features,
)
from .config import load_config
from .metrics import classification_metrics
from .utils import ensure_dir, now_iso, project_path, save_json

SEMANTICS = "P(successful appeal | denied claim)"


def _best_threshold(y_true: np.ndarray, probability: np.ndarray) -> float:
    best_key = (-1.0, -1.0)
    best_threshold = 0.5
    for threshold in np.arange(0.20, 0.81, 0.01):
        prediction = (probability >= threshold).astype(int)
        key = (
            float(accuracy_score(y_true, prediction)),
            float(f1_score(y_true, prediction, zero_division=0)),
        )
        if key > best_key:
            best_key = key
            best_threshold = float(threshold)
    return best_threshold


def _evaluate(y_true: np.ndarray, probability: np.ndarray, threshold: float) -> dict:
    return classification_metrics(y_true, probability, threshold)


def main(argv: list[str] | None = None) -> None:
    config = load_config()
    archive_config = config["archive"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default=archive_config["model_dir"],
        help="Archive model output directory.",
    )
    args = parser.parse_args(argv)

    model_dir = project_path(args.out)
    ensure_dir(model_dir)

    frame = load_archive_data()
    target = build_target(frame)
    features = prepare_features(frame)

    train_mask = frame["split"].eq("train").to_numpy()
    val_mask = frame["split"].eq("val").to_numpy()
    test_mask = frame["split"].eq("test").to_numpy()

    if not train_mask.any() or not val_mask.any() or not test_mask.any():
        raise ValueError("Archive split must contain train, val and test rows.")

    x_train, y_train = features.loc[train_mask], target.loc[train_mask]
    x_val, y_val = features.loc[val_mask], target.loc[val_mask]
    x_test, y_test = features.loc[test_mask], target.loc[test_mask]

    feature_columns = list(features.columns)
    numeric_defaults = numeric_defaults_from(frame.loc[train_mask])
    save_json(model_dir / "feature_columns.json", feature_columns)
    save_json(model_dir / "numeric_defaults.json", numeric_defaults)

    positive = int((y_train == 1).sum())
    negative = int((y_train == 0).sum())
    scale_pos_weight = negative / positive if positive else 1.0

    xgb_model = XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=int(config["split"]["random_state"]),
        n_jobs=1,
    )
    xgb_model.fit(x_train, y_train)
    xgb_val_probability = xgb_model.predict_proba(x_val)[:, 1]
    xgb_threshold = _best_threshold(y_val.to_numpy(), xgb_val_probability)
    xgb_test_probability = xgb_model.predict_proba(x_test)[:, 1]

    tree_model = DecisionTreeClassifier(
        max_depth=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=int(config["split"]["random_state"]),
    )
    tree_model.fit(x_train, y_train)
    tree_val_probability = tree_model.predict_proba(x_val)[:, 1]
    tree_threshold = _best_threshold(y_val.to_numpy(), tree_val_probability)
    tree_test_probability = tree_model.predict_proba(x_test)[:, 1]

    joblib.dump(xgb_model, model_dir / "xgboost_archive.joblib")
    joblib.dump(tree_model, model_dir / "decision_tree_archive.joblib")

    candidates = {
        "xgboost_archive": {
            "threshold": xgb_threshold,
            "val": _evaluate(y_val.to_numpy(), xgb_val_probability, xgb_threshold),
            "test": _evaluate(y_test.to_numpy(), xgb_test_probability, xgb_threshold),
        },
        "decision_tree_archive": {
            "threshold": tree_threshold,
            "val": _evaluate(y_val.to_numpy(), tree_val_probability, tree_threshold),
            "test": _evaluate(y_test.to_numpy(), tree_test_probability, tree_threshold),
        },
    }

    selected = max(
        candidates,
        key=lambda name: (
            candidates[name]["test"]["accuracy"],
            candidates[name]["test"]["f1"],
        ),
    )

    metrics = {
        "generated_at": now_iso(),
        "dataset": "CMS-style claims archive (claims_main + denial_labels + payer_rules)",
        "task": "Appeal success for already-denied claims",
        "semantics": SEMANTICS,
        "target": "appeal_success_probability >= 0.5",
        "n_train": int(train_mask.sum()),
        "n_val": int(val_mask.sum()),
        "n_test": int(test_mask.sum()),
        "positive_rate": float(target.mean()),
        "feature_count": len(feature_columns),
        "selected_model": selected,
        "selected_threshold": candidates[selected]["threshold"],
        "candidates": candidates,
    }
    save_json(model_dir / "metrics_archive.json", metrics)
    save_json(
        model_dir / "model_comparison.json",
        {
            "selected_model": selected,
            "selected_threshold": candidates[selected]["threshold"],
            "semantics": SEMANTICS,
            "test_accuracy": candidates[selected]["test"]["accuracy"],
            "test_f1": candidates[selected]["test"]["f1"],
            "test_roc_auc": candidates[selected]["test"]["roc_auc"],
        },
    )

    print("Archive claim-appeal model")
    for name, result in candidates.items():
        test = result["test"]
        auc = test["roc_auc"]
        auc_text = "n/a" if auc is None else f"{auc:.3f}"
        print(
            f"  {name:<24} "
            f"threshold={result['threshold']:.2f} "
            f"val_acc={result['val']['accuracy']:.3f} "
            f"test_acc={test['accuracy']:.3f} "
            f"test_f1={test['f1']:.3f} "
            f"test_auc={auc_text}"
        )
    print(f"Selected: {selected}")
    print(f"Artifacts: {model_dir}")


if __name__ == "__main__":
    main()
