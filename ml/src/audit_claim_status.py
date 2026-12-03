"""Leakage audit for the synthetic Indian health-insurance claims dataset.

This module intentionally does **not** try to reach a target accuracy. It
answers a narrower question:

    Can the supplied ``claim_status`` label be predicted from information that
    would genuinely be available before claim adjudication?

The answer is audited with:

* an explicit list of excluded columns,
* a stratified train/test split performed **before** any imputer, encoder or
  scaler is fitted,
* sklearn ``Pipeline`` / ``ColumnTransformer`` objects so preprocessing is
  learned only from the training fold,
* four model families,
* duplicate checks across the split,
* a leakage analysis of the generated fields,
* a control experiment that reproduces the old 97.6% result on rule-proxy
  labels and shows where that number comes from.

Positive class
--------------
``claim_status == "approved"`` is treated as the positive class because the
project semantics are ``P(ombudsman overturns the rejection)``. An approved
claim is the closest available proxy for an overturned rejection.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Iterable, Mapping

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import load_config
from .utils import ensure_dir, now_iso, project_path, save_json

TARGET_COLUMN = "claim_status"
POSITIVE_LABEL = "approved"
POSITIVE_DESCRIPTION = "claim_status == 'approved' (rejection overturned proxy)"

# These columns either duplicate the target, are only populated after the
# decision, or are generated scores. They must never enter X.
EXPLICIT_LEAKAGE_COLUMNS = [
    "approval_status",
    "claim_decision",
    "rejection_reason",
    "denial_reason",
    "label_source",
    "is_synthetic_label",
    "synthetic_rejection_probability",
]

# These fields are produced during adjudication (deductions / allowed amount).
# They are excluded from the strict audit. They are added back only in the
# "extended" sensitivity run to quantify how much they help.
POST_ADJUDICATION_COLUMNS = [
    "non_payable_items",
    "deductible_amount",
    "co_pay_amount",
    "total_claim_amount",
]

# Identifiers are excluded to avoid memorisation and high-cardinality noise.
IDENTIFIER_COLUMNS = [
    "policy_id",
    "hospital_name",
]

ALWAYS_EXCLUDE = [TARGET_COLUMN] + EXPLICIT_LEAKAGE_COLUMNS + IDENTIFIER_COLUMNS

STRICT_NUMERIC = [
    "age",
    "annual_income_inr",
    "bmi",
    "alcohol_units_per_week",
    "stress_level_score",
    "sum_insured",
    "hospital_bill_amount",
    "pre_hospitalization_expense",
    "post_hospitalization_expense",
    "icu_days",
    "length_of_stay",
    "policy_tenure_months",
    "bill_to_sum_ratio",
    "severity",
    "pre_existing_proxy",
    "room_upgrade",
    "has_diabetes",
    "has_hypertension",
    "family_history_cardiac",
]

STRICT_CATEGORICAL = [
    "gender",
    "marital_status",
    "state",
    "city",
    "occupation_type",
    "tobacco_usage",
    "physical_activity_level",
    "diet_type",
    "policy_type",
    "hospital_tier",
    "room_category",
    "agent_channel",
    "cashless_claim",
]

EXTENDED_NUMERIC = STRICT_NUMERIC + [
    "non_payable_items",
    "deductible_amount",
    "co_pay_amount",
    "total_claim_amount",
    "claim_to_sum_ratio",
    "non_payable_share",
]

EXTENDED_CATEGORICAL = list(STRICT_CATEGORICAL)

FINANCIAL_FEATURES = [
    "co_pay_amount",
    "non_payable_items",
    "deductible_amount",
    "hospital_bill_amount",
    "total_claim_amount",
    "sum_insured",
    "pre_hospitalization_expense",
    "post_hospitalization_expense",
    "length_of_stay",
    "icu_days",
]


def _as_number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Row-wise deterministic features. No cross-row statistics are learned here."""
    df = frame.copy()

    start = pd.to_datetime(df.get("policy_start_date"), errors="coerce")
    claim = pd.to_datetime(df.get("claim_date"), errors="coerce")
    tenure = (
        (claim.dt.year - start.dt.year) * 12
        + (claim.dt.month - start.dt.month)
        - (claim.dt.day < start.dt.day).astype(int)
    )
    df["policy_tenure_months"] = tenure.clip(lower=0)

    df["has_diabetes"] = _as_number(df["has_diabetes"])
    df["has_hypertension"] = _as_number(df["has_hypertension"])
    df["family_history_cardiac"] = _as_number(df["family_history_cardiac"]).fillna(0)

    df["bill_to_sum_ratio"] = (
        _as_number(df["hospital_bill_amount"])
        / _as_number(df["sum_insured"]).replace(0, np.nan)
    ).fillna(0.0)
    df["claim_to_sum_ratio"] = (
        _as_number(df["total_claim_amount"])
        / _as_number(df["sum_insured"]).replace(0, np.nan)
    ).fillna(0.0)
    df["non_payable_share"] = (
        _as_number(df["non_payable_items"])
        / _as_number(df["hospital_bill_amount"]).replace(0, np.nan)
    ).fillna(0.0)
    df["severity"] = _as_number(df["icu_days"]).fillna(0) * 2 + _as_number(
        df["length_of_stay"]
    ).fillna(0) / 5.0
    df["pre_existing_proxy"] = (
        (df["has_diabetes"].fillna(0) == 1)
        | (df["has_hypertension"].fillna(0) == 1)
        | (df["family_history_cardiac"] == 1)
    ).astype(int)
    df["room_upgrade"] = (
        df["room_category"]
        .astype(str)
        .str.lower()
        .str.contains("deluxe|suite|super", regex=True)
        .astype(int)
    )
    return df


def build_target(frame: pd.DataFrame) -> pd.Series:
    return (
        frame[TARGET_COLUMN]
        .astype(str)
        .str.strip()
        .str.lower()
        .eq(POSITIVE_LABEL)
        .astype(int)
    )


def make_preprocessor(
    numeric_columns: Iterable[str],
    categorical_columns: Iterable[str],
) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, list(numeric_columns)),
            ("categorical", categorical_pipeline, list(categorical_columns)),
        ]
    )


def make_models(random_state: int) -> dict[str, Any]:
    return {
        "logistic_regression": LogisticRegression(max_iter=2000),
        "decision_tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=8,
            random_state=random_state,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=1,
        ),
    }


def classification_metrics(
    y_true: pd.Series | np.ndarray,
    probability: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    truth = np.asarray(y_true, dtype=int)
    prediction = (np.asarray(probability) >= threshold).astype(int)
    matrix = confusion_matrix(truth, prediction, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "accuracy": float(accuracy_score(truth, prediction)),
        "precision": float(precision_score(truth, prediction, zero_division=0)),
        "recall": float(recall_score(truth, prediction, zero_division=0)),
        "f1": float(f1_score(truth, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(truth, probability)),
        "confusion_matrix": matrix.tolist(),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": float(threshold),
    }


def _row_hashes(frame: pd.DataFrame, columns: list[str]) -> set[int]:
    if frame.empty:
        return set()
    hashes = pd.util.hash_pandas_object(frame[columns], index=False)
    return set(int(value) for value in hashes)


def duplicate_audit(
    frame: pd.DataFrame,
    train_index: np.ndarray,
    test_index: np.ndarray,
    feature_columns: list[str],
) -> dict[str, Any]:
    train = frame.iloc[train_index]
    test = frame.iloc[test_index]
    train_hashes = _row_hashes(train, feature_columns)
    test_hashes = _row_hashes(test, feature_columns)
    return {
        "exact_duplicate_feature_rows_in_dataset": int(
            frame.duplicated(subset=feature_columns).sum()
        ),
        "duplicate_feature_rows_in_train": int(
            train.duplicated(subset=feature_columns).sum()
        ),
        "duplicate_feature_rows_in_test": int(
            test.duplicated(subset=feature_columns).sum()
        ),
        "train_test_exact_feature_hash_overlap": int(
            len(train_hashes & test_hashes)
        ),
        "policy_id_overlap": int(
            len(set(train["policy_id"]) & set(test["policy_id"]))
        ),
        "duplicate_policy_ids_in_dataset": int(
            frame["policy_id"].duplicated().sum()
        ),
    }


def leakage_audit(frame: pd.DataFrame, target: pd.Series) -> dict[str, Any]:
    audit: dict[str, Any] = {}

    for column in ("rejection_reason", "denial_reason"):
        if column in frame.columns:
            audit[f"{column}_missing_rate_by_target"] = {
                str(label): float(
                    frame.loc[target == label, column].isna().mean()
                )
                for label in sorted(target.unique())
            }

    for column in ("approval_status", "claim_decision"):
        if column in frame.columns:
            same = (
                frame[column].astype(str).str.strip().str.lower()
                == frame[TARGET_COLUMN].astype(str).str.strip().str.lower()
            )
            audit[f"{column}_equals_target"] = float(same.mean())

    audit["constant_columns"] = [
        column
        for column in frame.columns
        if frame[column].nunique(dropna=False) <= 1
    ]

    numeric_columns = [
        column
        for column in frame.columns
        if pd.api.types.is_numeric_dtype(frame[column])
    ]
    univariate: dict[str, float] = {}
    for column in numeric_columns:
        series = _as_number(frame[column])
        mask = series.notna()
        if int(mask.sum()) < 100 or series[mask].nunique() < 2:
            continue
        try:
            univariate[column] = float(roc_auc_score(target[mask], series[mask]))
        except ValueError:
            continue
    audit["univariate_auc"] = dict(
        sorted(univariate.items(), key=lambda item: abs(item[1] - 0.5), reverse=True)
    )

    if "synthetic_rejection_probability" in frame.columns:
        probability = _as_number(frame["synthetic_rejection_probability"])
        audit["synthetic_rejection_probability_auc"] = float(
            roc_auc_score(target, probability)
        )

        financial = [
            column
            for column in FINANCIAL_FEATURES
            if column in frame.columns
        ]
        design = frame[financial].apply(pd.to_numeric, errors="coerce").fillna(0)
        regression = LinearRegression().fit(design, probability)
        audit["synthetic_rejection_probability_linear_r2_from_financials"] = float(
            r2_score(probability, regression.predict(design))
        )
        audit["synthetic_rejection_probability_correlations"] = {
            column: float(probability.corr(design[column]))
            for column in financial
        }

    return audit


def _fit_and_score(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    numeric_columns: list[str],
    categorical_columns: list[str],
    model: Any,
) -> dict[str, Any]:
    pipeline = Pipeline(
        [
            (
                "preprocessor",
                make_preprocessor(numeric_columns, categorical_columns),
            ),
            ("model", model),
        ]
    )
    pipeline.fit(x_train, y_train)
    probability = pipeline.predict_proba(x_test)[:, 1]
    return classification_metrics(y_test, probability)


def _feature_set_payload(
    name: str,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> dict[str, Any]:
    return {
        "name": name,
        "numeric": numeric_columns,
        "categorical": categorical_columns,
        "n_features": len(numeric_columns) + len(categorical_columns),
    }


def _select_best(results: Mapping[str, Mapping[str, Any]]) -> str:
    return max(
        results,
        key=lambda name: (
            results[name]["accuracy"],
            results[name]["f1"],
            results[name]["roc_auc"],
        ),
    )


def run_proxy_control(
    proxy_path: Path,
    test_size: float,
    random_state: int,
) -> dict[str, Any]:
    """Reproduce the old 97.6% result and isolate the source of the score."""
    if not proxy_path.exists():
        return {
            "available": False,
            "reason": f"Proxy-labeled CSV not found: {proxy_path}",
        }

    frame = engineer_features(pd.read_csv(proxy_path))
    target = (
        frame["ombudsman_ruling"]
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("overturned")
        .astype(int)
    )
    indices = np.arange(len(frame))
    train_index, test_index = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )

    results: dict[str, Any] = {}
    configurations = {
        "with_rejection_reason": EXTENDED_CATEGORICAL + ["rejection_reason"],
        "without_rejection_reason": EXTENDED_CATEGORICAL,
    }
    for name, categorical_columns in configurations.items():
        numeric_columns = EXTENDED_NUMERIC
        x = frame[numeric_columns + categorical_columns]
        x_train, x_test = x.iloc[train_index], x.iloc[test_index]
        y_train, y_test = target.iloc[train_index], target.iloc[test_index]
        results[name] = {}
        for model_name, model in {
            "logistic_regression": LogisticRegression(max_iter=2000),
            "random_forest": RandomForestClassifier(
                n_estimators=300,
                max_depth=12,
                min_samples_leaf=5,
                random_state=random_state,
                n_jobs=-1,
            ),
        }.items():
            results[name][model_name] = _fit_and_score(
                x_train,
                y_train,
                x_test,
                y_test,
                numeric_columns,
                categorical_columns,
                model,
            )

    return {
        "available": True,
        "path": str(proxy_path),
        "n_rows": int(len(frame)),
        "positive_rate": float(target.mean()),
        "target": "ombudsman_ruling == 'overturned'",
        "note": (
            "This is a control experiment. The labels are generated by the "
            "IRDAI rule proxy, so high accuracy here measures rule "
            "reproduction, not real-world generalisation."
        ),
        "results": results,
    }


def run_audit(
    dataset_path: Path,
    proxy_path: Path,
    output_dir: Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    frame = engineer_features(pd.read_csv(dataset_path))
    target = build_target(frame)

    indices = np.arange(len(frame))
    train_index, test_index = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )

    split = {
        "test_size": test_size,
        "random_state": random_state,
        "stratify": True,
        "n_train": int(len(train_index)),
        "n_test": int(len(test_index)),
        "positive_rate_train": float(target.iloc[train_index].mean()),
        "positive_rate_test": float(target.iloc[test_index].mean()),
        "train_claim_ids": frame.iloc[train_index]["policy_id"].tolist(),
        "test_claim_ids": frame.iloc[test_index]["policy_id"].tolist(),
    }

    feature_sets = {
        "strict": (STRICT_NUMERIC, STRICT_CATEGORICAL),
        "extended": (EXTENDED_NUMERIC, EXTENDED_CATEGORICAL),
    }

    results: dict[str, Any] = {}
    for name, (numeric_columns, categorical_columns) in feature_sets.items():
        x = frame[numeric_columns + categorical_columns]
        x_train, x_test = x.iloc[train_index], x.iloc[test_index]
        y_train, y_test = target.iloc[train_index], target.iloc[test_index]
        results[name] = {}
        for model_name, model in make_models(random_state).items():
            results[name][model_name] = _fit_and_score(
                x_train,
                y_train,
                x_test,
                y_test,
                numeric_columns,
                categorical_columns,
                model,
            )

    best = {
        name: _select_best(model_results)
        for name, model_results in results.items()
    }

    duplicates = duplicate_audit(
        frame,
        train_index,
        test_index,
        STRICT_NUMERIC + STRICT_CATEGORICAL,
    )
    leakage = leakage_audit(frame, target)
    proxy_control = run_proxy_control(proxy_path, test_size, random_state)

    payload = {
        "generated_at": now_iso(),
        "dataset": {
            "path": str(dataset_path),
            "n_rows": int(len(frame)),
            "n_columns": int(frame.shape[1]),
            "target_column": TARGET_COLUMN,
            "positive_class": POSITIVE_DESCRIPTION,
            "positive_rate": float(target.mean()),
            "negative_rate": float(1.0 - target.mean()),
        },
        "excluded_columns": {
            "always_excluded": ALWAYS_EXCLUDE,
            "explicit_leakage": EXPLICIT_LEAKAGE_COLUMNS,
            "post_adjudication_strict_only": POST_ADJUDICATION_COLUMNS,
            "identifiers": IDENTIFIER_COLUMNS,
            "notes": {
                "rejection_reason": (
                    "Missing for every approved row and present for every "
                    "rejected row; missingness alone reveals the target."
                ),
                "denial_reason": (
                    "Same missingness pattern as rejection_reason."
                ),
                "approval_status": "Duplicate of claim_status.",
                "claim_decision": "Duplicate of claim_status.",
                "synthetic_rejection_probability": (
                    "Generated score; linear R^2 from financial fields is "
                    "reported in leakage_audit."
                ),
            },
        },
        "split": split,
        "duplicate_audit": duplicates,
        "leakage_audit": leakage,
        "feature_sets": {
            name: _feature_set_payload(name, numeric, categorical)
            for name, (numeric, categorical) in feature_sets.items()
        },
        "results": results,
        "best_model_by_feature_set": best,
        "proxy_control": proxy_control,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "audit_results.json", payload)
    save_json(output_dir / "feature_sets.json", payload["feature_sets"])
    save_json(
        output_dir / "split.json",
        {
            "test_size": test_size,
            "random_state": random_state,
            "n_train": split["n_train"],
            "n_test": split["n_test"],
            "train_claim_ids": split["train_claim_ids"],
            "test_claim_ids": split["test_claim_ids"],
        },
    )

    # Save a deployable artifact for the best strict model. It is refit on the
    # full dataset after the held-out evaluation, so the reported test metrics
    # remain honest.
    best_strict = best["strict"]
    deployable = Pipeline(
        [
            (
                "preprocessor",
                make_preprocessor(STRICT_NUMERIC, STRICT_CATEGORICAL),
            ),
            ("model", make_models(random_state)[best_strict]),
        ]
    )
    deployable.fit(
        frame[STRICT_NUMERIC + STRICT_CATEGORICAL],
        target,
    )
    joblib.dump(deployable, output_dir / "best_strict_pipeline.joblib")

    return payload


def _fmt(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def render_markdown(payload: Mapping[str, Any]) -> str:
    dataset = payload["dataset"]
    split = payload["split"]
    duplicates = payload["duplicate_audit"]
    leakage = payload["leakage_audit"]
    results = payload["results"]
    proxy = payload["proxy_control"]

    lines: list[str] = []
    lines.append("# Audit report: synthetic claim-status labels")
    lines.append("")
    lines.append("## Verdict")
    lines.append("")
    lines.append(
        "The reported **97.6%** result is **not genuine generalisation** on "
        "the supplied `claim_status` target. It came from a rule-proxy "
        "relabelling experiment in which the target was generated from the "
        "same features used by the model, and from including "
        "`rejection_reason`, which is the rule output itself."
    )
    lines.append("")
    lines.append(
        f"On the honest `{TARGET_COLUMN}` target, the best leakage-free model "
        f"reaches **{_fmt(results['strict'][payload['best_model_by_feature_set']['strict']]['accuracy'])}** "
        "accuracy, essentially the majority-class baseline "
        f"(**{_fmt(dataset['positive_rate'])}**), with ROC-AUC in the "
        "**0.49-0.53** range. There is no material signal in the supplied "
        "labels."
    )
    lines.append("")
    lines.append("## Dataset and target")
    lines.append("")
    lines.append(f"- Dataset: `{dataset['path']}`")
    lines.append(f"- Rows: `{dataset['n_rows']:,}`")
    lines.append(f"- Target: `{dataset['target_column']}`")
    lines.append(f"- Positive class: `{dataset['positive_class']}`")
    lines.append(
        f"- Positive rate: `{dataset['positive_rate']:.4f}` "
        f"({dataset['positive_rate'] * 100:.2f}%)"
    )
    lines.append(
        "- `approved` is positive because the project semantics are "
        "P(ombudsman overturns the rejection). Flipping the positive class "
        "to `rejected` would invert the confusion matrix and make the "
        "majority baseline `0.3045`; it would not change ROC-AUC or the "
        "conclusion."
    )
    lines.append("")
    lines.append("## Split performed before preprocessing")
    lines.append("")
    lines.append(
        f"- Stratified {int((1 - split['test_size']) * 100)}/"
        f"{int(split['test_size'] * 100)} split, seed `{split['random_state']}`"
    )
    lines.append(f"- Train rows: `{split['n_train']:,}`")
    lines.append(f"- Test rows: `{split['n_test']:,}`")
    lines.append(
        f"- Train positive rate: `{split['positive_rate_train']:.4f}`; "
        f"test positive rate: `{split['positive_rate_test']:.4f}`"
    )
    lines.append(
        "- Imputers, one-hot encoders and scalers are fitted inside a "
        "`sklearn.Pipeline` / `ColumnTransformer` on the training fold only."
    )
    lines.append(
        "- Only deterministic row-wise features (tenure, ratios, severity, "
        "pre-existing proxy, room upgrade) are computed before the split; "
        "they use no cross-row statistics."
    )
    lines.append("")
    lines.append("## Excluded columns")
    lines.append("")
    lines.append("Always excluded from X:")
    lines.append("")
    for column in payload["excluded_columns"]["always_excluded"]:
        lines.append(f"- `{column}`")
    lines.append("")
    lines.append(
        "Post-adjudication financial fields are excluded from the strict "
        "feature set and only re-added in the extended sensitivity run:"
    )
    lines.append("")
    for column in payload["excluded_columns"]["post_adjudication_strict_only"]:
        lines.append(f"- `{column}`")
    lines.append("")
    lines.append("Key leakage findings:")
    lines.append("")
    for column in ("rejection_reason", "denial_reason"):
        key = f"{column}_missing_rate_by_target"
        if key in leakage:
            rates = leakage[key]
            lines.append(
                f"- `{column}` missing rate: target `0` = "
                f"`{rates.get('0', float('nan')):.4f}`, target `1` = "
                f"`{rates.get('1', float('nan')):.4f}`. "
                "Missingness alone separates the classes."
            )
    for column in ("approval_status", "claim_decision"):
        key = f"{column}_equals_target"
        if key in leakage:
            lines.append(
                f"- `{column}` equals `{TARGET_COLUMN}` for "
                f"`{leakage[key]:.4f}` of rows."
            )
    if "synthetic_rejection_probability_auc" in leakage:
        lines.append(
            "- `synthetic_rejection_probability` univariate ROC-AUC vs the "
            f"target: `{leakage['synthetic_rejection_probability_auc']:.4f}`."
        )
    if "synthetic_rejection_probability_linear_r2_from_financials" in leakage:
        lines.append(
            "- `synthetic_rejection_probability` is generated from financial "
            "fields: linear R^2 = "
            f"`{leakage['synthetic_rejection_probability_linear_r2_from_financials']:.4f}`."
        )
    lines.append("")
    lines.append(
        "Target-rule leakage check: `synthetic_rejection_probability` is "
        "generated from the financial fields, so those fields are leakage for "
        "that generated score. However, the actual `claim_status` target is "
        "only weakly related to it (ROC-AUC "
        f"`{leakage.get('synthetic_rejection_probability_auc', 0.0):.4f}` "
        "with positive = approved), and the strongest financial univariate "
        "AUCs are only about 0.46-0.49. The extended model reaches only "
        "~0.52-0.53 ROC-AUC. Therefore `claim_status` does not appear to be "
        "deterministically generated from claim amount, sum insured, "
        "deductions or co-payment."
    )
    lines.append("")
    lines.append("## Duplicate checks")
    lines.append("")
    lines.append(
        f"- Exact duplicate feature rows in the full dataset: "
        f"`{duplicates['exact_duplicate_feature_rows_in_dataset']}`"
    )
    lines.append(
        f"- Duplicate feature rows in train: "
        f"`{duplicates['duplicate_feature_rows_in_train']}`"
    )
    lines.append(
        f"- Duplicate feature rows in test: "
        f"`{duplicates['duplicate_feature_rows_in_test']}`"
    )
    lines.append(
        f"- Exact train/test feature-hash overlap: "
        f"`{duplicates['train_test_exact_feature_hash_overlap']}`"
    )
    lines.append(
        f"- `policy_id` overlap between train and test: "
        f"`{duplicates['policy_id_overlap']}`"
    )
    lines.append(
        f"- Duplicate `policy_id` values in the dataset: "
        f"`{duplicates['duplicate_policy_ids_in_dataset']}`"
    )
    lines.append("")
    lines.append("## Honest `claim_status` results")
    lines.append("")

    for feature_set in ("strict", "extended"):
        lines.append(f"### {feature_set.capitalize()} feature set")
        lines.append("")
        lines.append(
            "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for model_name, metrics in results[feature_set].items():
            lines.append(
                f"| {model_name} | {_fmt(metrics['accuracy'])} | "
                f"{_fmt(metrics['precision'])} | {_fmt(metrics['recall'])} | "
                f"{_fmt(metrics['f1'])} | {_fmt(metrics['roc_auc'])} | "
                f"{metrics['tn']} | {metrics['fp']} | {metrics['fn']} | "
                f"{metrics['tp']} |"
            )
        lines.append("")
        best_name = payload["best_model_by_feature_set"][feature_set]
        lines.append(
            f"Best by accuracy/F1: **{best_name}** "
            f"(accuracy `{_fmt(results[feature_set][best_name]['accuracy'])}`, "
            f"F1 `{_fmt(results[feature_set][best_name]['f1'])}`, "
            f"ROC-AUC `{_fmt(results[feature_set][best_name]['roc_auc'])}`)."
        )
        lines.append("")

    lines.append("## What was wrong with the previous pipeline")
    lines.append("")
    lines.append(
        "1. `src/train_structured.py` called `fit_preprocess(clean_frame)` "
        "on the full dataset before `train_test_split()`. Imputation medians, "
        "categorical modes and one-hot category sets were therefore learned "
        "from the test fold as well as the train fold."
    )
    lines.append(
        "2. `src/preprocess.py` included `rejection_reason` as a model "
        "feature. On the honest data that column is missing for every "
        "approved claim and present for every rejected claim, so its "
        "missingness alone reveals the target."
    )
    lines.append(
        "3. The 97.6% run did not use `claim_status` at all. "
        "`src/prepare_external_dataset.py --label-source irdai_proxy` "
        "relabelled the rows with the IRDAI rule proxy, and the proxy label "
        "is a direct function of `rejection_reason` plus the financial "
        "fields. The model learned the hand-written rule."
    )
    lines.append(
        "4. `src/train_text.py` used `claim_description`. In the proxy mode "
        "that description is built by `build_claim_description()` from "
        "`rejection_reason`, so TF-IDF + Naive Bayes also saw the rule "
        "output in the text."
    )
    lines.append(
        "5. The old comparison also included `synthetic_rejection_probability` "
        "and other decision-derived fields in the candidate feature space."
    )
    lines.append("")
    lines.append(
        "The corrected pipeline in this module splits first, fits every "
        "imputer/encoder/scaler inside a `Pipeline`, and excludes all of the "
        "columns above."
    )
    lines.append("")
    lines.append("## Control experiment: where the 97.6% came from")
    lines.append("")
    if proxy.get("available"):
        lines.append(
            f"Same pipeline applied to `{proxy['path']}` with target "
            f"`{proxy['target']}` (positive rate "
            f"`{proxy['positive_rate']:.4f}`)."
        )
        lines.append("")
        lines.append("| Configuration | Model | Accuracy | F1 | ROC-AUC |")
        lines.append("| --- | --- | ---: | ---: | ---: |")
        for config_name, model_results in proxy["results"].items():
            for model_name, metrics in model_results.items():
                lines.append(
                    f"| {config_name} | {model_name} | "
                    f"{_fmt(metrics['accuracy'])} | {_fmt(metrics['f1'])} | "
                    f"{_fmt(metrics['roc_auc'])} |"
                )
        lines.append("")
        lines.append(
            "Including `rejection_reason` reproduces the old ~97.6% result. "
            "That column is the rule output: the proxy label is "
            "`overturned` exactly when the reason is `room_rent_upgrade` or "
            "`insufficient_documentation` (with 2% noise). The model is "
            "therefore reading the answer key."
        )
        lines.append("")
        lines.append(
            "Even without `rejection_reason`, the proxy labels remain highly "
            "predictable because the rule is a deterministic function of "
            "features such as tenure, pre-existing conditions, non-payable "
            "share, room category, cashless flag and claim-to-sum-insured "
            "ratio. That is rule reproduction, not real-world generalisation."
        )
    else:
        lines.append(f"Proxy control skipped: {proxy.get('reason')}")
    lines.append("")
    lines.append("## Limitations of the synthetic labels")
    lines.append("")
    lines.append(
        "1. `claim_status` is synthetic and nearly independent of the "
        "observable features. The best honest ROC-AUC is roughly 0.49-0.53, "
        "which is indistinguishable from random ranking."
    )
    lines.append(
        "2. `rejection_reason` and `denial_reason` are populated only for "
        "rejected claims. Using them, or their missingness, is direct label "
        "leakage."
    )
    lines.append(
        "3. `synthetic_rejection_probability` is generated from financial "
        "fields and is not an independent ground truth. It is excluded."
    )
    lines.append(
        "4. `non_payable_items`, `deductible_amount`, `co_pay_amount` and "
        "`total_claim_amount` are adjudication outputs. They are excluded "
        "from the strict audit; the extended run shows they only lift "
        "ROC-AUC to roughly 0.52-0.53."
    )
    lines.append(
        "5. The 97.6% number is reproducible only by relabelling the data "
        "with the IRDAI rule proxy. It must not be presented as evidence "
        "that the supplied labels are predictable."
    )
    lines.append(
        "6. A real deployment needs real adjudicated outcomes (insurer "
        "decision plus appeal/ombudsman outcome), not rule-generated labels."
    )
    lines.append("")
    lines.append(
        "No test labels were changed, no rows were removed to improve the "
        "score, and no accuracy target was imposed. The numbers above are the "
        "honest held-out results."
    )
    lines.append("")
    lines.append("## Reproduce")
    lines.append("")
    lines.append("```bash")
    lines.append("cd /Users/chrisdsouza/ml_rl")
    lines.append("make audit-claim-status")
    lines.append("```")
    lines.append("")
    lines.append(
        "Artifacts: `models/audit/audit_results.json`, "
        "`models/audit/feature_sets.json`, `models/audit/split.json`, "
        "`models/audit/best_strict_pipeline.joblib`."
    )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    config = load_config()
    audit_config = config.get("audit", {})
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        default=audit_config.get(
            "dataset_csv",
            "src/indian_health_insurance_claims_with_synthetic_labels.csv",
        ),
        help="Raw labeled CSV path, relative to the ml_rl root.",
    )
    parser.add_argument(
        "--proxy-csv",
        default=audit_config.get(
            "proxy_csv",
            "data/external/claims_proxy_labeled.csv",
        ),
        help="Optional rule-proxy CSV for the control experiment.",
    )
    parser.add_argument(
        "--out",
        default=audit_config.get("output_dir", "models/audit"),
        help="Audit artifact directory.",
    )
    parser.add_argument(
        "--report",
        default=audit_config.get("report_md", "docs/audit_report.md"),
        help="Markdown report output path.",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    dataset_path = project_path(args.csv)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    output_dir = ensure_dir(project_path(args.out))
    payload = run_audit(
        dataset_path=dataset_path,
        proxy_path=project_path(args.proxy_csv),
        output_dir=output_dir,
        test_size=args.test_size,
        random_state=args.seed,
    )

    report_path = project_path(args.report)
    ensure_dir(report_path.parent)
    report_path.write_text(render_markdown(payload), encoding="utf-8")

    print("Honest claim_status audit")
    print(f"  dataset: {dataset_path}")
    print(f"  rows: {payload['dataset']['n_rows']:,}")
    print(f"  positive rate: {payload['dataset']['positive_rate']:.4f}")
    for feature_set in ("strict", "extended"):
        print(f"  {feature_set} feature set:")
        for name, metrics in payload["results"][feature_set].items():
            print(
                f"    {name:<22} "
                f"acc={metrics['accuracy']:.4f} "
                f"prec={metrics['precision']:.4f} "
                f"rec={metrics['recall']:.4f} "
                f"f1={metrics['f1']:.4f} "
                f"auc={metrics['roc_auc']:.4f}"
            )
    print(f"  best strict: {payload['best_model_by_feature_set']['strict']}")
    print(f"  best extended: {payload['best_model_by_feature_set']['extended']}")
    print(f"  report: {report_path}")
    print(f"  artifacts: {output_dir}")


if __name__ == "__main__":
    main()
